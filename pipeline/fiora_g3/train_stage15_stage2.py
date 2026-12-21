"""Stage-1.5 cosine-tail (`ep 17..24`) & Stage-2 Real-timsTOF-NP fine-tuning for FIORA-Graphormer v3.

Cleanly implements two distinct, audited warm-start regimes on `FioraG3Model` (`27.61M` params):

1. `--stage stage15` (100% leak-free W28A Stage-1 pack):
   - Warm-starts from Stage-1 `ep16` `fiora_g3_best.pt` (`ema_state_dict`, `weights_only=True`).
   - Runs 8 cosine-annealing epochs (`lr = 1.5e-4 -> 2e-6`, `4.0x` conditioning emb LR,
     `2.0x` CE MLP LR, EMA `0.999`, `e180_frac = 0.22 <= 0.25`).
   - Adds `2.5x` sample weight on `[M+Na]+` and `[M+K]+` real spectra and `1.5x` on
     `>500 Da` real spectra (strictly capped at `2.5x`, targeting the two weak Stage-1 adducts).
   - Tracks `22/22` `TRACKED_MODULES` relative to the `ep16` warm-start snapshot so
     `pipeline/model_health.py` verifies real Stage-1.5 adaptation.

2. `--stage stage2` (Opus-audited `pack_stage2` Real-timsTOF-NP fine-tune, exact `w25a` recipe):
   - Warm-starts from Stage-1.5 `fiora_g3_s15_best.pt` (`ema_state_dict`, `weights_only=True`).
   - Strictly verifies `pack_stage2/manifest.json`: `casmi_files_read == 0`, `0` overlap with
     `final_slice_t1.txt` (`579`), `TIMS Bench` (`40`), and `non_enveda_exclude_keys` (`6,260`),
     plus exact SHA-256 verification of `molecules.parquet` and `spectra.npz`.
   - Enforces Wave 25A `timsTOF` instrument hygiene: remaps missing-CE pos-only `is_timstof_np`
     (`14,357` GNPS spectra) in-memory from `timsTOF (1)` -> `QTOF (3)` so `instrument_emb['timsTOF']`
     trains exclusively on native Bruker single/stepped-CE `e180` + `enveda_np` (`813` spectra) +
     `metasci_timstof` (`627` spectra).
   - Mixes `~70%` Stage-1 clean replay (`22%` `e180` + `48%` general non-`e180`) + `~30%` Stage-2
     real timsTOF & NP (`4x` `enveda_np`, `3x` `metasci_timstof`, `1.5x` remapped `timstof_np`,
     remainder `pub_np_unlocked`) over 3 epochs (`lr = 8e-5 -> 8e-6`, `5.0x` conditioning emb LR,
     `2.5x` node/edge & CE MLP LR, EMA `0.997`), auditing `22/22` `TRACKED_MODULES` relative to
     Stage-1.5 init.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from pipeline import model_health as MH  # noqa: E402
from pipeline.fiora_g3.chemistry import ADDUCTS, ADDUCT_TO_ID, INSTRUMENT_TO_ID  # noqa: E402
from pipeline.fiora_g3.model import (  # noqa: E402
    FioraG3Config,
    FioraG3Model,
    batch_to_device,
    compute_model_health,
    compute_spectral_loss,
    save_checkpoint,
    snapshot_init_weights,
)
from pipeline.fiora_g3.train import (  # noqa: E402
    _collate_train_batch,
    _log,
    _make_length_bucketed_batches,
    _sample_epoch_indices,
    evaluate_split,
    precompute_mol_graphs,
)

EXPECTED_STAGE2_BAN_ZERO_KEYS: tuple[str, ...] = (
    "final_ik14_overlap_with_final_slice_t1",
    "final_ik14_overlap_with_timsbench_all",
    "final_ik14_overlap_with_non_enveda_exclude_keys",
    "final_ik14_overlap_with_stage2_ban",
    "train_val_ik14_overlap",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_stage2_pack(pack_dir: Path, *, verify_sha256: bool = True) -> dict[str, Any]:
    """Fail-closed verification of the audited `pack_stage2` directory (0 TIMS Bench / final_slice / CASMI)."""
    pack_dir = Path(pack_dir)
    man_path = pack_dir / "manifest.json"
    if not man_path.is_file():
        raise FileNotFoundError(f"Missing pack_stage2 manifest: {man_path}")
    man = json.loads(man_path.read_text(encoding="utf-8"))
    if int(man.get("casmi_files_read", -1)) != 0:
        raise ValueError(f"pack_stage2 reports casmi_files_read={man.get('casmi_files_read')} != 0")
    if not man.get("zero_nist", False) or not man.get("zero_simulated_spectra", False):
        raise ValueError("pack_stage2 failed zero_nist / zero_simulated_spectra gate")
    al = man.get("anti_leakage", {})
    for k in EXPECTED_STAGE2_BAN_ZERO_KEYS:
        if k not in al or int(al[k]) != 0:
            raise ValueError(f"pack_stage2 anti_leakage failed on {k}: {al.get(k)}")

    files_info = man.get("files", {})
    checked: dict[str, Any] = {}
    for fname in ("molecules.parquet", "spectra.npz"):
        fp = pack_dir / fname
        if not fp.is_file():
            raise FileNotFoundError(f"Missing pack_stage2 file: {fp}")
        exp = files_info.get(fname, {})
        sz = fp.stat().st_size
        if "bytes" in exp and int(exp["bytes"]) != sz:
            raise ValueError(f"pack_stage2 size mismatch for {fname}: got {sz}, expected {exp['bytes']}")
        rec: dict[str, Any] = {"bytes": sz}
        if verify_sha256 and "sha256" in exp:
            got = _sha256_file(fp)
            if got != exp["sha256"]:
                raise ValueError(f"pack_stage2 SHA-256 mismatch for {fname}: got {got}, expected {exp['sha256']}")
            rec["sha256"] = got
        checked[fname] = rec

    return {
        "pack_dir": str(pack_dir),
        "schema_version": man.get("schema_version"),
        "stage": man.get("stage"),
        "counts": man.get("counts"),
        "anti_leakage": al,
        "files": checked,
    }


def build_finetune_param_groups(
    model: FioraG3Model,
    *,
    lr: float,
    cond_emb_lr_mult: float = 4.0,
    cond_mlp_lr_mult: float = 2.0,
    node_edge_lr_mult: float = 1.0,
    weight_decay: float = 0.01,
) -> list[dict[str, Any]]:
    """Differential LR groups ensuring all 22 TRACKED_MODULES adapt cleanly without instability."""
    emb_decay, emb_nodecay = [], []
    cmlp_decay, cmlp_nodecay = [], []
    ne_decay, ne_nodecay = [], []
    base_decay, base_nodecay = [], []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_no_decay = (p.ndim <= 1) or name.endswith(".bias") or ("norm" in name.lower())
        is_emb_table = any(
            name.startswith(pref)
            for pref in (
                "cond_enc.adduct_emb",
                "cond_enc.instrument_emb",
                "cond_enc.ce_kind_emb",
                "cond_enc.polarity_emb",
                "frag_type_emb",
                "loss_id_emb",
                "loss_attn_emb",
                "spd_bias",
            )
        )
        is_cond_mlp = name.startswith("cond_enc.ce_cont_mlp") or name.startswith("cond_enc.proj")
        is_node_edge = name.startswith("node_enc") or name.startswith("edge_enc")
        if is_emb_table:
            (emb_nodecay if is_no_decay else emb_decay).append(p)
        elif is_cond_mlp:
            (cmlp_nodecay if is_no_decay else cmlp_decay).append(p)
        elif is_node_edge and node_edge_lr_mult != 1.0:
            (ne_nodecay if is_no_decay else ne_decay).append(p)
        else:
            (base_nodecay if is_no_decay else base_decay).append(p)

    groups: list[dict[str, Any]] = []
    if base_decay:
        groups.append({"params": base_decay, "lr": lr, "weight_decay": weight_decay, "lr_mult": 1.0})
    if base_nodecay:
        groups.append({"params": base_nodecay, "lr": lr, "weight_decay": 0.0, "lr_mult": 1.0})
    if cmlp_decay:
        groups.append({"params": cmlp_decay, "lr": lr * cond_mlp_lr_mult, "weight_decay": weight_decay, "lr_mult": cond_mlp_lr_mult})
    if cmlp_nodecay:
        groups.append({"params": cmlp_nodecay, "lr": lr * cond_mlp_lr_mult, "weight_decay": 0.0, "lr_mult": cond_mlp_lr_mult})
    if ne_decay:
        groups.append({"params": ne_decay, "lr": lr * node_edge_lr_mult, "weight_decay": weight_decay, "lr_mult": node_edge_lr_mult})
    if ne_nodecay:
        groups.append({"params": ne_nodecay, "lr": lr * node_edge_lr_mult, "weight_decay": 0.0, "lr_mult": node_edge_lr_mult})
    if emb_decay:
        groups.append({"params": emb_decay, "lr": lr * cond_emb_lr_mult, "weight_decay": 0.0, "lr_mult": cond_emb_lr_mult})
    if emb_nodecay:
        groups.append({"params": emb_nodecay, "lr": lr * cond_emb_lr_mult, "weight_decay": 0.0, "lr_mult": cond_emb_lr_mult})
    return groups


def compute_sample_weights(
    sp: dict[str, np.ndarray],
    mol_mass_by_idx: np.ndarray,
    train_mask: np.ndarray,
    *,
    nak_weight: float = 2.5,
    heavy_weight: float = 1.5,
    heavy_mass_da: float = 500.0,
) -> np.ndarray:
    """Bounded `[1.0, 2.5]` real-spectrum sample weights targeting `[M+Na]+`, `[M+K]+`, and `>500 Da` NPs."""
    is_e180 = sp["is_e180"].astype(bool)
    non_e180 = ~is_e180
    inst = sp["instrument"]
    add = sp["adduct"]
    spec_mass = mol_mass_by_idx[sp["mol_idx"]]

    w = np.ones(len(is_e180), dtype=np.float32)
    # Mild QTOF & rare-adduct weighting (matching Stage-1 baseline)
    w[(inst == INSTRUMENT_TO_ID["QTOF"]) & non_e180] = 1.25
    add_counts = np.bincount(add[train_mask].astype(np.int64), minlength=len(ADDUCTS))
    for aid in range(1, len(ADDUCTS)):
        if 0 < add_counts[aid] < 5000:
            w[(add == aid) & non_e180] = np.maximum(w[(add == aid) & non_e180], 1.5)

    # Heavy natural products (>500 Da)
    if heavy_weight > 1.0:
        w[(spec_mass > float(heavy_mass_da)) & non_e180] = np.maximum(
            w[(spec_mass > float(heavy_mass_da)) & non_e180], float(heavy_weight)
        )

    # Target the two Stage-1 weak adducts: [M+Na]+ and [M+K]+ (strictly real non-e180 + e180 capped at nak_weight)
    na_id = ADDUCT_TO_ID["[M+Na]+"]
    k_id = ADDUCT_TO_ID["[M+K]+"]
    if nak_weight > 1.0:
        is_nak = (add == na_id) | (add == k_id)
        w[is_nak & non_e180] = np.maximum(w[is_nak & non_e180], float(nak_weight))
        # Also give modest 1.5x boost on e180 Na/K so timsTOF stepped-CE Na/K strengthens too!
        w[is_nak & is_e180] = np.maximum(w[is_nak & is_e180], min(1.5, float(nak_weight)))

    return np.clip(w, 1.0, max(2.5, float(nak_weight))).astype(np.float32)


def sample_stage2_epoch_indices(
    *,
    enveda_idx: np.ndarray,
    metasci_idx: np.ndarray,
    timstof_np_idx: np.ndarray,
    pub_np_idx: np.ndarray,
    replay_non_e180_idx: np.ndarray,
    replay_e180_idx: np.ndarray,
    total_samples: int,
    rng: np.random.Generator,
    e180_frac: float = 0.22,
    stage2_frac: float = 0.30,
    enveda_repeat: float = 4.0,
    metasci_repeat: float = 3.0,
    timstof_np_repeat: float = 1.5,
) -> tuple[np.ndarray, dict[str, int]]:
    """Build one Stage-2 epoch mixing `~70%` Stage-1 clean replay + `~30%` Stage-2 real timsTOF/NP."""
    if e180_frac > 0.25 + 1e-9:
        raise ValueError(f"e180_frac={e180_frac} violates strict <= 0.25 rule!")
    if stage2_frac <= 0.0 or stage2_frac >= 0.5:
        raise ValueError(f"stage2_frac={stage2_frac} out of safe (0, 0.5) range")

    def _draw_repeat(arr: np.ndarray, mult: float) -> np.ndarray:
        if len(arr) == 0 or mult <= 0.0:
            return np.zeros(0, dtype=np.int64)
        n_want = max(1, int(round(len(arr) * mult)))
        full_k = n_want // len(arr)
        rem = n_want - full_k * len(arr)
        parts = [arr] * full_k
        if rem > 0:
            parts.append(rng.choice(arr, size=rem, replace=False))
        return np.concatenate(parts).astype(np.int64)

    n_tot = int(total_samples)
    n_s2_target = int(round(n_tot * stage2_frac))
    n_e180_target = int(round(n_tot * e180_frac))

    # Stage-2 real timsTOF/NP slice (~30%): Enveda NP + MetaSci timsTOF + remapped QTOF GNPS + Public NP
    p_env = _draw_repeat(enveda_idx, enveda_repeat)
    p_ms = _draw_repeat(metasci_idx, metasci_repeat)
    if len(p_env) + len(p_ms) > n_s2_target:
        # Small-epoch guard (e.g. CPU smoke): proportionally cap so Stage-2 stays at <= stage2_frac
        n_env_cap = max(1, int(round(n_s2_target * 0.6))) if len(p_env) > 0 else 0
        n_ms_cap = max(0, n_s2_target - n_env_cap) if len(p_ms) > 0 else 0
        if len(p_env) > n_env_cap:
            p_env = rng.choice(p_env, size=n_env_cap, replace=False)
        if len(p_ms) > n_ms_cap:
            p_ms = rng.choice(p_ms, size=n_ms_cap, replace=False) if n_ms_cap > 0 else np.zeros(0, dtype=np.int64)
    p_tnp = _draw_repeat(timstof_np_idx, timstof_np_repeat)
    used_s2 = len(p_env) + len(p_ms) + len(p_tnp)
    if used_s2 > n_s2_target and len(p_tnp) > 0:
        keep_tnp = max(0, n_s2_target - len(p_env) - len(p_ms))
        p_tnp = rng.choice(p_tnp, size=keep_tnp, replace=False) if keep_tnp > 0 else np.zeros(0, dtype=np.int64)
        used_s2 = len(p_env) + len(p_ms) + len(p_tnp)

    n_pub_need = max(0, n_s2_target - used_s2)
    if n_pub_need > 0 and len(pub_np_idx) > 0:
        p_pub = rng.choice(pub_np_idx, size=n_pub_need, replace=(n_pub_need > len(pub_np_idx))).astype(np.int64)
    else:
        p_pub = np.zeros(0, dtype=np.int64)

    # Stage-1 clean replay (~70%): 22% e180 + ~48% general Stage-1 non-e180
    if n_e180_target > 0 and len(replay_e180_idx) > 0:
        p_e180 = rng.choice(
            replay_e180_idx, size=n_e180_target, replace=(n_e180_target > len(replay_e180_idx))
        ).astype(np.int64)
    else:
        p_e180 = np.zeros(0, dtype=np.int64)

    s2_plus_e180 = len(p_env) + len(p_ms) + len(p_tnp) + len(p_pub) + len(p_e180)
    n_rep_need = max(0, n_tot - s2_plus_e180)
    if n_rep_need > 0 and len(replay_non_e180_idx) > 0:
        p_rep = rng.choice(
            replay_non_e180_idx, size=n_rep_need, replace=(n_rep_need > len(replay_non_e180_idx))
        ).astype(np.int64)
    else:
        p_rep = np.zeros(0, dtype=np.int64)

    parts_all = [x for x in (p_env, p_ms, p_tnp, p_pub, p_e180, p_rep) if len(x) > 0]
    all_idx = np.concatenate(parts_all).astype(np.int64)
    rng.shuffle(all_idx)
    counts = {
        "enveda_np": int(len(p_env)),
        "metasci_timstof": int(len(p_ms)),
        "timstof_np_qtof_remapped": int(len(p_tnp)),
        "pub_np_unlocked": int(len(p_pub)),
        "stage2_total": int(len(p_env) + len(p_ms) + len(p_tnp) + len(p_pub)),
        "replay_e180": int(len(p_e180)),
        "replay_non_e180": int(len(p_rep)),
        "epoch_total": int(len(all_idx)),
    }
    return all_idx, counts


def train_stage(
    *,
    stage: str,
    init_ckpt: Path,
    pack_dir: Path,
    out_dir: Path,
    epochs: int,
    batch_size: int = 128,
    lr: float = 1.5e-4,
    min_lr: float = 2e-6,
    cond_emb_lr_mult: float = 4.0,
    cond_mlp_lr_mult: float = 2.0,
    node_edge_lr_mult: float = 1.0,
    weight_decay: float = 0.01,
    grad_clip: float = 2.0,
    ema_decay: float = 0.999,
    e180_frac: float = 0.22,
    stage2_frac: float = 0.30,
    nak_weight: float = 2.5,
    heavy_weight: float = 1.5,
    max_epoch_samples: int = 256000,
    max_val_samples: int = 20000,
    n_proc: int = 8,
    seed: int = 20261214,
    device_str: str = "cuda",
    use_amp: bool = True,
    max_smoke_mols: int = 0,
    verify_pack_sha: bool = True,
) -> dict[str, Any]:
    """Run Stage-1.5 cosine tail OR Stage-2 Real-timsTOF-NP fine-tuning from a `weights_only=True` checkpoint."""
    if stage not in ("stage15", "stage2"):
        raise ValueError(f"stage must be 'stage15' or 'stage2', got {stage!r}")
    if e180_frac > 0.25 + 1e-9:
        raise ValueError(f"e180_frac={e180_frac} violates strict <= 0.25 rule!")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pack_dir = Path(pack_dir)
    init_ckpt = Path(init_ckpt)
    if not init_ckpt.is_file():
        raise FileNotFoundError(f"Warm-start checkpoint not found: {init_ckpt}")

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device_str if (device_str != "cuda" or torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if stage == "stage2" and max_smoke_mols <= 0:
        pack_check = verify_stage2_pack(pack_dir, verify_sha256=verify_pack_sha)
        _log(
            f"Verified pack_stage2 (0 TIMS Bench / final_slice / exclude / CASMI): "
            f"{pack_check['counts']['unique_molecules']:,} mols, {pack_check['counts']['total_spectra']:,} spectra"
        )
    elif stage == "stage15" and max_smoke_mols <= 0 and (pack_dir / "manifest.json").is_file():
        man1 = json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
        if int(man1.get("casmi_files_read", -1)) != 0:
            raise ValueError("Stage-1 pack reports casmi_files_read != 0!")

    ckpt_in = torch.load(init_ckpt, map_location="cpu", weights_only=True)
    if not isinstance(ckpt_in, dict) or "config" not in ckpt_in:
        raise ValueError(f"Invalid warm-start FIORA-G3 checkpoint: {init_ckpt}")
    cfg_use = FioraG3Config(**dict(ckpt_in["config"]))
    sd_key = "ema_state_dict" if ckpt_in.get("ema_state_dict") is not None else "state_dict"
    init_meta = dict(ckpt_in.get("meta") or {})

    _log(
        f"[{stage}] Warm-starting from {init_ckpt.name} ({sd_key}, prev_ep={init_meta.get('epoch')}, "
        f"prev_step={init_meta.get('global_step')}) on device={device}..."
    )

    mols_df = pq.read_table(pack_dir / "molecules.parquet").to_pandas().sort_values("mol_idx").reset_index(drop=True)
    sp_npz = np.load(pack_dir / "spectra.npz")
    sp = {k: sp_npz[k].copy() for k in sp_npz.files}

    if max_smoke_mols > 0 and len(mols_df) > max_smoke_mols:
        # Deterministic smoke subset preserving both val/train and Stage-2 real timsTOF rows if present
        keep_ids = set(mols_df.loc[mols_df["is_val"].astype(bool), "mol_idx"].iloc[: max(8, max_smoke_mols // 5)].tolist())
        if stage == "stage2":
            for col in ("in_enveda_np", "in_metasci", "has_timstof_np", "in_pub_np_dev04"):
                if col in mols_df.columns:
                    keep_ids.update(mols_df.loc[mols_df[col].astype(bool), "mol_idx"].iloc[: max(4, max_smoke_mols // 8)].tolist())
        for mid in mols_df["mol_idx"].tolist():
            if len(keep_ids) >= max_smoke_mols:
                break
            keep_ids.add(int(mid))
        keep_sorted = sorted(keep_ids)
        old_to_new = {old: new for new, old in enumerate(keep_sorted)}
        mols_df = mols_df[mols_df["mol_idx"].isin(keep_ids)].sort_values("mol_idx").reset_index(drop=True)
        mols_df["mol_idx"] = np.arange(len(mols_df), dtype=np.int32)
        keep_s = np.isin(sp["mol_idx"], keep_sorted)
        s_idx = np.flatnonzero(keep_s)
        new_ptr = np.zeros(len(s_idx) + 1, dtype=np.int64)
        mz_parts, int_parts = [], []
        for ii, si in enumerate(s_idx):
            a, b = int(sp["peak_ptr"][si]), int(sp["peak_ptr"][si + 1])
            mz_parts.append(sp["peak_mz"][a:b])
            int_parts.append(sp["peak_int"][a:b])
            new_ptr[ii + 1] = new_ptr[ii] + (b - a)
        new_sp: dict[str, np.ndarray] = {
            "peak_ptr": new_ptr,
            "peak_mz": np.concatenate(mz_parts) if mz_parts else np.zeros(0, dtype=np.float32),
            "peak_int": np.concatenate(int_parts) if int_parts else np.zeros(0, dtype=np.float16),
        }
        for k, v in sp.items():
            if k in ("peak_ptr", "peak_mz", "peak_int"):
                continue
            arr = v[s_idx]
            if k == "mol_idx":
                arr = np.array([old_to_new[int(x)] for x in arr], dtype=np.int32)
            new_sp[k] = arr
        sp = new_sp
        _log(f"  [smoke] Subsampled to {len(mols_df)} mols, {len(sp['mol_idx'])} spectra")

    # Wave 25A timsTOF instrument hygiene in Stage-2: remap missing-CE pos-only `is_timstof_np` -> `QTOF (3)`
    n_remapped_qtof = 0
    if stage == "stage2" and "is_timstof_np" in sp:
        tnp_mask = sp["is_timstof_np"].astype(bool)
        if "is_enveda_np" in sp:
            tnp_mask = tnp_mask & (~sp["is_enveda_np"].astype(bool))
        if "is_metasci_timstof" in sp:
            tnp_mask = tnp_mask & (~sp["is_metasci_timstof"].astype(bool))
        n_remapped_qtof = int(tnp_mask.sum())
        sp["instrument"] = sp["instrument"].copy()
        sp["instrument"][tnp_mask] = np.int8(INSTRUMENT_TO_ID["QTOF"])
        _log(f"  [stage2 hygiene] Remapped {n_remapped_qtof:,} missing-CE GNPS timsTOF spectra -> QTOF (id=3)")

    mol_graphs = precompute_mol_graphs(
        mols_df["canonical_smiles"].astype(str).tolist(),
        n_proc=n_proc,
        max_frags=cfg_use.max_frags,
        max_spd=cfg_use.max_spd,
    )
    mol_n_frags = np.array([g.n_frags if g is not None else 0 for g in mol_graphs], dtype=np.int32)
    mol_mass_by_idx = np.array([g.mol_mass if g is not None else 0.0 for g in mol_graphs], dtype=np.float32)

    # Optional MetaSci zero-shot diagnostic (ONLY in Stage-1.5; Stage-2 trains on MetaSci so never evaluates it as zs!)
    ms_graphs, ms_sp, ms_nf = None, None, None
    if stage == "stage15" and (pack_dir / "metasci_zs.npz").is_file() and (pack_dir / "metasci_zs_molecules.parquet").is_file():
        ms_mols = pq.read_table(pack_dir / "metasci_zs_molecules.parquet").to_pandas().sort_values("mol_idx").reset_index(drop=True)
        ms_graphs = precompute_mol_graphs(
            ms_mols["canonical_smiles"].astype(str).tolist(),
            n_proc=1,
            max_frags=cfg_use.max_frags,
            max_spd=cfg_use.max_spd,
        )
        ms_nf = np.array([g.n_frags if g is not None else 0 for g in ms_graphs], dtype=np.int32)
        ms_npz = np.load(pack_dir / "metasci_zs.npz")
        ms_sp = {k: ms_npz[k].copy() for k in ms_npz.files}
        _log(f"  Loaded MetaSci zero-shot diagnostic: {len(ms_mols)} mols, {len(ms_sp['mol_idx'])} spectra")

    valid_spec = mol_n_frags[sp["mol_idx"]] > 0
    is_val = sp["is_val"].astype(bool)
    is_e180 = sp["is_e180"].astype(bool)
    train_mask = valid_spec & (~is_val)
    val_mask = valid_spec & is_val

    val_non_e180 = np.flatnonzero(val_mask & (~is_e180))
    val_all = np.flatnonzero(val_mask)

    sample_weights = compute_sample_weights(
        sp, mol_mass_by_idx, train_mask, nak_weight=nak_weight, heavy_weight=heavy_weight
    )
    na_id, k_id = ADDUCT_TO_ID["[M+Na]+"], ADDUCT_TO_ID["[M+K]+"]
    n_nak_tr = int((train_mask & ((sp["adduct"] == na_id) | (sp["adduct"] == k_id))).sum())
    n_heavy_tr = int((train_mask & (~is_e180) & (mol_mass_by_idx[sp["mol_idx"]] > 500.0)).sum())
    _log(f"  Sample weights: Na/K({nak_weight}x)={n_nak_tr:,} train specs, >500Da({heavy_weight}x)={n_heavy_tr:,} non-e180 train specs")

    if stage == "stage15":
        train_non_e180 = np.flatnonzero(train_mask & (~is_e180))
        train_e180 = np.flatnonzero(train_mask & is_e180)
    else:
        is_env = sp["is_enveda_np"].astype(bool) if "is_enveda_np" in sp else np.zeros_like(is_val)
        is_ms = sp["is_metasci_timstof"].astype(bool) if "is_metasci_timstof" in sp else np.zeros_like(is_val)
        is_tnp = sp["is_timstof_np"].astype(bool) if "is_timstof_np" in sp else np.zeros_like(is_val)
        is_pnp = sp["is_pub_np_unlocked"].astype(bool) if "is_pub_np_unlocked" in sp else np.zeros_like(is_val)
        is_s2_any = is_env | is_ms | is_tnp | is_pnp

        s2_enveda_idx = np.flatnonzero(train_mask & is_env)
        s2_metasci_idx = np.flatnonzero(train_mask & is_ms & (~is_env))
        s2_tnp_idx = np.flatnonzero(train_mask & is_tnp & (~is_env) & (~is_ms))
        s2_pubnp_idx = np.flatnonzero(train_mask & is_pnp & (~is_env) & (~is_ms) & (~is_tnp))
        s2_replay_non_e180 = np.flatnonzero(train_mask & (~is_e180) & (~is_s2_any))
        s2_replay_e180 = np.flatnonzero(train_mask & is_e180)
        _log(
            f"  Stage-2 pools: enveda_np={len(s2_enveda_idx):,}, metasci={len(s2_metasci_idx):,}, "
            f"timstof_np_qtof={len(s2_tnp_idx):,}, pub_np={len(s2_pubnp_idx):,}, "
            f"replay_non_e180={len(s2_replay_non_e180):,}, replay_e180={len(s2_replay_e180):,}"
        )

    # Initialize model from warm-start EMA weights & snapshot `init_snap` for relative health tracking!
    model = FioraG3Model(cfg_use).to(device)
    model.load_state_dict(ckpt_in[sd_key], strict=True)
    init_snap = snapshot_init_weights(model)
    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    param_groups = build_finetune_param_groups(
        model,
        lr=lr,
        cond_emb_lr_mult=cond_emb_lr_mult,
        cond_mlp_lr_mult=cond_mlp_lr_mult,
        node_edge_lr_mult=node_edge_lr_mult,
        weight_decay=weight_decay,
    )
    opt = torch.optim.AdamW(param_groups)
    n_params = sum(p.numel() for p in model.parameters())

    rng_est = np.random.default_rng(seed)
    if stage == "stage15":
        est_ep_len = len(
            _sample_epoch_indices(
                train_non_e180, train_e180, e180_frac=e180_frac, rng=rng_est,
                max_samples=(max_epoch_samples if max_epoch_samples > 0 else None),
            )
        )
    else:
        est_idx, est_counts = sample_stage2_epoch_indices(
            enveda_idx=s2_enveda_idx,
            metasci_idx=s2_metasci_idx,
            timstof_np_idx=s2_tnp_idx,
            pub_np_idx=s2_pubnp_idx,
            replay_non_e180_idx=s2_replay_non_e180,
            replay_e180_idx=s2_replay_e180,
            total_samples=max_epoch_samples,
            rng=rng_est,
            e180_frac=e180_frac,
            stage2_frac=stage2_frac,
        )
        est_ep_len = len(est_idx)
        _log(f"  Stage-2 epoch composition preview: {est_counts}")

    steps_per_ep = max(1, (est_ep_len + batch_size - 1) // batch_size)
    total_steps = max(1, epochs * steps_per_ep)
    warmup_steps = max(1, int(0.05 * total_steps))

    amp_ok = use_amp and device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_ok and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_ok and amp_dtype == torch.float16))
    pin_mem = device.type == "cuda"

    def _lr_for_step(st: int) -> float:
        if st < warmup_steps:
            return lr * float(st + 1) / float(warmup_steps)
        prog = min(1.0, float(st - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))

    # Epoch-0 baseline diagnostic before gradient steps
    val_non_0 = evaluate_split(model, val_non_e180, sp, mol_graphs, mol_n_frags, device=device, batch_size=batch_size, use_amp=amp_ok, max_samples=max_val_samples)
    ms_0 = (
        evaluate_split(model, np.arange(len(ms_sp["mol_idx"]), dtype=np.int64), ms_sp, ms_graphs, ms_nf, device=device, batch_size=64, use_amp=False, max_samples=len(ms_sp["mol_idx"]))
        if (ms_sp is not None and ms_graphs is not None and ms_nf is not None)
        else None
    )
    _log(
        f"[{stage}] Epoch 0 (init) | val_non_e180: loss={val_non_0['loss']:.4f} "
        f"cos={val_non_0['cos_sqrt_frag']:.4f} ent={val_non_0['ent_frag']:.4f} hyb={val_non_0['hybrid_frag']:.4f}"
        + (f" | metasci_zs={ms_0['hybrid_frag']:.4f}" if ms_0 else "")
    )

    tag_prefix = "fiora_g3_s15" if stage == "stage15" else "fiora_g3_s2"
    best_val_loss = float("inf")
    global_step = 0
    history: list[dict[str, Any]] = []
    peak_vram_gb = 0.0

    def _write_record(
        ckpt_path: Path,
        ep_num: int,
        val_non: dict[str, float],
        val_all_m: dict[str, float],
        ms_m: dict[str, float] | None,
        tr_m: dict[str, float],
    ) -> dict[str, Any]:
        health = compute_model_health(model, init_snap)
        mh_failures = MH.check_record(health)
        rec = {
            **health,
            "schema_version": model.cfg.schema_version,
            "stage": stage,
            "init_checkpoint": init_ckpt.name,
            "checkpoint": ckpt_path.name,
            "epoch": ep_num,
            "global_step": global_step,
            "n_params": n_params,
            "train_metrics": tr_m,
            "val_metrics": val_non,
            "val_all_metrics": val_all_m,
            "metasci_zs_diagnostic": ms_m,
            "model_health_pass": len(mh_failures) == 0,
            "model_health_failures": mh_failures,
        }
        ckpt_path.with_suffix(".record.json").write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
        return rec

    for ep_num in range(1, epochs + 1):
        t_ep = time.time()
        rng_ep = np.random.default_rng(seed + ep_num * 9973)
        ep_mix_counts: dict[str, int] | None = None
        if stage == "stage15":
            ep_idx = _sample_epoch_indices(
                train_non_e180, train_e180, e180_frac=e180_frac, rng=rng_ep,
                max_samples=(max_epoch_samples if max_epoch_samples > 0 else None),
            )
        else:
            ep_idx, ep_mix_counts = sample_stage2_epoch_indices(
                enveda_idx=s2_enveda_idx,
                metasci_idx=s2_metasci_idx,
                timstof_np_idx=s2_tnp_idx,
                pub_np_idx=s2_pubnp_idx,
                replay_non_e180_idx=s2_replay_non_e180,
                replay_e180_idx=s2_replay_e180,
                total_samples=max_epoch_samples,
                rng=rng_ep,
                e180_frac=e180_frac,
                stage2_frac=stage2_frac,
            )

        batches = _make_length_bucketed_batches(ep_idx, sp["mol_idx"], mol_n_frags, batch_size, rng_ep)
        model.train()
        tr_loss = 0.0
        tr_cos = 0.0
        tr_ent = 0.0
        tr_n = 0

        if device.type == "cuda" and ep_num == 1:
            torch.cuda.reset_peak_memory_stats(device)

        def _prep_b(bi_idx: int):
            return _collate_train_batch(
                batches[bi_idx],
                sp,
                mol_graphs,
                max_spd=cfg_use.max_spd,
                rng=np.random.default_rng(seed + ep_num * 1000003 + bi_idx * 97),
                adduct_drop=0.05,
                inst_drop=0.15,
                ce_drop=0.15,
                sample_weights=sample_weights,
                pin_memory=pin_mem,
            )

        with ThreadPoolExecutor(max_workers=2) as pre:
            futs: list[Any] = [None] * len(batches)
            for k_pre in range(min(3, len(batches))):
                futs[k_pre] = pre.submit(_prep_b, k_pre)

            for bi in range(len(batches)):
                nxt = bi + 3
                if nxt < len(batches):
                    futs[nxt] = pre.submit(_prep_b, nxt)
                pack_b = futs[bi].result()
                futs[bi] = None
                if pack_b is None:
                    continue
                cpu_b, tmz, tint, tval, sw = pack_b

                cur_lr = _lr_for_step(global_step)
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr * float(pg.get("lr_mult", 1.0))

                b = batch_to_device(cpu_b, device)
                tmz_d = tmz.to(device, non_blocking=pin_mem)
                tint_d = tint.to(device, non_blocking=pin_mem)
                tval_d = tval.to(device, non_blocking=pin_mem)
                sw_d = sw.to(device, non_blocking=pin_mem)
                opt.zero_grad(set_to_none=True)
                if amp_ok:
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                        out = model(b)
                    loss, m_step = compute_spectral_loss(
                        out, tmz_d, tint_d, tval_d, sample_weight=sw_d
                    )
                    if scaler.is_enabled():
                        scaler.scale(loss).backward()
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                        scaler.step(opt)
                        scaler.update()
                    else:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                        opt.step()
                else:
                    out = model(b)
                    loss, m_step = compute_spectral_loss(
                        out, tmz_d, tint_d, tval_d, sample_weight=sw_d
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    opt.step()

                if device.type == "cuda" and ep_num == 1 and bi < 5:
                    alloc_gb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
                    peak_vram_gb = max(peak_vram_gb, alloc_gb)
                    _log(
                        f"  [VRAM] [{stage}] ep {ep_num:02d} batch {bi+1}/5 "
                        f"(bs={b['batch_size']}, n_max={b['n_max']}, f_max={b['f_max']}) peak_vram={alloc_gb:.2f} GB"
                    )

                global_step += 1
                with torch.no_grad():
                    cur_decay = min(ema_decay, (1.0 + global_step) / (10.0 + global_step))
                    for k_sd, v_sd in model.state_dict().items():
                        if v_sd.is_floating_point():
                            ema_state[k_sd].mul_(cur_decay).add_(v_sd.detach(), alpha=1.0 - cur_decay)
                        else:
                            ema_state[k_sd].copy_(v_sd.detach())

                bs_i = int(b["batch_size"])
                tr_loss += m_step["loss"] * bs_i
                tr_cos += m_step["cos_sqrt_frag"] * bs_i
                tr_ent += m_step["ent_frag"] * bs_i
                tr_n += bs_i

                if (bi + 1) % max(1, min(500, len(batches) // 4 or 1)) == 0 or (bi + 1) == len(batches):
                    _log(
                        f"  [{stage}] ep {ep_num:02d} [{bi+1:4d}/{len(batches)}] "
                        f"loss={tr_loss/max(1,tr_n):.4f} cos={tr_cos/max(1,tr_n):.4f} "
                        f"ent={tr_ent/max(1,tr_n):.4f} lr={cur_lr:.2e} ({time.time()-t_ep:.1f}s)"
                    )

        tr_m = {
            "loss": round(tr_loss / max(1, tr_n), 5),
            "cos_sqrt_frag": round(tr_cos / max(1, tr_n), 5),
            "ent_frag": round(tr_ent / max(1, tr_n), 5),
            "n_samples": int(tr_n),
            "e180_frac": float(e180_frac),
            "stage2_mix": ep_mix_counts,
        }

        # Evaluate EMA weights on validation sets
        raw_backup = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema_state, strict=True)
        val_non = evaluate_split(model, val_non_e180, sp, mol_graphs, mol_n_frags, device=device, batch_size=batch_size, use_amp=amp_ok, max_samples=max_val_samples)
        val_all_m = evaluate_split(model, val_all, sp, mol_graphs, mol_n_frags, device=device, batch_size=batch_size, use_amp=amp_ok, max_samples=max_val_samples)
        ms_m = (
            evaluate_split(model, np.arange(len(ms_sp["mol_idx"]), dtype=np.int64), ms_sp, ms_graphs, ms_nf, device=device, batch_size=64, use_amp=False, max_samples=len(ms_sp["mol_idx"]))
            if (ms_sp is not None and ms_graphs is not None and ms_nf is not None)
            else None
        )
        model.load_state_dict({k: v.to(device) for k, v in raw_backup.items()}, strict=True)

        health_now = compute_model_health(model, init_snap)
        mh_fail_now = MH.check_record(health_now)
        min_rel = min(health_now["rel_l2"].values()) if health_now["rel_l2"] else 0.0

        ep_rec = {
            "epoch": ep_num,
            "global_step": global_step,
            "elapsed_s": round(time.time() - t_ep, 1),
            "train": tr_m,
            "val_non_e180": val_non,
            "val_all": val_all_m,
            "metasci_zs": ms_m,
            "min_rel_l2": round(float(min_rel), 6),
            "model_health_pass": len(mh_fail_now) == 0,
            "model_health_failures": mh_fail_now,
        }
        history.append(ep_rec)

        meta_save = {
            "stage": stage,
            "init_checkpoint": init_ckpt.name,
            "epoch": ep_num,
            "global_step": global_step,
            "val_metrics": val_non,
            "metasci_zs": ms_m,
            "best_val_loss": min(best_val_loss, float(val_non["loss"])),
            "history": history,
        }

        last_path = out_dir / f"{tag_prefix}_last.pt"
        save_checkpoint(last_path, model, ema_state=ema_state, meta=meta_save)
        _write_record(last_path, ep_num, val_non, val_all_m, ms_m, tr_m)

        # In Stage-2 save every epoch (ep1..3) just like w25a; in Stage-1.5 save best + last
        if stage == "stage2":
            ep_p = out_dir / f"{tag_prefix}_ep{ep_num:02d}.pt"
            save_checkpoint(ep_p, model, ema_state=ema_state, meta=meta_save)
            _write_record(ep_p, ep_num, val_non, val_all_m, ms_m, tr_m)

        is_best = float(val_non["loss"]) < best_val_loss
        if is_best:
            best_val_loss = float(val_non["loss"])
            best_path = out_dir / f"{tag_prefix}_best.pt"
            save_checkpoint(best_path, model, ema_state=ema_state, meta=meta_save)
            _write_record(best_path, ep_num, val_non, val_all_m, ms_m, tr_m)

        _log(
            f"[{stage}] Epoch {ep_num:02d}/{epochs} done in {ep_rec['elapsed_s']:.1f}s | "
            f"val_non_e180: loss={val_non['loss']:.4f} cos={val_non['cos_sqrt_frag']:.4f} "
            f"ent={val_non['ent_frag']:.4f} hyb={val_non['hybrid_frag']:.4f}"
            + (f" | metasci_zs={ms_m['hybrid_frag']:.4f}" if ms_m else "")
            + f" | min_rel_l2={min_rel:.4f} health={'PASS' if not mh_fail_now else 'FAIL'}"
            + (" *BEST*" if is_best else "")
        )

    summary = {
        "schema_version": f"w29a_{stage}_train_summary/v1",
        "stage": stage,
        "init_checkpoint": str(init_ckpt),
        "pack_dir": str(pack_dir),
        "n_params": n_params,
        "epochs": epochs,
        "global_step": global_step,
        "best_val_loss": round(best_val_loss, 5),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "n_remapped_timstof_np_to_qtof": n_remapped_qtof,
        "nak_weight": float(nak_weight),
        "heavy_weight": float(heavy_weight),
        "init_val_non_e180": val_non_0,
        "init_metasci_zs": ms_0,
        "final_model_health_pass": bool(history[-1]["model_health_pass"]) if history else False,
        "final_min_rel_l2": history[-1]["min_rel_l2"] if history else 0.0,
        "history": history,
    }
    sum_path = out_dir / f"train_summary_{'s15' if stage == 'stage15' else 's2'}.json"
    sum_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train FIORA-G3 Stage-1.5 cosine tail or Stage-2 Real-timsTOF-NP fine-tune.")
    ap.add_argument("--stage", choices=("stage15", "stage2"), required=True)
    ap.add_argument("--init-ckpt", type=Path, required=True)
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=0, help="Defaults to 8 (stage15) or 3 (stage2).")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.0, help="Defaults to 1.5e-4 (stage15) or 8e-5 (stage2).")
    ap.add_argument("--min-lr", type=float, default=0.0, help="Defaults to 2e-6 (stage15) or 8e-6 (stage2).")
    ap.add_argument("--cond-emb-lr-mult", type=float, default=0.0, help="Defaults to 4.0 (stage15) or 5.0 (stage2).")
    ap.add_argument("--cond-mlp-lr-mult", type=float, default=0.0, help="Defaults to 2.0 (stage15) or 2.5 (stage2).")
    ap.add_argument("--node-edge-lr-mult", type=float, default=0.0, help="Defaults to 1.0 (stage15) or 2.5 (stage2).")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--ema-decay", type=float, default=0.0, help="Defaults to 0.999 (stage15) or 0.997 (stage2).")
    ap.add_argument("--e180-frac", type=float, default=0.22)
    ap.add_argument("--stage2-frac", type=float, default=0.30)
    ap.add_argument("--nak-weight", type=float, default=2.5)
    ap.add_argument("--heavy-weight", type=float, default=1.5)
    ap.add_argument("--max-epoch-samples", type=int, default=256000)
    ap.add_argument("--max-val-samples", type=int, default=20000)
    ap.add_argument("--n-proc", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--max-smoke-mols", type=int, default=0)
    ap.add_argument("--skip-pack-sha", action="store_true")
    args = ap.parse_args(argv)

    is_s2 = args.stage == "stage2"
    train_stage(
        stage=args.stage,
        init_ckpt=args.init_ckpt,
        pack_dir=args.pack,
        out_dir=args.out,
        epochs=args.epochs if args.epochs > 0 else (3 if is_s2 else 8),
        batch_size=args.batch_size,
        lr=args.lr if args.lr > 0 else (8e-5 if is_s2 else 1.5e-4),
        min_lr=args.min_lr if args.min_lr > 0 else (8e-6 if is_s2 else 2e-6),
        cond_emb_lr_mult=args.cond_emb_lr_mult if args.cond_emb_lr_mult > 0 else (5.0 if is_s2 else 4.0),
        cond_mlp_lr_mult=args.cond_mlp_lr_mult if args.cond_mlp_lr_mult > 0 else (2.5 if is_s2 else 2.0),
        node_edge_lr_mult=args.node_edge_lr_mult if args.node_edge_lr_mult > 0 else (2.5 if is_s2 else 1.0),
        weight_decay=args.weight_decay,
        ema_decay=args.ema_decay if args.ema_decay > 0 else (0.997 if is_s2 else 0.999),
        e180_frac=args.e180_frac,
        stage2_frac=args.stage2_frac,
        nak_weight=args.nak_weight,
        heavy_weight=args.heavy_weight,
        max_epoch_samples=args.max_epoch_samples,
        max_val_samples=args.max_val_samples,
        n_proc=args.n_proc,
        seed=args.seed,
        device_str=args.device,
        use_amp=(not args.no_amp),
        max_smoke_mols=args.max_smoke_mols,
        verify_pack_sha=(not args.skip_pack_sha),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
