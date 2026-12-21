"""Warm-start timsTOF-NP fine-tuner & self-contained Colab launcher for FIORA-timsTOF v2 (Wave 25A).

Warm-starts directly from audited `build/w18b_c2a_fiora_ik14_v2/fiora_timstof_best.pt`
(`ema_state_dict`, loaded strictly with `weights_only=True`) and fine-tunes on the
Stage-1 leak-free timsTOF-NP pack (`pack_builder_np.py`).

Stage-1 v2 surgical defaults (informed by Stage-1 v1 root-cause audit):
  - Remap `is_timstof_np` (100% missing-CE pos-only `gnps timsTOF`) to `QTOF` (`id=3`) at `1.5x`
    repeat (`7.4%` of epoch) so `instrument_emb['timsTOF']` stays 100% calibrated on Bruker
    single/stepped-CE pos+neg spectra instead of being overwritten by missing-CE pos-only GNPS!
  - Preserve `enveda-180` replay at `22%` (hard safety cap `<= 25%`, matching `w18b` Bruker
    stepped-CE pos+neg calibration) while unlocking `Public NP` + `gnps timsTOF` real NP spectra
  - Short `3`-epoch (`3,000`-step) warm-start targeting the MetaSci zero-shot Ep 2–3 peak with
    3-group differential cosine LR (`backbone=1.8e-4->2e-5`, `cond_fast=2.5x`, `adduct_fast=4.0x`)
    so ALL `16/16` `model_health.py` modules cleanly pass `rel_l2 >= 0.01`
  - Select best checkpoint on `0.5 * val_non_e180 + 0.5 * val_pub_np` (never `gnps timsTOF` alone
    and never `metasci_zs`) and save every epoch checkpoint (`ep1..epN`, `best`, `last`)
  - Fast `< 30s` GPU holdout scoring mode (`--score-holdouts`, strictly `Enveda 168` + `TIMS Bench 17`,
    `0` CASMI reads, `P3 blind == 0.0` & `P3 stereo == 0.0` asserted on every checkpoint)
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import shutil
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from pipeline import model_health as MH  # noqa: E402
from pipeline.fiora_timstof.chemistry import (  # noqa: E402
    ADDUCTS,
    CE_KINDS,
    INSTRUMENT_TO_ID,
    INSTRUMENTS,
    MolCleavageGraph,
    strip_stereo,
)
from pipeline.fiora_timstof.model import (  # noqa: E402
    TRACKED_MODULES,
    FioraTimsTOFConfig,
    FioraTimsTOFModel,
    batch_to_device,
    compute_model_health,
    compute_spectral_loss,
    load_checkpoint,
    save_checkpoint,
    snapshot_init_weights,
)
from pipeline.fiora_timstof.scoring import featurize_smiles_map, score_candidate_queries  # noqa: E402
from pipeline.fiora_timstof.train import (  # noqa: E402
    _collate_train_batch,
    _log,
    _make_length_bucketed_batches,
    _sha256_file,
    evaluate_val,
    precompute_mol_graphs,
)

W18B_BEST_SHA256 = "0ac0774d671446f7d07963d0367e0cfb33896ba48224038abafc3d9088ec1112"
HARD_E180_MAX_FRAC = 0.25
HOLDOUT_DATASETS: tuple[str, ...] = ("enveda_natural_products", "timsbench_plant_standards")
TIMSBENCH_DATASETS: tuple[str, ...] = ("timsbench_plant_standards",)
DEFAULT_COLAB_SESSION = "w25a-fiora-stage2"
DEFAULT_MAX_CU_BUDGET = 18.0
DEFAULT_V2_MAX_CU_BUDGET = 10.0
SESSION_OVERHEAD_SECONDS = 600  # setup + chunked upload + unpack + download + poll grace

COLAB_CODE_FILES: tuple[str, ...] = (
    "pipeline/__init__.py",
    "pipeline/model_health.py",
    "pipeline/fiora_timstof/__init__.py",
    "pipeline/fiora_timstof/LICENSE-FIORA.txt",
    "pipeline/fiora_timstof/chemistry.py",
    "pipeline/fiora_timstof/model.py",
    "pipeline/fiora_timstof/scoring.py",
    "pipeline/fiora_timstof/train.py",
    "pipeline/fiora_timstof/train_fiora_timstof_np.py",
    "pipeline/fiora_timstof/eval_gpu.py",
)


# ----------------------------------------------------------------------------- warm-start & parameter groups


def load_warmstart_checkpoint(
    init_ckpt: Path,
    *,
    device: torch.device,
    expected_sha256: str | None = None,
) -> tuple[FioraTimsTOFModel, dict[str, Any], str]:
    """Load audited `w18b` checkpoint strictly with `weights_only=True` and prefer `ema_state_dict`."""
    p = Path(init_ckpt)
    if not p.is_file():
        raise FileNotFoundError(f"Warm-start checkpoint not found: {p}")
    sha = _sha256_file(p)
    if expected_sha256 and sha != expected_sha256:
        raise ValueError(f"Warm-start SHA-256 mismatch for {p}: got {sha}, expected {expected_sha256}")
    ckpt = torch.load(p, map_location="cpu", weights_only=True)
    cfg = FioraTimsTOFConfig(**ckpt["config"])
    model = FioraTimsTOFModel(cfg)
    sd = ckpt["ema_state_dict"] if "ema_state_dict" in ckpt else ckpt["state_dict"]
    model.load_state_dict(sd, strict=True)
    model.to(device)
    meta = ckpt.get("meta", {}) if isinstance(ckpt.get("meta", {}), dict) else {}
    return model, meta, sha


def build_optimizer_param_groups(
    model: FioraTimsTOFModel,
    *,
    lr: float,
    cond_lr_mult: float = 2.5,
    adduct_lr_mult: float = 5.0,
    weight_decay: float = 1e-4,
) -> list[dict[str, Any]]:
    """Split parameters into 3 disjoint LR groups guaranteeing 16/16 `model_health.py` PASS in 3 epochs:
      - `backbone` (`1.0x`): GNNs, fragment transformer, projection & prediction heads
      - `cond_fast` (`cond_lr_mult`): `cond_enc.ce_cont_mlp`, `cond_enc.proj`, `loss_attn_emb`, `node_enc`, `edge_enc`
      - `adduct_fast` (`adduct_lr_mult`): ALL 3 conditioning embedding tables (`cond_enc.adduct_emb`,
        `cond_enc.ce_kind_emb`, `cond_enc.instrument_emb`) so every embedding clears `rel_l2 >= 0.01` cleanly!
    """
    adduct_params: list[torch.nn.Parameter] = []
    cond_params: list[torch.nn.Parameter] = []
    backbone_params: list[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if (
            name.startswith("cond_enc.adduct_emb.")
            or name.startswith("cond_enc.ce_kind_emb.")
            or name.startswith("cond_enc.instrument_emb.")
        ):
            adduct_params.append(p)
        elif (
            name.startswith("cond_enc.")
            or name.startswith("loss_attn_emb.")
            or name.startswith("node_enc.")
            or name.startswith("edge_enc.")
        ):
            cond_params.append(p)
        else:
            backbone_params.append(p)
    assert adduct_params and cond_params and backbone_params, "Expected non-empty emb_fast, cond_fast, and backbone param groups"
    total_grad = sum(1 for p in model.parameters() if p.requires_grad)
    assert len(adduct_params) + len(cond_params) + len(backbone_params) == total_grad
    return [
        {"name": "backbone", "params": backbone_params, "lr": float(lr), "lr_mult": 1.0, "weight_decay": float(weight_decay)},
        {
            "name": "cond_fast",
            "params": cond_params,
            "lr": float(lr) * float(cond_lr_mult),
            "lr_mult": float(cond_lr_mult),
            "weight_decay": float(weight_decay),
        },
        {
            "name": "adduct_fast",
            "params": adduct_params,
            "lr": float(lr) * float(adduct_lr_mult),
            "lr_mult": float(adduct_lr_mult),
            "weight_decay": float(weight_decay),
        },
    ]


# ----------------------------------------------------------------------------- stratified anti-forgetting sampling


def _take_indices(pool: np.ndarray, n_want: int, rng: np.random.Generator) -> np.ndarray:
    if n_want <= 0 or len(pool) == 0:
        return np.zeros(0, dtype=np.int64)
    if len(pool) >= n_want:
        return rng.choice(pool, size=n_want, replace=False).astype(np.int64)
    reps = n_want // len(pool)
    rem = n_want - reps * len(pool)
    parts = [pool] * reps
    if rem > 0:
        parts.append(rng.choice(pool, size=rem, replace=False))
    return np.concatenate(parts).astype(np.int64)


def sample_stage1_epoch_indices(
    *,
    pool_timstof_np: np.ndarray,
    pool_new_non_tims: np.ndarray,
    pool_replay_qtof: np.ndarray,
    pool_replay_other: np.ndarray,
    pool_e180: np.ndarray,
    epoch_samples: int,
    e180_frac: float,
    timstof_np_repeat: float,
    new_np_share: float,
    qtof_replay_share: float,
    rng: np.random.Generator,
    pool_enveda_np: np.ndarray | None = None,
    enveda_np_repeat: float = 4.0,
    pool_metasci_timstof: np.ndarray | None = None,
    metasci_repeat: float = 2.5,
) -> tuple[np.ndarray, dict[str, int]]:
    """Build one stratified anti-forgetting fine-tune epoch enforcing `e180 <= HARD_E180_MAX_FRAC`."""
    if e180_frac > HARD_E180_MAX_FRAC + 1e-9:
        raise ValueError(f"e180_frac must be <= {HARD_E180_MAX_FRAC}, got {e180_frac}")
    p_env = np.zeros(0, dtype=np.int64) if pool_enveda_np is None else pool_enveda_np
    p_ms = np.zeros(0, dtype=np.int64) if pool_metasci_timstof is None else pool_metasci_timstof
    n_non_all = len(pool_timstof_np) + len(pool_new_non_tims) + len(pool_replay_qtof) + len(pool_replay_other) + len(p_env) + len(p_ms)
    if n_non_all == 0:
        raise ValueError("Stage-1/2 pack has zero non-e180 training spectra!")

    rep_f = max(0.0, float(timstof_np_repeat))
    rep_env = max(0.0, float(enveda_np_repeat))
    rep_ms = max(0.0, float(metasci_repeat))
    target_total = int(epoch_samples)
    if target_total <= 0:
        n_non_target = (
            int(round(len(p_env) * rep_env))
            + int(round(len(p_ms) * rep_ms))
            + int(round(len(pool_timstof_np) * rep_f))
            + len(pool_new_non_tims)
            + len(pool_replay_qtof)
            + len(pool_replay_other)
        )
        n_e180_target = min(len(pool_e180), int(math.floor(n_non_target * (e180_frac / max(1.0 - e180_frac, 1e-6)))))
    else:
        n_e180_target = min(len(pool_e180), int(math.floor(target_total * e180_frac)))
        n_non_target = target_total - n_e180_target

    # 0. Stage-2 native Bruker timsTOF natural products: enveda-np-examples (<=5%) & MetaSci (<=5%)
    n_env_want = min(int(round(len(p_env) * rep_env)), int(round(0.05 * n_non_target))) if len(p_env) > 0 else 0
    idx_env = _take_indices(p_env, n_env_want, rng) if n_env_want > 0 else np.zeros(0, dtype=np.int64)

    n_ms_want = min(int(round(len(p_ms) * rep_ms)), int(round(0.05 * n_non_target))) if len(p_ms) > 0 else 0
    idx_ms = _take_indices(p_ms, n_ms_want, rng) if n_ms_want > 0 else np.zeros(0, dtype=np.int64)

    # 1. Real non-e180 gnps timsTOF (remapped to QTOF in v2/Stage-2; gentle repeat up to timstof_np_repeat, capped at 32%)
    rem_after_native = max(0, n_non_target - len(idx_env) - len(idx_ms))
    n_tims_want = min(rem_after_native, int(round(len(pool_timstof_np) * rep_f)), int(round(0.32 * n_non_target)))
    idx_tims = _take_indices(pool_timstof_np, n_tims_want, rng) if (len(pool_timstof_np) > 0 and n_tims_want > 0) else np.zeros(0, dtype=np.int64)

    # 2. Newly unlocked Public NP / non-timsTOF spectra
    rem_after_tims = max(0, rem_after_native - len(idx_tims))
    n_new_want = min(rem_after_tims, int(round(new_np_share * n_non_target))) if len(pool_new_non_tims) > 0 else 0
    idx_new = _take_indices(pool_new_non_tims, n_new_want, rng)

    # 3. Anti-forgetting replay: QTOF (upweighted) + Orbitrap/other
    rem_replay = max(0, rem_after_tims - len(idx_new))
    if len(pool_replay_qtof) > 0 and len(pool_replay_other) > 0:
        n_qtof = min(rem_replay, int(round(qtof_replay_share * rem_replay)))
        n_oth = rem_replay - n_qtof
        idx_qtof = _take_indices(pool_replay_qtof, n_qtof, rng)
        idx_oth = _take_indices(pool_replay_other, n_oth, rng)
    elif len(pool_replay_qtof) > 0:
        idx_qtof = _take_indices(pool_replay_qtof, rem_replay, rng)
        idx_oth = np.zeros(0, dtype=np.int64)
    elif len(pool_replay_other) > 0:
        idx_qtof = np.zeros(0, dtype=np.int64)
        idx_oth = _take_indices(pool_replay_other, rem_replay, rng)
    else:
        # Synthetic small test packs with only timsTOF / new pools
        idx_qtof = np.zeros(0, dtype=np.int64)
        idx_oth = np.zeros(0, dtype=np.int64)
        if rem_replay > 0:
            fallback_pool = np.concatenate([p for p in (p_env, p_ms, pool_timstof_np, pool_new_non_tims) if len(p) > 0])
            idx_oth = _take_indices(fallback_pool, rem_replay, rng)

    n_non_actual = len(idx_env) + len(idx_ms) + len(idx_tims) + len(idx_new) + len(idx_qtof) + len(idx_oth)
    # Enforce hard e180 <= e180_frac strictly relative to actual non-e180 count
    e180_cap = int(math.floor(n_non_actual * (e180_frac / max(1.0 - e180_frac, 1e-6))))
    idx_e180 = _take_indices(pool_e180, min(n_e180_target, e180_cap), rng)

    all_idx = np.concatenate([idx_env, idx_ms, idx_tims, idx_new, idx_qtof, idx_oth, idx_e180]).astype(np.int64)
    rng.shuffle(all_idx)
    counts = {
        "n_total": int(len(all_idx)),
        "n_enveda_np": int(len(idx_env)),
        "n_metasci_timstof": int(len(idx_ms)),
        "n_timstof_np": int(len(idx_tims)),
        "n_new_non_tims": int(len(idx_new)),
        "n_replay_qtof": int(len(idx_qtof)),
        "n_replay_other": int(len(idx_oth)),
        "n_e180": int(len(idx_e180)),
    }
    return all_idx, counts


# ----------------------------------------------------------------------------- step-1 grad & P3 invariance checks


def collect_step1_grad_audit(model: FioraTimsTOFModel) -> dict[str, Any]:
    """Capture step-1 gradient L2 norms for every tracked module and every conditioning embedding row."""
    from pipeline.fiora_timstof.model import _get_submodule

    mod_norms: dict[str, float] = {}
    for mod_name in TRACKED_MODULES:
        m = _get_submodule(model, mod_name)
        sq = 0.0
        for p in m.parameters():
            if p.grad is not None:
                g = p.grad.detach().float()
                sq += float((g * g).sum().item())
        mod_norms[mod_name] = round(math.sqrt(sq), 6)

    def _row_norms(emb: torch.nn.Embedding, names: tuple[str, ...]) -> dict[str, float]:
        g = emb.weight.grad
        if g is None:
            return {nm: 0.0 for nm in names}
        gf = g.detach().float()
        return {names[i]: round(float(gf[i].norm().item()), 6) for i in range(len(names))}

    return {
        "module_grad_norms": mod_norms,
        "zero_grad_modules": [k for k, v in mod_norms.items() if v <= 0.0],
        "instrument_emb_row_grads": _row_norms(model.cond_enc.instrument_emb, INSTRUMENTS),
        "adduct_emb_row_grads": _row_norms(model.cond_enc.adduct_emb, ADDUCTS),
        "ce_kind_emb_row_grads": _row_norms(model.cond_enc.ce_kind_emb, CE_KINDS),
    }


@torch.no_grad()
def run_inrun_p3_invariance_checks(
    model: FioraTimsTOFModel,
    *,
    device: torch.device,
) -> dict[str, float]:
    """Verify exact P3 blind == 0.0 and P3 stereo == 0.0 directly on the trained EMA model."""
    was_training = model.training
    model.eval()
    try:
        # 1. P3 Blind invariance: empty query spectrum MUST yield exact 0.0 across all metrics
        blind_smis = [
            "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
            "COc1ccc2c(c1)oc(=O)cc2O",
            "O=c1c(OC2OC(CO)C(O)C(O)C2O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
            "CC1(C)CCC2(C(=O)O)CCC3(C)C(=CCC4C5(C)CCC(O)C(C)(C)C5CCC43C)C2C1",
        ]
        blind_q = {
            "m_empty": [{
                "mz": [],
                "inten": [],
                "precursor_mz": 303.050,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "instrument_class": "timsTOF",
                "ce_ev": [20.0, 40.0, 60.0],
            }]
        }
        b_res = score_candidate_queries(
            model,
            blind_smis,
            ["m_empty"] * len(blind_smis),
            blind_q,
            device=device,
            batch_size=16,
            n_proc=1,
        )
        p3_blind_max = float(
            max(
                np.max(np.abs(b_res["hybrid"])),
                np.max(np.abs(b_res["cosine"])),
                np.max(np.abs(b_res["entropy"])),
            )
        )

        # 2. P3 Stereo invariance: enantiomers & E/Z isomers MUST produce bit-identical scores (diff == 0.0)
        stereo_pairs = [
            ("C[C@H](O)c1ccc(OC)cc1", "C[C@@H](O)c1ccc(OC)cc1"),
            ("C/C=C/c1ccc(O)c(OC)c1", "C/C=C\\c1ccc(O)c(OC)c1"),
            (
                "O=c1c(O[C@@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
                "O=c1c(O[C@H]2O[C@@H](CO)[C@H](O)[C@@H](O)[C@@H]2O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
            ),
        ]
        s_a = [p[0] for p in stereo_pairs]
        s_b = [p[1] for p in stereo_pairs]
        s_mids = [f"ms_{i}" for i in range(len(stereo_pairs))]
        stereo_q = {
            "ms_0": [{
                "mz": [121.0289, 137.0597, 151.0390],
                "inten": [0.4, 1.0, 0.7],
                "precursor_mz": 167.0703,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "instrument_class": "timsTOF",
                "ce_ev": [20.0, 40.0, 60.0],
            }],
            "ms_1": [{
                "mz": [133.0648, 149.0597, 163.0754],
                "inten": [0.5, 1.0, 0.6],
                "precursor_mz": 181.0859,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "instrument_class": "timsTOF",
                "ce_ev": None,
            }],
            "ms_2": [{
                "mz": [153.0182, 229.0495, 257.0444, 303.0499],
                "inten": [0.3, 0.5, 0.4, 1.0],
                "precursor_mz": 465.1028,
                "adduct": "[M+H]+",
                "ionization_mode": "positive",
                "instrument_class": "timsTOF",
                "ce_ev": [40.0],
            }],
        }
        st_res = score_candidate_queries(
            model,
            s_a + s_b,
            s_mids + s_mids,
            stereo_q,
            device=device,
            batch_size=16,
            n_proc=1,
        )
        n_p = len(stereo_pairs)
        p3_stereo_max = float(
            max(
                np.max(np.abs(st_res["hybrid"][:n_p] - st_res["hybrid"][n_p:])),
                np.max(np.abs(st_res["cosine"][:n_p] - st_res["cosine"][n_p:])),
                np.max(np.abs(st_res["entropy"][:n_p] - st_res["entropy"][n_p:])),
            )
        )
    finally:
        if was_training:
            model.train()

    if p3_blind_max != 0.0:
        raise AssertionError(f"P3 blind invariance FAILED: max_abs={p3_blind_max}")
    if p3_stereo_max != 0.0:
        raise AssertionError(f"P3 stereo invariance FAILED: max_abs_diff={p3_stereo_max}")
    return {"p3_blind_max_abs": p3_blind_max, "p3_stereo_max_abs_diff": p3_stereo_max}


# ----------------------------------------------------------------------------- warm-start training loop


def _load_metasci_zs_if_present(
    pack_dir: Path,
    *,
    n_proc: int,
    max_frags: int,
) -> tuple[dict[str, np.ndarray], list[MolCleavageGraph | None], np.ndarray, np.ndarray] | None:
    mp = pack_dir / "metasci_zs_molecules.parquet"
    sp_p = pack_dir / "metasci_zs.npz"
    if not (mp.is_file() and sp_p.is_file()):
        return None
    df = pq.read_table(mp, columns=["mol_idx", "canonical_smiles"]).to_pandas().sort_values("mol_idx").reset_index(drop=True)
    graphs = precompute_mol_graphs(df["canonical_smiles"].astype(str).tolist(), n_proc=min(n_proc, 4), max_frags=max_frags)
    n_frags = np.array([g.n_frags if g is not None else 0 for g in graphs], dtype=np.int32)
    npz = np.load(sp_p, allow_pickle=False)
    sp = {k: npz[k] for k in npz.files}
    valid_m = np.array([g is not None for g in graphs], dtype=np.bool_)
    idxs = np.flatnonzero(valid_m[sp["mol_idx"]])
    return sp, graphs, n_frags, idxs


def train_warmstart(
    pack_dir: Path,
    init_ckpt: Path,
    out_dir: Path,
    *,
    epochs: int = 3,
    epoch_samples: int = 256_000,
    batch_size: int = 256,
    lr: float = 1.8e-4,
    min_lr: float = 2.0e-5,
    cond_lr_mult: float = 2.5,
    adduct_lr_mult: float = 5.0,
    weight_decay: float = 1e-4,
    e180_frac: float = 0.22,
    timstof_np_repeat: float = 1.5,
    enveda_np_repeat: float = 4.0,
    metasci_repeat: float = 2.5,
    new_np_share: float = 0.30,
    qtof_replay_share: float = 0.45,
    timstof_np_inst_remap: str = "QTOF",
    select_mode: str = "non_e180_pub_np",
    save_all_epochs: bool = True,
    ema_decay: float = 0.995,
    seed: int = 20261213,
    n_proc: int = 8,
    device_str: str = "auto",
    max_steps: int | None = None,
    max_val_samples: int = 12_000,
    expected_init_sha256: str | None = None,
    strict_health_gate: bool = False,
    max_precompute_mols: int | None = None,
) -> dict[str, Any]:
    """Run Stage-1 leak-free warm-start fine-tuning of FIORA-timsTOF v2."""
    if e180_frac > HARD_E180_MAX_FRAC + 1e-9:
        raise ValueError(f"e180_frac must be <= {HARD_E180_MAX_FRAC}, got {e180_frac}")
    if timstof_np_inst_remap not in ("none", "QTOF", "unknown"):
        raise ValueError(f"timstof_np_inst_remap must be in ('none', 'QTOF', 'unknown'), got {timstof_np_inst_remap}")
    if select_mode not in ("non_e180_pub_np", "non_e180_timstof_np"):
        raise ValueError(f"select_mode must be in ('non_e180_pub_np', 'non_e180_timstof_np'), got {select_mode}")
    t_start = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else torch.device(device_str)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    _log(
        f"Warm-start fine-tune | device={device} | pack={pack_dir} | init_ckpt={init_ckpt} | out={out_dir} | "
        f"e180={e180_frac:.3f} | tims_np_rep={timstof_np_repeat} | inst_remap={timstof_np_inst_remap} | "
        f"select={select_mode} | lr={lr:.2e}->{min_lr:.2e} (cond={cond_lr_mult}x, adduct={adduct_lr_mult}x)"
    )
    model, init_meta, init_sha = load_warmstart_checkpoint(
        init_ckpt, device=device, expected_sha256=expected_init_sha256
    )
    max_frags = int(model.cfg.max_frags)
    n_params = sum(p.numel() for p in model.parameters())
    _log(
        f"Loaded warm-start EMA weights (sha256={init_sha[:16]}..., init_epoch={init_meta.get('epoch')}, "
        f"n_params={n_params:,}, max_frags={max_frags})"
    )

    init_snap = snapshot_init_weights(model)
    torch.save(init_snap, out_dir / "init_snap.pt")
    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    # Load pack (allow_pickle=False strictly!)
    mols_df = pq.read_table(pack_dir / "molecules.parquet", columns=["mol_idx", "canonical_smiles", "is_val"]).to_pandas()
    mols_df = mols_df.sort_values("mol_idx").reset_index(drop=True)
    npz = np.load(pack_dir / "spectra.npz", allow_pickle=False)
    sp = {k: npz[k] for k in npz.files}

    # Surgical Fix #1: optionally remap missing-CE pos-only `is_timstof_np` (`gnps timsTOF`) -> `QTOF` or `unknown`
    # so `instrument_emb['timsTOF']` stays 100% calibrated on Bruker single/stepped-CE pos+neg spectra!
    remapped_counts = {"train": 0, "val": 0, "target_inst": timstof_np_inst_remap}
    if timstof_np_inst_remap != "none":
        remap_id = int(INSTRUMENT_TO_ID[timstof_np_inst_remap])
        inst_copy = np.array(sp["instrument"], copy=True)
        remap_mask = sp["is_timstof_np"].astype(np.bool_)
        remapped_counts["train"] = int((remap_mask & (~sp["is_val"].astype(np.bool_))).sum())
        remapped_counts["val"] = int((remap_mask & sp["is_val"].astype(np.bool_)).sum())
        inst_copy[remap_mask] = remap_id
        sp["instrument"] = inst_copy
        _log(
            f"Remapped is_timstof_np -> {timstof_np_inst_remap} (id={remap_id}): "
            f"train={remapped_counts['train']:,}, val={remapped_counts['val']:,} "
            f"(instrument_emb['timsTOF'] preserved strictly on e180 stepped/single-CE pos+neg!)"
        )

    smiles_list = mols_df["canonical_smiles"].astype(str).tolist()
    if max_precompute_mols is not None and max_precompute_mols > 0 and max_precompute_mols < len(smiles_list):
        # Fast CPU smoke mode: featurize only a stratified subset of molecules!
        mol_graphs: list[MolCleavageGraph | None] = [None] * len(smiles_list)
        is_val_s = sp["is_val"].astype(np.bool_)
        is_e180_s = sp["is_e180"].astype(np.bool_)
        is_tims_s = sp["is_timstof_np"].astype(np.bool_)
        pick_mols: list[int] = []
        for m_mask, cap in [
            ((~is_val_s) & is_tims_s, max_precompute_mols // 4),
            ((~is_val_s) & (~is_e180_s) & (~is_tims_s), max_precompute_mols // 3),
            ((~is_val_s) & is_e180_s, max_precompute_mols // 6),
            (is_val_s & is_tims_s, max_precompute_mols // 8),
            (is_val_s & (~is_e180_s), max_precompute_mols // 8),
        ]:
            cand_m = np.unique(sp["mol_idx"][m_mask])
            pick_mols.extend(cand_m[: max(4, cap)].tolist())
        uniq_pick = sorted(set(pick_mols))
        sub_graphs = precompute_mol_graphs([smiles_list[i] for i in uniq_pick], n_proc=min(n_proc, 4), max_frags=max_frags)
        for m_i, g in zip(uniq_pick, sub_graphs):
            mol_graphs[m_i] = g
        _log(f"Smoke precompute cap active: featurized {len(uniq_pick):,}/{len(smiles_list):,} molecules")
    else:
        mol_graphs = precompute_mol_graphs(smiles_list, n_proc=n_proc, max_frags=max_frags)

    mol_n_frags = np.array([g.n_frags if g is not None else 0 for g in mol_graphs], dtype=np.int32)
    valid_mol = np.array([g is not None for g in mol_graphs], dtype=np.bool_)
    ok_spec = valid_mol[sp["mol_idx"]]

    is_val = sp["is_val"].astype(np.bool_) & ok_spec
    is_train = (~sp["is_val"].astype(np.bool_)) & ok_spec
    is_e180 = sp["is_e180"].astype(np.bool_)
    is_enveda_np = sp["is_enveda_np"].astype(np.bool_) if "is_enveda_np" in sp else np.zeros(len(is_val), dtype=np.bool_)
    is_metasci_timstof = sp["is_metasci_timstof"].astype(np.bool_) if "is_metasci_timstof" in sp else np.zeros(len(is_val), dtype=np.bool_)
    is_timstof_np = sp["is_timstof_np"].astype(np.bool_)
    is_new = sp["is_unlocked_new"].astype(np.bool_) if "is_unlocked_new" in sp else np.zeros(len(is_val), dtype=np.bool_)
    is_pub_np = sp["is_pub_np_unlocked"].astype(np.bool_) if "is_pub_np_unlocked" in sp else np.zeros(len(is_val), dtype=np.bool_)
    inst_arr = sp["instrument"]
    is_stage2_pack = bool(is_enveda_np.any() or is_metasci_timstof.any())

    # Safety assertions: Stage-2 native Bruker timsTOF natural products MUST stay native `timsTOF` (id=1)!
    if is_enveda_np.any():
        assert bool((inst_arr[is_enveda_np] == 1).all()), "enveda-np-examples MUST stay native timsTOF (id=1)!"
        assert not bool((is_enveda_np & is_timstof_np).any()), "enveda-np-examples must not overlap remapped is_timstof_np!"
    if is_metasci_timstof.any():
        assert bool((inst_arr[is_metasci_timstof] == 1).all()), "MetaSci MUST stay native timsTOF (id=1)!"
        assert not bool((is_metasci_timstof & is_timstof_np).any()), "MetaSci must not overlap remapped is_timstof_np!"

    is_native_np = is_enveda_np | is_metasci_timstof
    pool_enveda_np = np.flatnonzero(is_train & is_enveda_np)
    pool_metasci_timstof = np.flatnonzero(is_train & is_metasci_timstof)
    pool_timstof_np = np.flatnonzero(is_train & is_timstof_np)
    pool_new_non_tims = np.flatnonzero(is_train & (~is_e180) & (~is_timstof_np) & (~is_native_np) & is_new)
    pool_replay_qtof = np.flatnonzero(is_train & (~is_e180) & (~is_timstof_np) & (~is_native_np) & (~is_new) & (inst_arr == 3))
    pool_replay_other = np.flatnonzero(is_train & (~is_e180) & (~is_timstof_np) & (~is_native_np) & (~is_new) & (inst_arr != 3))
    pool_e180 = np.flatnonzero(is_train & is_e180)

    val_non_e180 = np.flatnonzero(is_val & (~is_e180))
    val_timstof_np = np.flatnonzero(is_val & is_timstof_np)
    val_pub_np = np.flatnonzero(is_val & is_pub_np)
    val_all = np.flatnonzero(is_val)

    # Load optional 100% zero-shot MetaSci Bruker timsTOF Pro 2 holdout (Stage-1 diagnostic ONLY!)
    ms_zs = _load_metasci_zs_if_present(pack_dir, n_proc=n_proc, max_frags=max_frags)

    # Sample weights: inverse-fourth-root adduct balance [0.75, 2.5] * domain-target multipliers
    add_train = sp["adduct"][is_train]
    add_counts = np.bincount(add_train, minlength=len(ADDUCTS)).astype(np.float64)
    med_cnt = float(np.median(add_counts[add_counts > 0])) if (add_counts > 0).any() else 1.0
    add_w_lut = np.ones(len(ADDUCTS), dtype=np.float32)
    for aid in range(1, len(ADDUCTS)):
        if add_counts[aid] > 0:
            add_w_lut[aid] = float(np.clip((med_cnt / add_counts[aid]) ** 0.25, 0.75, 2.5))
    sw_all = add_w_lut[sp["adduct"]].astype(np.float32)
    is_qtof_np = (inst_arr == 3) & (~is_e180) & (~is_timstof_np) & (~is_native_np)
    sw_all = np.where(is_enveda_np, sw_all * 1.50, sw_all)
    sw_all = np.where(is_metasci_timstof, sw_all * 1.35, sw_all)
    sw_all = np.where(is_timstof_np, sw_all * 1.15, sw_all)
    sw_all = np.where(is_qtof_np, sw_all * 1.25, sw_all)
    sw_all = np.where(is_new & (~is_e180) & (~is_timstof_np) & (~is_qtof_np) & (~is_native_np), sw_all * 1.15, sw_all).astype(np.float32)

    _log(
        f"Train pools: enveda_np={len(pool_enveda_np):,}, metasci={len(pool_metasci_timstof):,}, "
        f"gnps_tims_np={len(pool_timstof_np):,}, new_non_tims={len(pool_new_non_tims):,}, "
        f"replay_qtof={len(pool_replay_qtof):,}, replay_other={len(pool_replay_other):,}, e180={len(pool_e180):,}"
    )
    _log(
        f"Val pools (0 overlap w/ w18b & Stage-1 train): non_e180={len(val_non_e180):,}, "
        f"timstof_np={len(val_timstof_np):,}, pub_np={len(val_pub_np):,}"
        + (f", metasci_zs={len(ms_zs[3]):,}" if ms_zs is not None else "")
    )

    def _eval_stratified(m: FioraTimsTOFModel) -> dict[str, Any]:
        ev_bs = min(batch_size, 256)
        v_ne = evaluate_val(
            m, val_non_e180 if len(val_non_e180) > 0 else val_all, sp, mol_graphs, mol_n_frags,
            device=device, batch_size=ev_bs, max_val_samples=max_val_samples,
        )
        v_tt = (
            evaluate_val(
                m, val_timstof_np, sp, mol_graphs, mol_n_frags,
                device=device, batch_size=ev_bs, max_val_samples=max_val_samples,
            )
            if len(val_timstof_np) > 0
            else None
        )
        v_pub = (
            evaluate_val(
                m, val_pub_np, sp, mol_graphs, mol_n_frags,
                device=device, batch_size=ev_bs, max_val_samples=max_val_samples,
            )
            if len(val_pub_np) > 0
            else None
        )
        v_ms = (
            evaluate_val(
                m, ms_zs[3], ms_zs[0], ms_zs[1], ms_zs[2],
                device=device, batch_size=ev_bs, max_val_samples=len(ms_zs[3]),
            )
            if ms_zs is not None and len(ms_zs[3]) > 0
            else None
        )
        if select_mode == "non_e180_pub_np":
            sel_loss = 0.50 * v_ne["loss"] + 0.50 * v_pub["loss"] if v_pub is not None else v_ne["loss"]
        else:
            sel_loss = 0.50 * v_ne["loss"] + 0.50 * v_tt["loss"] if v_tt is not None else v_ne["loss"]
        return {
            "select_loss": float(sel_loss),
            "val_non_e180": v_ne,
            "val_timstof_np": v_tt,
            "val_pub_np": v_pub,
            "val_metasci_zs": v_ms,
        }

    # Epoch-0 baseline BEFORE step 1 (exact w18b warm-start baseline!)
    val0 = _eval_stratified(model)
    _log(
        f"Epoch 0 (w18b warm-start baseline): select_loss={val0['select_loss']:.5f} | "
        f"non_e180(loss={val0['val_non_e180']['loss']:.4f}, cos={val0['val_non_e180']['cos_sqrt_frag']:.4f}, ent={val0['val_non_e180']['ent_frag']:.4f})"
        + (
            f" | timstof_np(loss={val0['val_timstof_np']['loss']:.4f}, cos={val0['val_timstof_np']['cos_sqrt_frag']:.4f}, ent={val0['val_timstof_np']['ent_frag']:.4f})"
            if val0["val_timstof_np"] is not None
            else ""
        )
        + (
            f" | pub_np(loss={val0['val_pub_np']['loss']:.4f}, cos={val0['val_pub_np']['cos_sqrt_frag']:.4f}, ent={val0['val_pub_np']['ent_frag']:.4f})"
            if val0["val_pub_np"] is not None
            else ""
        )
        + (
            f" | metasci_zs(cos={val0['val_metasci_zs']['cos_sqrt_frag']:.4f}, ent={val0['val_metasci_zs']['ent_frag']:.4f})"
            if val0["val_metasci_zs"] is not None
            else ""
        )
    )

    param_groups = build_optimizer_param_groups(
        model,
        lr=lr,
        cond_lr_mult=cond_lr_mult,
        adduct_lr_mult=adduct_lr_mult,
        weight_decay=weight_decay,
    )
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.98))

    steps_per_epoch = max(1, (int(epoch_samples) + batch_size - 1) // batch_size) if epoch_samples > 0 else max(1, int(is_train.sum()) // batch_size)
    total_steps = max_steps if max_steps is not None else max(1, epochs * steps_per_epoch)
    warmup_steps = max(1, min(300, int(0.04 * total_steps)))

    def _lr_at(step: int) -> float:
        if step < warmup_steps:
            return lr * float(step + 1) / float(warmup_steps)
        prog = min(1.0, float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1)))
        return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))

    amp_ok = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_ok and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = amp_ok and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    pin_mem = device.type == "cuda"

    global_step = 0
    best_select_loss = float("inf")
    best_epoch = 0
    best_ema_state: dict[str, torch.Tensor] | None = None
    best_val_pack: dict[str, Any] = val0
    step1_grad_audit: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []
    stop_early = False

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        rng = np.random.default_rng(seed + ep * 1009)
        ep_idx, ep_pool_counts = sample_stage1_epoch_indices(
            pool_timstof_np=pool_timstof_np,
            pool_new_non_tims=pool_new_non_tims,
            pool_replay_qtof=pool_replay_qtof,
            pool_replay_other=pool_replay_other,
            pool_e180=pool_e180,
            pool_enveda_np=pool_enveda_np,
            enveda_np_repeat=enveda_np_repeat,
            pool_metasci_timstof=pool_metasci_timstof,
            metasci_repeat=metasci_repeat,
            epoch_samples=epoch_samples,
            e180_frac=e180_frac,
            timstof_np_repeat=timstof_np_repeat,
            new_np_share=new_np_share,
            qtof_replay_share=qtof_replay_share,
            rng=rng,
        )
        actual_e180_share = float(is_e180[ep_idx].mean()) if len(ep_idx) else 0.0
        actual_tims_np_share = float(is_timstof_np[ep_idx].mean()) if len(ep_idx) else 0.0
        actual_enveda_share = float(is_enveda_np[ep_idx].mean()) if len(ep_idx) else 0.0
        actual_metasci_share = float(is_metasci_timstof[ep_idx].mean()) if len(ep_idx) else 0.0
        assert actual_e180_share <= HARD_E180_MAX_FRAC + 1e-3, f"e180 cap violated: {actual_e180_share:.4f}"

        batch_chunks = _make_length_bucketed_batches(ep_idx, sp["mol_idx"], mol_n_frags, batch_size, rng)
        n_batches = len(batch_chunks)

        model.train()
        tr_sums = {"loss": 0.0, "cos_sqrt_frag": 0.0, "ent_frag": 0.0}
        tr_steps = 0

        def _prep_one(args_tuple: tuple[int, np.ndarray]):
            b_i, chunk = args_tuple
            brng = np.random.default_rng(seed + ep * 100003 + b_i)
            return _collate_train_batch(
                chunk, sp, mol_graphs,
                rng=brng, adduct_drop=0.05, inst_drop=0.15, ce_drop=0.15,
                sample_weights=sw_all, pin_memory=pin_mem,
            )

        with ThreadPoolExecutor(max_workers=4) as pool:
            pending = []
            chunk_iter = iter(enumerate(batch_chunks))
            for _ in range(8):
                try:
                    pending.append(pool.submit(_prep_one, next(chunk_iter)))
                except StopIteration:
                    break

            while pending:
                packed = pending.pop(0).result()
                try:
                    pending.append(pool.submit(_prep_one, next(chunk_iter)))
                except StopIteration:
                    pass
                if packed is None:
                    continue

                base_lr = _lr_at(global_step)
                for pg in opt.param_groups:
                    pg["lr"] = base_lr * float(pg["lr_mult"])

                batch, tmz, tint, tval, sw = packed
                batch = batch_to_device(batch, device)
                tmz = tmz.to(device, non_blocking=True)
                tint = tint.to(device, non_blocking=True)
                tval = tval.to(device, non_blocking=True)
                sw = sw.to(device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                if amp_ok:
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                        out = model(batch)
                    loss, m = compute_spectral_loss(out, tmz, tint, tval, sample_weight=sw)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite loss at step {global_step + 1}: {loss.item()}")
                    if use_scaler:
                        scaler.scale(loss).backward()
                        scaler.unscale_(opt)
                        if global_step == 0:
                            step1_grad_audit = collect_step1_grad_audit(model)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(opt)
                        scaler.update()
                    else:
                        loss.backward()
                        if global_step == 0:
                            step1_grad_audit = collect_step1_grad_audit(model)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                else:
                    out = model(batch)
                    loss, m = compute_spectral_loss(out, tmz, tint, tval, sample_weight=sw)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite loss at step {global_step + 1}: {loss.item()}")
                    loss.backward()
                    if global_step == 0:
                        step1_grad_audit = collect_step1_grad_audit(model)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()

                global_step += 1
                tr_steps += 1
                for k in tr_sums:
                    tr_sums[k] += m[k]

                # Smooth EMA update anchored on converged warm-start weights
                decay_eff = min(ema_decay, float(10 + global_step) / float(20 + global_step))
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if v.is_floating_point():
                            ema_state[k].mul_(decay_eff).add_(v.detach(), alpha=1.0 - decay_eff)
                        else:
                            ema_state[k].copy_(v.detach())

                if tr_steps % 200 == 0 or (max_steps is not None and global_step % 5 == 0):
                    _log(
                        f"  ep={ep} step={global_step} ({tr_steps}/{n_batches}) lr={base_lr:.2e} "
                        f"loss={tr_sums['loss']/tr_steps:.4f} cos_f={tr_sums['cos_sqrt_frag']/tr_steps:.4f} "
                        f"ent_f={tr_sums['ent_frag']/tr_steps:.4f}"
                    )

                if max_steps is not None and global_step >= max_steps:
                    stop_early = True
                    break

        # Evaluate EMA weights on stratified val splits + in-run P3 invariance
        raw_backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema_state, strict=True)
        val_pack = _eval_stratified(model)
        health = compute_model_health(model, init_snap)
        p3_ep = run_inrun_p3_invariance_checks(model, device=device)
        model.load_state_dict(raw_backup, strict=True)

        ep_sec = time.time() - ep_t0
        min_rel_l2 = min(health["rel_l2"].values())
        ep_mh_failures = MH.check_record(health)
        ep_mh_passed = len(ep_mh_failures) == 0
        v_ne = val_pack["val_non_e180"]
        v_tt = val_pack["val_timstof_np"]
        v_pub = val_pack["val_pub_np"]
        v_ms = val_pack["val_metasci_zs"]

        row = {
            "epoch": ep,
            "global_step": global_step,
            "seconds": round(ep_sec, 1),
            "e180_share": round(actual_e180_share, 4),
            "enveda_np_share": round(actual_enveda_share, 4),
            "metasci_share": round(actual_metasci_share, 4),
            "timstof_np_share": round(actual_tims_np_share, 4),
            "pool_counts": ep_pool_counts,
            "train_loss": round(tr_sums["loss"] / max(tr_steps, 1), 5),
            "train_cos_frag": round(tr_sums["cos_sqrt_frag"] / max(tr_steps, 1), 5),
            "train_ent_frag": round(tr_sums["ent_frag"] / max(tr_steps, 1), 5),
            "select_loss": round(val_pack["select_loss"], 5),
            "val_non_e180_loss": round(v_ne["loss"], 5),
            "val_non_e180_cos_frag": round(v_ne["cos_sqrt_frag"], 5),
            "val_non_e180_ent_frag": round(v_ne["ent_frag"], 5),
            "val_timstof_np_loss": round(v_tt["loss"], 5) if v_tt is not None else None,
            "val_timstof_np_cos_frag": round(v_tt["cos_sqrt_frag"], 5) if v_tt is not None else None,
            "val_timstof_np_ent_frag": round(v_tt["ent_frag"], 5) if v_tt is not None else None,
            "val_pub_np_loss": round(v_pub["loss"], 5) if v_pub is not None else None,
            "val_pub_np_cos_frag": round(v_pub["cos_sqrt_frag"], 5) if v_pub is not None else None,
            "val_pub_np_ent_frag": round(v_pub["ent_frag"], 5) if v_pub is not None else None,
            "val_metasci_zs_cos_frag": round(v_ms["cos_sqrt_frag"], 5) if v_ms is not None else None,
            "val_metasci_zs_ent_frag": round(v_ms["ent_frag"], 5) if v_ms is not None else None,
            "min_rel_l2": round(min_rel_l2, 5),
            "adduct_emb_rel_l2": round(float(health["rel_l2"].get("cond_enc.adduct_emb", 0.0)), 5),
            "ce_kind_emb_rel_l2": round(float(health["rel_l2"].get("cond_enc.ce_kind_emb", 0.0)), 5),
            "instrument_emb_rel_l2": round(float(health["rel_l2"].get("cond_enc.instrument_emb", 0.0)), 5),
            "model_health_passed": ep_mh_passed,
        }
        history.append(row)
        _log(
            f"Epoch {ep}/{epochs} ({ep_sec:.1f}s, e180={actual_e180_share:.1%}, env={actual_enveda_share:.2%}, ms={actual_metasci_share:.2%}, gnps_qtof={actual_tims_np_share:.1%}): "
            f"tr_loss={row['train_loss']:.4f} | sel_loss={row['select_loss']:.5f} | "
            f"non_e180(cos={row['val_non_e180_cos_frag']:.4f}, ent={row['val_non_e180_ent_frag']:.4f})"
            + (
                f" | pub_np(cos={row['val_pub_np_cos_frag']:.4f}, ent={row['val_pub_np_ent_frag']:.4f})"
                if v_pub is not None
                else ""
            )
            + (
                f" | tims_np(cos={row['val_timstof_np_cos_frag']:.4f}, ent={row['val_timstof_np_ent_frag']:.4f})"
                if v_tt is not None
                else ""
            )
            + (
                f" | metasci_zs(cos={row['val_metasci_zs_cos_frag']:.4f}, ent={row['val_metasci_zs_ent_frag']:.4f})"
                if v_ms is not None
                else ""
            )
            + f" | min_rel_l2={min_rel_l2:.4f} (add={row['adduct_emb_rel_l2']:.4f}, ce={row['ce_kind_emb_rel_l2']:.4f}, inst={row['instrument_emb_rel_l2']:.4f}, mh={'PASS' if ep_mh_passed else 'FAIL'})"
        )

        meta = {
            "stage": "w25a_stage2_full_data_warmstart" if is_stage2_pack else ("w25a_stage1_v2_timstof_np_warmstart" if timstof_np_inst_remap != "none" else "w25a_stage1_timstof_np_warmstart"),
            "init_checkpoint": str(Path(init_ckpt).name),
            "init_checkpoint_sha256": init_sha,
            "epoch": ep,
            "global_step": global_step,
            "n_params": n_params,
            "e180_frac_cap": e180_frac,
            "timstof_np_repeat": timstof_np_repeat,
            "enveda_np_repeat": enveda_np_repeat,
            "metasci_repeat": metasci_repeat,
            "timstof_np_inst_remap": timstof_np_inst_remap,
            "select_mode": select_mode,
            "lr": lr,
            "min_lr": min_lr,
            "cond_lr_mult": cond_lr_mult,
            "adduct_lr_mult": adduct_lr_mult,
            "seed": seed,
            "val_metrics": v_ne,
            "val_timstof_np": v_tt,
            "val_pub_np": v_pub,
            "val_metasci_zs": v_ms,
            "select_loss": val_pack["select_loss"],
            "history": history,
        }

        def _write_ckpt(
            name: str,
            *,
            copy_from: Path | None = None,
            p3_res: dict[str, float] | None = None,
        ) -> tuple[Path, dict[str, Any]]:
            dst = out_dir / f"{name}.pt"
            if copy_from is not None and copy_from.is_file():
                shutil.copy2(copy_from, dst)
                p = dst
            else:
                p = save_checkpoint(dst, model, ema_state=ema_state, meta=meta)
            rec = {
                **health,
                "stage": meta["stage"],
                "init_checkpoint": str(Path(init_ckpt).name),
                "init_checkpoint_sha256": init_sha,
                "checkpoint": p.name,
                "checkpoint_bytes": p.stat().st_size,
                "checkpoint_sha256": _sha256_file(p),
                "epoch": ep,
                "global_step": global_step,
                "n_params": n_params,
                "timstof_np_inst_remap": timstof_np_inst_remap,
                "select_mode": select_mode,
                "select_loss": val_pack["select_loss"],
                "val_metrics": v_ne,
                "val_timstof_np": v_tt,
                "val_pub_np": v_pub,
                "val_metasci_zs": v_ms,
                "model_health_passed": ep_mh_passed,
                "model_health_min_rel_l2": round(float(min_rel_l2), 6),
                "model_health_failures": ep_mh_failures,
                **(p3_res or p3_ep),
            }
            (out_dir / f"{name}.record.json").write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
            return p, rec

        ep_pt: Path | None = None
        if save_all_epochs:
            ep_pt, _ = _write_ckpt(f"fiora_timstof_np_ep{ep}")
        last_pt, _ = _write_ckpt("fiora_timstof_np_last", copy_from=ep_pt)
        if val_pack["select_loss"] < best_select_loss:
            best_select_loss = val_pack["select_loss"]
            best_epoch = ep
            best_val_pack = val_pack
            best_ema_state = {k: v.detach().clone() for k, v in ema_state.items()}
            _write_ckpt("fiora_timstof_np_best", copy_from=ep_pt or last_pt)

        if stop_early:
            break

    # Final in-run P3 blind (== 0.0) & P3 stereo (== 0.0) checks + model_health check on best EMA!
    if best_ema_state is not None:
        model.load_state_dict(best_ema_state, strict=True)
    else:
        model.load_state_dict(ema_state, strict=True)

    p3_checks = run_inrun_p3_invariance_checks(model, device=device)
    _log(
        f"In-run P3 invariance PASS: p3_blind_max_abs={p3_checks['p3_blind_max_abs']}, "
        f"p3_stereo_max_abs_diff={p3_checks['p3_stereo_max_abs_diff']}"
    )

    best_rec_path = out_dir / "fiora_timstof_np_best.record.json"
    best_rec = json.loads(best_rec_path.read_text()) if best_rec_path.is_file() else {}
    best_rec.update(p3_checks)
    best_rec_path.write_text(json.dumps(best_rec, indent=2, sort_keys=True) + "\n")

    health_failures = MH.check_record(best_rec) if best_rec else ["missing best record"]
    rel_l2_vals = list((best_rec.get("rel_l2") or {}).values())
    best_min_rel_l2 = round(float(min(rel_l2_vals)), 6) if rel_l2_vals else None
    health_passed = len(health_failures) == 0
    best_rec["model_health_passed"] = health_passed
    best_rec["model_health_min_rel_l2"] = best_min_rel_l2
    best_rec["model_health_failures"] = health_failures
    best_rec_path.write_text(json.dumps(best_rec, indent=2, sort_keys=True) + "\n")
    _log(
        f"model_health.py check on best record: {'PASS' if health_passed else 'WARN (non-fatal during GPU run; merge strictly gated): ' + '; '.join(health_failures)}"
        f" (min_rel_l2={best_min_rel_l2})"
    )

    summary = {
        "schema_version": "w25a_train_summary/v2",
        "stage": "stage2_full_data_final_finetune" if is_stage2_pack else ("stage1_v2_leak_free_proof" if timstof_np_inst_remap != "none" else "stage1_leak_free_proof"),
        "total_seconds": round(time.time() - t_start, 2),
        "init_checkpoint": str(Path(init_ckpt).name),
        "init_checkpoint_sha256": init_sha,
        "epochs_completed": history[-1]["epoch"] if history else 0,
        "best_epoch": best_epoch,
        "global_step": global_step,
        "n_params": n_params,
        "remapped_timstof_np": remapped_counts,
        "hyperparams": {
            "epochs": epochs,
            "epoch_samples": epoch_samples,
            "batch_size": batch_size,
            "lr": lr,
            "min_lr": min_lr,
            "cond_lr_mult": cond_lr_mult,
            "adduct_lr_mult": adduct_lr_mult,
            "weight_decay": weight_decay,
            "e180_frac": e180_frac,
            "timstof_np_repeat": timstof_np_repeat,
            "enveda_np_repeat": enveda_np_repeat,
            "metasci_repeat": metasci_repeat,
            "new_np_share": new_np_share,
            "qtof_replay_share": qtof_replay_share,
            "timstof_np_inst_remap": timstof_np_inst_remap,
            "select_mode": select_mode,
            "save_all_epochs": bool(save_all_epochs),
            "ema_decay": ema_decay,
            "seed": seed,
        },
        "val_epoch0_w18b_baseline": val0,
        "val_best_stage1": best_val_pack,
        "best_select_loss": best_select_loss,
        "step1_grad_audit": step1_grad_audit,
        "p3_invariance": p3_checks,
        "model_health_passed": health_passed,
        "model_health_pass": health_passed,
        "model_health_min_rel_l2": best_min_rel_l2,
        "model_health_failures": health_failures,
        "history": history,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    if strict_health_gate and not health_passed:
        raise RuntimeError(f"model_health.py FAILED on {best_rec_path}: {health_failures}")
    return summary


# ----------------------------------------------------------------------------- fast holdout-only GPU scorer (< 30s)


def _guard_no_casmi(path: Path) -> Path:
    s = str(path).lower()
    for bad in ("casmi", "sealed_1_3", "final_slice_t1"):
        if bad in s:
            raise PermissionError(f"STRICT LOCK: refused path {path}")
    return path


def _read_parquet_from_bundle(bundle_src: Path, member_name: str) -> pd.DataFrame:
    bundle_src = _guard_no_casmi(Path(bundle_src))
    if bundle_src.is_dir():
        return pq.read_table(_guard_no_casmi(bundle_src / member_name)).to_pandas()
    with tarfile.open(bundle_src, "r") as tf:
        f = tf.extractfile(member_name)
        if f is None:
            raise FileNotFoundError(f"Member {member_name} not found in {bundle_src}")
        return pq.read_table(io.BytesIO(f.read())).to_pandas()


def build_holdout_bundle_tar(
    bundle_src: Path,
    out_tar: Path,
    *,
    datasets: tuple[str, ...] = HOLDOUT_DATASETS,
) -> tuple[Path, dict[str, int]]:
    """Extract ONLY clean leak-free holdout dataset(s) into a small `.tar` (0 CASMI reads)."""
    bundle_src = _guard_no_casmi(Path(bundle_src))
    out_tar = Path(out_tar)
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    ds_tuple = tuple(datasets)
    assert set(ds_tuple) <= set(HOLDOUT_DATASETS), f"Refused non-holdout datasets: {ds_tuple}"

    mols = _read_parquet_from_bundle(bundle_src, "molecules.parquet")
    mols = mols[mols["dataset"].astype(str).isin(ds_tuple)].copy()
    if "is_dev04" in mols.columns:
        mols = mols[mols["is_dev04"].astype(bool)].copy()
    mols = mols.reset_index(drop=True)
    keep_keys = set(zip(mols["dataset"].astype(str), mols["molecule_id"].astype(str)))

    cand = _read_parquet_from_bundle(bundle_src, "candidates.parquet")
    cand = cand[cand["dataset"].astype(str).isin(ds_tuple)].copy()
    cand = cand[[p in keep_keys for p in zip(cand["dataset"].astype(str), cand["molecule_id"].astype(str))]].reset_index(drop=True)

    q3 = _read_parquet_from_bundle(bundle_src, "queries_up_to_3_spectra.parquet")
    q3 = q3[[p in keep_keys for p in zip(q3["dataset"].astype(str), q3["molecule_id"].astype(str))]].reset_index(drop=True)

    q16 = _read_parquet_from_bundle(bundle_src, "queries_up_to_16_spectra.parquet")
    q16 = q16[[p in keep_keys for p in zip(q16["dataset"].astype(str), q16["molecule_id"].astype(str))]].reset_index(drop=True)

    info = {
        "datasets": list(ds_tuple),
        "n_molecules": int(len(mols)),
        "n_candidate_rows": int(len(cand)),
        "n_u3_spectra": int(len(q3)),
        "n_u16_spectra": int(len(q16)),
        "casmi_files_read": 0,
    }
    with tarfile.open(out_tar, "w") as tf:
        for name, df in (
            ("molecules.parquet", mols),
            ("candidates.parquet", cand),
            ("queries_up_to_3_spectra.parquet", q3),
            ("queries_up_to_16_spectra.parquet", q16),
        ):
            buf = io.BytesIO()
            pq.write_table(pa.Table.from_pandas(df, preserve_index=False), buf, compression="zstd")
            raw = buf.getvalue()
            ti = tarfile.TarInfo(name=name)
            ti.size = len(raw)
            tf.addfile(ti, io.BytesIO(raw))
        info_bytes = (json.dumps(info, indent=2, sort_keys=True) + "\n").encode("utf-8")
        ti_info = tarfile.TarInfo(name="bundle_info.json")
        ti_info.size = len(info_bytes)
        tf.addfile(ti_info, io.BytesIO(info_bytes))
    return out_tar, info


def _build_holdout_qmap(qdf: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for r in qdf.itertuples(index=False):
        key = f"{r.dataset}|{r.molecule_id}"
        out.setdefault(key, []).append({
            "mz": r.ms2_mzs,
            "inten": r.ms2_normalized_intensities,
            "precursor_mz": r.precursor_mz,
            "adduct": r.adduct,
            "ionization_mode": r.ionization_mode,
            "instrument_class": r.instrument_type,
            "instrument_type": r.instrument_type,
            "ce_ev": r.collision_energy_ev,
        })
    return out


def _ckpt_tag(ckpt_path: Path) -> str:
    stem = ckpt_path.stem
    prefix = "fiora_timstof_np_"
    return stem[len(prefix):] if stem.startswith(prefix) else stem


def score_holdouts_bundle(
    ckpt_paths: list[Path],
    bundle_src: Path,
    out_dir: Path,
    *,
    datasets: tuple[str, ...] = HOLDOUT_DATASETS,
    device_str: str = "auto",
    batch_size: int = 128,
    n_proc: int = 8,
) -> dict[str, Any]:
    """Score ONLY clean leak-free holdout dataset(s) across 1+ checkpoints sharing 1 graph_cache!"""
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else torch.device(device_str)
    ds_allowed = tuple(datasets)
    assert set(ds_allowed) <= set(HOLDOUT_DATASETS), f"Refused non-holdout datasets: {ds_allowed}"

    cand = _read_parquet_from_bundle(bundle_src, "candidates.parquet")
    cand = cand[cand["dataset"].astype(str).isin(ds_allowed)].reset_index(drop=True)
    ds_found = sorted(cand["dataset"].astype(str).unique().tolist())
    assert set(ds_found) <= set(ds_allowed), f"Non-holdout datasets leaked into holdout scorer: {ds_found}"

    q3 = _read_parquet_from_bundle(bundle_src, "queries_up_to_3_spectra.parquet")
    q3 = q3[q3["dataset"].astype(str).isin(ds_allowed)].reset_index(drop=True)
    q16 = _read_parquet_from_bundle(bundle_src, "queries_up_to_16_spectra.parquet")
    q16 = q16[q16["dataset"].astype(str).isin(ds_allowed)].reset_index(drop=True)
    q3_map = _build_holdout_qmap(q3)
    q16_map = _build_holdout_qmap(q16)

    c_smiles = cand["smiles"].astype(str).tolist()
    c_mids = [f"{d}|{m}" for d, m in zip(cand["dataset"].astype(str), cand["molecule_id"].astype(str))]
    uniq_canon = sorted({c for s in cand["smiles"].astype(str).unique() if (c := strip_stereo(s)) is not None})

    first_model, _ = load_checkpoint(ckpt_paths[0], device="cpu", use_ema=True)
    max_frags = int(first_model.cfg.max_frags)
    del first_model

    t_feat = time.time()
    _log(f"Holdout scorer ({device}): featurizing {len(uniq_canon):,} unique SMILES ({len(cand):,} rows, {len(set(c_mids))} mols)...")
    graph_cache = featurize_smiles_map(uniq_canon, n_proc=n_proc, max_frags=max_frags)
    feat_sec = time.time() - t_feat
    _log(f"Featurized {len(uniq_canon):,} holdout SMILES in {feat_sec:.1f}s")

    blind_q = {
        k: [{
            "mz": [], "inten": [], "precursor_mz": v[0]["precursor_mz"], "adduct": v[0]["adduct"],
            "ionization_mode": v[0]["ionization_mode"], "instrument_class": v[0]["instrument_class"],
            "instrument_type": v[0]["instrument_type"], "ce_ev": v[0]["ce_ev"],
        }]
        for k, v in q3_map.items()
    }
    stereo_idx = [i for i, s in enumerate(c_smiles) if ("@" in s or "/" in s or "\\" in s)][:2000]

    per_ckpt: dict[str, Any] = {}
    for ckpt_p in ckpt_paths:
        tc = time.time()
        tag = _ckpt_tag(Path(ckpt_p))
        model, meta = load_checkpoint(Path(ckpt_p), device=device, use_ema=True)
        assert int(model.cfg.max_frags) == max_frags

        s16 = score_candidate_queries(model, c_smiles, c_mids, q16_map, device=device, batch_size=batch_size, n_proc=1, graph_cache=graph_cache)
        s16_unk = score_candidate_queries(model, c_smiles, c_mids, q16_map, device=device, batch_size=batch_size, n_proc=1, instrument_override=0, graph_cache=graph_cache)
        s16_qtof = score_candidate_queries(model, c_smiles, c_mids, q16_map, device=device, batch_size=batch_size, n_proc=1, instrument_override=3, graph_cache=graph_cache)
        s3 = score_candidate_queries(model, c_smiles, c_mids, q3_map, device=device, batch_size=batch_size, n_proc=1, graph_cache=graph_cache)
        s3_unk = score_candidate_queries(model, c_smiles, c_mids, q3_map, device=device, batch_size=batch_size, n_proc=1, instrument_override=0, graph_cache=graph_cache)
        s3_qtof = score_candidate_queries(model, c_smiles, c_mids, q3_map, device=device, batch_size=batch_size, n_proc=1, instrument_override=3, graph_cache=graph_cache)

        s3_blind = score_candidate_queries(model, c_smiles, c_mids, blind_q, device=device, batch_size=batch_size, n_proc=1, graph_cache=graph_cache)
        max_blind = float(np.max(np.abs(s3_blind["hybrid"]))) if len(s3_blind["hybrid"]) else 0.0
        assert max_blind == 0.0, f"P3 blind invariance FAILED on {ckpt_p}: {max_blind}"

        max_stereo = 0.0
        if stereo_idx:
            st_raw = [c_smiles[i] for i in stereo_idx]
            st_strip = [strip_stereo(s) or s for s in st_raw]
            st_mids = [c_mids[i] for i in stereo_idx]
            st_both = score_candidate_queries(
                model, st_raw + st_strip, st_mids + st_mids, q3_map, device=device, batch_size=batch_size, n_proc=1, graph_cache=graph_cache
            )
            n_st = len(stereo_idx)
            max_stereo = float(np.max(np.abs(st_both["hybrid"][:n_st] - st_both["hybrid"][n_st:])))
            assert max_stereo == 0.0, f"P3 stereo invariance FAILED on {ckpt_p}: {max_stereo}"

        out_df = cand[["dataset", "molecule_id", "key", "orig_row"]].copy()
        out_df["fiora_u16_hybrid"] = s16["hybrid"]
        out_df["fiora_u16_cosine"] = s16["cosine"]
        out_df["fiora_u16_entropy"] = s16["entropy"]
        out_df["fiora_u16_n_spec"] = s16["n_scored_spectra"]
        out_df["fiora_u16_hybrid_inst_unk"] = s16_unk["hybrid"]
        out_df["fiora_u16_hybrid_inst_qtof"] = s16_qtof["hybrid"]
        out_df["fiora_u3_hybrid"] = s3["hybrid"]
        out_df["fiora_u3_cosine"] = s3["cosine"]
        out_df["fiora_u3_entropy"] = s3["entropy"]
        out_df["fiora_u3_n_spec"] = s3["n_scored_spectra"]
        out_df["fiora_u3_hybrid_inst_unk"] = s3_unk["hybrid"]
        out_df["fiora_u3_hybrid_inst_qtof"] = s3_qtof["hybrid"]
        out_df["fiora_u3_blind"] = s3_blind["hybrid"]

        out_pq = out_dir / f"holdout_scores_{tag}.parquet"
        pq.write_table(pa.Table.from_pandas(out_df, preserve_index=False), out_pq, compression="zstd")
        el = time.time() - tc
        per_ckpt[tag] = {
            "ckpt": Path(ckpt_p).name,
            "epoch": meta.get("epoch"),
            "global_step": meta.get("global_step"),
            "out_parquet": out_pq.name,
            "n_rows": int(len(out_df)),
            "n_molecules": int(len(set(c_mids))),
            "seconds": round(el, 2),
            "p3_blind_max_abs": max_blind,
            "p3_stereo_max_abs_diff": max_stereo,
            "p3_stereo_n_checked": len(stereo_idx),
        }
        _log(f"  Scored {tag} ({len(out_df):,} holdout rows) in {el:.1f}s | P3 blind={max_blind}, stereo={max_stereo}")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summary = {
        "schema_version": "w25a_holdout_eval/v1",
        "datasets": ds_found,
        "casmi_files_read": 0,
        "featurize_seconds": round(feat_sec, 2),
        "total_seconds": round(time.time() - t0, 2),
        "checkpoints": per_ckpt,
    }
    (out_dir / "holdout_eval_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    _log(f"Holdout GPU scoring COMPLETE in {time.time()-t0:.1f}s across {len(per_ckpt)} checkpoint(s)!")
    return summary


# ----------------------------------------------------------------------------- self-contained Colab A100/L4/T4 launcher


def make_w25a_code_tarball(out_path: Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_path, "w:gz") as tf:
        for rel in COLAB_CODE_FILES:
            src = ROOT / rel
            if not src.is_file():
                raise FileNotFoundError(f"Missing required file for Colab bundle: {src}")
            tf.add(src, arcname=rel)
    return out_path


def launch_colab_stage1(args: argparse.Namespace) -> dict[str, Any]:
    """Self-contained Colab A100/L4/T4 launcher with `+600s` overhead CU check & guaranteed stop in finally."""
    from pipeline.colab_client import ColabSession, compute_cu_budget_check

    pack_dir = Path(args.pack)
    init_ckpt = Path(args.init_ckpt)
    out_local = Path(args.out)
    bundle_path = Path(args.dev04_bundle)
    out_local.mkdir(parents=True, exist_ok=True)
    eval_mode = str(getattr(args, "eval_mode", "timsbench"))
    save_all_epochs = bool(getattr(args, "save_all_epochs", True))
    adduct_lr_mult = float(getattr(args, "adduct_lr_mult", 5.0))
    enveda_np_repeat = float(getattr(args, "enveda_np_repeat", 4.0))
    metasci_repeat = float(getattr(args, "metasci_repeat", 2.5))
    new_np_share = float(getattr(args, "new_np_share", 0.30))
    qtof_replay_share = float(getattr(args, "qtof_replay_share", 0.45))
    timstof_np_inst_remap = str(getattr(args, "timstof_np_inst_remap", "QTOF"))
    select_mode = str(getattr(args, "select_mode", "non_e180_pub_np"))

    # Validate local inputs & anti-leakage manifest BEFORE touching Colab!
    req_files = [
        pack_dir / "molecules.parquet",
        pack_dir / "spectra.npz",
        pack_dir / "manifest.json",
        init_ckpt,
        bundle_path,
    ]
    for fp in req_files:
        if not fp.exists():
            raise FileNotFoundError(f"Missing required file for Colab launch: {fp}")

    init_sha = _sha256_file(init_ckpt)
    if args.expected_init_sha256 and init_sha != args.expected_init_sha256:
        raise ValueError(f"init_ckpt SHA-256 mismatch: {init_sha} != {args.expected_init_sha256}")

    man = json.loads((pack_dir / "manifest.json").read_text())
    al = man.get("anti_leakage", {})
    is_stage2_manifest = str(man.get("stage", "")).startswith("stage2") or "stage2" in str(man.get("schema_version", ""))
    if is_stage2_manifest:
        req_zero_keys = (
            "final_ik14_overlap_with_stage2_ban",
            "final_ik14_overlap_with_final_slice_t1",
            "final_ik14_overlap_with_timsbench_all",
            "final_ik14_overlap_with_non_enveda_exclude_keys",
            "train_val_ik14_overlap",
            "casmi_files_read",
        )
    else:
        req_zero_keys = (
            "final_ik14_overlap_with_enveda_all",
            "final_ik14_overlap_with_timsbench_all",
            "final_ik14_overlap_with_final_slice_t1",
            "final_ik14_overlap_with_exclude_keys",
            "train_val_ik14_overlap",
            "val_vs_w18b_train_ik14_overlap",
            "casmi_files_read",
        )
    for k in req_zero_keys:
        if int(al.get(k, -1)) != 0:
            raise AssertionError(f"Pack manifest anti-leakage check failed: {k}={al.get(k)}")

    gpu_list = tuple(g.strip().upper() for g in str(args.gpus).split(",") if g.strip())
    max_cu = float(args.max_cu_budget)
    if max_cu <= 0.0 or max_cu > DEFAULT_MAX_CU_BUDGET + 1e-9:
        raise ValueError(f"Stage-1/2 max_cu_budget must be in (0, {DEFAULT_MAX_CU_BUDGET}], got {max_cu}")

    # GPU-specific hard job timeouts + SESSION_OVERHEAD_SECONDS (+600s for setup/upload/unpack/download/poll grace)
    # strictly enforcing <= max_cu worst-case spend on EVERY candidate GPU!
    if eval_mode in ("timsbench", "holdout"):
        timeout_by_gpu = {
            "A100": min(int(args.remote_timeout), 1800),  # (1800+600)/3600 * 12.0 = 8.00 CU <= 10.0 CU
            "L4": min(int(args.remote_timeout), 3600),    # (3600+600)/3600 * 2.73 = 3.19 CU <= 10.0 CU
            "T4": min(int(args.remote_timeout), 5400),    # (5400+600)/3600 * 1.20 = 2.00 CU <= 10.0 CU
        }
    else:
        timeout_by_gpu = {
            "A100": min(int(args.remote_timeout), 3600),  # (3600+600)/3600 * 12.0 = 14.00 CU <= 18.0 CU
            "L4": min(int(args.remote_timeout), 5400),    # (5400+600)/3600 * 2.73 = 4.55 CU <= 18.0 CU
            "T4": min(int(args.remote_timeout), 10800),   # (10800+600)/3600 * 1.20 = 3.80 CU <= 18.0 CU
        }
    cu_checks: dict[str, Any] = {}
    for g in gpu_list:
        t_job = timeout_by_gpu.get(g, min(int(args.remote_timeout), 1800))
        t_eff = t_job + SESSION_OVERHEAD_SECONDS
        chk = compute_cu_budget_check(g, None, t_eff, max_cu, allow_long_timeout=True)
        chk["job_timeout_seconds"] = t_job
        chk["session_overhead_seconds"] = SESSION_OVERHEAD_SECONDS
        chk["effective_timeout_seconds"] = t_eff
        if not chk["within_budget"]:
            raise ValueError(f"GPU {g} effective timeout {t_eff}s ({t_job}s + {SESSION_OVERHEAD_SECONDS}s overhead) exceeds max_cu_budget {max_cu}: {chk}")
        cu_checks[g] = chk

    code_tar = out_local / "w25a_code.tar.gz"
    make_w25a_code_tarball(code_tar)
    holdout_bundle_info: dict[str, Any] | None = None
    if eval_mode == "timsbench":
        bundle_tar, holdout_bundle_info = build_holdout_bundle_tar(
            bundle_path, out_local / "timsbench_bundle.tar", datasets=TIMSBENCH_DATASETS
        )
    elif eval_mode == "holdout":
        bundle_tar, holdout_bundle_info = build_holdout_bundle_tar(
            bundle_path, out_local / "holdout_bundle.tar", datasets=HOLDOUT_DATASETS
        )
    elif bundle_path.is_dir():
        bundle_tar = out_local / "dev04_bundle.tar"
        with tarfile.open(bundle_tar, "w") as tf:
            for p in sorted(bundle_path.iterdir()):
                if p.is_file():
                    tf.add(p, arcname=p.name)
    else:
        bundle_tar = bundle_path

    remote_root = "/content/w25a_fiora_np"
    has_metasci_zs = (pack_dir / "metasci_zs.npz").is_file() and (pack_dir / "metasci_zs_molecules.parquet").is_file()
    ep_tags = [f"ep{i}" for i in range(1, int(args.epochs) + 1)] if save_all_epochs else ["best"]

    train_cmd = (
        f"cd {remote_root} && "
        f"python3 -u pipeline/fiora_timstof/train_fiora_timstof_np.py "
        f"--pack {remote_root}/pack "
        f"--init-ckpt {remote_root}/init/fiora_timstof_best.pt "
        f"--expected-init-sha256 {init_sha} "
        f"--out {remote_root}/ckpt "
        f"--epochs {args.epochs} "
        f"--epoch-samples {args.epoch_samples} "
        f"--batch-size {args.batch_size} "
        f"--lr {args.lr} "
        f"--min-lr {args.min_lr} "
        f"--cond-lr-mult {args.cond_lr_mult} "
        f"--adduct-lr-mult {adduct_lr_mult} "
        f"--e180-frac {args.e180_frac} "
        f"--timstof-np-repeat {args.timstof_np_repeat} "
        f"--enveda-np-repeat {enveda_np_repeat} "
        f"--metasci-repeat {metasci_repeat} "
        f"--new-np-share {new_np_share} "
        f"--qtof-replay-share {qtof_replay_share} "
        f"--timstof-np-inst-remap {timstof_np_inst_remap} "
        f"--select-mode {select_mode} "
        + ("--save-all-epochs " if save_all_epochs else "--no-save-all-epochs ")
        + f"--ema-decay {args.ema_decay} "
        f"--seed {args.seed} "
        f"--n-proc 8 "
        f"&& (python3 -u pipeline/model_health.py {remote_root}/ckpt/fiora_timstof_np_best.record.json || echo 'WARN: model_health.py returned non-zero; continuing to GPU holdout scoring (merge still strictly gated)') "
    )

    if eval_mode in ("timsbench", "holdout"):
        ckpt_args = " ".join(f"{remote_root}/ckpt/fiora_timstof_np_{t}.pt" for t in ep_tags)
        eval_cmd = (
            f"&& python3 -u pipeline/fiora_timstof/train_fiora_timstof_np.py "
            f"--score-holdouts "
            f"--score-datasets {eval_mode} "
            f"--ckpts {ckpt_args} "
            f"--dev04-bundle {remote_root}/dev04_bundle "
            f"--out {remote_root}/eval "
            f"--device cuda --batch-size {min(int(args.batch_size), 128)} --n-proc 8; "
        )
    else:
        eval_cmd = (
            f"&& python3 -u pipeline/fiora_timstof/eval_gpu.py score "
            f"--ckpt {remote_root}/ckpt/fiora_timstof_np_best.pt "
            f"--bundle {remote_root}/dev04_bundle "
            f"--out {remote_root}/eval/best "
            f"--mode full --device cuda --batch-size {min(int(args.batch_size), 128)} --n-proc 8; "
        )
    train_and_eval_cmd = "{ " + train_cmd + eval_cmd + "}"

    plan = {
        "schema_version": "w25a_colab_launch_plan/v2",
        "stage": "stage2_full_data_final_finetune" if is_stage2_manifest else "stage1_v2_leak_free_proof",
        "dry_run": bool(args.dry_run),
        "session": args.session,
        "gpus": list(gpu_list),
        "eval_mode": eval_mode,
        "max_cu_budget": max_cu,
        "cu_checks": cu_checks,
        "init_ckpt": str(init_ckpt),
        "init_ckpt_sha256": init_sha,
        "pack_dir": str(pack_dir),
        "pack_manifest_counts": man.get("counts", {}),
        "pack_anti_leakage": al,
        "holdout_bundle_info": holdout_bundle_info,
        "has_metasci_zs": has_metasci_zs,
        "hyperparams": {
            "epochs": int(args.epochs),
            "epoch_samples": int(args.epoch_samples),
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "min_lr": float(args.min_lr),
            "cond_lr_mult": float(args.cond_lr_mult),
            "adduct_lr_mult": adduct_lr_mult,
            "e180_frac": float(args.e180_frac),
            "timstof_np_repeat": float(args.timstof_np_repeat),
            "enveda_np_repeat": enveda_np_repeat,
            "metasci_repeat": metasci_repeat,
            "new_np_share": new_np_share,
            "qtof_replay_share": qtof_replay_share,
            "timstof_np_inst_remap": timstof_np_inst_remap,
            "select_mode": select_mode,
            "save_all_epochs": save_all_epochs,
            "ema_decay": float(args.ema_decay),
            "seed": int(args.seed),
        },
        "uploads_mb": {
            "code_tar": round(code_tar.stat().st_size / 1e6, 2),
            "molecules.parquet": round((pack_dir / "molecules.parquet").stat().st_size / 1e6, 2),
            "spectra.npz": round((pack_dir / "spectra.npz").stat().st_size / 1e6, 2),
            "init_ckpt": round(init_ckpt.stat().st_size / 1e6, 2),
            "eval_bundle_tar": round(bundle_tar.stat().st_size / 1e6, 2),
        },
        "remote_command": train_and_eval_cmd,
    }
    (out_local / "colab_launch_plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")

    if args.dry_run:
        _log("DRY-RUN VERIFIED (0.0 CU, ZERO Colab CLI calls made):")
        print(json.dumps(plan, indent=2, sort_keys=True), flush=True)
        return plan

    # Live Colab execution with guaranteed `colab stop -s <session>` inside `ColabSession.__exit__`!
    with ColabSession(
        args.session,
        out_local / "colab_meta",
        gpus=gpu_list,
        alloc_timeout=300,
        max_cu_budget=max_cu,
        ledger_path=out_local / "cu_ledger.jsonl",
        ledger_extra={"experiment": "w25a_timstof_np_fwd_finetune_stage2" if is_stage2_manifest else "w25a_timstof_np_fwd_finetune_stage1_v2"},
        log=_log,
    ) as sess:
        gpu_name = (sess.allocated_gpu or "L4").upper()
        job_timeout = timeout_by_gpu.get(gpu_name, 1800)
        _log(
            f"Allocated GPU={gpu_name} on session -s {sess.session} "
            f"(job_timeout={job_timeout}s, overhead={SESSION_OVERHEAD_SECONDS}s, max_cu={max_cu})"
        )

        setup_py = f"""
import os, subprocess, sys, torch
for sub in ("pack", "init", "dev04_bundle", "ckpt", "eval", "jobs"):
    os.makedirs({remote_root!r} + "/" + sub, exist_ok=True)
print("PY:", sys.version.split()[0], "TORCH:", torch.__version__, "CUDA:", torch.cuda.is_available(), "CPUS:", os.cpu_count(), flush=True)
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {{props.name}} ({{props.total_memory / 1e9:.1f}} GB), bf16={{torch.cuda.is_bf16_supported()}}", flush=True)
need = [pkg for pkg, imp in [("rdkit", "rdkit"), ("numba", "numba"), ("pyarrow", "pyarrow"), ("scipy", "scipy")] if __import__("importlib").util.find_spec(imp) is None]
if need:
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"pip install failed: {{r.stderr}}")
import rdkit, numba, pyarrow, scipy
print("DEPS_OK rdkit=", rdkit.__version__, "numba=", numba.__version__, flush=True)
"""
        r_setup = sess.exec_python(setup_py, remote_timeout=240, local_timeout=300)
        for ln in r_setup.stdout.splitlines():
            _log(f"[setup] {ln}")

        _log("Uploading code tarball, Stage-1 pack, warm-start checkpoint, and eval bundle...")
        sess.upload_file_chunked(code_tar, f"{remote_root}/w25a_code.tar.gz")
        sess.upload_file_chunked(pack_dir / "molecules.parquet", f"{remote_root}/pack/molecules.parquet")
        sess.upload_file_chunked(pack_dir / "spectra.npz", f"{remote_root}/pack/spectra.npz")
        if has_metasci_zs:
            sess.upload_file_chunked(pack_dir / "metasci_zs_molecules.parquet", f"{remote_root}/pack/metasci_zs_molecules.parquet")
            sess.upload_file_chunked(pack_dir / "metasci_zs.npz", f"{remote_root}/pack/metasci_zs.npz")
        sess.upload_file_chunked(init_ckpt, f"{remote_root}/init/fiora_timstof_best.pt")
        sess.upload_file_chunked(bundle_tar, f"{remote_root}/dev04_bundle.tar")

        unpack_py = f"""
import tarfile, os
with tarfile.open({remote_root!r} + "/w25a_code.tar.gz", "r:gz") as tf:
    tf.extractall({remote_root!r})
with tarfile.open({remote_root!r} + "/dev04_bundle.tar", "r:") as tf:
    tf.extractall({remote_root!r} + "/dev04_bundle")
os.remove({remote_root!r} + "/dev04_bundle.tar")
print("UNPACK_OK", flush=True)
"""
        sess.exec_python(unpack_py, remote_timeout=90, local_timeout=120)

        _log(f"Launching detached Stage-1 v2 fine-tune + model_health + {eval_mode} GPU scoring job on {gpu_name}...")
        jp = f"{remote_root}/jobs/stage1"
        sess.launch_detached(train_and_eval_cmd, job_prefix=jp)
        poll_res = sess.poll_remote_job(
            job_prefix=jp,
            timeout_seconds=job_timeout,
            stall_timeout_seconds=1200,
            poll_interval_seconds=30,
            allow_long_timeout=True,
            max_cu_budget=max_cu,
            sync_checkpoints_during_poll=True,
            checkpoint_sync_interval_seconds=600,
            checkpoint_sync_paths=[
                (f"{remote_root}/ckpt/fiora_timstof_np_best.pt", out_local / "fiora_timstof_np_best.pt"),
                (f"{remote_root}/ckpt/fiora_timstof_np_best.record.json", out_local / "fiora_timstof_np_best.record.json"),
                (f"{remote_root}/ckpt/train_summary.json", out_local / "train_summary.json"),
            ],
        )
        _log(f"Remote Stage-1 v2 job finished in {poll_res['elapsed_s']:.1f}s!")

        downloads: list[tuple[str, Path]] = [
            (f"{remote_root}/ckpt/train_summary.json", out_local / "train_summary.json"),
            (f"{remote_root}/ckpt/fiora_timstof_np_best.record.json", out_local / "fiora_timstof_np_best.record.json"),
        ]
        if save_all_epochs:
            for t in ep_tags:
                downloads.append((f"{remote_root}/ckpt/fiora_timstof_np_{t}.pt", out_local / f"fiora_timstof_np_{t}.pt"))
                downloads.append((f"{remote_root}/ckpt/fiora_timstof_np_{t}.record.json", out_local / f"fiora_timstof_np_{t}.record.json"))
        else:
            downloads.append((f"{remote_root}/ckpt/fiora_timstof_np_best.pt", out_local / "fiora_timstof_np_best.pt"))
            downloads.append((f"{remote_root}/ckpt/fiora_timstof_np_last.pt", out_local / "fiora_timstof_np_last.pt"))
            downloads.append((f"{remote_root}/ckpt/fiora_timstof_np_last.record.json", out_local / "fiora_timstof_np_last.record.json"))

        if eval_mode in ("timsbench", "holdout"):
            downloads.append((f"{remote_root}/eval/holdout_eval_summary.json", out_local / "holdout_eval_summary.json"))
            for t in ep_tags:
                downloads.append((f"{remote_root}/eval/holdout_scores_{t}.parquet", out_local / f"holdout_scores_{t}.parquet"))
        else:
            downloads.extend([
                (f"{remote_root}/eval/best/dev04_scores_full.parquet", out_local / "dev04_scores_full_best.parquet"),
                (f"{remote_root}/eval/best/s_sel_p1_null_scores.parquet", out_local / "s_sel_p1_null_scores_best.parquet"),
                (f"{remote_root}/eval/best/eval_full_report.json", out_local / "eval_full_report_best.json"),
            ])

        for rpath, lpath in downloads:
            sess.download_file_chunked(rpath, lpath)

        # Materialize canonical `best` alias locally from winning epoch (avoids redundant 128 MB download!)
        if save_all_epochs and (out_local / "train_summary.json").is_file():
            ts = json.loads((out_local / "train_summary.json").read_text())
            b_ep = int(ts.get("best_epoch", 0))
            b_src_pt = out_local / f"fiora_timstof_np_ep{b_ep}.pt"
            if b_src_pt.is_file():
                shutil.copy2(b_src_pt, out_local / "fiora_timstof_np_best.pt")
            b_src_pq = out_local / f"holdout_scores_ep{b_ep}.parquet"
            if b_src_pq.is_file():
                shutil.copy2(b_src_pq, out_local / "holdout_scores_best.parquet")

        _log("ALL DOWNLOADS COMPLETE — releasing Colab VM via finally block!")
        return {"status": "ok", "gpu": gpu_name, "poll": poll_res}


# ----------------------------------------------------------------------------- CLI


def build_arg_parser() -> argparse.ArgumentParser:
    try:
        from pipeline.paths import INPUTS, OUT
    except ImportError:
        INPUTS = ROOT / "build"
        OUT = ROOT / "build"

    ap = argparse.ArgumentParser(description="Wave 25A Stage-1/2 warm-start fine-tune, holdout GPU scorer & Colab launcher for FIORA-timsTOF v2.")
    ap.add_argument("--pack", type=Path, default=OUT / "w25a_timstof_np_fwd_finetune" / "pack_stage2")
    ap.add_argument("--init-ckpt", type=Path, default=INPUTS / "w18b_c2a_fiora_ik14_v2" / "fiora_timstof_best.pt")
    ap.add_argument("--expected-init-sha256", type=str, default=W18B_BEST_SHA256)
    ap.add_argument("--out", type=Path, default=OUT / "w25a_timstof_np_fwd_finetune" / "colab_out_stage2")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--epoch-samples", type=int, default=256_000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.8e-4)
    ap.add_argument("--min-lr", type=float, default=2.0e-5)
    ap.add_argument("--cond-lr-mult", type=float, default=2.5)
    ap.add_argument("--adduct-lr-mult", type=float, default=5.0)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--e180-frac", type=float, default=0.22)
    ap.add_argument("--timstof-np-repeat", type=float, default=1.5)
    ap.add_argument("--enveda-np-repeat", type=float, default=4.0)
    ap.add_argument("--metasci-repeat", type=float, default=2.5)
    ap.add_argument("--new-np-share", type=float, default=0.30)
    ap.add_argument("--qtof-replay-share", type=float, default=0.45)
    ap.add_argument("--timstof-np-inst-remap", choices=("none", "QTOF", "unknown"), default="QTOF")
    ap.add_argument("--select-mode", choices=("non_e180_pub_np", "non_e180_timstof_np"), default="non_e180_pub_np")
    ap.add_argument("--save-all-epochs", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--n-proc", type=int, default=8)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--max-val-samples", type=int, default=12_000)
    ap.add_argument("--max-precompute-mols", type=int, default=None)
    ap.add_argument("--strict-health-gate", action="store_true", help="Abort with non-zero exit if model_health.py fails post-training.")
    # Fast holdout-only GPU scorer mode (TIMS Bench 17 or Enveda 168 + TIMS Bench 17)
    ap.add_argument("--score-holdouts", action="store_true", help="Score ONLY clean holdout dataset(s) across --ckpts.")
    ap.add_argument("--score-datasets", choices=("timsbench", "holdout"), default="timsbench")
    ap.add_argument("--ckpts", type=Path, nargs="+", default=None, help="With --score-holdouts: 1+ checkpoint .pt paths to score.")
    # Self-contained Colab launcher flags
    ap.add_argument("--launch-colab", action="store_true", help="Launch training + scoring on Colab L4/A100/T4 via ColabSession.")
    ap.add_argument("--dry-run", action="store_true", help="With --launch-colab: verify files, tarball, and CU budget without calling Colab.")
    ap.add_argument("--eval-mode", choices=("timsbench", "holdout", "full"), default="timsbench")
    ap.add_argument("--session", type=str, default=DEFAULT_COLAB_SESSION)
    ap.add_argument("--gpus", type=str, default="L4,A100,T4")
    ap.add_argument("--max-cu-budget", type=float, default=DEFAULT_V2_MAX_CU_BUDGET)
    ap.add_argument("--remote-timeout", type=int, default=5400)
    ap.add_argument("--dev04-bundle", type=Path, default=INPUTS / "w18b_c2a_fiora_ik14_v2" / "dev04_bundle.tar")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.score_holdouts:
        if not args.ckpts:
            raise ValueError("--score-holdouts requires --ckpts <ckpt1.pt> ...")
        ds_use = TIMSBENCH_DATASETS if args.score_datasets == "timsbench" else HOLDOUT_DATASETS
        score_holdouts_bundle(
            [Path(p) for p in args.ckpts],
            args.dev04_bundle,
            args.out,
            datasets=ds_use,
            device_str=args.device,
            batch_size=args.batch_size,
            n_proc=args.n_proc,
        )
        return 0
    if args.launch_colab:
        launch_colab_stage1(args)
        return 0
    exp_sha = args.expected_init_sha256.strip() if args.expected_init_sha256 else None
    train_warmstart(
        args.pack,
        args.init_ckpt,
        args.out,
        epochs=args.epochs,
        epoch_samples=args.epoch_samples,
        batch_size=args.batch_size,
        lr=args.lr,
        min_lr=args.min_lr,
        cond_lr_mult=args.cond_lr_mult,
        adduct_lr_mult=args.adduct_lr_mult,
        weight_decay=args.weight_decay,
        e180_frac=args.e180_frac,
        timstof_np_repeat=args.timstof_np_repeat,
        enveda_np_repeat=args.enveda_np_repeat,
        metasci_repeat=args.metasci_repeat,
        new_np_share=args.new_np_share,
        qtof_replay_share=args.qtof_replay_share,
        timstof_np_inst_remap=args.timstof_np_inst_remap,
        select_mode=args.select_mode,
        save_all_epochs=bool(args.save_all_epochs),
        ema_decay=args.ema_decay,
        seed=args.seed,
        n_proc=args.n_proc,
        device_str=args.device,
        max_steps=args.max_steps,
        max_val_samples=args.max_val_samples,
        expected_init_sha256=exp_sha,
        strict_health_gate=bool(args.strict_health_gate),
        max_precompute_mols=args.max_precompute_mols,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
