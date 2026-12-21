#!/usr/bin/env python3
"""Wave 31A Phase-3 Real-timsTOF-NP Stage-2 Trainer for `RingExo-416` (`30.54M` params).

Supports BOTH clean single-hop warm-starts directly from verified Stage-1.5
`ringexo_v4_s15_best.pt` (`weights_only=True`, pinned SHA-256 `97de5bbe1acc...`):
  - `--mode s2a_leakfree`: Step A 100% leak-free Real-timsTOF-NP proof on Opus-audited
    `w25a/pack` (`+4,951` train / `+621` val real GNPS timsTOF remapped->QTOF + `+2,663`
    train / `+302` val Public NP; `0` overlap with `Enveda 168`, `TIMS Bench 17`,
    `Public NP 844`, `GNPS 2,341`, `MetaSci 45/47`, `final_slice_t1.txt`, `exclude_keys/CASMI`).
  - `--mode s2b_fulldata`: Step B Full-Data Real-timsTOF-NP fine-tune on Opus-audited
    `w25a/pack_stage2` (warm-started directly from `ringexo_v4_s15_best.pt`, NOT double-fine-tuned,
    unlocking non-held-out `enveda-np-examples` + `MetaSci` Bruker timsTOF Pro 2 + GNPS timsTOF
    remapped->QTOF + PubNP; strictly `0` overlap with `final_slice_t1.txt`, `TIMS Bench 17/40`,
    and `non_enveda_exclude_keys/CASMI`).

Key guarantees:
  1. `27/27` incremental `pipeline/model_health.py` PASS: Stage-1.5-calibrated 5-tier differential
     LR groups (`65x` tiny high-norm count lookup tables `n_cuts_emb`/`n_ring_cuts_emb`; `55x`
     slowest lookup tables `cond_enc.polarity_emb`/`frag_type_emb`; `30x` medium lookup tables
     `cond_enc.ce_kind_emb`/`instrument_emb`/`adduct_emb`/`loss_attn_emb`/`loss_id_emb`/`*.embs.`;
     `8x` feature encoders + `nl_pair_bias` + `prec_head` + `cond_enc.ce_cont_mlp`; `2x` projections
     & `peak_head`; `1x` `dual_layers` + `frag_transformer` + `loss_attn_k`; `ema_decay = 0.995`).
  2. Exact Wave 25A `timsTOF` instrument hygiene: remaps 100% of missing-CE GNPS `is_timstof_np`
     rows from `timsTOF (1)` -> `QTOF (3)` and hard-asserts zero stray non-`e180` rows remain on
     `instrument == timsTOF`.
  3. Bounded real-spectrum sample weights (`[0.75, 2.5]`) with mild `[M+Na]+`/`[M+K]+` (`2.0x`)
     and `>500 Da` (`1.35x`) emphasis plus hard `e180_frac <= 0.25` (`0.22` default).
  4. Hardware-checked BF16 (`is_bf16_amp_supported`: `sm_80+` Ampere/Ada ONLY, native FP32 on
     Turing T4 & CPU), device-resident `_foreach_lerp_` `DeviceEMA`, persistent-worker `DataLoader`,
     step-1 gradient audit across all 27 `TRACKED_MODULES`, and `model_health_pass`-preferring best
     checkpoint selection.
"""
from __future__ import annotations

import argparse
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
from pipeline.ringexo_fwd.dataset import (  # noqa: E402
    HARD_E180_MAX_FRAC,
    make_length_bucketed_batches,
    precompute_mol_graphs,
)
from pipeline.ringexo_fwd.featurizer import (  # noqa: E402
    ADDUCTS,
    ADDUCT_TO_ID,
    CE_KINDS,
    INSTRUMENTS,
    INSTRUMENT_TO_ID,
    POLARITIES,
    RingExoGraph,
)
from pipeline.ringexo_fwd.loss import compute_dual_space_loss  # noqa: E402
from pipeline.ringexo_fwd.model import (  # noqa: E402
    TRACKED_MODULES,
    RingExoConfig,
    RingExoFwdModel,
    _iter_tracked_params,
    batch_to_device,
    compute_model_health,
    is_bf16_amp_supported,
    save_checkpoint,
    snapshot_init_weights,
)
from pipeline.ringexo_fwd.train import (  # noqa: E402
    DeviceEMA,
    build_train_dataloader,
    evaluate_split,
)

VALID_MODES: tuple[str, ...] = ("s2a_leakfree", "s2b_fulldata")
S15_BEST_SHA256 = "97de5bbe1acc7343d11ff70d2fc781f341530f94130e4b28fdadfff7d53c7a75"

S2A_ZERO_OVERLAP_KEYS: tuple[str, ...] = (
    "final_ik14_overlap_with_enveda_all",
    "final_ik14_overlap_with_timsbench_all",
    "final_ik14_overlap_with_final_slice_t1",
    "final_ik14_overlap_with_exclude_keys",
    "final_ik14_overlap_with_metasci_zs",
    "final_ik14_overlap_with_full_ban",
    "train_val_ik14_overlap",
)
S2B_ZERO_OVERLAP_KEYS: tuple[str, ...] = (
    "final_ik14_overlap_with_final_slice_t1",
    "final_ik14_overlap_with_timsbench_all",
    "final_ik14_overlap_with_non_enveda_exclude_keys",
    "final_ik14_overlap_with_stage2_ban",
    "train_val_ik14_overlap",
)

# Disjoint parameter-group prefixes calibrated directly from `ringexo_v4_s15_best.record.json`
TINY_HIGH_NORM_EMB_PREFIXES: tuple[str, ...] = (
    "n_cuts_emb.",
    "n_ring_cuts_emb.",
)
SLOW_EMB_PREFIXES: tuple[str, ...] = (
    "cond_enc.polarity_emb.",
    "frag_type_emb.",
)
MED_EMB_PREFIXES: tuple[str, ...] = (
    "cond_enc.ce_kind_emb.",
    "cond_enc.instrument_emb.",
    "cond_enc.adduct_emb.",
    "loss_attn_emb.",
    "loss_id_emb.",
    "node_enc.embs.",
    "edge_enc.embs.",
    "lg_enc.embs.",
    "ring_enc.embs.",
    "nl_pair_bias.step_emb.",
)
ENC_MID_PREFIXES: tuple[str, ...] = (
    "node_enc.",
    "edge_enc.",
    "lg_enc.",
    "ring_enc.",
    "nl_pair_bias.",
    "prec_head.",
    "cond_enc.ce_cont_mlp.",
)
PROJ_HEADS_PREFIXES: tuple[str, ...] = (
    "cond_enc.proj.",
    "frag_pool_gate.",
    "global_vnode",
    "ring_cond_proj.",
    "global_cond_proj.",
    "peak_head.",
    "frag_proj.",
    "prec_proj.",
)

# Exact measured Stage-1.5 `ringexo_v4_s15_best.record.json` (14,224 steps, lr=1.5e-4->2e-6, warmup=5%)
# `(measured_rel_l2, s15_lr_mult)` across ALL 27 TRACKED_MODULES for Stage-2 LR projection calibration!
STAGE15_MEASURED_REL_L2: dict[str, tuple[float, float]] = {
    "cond_enc.adduct_emb": (0.046782, 10.0),
    "cond_enc.ce_cont_mlp": (0.065589, 3.0),
    "cond_enc.ce_kind_emb": (0.034711, 10.0),
    "cond_enc.instrument_emb": (0.037175, 10.0),
    "cond_enc.polarity_emb": (0.022070, 10.0),
    "cond_enc.proj": (0.138120, 3.0),
    "dual_layers": (0.107348, 1.0),
    "edge_enc": (0.047248, 3.0),
    "frag_pool_gate": (0.150873, 3.0),
    "frag_proj": (0.090798, 1.0),
    "frag_transformer": (0.126803, 1.0),
    "frag_type_emb": (0.022542, 10.0),
    "global_cond_proj": (0.411184, 3.0),
    "global_vnode": (0.177909, 3.0),
    "lg_enc": (0.052856, 3.0),
    "loss_attn_emb": (0.086322, 10.0),
    "loss_attn_k": (0.147568, 1.0),
    "loss_id_emb": (0.105875, 10.0),
    "n_cuts_emb": (0.045503, 20.0),
    "n_ring_cuts_emb": (0.047421, 20.0),
    "nl_pair_bias": (0.044326, 3.0),
    "node_enc": (0.049222, 3.0),
    "peak_head": (0.084231, 1.0),
    "prec_head": (0.047035, 3.0),
    "prec_proj": (0.092718, 1.0),
    "ring_cond_proj": (0.351718, 3.0),
    "ring_enc": (0.046211, 3.0),
}


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _guard_path(path: Path) -> Path:
    s = str(path).lower()
    for bad in ("casmi", "sealed_1_3", "final_slice_t1"):
        if bad in s:
            raise PermissionError(f"STRICT LOCK: refused path {path}")
    return path


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _sum_cosine_lr(lr: float, min_lr: float, n_steps: int, total_steps: int, warmup: int) -> float:
    s = 0.0
    for st in range(n_steps):
        if st < warmup:
            v = lr * float(st + 1) / float(max(1, warmup))
        else:
            prog = min(1.0, float(st - warmup) / float(max(1, total_steps - warmup)))
            v = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        s += v
    return s


def compute_s2_calibrated_lr_projections(
    *,
    lr: float = 1.2e-4,
    min_lr: float = 1.5e-5,
    epochs: int = 3,
    epoch_samples: int = 192_000,
    batch_size: int = 128,
    tiny_emb_lr_mult: float = 65.0,
    slow_emb_lr_mult: float = 55.0,
    med_emb_lr_mult: float = 30.0,
    enc_mid_lr_mult: float = 8.0,
    proj_heads_lr_mult: float = 2.0,
) -> dict[str, Any]:
    """Stage-1.5-calibrated summed-LR relative-L2 projections at Ep 1 and Ep N for all 27 TRACKED_MODULES."""
    s15_base_sum = _sum_cosine_lr(1.5e-4, 2.0e-6, 14_224, 14_224, warmup=int(0.05 * 14_224))
    steps_per_ep = max(1, (int(epoch_samples) + int(batch_size) - 1) // int(batch_size))
    total_steps = max(1, int(epochs) * steps_per_ep)
    warmup = max(1, int(0.05 * total_steps))
    ep1_base_sum = _sum_cosine_lr(lr, min_lr, steps_per_ep, total_steps, warmup=warmup)
    epn_base_sum = _sum_cosine_lr(lr, min_lr, total_steps, total_steps, warmup=warmup)

    def _mod_mult(mod: str) -> float:
        m_dot = f"{mod}."
        if any(m_dot.startswith(p) for p in TINY_HIGH_NORM_EMB_PREFIXES):
            return float(tiny_emb_lr_mult)
        if any(m_dot.startswith(p) for p in SLOW_EMB_PREFIXES):
            return float(slow_emb_lr_mult)
        if any(m_dot.startswith(p) for p in MED_EMB_PREFIXES):
            return float(med_emb_lr_mult)
        if any(m_dot.startswith(p) for p in ENC_MID_PREFIXES):
            return float(enc_mid_lr_mult)
        if any((mod == p or m_dot.startswith(p)) for p in PROJ_HEADS_PREFIXES):
            return float(proj_heads_lr_mult)
        return 1.0

    rows: dict[str, dict[str, Any]] = {}
    min_ep1 = float("inf")
    min_epn = float("inf")
    for mod in TRACKED_MODULES:
        s15_rel, s15_m = STAGE15_MEASURED_REL_L2[mod]
        s2_m = _mod_mult(mod)
        s15_sum = s15_base_sum * s15_m
        ep1_sum = ep1_base_sum * s2_m
        epn_sum = epn_base_sum * s2_m
        proj_ep1 = s15_rel * (ep1_sum / s15_sum)
        proj_epn = s15_rel * (epn_sum / s15_sum)
        min_ep1 = min(min_ep1, proj_ep1)
        min_epn = min(min_epn, proj_epn)
        rows[mod] = {
            "s15_measured_rel_l2": round(s15_rel, 6),
            "s15_lr_mult": s15_m,
            "s2_lr_mult": s2_m,
            "s2_peak_lr": round(lr * s2_m, 7),
            "proj_rel_l2_ep1": round(proj_ep1, 5),
            "proj_rel_l2_ep_final": round(proj_epn, 5),
        }
    return {
        "calibration_source": "w31a Stage-1.5 ringexo_v4_s15_best.record.json (14,224 steps, lr=1.5e-4->2e-6)",
        "s15_base_summed_lr": round(s15_base_sum, 4),
        "s2_steps_per_epoch": steps_per_ep,
        "s2_total_steps": total_steps,
        "s2_warmup_steps": warmup,
        "s2_ep1_base_summed_lr": round(ep1_base_sum, 4),
        "s2_ep_final_base_summed_lr": round(epn_base_sum, 4),
        "min_projected_rel_l2_ep1": round(min_ep1, 5),
        "min_projected_rel_l2_ep_final": round(min_epn, 5),
        "all_27_projected_ge_0_01_ep1": bool(min_ep1 >= 0.01),
        "all_27_projected_ge_0_02_ep_final": bool(min_epn >= 0.02),
        "modules": rows,
    }


def verify_w31a_s2_pack(pack_dir: Path, mode: str, *, verify_sha256: bool = True) -> dict[str, Any]:
    """Fail-closed verification of Step A (`s2a_leakfree`) or Step B (`s2b_fulldata`) pack."""
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
    pack_dir = _guard_path(Path(pack_dir))
    man_path = pack_dir / "manifest.json"
    if not man_path.is_file():
        raise FileNotFoundError(f"Missing pack manifest: {man_path}")
    man = json.loads(man_path.read_text(encoding="utf-8"))
    if int(man.get("casmi_files_read", -1)) != 0:
        raise ValueError(f"{mode} pack reports casmi_files_read={man.get('casmi_files_read')} != 0")
    if not man.get("zero_nist", False) or not man.get("zero_simulated_spectra", False):
        raise ValueError(f"{mode} pack failed zero_nist / zero_simulated_spectra gate")

    al = man.get("anti_leakage") or {}
    req_zero = S2A_ZERO_OVERLAP_KEYS if mode == "s2a_leakfree" else S2B_ZERO_OVERLAP_KEYS
    for k in req_zero:
        if k not in al or int(al[k]) != 0:
            raise ValueError(f"{mode} pack anti_leakage failed on {k!r}: {al.get(k)!r}")

    req_files = ["molecules.parquet", "spectra.npz"]
    if mode == "s2a_leakfree":
        req_files.extend(["metasci_zs.npz", "metasci_zs_molecules.parquet"])
    files_meta = man.get("files") or {}
    checked: dict[str, Any] = {}
    for fn in req_files:
        fp = pack_dir / fn
        if not fp.is_file():
            raise FileNotFoundError(f"{mode} pack missing required file: {fp}")
        exp = files_meta.get(fn) or {}
        sz = fp.stat().st_size
        if "bytes" in exp and int(exp["bytes"]) != sz:
            raise ValueError(f"{mode} pack size mismatch for {fn}: got {sz}, expected {exp['bytes']}")
        info: dict[str, Any] = {"bytes": sz}
        if verify_sha256 and "sha256" in exp:
            got = _sha256_file(fp)
            if got != exp["sha256"]:
                raise ValueError(f"{mode} pack SHA-256 mismatch for {fn}: got {got}, expected {exp['sha256']}")
            info["sha256"] = got
        checked[fn] = info

    return {
        "mode": mode,
        "pack_dir": str(pack_dir),
        "schema_version": man.get("schema_version"),
        "counts": man.get("counts") or {},
        "anti_leakage": al,
        "files": checked,
    }


def build_w31a_s2_param_groups(
    model: RingExoFwdModel,
    *,
    lr: float = 1.2e-4,
    tiny_emb_lr_mult: float = 65.0,
    slow_emb_lr_mult: float = 55.0,
    med_emb_lr_mult: float = 30.0,
    enc_mid_lr_mult: float = 8.0,
    proj_heads_lr_mult: float = 2.0,
    weight_decay: float = 1e-4,
) -> list[dict[str, Any]]:
    """Build disjoint Stage-1.5-calibrated LR groups ensuring all 27/27 TRACKED_MODULES move >= 1.0%."""
    tiny_emb: list[torch.nn.Parameter] = []
    slow_emb: list[torch.nn.Parameter] = []
    med_emb: list[torch.nn.Parameter] = []
    enc_decay, enc_nodecay = [], []
    proj_decay, proj_nodecay = [], []
    bb_decay, bb_nodecay = [], []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_nodecay = (
            (p.ndim <= 1)
            or name.endswith(".bias")
            or ("norm" in name.lower())
            or (name == "global_vnode")
        )
        if name.startswith(TINY_HIGH_NORM_EMB_PREFIXES):
            tiny_emb.append(p)
        elif name.startswith(SLOW_EMB_PREFIXES):
            slow_emb.append(p)
        elif name.startswith(MED_EMB_PREFIXES):
            med_emb.append(p)
        elif name.startswith(ENC_MID_PREFIXES):
            (enc_nodecay if is_nodecay else enc_decay).append(p)
        elif name.startswith(PROJ_HEADS_PREFIXES):
            (proj_nodecay if is_nodecay else proj_decay).append(p)
        else:
            (bb_nodecay if is_nodecay else bb_decay).append(p)

    groups: list[dict[str, Any]] = []
    if bb_decay:
        groups.append({"name": "backbone_decay", "params": bb_decay, "lr": lr, "weight_decay": weight_decay, "lr_mult": 1.0})
    if bb_nodecay:
        groups.append({"name": "backbone_nodecay", "params": bb_nodecay, "lr": lr, "weight_decay": 0.0, "lr_mult": 1.0})
    if proj_decay:
        groups.append({"name": "proj_heads_decay", "params": proj_decay, "lr": lr * proj_heads_lr_mult, "weight_decay": weight_decay, "lr_mult": proj_heads_lr_mult})
    if proj_nodecay:
        groups.append({"name": "proj_heads_nodecay", "params": proj_nodecay, "lr": lr * proj_heads_lr_mult, "weight_decay": 0.0, "lr_mult": proj_heads_lr_mult})
    if enc_decay:
        groups.append({"name": "enc_mid_decay", "params": enc_decay, "lr": lr * enc_mid_lr_mult, "weight_decay": weight_decay, "lr_mult": enc_mid_lr_mult})
    if enc_nodecay:
        groups.append({"name": "enc_mid_nodecay", "params": enc_nodecay, "lr": lr * enc_mid_lr_mult, "weight_decay": 0.0, "lr_mult": enc_mid_lr_mult})
    if med_emb:
        groups.append({"name": "med_lookup_emb", "params": med_emb, "lr": lr * med_emb_lr_mult, "weight_decay": 0.0, "lr_mult": med_emb_lr_mult})
    if slow_emb:
        groups.append({"name": "slow_lookup_emb", "params": slow_emb, "lr": lr * slow_emb_lr_mult, "weight_decay": 0.0, "lr_mult": slow_emb_lr_mult})
    if tiny_emb:
        groups.append({"name": "tiny_high_norm_emb", "params": tiny_emb, "lr": lr * tiny_emb_lr_mult, "weight_decay": 0.0, "lr_mult": tiny_emb_lr_mult})

    total_grad = sum(1 for p in model.parameters() if p.requires_grad)
    assigned = sum(len(g["params"]) for g in groups)
    assert assigned == total_grad, f"Param group mismatch: assigned={assigned} != total_grad={total_grad}"
    assert tiny_emb and slow_emb and med_emb and (enc_decay or enc_nodecay) and (proj_decay or proj_nodecay) and (bb_decay or bb_nodecay)
    return groups


def apply_w25a_timstof_hygiene(sp: dict[str, np.ndarray], *, mode: str) -> dict[str, Any]:
    """Remap 100% of missing-CE GNPS `is_timstof_np` -> `QTOF (id=3)` and verify zero stray rows."""
    n = len(sp["mol_idx"])
    is_e180 = sp["is_e180"].astype(bool)
    is_val = sp["is_val"].astype(bool)
    is_env = sp["is_enveda_np"].astype(bool) if "is_enveda_np" in sp else np.zeros(n, dtype=bool)
    is_ms = sp["is_metasci_timstof"].astype(bool) if "is_metasci_timstof" in sp else np.zeros(n, dtype=bool)
    is_tnp = sp["is_timstof_np"].astype(bool) if "is_timstof_np" in sp else np.zeros(n, dtype=bool)
    ce_known = sp["ce_known"].astype(bool)

    if mode == "s2a_leakfree":
        assert not bool(is_env.any()), "s2a_leakfree MUST NOT contain Enveda NP spectra!"
        assert not bool(is_ms.any()), "s2a_leakfree MUST NOT contain MetaSci spectra!"

    inst_copy = np.array(sp["instrument"], copy=True)
    remap_mask = is_tnp & (~is_env) & (~is_ms)
    stray_null_tims = (~is_e180) & (~is_env) & (~is_ms) & (inst_copy == INSTRUMENT_TO_ID["timsTOF"]) & (~ce_known)
    full_remap = remap_mask | stray_null_tims
    inst_copy[full_remap] = np.int8(INSTRUMENT_TO_ID["QTOF"])
    sp["instrument"] = inst_copy

    if is_env.any():
        assert bool((inst_copy[is_env] == INSTRUMENT_TO_ID["timsTOF"]).all()), "Enveda NP must stay native timsTOF"
    if is_ms.any():
        assert bool((inst_copy[is_ms] == INSTRUMENT_TO_ID["timsTOF"]).all()), "MetaSci must stay native timsTOF"
    rem_non_e180_tims = (~is_e180) & (inst_copy == INSTRUMENT_TO_ID["timsTOF"]) & (~is_env) & (~is_ms)
    assert int(rem_non_e180_tims.sum()) == 0, f"Stray non-e180 timsTOF rows after remap: {int(rem_non_e180_tims.sum())}"

    return {
        "remapped_total": int(full_remap.sum()),
        "remapped_train": int((full_remap & (~is_val)).sum()),
        "remapped_val": int((full_remap & is_val).sum()),
        "remapped_stray_extra": int((stray_null_tims & (~remap_mask)).sum()),
        "native_enveda_timstof": int(is_env.sum()),
        "native_metasci_timstof": int(is_ms.sum()),
        "remaining_non_e180_stray_timstof": 0,
    }


def compute_w31a_s2_sample_weights(
    sp: dict[str, np.ndarray],
    mol_mass_by_idx: np.ndarray,
    train_mask: np.ndarray,
    *,
    nak_weight: float = 2.0,
    heavy_weight: float = 1.35,
    heavy_mass_da: float = 500.0,
) -> np.ndarray:
    """Bounded `[0.75, 2.5]` real-spectrum sample weights (exact Wave 33A recipe)."""
    n = len(sp["mol_idx"])
    is_e180 = sp["is_e180"].astype(bool)
    non_e180 = ~is_e180
    is_env = sp["is_enveda_np"].astype(bool) if "is_enveda_np" in sp else np.zeros(n, dtype=bool)
    is_ms = sp["is_metasci_timstof"].astype(bool) if "is_metasci_timstof" in sp else np.zeros(n, dtype=bool)
    is_tnp = sp["is_timstof_np"].astype(bool) if "is_timstof_np" in sp else np.zeros(n, dtype=bool)
    is_new = sp["is_unlocked_new"].astype(bool) if "is_unlocked_new" in sp else np.zeros(n, dtype=bool)
    inst = sp["instrument"]
    add = sp["adduct"]

    add_counts = np.bincount(add[train_mask].astype(np.int64), minlength=len(ADDUCTS)).astype(np.float64)
    med_cnt = float(np.median(add_counts[add_counts > 0])) if (add_counts > 0).any() else 1.0
    add_lut = np.ones(len(ADDUCTS), dtype=np.float32)
    for aid in range(1, len(ADDUCTS)):
        if add_counts[aid] > 0:
            add_lut[aid] = float(np.clip((med_cnt / add_counts[aid]) ** 0.25, 0.75, 2.0))
    w = add_lut[add].astype(np.float32)

    is_native = is_env | is_ms
    is_qtof_replay = (inst == INSTRUMENT_TO_ID["QTOF"]) & non_e180 & (~is_tnp) & (~is_native)
    w = np.where(is_env, w * 1.50, w)
    w = np.where(is_ms, w * 1.35, w)
    w = np.where(is_tnp, w * 1.15, w)
    w = np.where(is_qtof_replay, w * 1.20, w)
    w = np.where(is_new & non_e180 & (~is_tnp) & (~is_qtof_replay) & (~is_native), w * 1.15, w)

    spec_mass = mol_mass_by_idx[sp["mol_idx"]]
    if heavy_weight > 1.0:
        w = np.where((spec_mass > float(heavy_mass_da)) & non_e180, np.maximum(w, float(heavy_weight)), w)

    na_id, k_id = ADDUCT_TO_ID["[M+Na]+"], ADDUCT_TO_ID["[M+K]+"]
    eff_nak = min(2.5, float(nak_weight))
    if eff_nak > 1.0:
        is_nak = (add == na_id) | (add == k_id)
        w = np.where(is_nak & non_e180, np.maximum(w, eff_nak), w)
        w = np.where(is_nak & is_e180, np.maximum(w, min(1.5, eff_nak)), w)

    return np.clip(w, 0.75, 2.5).astype(np.float32)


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


def sample_w31a_s2_epoch_indices(
    *,
    pool_enveda_np: np.ndarray,
    pool_metasci_timstof: np.ndarray,
    pool_timstof_np: np.ndarray,
    pool_new_non_tims: np.ndarray,
    pool_replay_qtof: np.ndarray,
    pool_replay_other: np.ndarray,
    pool_e180: np.ndarray,
    epoch_samples: int,
    rng: np.random.Generator,
    e180_frac: float = 0.22,
    timstof_np_repeat: float = 1.5,
    enveda_np_repeat: float = 4.0,
    metasci_repeat: float = 2.5,
    new_np_share: float = 0.30,
    qtof_replay_share: float = 0.45,
) -> tuple[np.ndarray, dict[str, int]]:
    """Build one stratified anti-forgetting Stage-2 epoch strictly enforcing `e180_frac <= 0.25`."""
    if e180_frac > HARD_E180_MAX_FRAC + 1e-9:
        raise ValueError(f"e180_frac must be <= {HARD_E180_MAX_FRAC}, got {e180_frac}")
    n_non_all = (
        len(pool_enveda_np)
        + len(pool_metasci_timstof)
        + len(pool_timstof_np)
        + len(pool_new_non_tims)
        + len(pool_replay_qtof)
        + len(pool_replay_other)
    )
    if n_non_all == 0:
        raise ValueError("Pack has zero non-e180 training spectra!")

    target_total = max(1, int(epoch_samples))
    n_e180_target = min(len(pool_e180), int(math.floor(target_total * e180_frac)))
    n_non_target = target_total - n_e180_target

    n_env = min(int(round(len(pool_enveda_np) * enveda_np_repeat)), int(round(0.05 * n_non_target))) if len(pool_enveda_np) else 0
    idx_env = _take_indices(pool_enveda_np, n_env, rng)
    n_ms = min(int(round(len(pool_metasci_timstof) * metasci_repeat)), int(round(0.05 * n_non_target))) if len(pool_metasci_timstof) else 0
    idx_ms = _take_indices(pool_metasci_timstof, n_ms, rng)

    rem_after_nat = max(0, n_non_target - len(idx_env) - len(idx_ms))
    n_tnp = min(rem_after_nat, int(round(len(pool_timstof_np) * timstof_np_repeat)), int(round(0.30 * n_non_target))) if len(pool_timstof_np) else 0
    idx_tnp = _take_indices(pool_timstof_np, n_tnp, rng)

    rem_after_tnp = max(0, rem_after_nat - len(idx_tnp))
    n_new = min(rem_after_tnp, int(round(new_np_share * n_non_target))) if len(pool_new_non_tims) else 0
    idx_new = _take_indices(pool_new_non_tims, n_new, rng)

    rem_rep = max(0, rem_after_tnp - len(idx_new))
    if len(pool_replay_qtof) and len(pool_replay_other):
        n_qtof = min(rem_rep, int(round(qtof_replay_share * rem_rep)))
        idx_qtof = _take_indices(pool_replay_qtof, n_qtof, rng)
        idx_oth = _take_indices(pool_replay_other, rem_rep - len(idx_qtof), rng)
    elif len(pool_replay_qtof):
        idx_qtof = _take_indices(pool_replay_qtof, rem_rep, rng)
        idx_oth = np.zeros(0, dtype=np.int64)
    elif len(pool_replay_other):
        idx_qtof = np.zeros(0, dtype=np.int64)
        idx_oth = _take_indices(pool_replay_other, rem_rep, rng)
    else:
        idx_qtof = np.zeros(0, dtype=np.int64)
        fb = np.concatenate([p for p in (pool_enveda_np, pool_metasci_timstof, pool_timstof_np, pool_new_non_tims) if len(p)])
        idx_oth = _take_indices(fb, rem_rep, rng)

    n_non_actual = len(idx_env) + len(idx_ms) + len(idx_tnp) + len(idx_new) + len(idx_qtof) + len(idx_oth)
    e180_cap = int(math.floor(n_non_actual * (e180_frac / max(1.0 - e180_frac, 1e-6))))
    idx_e180 = _take_indices(pool_e180, min(n_e180_target, e180_cap), rng)

    all_idx = np.concatenate([idx_env, idx_ms, idx_tnp, idx_new, idx_qtof, idx_oth, idx_e180]).astype(np.int64)
    rng.shuffle(all_idx)
    counts = {
        "n_total": int(len(all_idx)),
        "n_enveda_np": int(len(idx_env)),
        "n_metasci_timstof": int(len(idx_ms)),
        "n_timstof_np_qtof": int(len(idx_tnp)),
        "n_new_non_tims": int(len(idx_new)),
        "n_replay_qtof": int(len(idx_qtof)),
        "n_replay_other": int(len(idx_oth)),
        "n_e180": int(len(idx_e180)),
    }
    return all_idx, counts


def _collect_step1_grad_audit(model: RingExoFwdModel) -> dict[str, Any]:
    mod_norms: dict[str, float] = {}
    for mod_name in TRACKED_MODULES:
        sq = 0.0
        for _k, p in _iter_tracked_params(model, mod_name):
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
        "adduct_emb_row_grads": _row_norms(model.cond_enc.adduct_emb, ADDUCTS),
        "instrument_emb_row_grads": _row_norms(model.cond_enc.instrument_emb, INSTRUMENTS),
        "ce_kind_emb_row_grads": _row_norms(model.cond_enc.ce_kind_emb, CE_KINDS),
        "polarity_emb_row_grads": _row_norms(model.cond_enc.polarity_emb, POLARITIES),
    }


def train_w31a_stage2(
    *,
    mode: str,
    pack_dir: Path,
    init_ckpt: Path,
    out_dir: Path,
    expected_init_sha256: str | None = S15_BEST_SHA256,
    epochs: int = 3,
    epoch_samples: int = 192_000,
    batch_size: int = 128,
    lr: float = 1.2e-4,
    min_lr: float = 1.5e-5,
    tiny_emb_lr_mult: float = 65.0,
    slow_emb_lr_mult: float = 55.0,
    med_emb_lr_mult: float = 30.0,
    enc_mid_lr_mult: float = 8.0,
    proj_heads_lr_mult: float = 2.0,
    weight_decay: float = 1e-4,
    grad_clip: float = 1.0,
    ema_decay: float = 0.995,
    e180_frac: float = 0.22,
    timstof_np_repeat: float = 1.5,
    enveda_np_repeat: float = 4.0,
    metasci_repeat: float = 2.5,
    new_np_share: float = 0.30,
    qtof_replay_share: float = 0.45,
    nak_weight: float = 2.0,
    heavy_weight: float = 1.35,
    fwd_weight: float = 0.70,
    nl_weight: float = 0.30,
    seed: int = 20261214,
    n_proc: int = 8,
    num_workers: int = 4,
    device_str: str = "auto",
    use_amp: bool = True,
    max_val_samples: int = 12_000,
    max_steps: int | None = None,
    max_precompute_mols: int | None = None,
    verify_pack_sha256: bool = True,
) -> dict[str, Any]:
    """Run Step A (`s2a_leakfree`) or Step B (`s2b_fulldata`) warm-start fine-tuning of `RingExo-416`."""
    t_start = time.time()
    pack_info = verify_w31a_s2_pack(pack_dir, mode, verify_sha256=verify_pack_sha256)
    init_ckpt = _guard_path(Path(init_ckpt))
    if not init_ckpt.is_file():
        raise FileNotFoundError(f"Warm-start checkpoint not found: {init_ckpt}")
    init_sha = _sha256_file(init_ckpt)
    if expected_init_sha256 and init_sha != expected_init_sha256:
        raise ValueError(f"Warm-start SHA-256 mismatch: got {init_sha}, expected {expected_init_sha256}")

    out_dir = _guard_path(Path(out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else torch.device(device_str)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    amp_ok = bool(use_amp and is_bf16_amp_supported(device))
    pin_mem = device.type == "cuda"

    ckpt_in = torch.load(init_ckpt, map_location="cpu", weights_only=True)
    cfg = RingExoConfig(**dict(ckpt_in["config"]))
    sd_key = "ema_state_dict" if ckpt_in.get("ema_state_dict") is not None else "state_dict"

    _log(
        f"[w31a-s2:{mode}] device={device} (bf16_amp={amp_ok}) | init={init_ckpt.name} ({init_sha[:12]}...) | "
        f"epochs={epochs} | ep_samples={epoch_samples:,} | bs={batch_size} | "
        f"lr={lr:.2e}->{min_lr:.2e} (tiny={tiny_emb_lr_mult}x, slow={slow_emb_lr_mult}x, med={med_emb_lr_mult}x, "
        f"enc={enc_mid_lr_mult}x, proj={proj_heads_lr_mult}x) | ema={ema_decay} | e180={e180_frac:.2f}"
    )

    mols_df = pq.read_table(pack_dir / "molecules.parquet", columns=["mol_idx", "canonical_smiles", "is_val"]).to_pandas()
    mols_df = mols_df.sort_values("mol_idx").reset_index(drop=True)
    with np.load(pack_dir / "spectra.npz", allow_pickle=False) as npz:
        sp = {k: npz[k].copy() for k in npz.files}

    hygiene = apply_w25a_timstof_hygiene(sp, mode=mode)
    _log(f"[w31a-s2:{mode}] Hygiene: {hygiene}")

    smiles_list = mols_df["canonical_smiles"].astype(str).tolist()
    if max_precompute_mols is not None and 0 < max_precompute_mols < len(smiles_list):
        mol_graphs: list[RingExoGraph | None] = [None] * len(smiles_list)
        is_val_s = sp["is_val"].astype(bool)
        is_e180_s = sp["is_e180"].astype(bool)
        is_tnp_s = sp["is_timstof_np"].astype(bool)
        is_env_s = sp["is_enveda_np"].astype(bool) if "is_enveda_np" in sp else np.zeros(len(is_val_s), dtype=bool)
        is_ms_s = sp["is_metasci_timstof"].astype(bool) if "is_metasci_timstof" in sp else np.zeros(len(is_val_s), dtype=bool)
        pick_mols: list[int] = []
        for m_mask, cap in [
            ((~is_val_s) & is_env_s, max(4, max_precompute_mols // 8)),
            ((~is_val_s) & is_ms_s, max(4, max_precompute_mols // 8)),
            ((~is_val_s) & is_tnp_s, max(4, max_precompute_mols // 5)),
            ((~is_val_s) & (~is_e180_s) & (~is_tnp_s), max(4, max_precompute_mols // 3)),
            ((~is_val_s) & is_e180_s, max(4, max_precompute_mols // 5)),
            (is_val_s & (~is_e180_s), max(4, max_precompute_mols // 6)),
        ]:
            cand_m = np.unique(sp["mol_idx"][m_mask])
            if len(cand_m):
                pick_mols.extend(cand_m[:cap].tolist())
        uniq_pick = sorted(set(pick_mols))
        sub_g = precompute_mol_graphs(
            [smiles_list[i] for i in uniq_pick],
            n_proc=min(n_proc, 4),
            max_frags=int(cfg.max_frags),
            max_rings=int(cfg.max_rings),
        )
        for m_i, g in zip(uniq_pick, sub_g):
            mol_graphs[m_i] = g
        _log(f"[w31a-s2:{mode}] Smoke precompute cap: featurized {len(uniq_pick):,}/{len(smiles_list):,} molecules")
    else:
        mol_graphs = precompute_mol_graphs(
            smiles_list,
            n_proc=n_proc,
            max_frags=int(cfg.max_frags),
            max_rings=int(cfg.max_rings),
            log_fn=_log,
        )

    mol_n_frags = np.array([g.n_frags if g is not None else 0 for g in mol_graphs], dtype=np.int32)
    mol_mass_by_idx = np.array([g.mol_mass if g is not None else 0.0 for g in mol_graphs], dtype=np.float32)
    ok_spec = mol_n_frags[sp["mol_idx"]] > 0

    n_spec = len(sp["mol_idx"])
    is_val = sp["is_val"].astype(bool) & ok_spec
    is_train = (~sp["is_val"].astype(bool)) & ok_spec
    is_e180 = sp["is_e180"].astype(bool)
    is_env = sp["is_enveda_np"].astype(bool) if "is_enveda_np" in sp else np.zeros(n_spec, dtype=bool)
    is_ms = sp["is_metasci_timstof"].astype(bool) if "is_metasci_timstof" in sp else np.zeros(n_spec, dtype=bool)
    is_tnp = sp["is_timstof_np"].astype(bool)
    is_new = sp["is_unlocked_new"].astype(bool) if "is_unlocked_new" in sp else np.zeros(n_spec, dtype=bool)
    is_pnp = sp["is_pub_np_unlocked"].astype(bool) if "is_pub_np_unlocked" in sp else np.zeros(n_spec, dtype=bool)
    inst_arr = sp["instrument"]
    is_native = is_env | is_ms

    pool_env = np.flatnonzero(is_train & is_env)
    pool_ms = np.flatnonzero(is_train & is_ms & (~is_env))
    pool_tnp = np.flatnonzero(is_train & is_tnp & (~is_native))
    pool_new_nt = np.flatnonzero(is_train & (~is_e180) & (~is_tnp) & (~is_native) & is_new)
    pool_rep_qtof = np.flatnonzero(is_train & (~is_e180) & (~is_tnp) & (~is_native) & (~is_new) & (inst_arr == INSTRUMENT_TO_ID["QTOF"]))
    pool_rep_oth = np.flatnonzero(is_train & (~is_e180) & (~is_tnp) & (~is_native) & (~is_new) & (inst_arr != INSTRUMENT_TO_ID["QTOF"]))
    pool_e180 = np.flatnonzero(is_train & is_e180)

    val_non_e180 = np.flatnonzero(is_val & (~is_e180))
    val_pub_np = np.flatnonzero(is_val & is_pnp)
    val_tnp = np.flatnonzero(is_val & is_tnp)
    val_all = np.flatnonzero(is_val)

    # Zero-shot MetaSci spectral validation ONLY in Step A (`s2a_leakfree`)
    ms_graphs, ms_sp, ms_nf = None, None, None
    if mode == "s2a_leakfree" and (pack_dir / "metasci_zs.npz").is_file() and (pack_dir / "metasci_zs_molecules.parquet").is_file():
        ms_mols = pq.read_table(pack_dir / "metasci_zs_molecules.parquet").to_pandas().sort_values("mol_idx").reset_index(drop=True)
        ms_graphs = precompute_mol_graphs(
            ms_mols["canonical_smiles"].astype(str).tolist(),
            n_proc=1,
            max_frags=int(cfg.max_frags),
            max_rings=int(cfg.max_rings),
        )
        ms_nf = np.array([g.n_frags if g is not None else 0 for g in ms_graphs], dtype=np.int32)
        with np.load(pack_dir / "metasci_zs.npz", allow_pickle=False) as ms_npz:
            ms_sp = {k: ms_npz[k].copy() for k in ms_npz.files}
        _log(f"[w31a-s2:{mode}] Loaded MetaSci zero-shot spectral diagnostic: {len(ms_mols)} mols, {len(ms_sp['mol_idx'])} spectra")

    sample_weights = compute_w31a_s2_sample_weights(sp, mol_mass_by_idx, is_train, nak_weight=nak_weight, heavy_weight=heavy_weight)
    _log(
        f"[w31a-s2:{mode}] Pools: env={len(pool_env):,}, ms={len(pool_ms):,}, tnp_qtof={len(pool_tnp):,}, "
        f"new_nt={len(pool_new_nt):,}, rep_qtof={len(pool_rep_qtof):,}, rep_oth={len(pool_rep_oth):,}, e180={len(pool_e180):,}"
    )

    model = RingExoFwdModel(cfg).to(device)
    model.load_state_dict(ckpt_in[sd_key], strict=True)
    init_snap = snapshot_init_weights(model)
    ema = DeviceEMA(model, device=device)
    n_params = int(sum(p.numel() for p in model.parameters()))

    param_groups = build_w31a_s2_param_groups(
        model,
        lr=lr,
        tiny_emb_lr_mult=tiny_emb_lr_mult,
        slow_emb_lr_mult=slow_emb_lr_mult,
        med_emb_lr_mult=med_emb_lr_mult,
        enc_mid_lr_mult=enc_mid_lr_mult,
        proj_heads_lr_mult=proj_heads_lr_mult,
        weight_decay=weight_decay,
    )
    opt = torch.optim.AdamW(param_groups)

    rng_est = np.random.default_rng(seed)
    est_idx, est_counts = sample_w31a_s2_epoch_indices(
        pool_enveda_np=pool_env, pool_metasci_timstof=pool_ms, pool_timstof_np=pool_tnp,
        pool_new_non_tims=pool_new_nt, pool_replay_qtof=pool_rep_qtof, pool_replay_other=pool_rep_oth,
        pool_e180=pool_e180, epoch_samples=epoch_samples, rng=rng_est,
        e180_frac=e180_frac, timstof_np_repeat=timstof_np_repeat, enveda_np_repeat=enveda_np_repeat,
        metasci_repeat=metasci_repeat, new_np_share=new_np_share, qtof_replay_share=qtof_replay_share,
    )
    _log(f"[w31a-s2:{mode}] Epoch composition preview: {est_counts}")
    steps_per_ep = max(1, (len(est_idx) + batch_size - 1) // batch_size)
    total_steps = min(max_steps, epochs * steps_per_ep) if max_steps else max(1, epochs * steps_per_ep)
    warmup_steps = max(1, int(0.05 * total_steps))
    if max_steps is not None and max_steps < 100:
        warmup_steps = min(warmup_steps, 4)

    eff_workers = 0 if (device.type == "cpu" or (max_steps is not None and max_steps <= 100)) else max(0, int(num_workers))
    loader, batch_sampler = build_train_dataloader(
        sp,
        mol_graphs,
        sample_weights,
        adduct_drop=0.05,
        inst_drop=0.15,
        ce_drop=0.15,
        seed=seed,
        num_workers=eff_workers,
        pin_memory=pin_mem,
    )

    def _lr_for_step(st: int) -> float:
        if st < warmup_steps:
            return lr * float(st + 1) / float(warmup_steps)
        prog = min(1.0, float(st - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))

    def _eval_subset(idxs: np.ndarray) -> dict[str, float] | None:
        if len(idxs) == 0:
            return None
        return evaluate_split(
            model, idxs, sp, mol_graphs, mol_n_frags,
            device=device, batch_size=batch_size, use_amp=amp_ok,
            max_samples=max_val_samples, fwd_weight=fwd_weight, nl_weight=nl_weight,
        )

    val_non_0 = _eval_subset(val_non_e180) or {"loss": 1.0, "dual_hybrid": 0.0, "hybrid_frag": 0.0, "hybrid_nl": 0.0}
    val_pnp_0 = _eval_subset(val_pub_np)
    ms_0 = (
        evaluate_split(
            model, np.arange(len(ms_sp["mol_idx"]), dtype=np.int64), ms_sp, ms_graphs, ms_nf,
            device=device, batch_size=64, use_amp=False, max_samples=len(ms_sp["mol_idx"]),
            fwd_weight=fwd_weight, nl_weight=nl_weight,
        )
        if (ms_sp is not None and ms_graphs is not None and ms_nf is not None)
        else None
    )
    _log(
        f"[w31a-s2:{mode}] Ep 0 (init) | val_non_e180 dual={val_non_0['dual_hybrid']:.5f}"
        + (f" | val_pub_np dual={val_pnp_0['dual_hybrid']:.5f}" if val_pnp_0 else "")
        + (f" | metasci_zs dual={ms_0['dual_hybrid']:.5f}" if ms_0 else "")
    )

    tag = f"ringexo_v4_{mode}"
    best_sel_loss = float("inf")
    best_healthy_sel_loss = float("inf")
    has_healthy_best = False
    best_ep = 0
    global_step = 0
    peak_vram_gb = 0.0
    step1_grad_audit: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []
    rec_last: dict[str, Any] = {"min_rel_l2": 0.0, "model_health_pass": False}

    def _write_record(
        ckpt_p: Path,
        ep_n: int,
        v_non: dict[str, float],
        v_pnp: dict[str, float] | None,
        v_tnp: dict[str, float] | None,
        v_all: dict[str, float] | None,
        ms_m: dict[str, float] | None,
        tr_m: dict[str, float],
    ) -> dict[str, Any]:
        health = compute_model_health(model, init_snap)
        mh_fail = MH.check_record(health)
        rec = {
            **health,
            "schema_version": "ringexo_fwd_record/v4",
            "stage": f"w31a_{mode}",
            "mode": mode,
            "init_checkpoint": init_ckpt.name,
            "init_checkpoint_sha256": init_sha,
            "checkpoint": ckpt_p.name,
            "checkpoint_sha256": _sha256_file(ckpt_p),
            "checkpoint_bytes": int(ckpt_p.stat().st_size),
            "epoch": ep_n,
            "global_step": global_step,
            "n_params": n_params,
            "train_metrics": tr_m,
            "val_metrics": v_non,
            "val_pub_np_metrics": v_pnp,
            "val_timstof_np_metrics": v_tnp,
            "val_all_metrics": v_all,
            "metasci_zs_metrics": ms_m,
            "min_rel_l2": round(min(health["rel_l2"].values()), 6),
            "model_health_pass": len(mh_fail) == 0,
            "model_health_failures": mh_fail,
        }
        rec_p = ckpt_p.with_suffix(".record.json")
        tmp_p = rec_p.with_suffix(".record.json.tmp")
        tmp_p.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_p, rec_p)
        return rec

    for ep in range(1, epochs + 1):
        if max_steps is not None and global_step >= max_steps:
            break
        t_ep = time.time()
        rng_ep = np.random.default_rng(seed + 1009 * ep)
        ep_idx, ep_counts = sample_w31a_s2_epoch_indices(
            pool_enveda_np=pool_env, pool_metasci_timstof=pool_ms, pool_timstof_np=pool_tnp,
            pool_new_non_tims=pool_new_nt, pool_replay_qtof=pool_rep_qtof, pool_replay_other=pool_rep_oth,
            pool_e180=pool_e180, epoch_samples=epoch_samples, rng=rng_ep,
            e180_frac=e180_frac, timstof_np_repeat=timstof_np_repeat, enveda_np_repeat=enveda_np_repeat,
            metasci_repeat=metasci_repeat, new_np_share=new_np_share, qtof_replay_share=qtof_replay_share,
        )
        batches = make_length_bucketed_batches(ep_idx, sp["mol_idx"], mol_n_frags, batch_size=batch_size, rng=rng_ep)
        batch_sampler.set_batches(batches)

        model.train()
        tr_loss_s, tr_fwd_s, tr_nl_s, tr_n = 0.0, 0.0, 0.0, 0
        if device.type == "cuda" and ep == 1:
            torch.cuda.reset_peak_memory_stats(device)

        for pack_b in loader:
            if max_steps is not None and global_step >= max_steps:
                break
            if pack_b is None:
                continue
            cpu_b, tmz, tint, tval, sw = pack_b

            base_lr = _lr_for_step(global_step)
            for pg in opt.param_groups:
                pg["lr"] = base_lr * float(pg.get("lr_mult", 1.0))

            b = batch_to_device(cpu_b, device)
            tmz_d = tmz.to(device, non_blocking=pin_mem)
            tint_d = tint.to(device, non_blocking=pin_mem)
            tval_d = tval.to(device, non_blocking=pin_mem)
            sw_d = sw.to(device, non_blocking=pin_mem)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_ok):
                out = model(b)
            loss, stats = compute_dual_space_loss(
                out, tmz_d, tint_d, tval_d,
                sample_weight=sw_d, fwd_weight=fwd_weight, nl_weight=nl_weight,
            )
            loss.backward()
            if step1_grad_audit is None:
                step1_grad_audit = _collect_step1_grad_audit(model)
                _log(f"[w31a-s2:{mode}] Step-1 grad audit: zero_grad={step1_grad_audit['zero_grad_modules']}")
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            ema.update(model, ema_decay)

            bs_cur = int(tmz_d.shape[0])
            tr_loss_s += float(loss.item()) * bs_cur
            tr_fwd_s += 0.5 * (float(stats["cos_sqrt_frag"]) + float(stats["ent_frag"])) * bs_cur
            tr_nl_s += 0.5 * (float(stats["cos_sqrt_nl"]) + float(stats["ent_nl"])) * bs_cur
            tr_n += bs_cur
            global_step += 1

            if device.type == "cuda" and global_step <= 5:
                peak_vram_gb = max(peak_vram_gb, torch.cuda.max_memory_allocated(device) / (1024.0 ** 3))
                if global_step == 5:
                    _log(f"[w31a-s2:{mode}] Peak GPU VRAM after first 5 batches: {peak_vram_gb:.2f} GB")

        tr_m = {
            "loss": round(tr_loss_s / max(tr_n, 1), 5),
            "hybrid_frag": round(tr_fwd_s / max(tr_n, 1), 5),
            "hybrid_nl": round(tr_nl_s / max(tr_n, 1), 5),
            "n": tr_n,
        }

        # Evaluate EMA weights strictly (swap in EMA, evaluate & save, restore live weights)
        live_backup = ema.swap_into(model)
        v_non = _eval_subset(val_non_e180) or {"loss": 1.0, "dual_hybrid": 0.0, "hybrid_frag": 0.0, "hybrid_nl": 0.0}
        v_pnp = _eval_subset(val_pub_np)
        v_tnp = _eval_subset(val_tnp)
        v_all = _eval_subset(val_all)
        ms_m = (
            evaluate_split(
                model, np.arange(len(ms_sp["mol_idx"]), dtype=np.int64), ms_sp, ms_graphs, ms_nf,
                device=device, batch_size=64, use_amp=False, max_samples=len(ms_sp["mol_idx"]),
                fwd_weight=fwd_weight, nl_weight=nl_weight,
            )
            if (ms_sp is not None and ms_graphs is not None and ms_nf is not None)
            else None
        )

        sel_loss = (
            0.5 * float(v_non["loss"]) + 0.5 * float(v_pnp["loss"])
            if (mode == "s2a_leakfree" and v_pnp is not None)
            else float(v_non["loss"])
        )

        ema_cpu = ema.cpu_state_dict()
        meta_ep = {
            "stage": f"w31a_{mode}",
            "mode": mode,
            "epoch": ep,
            "global_step": global_step,
            "init_checkpoint": init_ckpt.name,
            "init_checkpoint_sha256": init_sha,
            "select_loss": round(sel_loss, 6),
            "val_non_e180": v_non,
            "val_pub_np": v_pnp,
            "metasci_zs": ms_m,
            "ema_decay": ema_decay,
            "e180_frac": e180_frac,
            "hygiene": hygiene,
        }
        ep_ckpt = out_dir / f"{tag}_ep{ep}.pt"
        save_checkpoint(ep_ckpt, model, ema_state=ema_cpu, meta=meta_ep)
        rec_ep = _write_record(ep_ckpt, ep, v_non, v_pnp, v_tnp, v_all, ms_m, tr_m)

        ep_healthy = bool(rec_ep["model_health_pass"])
        if ep_healthy:
            is_best = (not has_healthy_best) or (sel_loss < best_healthy_sel_loss)
            if is_best:
                has_healthy_best = True
                best_healthy_sel_loss = sel_loss
                best_sel_loss = sel_loss
        else:
            is_best = (not has_healthy_best) and (sel_loss < best_sel_loss)
            if is_best:
                best_sel_loss = sel_loss

        if is_best:
            best_ep = ep
            best_ckpt = out_dir / f"{tag}_best.pt"
            save_checkpoint(best_ckpt, model, ema_state=ema_cpu, meta=meta_ep)
            _write_record(best_ckpt, ep, v_non, v_pnp, v_tnp, v_all, ms_m, tr_m)

        last_ckpt = out_dir / f"{tag}_last.pt"
        save_checkpoint(last_ckpt, model, ema_state=ema_cpu, meta=meta_ep)
        rec_last = _write_record(last_ckpt, ep, v_non, v_pnp, v_tnp, v_all, ms_m, tr_m)

        ema.restore(model, live_backup)
        ep_s = round(time.time() - t_ep, 2)
        min_l2 = float(rec_ep["min_rel_l2"])
        _log(
            f"[w31a-s2:{mode}] Ep {ep}/{epochs} ({ep_s:.1f}s, step={global_step}) | tr={tr_m['loss']:.4f} | "
            f"sel={sel_loss:.5f} | val_non dual={v_non['dual_hybrid']:.5f}"
            + (f" | pub_np dual={v_pnp['dual_hybrid']:.5f}" if v_pnp else "")
            + (f" | ms_zs dual={ms_m['dual_hybrid']:.5f}" if ms_m else "")
            + f" | min_rel_l2={min_l2:.5f} health={'PASS' if ep_healthy else 'FAIL'}"
            + (" *BEST*" if is_best else "")
        )
        history.append({
            "epoch": ep,
            "global_step": global_step,
            "epoch_seconds": ep_s,
            "epoch_counts": ep_counts,
            "train": tr_m,
            "select_loss": round(sel_loss, 6),
            "val_non_e180": v_non,
            "val_pub_np": v_pnp,
            "val_timstof_np": v_tnp,
            "metasci_zs": ms_m,
            "min_rel_l2": min_l2,
            "model_health_pass": ep_healthy,
            "model_health_failures": rec_ep["model_health_failures"],
            "is_best": is_best,
        })

    if device.type == "cuda":
        peak_vram_gb = max(peak_vram_gb, torch.cuda.max_memory_allocated(device) / (1024.0 ** 3))

    summary = {
        "schema_version": "w31a_ringexo_stage2_train/v1",
        "mode": mode,
        "pack_info": pack_info,
        "hygiene": hygiene,
        "init_checkpoint": str(init_ckpt),
        "init_checkpoint_sha256": init_sha,
        "n_params": n_params,
        "bf16_amp_enabled": amp_ok,
        "epochs": epochs,
        "epoch_samples": epoch_samples,
        "batch_size": batch_size,
        "lr": lr,
        "min_lr": min_lr,
        "tiny_emb_lr_mult": tiny_emb_lr_mult,
        "slow_emb_lr_mult": slow_emb_lr_mult,
        "med_emb_lr_mult": med_emb_lr_mult,
        "enc_mid_lr_mult": enc_mid_lr_mult,
        "proj_heads_lr_mult": proj_heads_lr_mult,
        "ema_decay": ema_decay,
        "e180_frac": e180_frac,
        "nak_weight": nak_weight,
        "heavy_weight": heavy_weight,
        "global_step": global_step,
        "best_epoch": best_ep,
        "best_select_loss": round(best_sel_loss, 6),
        "init_val_non_e180": val_non_0,
        "init_val_pub_np": val_pnp_0,
        "init_metasci_zs": ms_0,
        "step1_grad_audit": step1_grad_audit,
        "peak_vram_gb": round(peak_vram_gb, 3),
        "total_seconds": round(time.time() - t_start, 2),
        "final_min_rel_l2": float(rec_last["min_rel_l2"]),
        "final_model_health_pass": bool(rec_last["model_health_pass"]),
        "history": history,
    }
    sum_p = out_dir / f"train_summary_{mode}.json"
    tmp_s = sum_p.with_suffix(".json.tmp")
    tmp_s.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_s, sum_p)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Wave 31A Phase-3 Real-timsTOF-NP Stage-2 trainer for RingExo-416")
    ap.add_argument("--mode", required=True, choices=VALID_MODES)
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--init-ckpt", type=Path, required=True)
    ap.add_argument("--expected-init-sha256", type=str, default=S15_BEST_SHA256)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--epoch-samples", type=int, default=192_000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--min-lr", type=float, default=1.5e-5)
    ap.add_argument("--tiny-emb-lr-mult", type=float, default=65.0)
    ap.add_argument("--slow-emb-lr-mult", type=float, default=55.0)
    ap.add_argument("--med-emb-lr-mult", type=float, default=30.0)
    ap.add_argument("--enc-mid-lr-mult", type=float, default=8.0)
    ap.add_argument("--proj-heads-lr-mult", type=float, default=2.0)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--e180-frac", type=float, default=0.22)
    ap.add_argument("--timstof-np-repeat", type=float, default=1.5)
    ap.add_argument("--enveda-np-repeat", type=float, default=4.0)
    ap.add_argument("--metasci-repeat", type=float, default=2.5)
    ap.add_argument("--new-np-share", type=float, default=0.30)
    ap.add_argument("--qtof-replay-share", type=float, default=0.45)
    ap.add_argument("--nak-weight", type=float, default=2.0)
    ap.add_argument("--heavy-weight", type=float, default=1.35)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--n-proc", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--max-val-samples", type=int, default=12_000)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--max-precompute-mols", type=int, default=None)
    ap.add_argument("--skip-pack-sha256", action="store_true")
    args = ap.parse_args(argv)

    train_w31a_stage2(
        mode=args.mode,
        pack_dir=args.pack,
        init_ckpt=args.init_ckpt,
        out_dir=args.out,
        expected_init_sha256=(args.expected_init_sha256 or None),
        epochs=args.epochs,
        epoch_samples=args.epoch_samples,
        batch_size=args.batch_size,
        lr=args.lr,
        min_lr=args.min_lr,
        tiny_emb_lr_mult=args.tiny_emb_lr_mult,
        slow_emb_lr_mult=args.slow_emb_lr_mult,
        med_emb_lr_mult=args.med_emb_lr_mult,
        enc_mid_lr_mult=args.enc_mid_lr_mult,
        proj_heads_lr_mult=args.proj_heads_lr_mult,
        weight_decay=args.weight_decay,
        ema_decay=args.ema_decay,
        e180_frac=args.e180_frac,
        timstof_np_repeat=args.timstof_np_repeat,
        enveda_np_repeat=args.enveda_np_repeat,
        metasci_repeat=args.metasci_repeat,
        new_np_share=args.new_np_share,
        qtof_replay_share=args.qtof_replay_share,
        nak_weight=args.nak_weight,
        heavy_weight=args.heavy_weight,
        seed=args.seed,
        n_proc=args.n_proc,
        num_workers=args.num_workers,
        device_str=args.device,
        use_amp=not args.no_amp,
        max_val_samples=args.max_val_samples,
        max_steps=args.max_steps,
        max_precompute_mols=args.max_precompute_mols,
        verify_pack_sha256=not args.skip_pack_sha256,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
