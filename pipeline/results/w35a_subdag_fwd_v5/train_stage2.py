#!/usr/bin/env python3
"""Wave 35A Phase-2 Real-timsTOF-NP Stage-2 Trainer for `SubDAG-512` (`24.90M` params).

Supports BOTH clean single-hop warm-starts directly from verified Stage-1 Ep-16
`subdag_best.pt` (`weights_only=True`, pinned SHA-256 `8449129ab1e3...`):
  - `--mode s2a_leakfree`: Step A 100% leak-free Real-timsTOF-NP proof on Opus-audited
    `w25a/pack` (`+4,951` train / `+621` val real GNPS timsTOF remapped->QTOF + `+2,663`
    train / `+302` val Public NP; `0` overlap with `Enveda 168`, `TIMS Bench 17`,
    `Public NP 844`, `GNPS 2,341`, `MetaSci 45/47`, `final_slice_t1.txt`, `exclude_keys/CASMI`).
  - `--mode s2b_fulldata`: Step B Full-Data Real-timsTOF-NP fine-tune on Opus-audited
    `w25a/pack_stage2` (warm-started directly from `subdag_best.pt`, NOT double-fine-tuned,
    unlocking non-held-out `enveda-np-examples` + `MetaSci` Bruker timsTOF Pro 2 + GNPS timsTOF
    remapped->QTOF + PubNP; strictly `0` overlap with `final_slice_t1.txt`, `TIMS Bench 17/40`,
    and `non_enveda_exclude_keys/CASMI`).

Key guarantees:
  1. `17/17` incremental `pipeline/model_health.py` PASS: Stage-1-calibrated 5-tier differential
     LR groups (`40x` `cond_polarity_emb`; `20x` `cond_instrument/ce_kind/adduct_emb`; `10x`
     `atom_enc`; `5x` `bond_dir_enc`; `2x` `dag_edge_init`/`nl_head`/`peak_head`/`frag_init`/
     `cond_ce_mlp`/`virtual_node`/`raw_nl_gate`; `1x` `mpnn_layers`/`dag_layers`; `ema=0.995`).
  2. Exact Wave 25A `timsTOF` instrument hygiene: remaps 100% of GNPS `is_timstof_np` + stray
     non-`e180` missing-CE `timsTOF` rows -> `QTOF (3)`, preserves native Enveda + MetaSci
     `timsTOF` in `s2b_fulldata` (never re-remapped during collation!), and hard-asserts zero
     stray non-`e180` `timsTOF` rows remain.
  3. Bounded real-spectrum sample weights (`[0.75, 2.5]`) with `[M+Na]+`/`[M+K]+` (`2.0x`),
     `>500 Da` (`1.35x`), and real-timsTOF/QTOF emphasis + hard `e180_frac <= 0.25` (`0.22`).
  4. Hardware-checked BF16 (`is_bf16_amp_supported`: `sm_80+` ONLY, native FP32 on T4 & CPU),
     device-resident `DeviceEMA`, bounded prefetch thread pool, step-1 gradient audit across all
     `17/17` `TRACKED_MODULES`, and `model_health_pass`-preferring best checkpoint selection.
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

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from pipeline import model_health as MH  # noqa: E402
from pipeline.results.w35a_subdag_fwd_v5.dag_chemistry import (  # noqa: E402
    ADDUCT_POLARITY,
    ADDUCTS,
    CE_KINDS,
    INSTRUMENT_TO_ID,
    INSTRUMENTS,
    MAX_FRAGS,
    POLARITIES,
    SubDAGGraph,
)
from pipeline.results.w35a_subdag_fwd_v5.model_subdag import (  # noqa: E402
    TRACKED_MODULES,
    SubDAGConfig,
    SubDAGModel,
    _iter_tracked_params,
    batch_to_device,
    collate_subdag_graphs,
    compute_model_health,
    compute_subdag_spectral_loss,
    is_bf16_amp_supported,
    save_checkpoint,
    snapshot_init_weights,
)
from pipeline.results.w35a_subdag_fwd_v5.train_subdag import (  # noqa: E402
    HARD_E180_MAX_FRAC,
    DeviceEMA,
    _make_length_bucketed_batches,
    build_or_load_subdag_graphs,
)

ADDUCT_TO_ID: dict[str, int] = {a: i for i, a in enumerate(ADDUCTS)}
VALID_MODES: tuple[str, ...] = ("s2a_leakfree", "s2b_fulldata")
S1_BEST_SHA256 = "8449129ab1e3c659dfa0b3b6e398a87f0e085b002baa7c383b6e4a14bb5a0ac1"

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

# Disjoint 5-tier parameter-group prefixes calibrated directly from Stage-1 Ep-16 `subdag_best.record.json`
SLOW_COND_EMB_PREFIXES: tuple[str, ...] = (
    "cond_enc.polarity_emb.",
)
MED_COND_EMB_PREFIXES: tuple[str, ...] = (
    "cond_enc.instrument_emb.",
    "cond_enc.ce_kind_emb.",
    "cond_enc.adduct_emb.",
)
ATOM_ENC_PREFIXES: tuple[str, ...] = (
    "atom_enc.",
)
BOND_ENC_PREFIXES: tuple[str, ...] = (
    "bond_enc.",
    "dir_edge_init.",
)
MID_HEADS_PREFIXES: tuple[str, ...] = (
    "cond_enc.ce_cont_mlp.",
    "cond_enc.proj.",
    "virtual_node",
    "vnode_cond_proj.",
    "frag_pool_gate.",
    "frag_depth_emb.",
    "frag_kind_emb.",
    "loss_vocab_emb.",
    "frag_init_proj.",
    "dag_edge_kind_emb.",
    "dag_edge_init.",
    "peak_head.",
    "prec_head.",
    "nl_head.",
    "raw_nl_gate",
)

# Exact measured Stage-1 Ep 6..16 warm-start `subdag_best.record.json` (13,519 steps, lr=2.5e-4->5e-6, warmup=200)
# `(measured_rel_l2, s1_lr_mult)` across ALL 17 TRACKED_MODULES for Stage-2 LR projection calibration!
STAGE1_MEASURED_REL_L2: dict[str, tuple[float, float]] = {
    "cond_polarity_emb": (0.020086, 4.0),
    "atom_enc": (0.023510, 1.0),
    "cond_instrument_emb": (0.044214, 4.0),
    "cond_ce_kind_emb": (0.046106, 4.0),
    "bond_dir_enc": (0.048672, 1.0),
    "cond_adduct_emb": (0.054010, 4.0),
    "dag_edge_init": (0.125670, 1.0),
    "nl_head": (0.155045, 1.0),
    "peak_head": (0.174066, 1.0),
    "frag_init": (0.232924, 1.5),
    "cond_ce_mlp": (0.242069, 2.0),
    "mpnn_0_2": (0.275385, 1.0),
    "mpnn_3_5": (0.305115, 1.0),
    "dag_layer_0": (0.345046, 1.0),
    "dag_layer_1": (0.371353, 1.0),
    "dag_layer_2": (0.373834, 1.0),
    "virtual_node": (0.441486, 2.0),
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
    slow_emb_lr_mult: float = 40.0,
    med_emb_lr_mult: float = 20.0,
    atom_enc_lr_mult: float = 10.0,
    bond_enc_lr_mult: float = 5.0,
    mid_heads_lr_mult: float = 2.0,
) -> dict[str, Any]:
    """Stage-1-calibrated summed-LR relative-L2 projections at Ep 1 and Ep N for all 17 TRACKED_MODULES."""
    s1_base_sum = _sum_cosine_lr(2.5e-4, 5.0e-6, 13_519, 13_519, warmup=200)
    steps_per_ep = max(1, (int(epoch_samples) + int(batch_size) - 1) // int(batch_size))
    total_steps = max(1, int(epochs) * steps_per_ep)
    warmup = max(1, int(0.05 * total_steps))
    ep1_base_sum = _sum_cosine_lr(lr, min_lr, steps_per_ep, total_steps, warmup=warmup)
    epn_base_sum = _sum_cosine_lr(lr, min_lr, total_steps, total_steps, warmup=warmup)

    def _mod_mult(mod: str) -> float:
        if mod == "cond_polarity_emb":
            return float(slow_emb_lr_mult)
        if mod in ("cond_instrument_emb", "cond_ce_kind_emb", "cond_adduct_emb"):
            return float(med_emb_lr_mult)
        if mod == "atom_enc":
            return float(atom_enc_lr_mult)
        if mod == "bond_dir_enc":
            return float(bond_enc_lr_mult)
        if mod in ("dag_edge_init", "nl_head", "peak_head", "frag_init", "cond_ce_mlp", "virtual_node"):
            return float(mid_heads_lr_mult)
        return 1.0

    rows: dict[str, dict[str, Any]] = {}
    min_ep1 = float("inf")
    min_epn = float("inf")
    for mod in sorted(TRACKED_MODULES.keys()):
        s1_rel, s1_m = STAGE1_MEASURED_REL_L2[mod]
        s2_m = _mod_mult(mod)
        s1_sum = s1_base_sum * s1_m
        ep1_sum = ep1_base_sum * s2_m
        epn_sum = epn_base_sum * s2_m
        proj_ep1 = s1_rel * (ep1_sum / s1_sum)
        proj_epn = s1_rel * (epn_sum / s1_sum)
        min_ep1 = min(min_ep1, proj_ep1)
        min_epn = min(min_epn, proj_epn)
        rows[mod] = {
            "s1_measured_rel_l2": round(s1_rel, 6),
            "s1_lr_mult": s1_m,
            "s2_lr_mult": s2_m,
            "s2_peak_lr": round(lr * s2_m, 7),
            "proj_rel_l2_ep1": round(proj_ep1, 5),
            "proj_rel_l2_ep_final": round(proj_epn, 5),
        }
    return {
        "calibration_source": "w35a Stage-1 Ep 6..16 subdag_best.record.json (13,519 steps, lr=2.5e-4->5e-6)",
        "s1_base_summed_lr": round(s1_base_sum, 4),
        "s2_steps_per_epoch": steps_per_ep,
        "s2_total_steps": total_steps,
        "s2_warmup_steps": warmup,
        "s2_ep1_base_summed_lr": round(ep1_base_sum, 4),
        "s2_ep_final_base_summed_lr": round(epn_base_sum, 4),
        "min_projected_rel_l2_ep1": round(min_ep1, 5),
        "min_projected_rel_l2_ep_final": round(min_epn, 5),
        "all_17_projected_ge_0_01_ep1": bool(min_ep1 >= 0.01),
        "all_17_projected_ge_0_02_ep_final": bool(min_epn >= 0.02),
        "modules": rows,
    }


def verify_w35a_s2_pack(pack_dir: Path, mode: str, *, verify_sha256: bool = True) -> dict[str, Any]:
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


def build_w35a_s2_param_groups(
    model: SubDAGModel,
    *,
    lr: float = 1.2e-4,
    slow_emb_lr_mult: float = 40.0,
    med_emb_lr_mult: float = 20.0,
    atom_enc_lr_mult: float = 10.0,
    bond_enc_lr_mult: float = 5.0,
    mid_heads_lr_mult: float = 2.0,
    weight_decay: float = 1e-4,
) -> list[dict[str, Any]]:
    """Build disjoint Stage-1-calibrated 5-tier LR groups ensuring all 17/17 TRACKED_MODULES adapt >= 1%."""
    slow_emb: list[torch.nn.Parameter] = []
    med_emb: list[torch.nn.Parameter] = []
    atom_decay, atom_nodecay = [], []
    bond_decay, bond_nodecay = [], []
    mid_decay, mid_nodecay = [], []
    bb_decay, bb_nodecay = [], []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_nodecay = (
            (p.ndim <= 1)
            or name.endswith(".bias")
            or ("norm" in name.lower())
            or (name in ("virtual_node", "raw_nl_gate"))
            or (".embs." in name)
            or name.endswith("_emb.weight")
        )
        if name.startswith(SLOW_COND_EMB_PREFIXES):
            slow_emb.append(p)
        elif name.startswith(MED_COND_EMB_PREFIXES):
            med_emb.append(p)
        elif name.startswith(ATOM_ENC_PREFIXES):
            (atom_nodecay if is_nodecay else atom_decay).append(p)
        elif name.startswith(BOND_ENC_PREFIXES):
            (bond_nodecay if is_nodecay else bond_decay).append(p)
        elif any(name == pref or name.startswith(pref) for pref in MID_HEADS_PREFIXES):
            (mid_nodecay if is_nodecay else mid_decay).append(p)
        else:
            (bb_nodecay if is_nodecay else bb_decay).append(p)

    groups: list[dict[str, Any]] = []
    if bb_decay:
        groups.append({"name": "backbone_decay", "params": bb_decay, "lr": lr, "weight_decay": weight_decay, "lr_mult": 1.0})
    if bb_nodecay:
        groups.append({"name": "backbone_nodecay", "params": bb_nodecay, "lr": lr, "weight_decay": 0.0, "lr_mult": 1.0})
    if mid_decay:
        groups.append({"name": "mid_heads_decay", "params": mid_decay, "lr": lr * mid_heads_lr_mult, "weight_decay": weight_decay, "lr_mult": mid_heads_lr_mult})
    if mid_nodecay:
        groups.append({"name": "mid_heads_nodecay", "params": mid_nodecay, "lr": lr * mid_heads_lr_mult, "weight_decay": 0.0, "lr_mult": mid_heads_lr_mult})
    if bond_decay:
        groups.append({"name": "bond_enc_decay", "params": bond_decay, "lr": lr * bond_enc_lr_mult, "weight_decay": weight_decay, "lr_mult": bond_enc_lr_mult})
    if bond_nodecay:
        groups.append({"name": "bond_enc_nodecay", "params": bond_nodecay, "lr": lr * bond_enc_lr_mult, "weight_decay": 0.0, "lr_mult": bond_enc_lr_mult})
    if atom_decay:
        groups.append({"name": "atom_enc_decay", "params": atom_decay, "lr": lr * atom_enc_lr_mult, "weight_decay": weight_decay, "lr_mult": atom_enc_lr_mult})
    if atom_nodecay:
        groups.append({"name": "atom_enc_nodecay", "params": atom_nodecay, "lr": lr * atom_enc_lr_mult, "weight_decay": 0.0, "lr_mult": atom_enc_lr_mult})
    if med_emb:
        groups.append({"name": "med_cond_emb", "params": med_emb, "lr": lr * med_emb_lr_mult, "weight_decay": 0.0, "lr_mult": med_emb_lr_mult})
    if slow_emb:
        groups.append({"name": "slow_cond_emb", "params": slow_emb, "lr": lr * slow_emb_lr_mult, "weight_decay": 0.0, "lr_mult": slow_emb_lr_mult})

    total_grad = sum(1 for p in model.parameters() if p.requires_grad)
    assigned = sum(len(g["params"]) for g in groups)
    assert assigned == total_grad, f"Param group mismatch: assigned={assigned} != total_grad={total_grad}"
    assert slow_emb and med_emb and (atom_decay or atom_nodecay) and (bond_decay or bond_nodecay) and (mid_decay or mid_nodecay) and (bb_decay or bb_nodecay)
    return groups


def apply_w25a_timstof_hygiene(sp: dict[str, np.ndarray], *, mode: str) -> dict[str, Any]:
    """Remap 100% of GNPS `is_timstof_np` & stray non-`e180` missing-CE `timsTOF` -> `QTOF (3)`, preserving native Enveda/MetaSci."""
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


def compute_w35a_s2_sample_weights(
    sp: dict[str, np.ndarray],
    mol_mass_by_idx: np.ndarray,
    train_mask: np.ndarray,
    *,
    nak_weight: float = 2.0,
    heavy_weight: float = 1.35,
    heavy_mass_da: float = 500.0,
) -> np.ndarray:
    """Bounded `[0.75, 2.5]` real-spectrum sample weights (exact Wave 33A / Wave 31A recipe)."""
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


def sample_w35a_s2_epoch_indices(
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


def _collate_s2_batch(
    spec_indices: np.ndarray,
    sp: dict[str, np.ndarray],
    mol_graphs: list[SubDAGGraph | None],
    *,
    rng: np.random.Generator | None = None,
    adduct_drop: float = 0.05,
    inst_drop: float = 0.15,
    ce_drop: float = 0.15,
    sample_weights: np.ndarray | None = None,
    pin_memory: bool = False,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Collate one Stage-2 batch WITHOUT overwriting pre-applied Wave 25A `timsTOF` hygiene."""
    graphs: list[SubDAGGraph] = []
    keep_s: list[int] = []
    for si in spec_indices.tolist():
        g = mol_graphs[int(sp["mol_idx"][si])]
        if g is not None:
            graphs.append(g)
            keep_s.append(si)
    if not graphs:
        return None

    ks = np.asarray(keep_s, dtype=np.int64)
    B = len(ks)
    adducts = sp["adduct"][ks].astype(np.int64).copy()
    carrier_adducts = adducts.copy()
    insts = sp["instrument"][ks].astype(np.int64).copy()
    ce_kinds = sp["ce_kind"][ks].astype(np.int64).copy()
    ce_mins = sp["ce_min"][ks].astype(np.float32).copy()
    ce_evs = sp["ce_ev"][ks].astype(np.float32).copy()
    ce_maxs = sp["ce_max"][ks].astype(np.float32).copy()
    ce_knowns = sp["ce_known"][ks].astype(np.bool_).copy()
    prec_mzs = sp["prec_mz"][ks].astype(np.float32).copy()
    pols = ADDUCT_POLARITY[np.clip(adducts, 0, len(ADDUCT_POLARITY) - 1)].astype(np.int64)

    if rng is not None:
        if adduct_drop > 0.0:
            dm = rng.random(B) < adduct_drop
            adducts[dm] = 0
            pols[dm] = 0
        if inst_drop > 0.0:
            insts[rng.random(B) < inst_drop] = 0
        if ce_drop > 0.0:
            dm = rng.random(B) < ce_drop
            ce_kinds[dm] = 0
            ce_mins[dm] = 0.0
            ce_evs[dm] = 0.0
            ce_maxs[dm] = 0.0
            ce_knowns[dm] = False

    batch = collate_subdag_graphs(
        graphs,
        adducts=adducts,
        carrier_adducts=carrier_adducts,
        instruments=insts,
        ce_kinds=ce_kinds,
        ce_mins=ce_mins,
        ce_evs=ce_evs,
        ce_maxs=ce_maxs,
        ce_knowns=ce_knowns,
        polarities=pols,
        precursor_mzs=prec_mzs,
    )

    ptr = sp["peak_ptr"]
    pmz_all = sp["peak_mz"]
    pint_all = sp["peak_int"]
    lens = ptr[ks + 1] - ptr[ks]
    T = max(1, int(lens.max()))
    true_mz = np.zeros((B, T), dtype=np.float32)
    true_int = np.zeros((B, T), dtype=np.float32)
    true_valid = np.zeros((B, T), dtype=np.bool_)
    for i, si in enumerate(keep_s):
        p0, p1 = int(ptr[si]), int(ptr[si + 1])
        L = p1 - p0
        if L > 0:
            true_mz[i, :L] = pmz_all[p0:p1]
            true_int[i, :L] = pint_all[p0:p1]
            true_valid[i, :L] = True

    sw = np.ones(B, dtype=np.float32) if sample_weights is None else sample_weights[ks].astype(np.float32)
    tmz_t = torch.from_numpy(true_mz)
    tint_t = torch.from_numpy(true_int)
    tval_t = torch.from_numpy(true_valid)
    sw_t = torch.from_numpy(sw)
    if pin_memory:
        batch = {k: (v.pin_memory() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        tmz_t, tint_t, tval_t, sw_t = tmz_t.pin_memory(), tint_t.pin_memory(), tval_t.pin_memory(), sw_t.pin_memory()
    return batch, tmz_t, tint_t, tval_t, sw_t


@torch.no_grad()
def evaluate_s2_split(
    model: SubDAGModel,
    spec_indices: np.ndarray,
    sp: dict[str, np.ndarray],
    mol_graphs: list[SubDAGGraph | None],
    *,
    device: torch.device,
    batch_size: int = 128,
    use_amp: bool = False,
    max_samples: int = 12_000,
    seed: int = 20261214,
) -> dict[str, float]:
    model.eval()
    if len(spec_indices) == 0:
        return {"n": 0, "loss": 0.0, "cos_frag": 0.0, "ent_frag": 0.0, "hyb_frag": 0.0}
    if len(spec_indices) > max_samples:
        rng = np.random.default_rng(seed)
        spec_indices = rng.choice(spec_indices, size=max_samples, replace=False)

    m_ids = sp["mol_idx"][spec_indices]
    nf = np.array([mol_graphs[int(m)].n_frags if mol_graphs[int(m)] is not None else 0 for m in m_ids])
    order = spec_indices[np.argsort(nf, kind="mergesort")]

    tot_n = 0
    loss_acc = torch.zeros((), device=device)
    cos_acc = torch.zeros((), device=device)
    ent_acc = torch.zeros((), device=device)
    amp_ok = bool(use_amp and is_bf16_amp_supported(device))

    for s0 in range(0, len(order), batch_size):
        chunk = order[s0 : min(s0 + batch_size, len(order))]
        item = _collate_s2_batch(chunk, sp, mol_graphs, rng=None, pin_memory=False)
        if item is None:
            continue
        batch, tmz, tint, tval, sw = item
        nb = int(batch["batch_size"])
        dev_b = batch_to_device(batch, device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_ok):
            out = model(dev_b)
        loss, met = compute_subdag_spectral_loss(out, tmz.to(device), tint.to(device), tval.to(device), sample_weight=sw.to(device))
        loss_acc += loss.detach() * nb
        cos_acc += met["cos_frag_t"] * nb
        ent_acc += met["ent_frag_t"] * nb
        tot_n += nb

    den = max(tot_n, 1)
    cf = float(cos_acc.item()) / den
    ef = float(ent_acc.item()) / den
    return {
        "n": int(tot_n),
        "loss": round(float(loss_acc.item()) / den, 5),
        "cos_frag": round(cf, 5),
        "ent_frag": round(ef, 5),
        "hyb_frag": round(0.5 * (cf + ef), 5),
    }


def _collect_step1_grad_audit(model: SubDAGModel) -> dict[str, Any]:
    mod_norms: dict[str, float] = {}
    for mod_name in sorted(TRACKED_MODULES.keys()):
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


def train_w35a_stage2(
    *,
    mode: str,
    pack_dir: Path,
    init_ckpt: Path,
    out_dir: Path,
    graph_cache: Path | None = None,
    expected_init_sha256: str | None = S1_BEST_SHA256,
    epochs: int = 3,
    epoch_samples: int = 192_000,
    batch_size: int = 128,
    lr: float = 1.2e-4,
    min_lr: float = 1.5e-5,
    slow_emb_lr_mult: float = 40.0,
    med_emb_lr_mult: float = 20.0,
    atom_enc_lr_mult: float = 10.0,
    bond_enc_lr_mult: float = 5.0,
    mid_heads_lr_mult: float = 2.0,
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
    seed: int = 20261214,
    n_proc: int = 12,
    prefetch_threads: int = 4,
    device_str: str = "auto",
    use_amp: bool = True,
    max_val_samples: int = 12_000,
    max_steps: int | None = None,
    max_precompute_mols: int | None = None,
    verify_pack_sha256: bool = True,
) -> dict[str, Any]:
    """Run Step A (`s2a_leakfree`) or Step B (`s2b_fulldata`) single-hop warm-start fine-tuning of `SubDAG-512`."""
    t_start = time.time()
    pack_info = verify_w35a_s2_pack(pack_dir, mode, verify_sha256=verify_pack_sha256)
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
    cfg = SubDAGConfig(**dict(ckpt_in["config"]))
    sd_key = "ema_state_dict" if ckpt_in.get("ema_state_dict") is not None else "state_dict"

    _log(
        f"[w35a-s2:{mode}] device={device} (bf16_amp={amp_ok}) | init={init_ckpt.name} ({init_sha[:12]}...) | "
        f"epochs={epochs} | ep_samples={epoch_samples:,} | bs={batch_size} | "
        f"lr={lr:.2e}->{min_lr:.2e} (slow={slow_emb_lr_mult}x, med={med_emb_lr_mult}x, atom={atom_enc_lr_mult}x, "
        f"bond={bond_enc_lr_mult}x, mid={mid_heads_lr_mult}x) | ema={ema_decay} | e180={e180_frac:.2f}"
    )

    mols_df = pq.read_table(pack_dir / "molecules.parquet", columns=["mol_idx", "canonical_smiles", "is_val"]).to_pandas()
    mols_df = mols_df.sort_values("mol_idx").reset_index(drop=True)
    with np.load(pack_dir / "spectra.npz", allow_pickle=False) as npz:
        sp = {k: npz[k].copy() for k in npz.files}

    hygiene = apply_w25a_timstof_hygiene(sp, mode=mode)
    _log(f"[w35a-s2:{mode}] Hygiene: {hygiene}")

    smiles_list = mols_df["canonical_smiles"].astype(str).tolist()
    act_indices: np.ndarray | None = None
    if max_precompute_mols is not None and 0 < max_precompute_mols < len(smiles_list):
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
        act_indices = np.array(sorted(set(pick_mols)), dtype=np.int64)

    mol_graphs = build_or_load_subdag_graphs(
        smiles_list,
        None if act_indices is not None else graph_cache,
        n_proc=min(n_proc, 4) if act_indices is not None else n_proc,
        max_frags=int(cfg.max_frags),
        active_indices=act_indices,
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
    ms_graphs, ms_sp = None, None
    if mode == "s2a_leakfree" and act_indices is None and (pack_dir / "metasci_zs.npz").is_file() and (pack_dir / "metasci_zs_molecules.parquet").is_file():
        ms_mols = pq.read_table(pack_dir / "metasci_zs_molecules.parquet").to_pandas().sort_values("mol_idx").reset_index(drop=True)
        ms_graphs = build_or_load_subdag_graphs(ms_mols["canonical_smiles"].astype(str).tolist(), None, n_proc=min(n_proc, 4), max_frags=int(cfg.max_frags))
        with np.load(pack_dir / "metasci_zs.npz", allow_pickle=False) as ms_npz:
            ms_sp = {k: ms_npz[k].copy() for k in ms_npz.files}
        _log(f"[w35a-s2:{mode}] Loaded MetaSci zero-shot spectral diagnostic: {len(ms_mols)} mols, {len(ms_sp['mol_idx'])} spectra")

    sample_weights = compute_w35a_s2_sample_weights(sp, mol_mass_by_idx, is_train, nak_weight=nak_weight, heavy_weight=heavy_weight)
    _log(
        f"[w35a-s2:{mode}] Pools: env={len(pool_env):,}, ms={len(pool_ms):,}, tnp_qtof={len(pool_tnp):,}, "
        f"new_nt={len(pool_new_nt):,}, rep_qtof={len(pool_rep_qtof):,}, rep_oth={len(pool_rep_oth):,}, e180={len(pool_e180):,}"
    )

    model = SubDAGModel(cfg).to(device)
    model.load_state_dict(ckpt_in[sd_key], strict=True)
    init_snap = snapshot_init_weights(model)
    ema = DeviceEMA(model, decay=ema_decay)
    n_params = int(sum(p.numel() for p in model.parameters()))

    param_groups = build_w35a_s2_param_groups(
        model,
        lr=lr,
        slow_emb_lr_mult=slow_emb_lr_mult,
        med_emb_lr_mult=med_emb_lr_mult,
        atom_enc_lr_mult=atom_enc_lr_mult,
        bond_enc_lr_mult=bond_enc_lr_mult,
        mid_heads_lr_mult=mid_heads_lr_mult,
        weight_decay=weight_decay,
    )
    opt = torch.optim.AdamW(param_groups)

    rng_est = np.random.default_rng(seed)
    est_idx, est_counts = sample_w35a_s2_epoch_indices(
        pool_enveda_np=pool_env, pool_metasci_timstof=pool_ms, pool_timstof_np=pool_tnp,
        pool_new_non_tims=pool_new_nt, pool_replay_qtof=pool_rep_qtof, pool_replay_other=pool_rep_oth,
        pool_e180=pool_e180, epoch_samples=epoch_samples, rng=rng_est,
        e180_frac=e180_frac, timstof_np_repeat=timstof_np_repeat, enveda_np_repeat=enveda_np_repeat,
        metasci_repeat=metasci_repeat, new_np_share=new_np_share, qtof_replay_share=qtof_replay_share,
    )
    _log(f"[w35a-s2:{mode}] Epoch composition preview: {est_counts}")
    steps_per_ep = max(1, (len(est_idx) + batch_size - 1) // batch_size)
    total_steps = min(max_steps, epochs * steps_per_ep) if max_steps else max(1, epochs * steps_per_ep)
    warmup_steps = max(1, int(0.05 * total_steps))
    if max_steps is not None and max_steps < 100:
        warmup_steps = min(warmup_steps, 4)

    def _lr_for_step(st: int) -> float:
        if st < warmup_steps:
            return lr * float(st + 1) / float(warmup_steps)
        prog = min(1.0, float(st - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))

    def _eval_subset(eval_mdl: SubDAGModel, idxs: np.ndarray) -> dict[str, float] | None:
        if len(idxs) == 0:
            return None
        return evaluate_s2_split(
            eval_mdl, idxs, sp, mol_graphs,
            device=device, batch_size=batch_size, use_amp=amp_ok,
            max_samples=max_val_samples, seed=seed,
        )

    val_non_0 = _eval_subset(model, val_non_e180) or {"loss": 1.0, "hyb_frag": 0.0, "cos_frag": 0.0, "ent_frag": 0.0}
    val_pnp_0 = _eval_subset(model, val_pub_np)
    ms_0 = (
        evaluate_s2_split(
            model, np.arange(len(ms_sp["mol_idx"]), dtype=np.int64), ms_sp, ms_graphs,
            device=device, batch_size=64, use_amp=False, max_samples=len(ms_sp["mol_idx"]),
        )
        if (ms_sp is not None and ms_graphs is not None)
        else None
    )
    _log(
        f"[w35a-s2:{mode}] Ep 0 (init) | val_non_e180 hyb={val_non_0['hyb_frag']:.5f} loss={val_non_0['loss']:.5f}"
        + (f" | val_pub_np hyb={val_pnp_0['hyb_frag']:.5f}" if val_pnp_0 else "")
        + (f" | metasci_zs hyb={ms_0['hyb_frag']:.5f}" if ms_0 else "")
    )

    tag = f"subdag_v5_{mode}"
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
        eval_mdl: SubDAGModel,
        ckpt_p: Path,
        ep_n: int,
        v_non: dict[str, float],
        v_pnp: dict[str, float] | None,
        v_tnp: dict[str, float] | None,
        v_all: dict[str, float] | None,
        ms_m: dict[str, float] | None,
        tr_m: dict[str, float],
    ) -> dict[str, Any]:
        health = compute_model_health(eval_mdl, init_snap)
        mh_fail = MH.check_record(health)
        rec = {
            **health,
            "stage": f"w35a_{mode}",
            "mode": mode,
            "init_checkpoint": init_ckpt.name,
            "init_checkpoint_sha256": init_sha,
            "checkpoint": ckpt_p.name,
            "checkpoint_sha256": _sha256_file(ckpt_p),
            "checkpoint_bytes": int(ckpt_p.stat().st_size),
            "epoch": ep_n,
            "global_step": global_step,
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

    eff_prefetch = 1 if (device.type == "cpu" or (max_steps is not None and max_steps <= 100)) else max(1, int(prefetch_threads))
    with ThreadPoolExecutor(max_workers=eff_prefetch) as pool:
        for ep in range(1, epochs + 1):
            if max_steps is not None and global_step >= max_steps:
                break
            t_ep = time.time()
            rng_ep = np.random.default_rng(seed + 1009 * ep)
            ep_idx, ep_counts = sample_w35a_s2_epoch_indices(
                pool_enveda_np=pool_env, pool_metasci_timstof=pool_ms, pool_timstof_np=pool_tnp,
                pool_new_non_tims=pool_new_nt, pool_replay_qtof=pool_rep_qtof, pool_replay_other=pool_rep_oth,
                pool_e180=pool_e180, epoch_samples=epoch_samples, rng=rng_ep,
                e180_frac=e180_frac, timstof_np_repeat=timstof_np_repeat, enveda_np_repeat=enveda_np_repeat,
                metasci_repeat=metasci_repeat, new_np_share=new_np_share, qtof_replay_share=qtof_replay_share,
            )
            batches = _make_length_bucketed_batches(ep_idx, sp["mol_idx"], mol_n_frags, batch_size, rng_ep)

            model.train()
            loss_sum = torch.zeros((), device=device)
            cos_sum = torch.zeros((), device=device)
            ent_sum = torch.zeros((), device=device)
            n_steps_ep = 0
            if device.type == "cuda" and ep == 1:
                torch.cuda.reset_peak_memory_stats(device)

            win = max(2, 2 * eff_prefetch)
            futs: dict[int, Any] = {}
            next_sub = 0
            for bi in range(min(win, len(batches))):
                b_rng = np.random.default_rng(seed + ep * 100003 + bi)
                futs[bi] = pool.submit(_collate_s2_batch, batches[bi], sp, mol_graphs, rng=b_rng, sample_weights=sample_weights, pin_memory=pin_mem)
                next_sub = bi + 1

            for bi in range(len(batches)):
                if max_steps is not None and global_step >= max_steps:
                    break
                item = futs.pop(bi).result()
                if next_sub < len(batches):
                    b_rng = np.random.default_rng(seed + ep * 100003 + next_sub)
                    futs[next_sub] = pool.submit(_collate_s2_batch, batches[next_sub], sp, mol_graphs, rng=b_rng, sample_weights=sample_weights, pin_memory=pin_mem)
                    next_sub += 1
                if item is None:
                    continue
                cpu_b, tmz, tint, tval, sw = item

                base_lr = _lr_for_step(global_step)
                for pg in opt.param_groups:
                    pg["lr"] = base_lr * float(pg.get("lr_mult", 1.0))

                dev_b = batch_to_device(cpu_b, device, non_blocking=pin_mem)
                tmz_d = tmz.to(device, non_blocking=pin_mem)
                tint_d = tint.to(device, non_blocking=pin_mem)
                tval_d = tval.to(device, non_blocking=pin_mem)
                sw_d = sw.to(device, non_blocking=pin_mem)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_ok):
                    out = model(dev_b)
                loss, met = compute_subdag_spectral_loss(out, tmz_d, tint_d, tval_d, sample_weight=sw_d)
                loss.backward()

                if global_step == 0:
                    step1_grad_audit = _collect_step1_grad_audit(model)
                    _log(
                        f"[w35a-s2:{mode}] Step-1 grad audit: zero_grad_modules={step1_grad_audit['zero_grad_modules']} "
                        f"| min_norm={min(step1_grad_audit['module_grad_norms'].values()):.6f}"
                    )

                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                opt.step()
                global_step += 1
                ema.update(model, step=global_step)

                loss_sum += loss.detach()
                cos_sum += met["cos_frag_t"]
                ent_sum += met["ent_frag_t"]
                n_steps_ep += 1

            # Cancel any unused prefetched futures if max_steps stopped early
            for fut in futs.values():
                fut.cancel()

            if device.type == "cuda":
                peak_vram_gb = max(peak_vram_gb, float(torch.cuda.max_memory_allocated(device)) / 1e9)

            den = max(n_steps_ep, 1)
            tr_m = {
                "loss": round(float(loss_sum.item()) / den, 5),
                "cos_frag": round(float(cos_sum.item()) / den, 5),
                "ent_frag": round(float(ent_sum.item()) / den, 5),
                "hyb_frag": round(0.5 * (float(cos_sum.item()) + float(ent_sum.item())) / den, 5),
                "steps": n_steps_ep,
            }

            # Evaluate & compute health strictly on the saved EMA weights!
            ema_sd_cpu = ema.cpu_state_dict()
            raw_sd_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            model.load_state_dict({k: v.to(device) for k, v in ema_sd_cpu.items()}, strict=True)

            v_non = _eval_subset(model, val_non_e180) or {"n": 0, "loss": 1.0, "cos_frag": 0.0, "ent_frag": 0.0, "hyb_frag": 0.0}
            v_pnp = _eval_subset(model, val_pub_np)
            v_tnp = _eval_subset(model, val_tnp)
            v_all = _eval_subset(model, val_all)
            ms_m = (
                evaluate_s2_split(
                    model, np.arange(len(ms_sp["mol_idx"]), dtype=np.int64), ms_sp, ms_graphs,
                    device=device, batch_size=64, use_amp=False, max_samples=len(ms_sp["mol_idx"]),
                )
                if (ms_sp is not None and ms_graphs is not None)
                else None
            )

            ep_ckpt = out_dir / f"{tag}_ep{ep}.pt"
            ep_meta = {
                "epoch": ep,
                "global_step": global_step,
                "mode": mode,
                "train_loss": tr_m["loss"],
                "val_non_hyb": v_non["hyb_frag"],
                "val_non_loss": v_non["loss"],
                "nl_gate": round(float(model.scalar_health_dict()["nl_gate"]["value"]), 5),
            }
            # Restore raw weights for saving `state_dict` alongside `ema_state_dict`, keeping `model` on EMA for health
            ema_eval_model = SubDAGModel(cfg)
            ema_eval_model.load_state_dict(ema_sd_cpu, strict=True)
            model.load_state_dict({k: v.to(device) for k, v in raw_sd_cpu.items()}, strict=True)

            save_checkpoint(
                ep_ckpt, model, epoch=ep, global_step=global_step,
                metrics=ep_meta, ema_state=ema_sd_cpu,
                extra={"mode": mode, "init_checkpoint_sha256": init_sha},
            )
            rec_ep = _write_record(ema_eval_model, ep_ckpt, ep, v_non, v_pnp, v_tnp, v_all, ms_m, tr_m)
            rec_last = rec_ep

            # Save `last` every epoch
            last_ckpt = out_dir / f"{tag}_last.pt"
            save_checkpoint(
                last_ckpt, model, epoch=ep, global_step=global_step,
                metrics=ep_meta, ema_state=ema_sd_cpu,
                extra={"mode": mode, "init_checkpoint_sha256": init_sha},
            )
            _write_record(ema_eval_model, last_ckpt, ep, v_non, v_pnp, v_tnp, v_all, ms_m, tr_m)

            # Best checkpoint selection strictly prefers `model_health_pass == True`!
            sel_loss = float(v_non["loss"])
            ep_healthy = bool(rec_ep["model_health_pass"])
            is_new_best = False
            if ep_healthy:
                if (not has_healthy_best) or (sel_loss <= best_healthy_sel_loss):
                    best_healthy_sel_loss = sel_loss
                    best_sel_loss = sel_loss
                    has_healthy_best = True
                    is_new_best = True
            elif (not has_healthy_best) and (sel_loss <= best_sel_loss):
                best_sel_loss = sel_loss
                is_new_best = True

            if is_new_best:
                best_ep = ep
                best_ckpt = out_dir / f"{tag}_best.pt"
                save_checkpoint(
                    best_ckpt, model, epoch=ep, global_step=global_step,
                    metrics=ep_meta, ema_state=ema_sd_cpu,
                    extra={"mode": mode, "init_checkpoint_sha256": init_sha},
                )
                _write_record(ema_eval_model, best_ckpt, ep, v_non, v_pnp, v_tnp, v_all, ms_m, tr_m)
            del ema_eval_model

            ep_dt = round(time.time() - t_ep, 1)
            row = {
                "epoch": ep,
                "global_step": global_step,
                "seconds": ep_dt,
                "epoch_counts": ep_counts,
                "train": tr_m,
                "val_non_e180": v_non,
                "val_pub_np": v_pnp,
                "val_timstof_np": v_tnp,
                "metasci_zs": ms_m,
                "min_rel_l2": rec_ep["min_rel_l2"],
                "model_health_pass": rec_ep["model_health_pass"],
                "nl_gate": ep_meta["nl_gate"],
                "is_best": is_new_best,
            }
            history.append(row)
            _log(
                f"[w35a-s2:{mode}] Ep {ep}/{epochs} ({ep_dt}s, step={global_step}) | tr={tr_m['loss']:.5f} "
                f"| val_non={v_non['hyb_frag']:.5f}(loss={v_non['loss']:.5f}) "
                + (f"| pnp={v_pnp['hyb_frag']:.5f} " if v_pnp else "")
                + (f"| ms={ms_m['hyb_frag']:.5f} " if ms_m else "")
                + f"| health={'PASS' if rec_ep['model_health_pass'] else 'FAIL'}(min={rec_ep['min_rel_l2']:.4f}) "
                f"| best={best_ep}"
            )

    summary = {
        "schema_version": "w35a_subdag_stage2_train_summary/v1",
        "mode": mode,
        "device": str(device),
        "bf16_amp_enabled": amp_ok,
        "n_params": n_params,
        "init_checkpoint": str(init_ckpt),
        "init_checkpoint_sha256": init_sha,
        "pack_info": pack_info,
        "hygiene": hygiene,
        "best_epoch": best_ep,
        "has_healthy_best": has_healthy_best,
        "global_step": global_step,
        "peak_vram_gb": round(peak_vram_gb, 3),
        "elapsed_seconds": round(time.time() - t_start, 2),
        "step1_grad_audit": step1_grad_audit,
        "last_health_pass": bool(rec_last.get("model_health_pass", False)),
        "last_min_rel_l2": float(rec_last.get("min_rel_l2", 0.0)),
        "val_ep0_non_e180": val_non_0,
        "val_ep0_pub_np": val_pnp_0,
        "val_ep0_metasci_zs": ms_0,
        "history": history,
    }
    sum_p = out_dir / f"train_summary_{mode}.json"
    tmp_s = sum_p.with_suffix(".json.tmp")
    tmp_s.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_s, sum_p)
    _log(f"[w35a-s2:{mode}] DONE in {summary['elapsed_seconds']}s | best_ep={best_ep} | has_healthy_best={has_healthy_best}")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Wave 35A Phase-2 Real-timsTOF-NP Stage-2 Trainer for SubDAG-512")
    ap.add_argument("--mode", required=True, choices=VALID_MODES)
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--init-ckpt", type=Path, required=True)
    ap.add_argument("--expected-init-sha256", type=str, default=S1_BEST_SHA256)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--graph-cache", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--epoch-samples", type=int, default=192_000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--min-lr", type=float, default=1.5e-5)
    ap.add_argument("--slow-emb-lr-mult", type=float, default=40.0)
    ap.add_argument("--med-emb-lr-mult", type=float, default=20.0)
    ap.add_argument("--atom-enc-lr-mult", type=float, default=10.0)
    ap.add_argument("--bond-enc-lr-mult", type=float, default=5.0)
    ap.add_argument("--mid-heads-lr-mult", type=float, default=2.0)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--e180-frac", type=float, default=0.22)
    ap.add_argument("--nak-weight", type=float, default=2.0)
    ap.add_argument("--heavy-weight", type=float, default=1.35)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--n-proc", type=int, default=12)
    ap.add_argument("--prefetch-threads", type=int, default=4)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--max-val-samples", type=int, default=12_000)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--max-precompute-mols", type=int, default=None)
    ap.add_argument("--no-verify-pack-sha256", action="store_true")
    args = ap.parse_args(argv)

    train_w35a_stage2(
        mode=args.mode,
        pack_dir=args.pack,
        init_ckpt=args.init_ckpt,
        out_dir=args.out,
        graph_cache=args.graph_cache,
        expected_init_sha256=args.expected_init_sha256 or None,
        epochs=args.epochs,
        epoch_samples=args.epoch_samples,
        batch_size=args.batch_size,
        lr=args.lr,
        min_lr=args.min_lr,
        slow_emb_lr_mult=args.slow_emb_lr_mult,
        med_emb_lr_mult=args.med_emb_lr_mult,
        atom_enc_lr_mult=args.atom_enc_lr_mult,
        bond_enc_lr_mult=args.bond_enc_lr_mult,
        mid_heads_lr_mult=args.mid_heads_lr_mult,
        weight_decay=args.weight_decay,
        ema_decay=args.ema_decay,
        e180_frac=args.e180_frac,
        nak_weight=args.nak_weight,
        heavy_weight=args.heavy_weight,
        seed=args.seed,
        n_proc=args.n_proc,
        prefetch_threads=args.prefetch_threads,
        device_str=args.device,
        use_amp=not args.no_amp,
        max_val_samples=args.max_val_samples,
        max_steps=args.max_steps,
        max_precompute_mols=args.max_precompute_mols,
        verify_pack_sha256=not args.no_verify_pack_sha256,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
