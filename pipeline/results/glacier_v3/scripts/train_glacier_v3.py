"""Unified unfrozen multi-adduct GLACIER v3 trainer (Positive + Negative) fixing EVERY GLACIER v2 audit finding.

Fixes implemented over GLACIER v2 & Pre-Train Audit (B1-B4, W1-W5):
  1. Unfreezes all previously-dead adaptable modules (`adduct_embedder`, `instrument_embedder`, `collision_embed_merged`,
     `formula_mapper`, `frag_card_mapper`, top layers of `root_module`, `inten_root_module`, and `fragment_decoder` via
     `--unfreeze-top-layers` / `--unfreeze-all-encoders`) while keeping `embedder` frozen (unreachable `_extra_embeddings`)
     and keeping frozen layers strictly in eval mode (`dropout_v3`), with differential AdamW LRs:
       - `head`:     `lr_head` (default `1e-4`), `weight_decay=0.0` on biases/norms/1D params
       - `cond`:     `lr_head * lr_cond_mult` (default `1.0x`), `weight_decay=0.0`
       - `backbone`: `lr_head * lr_backbone_mult` (default `0.2x`), `weight_decay=0.0` on embeddings/norms/biases
       - `gate`:     `lr_gate` (default `5e-3`), `weight_decay=0.0`, clipped independently from non-gate params.
  2. Real gradient flow into `root_module`, `fragment_decoder`, `formula_mapper`, `frag_card_mapper`:
     runs differentiable `proposals_with_logits()` on positives (`pos_idx`) with exact connected-component fragment
     mass matching, `LINSAT_TAU = 15.0` logit scaling, AND eval-mode probability-space teacher distillation
     (exact `0.0` step-0 `frag_distill` even with `dropout_v3(True)`!).
  3. Native multi-adduct warm-start with exact step-0 parity:
       - `--polarity positive`: upgrades `s3_arm3.pt` -> `pos_adduct_channels=True, gate_type="softplus"` covering
         `[M+H]+`, `[M+Na]+`, `[M+NH4]+`, `[M-H2O+H]+`, `[M+K]+`, `[M-2H2O+H]+`, zero-init ONLY new channels.
       - `--polarity negative`: upgrades `s2_neg.pt` -> `adduct_ion_channels=True, cl_fragment_channel=True,
         gate_type="softplus"` covering `[M-H]-`, `[M+CH2O2-H]-`, `[M+Cl]-`, `[M-H2O-H]-`, zero-init ONLY new channels.
  4. Eliminates anchor over-regularization & sharpens contrastive separation:
       - `lambda_anchor=0.08`, `lambda_anchor_rival=0.03`, `tau=0.06`, `lambda_rank=1.0`, `lambda_recon=1.0`,
         `lambda_full_recon=0.25`, `steps=30000`, cosine LR (`warmup=1000`, `min_lr_ratio=0.01`),
         `energy_dropout_mode="unknown_token"` (`0.10`), `ModelEMA(decay=0.999)` saving `best_ema.pt`.
       - Adduct-aligned anchor: anchors ONLY shared base/existing-loss shifts and masks `[M+Na]+`/`[M+K]+` to `0.0`.
  5. Hard-isomer `val_rivals.parquet` MRR@25 validation + AGENTS.md Gate #1 `.record.json` persistence:
       - Evaluates hard-isomer MRR@25 & win rate alongside `cos_term_mol` under strict FP32 non-TF32, selecting by
         composite `0.70 * val_hard_mrr25 + 0.30 * cos_term_mol`.
       - Saves per-module `rel_l2`, `abs_l2`, `max_gn`, and explicit `health_gate` (`best_step > 0`, core adapted
         modules `rel_l2 >= 0.01`) into BOTH `ckpt["extra"]` AND sibling `<stem>.record.json` + `health_summary.json`.

Usage:
  .venv/bin/python -I pipeline/results/glacier_v3/scripts/train_glacier_v3.py \
      --polarity positive --name glacier_v3_pos --init build/glacier/s3_arm3.pt --steps 30000 --device cuda
  .venv/bin/python -I pipeline/results/glacier_v3/scripts/train_glacier_v3.py \
      --polarity negative --name glacier_v3_neg --init build/glacier/s2_neg.pt --steps 25000 --device cuda
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import gc
import json
import math
import resource
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import numba as _numba

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover - pure-Python fallback exercised explicitly in tests
    _numba = None
    _HAS_NUMBA = False

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts"))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "glacier_stage3" / "scripts"))

import stage2_train as S2  # noqa: E402
import stage3_train as S3  # noqa: E402
import train as S1  # noqa: E402
import v3_common as V3  # noqa: E402
from pipeline.glacier import _chem as gchem  # noqa: E402
from pipeline.glacier.timstof import (  # noqa: E402
    CHLORIDE_ADDUCT_IDX,
    CHLORIDE_ANION_MZ,
    CONDITIONING_PARAMS,
    FRAGMENT_STAGE,
    GATE_PARAM_NAMES,
    NEG_V3_SUPPORTED_ADDUCTS,
    POS_V3_SUPPORTED_ADDUCTS,
    POTASSIUM_ADDUCT_IDX,
    PROTON_SHIFT,
    SODIUM_ADDUCT_IDX,
    TrainableGLACIER,
    features_of,
    merged,
    prepare,
    to_device,
)
from pipeline.paths import lock  # noqa: E402

UPPER = V3.GLACIER_UPPER_LIMIT
SCALE = V3.GLACIER_SCALE
TERM_MAX_PEAKS = V3.TERM_MEASURED_TOP
H_MASS = float(gchem.ELEMENT_TO_MASS["H"])
H2O_MASS = float(V3.H2O)
LINSAT_TAU = float(S2.LINSAT_TAU)  # 15.0 (matches glacier_msg.ckpt & stage2_train.py)

NO_DECAY_SUBSTRS: tuple[str, ...] = (
    "bias",
    "norm",
    "embed",
    "slots",
    "graph_token",
    "gate",
)

CORE_ADAPTED_MODULES_POS: tuple[str, ...] = (
    "adduct_embedder",
    "instrument_embedder",
    "inten_decoder",
    "inten_encoder",
    "output_map",
    "output_map_pos_adduct",
    "pos_adduct_ion_head",
)
CORE_ADAPTED_MODULES_NEG: tuple[str, ...] = (
    "adduct_embedder",
    "instrument_embedder",
    "inten_decoder",
    "inten_encoder",
    "output_map",
    "adduct_ion_head",
    "output_map_cl",
)


def _host_rss_gb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 3)


def _peak_vram_gb(device: str | torch.device) -> float:
    dev_type = device.type if isinstance(device, torch.device) else ("cuda" if str(device).startswith("cuda") else "cpu")
    if dev_type == "cuda" and torch.cuda.is_available():
        return round(float(torch.cuda.max_memory_allocated(device)) / 1e9, 3)
    return 0.0


def _maybe_sync(do_sync: bool) -> None:
    if do_sync:
        torch.cuda.synchronize()


@contextlib.contextmanager
def _mha_fastpath_disabled(active: bool = True):
    """Disable PyTorch's `no_grad`-only MHA fastpath so frozen BF16 teacher/anchor matches student bit-for-bit."""
    if not active or not hasattr(torch.backends, "mha"):
        yield
        return
    prev = bool(torch.backends.mha.get_fastpath_enabled())
    if prev:
        torch.backends.mha.set_fastpath_enabled(False)
    try:
        yield
    finally:
        if prev:
            torch.backends.mha.set_fastpath_enabled(True)


def _is_no_decay_param(name: str, p: nn.Parameter) -> bool:
    if p.ndim <= 1 or name in GATE_PARAM_NAMES or name in CONDITIONING_PARAMS:
        return True
    low = name.lower()
    return any(tok in low for tok in NO_DECAY_SUBSTRS)


def build_v3_optimizer(
    net: TrainableGLACIER,
    *,
    lr_head: float = 1e-4,
    lr_cond_mult: float = 1.0,
    lr_backbone_mult: float = 0.2,
    lr_gate: float = 5e-3,
    weight_decay: float = 1e-4,
    unfreeze_top_layers: int = 2,
    unfreeze_all_encoders: bool = False,
    unfreeze_cond: bool = True,
    unfreeze_frag_head: bool = True,
) -> tuple[torch.optim.AdamW, list[nn.Parameter], dict[str, int]]:
    """Build GLACIER v3 differential-LR AdamW with strict weight_decay=0.0 on embeddings, norms, biases, and gates."""
    grouped = net.trainable_v3(
        unfreeze_top_layers=unfreeze_top_layers,
        unfreeze_all_encoders=unfreeze_all_encoders,
        unfreeze_cond=unfreeze_cond,
        unfreeze_frag_head=unfreeze_frag_head,
    )
    lr_map = {
        "head": float(lr_head),
        "cond": float(lr_head) * float(lr_cond_mult),
        "backbone": float(lr_head) * float(lr_backbone_mult),
        "gate": float(lr_gate),
    }
    param_groups: list[dict] = []
    all_params: list[nn.Parameter] = []
    counts: dict[str, int] = {}

    for gname in ("head", "cond", "backbone", "gate"):
        decay_p: list[nn.Parameter] = []
        nodecay_p: list[nn.Parameter] = []
        for pname, p in grouped[gname]:
            all_params.append(p)
            if gname in ("cond", "gate") or _is_no_decay_param(pname, p):
                nodecay_p.append(p)
            else:
                decay_p.append(p)
        counts[gname] = len(decay_p) + len(nodecay_p)
        counts[f"{gname}_decay"] = len(decay_p)
        counts[f"{gname}_nodecay"] = len(nodecay_p)
        if decay_p:
            param_groups.append({"name": f"{gname}_decay", "params": decay_p, "lr": lr_map[gname], "weight_decay": float(weight_decay)})
        if nodecay_p:
            param_groups.append({"name": f"{gname}_nodecay", "params": nodecay_p, "lr": lr_map[gname], "weight_decay": 0.0})

    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.98), eps=1e-8)
    return opt, all_params, counts


def clip_v3_grad_norms(net: TrainableGLACIER, max_norm: float) -> tuple[float, float]:
    """Clip non-gate and gate parameters independently so `sqrt(eps)` gate spikes never crush backbone/head grads."""
    non_gate: list[nn.Parameter] = []
    gate_p: list[nn.Parameter] = []
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if name in GATE_PARAM_NAMES:
            gate_p.append(p)
        else:
            non_gate.append(p)
    gn_main = float(torch.nn.utils.clip_grad_norm_(non_gate, max_norm).item()) if non_gate else 0.0
    gn_gate = float(torch.nn.utils.clip_grad_norm_(gate_p, max_norm).item()) if gate_p else 0.0
    return gn_main, gn_gate


# ------------------------------------------------------------------------------------------------ EMA & Movement Tracker


class ModelEMA:
    """Exponential moving average over all trainable parameters of `TrainableGLACIER`."""

    def __init__(self, model: TrainableGLACIER, decay: float = 0.999):
        self.decay = float(decay)
        self.updates = 0
        self.shadow: dict[str, torch.Tensor] = {
            name: p.detach().float().clone()
            for name, p in model.named_parameters()
            if p.requires_grad
        }

    @torch.no_grad()
    def update(self, model: TrainableGLACIER) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        for name, p in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(d).add_(p.detach().float(), alpha=1.0 - d)

    @torch.no_grad()
    def apply_to(self, model: TrainableGLACIER) -> dict[str, torch.Tensor]:
        backup: dict[str, torch.Tensor] = {}
        for name, p in model.named_parameters():
            if name in self.shadow:
                backup[name] = p.detach().clone()
                p.data.copy_(self.shadow[name].to(device=p.device, dtype=p.dtype))
        return backup

    @torch.no_grad()
    def restore(self, model: TrainableGLACIER, backup: dict[str, torch.Tensor]) -> None:
        for name, p in model.named_parameters():
            if name in backup:
                p.data.copy_(backup[name].to(device=p.device, dtype=p.dtype))

    def state_dict(self) -> dict:
        return {
            "decay": self.decay,
            "updates": self.updates,
            "shadow": {k: v.detach().cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: dict, device: str | torch.device) -> None:
        self.decay = float(state.get("decay", self.decay))
        self.updates = int(state.get("updates", 0))
        sh = state.get("shadow") or {}
        for k in list(self.shadow.keys()):
            if k in sh:
                self.shadow[k] = sh[k].float().to(device)


def module_bucket_of(param_name: str) -> str:
    if param_name in GATE_PARAM_NAMES:
        return "gates"
    return param_name.split(".")[0]


class ModuleMovementTracker:
    """Tracks per-module `rel_l2`, `abs_l2`, and `grad_norm` vs step-0 initialization across training."""

    def __init__(self, model: TrainableGLACIER):
        self.init_params: dict[str, torch.Tensor] = {}
        self.init_bucket_norms: dict[str, float] = {}
        self.bucket_trainable_counts: dict[str, int] = {}
        self.bucket_total_counts: dict[str, int] = {}
        self.max_grad_norms: dict[str, float] = {}

        sq_by_bucket: dict[str, float] = {}
        for name, p in model.named_parameters():
            b = module_bucket_of(name)
            self.bucket_total_counts[b] = self.bucket_total_counts.get(b, 0) + 1
            if p.requires_grad:
                self.bucket_trainable_counts[b] = self.bucket_trainable_counts.get(b, 0) + 1
                ref = p.detach().float().cpu().clone()
                self.init_params[name] = ref
                sq_by_bucket[b] = sq_by_bucket.get(b, 0.0) + float((ref * ref).sum().item())
        for b, sq in sq_by_bucket.items():
            self.init_bucket_norms[b] = math.sqrt(max(sq, 0.0))

    @torch.no_grad()
    def grad_norms(self, model: TrainableGLACIER, *, update_max: bool = True) -> dict[str, float]:
        sq: dict[str, float] = {}
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            b = module_bucket_of(name)
            if p.grad is not None:
                g = p.grad.detach().float()
                sq[b] = sq.get(b, 0.0) + float((g * g).sum().item())
            else:
                sq.setdefault(b, 0.0)
        out = {b: round(math.sqrt(max(v, 0.0)), 6) for b, v in sorted(sq.items())}
        if update_max:
            for b, v in out.items():
                if v > self.max_grad_norms.get(b, 0.0):
                    self.max_grad_norms[b] = v
        return out

    @torch.no_grad()
    def movement(self, model: TrainableGLACIER) -> dict[str, dict[str, float]]:
        diff_sq: dict[str, float] = {b: 0.0 for b in self.bucket_trainable_counts}
        for name, p in model.named_parameters():
            if name not in self.init_params:
                continue
            b = module_bucket_of(name)
            ref = self.init_params[name].to(device=p.device, dtype=torch.float32)
            d = p.detach().float() - ref
            diff_sq[b] = diff_sq.get(b, 0.0) + float((d * d).sum().item())
        out: dict[str, dict[str, float]] = {}
        for b in sorted(self.bucket_trainable_counts):
            abs_l2 = math.sqrt(max(diff_sq.get(b, 0.0), 0.0))
            init_n = self.init_bucket_norms.get(b, 0.0)
            rel_l2 = (abs_l2 / init_n) if init_n > 1e-12 else abs_l2
            out[b] = {
                "abs_l2": round(abs_l2, 8),
                "rel_l2": round(rel_l2, 8),
                "init_norm": round(init_n, 6),
                "max_gn": round(self.max_grad_norms.get(b, 0.0), 6),
                "trainable_tensors": int(self.bucket_trainable_counts[b]),
                "total_tensors": int(self.bucket_total_counts.get(b, 0)),
            }
        return out

    def state_dict(self) -> dict:
        return {
            "init_params": self.init_params,
            "init_bucket_norms": self.init_bucket_norms,
            "bucket_trainable_counts": self.bucket_trainable_counts,
            "bucket_total_counts": self.bucket_total_counts,
            "max_grad_norms": dict(self.max_grad_norms),
        }

    def load_state_dict(self, state: dict) -> None:
        if "init_params" in state:
            self.init_params = {k: v.float().cpu() for k, v in state["init_params"].items()}
        if "init_bucket_norms" in state:
            self.init_bucket_norms = dict(state["init_bucket_norms"])
        if "max_grad_norms" in state:
            self.max_grad_norms = {k: float(v) for k, v in state["max_grad_norms"].items()}


def evaluate_health_gate(
    movement: dict[str, dict[str, float]],
    *,
    polarity: str,
    step: int,
    min_steps_for_health_gate: int = 2000,
    min_rel_l2: float = 0.01,
) -> dict:
    """Evaluate AGENTS.md Gate #1 (no silent no-op training runs / no step-0 revert)."""
    core = CORE_ADAPTED_MODULES_POS if polarity == "positive" else CORE_ADAPTED_MODULES_NEG
    present_core = [m for m in core if m in movement]
    stalled_core = [m for m in present_core if float(movement[m]["rel_l2"]) < float(min_rel_l2)]
    zero_any = [m for m, d in sorted(movement.items()) if float(d["abs_l2"]) == 0.0]
    reverted_to_step0 = int(step) == 0
    enforced = int(step) >= int(min_steps_for_health_gate)
    passed = (not reverted_to_step0) and (len(stalled_core) == 0)
    return {
        "step": int(step),
        "enforced": bool(enforced),
        "min_steps_for_health_gate": int(min_steps_for_health_gate),
        "min_rel_l2_threshold": float(min_rel_l2),
        "reverted_to_step0": bool(reverted_to_step0),
        "core_adapted_modules": present_core,
        "stalled_core_modules": stalled_core,
        "zero_movement_modules": zero_any,
        "health_gate_passed": bool(passed),
    }


def save_checkpoint_with_record(
    net: TrainableGLACIER,
    ckpt_path: Path,
    meta: dict,
    tracker: ModuleMovementTracker,
    *,
    polarity: str,
    step: int,
    min_steps_for_health_gate: int = 2000,
    is_ema: bool = False,
) -> dict:
    """Save `ckpt_path` with embedded `module_movement` + `health_gate` AND write sibling `<stem>.record.json`."""
    mv = tracker.movement(net)
    hg = evaluate_health_gate(
        mv,
        polarity=polarity,
        step=step,
        min_steps_for_health_gate=min_steps_for_health_gate,
    )
    enriched = {
        **meta,
        "step": int(step),
        "ema": bool(is_ema),
        "polarity": polarity,
        "gates": net.gate_summary(),
        "module_movement": mv,
        "health_gate": hg,
        "health_gate_passed": bool(hg["health_gate_passed"]),
    }
    net.save(ckpt_path, enriched)
    rec_path = ckpt_path.with_suffix(".record.json")
    rec_payload = {
        "checkpoint": ckpt_path.name,
        "checkpoint_sha256": V3.sha256_file(ckpt_path),
        "git_commit": V3.git_commit(),
        **enriched,
    }
    V3.write_json(rec_payload, rec_path)
    return rec_payload


# ------------------------------------------------------------------------------------------------ differentiable fragment + anchor losses


def slice_batch_for_proposals(batch: dict, indices: torch.Tensor) -> dict:
    gi = batch["graphormer"]
    return {
        "graphormer": {k: v.index_select(0, indices) for k, v in gi.items()},
        "num_atoms": batch["num_atoms"].index_select(0, indices),
        "adducts": batch["adducts"].index_select(0, indices),
        "collision_engs": batch["collision_engs"].index_select(0, indices),
        "instruments": batch["instruments"].index_select(0, indices),
        "root_form_vecs": batch["root_form_vecs"].index_select(0, indices),
        "adj_matrices": batch["adj_matrices"].index_select(0, indices),
        "masses": batch["masses"].index_select(0, indices),
        "adduct_mass_shifts": batch["adduct_mass_shifts"].index_select(0, indices),
    }


def merge_pos_and_rival_proposals(
    pos_prop: dict,
    riv_prop: dict,
    pos_idx: torch.Tensor,
    total_b: int,
    max_atoms: int,
) -> dict:
    device = pos_prop["root_tokens"].device
    pos_set = set(pos_idx.detach().cpu().tolist())
    riv_idx_list = [i for i in range(total_b) if i not in pos_set]
    riv_idx = torch.tensor(riv_idx_list, dtype=torch.long, device=device)

    rt = torch.empty(
        (total_b, pos_prop["root_tokens"].shape[1], pos_prop["root_tokens"].shape[2]),
        device=device,
        dtype=pos_prop["root_tokens"].dtype,
    )
    nd = torch.empty(
        (total_b, pos_prop["nodes"].shape[1], pos_prop["nodes"].shape[2]),
        device=device,
        dtype=pos_prop["nodes"].dtype,
    )
    rt.index_copy_(0, pos_idx, pos_prop["root_tokens"])
    nd.index_copy_(0, pos_idx, pos_prop["nodes"])
    if len(riv_idx_list) > 0:
        rt.index_copy_(0, riv_idx, riv_prop["root_tokens"].to(rt.dtype))
        nd.index_copy_(0, riv_idx, riv_prop["nodes"].to(nd.dtype))

    pos_counts = pos_prop["counts"].detach().cpu().tolist()
    riv_counts = riv_prop["counts"].detach().cpu().tolist() if len(riv_idx_list) > 0 else []
    pos_frags_split = list(torch.split(pos_prop["fragments"], pos_counts, dim=0)) if pos_counts else []
    riv_frags_split = list(torch.split(riv_prop["fragments"], riv_counts, dim=0)) if riv_counts else []

    pos_map = {int(b_i): j for j, b_i in enumerate(pos_idx.detach().cpu().tolist())}
    riv_map = {int(b_i): j for j, b_i in enumerate(riv_idx_list)}
    all_frags: list[torch.Tensor] = []
    all_counts: list[int] = []
    for b_i in range(total_b):
        if b_i in pos_map:
            j = pos_map[b_i]
            f_t = pos_frags_split[j]
            all_counts.append(int(pos_counts[j]))
        else:
            j = riv_map[b_i]
            f_t = riv_frags_split[j]
            all_counts.append(int(riv_counts[j]))
        if f_t.shape[1] < max_atoms:
            f_t = F.pad(f_t, (0, max_atoms - f_t.shape[1]), value=False)
        all_frags.append(f_t)
    return {
        "root_tokens": rt,
        "nodes": nd,
        "fragments": torch.cat(all_frags, dim=0),
        "counts": torch.tensor(all_counts, dtype=torch.long, device=device),
    }


def _slot_connected_component_hit_weights_py(
    pos_batch: dict,
    bp_mask: torch.Tensor,
    tgt_bin_pos: torch.Tensor,
    tgt_w_pos: torch.Tensor,
    *,
    h_shift_window: int = 3,
    match_tol_da: float = 0.05,
) -> torch.Tensor:
    """Pure-Python reference exact connected-component fragment matcher (`[B, S]`), also used as fallback if numba is absent."""
    B, S, _ = bp_mask.shape
    device = bp_mask.device
    adj_np = pos_batch["adj_matrices"].detach().cpu().numpy()
    masses_np = pos_batch["masses"].detach().cpu().numpy().astype(np.float64)
    nat_np = pos_batch["num_atoms"].detach().cpu().numpy()
    bp_np = (bp_mask > 0.5).detach().cpu().numpy()
    shift0_np = pos_batch["adduct_mass_shifts"][:, 0].detach().cpu().numpy().astype(np.float64)
    ad_np = pos_batch["adducts"].long().detach().cpu().numpy()
    tbin_np = tgt_bin_pos.detach().cpu().numpy()
    tw_np = tgt_w_pos.detach().cpu().numpy().astype(np.float64)
    h_grid = np.arange(-int(h_shift_window), int(h_shift_window) + 1, dtype=np.float64) * H_MASS

    out = np.zeros((B, S), dtype=np.float32)
    tol = float(match_tol_da)

    for b in range(B):
        n_b = int(nat_np[b])
        if n_b <= 0:
            continue
        ok_p = (tbin_np[b] > 0) & (tw_np[b] > 0.0)
        if not ok_p.any():
            continue
        tmz = (tbin_np[b, ok_p].astype(np.float64) - 1.0) / SCALE
        tw = tw_np[b, ok_p]
        m_b = masses_np[b, :n_b]
        nbrs = [np.flatnonzero(adj_np[b, u, :n_b] > 0).tolist() for u in range(n_b)]

        ad_idx = int(ad_np[b])
        ad_shifts = [float(shift0_np[b]), float(shift0_np[b]) - H2O_MASS]
        if ad_idx in (SODIUM_ADDUCT_IDX, POTASSIUM_ADDUCT_IDX):
            ad_shifts.append(float(PROTON_SHIFT))
        elif ad_idx == CHLORIDE_ADDUCT_IDX:
            ad_shifts.append(float(CHLORIDE_ANION_MZ))
        shift_offsets = np.array([s + h for s in ad_shifts for h in h_grid], dtype=np.float64)

        # Deduplicate unique breakpoint masks across S=200 slots for fast exact BFS
        score_cache: dict[tuple[int, ...], float] = {}
        for s in range(S):
            rem = tuple(int(x) for x in np.flatnonzero(bp_np[b, s, :n_b]))
            if rem in score_cache:
                out[b, s] = score_cache[rem]
                continue
            if not rem:
                comp_masses = [float(m_b.sum())]
            else:
                removed = [False] * n_b
                for u in rem:
                    removed[u] = True
                visited = [False] * n_b
                comp_masses = []
                for start in range(n_b):
                    if removed[start] or visited[start]:
                        continue
                    stack = [start]
                    visited[start] = True
                    cm = 0.0
                    comp_size = 0
                    while stack:
                        u = stack.pop()
                        cm += float(m_b[u])
                        comp_size += 1
                        for v in nbrs[u]:
                            if not removed[v] and not visited[v]:
                                visited[v] = True
                                stack.append(v)
                    if comp_size >= 2 and cm > 1.0:
                        comp_masses.append(cm)
            if not comp_masses:
                score_cache[rem] = 0.0
                out[b, s] = 0.0
                continue
            cm_arr = np.asarray(comp_masses, dtype=np.float64)
            # Candidate fragment m/z across all connected components and valid ion/H/H2O shifts
            cand_mzs = (cm_arr[:, None] + shift_offsets[None, :]).reshape(-1)
            cand_mzs = cand_mzs[cand_mzs > 1.0]
            if len(cand_mzs) == 0:
                val = 0.0
            else:
                # Match each target peak at most once per slot
                hit_p = np.abs(cand_mzs[:, None] - tmz[None, :]).min(axis=0) <= tol
                val = float(tw[hit_p].sum())
            score_cache[rem] = val
            out[b, s] = val

    return torch.from_numpy(out).to(device=device, dtype=torch.float32)


if _HAS_NUMBA:
    @_numba.njit(cache=False)
    def _slot_connected_component_hit_weights_numba(
        adj_np: np.ndarray,
        masses_np: np.ndarray,
        nat_np: np.ndarray,
        bp_np: np.ndarray,
        shift0_np: np.ndarray,
        ad_np: np.ndarray,
        tbin_np: np.ndarray,
        tw_np: np.ndarray,
        h_grid: np.ndarray,
        scale: float,
        tol: float,
        h2o_mass: float,
        proton_shift: float,
        chloride_anion_mz: float,
        sodium_idx: int,
        potassium_idx: int,
        chloride_idx: int,
    ) -> np.ndarray:
        B = bp_np.shape[0]
        S = bp_np.shape[1]
        N_bp = bp_np.shape[2]
        out = np.zeros((B, S), dtype=np.float32)
        if B == 0 or S == 0:
            return out

        n_h = h_grid.shape[0]
        n_t_max = tbin_np.shape[1]
        tab_size = 1
        while tab_size < S * 2:
            tab_size <<= 1
        tab_mask = tab_size - 1

        shift_offsets = np.empty(max(1, 3 * n_h), dtype=np.float64)
        hash_table = np.empty(tab_size, dtype=np.int32)
        tmz = np.empty(max(1, n_t_max), dtype=np.float64)
        tw = np.empty(max(1, n_t_max), dtype=np.float64)
        hit = np.empty(max(1, n_t_max), dtype=np.int32)

        for b in range(B):
            n_b = int(nat_np[b])
            if n_b <= 0:
                continue
            n_bp_b = n_b if n_b < N_bp else N_bp

            n_p = 0
            for p in range(n_t_max):
                tb = tbin_np[b, p]
                w = tw_np[b, p]
                if tb > 0 and w > 0.0:
                    tmz[n_p] = (float(tb) - 1.0) / scale
                    tw[n_p] = w
                    n_p += 1
            if n_p == 0:
                continue

            # Insertion sort target peaks by m/z (n_p <= 60) for O(log n_p) peak matching
            for i in range(1, n_p):
                km = tmz[i]
                kw = tw[i]
                j = i - 1
                while j >= 0 and tmz[j] > km:
                    tmz[j + 1] = tmz[j]
                    tw[j + 1] = tw[j]
                    j -= 1
                tmz[j + 1] = km
                tw[j + 1] = kw

            # Build CSR adjacency list in exact ascending neighbor order (matches Python DFS visit order)
            deg = np.zeros(n_b + 1, dtype=np.int32)
            for u in range(n_b):
                cnt = 0
                for v in range(n_b):
                    if adj_np[b, u, v]:
                        cnt += 1
                deg[u + 1] = deg[u] + cnt
            nbrs = np.empty(deg[n_b], dtype=np.int32)
            for u in range(n_b):
                pos = deg[u]
                for v in range(n_b):
                    if adj_np[b, u, v]:
                        nbrs[pos] = v
                        pos += 1

            total_mass_b = 0.0
            for u in range(n_b):
                total_mass_b += masses_np[b, u]

            s0 = shift0_np[b]
            ad_idx = int(ad_np[b])
            n_ad = 2
            ad0 = s0
            ad1 = s0 - h2o_mass
            ad2 = 0.0
            if ad_idx == sodium_idx or ad_idx == potassium_idx:
                n_ad = 3
                ad2 = proton_shift
            elif ad_idx == chloride_idx:
                n_ad = 3
                ad2 = chloride_anion_mz
            n_shifts = n_ad * n_h
            idx_sh = 0
            for h_i in range(n_h):
                shift_offsets[idx_sh] = ad0 + h_grid[h_i]
                idx_sh += 1
            for h_i in range(n_h):
                shift_offsets[idx_sh] = ad1 + h_grid[h_i]
                idx_sh += 1
            if n_ad == 3:
                for h_i in range(n_h):
                    shift_offsets[idx_sh] = ad2 + h_grid[h_i]
                    idx_sh += 1

            for i in range(tab_size):
                hash_table[i] = -1
            visit_stamp = np.zeros(n_b, dtype=np.int32)
            stack = np.empty(n_b, dtype=np.int32)
            comp_masses = np.empty(n_b, dtype=np.float64)
            for i in range(n_p):
                hit[i] = 0
            stamp = 0

            for s in range(S):
                h = np.int64(2166136261)
                n_rem = 0
                for u in range(n_bp_b):
                    if bp_np[b, s, u]:
                        h = ((h ^ np.int64(u + 1)) * np.int64(16777619)) & np.int64(0x7FFFFFFF)
                        n_rem += 1

                slot_pos = int(h & np.int64(tab_mask))
                cached_s = -1
                while True:
                    cand_s = hash_table[slot_pos]
                    if cand_s == -1:
                        break
                    same = True
                    for u in range(n_bp_b):
                        if bp_np[b, cand_s, u] != bp_np[b, s, u]:
                            same = False
                            break
                    if same:
                        cached_s = cand_s
                        break
                    slot_pos = (slot_pos + 1) & tab_mask
                if cached_s != -1:
                    out[b, s] = out[b, cached_s]
                    continue

                stamp += 1
                n_comp = 0
                if n_rem == 0:
                    comp_masses[0] = total_mass_b
                    n_comp = 1
                else:
                    for u in range(n_bp_b):
                        if bp_np[b, s, u]:
                            visit_stamp[u] = stamp
                    for start in range(n_b):
                        if visit_stamp[start] == stamp:
                            continue
                        visit_stamp[start] = stamp
                        stack[0] = start
                        sp = 1
                        cm = 0.0
                        comp_size = 0
                        while sp > 0:
                            sp -= 1
                            u = stack[sp]
                            cm += masses_np[b, u]
                            comp_size += 1
                            e0 = deg[u]
                            e1 = deg[u + 1]
                            for ei in range(e0, e1):
                                v = nbrs[ei]
                                if visit_stamp[v] != stamp:
                                    visit_stamp[v] = stamp
                                    stack[sp] = v
                                    sp += 1
                        if comp_size >= 2 and cm > 1.0:
                            comp_masses[n_comp] = cm
                            n_comp += 1

                val = 0.0
                if n_comp > 0:
                    for ci in range(n_comp):
                        cm = comp_masses[ci]
                        for ki in range(n_shifts):
                            cand = cm + shift_offsets[ki]
                            if cand <= 1.0:
                                continue
                            lo_val = cand - tol - 1e-9
                            hi_val = cand + tol + 1e-9
                            lo = 0
                            hi = n_p
                            while lo < hi:
                                mid = (lo + hi) >> 1
                                if tmz[mid] < lo_val:
                                    lo = mid + 1
                                else:
                                    hi = mid
                            p = lo
                            while p < n_p and tmz[p] <= hi_val:
                                if abs(cand - tmz[p]) <= tol:
                                    hit[p] = stamp
                                p += 1
                    for p in range(n_p):
                        if hit[p] == stamp:
                            val += tw[p]
                out[b, s] = np.float32(val)
                hash_table[slot_pos] = s

        return out


def _slot_connected_component_hit_weights(
    pos_batch: dict,
    bp_mask: torch.Tensor,
    tgt_bin_pos: torch.Tensor,
    tgt_w_pos: torch.Tensor,
    *,
    h_shift_window: int = 3,
    match_tol_da: float = 0.05,
) -> torch.Tensor:
    """Compute exact connected-component fragment masses produced by deleting each slot's breakpoint atoms
    (matching `_model.py::breakpoints_to_patterns`) and score each slot by matched target peak weight `[B, S]`."""
    if not _HAS_NUMBA:
        return _slot_connected_component_hit_weights_py(
            pos_batch, bp_mask, tgt_bin_pos, tgt_w_pos, h_shift_window=h_shift_window, match_tol_da=match_tol_da
        )
    device = bp_mask.device
    adj_np = np.ascontiguousarray(pos_batch["adj_matrices"].detach().cpu().numpy() > 0, dtype=np.bool_)
    masses_np = np.ascontiguousarray(pos_batch["masses"].detach().cpu().numpy(), dtype=np.float64)
    nat_np = np.ascontiguousarray(pos_batch["num_atoms"].detach().cpu().numpy(), dtype=np.int64)
    bp_np = np.ascontiguousarray((bp_mask > 0.5).detach().cpu().numpy(), dtype=np.bool_)
    shift0_np = np.ascontiguousarray(pos_batch["adduct_mass_shifts"][:, 0].detach().cpu().numpy(), dtype=np.float64)
    ad_np = np.ascontiguousarray(pos_batch["adducts"].long().detach().cpu().numpy(), dtype=np.int64)
    tbin_np = np.ascontiguousarray(tgt_bin_pos.detach().cpu().numpy(), dtype=np.int64)
    tw_np = np.ascontiguousarray(tgt_w_pos.detach().cpu().numpy(), dtype=np.float64)
    h_grid = np.ascontiguousarray(
        np.arange(-int(h_shift_window), int(h_shift_window) + 1, dtype=np.float64) * H_MASS, dtype=np.float64
    )
    out = _slot_connected_component_hit_weights_numba(
        adj_np,
        masses_np,
        nat_np,
        bp_np,
        shift0_np,
        ad_np,
        tbin_np,
        tw_np,
        h_grid,
        float(SCALE),
        float(match_tol_da),
        float(H2O_MASS),
        float(PROTON_SHIFT),
        float(CHLORIDE_ANION_MZ),
        int(SODIUM_ADDUCT_IDX),
        int(POTASSIUM_ADDUCT_IDX),
        int(CHLORIDE_ADDUCT_IDX),
    )
    return torch.from_numpy(out).to(device=device, dtype=torch.float32)


def compute_v3_frag_loss(
    net: TrainableGLACIER,
    pos_batch: dict,
    pos_prop: dict,
    tgt_bin_pos: torch.Tensor,
    tgt_w_pos: torch.Tensor,
    teacher: S2.FrozenFragmentTeacher | None = None,
    distill_weight: float = 0.05,
    anchor_eval_mode: bool = True,
    tau: float = LINSAT_TAU,
    h_shift_window: int = 3,
    match_tol_da: float = 0.05,
    use_bf16: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Differentiable fragment-stage loss with exact connected-component peak matching, `LINSAT_TAU=15.0` logit scaling,
    and eval-mode probability-space teacher distillation (guaranteeing exact `0.0` step-0 `frag_distill` even with
    `dropout_v3(True)` and `use_bf16=True`!)."""
    frag_logits = pos_prop["frag_logits"].float()          # [L, B, S, N]
    frag_card_logits = pos_prop["frag_card_logits"].float()  # [L, B, S, C]
    bp_mask = pos_prop["breakpoints"].float()              # [B, S, N] in {0, 1}
    num_atoms = pos_batch["num_atoms"]                     # [B]
    L, B, S, N = frag_logits.shape
    C = frag_card_logits.shape[-1]
    device = frag_logits.device
    dev_type = device.type
    inv_tau = 1.0 / float(tau)

    atom_valid = torch.arange(N, device=device).unsqueeze(0) < num_atoms.unsqueeze(1)  # [B, N]
    bp_valid = bp_mask * atom_valid.unsqueeze(1).float()
    bp_card = bp_valid.sum(dim=-1).long().clamp(min=0, max=C - 1)  # [B, S]

    with torch.no_grad():
        slot_hit_w = _slot_connected_component_hit_weights(
            pos_batch, bp_valid, tgt_bin_pos, tgt_w_pos, h_shift_window=h_shift_window, match_tol_da=match_tol_da
        )
        has_any_hit = slot_hit_w.sum(dim=-1, keepdim=True) > 0
        fallback_w = (bp_card > 0).float() * 0.05
        slot_w = torch.where(has_any_hit, slot_hit_w, fallback_w)
        slot_w_norm = slot_w / slot_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        matched_mask = slot_w > 0.0

    if L > 1:
        lw = torch.full((L,), 0.5, device=device, dtype=torch.float32)
        lw[-1] = 1.0
        lw = lw / lw.sum()
    else:
        lw = torch.ones((1,), device=device, dtype=torch.float32)

    # 1. Peak-reinforced slot loss on `LINSAT_TAU`-scaled logits (matching stage2_train.py scale!)
    fl = frag_logits * inv_tau
    atom_mask_4d = atom_valid.view(1, B, 1, N).float()
    atom_denom = atom_valid.float().sum(dim=-1).clamp(min=1.0).view(1, B, 1)
    bce_per_slot = (
        F.binary_cross_entropy_with_logits(
            fl, bp_valid.unsqueeze(0).expand(L, -1, -1, -1), reduction="none"
        )
        * atom_mask_4d
    ).sum(dim=-1) / atom_denom  # [L, B, S]
    ce_per_slot = F.cross_entropy(
        frag_card_logits.reshape(-1, C),
        bp_card.unsqueeze(0).expand(L, -1, -1).reshape(-1),
        reduction="none",
    ).view(L, B, S)
    reinf_per_layer = ((bce_per_slot + 0.5 * ce_per_slot) * slot_w_norm.unsqueeze(0)).sum(dim=-1).mean(dim=-1)
    reinf_loss = (reinf_per_layer * lw).sum()

    # 2. Eval-mode probability-space teacher distillation on unmatched slots (exact 0.0 at step 0 under dropout & bf16!)
    distill_loss = frag_logits.sum() * 0.0
    if teacher is not None and float(distill_weight) > 0.0:
        with torch.no_grad(), _mha_fastpath_disabled(bool(use_bf16)):
            with torch.amp.autocast(device_type=dev_type, dtype=torch.bfloat16, enabled=bool(use_bf16)):
                ref_logits, ref_card_logits = teacher(pos_batch)
            ref_fl = ref_logits.float() * inv_tau
            log_p_ref = F.log_softmax(ref_card_logits.float(), dim=-1)
            ref_prob = torch.sigmoid(ref_fl)

        if anchor_eval_mode:
            prev_modes = [(m, m.training) for m in net.modules()]
            net.dropout_v3(False)
            try:
                with _mha_fastpath_disabled(bool(use_bf16)):
                    with torch.amp.autocast(device_type=dev_type, dtype=torch.bfloat16, enabled=bool(use_bf16)):
                        eval_rt, eval_nodes = net._embed(pos_batch, net.root_module, append_is_timstof=False)
                        eval_pred = net.breakpoint_forward(eval_nodes, eval_rt, pos_batch["num_atoms"], pos_batch["root_form_vecs"])
            finally:
                for m, was in prev_modes:
                    m.training = was
            d_fl = eval_pred["frag_logits"].float() * inv_tau
            d_card = eval_pred["frag_card_logits"].float()
        else:
            d_fl = fl
            d_card = frag_card_logits

        unmatched = (~matched_mask).float().unsqueeze(0)  # [1, B, S]
        u_denom = unmatched.sum(dim=-1).clamp(min=1.0)    # [1, B]
        log_p_stu = F.log_softmax(d_card, dim=-1)
        kl_card = F.kl_div(log_p_stu, log_p_ref, reduction="none", log_target=True).sum(dim=-1).clamp(min=0.0)
        mse_prob = (((torch.sigmoid(d_fl) - ref_prob) ** 2) * atom_mask_4d).sum(dim=-1) / atom_denom
        d_per_layer = (((kl_card + mse_prob) * unmatched).sum(dim=-1) / u_denom).mean(dim=-1)
        distill_loss = (d_per_layer * lw).sum()

    total_frag = reinf_loss + float(distill_weight) * distill_loss
    diag = {
        "frag_reinf": float(reinf_loss.detach().item()),
        "frag_distill": float(distill_loss.detach().item()),
        "frag_matched_slots": float(matched_mask.float().sum(dim=-1).mean().item()),
    }
    return total_frag, diag


def compute_v3_anchor(
    net: TrainableGLACIER,
    anchor: TrainableGLACIER | None,
    batch: dict,
    prop_fp32: dict,
    pos_idx: torch.Tensor,
    inten_train: torch.Tensor,
    valid_train: torch.Tensor,
    polarity: str,
    anchor_eval_mode: bool = True,
    use_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Channel-aligned & adduct-masked anchor loss safe for upgraded GLACIER v3 checkpoints."""
    z = inten_train.sum() * 0.0
    if anchor is None:
        return z, z

    dev_type = inten_train.device.type
    if anchor_eval_mode:
        prev_modes = [(m, m.training) for m in net.modules()]
        net.dropout_v3(False)
        try:
            with _mha_fastpath_disabled(bool(use_bf16)):
                with torch.amp.autocast(device_type=dev_type, dtype=torch.bfloat16, enabled=bool(use_bf16)):
                    _, inten_stu, vp_stu, _ = net.spectrum_rows(batch, prop=prop_fp32)
            inten_stu = inten_stu.float()
        finally:
            for m, was in prev_modes:
                m.training = was
    else:
        inten_stu = inten_train.float()
        vp_stu = valid_train

    with torch.no_grad(), _mha_fastpath_disabled(bool(use_bf16)):
        with torch.amp.autocast(device_type=dev_type, dtype=torch.bfloat16, enabled=bool(use_bf16)):
            _, inten_ref, vp_ref, _ = anchor.spectrum_rows(batch, prop=prop_fp32)
        inten_ref = inten_ref.float()

    b = inten_stu.shape[0]
    out_sz = int(net.output_size)
    stu_shifts = int(net.shifts)
    ref_shifts = int(anchor.shifts)
    shared_shifts = min(stu_shifts, ref_shifts)
    max_frags = inten_stu.shape[1] // (stu_shifts * out_sz)

    if stu_shifts != ref_shifts:
        y_stu = inten_stu.view(b, max_frags, stu_shifts, out_sz)[:, :, :shared_shifts, :].reshape(b, -1)
        v_stu = vp_stu.view(b, max_frags, stu_shifts, out_sz)[:, :, :shared_shifts, :].reshape(b, -1)
        y_ref = inten_ref.view(b, max_frags, ref_shifts, out_sz)[:, :, :shared_shifts, :].reshape(b, -1)
        v_ref = vp_ref.view(b, max_frags, ref_shifts, out_sz)[:, :, :shared_shifts, :].reshape(b, -1)
        vp_shared = v_stu & v_ref
    else:
        y_stu, y_ref, vp_shared = inten_stu, inten_ref, (vp_stu & vp_ref)

    anc_all = S3.relative_intensity_anchor(y_stu, y_ref, vp_shared)

    anc_ok = torch.ones(b, dtype=torch.bool, device=anc_all.device)
    if polarity == "positive" and "adducts" in batch:
        ad_l = batch["adducts"].long().to(anc_all.device)
        anc_ok = (ad_l != SODIUM_ADDUCT_IDX) & (ad_l != POTASSIUM_ADDUCT_IDX)

    is_pos = torch.zeros(b, dtype=torch.bool, device=anc_all.device)
    is_pos[pos_idx] = True
    pos_mask = is_pos & anc_ok
    neg_mask = (~is_pos) & anc_ok

    anc_pos = anc_all[pos_mask].mean() if pos_mask.any() else z
    anc_neg = anc_all[neg_mask].mean() if neg_mask.any() else z
    return anc_pos, anc_neg


# ------------------------------------------------------------------------------------------------ Datasets


class V3GroupDataset(torch.utils.data.Dataset):
    """Multi-adduct grouped contrastive dataset for GLACIER v3 (preserves native adduct ions & merged CE)."""

    def __init__(
        self,
        table_dir: Path,
        batches: list[np.ndarray],
        smiles: np.ndarray,
        adducts: np.ndarray,
        mol_ids: np.ndarray,
        instruments: np.ndarray,
        energies: np.ndarray,
        precursor_mz: np.ndarray,
        rival_store: S3.CompactRivalStore,
        inten_instruments: tuple[str, ...],
        *,
        preserve_adduct_ions: bool = True,
        num_rivals: int = 7,
        hard_rivals: int = 5,
        energy_dropout_prob: float = 0.10,
        energy_dropout_mode: str = "unknown_token",
        is_merged: np.ndarray | None = None,
        seed: int = 0,
        start_microbatch: int = 0,
        cache_max_mols: int = 8000,
    ):
        self.table_dir = Path(table_dir)
        self.batches = batches
        self.smiles = smiles
        self.adducts = adducts
        self.mol_ids = mol_ids
        self.instruments = instruments
        self.energies = energies
        self.precursor_mz = precursor_mz
        self.rival_store = rival_store
        self.inten_instruments = tuple(inten_instruments)
        self.preserve_adduct_ions = bool(preserve_adduct_ions)
        self.num_rivals = int(num_rivals)
        self.hard_rivals = int(hard_rivals)
        self.energy_dropout_prob = float(energy_dropout_prob)
        self.energy_dropout_mode = str(energy_dropout_mode)
        self.is_merged = is_merged
        self.seed = int(seed)
        self.start_microbatch = int(start_microbatch)
        self.cache_max_mols = int(cache_max_mols)
        self._mz = None
        self._it = None
        self._off = None
        self._cache: collections.OrderedDict[str, dict | None] | None = None

    def _init_worker(self) -> None:
        if self._mz is None:
            if torch.utils.data.get_worker_info() is not None:
                torch.set_num_threads(1)
            self._mz = np.load(self.table_dir / "peaks_mz.npy", mmap_mode="r")
            self._it = np.load(self.table_dir / "peaks_it.npy", mmap_mode="r")
            self._off = np.load(self.table_dir / "offsets.npy")
            self._cache = collections.OrderedDict()

    def _feat(self, s: str) -> dict | None:
        assert self._cache is not None
        if s in self._cache:
            self._cache.move_to_end(s)
            return self._cache[s]
        try:
            f = features_of(s, compact_edge_input=True)
        except Exception:  # noqa: BLE001
            f = None
        self._cache[s] = f
        if len(self._cache) > self.cache_max_mols:
            self._cache.popitem(last=False)
        return f

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, idx: int):
        self._init_worker()
        rows_in = self.batches[idx]
        global_mb = self.start_microbatch + idx
        rng = np.random.default_rng((self.seed * 1000003 + global_mb * 9176 + 17) & 0xFFFFFFFF)

        feats: list[dict] = []
        en_list: list[float] = []
        ad_list: list[str] = []
        inst_list: list[str] = []
        group_ids: list[int] = []
        group_offsets: list[int] = [0]
        kept_rows: list[int] = []
        cuts: list[float] = []
        tgt_mzs: list[np.ndarray] = []
        tgt_ws: list[np.ndarray] = []
        full_cuts: list[float] = []
        full_mzs: list[np.ndarray] = []
        full_ws: list[np.ndarray] = []

        g_idx = 0
        for r in rows_in:
            r = int(r)
            s_pos = str(self.smiles[r])
            f_pos = self._feat(s_pos)
            if f_pos is None:
                continue
            mid = int(self.mol_ids[r])
            riv_smis = self.rival_store.sample_rivals(mid, self.num_rivals, self.hard_rivals, rng)
            riv_feats = []
            for rs in riv_smis:
                rf = self._feat(rs)
                if rf is not None:
                    riv_feats.append(rf)
            if not riv_feats:
                continue

            a, b = int(self._off[r]), int(self._off[r + 1])
            pmz = float(self.precursor_mz[r])
            ad = str(self.adducts[r])
            rmz = np.asarray(self._mz[a:b], dtype=np.float64)
            rit = np.asarray(self._it[a:b], dtype=np.float64)
            tv = V3.term_peaks_v3(rmz, rit, pmz, ad, preserve_adduct_ions=self.preserve_adduct_ions)
            if tv is None:
                continue
            cut, t_mz, t_w, _ = tv
            cut = min(cut, UPPER - 1e-6)
            m_ok = t_mz <= cut
            t_mz, t_w = t_mz[m_ok], t_w[m_ok]
            if len(t_mz) == 0:
                continue
            nw = float(np.linalg.norm(t_w))
            if nw <= 0.0:
                continue
            t_w = (t_w / nw).astype(np.float32)

            fv = V3.full_peaks_v3(rmz, rit, pmz, ad, preserve_adduct_ions=self.preserve_adduct_ions)
            if fv is not None:
                fcut, f_mz, f_w, _ = fv
                fcut = min(fcut, UPPER - 1e-6)
                f_w = f_w.astype(np.float32)
            else:
                fcut, f_mz, f_w = cut, t_mz, t_w

            is_m = bool(self.is_merged[r]) if self.is_merged is not None else False
            use_e, _ = S3.resolve_query_energy(
                float(self.energies[r]),
                self.energy_dropout_mode,
                self.energy_dropout_prob,
                rng,
                is_merged_spectrum=is_m,
            )
            use_inst = str(self.instruments[r])

            n_grp = 1 + len(riv_feats)
            feats.append(f_pos)
            feats.extend(riv_feats)
            en_list.extend([use_e] * n_grp)
            ad_list.extend([ad] * n_grp)
            inst_list.extend([use_inst] * n_grp)
            group_ids.extend([g_idx] * n_grp)
            group_offsets.append(len(feats))
            kept_rows.append(r)
            cuts.append(cut)
            tgt_mzs.append(t_mz)
            tgt_ws.append(t_w)
            full_cuts.append(fcut)
            full_mzs.append(f_mz)
            full_ws.append(f_w)
            g_idx += 1

        if g_idx == 0:
            return None

        batch = prepare(feats, en_list, ad_list, inst_list, self.inten_instruments)
        tgt_bin = torch.zeros((g_idx, TERM_MAX_PEAKS), dtype=torch.long)
        tgt_w = torch.zeros((g_idx, TERM_MAX_PEAKS), dtype=torch.float32)
        full_tgt_bin = torch.zeros((g_idx, V3.FULL_TOP), dtype=torch.long)
        full_tgt_w = torch.zeros((g_idx, V3.FULL_TOP), dtype=torch.float32)
        for j, (mz, w, fmz, fw) in enumerate(zip(tgt_mzs, tgt_ws, full_mzs, full_ws)):
            k = min(len(mz), TERM_MAX_PEAKS)
            tgt_bin[j, :k] = torch.from_numpy(np.floor(mz[:k] * SCALE).astype(np.int64) + 1)
            tgt_w[j, :k] = torch.from_numpy(w[:k])
            kf = min(len(fmz), V3.FULL_TOP)
            full_tgt_bin[j, :kf] = torch.from_numpy(np.floor(fmz[:kf] * SCALE).astype(np.int64) + 1)
            full_tgt_w[j, :kf] = torch.from_numpy(fw[:kf])
        cut_bin = torch.tensor([int(math.floor(c * SCALE)) + 1 for c in cuts], dtype=torch.long)
        full_cut_bin = torch.tensor([int(math.floor(c * SCALE)) + 1 for c in full_cuts], dtype=torch.long)
        return {
            "batch": batch,
            "rows": torch.tensor(kept_rows, dtype=torch.long),
            "group_ids": torch.tensor(group_ids, dtype=torch.long),
            "group_offsets": torch.tensor(group_offsets, dtype=torch.long),
            "tgt_bin": tgt_bin,
            "tgt_w": tgt_w,
            "cut_bin": cut_bin,
            "full_tgt_bin": full_tgt_bin,
            "full_tgt_w": full_tgt_w,
            "full_cut_bin": full_cut_bin,
        }


# ------------------------------------------------------------------------------------------------ Reusable single-step & smoke harness


def execute_v3_microbatch(
    net: TrainableGLACIER,
    anchor: TrainableGLACIER | None,
    teacher: S2.FrozenFragmentTeacher | None,
    item: dict,
    *,
    polarity: str,
    device: str | torch.device,
    use_bf16: bool = False,
    tau: float = 0.06,
    lambda_rank: float = 1.0,
    lambda_recon: float = 1.0,
    lambda_full_recon: float = 0.25,
    lambda_anchor: float = 0.08,
    lambda_anchor_rival: float = 0.03,
    frag_weight: float = 0.15,
    frag_distill_weight: float = 0.05,
    anchor_eval_mode: bool = True,
    loss_scale: float = 1.0,
    profile_sync: bool = False,
) -> dict[str, float]:
    """Run one full GLACIER v3 forward + backward microbatch (differentiable proposals on positives + contrastive + recon + full_recon + anchor)."""
    dev_type = "cuda" if str(device).startswith("cuda") else "cpu"
    do_sync = bool(profile_sync and dev_type == "cuda" and torch.cuda.is_available())
    _maybe_sync(do_sync)
    t_h2d0 = time.perf_counter()
    batch = to_device(item["batch"], device)
    group_ids = item["group_ids"].to(device, non_blocking=True)
    group_offsets = item["group_offsets"]
    cut_bin = item["cut_bin"].to(device, non_blocking=True)[group_ids]
    tgt_bin = item["tgt_bin"].to(device, non_blocking=True)[group_ids]
    tgt_w = item["tgt_w"].to(device, non_blocking=True)[group_ids]
    pos_idx = group_offsets[:-1].to(device, non_blocking=True)
    total_b = int(batch["num_atoms"].shape[0])
    max_atoms = int(batch["graphormer"]["x"].shape[1])
    _maybe_sync(do_sync)
    t_fwd0 = time.perf_counter()

    pos_batch = slice_batch_for_proposals(batch, pos_idx)
    pos_set = set(pos_idx.detach().cpu().tolist())
    riv_idx_list = [i for i in range(total_b) if i not in pos_set]

    with torch.amp.autocast(device_type=dev_type, dtype=torch.bfloat16, enabled=use_bf16):
        if float(frag_weight) > 0.0:
            pos_prop = net.proposals_with_logits(pos_batch)
            if riv_idx_list:
                riv_idx = torch.tensor(riv_idx_list, dtype=torch.long, device=device)
                riv_prop = net.proposals(slice_batch_for_proposals(batch, riv_idx))
            else:
                riv_prop = {
                    "root_tokens": pos_prop["root_tokens"][:0],
                    "nodes": pos_prop["nodes"][:0],
                    "fragments": pos_prop["fragments"][:0],
                    "counts": pos_prop["counts"][:0],
                }
            prop = merge_pos_and_rival_proposals(pos_prop, riv_prop, pos_idx, total_b, max_atoms)
        else:
            pos_prop = None
            prop = net.proposals(batch)
        masses, inten, valid_pos, _ = net.spectrum_rows(batch, prop=prop)

    inten_f = inten.float()
    prop_fp32 = {k: (v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v) for k, v in prop.items()}

    scores = S3.fragment_cosine_sim(masses, inten_f, valid_pos, cut_bin, tgt_bin, tgt_w)
    rank_loss, rdiag = S3.contrastive_group_loss(scores, group_offsets, tau=tau)
    recon_loss = (1.0 - scores[pos_idx]).mean()
    if float(lambda_full_recon) > 0.0 and "full_tgt_bin" in item and "full_cut_bin" in item:
        f_cut = item["full_cut_bin"].to(device, non_blocking=True)
        f_bin = item["full_tgt_bin"].to(device, non_blocking=True)
        f_w = item["full_tgt_w"].to(device, non_blocking=True)
        full_scores_pos = S3.fragment_cosine_sim(masses[pos_idx], inten_f[pos_idx], valid_pos[pos_idx], f_cut, f_bin, f_w)
        full_recon_loss = (1.0 - full_scores_pos).mean()
    else:
        full_recon_loss = inten_f.sum() * 0.0
    _maybe_sync(do_sync)
    t_anc0 = time.perf_counter()

    anc_pos, anc_neg = compute_v3_anchor(
        net,
        anchor,
        batch,
        prop_fp32,
        pos_idx,
        inten_f,
        valid_pos,
        polarity=polarity,
        anchor_eval_mode=anchor_eval_mode,
        use_bf16=use_bf16,
    )
    _maybe_sync(do_sync)
    t_bfs0 = time.perf_counter()

    if pos_prop is not None and float(frag_weight) > 0.0:
        frag_loss, fdiag = compute_v3_frag_loss(
            net,
            pos_batch,
            pos_prop,
            item["tgt_bin"].to(device, non_blocking=True),
            item["tgt_w"].to(device, non_blocking=True),
            teacher=teacher,
            distill_weight=frag_distill_weight,
            anchor_eval_mode=anchor_eval_mode,
            use_bf16=use_bf16,
        )
    else:
        frag_loss = inten_f.sum() * 0.0
        fdiag = {"frag_reinf": 0.0, "frag_distill": 0.0, "frag_matched_slots": 0.0}
    _maybe_sync(do_sync)
    t_bwd0 = time.perf_counter()

    total_loss = (
        float(lambda_rank) * rank_loss
        + float(lambda_recon) * recon_loss
        + float(lambda_full_recon) * full_recon_loss
        + float(lambda_anchor) * anc_pos
        + float(lambda_anchor_rival) * anc_neg
        + float(frag_weight) * frag_loss
    )
    if not torch.isfinite(total_loss):
        raise RuntimeError(f"Non-finite loss in GLACIER v3: {total_loss.item()}")

    (total_loss * float(loss_scale)).backward()
    _maybe_sync(do_sync)
    t_bwd1 = time.perf_counter()

    return {
        "loss": float(total_loss.detach().item()),
        "rank_loss": float(rank_loss.detach().item()),
        "recon_loss": float(recon_loss.detach().item()),
        "full_recon_loss": float(full_recon_loss.detach().item()),
        "anchor_pos": float(anc_pos.detach().item()),
        "anchor_neg": float(anc_neg.detach().item()),
        "frag_loss": float(frag_loss.detach().item()),
        "prof_h2d_ms": (t_fwd0 - t_h2d0) * 1000.0,
        "prof_fwd_ms": (t_anc0 - t_fwd0) * 1000.0,
        "prof_anchor_ms": (t_bfs0 - t_anc0) * 1000.0,
        "prof_bfs_ms": (t_bwd0 - t_bfs0) * 1000.0,
        "prof_bwd_ms": (t_bwd1 - t_bwd0) * 1000.0,
        **fdiag,
        **rdiag,
    }


def load_or_upgrade_v3_model(
    init_path: str | Path,
    polarity: str,
    device: str | torch.device = "cpu",
    *,
    gate_type: str = "softplus",
    pos_adduct_channels: bool | None = None,
    adduct_ion_channels: bool | None = None,
    cl_fragment_channel: bool | None = None,
) -> TrainableGLACIER:
    if polarity == "positive":
        use_pos_ad = True if pos_adduct_channels is None else bool(pos_adduct_channels)
        return TrainableGLACIER.upgrade_from_checkpoint(
            init_path,
            gate_type=gate_type,
            pos_adduct_channels=use_pos_ad,
            supported_adducts=POS_V3_SUPPORTED_ADDUCTS if use_pos_ad else None,
            device=str(device),
        )
    if polarity == "negative":
        use_ion = True if adduct_ion_channels is None else bool(adduct_ion_channels)
        use_cl = use_ion if cl_fragment_channel is None else (bool(cl_fragment_channel) and use_ion)
        return TrainableGLACIER.upgrade_from_checkpoint(
            init_path,
            gate_type=gate_type,
            adduct_ion_channels=use_ion,
            cl_fragment_channel=use_cl,
            supported_adducts=NEG_V3_SUPPORTED_ADDUCTS if use_ion else None,
            device=str(device),
        )
    raise ValueError(f"unknown polarity {polarity!r}")


# ------------------------------------------------------------------------------------------------ Validation (with val_rivals MRR@25!)


@torch.no_grad()
def evaluate_v3_validation(
    net: TrainableGLACIER,
    df_all: pd.DataFrame,
    val_idx: np.ndarray,
    peaks_mz: np.ndarray,
    peaks_it: np.ndarray,
    offsets: np.ndarray,
    device: str,
    *,
    val_rivals_df: pd.DataFrame | None = None,
    pool_df: pd.DataFrame | None = None,
    val_rank_limit: int = 400,
    seed: int = 42,
    preserve_adduct_ions: bool = True,
    val_batch: int = 32,
) -> dict:
    """Strict FP32 non-TF32 multi-adduct validation: closeness (`cos_term_mol`, `cos_full_mol`), sparsity (`exp_h`),
    AND hard same-formula isomer ranking (`val_hard_mrr25`, `val_hard_win_rate`, `val_hard_top1`) on `val_rivals`."""
    from pipeline.isomer_rank.simulated import cosine as exact_cosine

    net.dropout_v3(False)
    t0 = time.time()
    v_batches = S1.build_eval_batches(val_idx, df_all["heavy_atoms"].to_numpy()[val_idx], val_batch)
    sm_arr = df_all["glacier_smiles"].astype(str).to_numpy()
    ad_arr = df_all["adduct"].astype(str).to_numpy()
    inst_arr = df_all["instrument_class"].astype(str).to_numpy()
    en_arr = df_all["energy"].to_numpy(dtype=np.float64)
    pmz_arr = df_all["precursor_mz"].to_numpy(dtype=np.float64)
    mk_arr = df_all["molecule_key"].astype(str).to_numpy()

    feat_cache: dict[str, dict] = {}
    sim_cache: dict[tuple[str, str, float | None, str], tuple[np.ndarray, np.ndarray]] = {}
    records: list[dict] = []

    def _sim_key(smi: str, ad: str, en: float, inst: str) -> tuple[str, str, float | None, str]:
        return (smi, ad, None if math.isnan(en) else round(float(en), 4), inst)

    def _simulate_quads(quads: list[tuple[str, str, float, str]]) -> None:
        todo = [q for q in quads if _sim_key(*q) not in sim_cache]
        if not todo:
            return
        # Deduplicate preserving order
        uniq_todo: list[tuple[str, str, float, str]] = []
        seen_k: set[tuple] = set()
        for q in todo:
            k = _sim_key(*q)
            if k not in seen_k:
                seen_k.add(k)
                uniq_todo.append(q)
        for a0 in range(0, len(uniq_todo), val_batch):
            chunk = uniq_todo[a0 : a0 + val_batch]
            feats = []
            for s, _, _, _ in chunk:
                if s not in feat_cache:
                    feat_cache[s] = features_of(s, compact_edge_input=True)
                feats.append(feat_cache[s])
            b_cpu = prepare(
                feats,
                [float(q[2]) for q in chunk],
                [q[1] for q in chunk],
                [q[3] for q in chunk],
                net.inten_instruments,
            )
            batch = to_device(b_cpu, device)
            # Attach bit-exact graph_attn_bias cache indices when chunk repeats SMILES
            if len(chunk) > 1:
                seen_s: dict[str, int] = {}
                u_l, inv_l = [], []
                for idx_c, q in enumerate(chunk):
                    uid = seen_s.get(q[0])
                    if uid is None:
                        uid = len(u_l)
                        seen_s[q[0]] = uid
                        u_l.append(idx_c)
                    inv_l.append(uid)
                if len(u_l) < len(chunk):
                    batch["_unique_mol_idx"] = torch.tensor(u_l, dtype=torch.long, device=batch["num_atoms"].device)
                    batch["_mol_inv_idx"] = torch.tensor(inv_l, dtype=torch.long, device=batch["num_atoms"].device)
            prop = net.proposals(batch)
            masses, inten, _, counts = net.spectrum_rows(batch, prop=prop)
            for j, q in enumerate(chunk):
                smz, sit = merged(net, masses[j], inten[j], int(counts[j].item()))
                sim_cache[_sim_key(*q)] = (smz, sit)

    with V3.tf32_disabled():
        # 1. Full val closeness + sparsity
        for rows in v_batches:
            quads = [(sm_arr[r], ad_arr[r], float(en_arr[r]), inst_arr[r]) for r in rows]
            _simulate_quads(quads)
            for r, q in zip(rows, quads):
                smz, sit = sim_cache[_sim_key(*q)]
                a, b = int(offsets[r]), int(offsets[r + 1])
                rmz = np.asarray(peaks_mz[a:b], dtype=np.float64)
                rit = np.asarray(peaks_it[a:b], dtype=np.float64)
                ad = ad_arr[r]
                pmz = float(pmz_arr[r])
                tv = V3.term_peaks_v3(rmz, rit, pmz, ad, preserve_adduct_ions=preserve_adduct_ions)
                fv = V3.full_peaks_v3(rmz, rit, pmz, ad, preserve_adduct_ions=preserve_adduct_ions)
                c_term = exact_cosine(tv[0], tv[1], tv[2], smz, sit) if tv is not None else float("nan")
                c_full = exact_cosine(fv[0], fv[1], fv[2], smz, sit) if fv is not None else float("nan")
                _, _, eh = S3.spectrum_sparsity(smz, sit)
                records.append({
                    "row_idx": int(r),
                    "molecule_key": mk_arr[r],
                    "adduct": ad,
                    "cos_term": c_term,
                    "cos_full": c_full,
                    "exp_h": eh,
                })

        # 2. Hard same-formula isomer ranking on `val_rivals.parquet`
        val_mrr25 = float("nan")
        val_win = float("nan")
        val_top1 = float("nan")
        n_rank_mols = 0
        if val_rivals_df is not None and pool_df is not None and len(val_rivals_df) > 0 and len(records) > 0:
            vdf = df_all.iloc[val_idx].copy()
            vdf["row_idx"] = val_idx
            has_riv = set(val_rivals_df["molecule_key"].astype(str).unique())
            cand_mols = sorted(set(vdf["molecule_key"].astype(str).unique()) & has_riv)
            if val_rank_limit > 0 and len(cand_mols) > val_rank_limit:
                rng = np.random.default_rng(seed + 1337)
                pick = np.sort(rng.choice(len(cand_mols), size=val_rank_limit, replace=False))
                panel_mols = [cand_mols[int(i)] for i in pick]
            else:
                panel_mols = cand_mols

            id_to_smi = dict(zip(pool_df["rival_id"].to_numpy(), pool_df["glacier_smiles"].astype(str).to_numpy()))
            vr_sub = val_rivals_df[val_rivals_df["molecule_key"].astype(str).isin(set(panel_mols))].sort_values(
                ["molecule_key", "rank"]
            )
            rivals_by_mk: dict[str, list[str]] = {}
            for mk, rid in zip(vr_sub["molecule_key"].astype(str), vr_sub["rival_id"].to_numpy()):
                s_r = id_to_smi.get(int(rid))
                if s_r:
                    rivals_by_mk.setdefault(mk, []).append(s_r)

            rows_by_mk: dict[str, list[int]] = {}
            for r in val_idx:
                mk = mk_arr[r]
                if mk in rivals_by_mk:
                    rows_by_mk.setdefault(mk, []).append(int(r))

            riv_quads: list[tuple[str, str, float, str]] = []
            for mk, r_list in rows_by_mk.items():
                for r in r_list:
                    ad, en, inst = ad_arr[r], float(en_arr[r]), inst_arr[r]
                    for rs in rivals_by_mk[mk]:
                        riv_quads.append((rs, ad, en, inst))
            _simulate_quads(riv_quads)

            mrrs, wins, top1s = [], [], []
            for mk, r_list in rows_by_mk.items():
                r_smis = rivals_by_mk[mk]
                if not r_smis:
                    continue
                spec_views = []
                for r in r_list:
                    a, b = int(offsets[r]), int(offsets[r + 1])
                    tv = V3.term_peaks_v3(
                        np.asarray(peaks_mz[a:b], dtype=np.float64),
                        np.asarray(peaks_it[a:b], dtype=np.float64),
                        float(pmz_arr[r]),
                        ad_arr[r],
                        preserve_adduct_ions=preserve_adduct_ions,
                    )
                    if tv is not None:
                        spec_views.append((r, tv))
                if not spec_views:
                    continue
                pos_s = sm_arr[r_list[0]]
                pos_score = float(np.mean([
                    exact_cosine(tv[0], tv[1], tv[2], *sim_cache[_sim_key(pos_s, ad_arr[r], float(en_arr[r]), inst_arr[r])])
                    for r, tv in spec_views
                ]))
                riv_scores = [
                    float(np.mean([
                        exact_cosine(tv[0], tv[1], tv[2], *sim_cache[_sim_key(rs, ad_arr[r], float(en_arr[r]), inst_arr[r])])
                        for r, tv in spec_views
                    ]))
                    for rs in r_smis
                ]
                sr = np.asarray(riv_scores, dtype=np.float64)
                better = int((sr > pos_score).sum())
                tied = int((sr == pos_score).sum())
                worse = int((sr < pos_score).sum())
                eff_rank = 1.0 + better + 0.5 * tied
                mrrs.append(1.0 / eff_rank if eff_rank <= 25.0 else 0.0)
                wins.append((worse + 0.5 * tied) / max(1, len(sr)))
                top1s.append(1.0 if better == 0 and tied == 0 else (1.0 / (1.0 + tied) if better == 0 else 0.0))
            if mrrs:
                n_rank_mols = len(mrrs)
                val_mrr25 = float(np.mean(mrrs))
                val_win = float(np.mean(wins))
                val_top1 = float(np.mean(top1s))

    rdf = pd.DataFrame(records)
    if rdf.empty:
        return {
            "cos_term_mol": 0.0,
            "cos_full_mol": 0.0,
            "exp_h": 0.0,
            "val_hard_mrr25": None,
            "val_hard_win_rate": None,
            "val_hard_top1": None,
            "val_rank_mols": 0,
            "selection_score": 0.0,
            "by_adduct": {},
            "seconds": round(time.time() - t0, 1),
        }
    mol_df = rdf.groupby("molecule_key", as_index=False).agg(
        cos_term=("cos_term", "mean"),
        cos_full=("cos_full", "mean"),
        exp_h=("exp_h", "mean"),
    )
    cos_term_mol = float(mol_df["cos_term"].mean())
    cos_full_mol = float(mol_df["cos_full"].mean())
    exp_h_mean = float(mol_df["exp_h"].mean())
    sel_score = (0.70 * val_mrr25 + 0.30 * cos_term_mol) if (n_rank_mols > 0 and math.isfinite(val_mrr25)) else cos_term_mol

    by_ad = {}
    for ad, grp in rdf.groupby("adduct"):
        by_ad[str(ad)] = {
            "n_rows": int(len(grp)),
            "cos_term": round(float(grp["cos_term"].mean()), 5),
            "cos_full": round(float(grp["cos_full"].mean()), 5),
            "exp_h": round(float(grp["exp_h"].mean()), 3),
        }
    return {
        "cos_term_mol": round(cos_term_mol, 6),
        "cos_full_mol": round(cos_full_mol, 6),
        "exp_h": round(exp_h_mean, 3),
        "val_hard_mrr25": round(val_mrr25, 6) if math.isfinite(val_mrr25) else None,
        "val_hard_win_rate": round(val_win, 6) if math.isfinite(val_win) else None,
        "val_hard_top1": round(val_top1, 6) if math.isfinite(val_top1) else None,
        "val_rank_mols": int(n_rank_mols),
        "selection_score": round(float(sel_score), 6),
        "by_adduct": by_ad,
        "seconds": round(time.time() - t0, 1),
    }


# ------------------------------------------------------------------------------------------------ CLI & Main Training Loop


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="GLACIER v3 unfrozen multi-adduct trainer (positive & negative).")
    ap.add_argument("--polarity", choices=("positive", "negative"), required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--init", default=None, help="Warm-start checkpoint (default: s3_arm3.pt for pos, s2_neg.pt for neg)")
    ap.add_argument("--anchor-ckpt", default=None, help="Anchor checkpoint (default: --init)")
    ap.add_argument("--table", default=None)
    ap.add_argument("--rivals", default=None)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--stop-step", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--min-lr-ratio", type=float, default=0.01)
    ap.add_argument("--effective-groups", type=int, default=16)
    ap.add_argument("--batch-groups", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=0)
    ap.add_argument("--num-rivals", type=int, default=7)
    ap.add_argument("--hard-rivals", type=int, default=5)
    ap.add_argument("--unfreeze-top-layers", type=int, default=2)
    ap.add_argument("--unfreeze-all-encoders", action="store_true")
    ap.add_argument("--lr-head", type=float, default=1e-4)
    ap.add_argument("--lr-cond-mult", type=float, default=1.0)
    ap.add_argument("--lr-backbone-mult", type=float, default=0.2)
    ap.add_argument("--lr-gate", type=float, default=5e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--tau", type=float, default=0.06)
    ap.add_argument("--lambda-rank", type=float, default=1.0)
    ap.add_argument("--lambda-recon", type=float, default=1.0)
    ap.add_argument("--lambda-full-recon", type=float, default=0.25)
    ap.add_argument("--lambda-anchor", type=float, default=0.08)
    ap.add_argument("--lambda-anchor-rival", type=float, default=0.03)
    ap.add_argument("--frag-weight", type=float, default=0.15)
    ap.add_argument("--frag-distill-weight", type=float, default=0.05)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--energy-dropout-mode", choices=S3.VALID_ENERGY_DROPOUT_MODES, default="unknown_token")
    ap.add_argument("--energy-dropout-prob", type=float, default=0.10)
    ap.add_argument("--gate-type", choices=("softplus", "tanh"), default="softplus")
    ap.add_argument("--no-pos-adduct-channels", action="store_true")
    ap.add_argument("--no-adduct-ion-channels", action="store_true")
    ap.add_argument("--no-cl-fragment-channel", action="store_true")
    ap.add_argument("--strip-ion-loss", action="store_true")
    ap.add_argument("--amp-dtype", choices=("auto", "bf16", "none"), default="auto")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--profile-sync", action="store_true", help="CUDA-sync phase boundaries for accurate GPU profiling (first 30 steps, or all when <=100 steps)")
    ap.add_argument("--movement-every", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--val-limit", type=int, default=2000)
    ap.add_argument("--val-rank-limit", type=int, default=400)
    ap.add_argument("--val-batch", type=int, default=32)
    ap.add_argument("--keep-top-k", type=int, default=3)
    ap.add_argument("--min-steps-for-health-gate", type=int, default=2000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    return ap


def resolve_amp_bf16(amp_dtype: str, device: str | torch.device) -> tuple[bool, tuple[int, int] | None]:
    """Resolve BF16 autocast and CUDA compute capability; guard Turing T4 (`cc < (8, 0)`) from slow emulated BF16."""
    dev_str = str(device)
    is_cuda = dev_str.startswith("cuda") and torch.cuda.is_available()
    cc: tuple[int, int] | None = None
    if is_cuda:
        dev = torch.device(dev_str)
        raw_cc = torch.cuda.get_device_capability(dev)
        cc = (int(raw_cc[0]), int(raw_cc[1]))
    if amp_dtype == "auto":
        use_bf16 = bool(is_cuda and torch.cuda.is_bf16_supported() and cc is not None and cc[0] >= 8)
    else:
        use_bf16 = amp_dtype == "bf16"
    return use_bf16, cc


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    warnings.filterwarnings("ignore", message=".*nested tensors is in prototype.*")

    if args.init is None:
        args.init = str(V3.SHIPPED_POS_CKPT if args.polarity == "positive" else V3.SHIPPED_NEG_CKPT)
    if args.table is None:
        args.table = str(V3.POS_TABLE_DIR if args.polarity == "positive" else V3.NEG_TABLE_DIR)
    if args.rivals is None:
        args.rivals = str(V3.POS_RIVALS_DIR if args.polarity == "positive" else V3.NEG_RIVALS_DIR)
    if args.out_root is None:
        args.out_root = str(V3.POS_TRAIN_DIR if args.polarity == "positive" else V3.NEG_TRAIN_DIR)

    is_cuda = args.device.startswith("cuda") and torch.cuda.is_available()
    use_bf16, gpu_cc = resolve_amp_bf16(args.amp_dtype, args.device)
    if not is_cuda:
        torch.set_num_threads(args.threads)
    else:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.grad_accum > 0:
        micro_g, grad_accum = max(1, int(args.batch_groups)), int(args.grad_accum)
        vram_gb = round(float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 ** 3), 1) if is_cuda else 0.0
    else:
        micro_g, grad_accum, vram_gb = V3.resolve_vram_microbatch(args.effective_groups, args.batch_groups, 1, args.device)

    table_dir = Path(args.table)
    rivals_dir = Path(args.rivals)
    out = Path(args.out_root) / args.name
    out.mkdir(parents=True, exist_ok=True)
    preserve_ions = not args.strip_ion_loss

    with lock(out):
        mine_rec_path = rivals_dir / "mine_record.json"
        if not mine_rec_path.exists():
            raise FileNotFoundError(f"Refusing to train without zero-leakage audit record: {mine_rec_path}")
        mrec = json.loads(mine_rec_path.read_text())
        audit = mrec.get("zero_leakage_audit", {})
        if not audit or any(v != 0 for v in audit.values()):
            raise RuntimeError(f"Refusing to train: mine_record.json audit failed: {audit}")
        V3.log(f"Verified zero-leakage audit: {audit}")

        df = pd.read_parquet(table_dir / "spectra.parquet")
        assert set(df["split"].unique()) <= {"train", "val"}, "Refusing to train on unexpected splits!"
        peaks_mz = np.load(table_dir / "peaks_mz.npy", mmap_mode="r")
        peaks_it = np.load(table_dir / "peaks_it.npy", mmap_mode="r")
        offsets = np.load(table_dir / "offsets.npy")

        train_store, mol_ids, va_rivals_df, pool_df = S3.load_rival_stores(rivals_dir, df)
        has_frag = (df["n_peaks_frag"] > 0).to_numpy()
        has_rival = np.array([train_store.count(int(m)) >= 1 for m in mol_ids], dtype=bool)
        train_idx = np.flatnonzero((df["split"] == "train").to_numpy() & has_frag & has_rival)
        val_idx = np.flatnonzero((df["split"] == "val").to_numpy() & has_frag)
        if args.val_limit > 0 and len(val_idx) > args.val_limit:
            rng_v = np.random.default_rng(args.seed)
            val_idx = np.sort(rng_v.choice(val_idx, size=args.val_limit, replace=False))

        train_df = df.iloc[train_idx].reset_index(drop=True)
        probs = V3.compute_v3_draw_weights(train_df, polarity=args.polarity)
        total_mbs = int(args.steps) * grad_accum + 64
        train_batches = S3.build_group_batch_plan(
            train_idx, train_df["heavy_atoms"].to_numpy(), probs, total_mbs, micro_g, args.seed
        )

        start_step = 0
        best_val = -1e9
        best_ema_val = -1e9
        best_step = 0
        best_ema_step = 0
        resume_state = None
        anchor_ckpt_path = args.anchor_ckpt or args.init

        if args.resume:
            rpath = Path(args.resume) / "train_state.pt" if Path(args.resume).is_dir() else Path(args.resume)
            resume_state = torch.load(rpath, map_location="cpu", weights_only=False)
            local_last = rpath.parent / "last.pt"
            load_p = local_last if local_last.exists() else Path(resume_state["model_path"])
            net = TrainableGLACIER.load(load_p, device=args.device)
            start_step = int(resume_state["step"])
            best_val = float(resume_state.get("best_val", -1e9))
            best_ema_val = float(resume_state.get("best_ema_val", -1e9))
            best_step = int(resume_state.get("best_step", 0))
            best_ema_step = int(resume_state.get("best_ema_step", 0))
            saved_anc = resume_state.get("anchor_path")
            if args.anchor_ckpt:
                anchor_ckpt_path = args.anchor_ckpt
            elif saved_anc and Path(str(saved_anc)).exists():
                anchor_ckpt_path = str(saved_anc)
            else:
                anchor_ckpt_path = args.init
            V3.log(f"Resumed GLACIER v3 [{args.polarity}] {args.name} from step {start_step}")
        else:
            net = load_or_upgrade_v3_model(
                args.init,
                args.polarity,
                device=args.device,
                gate_type=args.gate_type,
                pos_adduct_channels=not args.no_pos_adduct_channels,
                adduct_ion_channels=not args.no_adduct_ion_channels,
                cl_fragment_channel=not args.no_cl_fragment_channel,
            )

        anchor = None
        if args.lambda_anchor > 0.0 or args.lambda_anchor_rival > 0.0:
            anchor = TrainableGLACIER.load(anchor_ckpt_path, device=args.device)
            anchor.eval().requires_grad_(False)

        teacher = None
        if args.frag_weight > 0.0 and args.frag_distill_weight > 0.0:
            src_teacher = anchor if anchor is not None else TrainableGLACIER.load(args.init, device=args.device)
            teacher = S2.FrozenFragmentTeacher(src_teacher).to(args.device)

        opt, params, pcounts = build_v3_optimizer(
            net,
            lr_head=args.lr_head,
            lr_cond_mult=args.lr_cond_mult,
            lr_backbone_mult=args.lr_backbone_mult,
            lr_gate=args.lr_gate,
            weight_decay=args.weight_decay,
            unfreeze_top_layers=args.unfreeze_top_layers,
            unfreeze_all_encoders=args.unfreeze_all_encoders,
        )
        base_lrs = [g["lr"] for g in opt.param_groups]
        ema = ModelEMA(net, decay=args.ema_decay)
        tracker = ModuleMovementTracker(net)
        top_k_mgr = S1.TopKCheckpointManager.from_state_dict(
            out,
            resume_state.get("top_k_manager") if resume_state else None,
            default_k=args.keep_top_k,
        )

        if resume_state is not None:
            opt.load_state_dict(resume_state["optimizer_state"])
            for st in opt.state.values():
                for k, v in st.items():
                    if isinstance(v, torch.Tensor) and k != "step":
                        st[k] = v.to(args.device)
            if "ema_state" in resume_state:
                ema.load_state_dict(resume_state["ema_state"], args.device)
            if "tracker_state" in resume_state:
                tracker.load_state_dict(resume_state["tracker_state"])

        cfg_doc = {
            **vars(args),
            "resolved_batch_groups": micro_g,
            "resolved_grad_accum": grad_accum,
            "resolved_effective_groups": micro_g * grad_accum,
            "use_bf16": use_bf16,
            "cuda_compute_capability": list(gpu_cc) if gpu_cc is not None else None,
            "vram_gb": vram_gb,
            "trainable_param_counts": pcounts,
            "pos_adduct_channels": net.pos_adduct_channels,
            "adduct_ion_channels": net.adduct_ion_channels,
            "cl_fragment_channel": net.cl_fragment_channel,
            "supported_adducts": list(net.supported_adducts),
        }
        if not args.resume or not (out / "config.json").exists():
            V3.write_json(cfg_doc, out / "config.json")

        V3.log(
            f"GLACIER v3 [{args.polarity}] {args.name}: device={args.device} (vram={vram_gb}GB, cc={gpu_cc}, bf16={use_bf16}), "
            f"groups={micro_g}x{grad_accum} (eff={micro_g * grad_accum}), param_groups={pcounts}, "
            f"pos_ad_ch={net.pos_adduct_channels}, neg_ion_ch={net.adduct_ion_channels}, cl_ch={net.cl_fragment_channel}"
        )

        n_workers = int(args.workers)
        cache_max_mols = 8000
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    if int(line.split()[1]) / (1024 * 1024) < 24.0:
                        n_workers = min(n_workers, 2)
                        cache_max_mols = 2000
                    break
        except Exception:  # noqa: BLE001
            pass

        sm_arr = df["glacier_smiles"].astype(str).to_numpy()
        ad_arr = df["adduct"].astype(str).to_numpy()
        inst_arr = df["instrument_class"].astype(str).to_numpy()
        en_arr = df["energy"].to_numpy(dtype=np.float64)
        pmz_arr = df["precursor_mz"].to_numpy(dtype=np.float64)
        is_merged_arr = df["is_merged"].to_numpy(dtype=bool) if "is_merged" in df.columns else None

        stop_target = args.stop_step if args.stop_step > 0 else args.steps
        start_mb = start_step * grad_accum
        stop_mb = stop_target * grad_accum
        rem_batches = train_batches[start_mb : min(len(train_batches), stop_mb + 32)]

        train_ds = V3GroupDataset(
            table_dir,
            rem_batches,
            sm_arr,
            ad_arr,
            mol_ids,
            inst_arr,
            en_arr,
            pmz_arr,
            train_store,
            net.inten_instruments,
            preserve_adduct_ions=preserve_ions,
            num_rivals=args.num_rivals,
            hard_rivals=args.hard_rivals,
            energy_dropout_prob=args.energy_dropout_prob,
            energy_dropout_mode=args.energy_dropout_mode,
            is_merged=is_merged_arr,
            seed=args.seed,
            start_microbatch=start_mb,
            cache_max_mols=cache_max_mols,
        )
        train_loader = torch.utils.data.DataLoader(
            train_ds,
            batch_size=None,
            shuffle=False,
            num_workers=n_workers,
            prefetch_factor=4 if n_workers else None,
            persistent_workers=bool(n_workers),
            pin_memory=is_cuda,
            generator=torch.Generator().manual_seed(args.seed),
        )

        log_path = out / "log.jsonl"
        t0 = time.time()

        def write_log(rec: dict) -> None:
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

        if start_step == 0:
            vres = evaluate_v3_validation(
                net, df, val_idx, peaks_mz, peaks_it, offsets, args.device,
                val_rivals_df=va_rivals_df, pool_df=pool_df, val_rank_limit=args.val_rank_limit, seed=args.seed,
                preserve_adduct_ions=preserve_ions, val_batch=args.val_batch,
            )
            best_val = float(vres["selection_score"])
            best_ema_val = best_val
            best_step = 0
            best_ema_step = 0
            V3.log(f"step 0 val: {json.dumps(vres)}")
            write_log({"step": 0, "seconds": round(time.time() - t0, 1), "val": vres})
            meta0 = {"val": vres, "config": cfg_doc}
            save_checkpoint_with_record(net, out / "step_0.pt", meta0, tracker, polarity=args.polarity, step=0, min_steps_for_health_gate=args.min_steps_for_health_gate, is_ema=False)
            save_checkpoint_with_record(net, out / "best.pt", meta0, tracker, polarity=args.polarity, step=0, min_steps_for_health_gate=args.min_steps_for_health_gate, is_ema=False)
            save_checkpoint_with_record(net, out / "best_ema.pt", meta0, tracker, polarity=args.polarity, step=0, min_steps_for_health_gate=args.min_steps_for_health_gate, is_ema=True)

        if resume_state is not None:
            if "torch_rng_state" in resume_state:
                torch.set_rng_state(resume_state["torch_rng_state"])
            if is_cuda and "cuda_rng_state_all" in resume_state and len(resume_state["cuda_rng_state_all"]) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(resume_state["cuda_rng_state_all"])

        net.dropout_v3(True)
        opt.zero_grad(set_to_none=True)
        mb_in_step = 0
        cur_step = start_step
        acc = collections.defaultdict(float)
        acc_mb = acc_st = acc_clip = acc_sync_st = 0
        last_mod_gn: dict[str, float] = {}
        t_last = time.time()
        run_steps_total = max(1, stop_target - start_step)
        train_iter = iter(train_loader)
        t_step_start: float | None = None

        while True:
            t_wait0 = time.perf_counter()
            if t_step_start is None:
                t_step_start = t_wait0
            try:
                item = next(train_iter)
            except StopIteration:
                break
            acc["prof_loader_wait_ms"] += (time.perf_counter() - t_wait0) * 1000.0
            if item is None:
                continue
            do_sync = bool(args.profile_sync and is_cuda and (run_steps_total <= 100 or (cur_step - start_step) < 30))
            mb_w = S1.microbatch_loss_scale(len(item["rows"]), micro_g, grad_accum=grad_accum, enabled=True)
            step_diag = execute_v3_microbatch(
                net,
                anchor,
                teacher,
                item,
                polarity=args.polarity,
                device=args.device,
                use_bf16=use_bf16,
                tau=args.tau,
                lambda_rank=args.lambda_rank,
                lambda_recon=args.lambda_recon,
                lambda_full_recon=args.lambda_full_recon,
                lambda_anchor=args.lambda_anchor,
                lambda_anchor_rival=args.lambda_anchor_rival,
                frag_weight=args.frag_weight,
                frag_distill_weight=args.frag_distill_weight,
                anchor_eval_mode=True,
                loss_scale=mb_w,
                profile_sync=do_sync,
            )
            for k, v in step_diag.items():
                if isinstance(v, (int, float)):
                    acc[k] += float(v)
            acc_mb += 1
            mb_in_step += 1
            if mb_in_step < grad_accum:
                continue

            cur_step += 1
            sc = S1.lr_scale(cur_step, args.warmup, args.steps, min_lr_ratio=args.min_lr_ratio)
            for g, b in zip(opt.param_groups, base_lrs):
                g["lr"] = b * sc

            if cur_step % args.movement_every == 0 or cur_step % args.log_every == 0 or cur_step == stop_target or cur_step == 1:
                last_mod_gn = tracker.grad_norms(net, update_max=True)

            _maybe_sync(do_sync)
            t_opt0 = time.perf_counter()
            gn, gn_gate = clip_v3_grad_norms(net, args.grad_clip)
            if gn > float(args.grad_clip):
                acc_clip += 1
            opt.step()
            opt.zero_grad(set_to_none=True)
            net.clamp_gates_()
            ema.update(net)
            _maybe_sync(do_sync)
            t_opt1 = time.perf_counter()
            acc["prof_opt_ms"] += (t_opt1 - t_opt0) * 1000.0
            acc["prof_step_ms"] += (t_opt1 - t_step_start) * 1000.0
            t_step_start = None
            mb_in_step = 0
            acc["grad_norm"] += gn
            acc["grad_norm_gate"] += gn_gate
            acc_st += 1
            if do_sync:
                acc_sync_st += 1

            is_sync_flush = bool(args.profile_sync and is_cuda and run_steps_total > 100 and (cur_step - start_step) == 30)
            is_log_step = (cur_step % args.log_every == 0) or (cur_step == args.steps) or (cur_step == stop_target) or is_sync_flush
            is_move_step = (cur_step % args.movement_every == 0) or (cur_step == args.steps) or (cur_step == stop_target)
            if is_log_step or is_move_step:
                el = time.time() - t_last
                dm, ds = max(1, acc_mb), max(1, acc_st)
                step_ms = acc["prof_step_ms"] / ds
                prof = {
                    "loader_wait_ms": round(acc["prof_loader_wait_ms"] / ds, 2),
                    "h2d_ms": round(acc["prof_h2d_ms"] / ds, 2),
                    "fwd_ms": round(acc["prof_fwd_ms"] / ds, 2),
                    "bfs_ms": round(acc["prof_bfs_ms"] / ds, 2),
                    "anchor_ms": round(acc["prof_anchor_ms"] / ds, 2),
                    "bwd_ms": round(acc["prof_bwd_ms"] / ds, 2),
                    "opt_ms": round(acc["prof_opt_ms"] / ds, 2),
                    "step_ms": round(step_ms, 2),
                    "steps_per_s": round(1000.0 / max(step_ms, 1e-6), 3),
                    "peak_vram_gb": _peak_vram_gb(args.device),
                    "host_rss_gb": _host_rss_gb(),
                    "cuda_synced": bool(is_cuda and acc_st > 0 and acc_sync_st == acc_st),
                }
                rec = {
                    "step": cur_step,
                    "seconds": round(time.time() - t0, 1),
                    "sec_per_step": round(el / ds, 4),
                    "lr_scale": round(sc, 6),
                    "loss": round(acc["loss"] / dm, 5),
                    "rank_loss": round(acc["rank_loss"] / dm, 5),
                    "recon_loss": round(acc["recon_loss"] / dm, 5),
                    "full_recon_loss": round(acc["full_recon_loss"] / dm, 5),
                    "anchor_pos": round(acc["anchor_pos"] / dm, 5),
                    "anchor_neg": round(acc["anchor_neg"] / dm, 5),
                    "frag_loss": round(acc["frag_loss"] / dm, 5),
                    "frag_reinf": round(acc["frag_reinf"] / dm, 5),
                    "frag_distill": round(acc["frag_distill"] / dm, 5),
                    "pos_cos": round(acc["pos_cos"] / dm, 4),
                    "rival_mean_cos": round(acc["rival_mean_cos"] / dm, 4),
                    "group_win": round(acc["group_win"] / dm, 4),
                    "grad_norm": round(acc["grad_norm"] / ds, 4),
                    "grad_norm_gate": round(acc["grad_norm_gate"] / ds, 4),
                    "clip_rate": round(acc_clip / float(ds), 4),
                    "grad_norm_modules": last_mod_gn,
                    "profile": prof,
                    **net.gate_summary(),
                }
                if is_move_step:
                    mv = tracker.movement(net)
                    rec["module_movement"] = mv
                    stalled = [m for m, d in mv.items() if d["abs_l2"] == 0.0]
                    rec["stalled_unfrozen_modules"] = stalled
                    if stalled:
                        V3.log(f"WARNING step {cur_step}: stalled unfrozen modules (abs_l2==0): {stalled}")
                    mv_summary = " ".join(f"{m}:{d['rel_l2']:.4f}" for m, d in sorted(mv.items()))
                    V3.log(f"step {cur_step} movement rel_l2: {mv_summary}")
                V3.log(
                    f"step {cur_step}/{args.steps}: tot={rec['loss']:.4f} rank={rec['rank_loss']:.4f} "
                    f"rec={rec['recon_loss']:.4f} frec={rec['full_recon_loss']:.4f} "
                    f"frag={rec['frag_loss']:.4f}({rec['frag_distill']:.4f}) anc=({rec['anchor_pos']:.4f},{rec['anchor_neg']:.4f}) "
                    f"cos=({rec['pos_cos']:.3f} vs {rec['rival_mean_cos']:.3f}) win={rec['group_win']:.3f} "
                    f"gn={rec['grad_norm']:.2f} {rec['sec_per_step']:.3f}s/st | "
                    f"prof: wait={prof['loader_wait_ms']:.1f} h2d={prof['h2d_ms']:.1f} fwd={prof['fwd_ms']:.1f} "
                    f"bfs={prof['bfs_ms']:.1f} anc={prof['anchor_ms']:.1f} bwd={prof['bwd_ms']:.1f} opt={prof['opt_ms']:.1f} "
                    f"st={prof['step_ms']:.1f}ms vram={prof['peak_vram_gb']:.2f}GB rss={prof['host_rss_gb']:.2f}GB"
                )
                write_log(rec)
                acc.clear()
                acc_mb = acc_st = acc_clip = acc_sync_st = 0
                t_last = time.time()

            is_eval_step = (cur_step % args.eval_every == 0) or (cur_step == args.steps)
            is_stop_step = cur_step >= stop_target
            meta_s = None
            if is_eval_step:
                vres_live = evaluate_v3_validation(
                    net, df, val_idx, peaks_mz, peaks_it, offsets, args.device,
                    val_rivals_df=va_rivals_df, pool_df=pool_df, val_rank_limit=args.val_rank_limit, seed=args.seed,
                    preserve_adduct_ions=preserve_ions, val_batch=args.val_batch,
                )
                backup = ema.apply_to(net)
                try:
                    vres_ema = evaluate_v3_validation(
                        net, df, val_idx, peaks_mz, peaks_it, offsets, args.device,
                        val_rivals_df=va_rivals_df, pool_df=pool_df, val_rank_limit=args.val_rank_limit, seed=args.seed,
                        preserve_adduct_ions=preserve_ions, val_batch=args.val_batch,
                    )
                    meta_ema = {"val": vres_ema, "config": cfg_doc}
                    ema_sel = float(vres_ema["selection_score"])
                    if ema_sel > best_ema_val:
                        best_ema_val = ema_sel
                        best_ema_step = cur_step
                        save_checkpoint_with_record(
                            net, out / "best_ema.pt", meta_ema, tracker, polarity=args.polarity,
                            step=cur_step, min_steps_for_health_gate=args.min_steps_for_health_gate, is_ema=True,
                        )
                    save_checkpoint_with_record(
                        net, out / "last_ema.pt", meta_ema, tracker, polarity=args.polarity,
                        step=cur_step, min_steps_for_health_gate=args.min_steps_for_health_gate, is_ema=True,
                    )
                    top_k_mgr.record(
                        net,
                        cur_step,
                        ema_sel,
                        {**meta_ema, "step": cur_step, "ema": True, "module_movement": tracker.movement(net)},
                    )
                finally:
                    ema.restore(net, backup)
                net.dropout_v3(True)

                meta_s = {"val": vres_live, "config": cfg_doc}
                live_sel = float(vres_live["selection_score"])
                if live_sel > best_val:
                    best_val = live_sel
                    best_step = cur_step
                    save_checkpoint_with_record(
                        net, out / "best.pt", meta_s, tracker, polarity=args.polarity,
                        step=cur_step, min_steps_for_health_gate=args.min_steps_for_health_gate, is_ema=False,
                    )
                V3.log(
                    f"step {cur_step} val: live sel={live_sel:.4f} (mrr25={vres_live['val_hard_mrr25']}, cos={vres_live['cos_term_mol']:.4f}, exp_h={vres_live['exp_h']:.2f}) | "
                    f"ema sel={ema_sel:.4f} (mrr25={vres_ema['val_hard_mrr25']}, cos={vres_ema['cos_term_mol']:.4f}, exp_h={vres_ema['exp_h']:.2f})"
                )
                write_log({
                    "step": cur_step,
                    "seconds": round(time.time() - t0, 1),
                    "val_live": vres_live,
                    "val_ema": vres_ema,
                    "best_step": best_step,
                    "best_ema_step": best_ema_step,
                })

            if is_eval_step or is_stop_step:
                if meta_s is None:
                    meta_s = {"config": cfg_doc}
                save_checkpoint_with_record(
                    net, out / "last.pt", meta_s, tracker, polarity=args.polarity,
                    step=cur_step, min_steps_for_health_gate=args.min_steps_for_health_gate, is_ema=False,
                )
                state_tmp = out / "train_state.pt.tmp"
                state_payload = {
                    "step": cur_step,
                    "best_val": best_val,
                    "best_ema_val": best_ema_val,
                    "best_step": best_step,
                    "best_ema_step": best_ema_step,
                    "top_k_manager": top_k_mgr.state_dict(),
                    "model_path": str(out / "last.pt"),
                    "anchor_path": str(anchor_ckpt_path),
                    "optimizer_state": opt.state_dict(),
                    "ema_state": ema.state_dict(),
                    "tracker_state": tracker.state_dict(),
                    "torch_rng_state": torch.get_rng_state(),
                }
                if is_cuda:
                    state_payload["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
                torch.save(state_payload, state_tmp)
                state_tmp.rename(out / "train_state.pt")

            if is_stop_step:
                break

        # Post-training AGENTS.md Gate #1 health audit (flag step-0 revert or <1% movement!)
        last_rec = json.loads((out / "last.record.json").read_text()) if (out / "last.record.json").exists() else {}
        best_ema_rec = json.loads((out / "best_ema.record.json").read_text()) if (out / "best_ema.record.json").exists() else {}
        best_ema_hg = best_ema_rec.get("health_gate", {})
        last_hg = last_rec.get("health_gate", {})
        run_checked = cur_step >= int(args.min_steps_for_health_gate)
        run_passed = bool(
            best_ema_step > 0
            and best_ema_hg.get("health_gate_passed", False)
            and last_hg.get("health_gate_passed", False)
        )
        health_summary = {
            "polarity": args.polarity,
            "final_step": int(cur_step),
            "best_step": int(best_step),
            "best_ema_step": int(best_ema_step),
            "health_gate_enforced": bool(run_checked),
            "health_gate_passed": bool(run_passed),
            "best_ema_health_gate": best_ema_hg,
            "last_health_gate": last_hg,
        }
        V3.write_json(health_summary, out / "health_summary.json")
        if run_checked and not run_passed:
            V3.log(
                f"HEALTH_GATE_FAIL [{args.polarity}] step={cur_step} best_ema_step={best_ema_step} "
                f"best_ema_stalled={best_ema_hg.get('stalled_core_modules')} "
                f"last_stalled={last_hg.get('stalled_core_modules')}"
            )


if __name__ == "__main__":
    main()
