"""Stage 3 Contrastive Hard-Isomer Fine-Tuning GPU trainer for timsTOF TrainableGLACIER.

Starts from converged Stage 2 `s2_arm3/best.pt`:
- Freezes the fragment stage (`root_module`, `formula_mapper`, `fragment_decoder`, `fragment_encoder`,
  `frag_card_mapper`) so Stage 2's improved C,H,O & glycoside fragment proposals are preserved with zero
  fragment-recall collapse and ~40% lower VRAM.
- Trains the full intensity stage (`inten_root_module`, `token_mapper`, `inten_decoder`, `inten_encoder`,
  `inten_group_embed`, `output_map`, `output_map_ext`, `output_ext_gate`) with a joint objective over
  same-formula constitutional isomer groups `(positive c+, K hard+diverse rivals c_1-, ..., c_K-)`:
    L_total = lambda_rank * InfoNCE(s_0..K / tau)
            + lambda_recon * (1 - s_0)
            + lambda_anchor * RelMSE(y_s3(c+), y_s2(c+))
            + lambda_anchor_rival * RelMSE(y_s3(c-), y_s2(c-))
  where `s_k` is the exact differentiable fragment-region (`<= precursor - 1.5 Da`) matched-peak sqrt-cosine
  and `y_s2` is the frozen `s2_arm3` intensity anchor evaluated on the exact same fragment proposals.
- Includes `--energy-dropout-35` (default `0.15`): on 15% of training groups, queries the simulator at
  fixed `35.0 eV` (matching the unrecorded-energy Group B / Kaggle `MH_35eV` distribution) while keeping
  85% at true recorded collision energies so both `own_energy` and `fixed_35eV` separation improve.
- Model selection strictly on `split == "val"` (`val_rivals.parquet`, zero Gate / CASMI overlap): tracks
  full-val closeness (`cos_term`, `cos_full`, `cho_cos_term`), peak sparsity (`exp(H)`), AND real-time
  hard same-formula isomer MRR@25 & pairwise win rate under both `own_energy` and `fixed_35eV`.

Usage:
  .venv/bin/python -I pipeline/results/glacier_stage3/scripts/stage3_train.py \
      --name s3_arm3 --init /path/to/s2_arm3/best.pt --table /path/to/table \
      --rivals /path/to/rivals --steps 15000 --device cuda
"""
from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts"))

import common as C  # noqa: E402
import stage2_train as S2  # noqa: E402
import train as S1  # noqa: E402
from pipeline.glacier import merge_rows, strongest  # noqa: E402
from pipeline.glacier.timstof import (  # noqa: E402
    GATE_PARAM_NAMES,
    TrainableGLACIER,
    features_of,
    merged,
    prepare,
    to_device,
)
from pipeline.paths import OUT, lock  # noqa: E402

STAGE3_BUILD = OUT / "glacier_stage3"
NUM_BINS = C.GLACIER_NUM_BINS
UPPER = C.GLACIER_UPPER_LIMIT
SCALE = C.GLACIER_SCALE
TERM_MAX_PEAKS = C.TERM_MEASURED_TOP  # 60

VALID_ENERGY_DROPOUT_MODES: tuple[str, ...] = ("off", "unknown_token", "merged", "legacy_35")
CANONICAL_ENERGY_BINS: tuple[int, ...] = (20, 35, 40, 60, 80)

# Heavy-atom buckets for grouped contrastive microbatches: (max_atoms_inclusive, group_divisor)
GROUP_SIZE_BUCKETS: tuple[tuple[int, int], ...] = (
    (30, 1),
    (45, 1),
    (60, 2),
    (75, 4),
    (100, 4),
)


# ------------------------------------------------------------------------------------------------ losses


def fragment_cosine_sim(
    masses: torch.Tensor,
    inten: torch.Tensor,
    valid_pos: torch.Tensor,
    cut_bin: torch.Tensor,
    tgt_bin: torch.Tensor,
    tgt_w: torch.Tensor,
) -> torch.Tensor:
    """Exact differentiable fragment-region (`<= precursor - 1.5 Da`) smooth matched-peak sqrt-cosine in [0, 1]."""
    return 1.0 - S1.spectrum_loss(masses, inten, valid_pos, cut_bin, tgt_bin, tgt_w)


def contrastive_group_loss(
    scores: torch.Tensor,
    group_offsets: torch.Tensor | list[int],
    tau: float = 0.12,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Ragged-safe InfoNCE loss over variable-size constitutional-isomer groups `(pos, r_1, ..., r_m)`.

    Within each group `[a, b)`, index `a` is the positive `c+` and `a+1 .. b-1` are same-formula rivals.
    Returns `(mean_loss, diagnostics_dict)`.
    """
    offs = group_offsets.tolist() if isinstance(group_offsets, torch.Tensor) else list(group_offsets)
    n_groups = len(offs) - 1
    losses: list[torch.Tensor] = []
    pos_vals: list[float] = []
    riv_means: list[float] = []
    riv_maxs: list[float] = []
    riv_stds: list[float] = []
    p0_vals: list[float] = []
    wins: list[float] = []
    top1s: list[float] = []

    inv_tau = 1.0 / float(tau)
    for g in range(n_groups):
        a, b = int(offs[g]), int(offs[g + 1])
        if b - a < 2:
            continue
        grp_scores = scores[a:b]
        logits = grp_scores * inv_tau
        log_p = F.log_softmax(logits, dim=0)
        losses.append(-log_p[0])
        with torch.no_grad():
            s0 = float(grp_scores[0].item())
            sr = grp_scores[1:].detach()
            rm = float(sr.mean().item())
            rx = float(sr.max().item())
            rs = float(sr.std(unbiased=False).item()) if len(sr) > 1 else 0.0
            pos_vals.append(s0)
            riv_means.append(rm)
            riv_maxs.append(rx)
            riv_stds.append(rs)
            p0_vals.append(float(torch.exp(log_p[0]).item()))
            better = float((sr > s0).sum().item())
            tied = float((sr == s0).sum().item())
            worse = float((sr < s0).sum().item())
            wins.append((worse + 0.5 * tied) / max(1, len(sr)))
            top1s.append(1.0 if better == 0 and tied == 0 else (1.0 / (1.0 + tied) if better == 0 else 0.0))

    if not losses:
        z = scores.sum() * 0.0
        return z, {
            "n_groups": 0,
            "pos_cos": 0.0,
            "rival_mean_cos": 0.0,
            "rival_max_cos": 0.0,
            "rival_std": 0.0,
            "p0_mean": 0.0,
            "group_win": 0.0,
            "group_top1": 0.0,
        }

    mean_loss = torch.stack(losses).mean()
    return mean_loss, {
        "n_groups": len(losses),
        "pos_cos": float(np.mean(pos_vals)),
        "rival_mean_cos": float(np.mean(riv_means)),
        "rival_max_cos": float(np.mean(riv_maxs)),
        "rival_std": float(np.mean(riv_stds)),
        "p0_mean": float(np.mean(p0_vals)),
        "group_win": float(np.mean(wins)),
        "group_top1": float(np.mean(top1s)),
    }


def relative_intensity_anchor(
    inten_s3: torch.Tensor,
    inten_s2: torch.Tensor,
    valid_pos: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Element-aligned scale-invariant sqrt-cosine anchor + log-norm guard on ALL valid slots (incl. precursor), shape `[N]`.

    Uses `1 - cos(sqrt(y_s3), sqrt(y_s2)) + 0.1 * (log(sum(y_s3) + 1e-2) - log(sum(y_s2) + 1e-2))^2`:
      - Exact 0.0 when `inten_s3 == inten_s2` (by Cauchy-Schwarz with matching `1e-12` numerator/denominator stabilization)
      - Smooth & bounded even on small molecules with low total intensity
      - Strongly penalizes peak spraying, total spectrum collapse (`-> 0`), and precursor-peak drift
    """
    mask = valid_pos.float()
    y3 = inten_s3.float().clamp(min=0.0) * mask
    y2 = inten_s2.float().clamp(min=0.0) * mask
    rt_eps = eps ** 0.5
    s3 = (torch.sqrt(y3 + eps) - rt_eps) * mask
    s2 = (torch.sqrt(y2 + eps) - rt_eps) * mask
    dot = (s3 * s2).sum(dim=1)
    n3 = torch.sqrt((s3 * s3).sum(dim=1) + 1e-12)
    n2 = torch.sqrt((s2 * s2).sum(dim=1) + 1e-12)
    cos = (dot + 1e-12) / (n3 * n2)
    cos_dist = (1.0 - cos).clamp(min=0.0)
    log_norm_diff = torch.log(y3.sum(dim=1) + 1e-2) - torch.log(y2.sum(dim=1) + 1e-2)
    return cos_dist + 0.1 * (log_norm_diff ** 2)


def spectrum_sparsity(mz: np.ndarray, it: np.ndarray) -> tuple[float, float, float]:
    """Return `(peaks_ge_1pct, peaks_ge_5pct, exp_H)` matching Gate §3.3."""
    a = np.asarray(it, dtype=np.float64)
    a = a[np.isfinite(a) & (a > 0)]
    if len(a) == 0:
        return 0.0, 0.0, 0.0
    mx = float(a.max())
    p1 = float((a >= 0.01 * mx).sum())
    p5 = float((a >= 0.05 * mx).sum())
    p = a / float(a.sum())
    eh = float(np.exp(-np.sum(p * np.log(np.clip(p, 1e-30, None)))))
    return p1, p5, eh


def resolve_query_energy(
    raw_energy: float,
    mode: str,
    drop_prob: float,
    rng: np.random.Generator,
    is_merged_spectrum: bool = False,
) -> tuple[float, bool]:
    """Resolve training collision energy under `--energy-dropout-mode`.

    - `"off"` (v2 default): always uses true `raw_energy` (never scores 35 eV against mismatched 10-80 eV targets).
    - `"unknown_token"`: drops a fraction `drop_prob` (and any already-merged/NaN spectrum) to `NaN` so GLACIER uses
      its dedicated `collision_embed_merged` unknown/merged token.
    - `"merged"`: uses `NaN` (merged token) ONLY for genuinely stepped/merged spectra (`is_merged_spectrum` or non-finite).
    - `"legacy_35"`: legacy reproduction — replaces `drop_prob` of spectra with fixed `35.0 eV`.
    """
    if mode not in VALID_ENERGY_DROPOUT_MODES:
        raise ValueError(f"unknown energy_dropout_mode {mode!r}; expected one of {VALID_ENERGY_DROPOUT_MODES}")
    dp = float(drop_prob)
    if not math.isfinite(dp) or not (0.0 <= dp <= 1.0):
        raise ValueError(f"drop_prob must be in [0, 1], got {drop_prob}")
    raw = float(raw_energy)
    if mode == "off":
        return raw, False
    if mode == "merged":
        if is_merged_spectrum or not math.isfinite(raw):
            return float("nan"), True
        return raw, False
    if mode == "unknown_token":
        if is_merged_spectrum or not math.isfinite(raw):
            return float("nan"), True
        if dp > 0.0 and float(rng.random()) < dp:
            return float("nan"), True
        return raw, False
    # mode == "legacy_35"
    if dp > 0.0 and float(rng.random()) < dp:
        return 35.0, True
    return raw, False


def canonical_energy_bin(energy: float, bins: tuple[int, ...] = CANONICAL_ENERGY_BINS) -> str:
    """Map a collision energy in eV to its nearest canonical diagnostic bin (`20/35/40/60/80 eV`, or `'merged'` for NaN)."""
    e = float(energy)
    if not math.isfinite(e):
        return "merged"
    best = min(bins, key=lambda c: (abs(e - float(c)), c))
    return f"{int(best)}eV"


def batch_exp_entropy(inten: torch.Tensor, valid_pos: torch.Tensor) -> torch.Tensor:
    """Fast differentiable-free per-row effective peak count `exp(H)` over valid predicted intensity slots."""
    raw = inten.detach().float()
    safe = torch.where(torch.isfinite(raw), raw.clamp(min=0.0), torch.zeros_like(raw))
    y = torch.where(valid_pos.bool(), safe, torch.zeros_like(safe))
    tot = y.sum(dim=1)
    denom = torch.where(tot > 0, tot, torch.ones_like(tot)).unsqueeze(1)
    p = y / denom
    # 0 * log(0) = 0
    neg_plogp = torch.where(p > 0, -p * torch.log(p.clamp(min=1e-30)), torch.zeros_like(p))
    eh = torch.exp(neg_plogp.sum(dim=1))
    return torch.where(tot > 0, eh, torch.zeros_like(eh))


def accumulate_exp_entropy_by_energy(
    acc_sum: dict[str, float],
    acc_cnt: dict[str, int],
    inten: torch.Tensor,
    valid_pos: torch.Tensor,
    energies: torch.Tensor | np.ndarray | list[float],
    bins: tuple[int, ...] = CANONICAL_ENERGY_BINS,
) -> None:
    """Accumulate per-energy-bin effective peak count `exp(H)` over a batch."""
    ehs = batch_exp_entropy(inten, valid_pos).detach().cpu().tolist()
    e_list = energies.detach().cpu().tolist() if isinstance(energies, torch.Tensor) else [float(x) for x in energies]
    for eh, ev in zip(ehs, e_list):
        key = canonical_energy_bin(ev, bins=bins)
        acc_sum[key] = acc_sum.get(key, 0.0) + float(eh)
        acc_cnt[key] = acc_cnt.get(key, 0) + 1


def finalize_exp_entropy_by_energy(
    acc_sum: dict[str, float],
    acc_cnt: dict[str, int],
    bins: tuple[int, ...] = CANONICAL_ENERGY_BINS,
) -> dict[str, float | None]:
    """Return ordered per-energy mean `exp(H)` dict for `20/35/40/60/80 eV` (plus `'merged'` if observed)."""
    out: dict[str, float | None] = {}
    for c in bins:
        k = f"{int(c)}eV"
        n = acc_cnt.get(k, 0)
        out[k] = round(acc_sum[k] / float(n), 3) if n > 0 else None
    if acc_cnt.get("merged", 0) > 0:
        out["merged"] = round(acc_sum["merged"] / float(acc_cnt["merged"]), 3)
    return out


def _grad_l2_norm(grads) -> float:
    sq = 0.0
    for g in grads:
        if g is not None:
            sq += float(g.detach().float().pow(2).sum().item())
    return math.sqrt(sq)


def compute_component_grad_norms(
    rank_term: torch.Tensor | None,
    recon_term: torch.Tensor | None,
    anchor_term: torch.Tensor | None,
    params: list[torch.nn.Parameter],
) -> dict[str, float]:
    """Compute exact pre-clip L2 gradient norms for `rank`, `recon`, and `anchor` loss terms without mutating `.grad`."""
    active = [p for p in params if p.requires_grad]

    def _norm(term: torch.Tensor | None) -> float:
        if term is None or not term.requires_grad or not active:
            return 0.0
        gs = torch.autograd.grad(term, active, retain_graph=True, allow_unused=True)
        return _grad_l2_norm(gs)

    return {
        "grad_norm_rank": _norm(rank_term),
        "grad_norm_recon": _norm(recon_term),
        "grad_norm_anchor": _norm(anchor_term),
    }


def module_grad_norms(net: TrainableGLACIER) -> dict[str, float]:
    """Compute pre-clip L2 gradient norms per trainable module group (`inten_root_module`, `inten_decoder`, `gate`)."""
    sq = {"inten_root_module": 0.0, "inten_decoder": 0.0, "gate": 0.0}
    dec_tops = {
        "inten_decoder",
        "inten_encoder",
        "inten_group_embed",
        "token_mapper",
        "output_map",
        "output_map_ext",
        "output_map_cl",
        "adduct_ion_head",
    }
    for name, p in net.named_parameters():
        if p.grad is None:
            continue
        val = float(p.grad.detach().float().pow(2).sum().item())
        top = name.split(".")[0]
        if name in GATE_PARAM_NAMES:
            sq["gate"] += val
        elif top == "inten_root_module":
            sq["inten_root_module"] += val
        elif top in dec_tops:
            sq["inten_decoder"] += val
    return {k: math.sqrt(v) for k, v in sq.items()}


def compute_stage3_anchor(
    net: TrainableGLACIER,
    anchor: TrainableGLACIER | None,
    batch: dict,
    prop: dict,
    pos_idx: torch.Tensor,
    inten_train: torch.Tensor,
    valid_pos_train: torch.Tensor,
    anchor_eval_mode: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(anc_pos, anc_neg)` relative intensity anchor against frozen Stage 2 anchor.

    When `anchor_eval_mode=True`, evaluates student `net.spectrum_rows` with dropout disabled (matching the eval-mode
    frozen anchor) while retaining gradients, so step-0 anchor loss is identically `0.0` even when dropout is active
    on the contrastive/reconstruction pass.
    """
    if anchor is None:
        z = inten_train.sum() * 0.0
        return z, z
    with torch.no_grad():
        _, inten_s2, _, _ = anchor.spectrum_rows(batch, prop=prop)
    if anchor_eval_mode:
        prev_modes = [(m, m.training) for m in net.modules()]
        try:
            net.dropout(False)
            _, inten_stu, valid_stu, _ = net.spectrum_rows(batch, prop=prop)
        finally:
            for m, was in prev_modes:
                m.train(was)
    else:
        inten_stu, valid_stu = inten_train, valid_pos_train
    anc_all = relative_intensity_anchor(inten_stu, inten_s2, valid_stu)
    pos_mask = torch.zeros(len(anc_all), dtype=torch.bool, device=anc_all.device)
    pos_mask[pos_idx] = True
    anc_pos = anc_all[pos_mask].mean()
    anc_neg = anc_all[~pos_mask].mean() if (~pos_mask).any() else anc_pos * 0.0
    return anc_pos, anc_neg


def compute_selection_score(
    own_mrr: float,
    cho_mrr: float,
    f35_mrr: float,
    weights: tuple[float, float, float] = (0.55, 0.15, 0.30),
) -> float:
    """Rebalanced composite Stage 3 selection score `(w_own, w_cho, w_f35)` so small C,H,O subsets cannot dominate."""
    ws = tuple(float(w) for w in weights)
    if len(ws) != 3 or any((not math.isfinite(w)) or w < 0.0 for w in ws) or sum(ws) <= 0.0:
        raise ValueError(f"selection weights must be 3 finite non-negative numbers with positive sum, got {weights}")
    vals = (float(own_mrr), float(cho_mrr), float(f35_mrr))
    if all(np.isfinite(v) for v in vals):
        tot = sum(ws)
        return float(sum(w * v for w, v in zip(ws, vals)) / tot)
    return float(own_mrr) if np.isfinite(own_mrr) else -1e9


# ------------------------------------------------------------------------------------------------ compact rival store


class CompactRivalStore:
    """Flat contiguous numpy rival lookup keyed by integer molecule ID (zero Python object COW bloat across forks)."""

    def __init__(
        self,
        mol_to_pos: np.ndarray,
        offsets: np.ndarray,
        rival_ids: np.ndarray,
        is_hard: np.ndarray,
        smiles_bytes: np.ndarray,
        smiles_off: np.ndarray,
    ):
        self.mol_to_pos = mol_to_pos
        self.offsets = offsets
        self.rival_ids = rival_ids
        self.is_hard = is_hard
        self.smiles_bytes = smiles_bytes
        self.smiles_off = smiles_off

    def get_smiles(self, rid: int) -> str:
        s0, s1 = int(self.smiles_off[rid]), int(self.smiles_off[rid + 1])
        return self.smiles_bytes[s0:s1].tobytes().decode("ascii")

    def count(self, mol_id: int) -> int:
        if mol_id < 0 or mol_id >= len(self.mol_to_pos):
            return 0
        p = int(self.mol_to_pos[mol_id])
        if p < 0:
            return 0
        return int(self.offsets[p + 1] - self.offsets[p])

    def sample_rivals(self, mol_id: int, k: int, n_hard_target: int, rng: np.random.Generator) -> list[str]:
        """Draw up to `k` rivals for `mol_id` (preferring `n_hard_target` hard + remainder diverse, backfilling)."""
        if mol_id < 0 or mol_id >= len(self.mol_to_pos):
            return []
        p = int(self.mol_to_pos[mol_id])
        if p < 0:
            return []
        a, b = int(self.offsets[p]), int(self.offsets[p + 1])
        if b <= a:
            return []
        rids = self.rival_ids[a:b]
        hard_m = self.is_hard[a:b]
        if len(rids) <= k:
            return [self.get_smiles(int(rid)) for rid in rids]

        hard_rids = rids[hard_m]
        div_rids = rids[~hard_m]
        take_h = min(n_hard_target, len(hard_rids))
        take_d = min(k - take_h, len(div_rids))
        # Backfill if diverse pool was smaller than k - take_h
        if take_h + take_d < k:
            take_h = min(len(hard_rids), k - take_d)

        chosen: list[int] = []
        if take_h > 0:
            sel_h = rng.choice(len(hard_rids), size=take_h, replace=False) if take_h < len(hard_rids) else np.arange(len(hard_rids))
            chosen.extend(int(hard_rids[int(i)]) for i in sel_h)
        if take_d > 0:
            sel_d = rng.choice(len(div_rids), size=take_d, replace=False) if take_d < len(div_rids) else np.arange(len(div_rids))
            chosen.extend(int(div_rids[int(i)]) for i in sel_d)
        return [self.get_smiles(rid) for rid in chosen]


def load_rival_stores(rivals_dir: Path, df: pd.DataFrame) -> tuple[CompactRivalStore, np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Load `rival_pool.parquet`, `train_rivals.parquet`, `val_rivals.parquet` into fork-safe numpy arrays."""
    pool_tbl = pq.read_table(rivals_dir / "rival_pool.parquet", columns=["rival_id", "glacier_smiles", "heavy_atoms"])
    # Extract flat UTF-8/ASCII buffer directly from PyArrow StringArray (zero 2.85M Python str object bloat!)
    smi_arr = pool_tbl["glacier_smiles"].combine_chunks()
    bufs = smi_arr.buffers()
    off_dtype = np.int32 if pa.types.is_string(smi_arr.type) else np.int64
    smiles_off = np.frombuffer(bufs[1], dtype=off_dtype).astype(np.int64)
    smiles_bytes = np.frombuffer(bufs[2], dtype=np.uint8).copy()
    pool_df = pool_tbl.to_pandas()
    if len(pool_df) and not np.array_equal(pool_df["rival_id"].to_numpy(), np.arange(len(pool_df))):
        raise RuntimeError("rival_pool.parquet rival_id is not 0..N-1")

    tr_df = pd.read_parquet(rivals_dir / "train_rivals.parquet", columns=["molecule_key", "rival_id", "is_hard"])
    va_df = pd.read_parquet(rivals_dir / "val_rivals.parquet", columns=["molecule_key", "rival_id", "rank", "tanimoto"])

    uniq_mkeys, mol_id_arr = np.unique(df["molecule_key"].astype(str).to_numpy(), return_inverse=True)
    mk_to_id = {str(mk): i for i, mk in enumerate(uniq_mkeys)}
    n_mols = len(uniq_mkeys)

    # Sort train rivals by molecule_id for contiguous flat slice packing
    tr_mids = tr_df["molecule_key"].astype(str).map(mk_to_id)
    ok = tr_mids.notna().to_numpy()
    tr_sub = tr_df.loc[ok].copy()
    tr_mid_np = tr_mids.loc[ok].to_numpy(dtype=np.int64)
    order = np.argsort(tr_mid_np, kind="stable")
    tr_mid_sorted = tr_mid_np[order]
    tr_rid_sorted = tr_sub["rival_id"].to_numpy(dtype=np.int32)[order]
    tr_hard_sorted = tr_sub["is_hard"].to_numpy(dtype=bool)[order]

    mol_to_pos = np.full(n_mols, -1, dtype=np.int32)
    if len(tr_mid_sorted):
        uniq_present, first_idx, counts = np.unique(tr_mid_sorted, return_index=True, return_counts=True)
        offsets = np.zeros(len(uniq_present) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(counts)
        mol_to_pos[uniq_present] = np.arange(len(uniq_present), dtype=np.int32)
    else:
        offsets = np.zeros(1, dtype=np.int64)

    train_store = CompactRivalStore(mol_to_pos, offsets, tr_rid_sorted, tr_hard_sorted, smiles_bytes, smiles_off)
    return train_store, mol_id_arr.astype(np.int32), va_df, pool_df


# ------------------------------------------------------------------------------------------------ dataset & plan


def group_bucket_of(heavy_atoms: np.ndarray) -> np.ndarray:
    b = np.full(len(heavy_atoms), len(GROUP_SIZE_BUCKETS) - 1, dtype=np.int32)
    for idx in range(len(GROUP_SIZE_BUCKETS) - 1, -1, -1):
        b[heavy_atoms <= GROUP_SIZE_BUCKETS[idx][0]] = idx
    return b


def build_group_batch_plan(
    row_indices: np.ndarray,
    heavy_atoms: np.ndarray,
    probs: np.ndarray,
    n_microbatches: int,
    base_groups: int,
    seed: int,
) -> list[np.ndarray]:
    """Sample training spectra according to `probs` and pack into heavy-atom size-bucketed microbatches."""
    rng = np.random.default_rng(seed)
    buckets = group_bucket_of(heavy_atoms)
    b_probs = np.array([probs[buckets == k].sum() for k in range(len(GROUP_SIZE_BUCKETS))], dtype=np.float64)
    eff_bg = sum(p * max(1, base_groups // div) for p, (_, div) in zip(b_probs, GROUP_SIZE_BUCKETS))
    n_draw = int(math.ceil(n_microbatches * max(eff_bg, 1.0) * 1.18)) + base_groups * len(GROUP_SIZE_BUCKETS)
    drawn = rng.choice(len(row_indices), size=n_draw, replace=True, p=probs)
    drawn_buckets = buckets[drawn]
    batches: list[np.ndarray] = []
    for k, (_, div) in enumerate(GROUP_SIZE_BUCKETS):
        bg = max(1, base_groups // div)
        idx_k = row_indices[drawn[drawn_buckets == k]]
        n_full = len(idx_k) // bg
        for j in range(n_full):
            batches.append(idx_k[j * bg : (j + 1) * bg])
    order = rng.permutation(len(batches))
    batches = [batches[int(i)] for i in order]
    if len(batches) < n_microbatches:
        extra = [
            row_indices[rng.choice(len(row_indices), size=min(base_groups, len(row_indices)), replace=True, p=probs)]
            for _ in range(n_microbatches - len(batches))
        ]
        batches.extend(extra)
    return batches[:n_microbatches]


class Stage3GroupDataset(torch.utils.data.Dataset):
    """Builds grouped contrastive microbatches `(pos + K same-formula rivals)` with exact `term_peaks` targets."""

    def __init__(
        self,
        table_dir: Path,
        batches: list[np.ndarray],
        smiles: np.ndarray,
        mol_ids: np.ndarray,
        instruments: np.ndarray,
        energies: np.ndarray,
        precursor_mz: np.ndarray,
        rival_store: CompactRivalStore,
        inten_instruments: tuple[str, ...],
        num_rivals: int = 7,
        hard_rivals: int = 4,
        energy_dropout_35: float = 0.15,
        energy_dropout_mode: str = "off",
        is_merged: np.ndarray | None = None,
        seed: int = 0,
        start_microbatch: int = 0,
        cache_max_mols: int = 8000,
    ):
        if energy_dropout_mode not in VALID_ENERGY_DROPOUT_MODES:
            raise ValueError(f"unknown energy_dropout_mode {energy_dropout_mode!r}; expected one of {VALID_ENERGY_DROPOUT_MODES}")
        self.table_dir = Path(table_dir)
        self.batches = batches
        self.smiles = smiles
        self.mol_ids = mol_ids
        self.instruments = instruments
        self.energies = energies
        self.precursor_mz = precursor_mz
        self.rival_store = rival_store
        self.inten_instruments = tuple(inten_instruments)
        self.num_rivals = int(num_rivals)
        self.hard_rivals = int(hard_rivals)
        self.energy_dropout_35 = float(energy_dropout_35)
        self.energy_dropout_mode = str(energy_dropout_mode)
        self.is_merged = is_merged
        self.seed = int(seed)
        self.start_microbatch = int(start_microbatch)
        self.cache_max_mols = int(cache_max_mols)
        self._mz = None
        self._it = None
        self._off = None
        self._cache: collections.OrderedDict[str, dict | None] | None = None

    def _init_worker(self):
        if self._mz is None:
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
        inst_list: list[str] = []
        group_ids: list[int] = []
        group_offsets: list[int] = [0]
        kept_rows: list[int] = []
        cuts: list[float] = []
        tgt_mzs: list[np.ndarray] = []
        tgt_ws: list[np.ndarray] = []
        is_drop35_flags: list[bool] = []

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
            rmz = np.asarray(self._mz[a:b], dtype=np.float64)
            rit = np.asarray(self._it[a:b], dtype=np.float64)
            tv = C.term_peaks(rmz, rit, pmz, "[M+H]+")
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

            is_m = bool(self.is_merged[r]) if self.is_merged is not None else False
            use_e, drop35 = resolve_query_energy(
                float(self.energies[r]),
                self.energy_dropout_mode,
                self.energy_dropout_35,
                rng,
                is_merged_spectrum=is_m,
            )
            use_inst = str(self.instruments[r])

            n_grp = 1 + len(riv_feats)
            feats.append(f_pos)
            feats.extend(riv_feats)
            en_list.extend([use_e] * n_grp)
            inst_list.extend([use_inst] * n_grp)
            group_ids.extend([g_idx] * n_grp)
            group_offsets.append(len(feats))
            kept_rows.append(r)
            cuts.append(cut)
            tgt_mzs.append(t_mz)
            tgt_ws.append(t_w)
            is_drop35_flags.append(drop35)
            g_idx += 1

        if g_idx == 0:
            return None

        n_tot = len(feats)
        batch = prepare(feats, en_list, ["[M+H]+"] * n_tot, inst_list, self.inten_instruments)
        tgt_bin = torch.zeros((g_idx, TERM_MAX_PEAKS), dtype=torch.long)
        tgt_w = torch.zeros((g_idx, TERM_MAX_PEAKS), dtype=torch.float32)
        for j, (mz, w) in enumerate(zip(tgt_mzs, tgt_ws)):
            k = min(len(mz), TERM_MAX_PEAKS)
            tgt_bin[j, :k] = torch.from_numpy(np.floor(mz[:k] * SCALE).astype(np.int64) + 1)
            tgt_w[j, :k] = torch.from_numpy(w[:k])
        cut_bin = torch.tensor([int(math.floor(c * SCALE)) + 1 for c in cuts], dtype=torch.long)
        return {
            "batch": batch,
            "rows": torch.tensor(kept_rows, dtype=torch.long),
            "group_ids": torch.tensor(group_ids, dtype=torch.long),
            "group_offsets": torch.tensor(group_offsets, dtype=torch.long),
            "tgt_bin": tgt_bin,
            "tgt_w": tgt_w,
            "cut_bin": cut_bin,
            "drop35": torch.tensor(is_drop35_flags, dtype=torch.bool),
        }


# ------------------------------------------------------------------------------------------------ validation


class SimpleTripleDataset(torch.utils.data.Dataset):
    """Size-sorted batched Graphormer featurizer for `(glacier_smiles, energy, instrument)` validation simulation."""

    def __init__(self, triples_df: pd.DataFrame, base_batch: int, inten_instruments: tuple[str, ...]):
        self.smiles = triples_df["glacier_smiles"].astype(str).to_numpy()
        self.energies = triples_df["energy"].to_numpy(dtype=np.float64)
        self.instruments = triples_df["instrument"].astype(str).to_numpy()
        self.heavy = triples_df["heavy_atoms"].to_numpy(dtype=np.int32)
        self.inten_instruments = tuple(inten_instruments)
        self.batches: list[np.ndarray] = []
        n = len(triples_df)
        i = 0
        while i < n:
            ha = int(self.heavy[i])
            bs = base_batch if ha <= 60 else max(4, base_batch // 2) if ha <= 75 else max(2, base_batch // 4)
            j = min(n, i + bs)
            while j > i + 1 and int(self.heavy[j - 1]) > 60 and ha <= 60:
                j -= 1
            self.batches.append(np.arange(i, j, dtype=np.int64))
            i = j
        self._cache: collections.OrderedDict[str, dict] | None = None

    def _feat(self, s: str) -> dict:
        if self._cache is None:
            torch.set_num_threads(1)
            self._cache = collections.OrderedDict()
        if s in self._cache:
            self._cache.move_to_end(s)
            return self._cache[s]
        f = features_of(s, compact_edge_input=True)
        self._cache[s] = f
        if len(self._cache) > 4000:
            self._cache.popitem(last=False)
        return f

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, idx: int):
        rows = self.batches[idx]
        feats = [self._feat(str(self.smiles[r])) for r in rows]
        en = [float(self.energies[r]) for r in rows]
        inst = [str(self.instruments[r]) for r in rows]
        batch = prepare(feats, en, ["[M+H]+"] * len(rows), inst, self.inten_instruments)
        return {"rows": rows, "batch": batch}


def build_val_rank_panel(
    df_all: pd.DataFrame,
    val_idx: np.ndarray,
    va_rivals_df: pd.DataFrame,
    pool_df: pd.DataFrame,
    val_rank_limit: int = 500,
    seed: int = 0,
) -> dict:
    """Build deterministic stratified validation ranking panel (100% of C,H,O + 100% of glycosides + stratified rest)."""
    vdf = df_all.iloc[val_idx].copy()
    vdf["row_idx"] = val_idx
    mols = vdf.groupby("molecule_key", as_index=False).agg(
        glacier_smiles=("glacier_smiles", "first"),
        heavy_atoms=("heavy_atoms", "first"),
        cho_only=("cho_only", "first"),
        is_glycoside=("is_glycoside", "first"),
        is_enveda180=("ingest_lib", lambda x: bool((x == "enveda-180").any())),
    )
    # Keep only molecules that have >= 1 hard rival in val_rivals.parquet
    has_riv = set(va_rivals_df["molecule_key"].astype(str).unique())
    mols = mols[mols["molecule_key"].astype(str).isin(has_riv)].reset_index(drop=True)

    if val_rank_limit > 0 and len(mols) > val_rank_limit:
        must = mols["cho_only"].to_numpy(dtype=bool) | mols["is_glycoside"].to_numpy(dtype=bool)
        must_df = mols[must]
        rest_df = mols[~must]
        rem = max(0, val_rank_limit - len(must_df))
        rng = np.random.default_rng(seed + 1337)
        if rem > 0 and len(rest_df) > rem:
            # Stratified 50/50 split between enveda-180 (timsTOF) and other libraries (Orbitrap/QTOF)
            r_env = rest_df[rest_df["is_enveda180"]]
            r_oth = rest_df[~rest_df["is_enveda180"]]
            n_oth = min(len(r_oth), rem // 2)
            n_env = min(len(r_env), rem - n_oth)
            n_oth = min(len(r_oth), rem - n_env)
            pick_parts = []
            if n_env > 0:
                pick_parts.append(r_env.iloc[np.sort(rng.choice(len(r_env), size=n_env, replace=False))])
            if n_oth > 0:
                pick_parts.append(r_oth.iloc[np.sort(rng.choice(len(r_oth), size=n_oth, replace=False))])
            panel_mols = pd.concat([must_df, *pick_parts], ignore_index=True)
        else:
            panel_mols = mols
    else:
        panel_mols = mols

    panel_keys = set(panel_mols["molecule_key"].astype(str))
    panel_spectra = vdf[vdf["molecule_key"].astype(str).isin(panel_keys)].reset_index(drop=True)

    # Map molecule_key -> list of rival glacier_smiles
    id_to_smi = dict(zip(pool_df["rival_id"].to_numpy(), pool_df["glacier_smiles"].astype(str).to_numpy()))
    id_to_ha = dict(zip(pool_df["rival_id"].to_numpy(), pool_df["heavy_atoms"].to_numpy()))
    vr_sub = va_rivals_df[va_rivals_df["molecule_key"].astype(str).isin(panel_keys)].sort_values(["molecule_key", "rank"])
    rivals_by_mk: dict[str, list[str]] = {}
    ha_by_smi: dict[str, int] = dict(zip(panel_mols["glacier_smiles"].astype(str), panel_mols["heavy_atoms"].astype(int)))
    for mk, rid in zip(vr_sub["molecule_key"].astype(str), vr_sub["rival_id"].to_numpy()):
        s = id_to_smi[int(rid)]
        rivals_by_mk.setdefault(mk, []).append(s)
        ha_by_smi.setdefault(s, int(id_to_ha[int(rid)]))

    # Deduplicate all (glacier_smiles, energy, instrument) triples for both own_energy AND fixed_35eV
    triples: set[tuple[str, float, str]] = set()
    for row in panel_spectra.itertuples(index=False):
        mk = str(row.molecule_key)
        ans_s = str(row.glacier_smiles)
        e_own = float(row.energy)
        inst = str(row.instrument_class)
        for s in (ans_s, *rivals_by_mk.get(mk, ())):
            triples.add((s, e_own, inst))
            triples.add((s, 35.0, inst))

    triples_df = pd.DataFrame(
        [(s, e, inst, ha_by_smi.get(s, 30)) for (s, e, inst) in sorted(triples)],
        columns=["glacier_smiles", "energy", "instrument", "heavy_atoms"],
    ).sort_values(["heavy_atoms", "glacier_smiles", "instrument", "energy"], kind="mergesort").reset_index(drop=True)

    return {
        "panel_mols": panel_mols,
        "panel_spectra": panel_spectra,
        "rivals_by_mk": rivals_by_mk,
        "triples_df": triples_df,
    }


@torch.no_grad()
def evaluate_validation_stage3(
    net: TrainableGLACIER,
    val_loader,
    rank_panel: dict,
    rank_loader,
    df_all: pd.DataFrame,
    peaks_mz: np.ndarray,
    peaks_it: np.ndarray,
    offsets: np.ndarray,
    device: str,
    selection_weights: tuple[float, float, float] = (0.55, 0.15, 0.30),
) -> dict:
    """Evaluate on `split == "val"`: full closeness + peak sparsity `exp(H)` + hard same-formula isomer ranking."""
    net.dropout(False)
    t0 = time.time()

    # ---- Part A: Full 4,095-molecule val closeness & peak sparsity ----
    row_records = []
    val_eh_sum: dict[str, float] = {}
    val_eh_cnt: dict[str, int] = {}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*nested tensors is in prototype.*")
        for item in val_loader:
            if item is None:
                continue
            batch = to_device(item["batch"], device)
            prop = net.proposals(batch)
            masses, inten, _, counts = net.spectrum_rows(batch, prop=prop)
            rows_cpu = item["rows"].tolist()
            counts_cpu = counts.detach().cpu().tolist()
            m_cpu = masses.detach().cpu()
            i_cpu = inten.detach().cpu()
            for j, r in enumerate(rows_cpu):
                smz, sit = merged(net, m_cpu[j], i_cpu[j], counts_cpu[j])
                smz_s, sit_s = strongest(smz, sit)
                p1, p5, eh = spectrum_sparsity(smz_s, sit_s)
                eb = canonical_energy_bin(float(df_all["energy"].iat[r]))
                val_eh_sum[eb] = val_eh_sum.get(eb, 0.0) + float(eh)
                val_eh_cnt[eb] = val_eh_cnt.get(eb, 0) + 1
                a, b = int(offsets[r]), int(offsets[r + 1])
                pmz = float(df_all["precursor_mz"].iat[r])
                rmz = np.asarray(peaks_mz[a:b], dtype=np.float64)
                rit = np.asarray(peaks_it[a:b], dtype=np.float64)
                fv = C.full_cleaned_peaks(rmz, rit, pmz)
                cos_full = C.cosine_against_sim(fv[0], fv[1], fv[2], smz_s, sit_s) if fv is not None else float("nan")
                tv = C.term_peaks(rmz, rit, pmz, "[M+H]+")
                cos_term = C.cosine_against_sim(tv[0], tv[1], tv[2], smz_s, sit_s) if tv is not None else float("nan")
                row_records.append((
                    str(df_all["molecule_key"].iat[r]),
                    str(df_all["ingest_lib"].iat[r]),
                    bool(df_all["cho_only"].iat[r]),
                    int(df_all["heavy_atoms"].iat[r]),
                    cos_full,
                    cos_term,
                    p1,
                    p5,
                    eh,
                ))

    vdf = pd.DataFrame(
        row_records,
        columns=["molecule_key", "ingest_lib", "cho_only", "heavy_atoms", "cos_full", "cos_term", "p1", "p5", "exp_h"],
    )
    mol_agg = vdf.groupby("molecule_key", as_index=False).agg(
        cos_full=("cos_full", "mean"),
        cos_term=("cos_term", "mean"),
        p1=("p1", "mean"),
        p5=("p5", "mean"),
        exp_h=("exp_h", "mean"),
        cho_only=("cho_only", "first"),
        heavy_atoms=("heavy_atoms", "first"),
        is_enveda180=("ingest_lib", lambda x: (x == "enveda-180").any()),
    )
    m_env = mol_agg["is_enveda180"]
    m_cho = mol_agg["cho_only"]
    m_chol = m_cho & (mol_agg["heavy_atoms"] > 30)
    m_oth = ~m_env

    # ---- Part B: Hard same-formula isomer ranking (`own_energy` & `fixed_35eV`) ----
    triples_df = rank_panel["triples_df"]
    sm_arr = triples_df["glacier_smiles"].to_numpy()
    en_arr = triples_df["energy"].to_numpy(dtype=np.float64)
    in_arr = triples_df["instrument"].to_numpy()
    upper, nbins = float(net.upper_limit), int(net.num_bins)
    per = net.shifts * net.output_size

    sim_map: dict[tuple[str, float, str], tuple[np.ndarray, np.ndarray]] = {}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*nested tensors is in prototype.*")
        for item in rank_loader:
            rows = item["rows"]
            batch = to_device(item["batch"], device)
            prop = net.proposals(batch)
            m_t, i_t, _, counts_t = net.spectrum_rows(batch, prop=prop)
            m_np = m_t.detach().cpu().numpy().astype(np.float64)
            i_np = i_t.detach().cpu().numpy().astype(np.float64)
            c_np = counts_t.detach().cpu().numpy()
            for j, r in enumerate(rows):
                k = int(c_np[j]) * per
                mz, it = merge_rows(m_np[j, :k], i_np[j, :k], upper, nbins)
                mz, it = strongest(mz, it)
                sim_map[(str(sm_arr[r]), float(en_arr[r]), str(in_arr[r]))] = (mz, it)

    # Score panel molecules across own_energy and fixed_35eV (averaging over a molecule's spectra first, matching Gate!)
    rivals_by_mk = rank_panel["rivals_by_mk"]
    panel_spectra = rank_panel["panel_spectra"]
    spec_by_mk: dict[str, list] = {}
    for row in panel_spectra.itertuples(index=False):
        spec_by_mk.setdefault(str(row.molecule_key), []).append(row)

    def _eval_mode(fixed35: bool) -> dict[str, float]:
        wins_all, mrrs_all = [], []
        wins_cho, mrrs_cho = [], []
        wins_gly, mrrs_gly = [], []
        ans_cos_l, riv_mean_l, riv_std_l, margin_l = [], [], [], []
        for pm in rank_panel["panel_mols"].itertuples(index=False):
            mk = str(pm.molecule_key)
            ans_s = str(pm.glacier_smiles)
            rivs = rivals_by_mk.get(mk, [])
            srows = spec_by_mk.get(mk, [])
            if not rivs or not srows:
                continue
            ans_scores = []
            riv_mat = []
            for sr in srows:
                r_idx = int(sr.row_idx)
                a, b = int(offsets[r_idx]), int(offsets[r_idx + 1])
                pmz = float(sr.precursor_mz)
                rmz = np.asarray(peaks_mz[a:b], dtype=np.float64)
                rit = np.asarray(peaks_it[a:b], dtype=np.float64)
                tv = C.term_peaks(rmz, rit, pmz, "[M+H]+")
                if tv is None:
                    continue
                cut, t_mz, t_w, _ = tv
                e_q = 35.0 if fixed35 else float(sr.energy)
                inst_q = str(sr.instrument_class)
                amz, ait = sim_map.get((ans_s, e_q, inst_q), (np.zeros(0), np.zeros(0)))
                ans_scores.append(C.cosine_against_sim(cut, t_mz, t_w, amz, ait))
                rc = []
                for rs in rivs:
                    rmz_s, rit_s = sim_map.get((rs, e_q, inst_q), (np.zeros(0), np.zeros(0)))
                    rc.append(C.cosine_against_sim(cut, t_mz, t_w, rmz_s, rit_s))
                riv_mat.append(rc)
            if not ans_scores:
                continue
            a_mean = float(np.mean(ans_scores))
            r_mean_vec = np.mean(np.asarray(riv_mat, dtype=np.float64), axis=0)
            w_val, mrr_val = C.separation_metrics(a_mean, r_mean_vec)
            wins_all.append(w_val)
            mrrs_all.append(mrr_val)
            ans_cos_l.append(a_mean)
            riv_mean_l.append(float(r_mean_vec.mean()))
            riv_std_l.append(float(r_mean_vec.std()))
            margin_l.append(a_mean - float(r_mean_vec.mean()))
            if bool(pm.cho_only):
                wins_cho.append(w_val)
                mrrs_cho.append(mrr_val)
            if bool(pm.is_glycoside):
                wins_gly.append(w_val)
                mrrs_gly.append(mrr_val)

        return {
            "n_panel": int(len(wins_all)),
            "hard_win": round(float(np.mean(wins_all)), 5) if wins_all else float("nan"),
            "hard_mrr25": round(float(np.mean(mrrs_all)), 5) if mrrs_all else float("nan"),
            "cho_hard_win": round(float(np.mean(wins_cho)), 5) if wins_cho else float("nan"),
            "cho_hard_mrr25": round(float(np.mean(mrrs_cho)), 5) if mrrs_cho else float("nan"),
            "glyc_hard_win": round(float(np.mean(wins_gly)), 5) if wins_gly else float("nan"),
            "glyc_hard_mrr25": round(float(np.mean(mrrs_gly)), 5) if mrrs_gly else float("nan"),
            "panel_ans_cos": round(float(np.mean(ans_cos_l)), 5) if ans_cos_l else float("nan"),
            "panel_rival_cos": round(float(np.mean(riv_mean_l)), 5) if riv_mean_l else float("nan"),
            "panel_rival_std": round(float(np.mean(riv_std_l)), 5) if riv_std_l else float("nan"),
            "panel_margin": round(float(np.mean(margin_l)), 5) if margin_l else float("nan"),
        }

    own_rk = _eval_mode(fixed35=False)
    f35_rk = _eval_mode(fixed35=True)
    net.dropout(True)

    # Rebalanced composite selection metric across own_energy, C,H,O, and fixed_35eV
    sel_score = compute_selection_score(
        own_rk["hard_mrr25"],
        own_rk["cho_hard_mrr25"],
        f35_rk["hard_mrr25"],
        weights=selection_weights,
    )

    return {
        "n_spectra": int(len(vdf)),
        "n_molecules": int(len(mol_agg)),
        "cos_term_mol": round(float(mol_agg["cos_term"].mean()), 6),
        "cos_full_mol": round(float(mol_agg["cos_full"].mean()), 6),
        "enveda180_cos_term": round(float(mol_agg.loc[m_env, "cos_term"].mean()), 6) if m_env.any() else None,
        "other_cos_term": round(float(mol_agg.loc[m_oth, "cos_term"].mean()), 6) if m_oth.any() else None,
        "cho_cos_term": round(float(mol_agg.loc[m_cho, "cos_term"].mean()), 6) if m_cho.any() else None,
        "cho_large_cos_term": round(float(mol_agg.loc[m_chol, "cos_term"].mean()), 6) if m_chol.any() else None,
        "peaks_ge1pct": round(float(mol_agg["p1"].mean()), 2),
        "peaks_ge5pct": round(float(mol_agg["p5"].mean()), 2),
        "exp_h": round(float(mol_agg["exp_h"].mean()), 2),
        "exp_h_by_energy": finalize_exp_entropy_by_energy(val_eh_sum, val_eh_cnt),
        "val_hard_mrr25": own_rk["hard_mrr25"],
        "val_hard_win": own_rk["hard_win"],
        "val_cho_hard_mrr25": own_rk["cho_hard_mrr25"],
        "val_cho_hard_win": own_rk["cho_hard_win"],
        "val_glyc_hard_mrr25": own_rk["glyc_hard_mrr25"],
        "val_fixed35_hard_mrr25": f35_rk["hard_mrr25"],
        "val_fixed35_hard_win": f35_rk["hard_win"],
        "val_cho_fixed35_hard_mrr25": f35_rk["cho_hard_mrr25"],
        "val_panel_ans_cos": own_rk["panel_ans_cos"],
        "val_panel_rival_cos": own_rk["panel_rival_cos"],
        "val_panel_rival_std": own_rk["panel_rival_std"],
        "val_panel_margin": own_rk["panel_margin"],
        "val_f35_margin": f35_rk["panel_margin"],
        "val_f35_rival_std": f35_rk["panel_rival_std"],
        "selection_score": round(float(sel_score), 6),
        "n_rank_panel": own_rk["n_panel"],
        "seconds": round(time.time() - t0, 1),
    }


def make_stage3_optimizer(
    net: TrainableGLACIER,
    inten_enc_lr: float,
    inten_dec_lr: float,
    gate_lr: float,
    weight_decay: float,
):
    """Build AdamW for intensity stage ONLY (fragment stage frozen with requires_grad=False)."""
    return S1.make_optimizer(net, lr=inten_dec_lr, encoder_lr=inten_enc_lr, gate_lr=gate_lr, weight_decay=weight_decay)


# ------------------------------------------------------------------------------------------------ main loop


STAGE3_DEFAULTS: dict[str, object] = {
    "tau": 0.12,
    "lambda_rank": 0.5,
    "lambda_recon": 1.0,
    "lambda_anchor": 0.5,
    "lambda_anchor_rival": 0.2,
    "energy_dropout_mode": "off",
    "energy_dropout_35": 0.15,
    "min_lr_ratio": 0.01,
    "scale_microbatch_loss": True,
    "anchor_eval_mode": False,
    "selection_smooth_window": 2,
    "selection_weights": [0.55, 0.15, 0.30],
}

STAGE3_PRESETS: dict[str, dict[str, object]] = {
    "legacy_v1": {
        "tau": 0.05,
        "lambda_rank": 1.0,
        "lambda_recon": 1.0,
        "lambda_anchor": 0.25,
        "lambda_anchor_rival": 0.10,
        "energy_dropout_mode": "legacy_35",
        "energy_dropout_35": 0.15,
        "min_lr_ratio": 0.1,
        "scale_microbatch_loss": False,
        "anchor_eval_mode": False,
        "selection_smooth_window": 1,
        "selection_weights": [0.35, 0.35, 0.30],
    },
    "v2_balanced": {
        "tau": 0.12,
        "lambda_rank": 0.5,
        "lambda_recon": 1.0,
        "lambda_anchor": 0.5,
        "lambda_anchor_rival": 0.2,
        "energy_dropout_mode": "off",
        "energy_dropout_35": 0.15,
        "min_lr_ratio": 0.01,
        "scale_microbatch_loss": True,
        "anchor_eval_mode": True,
        "selection_smooth_window": 2,
        "selection_weights": [0.55, 0.15, 0.30],
    },
}


def build_stage3_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--rivals", required=True)
    ap.add_argument("--out-root", default=str(STAGE3_BUILD))
    ap.add_argument("--init", required=True, help="converged Stage 2 s2_arm3/best.pt checkpoint")
    ap.add_argument("--anchor-ckpt", default=None, help="frozen anchor checkpoint (defaults to --init)")
    ap.add_argument("--resume", default=None, help="resume from a Stage 3 run directory containing train_state.pt")
    ap.add_argument("--steps", type=int, default=15000, help="total optimizer steps")
    ap.add_argument("--stop-step", type=int, default=0, help="optional early stop optimizer step (preserves LR schedule)")
    ap.add_argument("--batch-groups", type=int, default=8, help="groups per microbatch (small/medium mols)")
    ap.add_argument("--grad-accum", type=int, default=2, help="gradient accumulation microbatches per optimizer step")
    ap.add_argument("--num-rivals", type=int, default=7, help="hard+diverse rivals per positive in each group")
    ap.add_argument("--hard-rivals", type=int, default=4, help="target hard (high-Tanimoto) rivals per group")
    ap.add_argument("--preset", choices=("v2_balanced", "legacy_v1"), default=None, help="optional hyperparameter preset (overridden by any explicit CLI flag)")
    ap.add_argument("--tau", type=float, default=None, help="InfoNCE temperature (v2 default 0.12 to avoid 100%% clipping)")
    ap.add_argument("--lambda-rank", type=float, default=None)
    ap.add_argument("--lambda-recon", type=float, default=None)
    ap.add_argument("--lambda-anchor", type=float, default=None)
    ap.add_argument("--lambda-anchor-rival", type=float, default=None)
    ap.add_argument("--energy-dropout-mode", choices=VALID_ENERGY_DROPOUT_MODES, default=None, help="energy dropout mode ('off', 'unknown_token', 'merged', 'legacy_35')")
    ap.add_argument("--energy-dropout-35", type=float, default=None, help="dropout probability when --energy-dropout-mode is 'unknown_token' or 'legacy_35'")
    ap.add_argument("--anchor-eval-mode", action="store_true", default=None, help="evaluate student anchor pass in eval (no-dropout) mode so step-0 anchor is 0.0")
    ap.add_argument("--no-anchor-eval-mode", dest="anchor_eval_mode", action="store_false")
    ap.add_argument("--grad-clip", type=float, default=1.0, help="gradient clip max norm")
    ap.add_argument("--inten-enc-lr", type=float, default=5e-6)
    ap.add_argument("--inten-dec-lr", type=float, default=1.5e-5)
    ap.add_argument("--gate-lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--min-lr-ratio", type=float, default=None, help="cosine LR decay floor as fraction of base LR")
    ap.add_argument("--scale-microbatch-loss", action="store_true", default=None, help="scale microbatch loss by n_groups/(batch_groups*grad_accum)")
    ap.add_argument("--no-scale-microbatch-loss", dest="scale_microbatch_loss", action="store_false")
    ap.add_argument("--selection-smooth-window", type=int, default=None, help="rolling-mean eval window for checkpoint selection (1 = raw)")
    ap.add_argument("--keep-top-k", type=int, default=3, help="retain top-K validation checkpoints on disk (0 = disabled)")
    ap.add_argument("--selection-weights", nargs=3, type=float, default=None, metavar=("W_OWN", "W_CHO", "W_F35"))
    ap.add_argument("--timstof-share", type=float, default=0.35)
    ap.add_argument("--cho-weight", type=float, default=5.0)
    ap.add_argument("--large-weight", type=float, default=2.0)
    ap.add_argument("--np-weight", type=float, default=1.5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--val-limit", type=int, default=0, help="optional cap on full-val closeness rows (0 = all)")
    ap.add_argument("--val-rank-limit", type=int, default=500, help="stratified val ranking panel size (0 = all 4,095)")
    ap.add_argument("--val-batch", type=int, default=48)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    return ap


def parse_stage3_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse Stage 3 CLI arguments with strict precedence: explicit CLI flags > --preset > STAGE3_DEFAULTS."""
    ap = build_stage3_arg_parser()
    args = ap.parse_args(argv)
    preset_vals = STAGE3_PRESETS.get(args.preset, {}) if args.preset is not None else {}
    for key, base_val in STAGE3_DEFAULTS.items():
        if getattr(args, key) is None:
            val = preset_vals.get(key, base_val)
            setattr(args, key, list(val) if isinstance(val, list) else val)
    return args


def main() -> None:
    args = parse_stage3_args()

    warnings.filterwarnings("ignore", message=".*nested tensors is in prototype.*")
    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    if torch.cuda.is_available():
        # Enable TF32 during training (~1.8x faster fp32 matmuls); disabled during Gate eval for exact GPU-CPU parity
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    table_dir = Path(args.table)
    rivals_dir = Path(args.rivals)
    out = Path(args.out_root) / args.name
    out.mkdir(parents=True, exist_ok=True)

    with lock(out):
        # Verify zero-leakage record before launching training
        mine_rec_path = rivals_dir / "mine_record.json"
        if not mine_rec_path.exists():
            raise FileNotFoundError(f"Refusing to train without zero-leakage audit record: {mine_rec_path}")
        mrec = json.loads(mine_rec_path.read_text())
        audit = mrec.get("zero_leakage_audit", {})
        if not audit or any(v != 0 for v in audit.values()):
            raise RuntimeError(f"Refusing to train: mine_record.json audit failed: {audit}")
        C.log(f"Verified mine_record.json zero-leakage audit: {audit}")

        if not args.resume or not (out / "config.json").exists():
            C.write_json(vars(args), out / "config.json")
        df = pd.read_parquet(table_dir / "spectra.parquet")
        peaks_mz = np.load(table_dir / "peaks_mz.npy", mmap_mode="r")
        peaks_it = np.load(table_dir / "peaks_it.npy", mmap_mode="r")
        offsets = np.load(table_dir / "offsets.npy")

        C.log(f"Loading Stage 3 rival store from {rivals_dir}...")
        train_store, mol_ids, va_rivals_df, pool_df = load_rival_stores(rivals_dir, df)

        # Require >= 1 peak in fragment region (<= precursor - 1.5 Da) AND >= 1 mined same-formula rival for train
        has_frag_peaks = (df["n_peaks_frag"] > 0).to_numpy()
        has_train_rival = np.array([train_store.count(int(m)) >= 1 for m in mol_ids], dtype=bool)
        train_mask = (df["split"] == "train").to_numpy() & has_frag_peaks & has_train_rival
        val_mask = (df["split"] == "val").to_numpy() & has_frag_peaks
        train_idx = np.flatnonzero(train_mask)
        val_idx = np.flatnonzero(val_mask)
        if args.val_limit > 0 and len(val_idx) > args.val_limit:
            rng_v = np.random.default_rng(args.seed)
            val_idx = np.sort(rng_v.choice(val_idx, size=args.val_limit, replace=False))

        train_df = df.iloc[train_idx].reset_index(drop=True)
        probs = S2.compute_stage2_draw_weights(
            train_df, args.timstof_share, args.cho_weight, args.large_weight, args.np_weight
        )
        grad_accum = max(1, int(args.grad_accum))
        total_microbatches = int(args.steps) * grad_accum + 64
        train_batches = build_group_batch_plan(
            train_idx, train_df["heavy_atoms"].to_numpy(), probs, total_microbatches, args.batch_groups, args.seed
        )
        val_batches = S1.build_eval_batches(val_idx, df["heavy_atoms"].to_numpy()[val_idx], args.val_batch)
        rank_panel = build_val_rank_panel(df, val_idx, va_rivals_df, pool_df, val_rank_limit=args.val_rank_limit, seed=args.seed)
        # Release rival DataFrames before forking DataLoader workers (avoids unnecessary COW memory on low-RAM VMs)
        del pool_df, va_rivals_df
        gc.collect()

        bucket_weights = S1.effective_bucket_weights(
            train_batches, df["heavy_atoms"].to_numpy(), args.batch_groups, GROUP_SIZE_BUCKETS, scale_microbatch=args.scale_microbatch_loss
        )
        C.log(
            f"Stage 3 {args.name}: device={args.device}, train_rows={len(train_idx):,} ({train_df['molecule_key'].nunique():,} mols), "
            f"val_rows={len(val_idx):,} ({df.iloc[val_idx]['molecule_key'].nunique():,} mols), "
            f"val_rank_panel={len(rank_panel['panel_mols'])} mols ({len(rank_panel['triples_df']):,} unique triples), "
            f"enveda180_draw={probs[train_df['ingest_lib'] == 'enveda-180'].sum():.3f}, "
            f"cho_draw={probs[train_df['cho_only']].sum():.3f}, large_draw={probs[train_df['heavy_atoms'] > 30].sum():.3f}, "
            f"scale_mb={args.scale_microbatch_loss}, anchor_eval={args.anchor_eval_mode}, min_lr_ratio={args.min_lr_ratio}"
        )
        C.log(f"Effective size-bucket weights: {json.dumps(bucket_weights)}")

        # Load model and immutable frozen Stage 2 anchor
        start_step = 0
        best_sel_score = -1e9
        best_unconstrained = -1e9
        step0_cos_term = None
        step0_cos_full = None
        resume_state = None
        anchor_ckpt_path = args.anchor_ckpt or args.init

        if args.resume:
            rpath = Path(args.resume) / "train_state.pt" if Path(args.resume).is_dir() else Path(args.resume)
            resume_state = torch.load(rpath, map_location="cpu", weights_only=False)
            local_last = rpath.parent / "last.pt"
            load_model_path = local_last if local_last.exists() else Path(resume_state["model_path"])
            net = TrainableGLACIER.load(load_model_path, device=args.device)
            start_step = int(resume_state["step"])
            best_sel_score = float(resume_state["best_sel_score"])
            best_unconstrained = float(resume_state.get("best_unconstrained", -1e9))
            step0_cos_term = resume_state.get("step0_cos_term")
            step0_cos_full = resume_state.get("step0_cos_full")
            anchor_ckpt_path = args.anchor_ckpt or resume_state.get("anchor_path", args.init)
            if "torch_rng_state" in resume_state:
                torch.set_rng_state(resume_state["torch_rng_state"])
            if (
                "cuda_rng_state_all" in resume_state
                and args.device.startswith("cuda")
                and torch.cuda.is_available()
                and len(resume_state["cuda_rng_state_all"]) == torch.cuda.device_count()
            ):
                torch.cuda.set_rng_state_all(resume_state["cuda_rng_state_all"])
            C.log(f"Resumed {args.name} from step {start_step} ({load_model_path}, best_sel={best_sel_score:.6f}, anchor={anchor_ckpt_path})")
        else:
            net = TrainableGLACIER.load(args.init, device=args.device)

        anchor = None
        if args.lambda_anchor > 0.0 or args.lambda_anchor_rival > 0.0:
            anchor = TrainableGLACIER.load(anchor_ckpt_path, device=args.device)
            anchor.eval().requires_grad_(False)

        sm_arr = df["glacier_smiles"].to_numpy()
        inst_arr = df["instrument_class"].astype(str).to_numpy()
        en_arr = df["energy"].to_numpy(dtype=np.float64)
        pmz_arr = df["precursor_mz"].to_numpy(dtype=np.float64)
        cho_arr = df["cho_only"].to_numpy(dtype=bool)

        stop_target = args.stop_step if args.stop_step > 0 else args.steps
        start_mb = start_step * grad_accum
        stop_mb = stop_target * grad_accum
        remaining_batches = train_batches[start_mb : min(len(train_batches), stop_mb + 32)]

        # Low-RAM VM guard (e.g. 12.7 GiB Colab T4): clamp worker count and per-worker feature cache to prevent OOM
        n_workers = int(args.workers)
        cache_max_mols = 8000
        try:
            meminfo = Path("/proc/meminfo").read_text()
            for line in meminfo.splitlines():
                if line.startswith("MemTotal:"):
                    mem_gib = int(line.split()[1]) / (1024 * 1024)
                    if mem_gib < 24.0:
                        if n_workers > 2:
                            C.log(f"Low-RAM host ({mem_gib:.1f} GiB < 24 GiB): clamping workers {n_workers} -> 2, cache_max_mols -> 2000")
                            n_workers = 2
                        cache_max_mols = 2000
                    break
        except Exception:  # noqa: BLE001
            pass

        is_merged_arr = df["is_merged"].to_numpy(dtype=bool) if "is_merged" in df.columns else None
        train_ds = Stage3GroupDataset(
            table_dir,
            remaining_batches,
            sm_arr,
            mol_ids,
            inst_arr,
            en_arr,
            pmz_arr,
            train_store,
            net.inten_instruments,
            num_rivals=args.num_rivals,
            hard_rivals=args.hard_rivals,
            energy_dropout_35=args.energy_dropout_35,
            energy_dropout_mode=args.energy_dropout_mode,
            is_merged=is_merged_arr,
            seed=args.seed,
            start_microbatch=start_mb,
            cache_max_mols=cache_max_mols,
        )
        val_ds = S1.SpectrumBatchDataset(
            table_dir, val_batches, sm_arr, inst_arr, en_arr, pmz_arr,
            cut_precursor=True, inten_instruments=net.inten_instruments,
        )
        rank_ds = SimpleTripleDataset(rank_panel["triples_df"], args.val_batch, net.inten_instruments)

        pin_mem = args.device.startswith("cuda") and torch.cuda.is_available()
        train_loader = torch.utils.data.DataLoader(
            train_ds, batch_size=None, shuffle=False, num_workers=n_workers,
            prefetch_factor=4 if n_workers else None, persistent_workers=bool(n_workers),
            pin_memory=pin_mem,
        )
        val_loader = torch.utils.data.DataLoader(
            val_ds, batch_size=None, shuffle=False, num_workers=n_workers,
            prefetch_factor=2 if n_workers else None, persistent_workers=False,
            pin_memory=pin_mem,
        )
        rank_loader = torch.utils.data.DataLoader(
            rank_ds, batch_size=None, shuffle=False, num_workers=n_workers,
            prefetch_factor=2 if n_workers else None, persistent_workers=False,
            pin_memory=pin_mem,
        )

        opt, params = make_stage3_optimizer(
            net,
            inten_enc_lr=args.inten_enc_lr,
            inten_dec_lr=args.inten_dec_lr,
            gate_lr=args.gate_lr,
            weight_decay=args.weight_decay,
        )
        base_lrs = [g["lr"] for g in opt.param_groups]
        if resume_state is not None:
            opt.load_state_dict(resume_state["optimizer_state"])
            for st in opt.state.values():
                for k, v in st.items():
                    if isinstance(v, torch.Tensor) and k != "step":
                        st[k] = v.to(args.device)

        sel_weights = tuple(float(w) for w in args.selection_weights)
        smoother = S1.SelectionSmoother.from_state_dict(
            resume_state.get("selection_smoother") if resume_state else None,
            default_window=args.selection_smooth_window,
        )
        top_k_mgr = S1.TopKCheckpointManager.from_state_dict(
            out,
            resume_state.get("top_k_manager") if resume_state else None,
            default_k=args.keep_top_k,
        )

        n_frozen = sum(p.numel() for p in net.parameters() if not p.requires_grad)
        C.log(
            f"Stage 3 trainable params (intensity stage only): {sum(p.numel() for p in params):,} "
            f"| frozen fragment params: {n_frozen:,} | K={args.num_rivals} (hard={args.hard_rivals}) "
            f"| tau={args.tau} | lambdas=(rank={args.lambda_rank}, recon={args.lambda_recon}, "
            f"anc={args.lambda_anchor}, anc_riv={args.lambda_anchor_rival}) | edrop={args.energy_dropout_mode}({args.energy_dropout_35}) "
            f"| sel_weights={sel_weights}"
        )
        net.dropout(True)
        log_path = out / "log.jsonl"
        t0 = time.time()

        def write_log(rec: dict) -> None:
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

        if start_step == 0:
            vres = evaluate_validation_stage3(
                net, val_loader, rank_panel, rank_loader, df, peaks_mz, peaks_it, offsets, args.device, selection_weights=sel_weights
            )
            best_sel_score = float(vres["selection_score"])
            best_unconstrained = best_sel_score
            step0_cos_term = float(vres["cos_term_mol"])
            step0_cos_full = float(vres["cos_full_mol"])
            C.log(f"step 0 val: {json.dumps(vres)}")
            write_log({"step": 0, "seconds": round(time.time() - t0, 1), "val": vres, "bucket_weights": bucket_weights})
            meta0 = {"step": 0, "val": vres, "config": vars(args)}
            net.save(out / "step_0.pt", meta0)
            net.save(out / "best.pt", meta0)
            net.save(out / "best_unconstrained.pt", meta0)

        is_cuda = args.device.startswith("cuda") and torch.cuda.is_available()
        if is_cuda:
            torch.cuda.reset_peak_memory_stats()

        # Accumulators for periodic train logging
        acc_rank = acc_recon = acc_ap = acc_an = acc_tot = 0.0
        acc_pos = acc_rm = acc_rx = acc_rstd = acc_p0 = acc_win = acc_top1 = acc_gn = 0.0
        acc_gn_rank = acc_gn_recon = acc_gn_anc = 0.0
        acc_mod_enc = acc_mod_dec = acc_mod_gate = 0.0
        acc_clipped = acc_comp_n = acc_mb = acc_opt_steps = 0
        exp_h_sum: dict[str, float] = {}
        exp_h_cnt: dict[str, int] = {}
        t_last = time.time()

        opt.zero_grad(set_to_none=True)
        mb_in_step = 0
        cur_step = start_step

        for item in train_loader:
            if item is None:
                continue
            batch = to_device(item["batch"], args.device)
            group_ids = item["group_ids"].to(args.device, non_blocking=True)
            group_offsets = item["group_offsets"]
            cut_bin = item["cut_bin"].to(args.device, non_blocking=True)[group_ids]
            tgt_bin = item["tgt_bin"].to(args.device, non_blocking=True)[group_ids]
            tgt_w = item["tgt_w"].to(args.device, non_blocking=True)[group_ids]

            # Frozen Stage 2 fragment proposals (no grad, identical fragments for s3 and anchor)
            prop = net.proposals(batch)
            masses, inten, valid_pos, _ = net.spectrum_rows(batch, prop=prop)
            scores = fragment_cosine_sim(masses, inten, valid_pos, cut_bin, tgt_bin, tgt_w)

            rank_loss, rdiag = contrastive_group_loss(scores, group_offsets, tau=args.tau)
            pos_idx = group_offsets[:-1].to(args.device, non_blocking=True)
            recon_loss = (1.0 - scores[pos_idx]).mean()
            anc_pos, anc_neg = compute_stage3_anchor(
                net,
                anchor,
                batch,
                prop,
                pos_idx,
                inten,
                valid_pos,
                anchor_eval_mode=args.anchor_eval_mode,
            )

            rank_term = args.lambda_rank * rank_loss
            recon_term = args.lambda_recon * recon_loss
            anchor_term = args.lambda_anchor * anc_pos + args.lambda_anchor_rival * anc_neg
            total_loss = rank_term + recon_term + anchor_term
            if not torch.isfinite(total_loss):
                raise RuntimeError(f"Non-finite loss at step {cur_step + 1}: {total_loss.item()}")

            # Group-count-proportional microbatch scaling so smaller heavy-atom buckets (div=2/4) do not up-weight individual groups
            mb_weight = S1.microbatch_loss_scale(
                int(rdiag["n_groups"]), args.batch_groups, grad_accum=grad_accum, enabled=args.scale_microbatch_loss
            )

            # Per-component pre-clip grad norms once per logging window (on the final microbatch before logging)
            will_step = (mb_in_step + 1) >= grad_accum
            next_step = cur_step + 1
            if will_step and (next_step % args.log_every == 0 or next_step == args.steps or next_step == stop_target):
                scale_full = S1.microbatch_loss_scale(
                    int(rdiag["n_groups"]), args.batch_groups, grad_accum=1, enabled=args.scale_microbatch_loss
                )
                comp_gn = compute_component_grad_norms(
                    rank_term * scale_full if args.lambda_rank != 0.0 else None,
                    recon_term * scale_full if args.lambda_recon != 0.0 else None,
                    anchor_term * scale_full if (anchor is not None and (args.lambda_anchor != 0.0 or args.lambda_anchor_rival != 0.0)) else None,
                    params,
                )
                acc_gn_rank += comp_gn["grad_norm_rank"]
                acc_gn_recon += comp_gn["grad_norm_recon"]
                acc_gn_anc += comp_gn["grad_norm_anchor"]
                acc_comp_n += 1

            (total_loss * mb_weight).backward()

            with torch.no_grad():
                accumulate_exp_entropy_by_energy(
                    exp_h_sum, exp_h_cnt, inten[pos_idx], valid_pos[pos_idx], batch["collision_engs"][pos_idx]
                )

            acc_rank += float(rank_loss.detach().item())
            acc_recon += float(recon_loss.detach().item())
            acc_ap += float(anc_pos.detach().item())
            acc_an += float(anc_neg.detach().item())
            acc_tot += float(total_loss.detach().item())
            acc_pos += rdiag["pos_cos"]
            acc_rm += rdiag["rival_mean_cos"]
            acc_rx += rdiag["rival_max_cos"]
            acc_rstd += rdiag["rival_std"]
            acc_p0 += rdiag["p0_mean"]
            acc_win += rdiag["group_win"]
            acc_top1 += rdiag["group_top1"]
            acc_mb += 1
            mb_in_step += 1

            if mb_in_step < grad_accum:
                continue

            cur_step += 1
            sc = S1.lr_scale(cur_step, args.warmup, args.steps, min_lr_ratio=args.min_lr_ratio)
            for g, b in zip(opt.param_groups, base_lrs):
                g["lr"] = b * sc

            mod_gn = module_grad_norms(net)
            acc_mod_enc += mod_gn["inten_root_module"]
            acc_mod_dec += mod_gn["inten_decoder"]
            acc_mod_gate += mod_gn["gate"]

            gn = float(torch.nn.utils.clip_grad_norm_(params, args.grad_clip).item())
            if gn > float(args.grad_clip):
                acc_clipped += 1
            opt.step()
            opt.zero_grad(set_to_none=True)
            net.clamp_gates_()
            mb_in_step = 0
            acc_gn += gn
            acc_opt_steps += 1

            if cur_step % args.log_every == 0 or cur_step == args.steps or cur_step == stop_target:
                el = time.time() - t_last
                denom_mb = max(1, acc_mb)
                denom_st = max(1, acc_opt_steps)
                denom_cp = max(1, acc_comp_n)
                gate_vals = net.ext_gate_values()
                peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if is_cuda else 0.0
                eh_by_e = finalize_exp_entropy_by_energy(exp_h_sum, exp_h_cnt)
                mod_dict = {
                    "inten_root_module": round(acc_mod_enc / denom_st, 4),
                    "inten_decoder": round(acc_mod_dec / denom_st, 4),
                    "gate": round(acc_mod_gate / denom_st, 4),
                }
                rec = {
                    "step": cur_step,
                    "seconds": round(time.time() - t0, 1),
                    "sec_per_step": round(el / denom_st, 4),
                    "lr_scale": round(sc, 6),
                    "loss": round(acc_tot / denom_mb, 5),
                    "rank_loss": round(acc_rank / denom_mb, 5),
                    "recon_loss": round(acc_recon / denom_mb, 5),
                    "anchor_pos": round(acc_ap / denom_mb, 5),
                    "anchor_neg": round(acc_an / denom_mb, 5),
                    "pos_cos": round(acc_pos / denom_mb, 4),
                    "rival_mean_cos": round(acc_rm / denom_mb, 4),
                    "rival_max_cos": round(acc_rx / denom_mb, 4),
                    "rival_std": round(acc_rstd / denom_mb, 4),
                    "p0_mean": round(acc_p0 / denom_mb, 4),
                    "group_win": round(acc_win / denom_mb, 4),
                    "group_top1": round(acc_top1 / denom_mb, 4),
                    "grad_norm": round(acc_gn / denom_st, 4),
                    "clip_rate": round(acc_clipped / float(denom_st), 4),
                    "grad_norm_rank": round(acc_gn_rank / denom_cp, 4),
                    "grad_norm_recon": round(acc_gn_recon / denom_cp, 4),
                    "grad_norm_anchor": round(acc_gn_anc / denom_cp, 4),
                    "grad_norm_inten_root_module": mod_dict["inten_root_module"],
                    "grad_norm_inten_decoder": mod_dict["inten_decoder"],
                    "grad_norm_gate": mod_dict["gate"],
                    "grad_norm_modules": mod_dict,
                    "exp_h_by_energy": eh_by_e,
                    "peak_vram_mb": peak_mb,
                    "ext_gate": gate_vals,
                }
                C.log(
                    f"step {cur_step}/{args.steps}: tot={rec['loss']:.4f} rank={rec['rank_loss']:.4f} "
                    f"rec={rec['recon_loss']:.4f} anc=({rec['anchor_pos']:.4f},{rec['anchor_neg']:.4f}) "
                    f"cos=({rec['pos_cos']:.3f} vs {rec['rival_mean_cos']:.3f}/{rec['rival_max_cos']:.3f} std={rec['rival_std']:.3f}) "
                    f"win={rec['group_win']:.3f} top1={rec['group_top1']:.3f} gn={rec['grad_norm']:.2f} "
                    f"(clip={rec['clip_rate']:.2f}, r/c/a={rec['grad_norm_rank']:.2f}/{rec['grad_norm_recon']:.2f}/{rec['grad_norm_anchor']:.2f}) "
                    f"{rec['sec_per_step']:.3f}s/st vram={peak_mb:.0f}MB"
                )
                write_log(rec)
                acc_rank = acc_recon = acc_ap = acc_an = acc_tot = 0.0
                acc_pos = acc_rm = acc_rx = acc_rstd = acc_p0 = acc_win = acc_top1 = acc_gn = 0.0
                acc_gn_rank = acc_gn_recon = acc_gn_anc = 0.0
                acc_mod_enc = acc_mod_dec = acc_mod_gate = 0.0
                acc_clipped = acc_comp_n = acc_mb = acc_opt_steps = 0
                exp_h_sum.clear()
                exp_h_cnt.clear()
                t_last = time.time()

            if cur_step % args.eval_every == 0 or cur_step == args.steps or cur_step == stop_target:
                vres = evaluate_validation_stage3(
                    net, val_loader, rank_panel, rank_loader, df, peaks_mz, peaks_it, offsets, args.device, selection_weights=sel_weights
                )
                raw_sel = float(vres.get("selection_score", float("nan")))
                sel = smoother.update(raw_sel)
                vres["selection_score_raw"] = round(raw_sel, 6) if np.isfinite(raw_sel) and raw_sel > S1.INVALID_SCORE_SENTINEL else None
                vres["selection_score_smooth"] = round(sel, 6) if np.isfinite(sel) else None
                # Non-degradation guard relative to step 0
                guard_ok = (
                    (step0_cos_term is None or float(vres["cos_term_mol"]) >= step0_cos_term - 0.015)
                    and (step0_cos_full is None or float(vres["cos_full_mol"]) >= step0_cos_full - 0.020)
                    and (6.0 <= float(vres["exp_h"]) <= 14.5)
                )
                is_best = bool(guard_ok and np.isfinite(sel) and (sel > best_sel_score))
                is_best_unc = bool(np.isfinite(sel) and (sel > best_unconstrained))
                meta_s = {"step": cur_step, "val": vres, "config": vars(args)}
                if is_best:
                    best_sel_score = sel
                    net.save(out / "best.pt", meta_s)
                if is_best_unc:
                    best_unconstrained = sel
                    net.save(out / "best_unconstrained.pt", meta_s)
                if guard_ok:
                    top_k_mgr.record(net, cur_step, sel, meta_s)
                net.save(out / "last.pt", meta_s)
                state_tmp = out / "train_state.pt.tmp"
                state_payload = {
                    "step": cur_step,
                    "best_sel_score": best_sel_score,
                    "best_unconstrained": best_unconstrained,
                    "step0_cos_term": step0_cos_term,
                    "step0_cos_full": step0_cos_full,
                    "selection_smoother": smoother.state_dict(),
                    "top_k_manager": top_k_mgr.state_dict(),
                    "model_path": str(out / "last.pt"),
                    "anchor_path": str(anchor_ckpt_path),
                    "optimizer_state": opt.state_dict(),
                    "torch_rng_state": torch.get_rng_state(),
                }
                if is_cuda:
                    state_payload["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
                torch.save(state_payload, state_tmp)
                state_tmp.rename(out / "train_state.pt")
                C.log(
                    f"step {cur_step} val (best={is_best}, guard={guard_ok}, best_unc={is_best_unc}): "
                    f"sel={sel:.5f}(raw={raw_sel:.5f}) mrr={vres['val_hard_mrr25']:.4f} cho_mrr={vres['val_cho_hard_mrr25']:.4f} "
                    f"f35_mrr={vres['val_fixed35_hard_mrr25']:.4f} cos_term={vres['cos_term_mol']:.4f} "
                    f"cho_cos={vres['cho_cos_term']:.4f} exp_h={vres['exp_h']:.2f} "
                    f"margin={vres['val_panel_margin']:.4f} riv_std={vres['val_panel_rival_std']:.4f}"
                )
                write_log({
                    "step": cur_step,
                    "seconds": round(time.time() - t0, 1),
                    "val": vres,
                    "guard_ok": guard_ok,
                    "is_best": is_best,
                    "is_best_unc": is_best_unc,
                })

            if cur_step >= stop_target:
                break


if __name__ == "__main__":
    main()
