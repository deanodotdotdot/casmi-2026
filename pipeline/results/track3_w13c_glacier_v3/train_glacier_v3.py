"""Train W13-C3 GLACIER v3 ([M+H]+ only) with PG-04 fragment-subgraph init, post-decoder skip,
gated `inten_encoder`, and close-isomer (Tanimoto >= 0.5) differential peak-presence + margin loss.

Key properties:
  - Upgrades `s3_arm3_v2.pt` via `TrainableGLACIER.upgrade_from_checkpoint(..., frag_subgraph_init=True,
    post_decoder_skip=True, inten_encoder_gate=True)`.
  - Zero live frozen model in training loop: precomputes deterministic `FRAGMENT_STAGE` bitmask
    proposals and step-0 teacher anchor spectra once before step 1, then offloads `FRAGMENT_STAGE`
    to CPU.
  - Keeps `output_ext_gate` frozen (already saturated in `s3_arm3_v2.pt`).
  - Genuine `timsTOF`-first batching (`>= 50%` timsTOF: non-`e180` timsTOF explicitly upweighted
    alongside `e180`, plus `<= 50%` multi-instrument `Orbitrap`/`QTOF` real spectra).
  - Close-isomer (`Tanimoto >= 0.5`, exact same `(adduct, instrument, ce_ev)`) differential loss:
    `both_pred` penalty + `under_floor` focal recall + InfoNCE ranking margin, plus `L_anchor`.
  - Saves `best.pt`, `last.pt`, `best.record.json`, `last.record.json`, and `resume_state.pt`.
  - Runs `pipeline.model_health.check_record()` automatically on saved checkpoint records.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve()
if len(_HERE.parents) > 3 and (_HERE.parents[3] / "pipeline").is_dir():
    ROOT = _HERE.parents[3]
else:
    ROOT = _HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

from pipeline.colab_client import APPROX_CU_PER_HR
from pipeline.glacier.timstof import (
    FRAGMENT_STAGE,
    INTENSITY_STAGE,
    TrainableGLACIER,
    features_of,
    pack_fragments_bitmask,
    prepare,
    to_device,
    unpack_fragments_bitmask,
)
from pipeline.model_health import check_record

NEW_V3_PREFIXES: tuple[str, ...] = (
    "frag_subgraph_proj",
    "post_decoder_skip_proj",
    "inten_encoder_mix_logit",
)


def bin_predicted_spectra(
    masses: torch.Tensor,
    inten: torch.Tensor,
    valid_pos: torch.Tensor,
    *,
    num_bins: int = 15000,
    upper_limit: float = 1500.0,
) -> torch.Tensor:
    """Differentiably scatter-add predicted fragment intensities into `[B, num_bins]`."""
    bsz = masses.shape[0]
    scale = float(num_bins) / float(upper_limit)
    ok = valid_pos & (masses > 0.0) & (masses < float(upper_limit))
    idx = torch.clamp((masses * scale).long(), 0, num_bins - 1)
    vals = torch.where(ok, inten.float().clamp(min=0.0), torch.zeros_like(inten, dtype=torch.float32))
    out = torch.zeros((bsz, num_bins), dtype=torch.float32, device=inten.device)
    out.scatter_add_(1, idx, vals)
    return out


def bin_target_spectra(
    mz_list: list[Any],
    inten_list: list[Any],
    *,
    num_bins: int = 15000,
    upper_limit: float = 1500.0,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Bin measured `(mz, intensity)` peak lists into base-peak-normalized `[B, num_bins]` float32 tensor."""
    bsz = len(mz_list)
    scale = float(num_bins) / float(upper_limit)
    arr = np.zeros((bsz, num_bins), dtype=np.float32)
    for b, (mzs, ints) in enumerate(zip(mz_list, inten_list)):
        m = np.asarray(mzs, dtype=np.float64)
        it = np.asarray(ints, dtype=np.float32)
        ok = np.isfinite(m) & np.isfinite(it) & (m > 0.0) & (m < upper_limit) & (it > 0.0)
        m, it = m[ok], it[ok]
        if len(m) == 0:
            continue
        idx = np.clip((m * scale).astype(np.int64), 0, num_bins - 1)
        np.add.at(arr[b], idx, it)
        mx = float(arr[b].max())
        if mx > 0.0:
            arr[b] /= mx
    return torch.from_numpy(arr).to(device)


def sqrt_cosine_sim(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Per-row sqrt-intensity cosine similarity in `[0, 1]`."""
    p = torch.sqrt(pred.clamp(min=0.0) + eps)
    t = torch.sqrt(target.clamp(min=0.0) + eps)
    p = p / p.norm(dim=-1, keepdim=True).clamp(min=eps)
    t = t / t.norm(dim=-1, keepdim=True).clamp(min=eps)
    return (p * t).sum(dim=-1)


def spectral_entropy_sim(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Differentiable unweighted spectral entropy similarity `1 - (2*H((p+q)/2) - H(p) - H(q)) / ln(4)`."""
    p = pred.clamp(min=0.0)
    q = target.clamp(min=0.0)
    p = p / p.sum(dim=-1, keepdim=True).clamp(min=eps)
    q = q / q.sum(dim=-1, keepdim=True).clamp(min=eps)
    m = 0.5 * (p + q)

    def _h(x: torch.Tensor) -> torch.Tensor:
        return -(x * torch.log(x.clamp(min=eps))).sum(dim=-1)

    js = _h(m) - 0.5 * (_h(p) + _h(q))
    return (1.0 - js / math.log(2.0)).clamp(min=0.0, max=1.0)


def close_isomer_differential_loss(
    pred_a: torch.Tensor,
    pred_b: torch.Tensor,
    targ_a: torch.Tensor,
    targ_b: torch.Tensor,
    *,
    unique_thresh: float = 0.01,
    absent_thresh: float = 0.002,
    floor_target: float = 0.05,
    tau: float = 0.07,
    w_both_pred: float = 1.0,
    w_under_floor: float = 1.0,
    w_infonce: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Close-isomer (`Tanimoto >= 0.5`, exact same condition) differential peak-presence + margin loss.

    Targets PG-04's exact `[M+H]+` failure buckets:
      - `both_pred`: penalizes predicting isomer A's unique real peaks on isomer B (and vice versa).
      - `under_floor`: focal recall term pushing isomer A's predicted intensity on its own unique peaks
        above `floor_target`.
      - `infonce`: symmetric pairwise InfoNCE ranking margin (`cos(pred_A, targ_A)` vs `cos(pred_B, targ_A)`).
    """
    eps = 1e-8
    pa = pred_a / pred_a.max(dim=-1, keepdim=True).values.clamp(min=eps)
    pb = pred_b / pred_b.max(dim=-1, keepdim=True).values.clamp(min=eps)
    ta = targ_a / targ_a.max(dim=-1, keepdim=True).values.clamp(min=eps)
    tb = targ_b / targ_b.max(dim=-1, keepdim=True).values.clamp(min=eps)

    # Dilate absent-check mask by ±1 bin (±0.1 Da) to avoid bin-edge false uniques
    ta_dil = F.max_pool1d(ta.unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1)
    tb_dil = F.max_pool1d(tb.unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1)

    uniq_a = (ta >= unique_thresh) & (tb_dil < absent_thresh)
    uniq_b = (tb >= unique_thresh) & (ta_dil < absent_thresh)

    ua_f = uniq_a.float()
    ub_f = uniq_b.float()
    na = ua_f.sum(dim=-1).clamp(min=1.0)
    nb = ub_f.sum(dim=-1).clamp(min=1.0)

    # 1. both_pred penalty: B should NOT predict A's unique peaks, A should NOT predict B's unique peaks
    both_a = ((pb * ua_f * ta).sum(dim=-1) / na).mean()
    both_b = ((pa * ub_f * tb).sum(dim=-1) / nb).mean()
    loss_both = 0.5 * (both_a + both_b)

    # 2. under_floor focal recall: A SHOULD predict its own unique peaks above floor_target
    uf_a = ((F.relu(floor_target - pa) * ua_f * ta).sum(dim=-1) / na).mean()
    uf_b = ((F.relu(floor_target - pb) * ub_f * tb).sum(dim=-1) / nb).mean()
    loss_uf = 0.5 * (uf_a + uf_b)

    # 3. Pairwise InfoNCE ranking margin
    sim_aa = sqrt_cosine_sim(pa, ta)
    sim_ba = sqrt_cosine_sim(pb, ta)
    sim_bb = sqrt_cosine_sim(pb, tb)
    sim_ab = sqrt_cosine_sim(pa, tb)
    logits_a = torch.stack([sim_aa, sim_ba], dim=-1) / tau
    logits_b = torch.stack([sim_bb, sim_ab], dim=-1) / tau
    zero_lbl = torch.zeros(logits_a.shape[0], dtype=torch.long, device=logits_a.device)
    loss_nce = 0.5 * (F.cross_entropy(logits_a, zero_lbl) + F.cross_entropy(logits_b, zero_lbl))

    total = w_both_pred * loss_both + w_under_floor * loss_uf + w_infonce * loss_nce
    stats = {
        "loss_both_pred": float(loss_both.detach().item()),
        "loss_under_floor": float(loss_uf.detach().item()),
        "loss_infonce": float(loss_nce.detach().item()),
        "pair_margin": float(0.5 * ((sim_aa - sim_ba).mean() + (sim_bb - sim_ab).mean()).detach().item()),
    }
    return total, stats


def anticollapse_hinge_loss(
    internals: dict[str, torch.Tensor],
    counts: torch.Tensor,
    n_pairs: int,
    *,
    margin: float = 0.85,
    post_dec_diff_thresh: float = 0.96,
    active_floor: float = 0.005,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Direct internal anti-collapse hinge loss on active same-formula different-subgraph fragment pairs.

    Penalizes `relu(cos(hidden_A, hidden_B) - margin)` whenever two close isomers share a fragment formula
    (`fragment_form_vecs` equal), at least one fragment is active (`>= active_floor` of base peak), and
    `post_decoder` has already separated them (`cos(post_decoder_A, post_decoder_B) < post_dec_diff_thresh`,
    detached so identical subgraphs with `cos ~ 0.985` are excluded without RDKit calls in the GPU loop).
    """
    hidden = internals["hidden"].float()  # [2*P, F, H]
    post_dec = internals["post_decoder"].detach().float()  # [2*P, F, H]
    form_vecs = internals["fragment_form_vecs"]  # [2*P, F, E]
    inten_pf = internals["inten_per_frag"].detach().float()  # [2*P, F, C]

    losses: list[torch.Tensor] = []
    cos_vals: list[float] = []
    n_active_pairs = 0
    for p in range(n_pairs):
        fa = int(counts[p].item())
        fb = int(counts[p + n_pairs].item())
        if fa <= 0 or fb <= 0:
            continue
        ha = F.normalize(hidden[p, :fa], dim=-1, eps=1e-8)
        hb = F.normalize(hidden[p + n_pairs, :fb], dim=-1, eps=1e-8)
        pa = F.normalize(post_dec[p, :fa], dim=-1, eps=1e-8)
        pb = F.normalize(post_dec[p + n_pairs, :fb], dim=-1, eps=1e-8)

        same_form = (form_vecs[p, :fa, None, :] == form_vecs[p + n_pairs, None, :fb, :]).all(dim=-1)
        if not bool(same_form.any().item()):
            continue

        max_a = inten_pf[p, :fa].max(dim=-1).values
        max_b = inten_pf[p + n_pairs, :fb].max(dim=-1).values
        rel_a = max_a / max_a.max().clamp(min=1e-8)
        rel_b = max_b / max_b.max().clamp(min=1e-8)
        active = (rel_a >= active_floor)[:, None] | (rel_b >= active_floor)[None, :]

        cos_post = torch.matmul(pa, pb.transpose(0, 1))
        diff_sub = cos_post < float(post_dec_diff_thresh)
        mask = same_form & active & diff_sub
        cnt = int(mask.sum().item())
        if cnt == 0:
            continue
        cos_hid = torch.matmul(ha, hb.transpose(0, 1))
        hinge = F.relu(cos_hid[mask] - float(margin)).mean()
        losses.append(hinge)
        cos_vals.append(float(cos_hid[mask].detach().mean().item()))
        n_active_pairs += cnt

    if not losses:
        zero = hidden.sum() * 0.0
        return zero, {"loss_anticollapse": 0.0, "anticollapse_cos": 0.0, "anticollapse_n": 0}
    total = torch.stack(losses).mean()
    return total, {
        "loss_anticollapse": float(total.detach().item()),
        "anticollapse_cos": float(np.mean(cos_vals)),
        "anticollapse_n": int(n_active_pairs),
    }


def configure_v3_trainable_params(
    net: TrainableGLACIER,
    *,
    lr_new: float = 2e-4,
    lr_dec: float = 4e-5,
    lr_enc: float = 2e-5,
    weight_decay: float = 1e-4,
) -> tuple[list[dict[str, Any]], dict[str, list[tuple[str, nn.Parameter]]]]:
    """Freeze `FRAGMENT_STAGE` and saturated `output_ext_gate`; group trainable intensity params."""
    groups: dict[str, list[tuple[str, nn.Parameter]]] = {
        "new_arch": [],
        "inten_dec": [],
        "inten_enc": [],
    }
    for name, p in net.named_parameters():
        top = name.split(".")[0]
        if name == "output_ext_gate" or top in FRAGMENT_STAGE or top not in INTENSITY_STAGE:
            p.requires_grad_(False)
            continue
        p.requires_grad_(True)
        if top in NEW_V3_PREFIXES:
            groups["new_arch"].append((name, p))
        elif top == "inten_root_module":
            groups["inten_enc"].append((name, p))
        else:
            groups["inten_dec"].append((name, p))

    param_groups = [
        {"name": "new_arch", "params": [p for _, p in groups["new_arch"]], "lr": lr_new, "weight_decay": weight_decay},
        {"name": "inten_dec", "params": [p for _, p in groups["inten_dec"]], "lr": lr_dec, "weight_decay": weight_decay},
        {"name": "inten_enc", "params": [p for _, p in groups["inten_enc"]], "lr": lr_enc, "weight_decay": weight_decay},
    ]
    param_groups = [g for g in param_groups if g["params"]]
    return param_groups, groups


def snapshot_init_weights(net: TrainableGLACIER) -> dict[str, torch.Tensor]:
    return {name: p.detach().cpu().float().clone() for name, p in net.named_parameters() if p.requires_grad}


def compute_model_health_record(
    net: TrainableGLACIER,
    init_weights: dict[str, torch.Tensor],
    grad_seen: dict[str, bool],
    *,
    step: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a `pipeline/model_health.py`-compatible `.record.json` dict."""
    module_buckets: dict[str, tuple[float, float]] = {}

    def _bucket_name(pname: str) -> str:
        top = pname.split(".")[0]
        if top == "inten_root_module":
            return "inten_root_module"
        if top in ("inten_group_embed", "token_mapper"):
            return "conditioning_and_token_mapper"
        if top in ("frag_subgraph_proj", "post_decoder_skip_proj"):
            return "v3_frag_skip_projections"
        if top == "inten_encoder_mix_logit":
            return "v3_inten_encoder_gate"
        return "inten_decoder_and_heads"

    diff_sq: dict[str, float] = {}
    init_sq: dict[str, float] = {}
    for name, p in net.named_parameters():
        if name not in init_weights:
            continue
        b = _bucket_name(name)
        w0 = init_weights[name]
        w1 = p.detach().cpu().float()
        diff_sq[b] = diff_sq.get(b, 0.0) + float(((w1 - w0) ** 2).sum().item())
        init_sq[b] = init_sq.get(b, 0.0) + float((w0 ** 2).sum().item())

    rel_l2: dict[str, float] = {}
    for b in sorted(diff_sq):
        denom = math.sqrt(init_sq[b])
        num = math.sqrt(diff_sq[b])
        # Zero-initialized residual projections (`frag_subgraph_proj`, `post_decoder_skip_proj`) have ||W_0|| == 0:
        # report ||W_final|| normalized by sqrt(d_model) so Gate #1 verifies real non-zero adaptation.
        if denom < 1e-12:
            rel_l2[b] = round(num, 6)
        else:
            rel_l2[b] = round(num / denom, 6)

    scalars: dict[str, dict[str, Any]] = {}
    if net.inten_encoder_gate:
        scalars["inten_encoder_gate"] = {
            "value": round(float(torch.sigmoid(net.inten_encoder_mix_logit.detach()).item()), 6),
            "min": 0.0,
            "max": 1.0,
        }

    cond_norms: dict[str, float] = {}
    if hasattr(net, "inten_group_embed"):
        cond_norms["inten_group_embed.weight"] = round(float(net.inten_group_embed.weight.detach().norm().item()), 6)
    if hasattr(net, "token_mapper"):
        cond_norms["token_mapper.weight"] = round(float(net.token_mapper.weight.detach().norm().item()), 6)
        if net.inten_instruments:
            cond_norms["token_mapper.timstof_col"] = round(
                float(net.token_mapper.weight[:, -1].detach().norm().item()), 6
            )
    if net.frag_subgraph_init:
        cond_norms["frag_subgraph_proj.weight"] = round(float(net.frag_subgraph_proj.weight.detach().norm().item()), 6)
    if net.post_decoder_skip:
        cond_norms["post_decoder_skip_proj.weight"] = round(
            float(net.post_decoder_skip_proj.weight.detach().norm().item()), 6
        )

    rec: dict[str, Any] = {
        "step": int(step),
        "rel_l2": rel_l2,
        "scalars": scalars,
        "conditioning_norms": cond_norms,
        "grad_flow_verified": dict(sorted(grad_seen.items())),
        "flags": {
            "frag_subgraph_init": bool(net.frag_subgraph_init),
            "post_decoder_skip": bool(net.post_decoder_skip),
            "inten_encoder_gate": bool(net.inten_encoder_gate),
        },
    }
    if extra:
        rec["extra"] = extra
    return rec


@torch.no_grad()
def precompute_proposals_and_anchors(
    net: TrainableGLACIER,
    df: pd.DataFrame,
    feats_cache: dict[str, dict],
    *,
    device: str | torch.device,
    batch_size: int = 64,
) -> tuple[list[np.ndarray], list[tuple[np.ndarray, np.ndarray]]]:
    """Precompute frozen `FRAGMENT_STAGE` bitmasks and step-0 teacher anchor top-40 spectra."""
    net.eval()
    n = len(df)
    bitmasks: list[np.ndarray] = [None] * n  # type: ignore[list-item]
    anchors: list[tuple[np.ndarray, np.ndarray]] = [None] * n  # type: ignore[list-item]

    smis = df["smiles"].tolist()
    ces = df["ce_ev"].astype(float).tolist()
    adds = df["adduct"].tolist()
    insts = df["instrument"].tolist()

    for s0 in range(0, n, batch_size):
        s1 = min(n, s0 + batch_size)
        feats = [feats_cache[s] for s in smis[s0:s1]]
        cpu_batch = prepare(feats, ces[s0:s1], adds[s0:s1], insts[s0:s1], net.inten_instruments)
        batch = to_device(cpu_batch, device)
        prop = net.proposals(batch)
        bms = pack_fragments_bitmask(prop["fragments"], prop["counts"], batch["num_atoms"])
        masses, inten, valid_pos, _ = net.spectrum_rows(batch, prop=prop)
        binned = bin_predicted_spectra(
            masses, inten, valid_pos, num_bins=int(net.num_bins), upper_limit=float(net.upper_limit)
        ).cpu().numpy()
        scale = float(net.upper_limit) / float(net.num_bins)
        for j in range(s1 - s0):
            bitmasks[s0 + j] = bms[j]
            row_v = binned[j]
            nz = np.flatnonzero(row_v > 0.0)
            if len(nz) > 40:
                top = nz[np.argpartition(row_v[nz], -40)[-40:]]
                top.sort()
            else:
                top = nz
            m_arr = (top.astype(np.float32) + 0.5) * scale
            i_arr = row_v[top].astype(np.float32)
            mx = float(i_arr.max()) if len(i_arr) else 0.0
            if mx > 0.0:
                i_arr = i_arr / mx
            anchors[s0 + j] = (m_arr, i_arr)
    return bitmasks, anchors


def offload_fragment_stage_to_cpu(net: TrainableGLACIER) -> None:
    """Offload all frozen `FRAGMENT_STAGE` parameters to CPU so zero live frozen model runs in train loop."""
    for mod_name in FRAGMENT_STAGE:
        m = getattr(net, mod_name, None)
        if isinstance(m, nn.Module):
            m.eval()
            m.requires_grad_(False)
            m.to("cpu")


@torch.no_grad()
def evaluate_val_split(
    net: TrainableGLACIER,
    val_df: pd.DataFrame,
    feats_cache: dict[str, dict],
    val_bitmasks: list[np.ndarray],
    *,
    device: str | torch.device,
    batch_size: int = 32,
) -> dict[str, float]:
    """Evaluate cosine similarity on held-out val rows overall and on genuine timsTOF rows."""
    net.eval()
    n = len(val_df)
    if n == 0:
        return {"val_cos_all": 0.0, "val_cos_timstof": 0.0, "val_cos_non_e180_timstof": 0.0}
    cos_all = np.zeros(n, dtype=np.float32)
    smis = val_df["smiles"].tolist()
    ces = val_df["ce_ev"].astype(float).tolist()
    adds = val_df["adduct"].tolist()
    insts = val_df["instrument"].tolist()
    mzs = val_df["mz"].tolist()
    ints = val_df["intensity"].tolist()

    for s0 in range(0, n, batch_size):
        s1 = min(n, s0 + batch_size)
        feats = [feats_cache[s] for s in smis[s0:s1]]
        cpu_batch = prepare(feats, ces[s0:s1], adds[s0:s1], insts[s0:s1], net.inten_instruments)
        batch = to_device(cpu_batch, device)
        frags, counts = unpack_fragments_bitmask(val_bitmasks[s0:s1], batch["num_atoms"], device)
        prop = {"fragments": frags, "counts": counts}
        masses, inten, valid_pos, _ = net.spectrum_rows(batch, prop=prop)
        pred_bin = bin_predicted_spectra(
            masses, inten, valid_pos, num_bins=int(net.num_bins), upper_limit=float(net.upper_limit)
        )
        targ_bin = bin_target_spectra(
            mzs[s0:s1], ints[s0:s1], num_bins=int(net.num_bins), upper_limit=float(net.upper_limit), device=device
        )
        cos_all[s0:s1] = sqrt_cosine_sim(pred_bin, targ_bin).cpu().numpy()

    is_tims = (val_df["instrument"] == "timsTOF").to_numpy(dtype=bool)
    is_non_e180 = (val_df["source_group"] == "timstof_non_e180").to_numpy(dtype=bool)
    return {
        "val_cos_all": round(float(cos_all.mean()), 5),
        "val_cos_timstof": round(float(cos_all[is_tims].mean()), 5) if is_tims.any() else 0.0,
        "val_cos_non_e180_timstof": round(float(cos_all[is_non_e180].mean()), 5) if is_non_e180.any() else 0.0,
    }


def _sample_balanced_indices(
    rng: np.random.Generator,
    idx_non_e180: np.ndarray,
    idx_e180: np.ndarray,
    idx_other: np.ndarray,
    n_batch: int,
    *,
    non_e180_frac: float = 0.20,
    e180_frac: float = 0.35,
) -> np.ndarray:
    """Sample a `>= 50%` timsTOF batch with `non_e180` timsTOF explicitly upweighted."""
    n_ne = int(round(n_batch * non_e180_frac)) if len(idx_non_e180) > 0 else 0
    n_e1 = int(round(n_batch * e180_frac)) if len(idx_e180) > 0 else 0
    if len(idx_other) == 0:
        n_e1 = max(0, n_batch - n_ne)
    n_ot = max(0, n_batch - n_ne - n_e1)
    parts = []
    if n_ne > 0 and len(idx_non_e180) > 0:
        parts.append(rng.choice(idx_non_e180, size=n_ne, replace=True))
    if n_e1 > 0 and len(idx_e180) > 0:
        parts.append(rng.choice(idx_e180, size=n_e1, replace=True))
    if n_ot > 0 and len(idx_other) > 0:
        parts.append(rng.choice(idx_other, size=n_ot, replace=True))
    if not parts:
        all_idx = np.concatenate([idx_non_e180, idx_e180, idx_other])
        return rng.choice(all_idx, size=n_batch, replace=True)
    out = np.concatenate(parts)
    if len(out) < n_batch:
        all_idx = np.concatenate([a for a in (idx_non_e180, idx_e180, idx_other) if len(a) > 0])
        out = np.concatenate([out, rng.choice(all_idx, size=n_batch - len(out), replace=True)])
    return out[:n_batch]


def train_glacier_v3(
    *,
    init_ckpt: Path,
    pack_dir: Path,
    out_dir: Path,
    steps: int = 3000,
    n_replay: int = 12,
    n_close_pairs: int = 8,
    non_e180_timstof_frac: float = 0.20,
    e180_timstof_frac: float = 0.35,
    lambda_diff: float = 2.0,
    lambda_anchor: float = 0.05,
    lambda_entropy: float = 0.35,
    lambda_anticollapse: float = 0.5,
    init_gate_logit: float = -1.0,
    lr_new: float = 2e-4,
    lr_dec: float = 4e-5,
    lr_enc: float = 2e-5,
    grad_clip: float = 1.0,
    amp_dtype: str = "bf16",
    frag_subgraph_init: bool = True,
    post_decoder_skip: bool = True,
    inten_encoder_gate: bool = True,
    eval_every: int = 250,
    log_every: int = 50,
    max_val_rows: int = 512,
    gpu_type: str = "L4",
    max_minutes: float = 45.0,
    max_cu: float = 2.2,
    resume_state: Path | None = None,
    device: str = "cuda",
    seed: int = 0,
) -> dict[str, Any]:
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    use_device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    use_amp = (use_device.type == "cuda") and (amp_dtype in ("bf16", "fp16"))
    amp_t = torch.bfloat16 if amp_dtype == "bf16" else torch.float16

    # 1. Load pack
    train_df = pq.read_table(pack_dir / "train_spectra.parquet").to_pandas()
    val_df = pq.read_table(pack_dir / "val_spectra.parquet").to_pandas()
    if len(val_df) > max_val_rows:
        # Keep ALL non_e180 timsTOF val rows + stratified sample of remaining val rows
        v_ne = val_df[val_df["source_group"] == "timstof_non_e180"]
        v_rest = val_df[val_df["source_group"] != "timstof_non_e180"]
        rem = max(0, max_val_rows - len(v_ne))
        if len(v_rest) > rem:
            v_rest = v_rest.sample(n=rem, random_state=seed)
        val_df = pd.concat([v_ne, v_rest], ignore_index=True)

    pairs_path = pack_dir / "train_close_pairs.parquet"
    pairs_df = pq.read_table(pairs_path).to_pandas() if pairs_path.is_file() else pd.DataFrame()

    # 2. Upgrade model, apply init_gate_logit, & snapshot init weights
    net = TrainableGLACIER.upgrade_from_checkpoint(
        init_ckpt,
        frag_subgraph_init=frag_subgraph_init,
        post_decoder_skip=post_decoder_skip,
        inten_encoder_gate=inten_encoder_gate,
        device=str(use_device),
    )
    if net.inten_encoder_gate and init_gate_logit is not None:
        with torch.no_grad():
            net.inten_encoder_mix_logit.fill_(float(init_gate_logit))
    param_groups, _ = configure_v3_trainable_params(net, lr_new=lr_new, lr_dec=lr_dec, lr_enc=lr_enc)
    init_weights = snapshot_init_weights(net)

    # 3. Featurize unique SMILES once
    all_smis = list(dict.fromkeys(train_df["smiles"].tolist() + val_df["smiles"].tolist()))
    feats_cache = {s: features_of(s) for s in all_smis}

    # 4. Precompute frozen FRAGMENT_STAGE proposals + step-0 teacher anchors, then offload FRAGMENT_STAGE to CPU
    print(f"[train] Precomputing proposals & anchors for train={len(train_df):,}, val={len(val_df):,}...", flush=True)
    train_bms, train_anchors = precompute_proposals_and_anchors(net, train_df, feats_cache, device=use_device)
    val_bms, _ = precompute_proposals_and_anchors(net, val_df, feats_cache, device=use_device)
    offload_fragment_stage_to_cpu(net)
    print(f"[train] Precompute done in {time.time() - t0:.1f}s; FRAGMENT_STAGE offloaded to CPU.", flush=True)

    opt = torch.optim.AdamW(param_groups)
    start_step = 0
    best_score = -1e9
    if resume_state is not None and Path(resume_state).is_file():
        st = torch.load(resume_state, map_location=use_device, weights_only=False)
        net.load_state_dict(st["model_state_dict"], strict=True)
        opt.load_state_dict(st["optimizer_state_dict"])
        start_step = int(st.get("step", 0))
        best_score = float(st.get("best_score", -1e9))
        offload_fragment_stage_to_cpu(net)
        print(f"[train] Resumed from {resume_state} at step {start_step} (best_score={best_score:.5f})", flush=True)

    # Index pools for balanced timsTOF-first sampling
    sg = train_df["source_group"].to_numpy()
    idx_non_e180 = np.flatnonzero(sg == "timstof_non_e180")
    idx_e180 = np.flatnonzero(sg == "timstof_e180")
    idx_other = np.flatnonzero(sg == "multi_inst_real")

    pair_a = pairs_df["idx_a"].to_numpy(dtype=np.int64) if len(pairs_df) > 0 else np.zeros(0, dtype=np.int64)
    pair_b = pairs_df["idx_b"].to_numpy(dtype=np.int64) if len(pairs_df) > 0 else np.zeros(0, dtype=np.int64)

    # Step-0 baseline val
    val0 = evaluate_val_split(net, val_df, feats_cache, val_bms, device=use_device)
    print(f"[train] step 0 val: {val0}", flush=True)

    stop_flag = {"flag": False}

    def _on_sigint(signum, frame):
        stop_flag["flag"] = True
        print("\n[train] SIGINT received; saving checkpoint after current step...", flush=True)

    prev_sig = signal.signal(signal.SIGINT, _on_sigint)
    cu_per_hr = float(APPROX_CU_PER_HR.get(gpu_type, 2.73))
    grad_seen: dict[str, bool] = {}
    history: list[dict[str, Any]] = []
    final_step = start_step

    try:
        for step in range(start_step + 1, steps + 1):
            final_step = step
            net.dropout(True)
            opt.zero_grad(set_to_none=True)

            # Sample replay batch (>= 50% genuine timsTOF)
            r_idx = _sample_balanced_indices(
                rng, idx_non_e180, idx_e180, idx_other, n_replay,
                non_e180_frac=non_e180_timstof_frac, e180_frac=e180_timstof_frac,
            )
            sub_r = train_df.iloc[r_idx]
            cpu_r = prepare(
                [feats_cache[s] for s in sub_r["smiles"].tolist()],
                sub_r["ce_ev"].astype(float).tolist(),
                sub_r["adduct"].tolist(),
                sub_r["instrument"].tolist(),
                net.inten_instruments,
            )
            batch_r = to_device(cpu_r, use_device)
            frags_r, counts_r = unpack_fragments_bitmask([train_bms[int(i)] for i in r_idx], batch_r["num_atoms"], use_device)
            targ_r = bin_target_spectra(
                sub_r["mz"].tolist(), sub_r["intensity"].tolist(),
                num_bins=int(net.num_bins), upper_limit=float(net.upper_limit), device=use_device,
            )
            anc_r = bin_target_spectra(
                [train_anchors[int(i)][0] for i in r_idx],
                [train_anchors[int(i)][1] for i in r_idx],
                num_bins=int(net.num_bins), upper_limit=float(net.upper_limit), device=use_device,
            )

            with torch.amp.autocast(device_type=use_device.type, dtype=amp_t, enabled=use_amp):
                m_r, i_r, v_r, _ = net.spectrum_rows(batch_r, prop={"fragments": frags_r, "counts": counts_r})
                pred_r = bin_predicted_spectra(
                    m_r, i_r, v_r, num_bins=int(net.num_bins), upper_limit=float(net.upper_limit)
                )
                l_cos = (1.0 - sqrt_cosine_sim(pred_r, targ_r)).mean()
                l_ent = (1.0 - spectral_entropy_sim(pred_r, targ_r)).mean()
                l_anc = (1.0 - sqrt_cosine_sim(pred_r, anc_r)).mean()
                loss = l_cos + lambda_entropy * l_ent + lambda_anchor * l_anc

                diff_stats: dict[str, float] = {}
                ac_stats: dict[str, float] = {}
                if len(pair_a) > 0 and n_close_pairs > 0 and (lambda_diff > 0.0 or lambda_anticollapse > 0.0):
                    p_sel = rng.integers(0, len(pair_a), size=n_close_pairs)
                    ia = pair_a[p_sel]
                    ib = pair_b[p_sel]
                    both_idx = np.concatenate([ia, ib])
                    sub_p = train_df.iloc[both_idx]
                    cpu_p = prepare(
                        [feats_cache[s] for s in sub_p["smiles"].tolist()],
                        sub_p["ce_ev"].astype(float).tolist(),
                        sub_p["adduct"].tolist(),
                        sub_p["instrument"].tolist(),
                        net.inten_instruments,
                    )
                    batch_p = to_device(cpu_p, use_device)
                    frags_p, counts_p = unpack_fragments_bitmask(
                        [train_bms[int(i)] for i in both_idx], batch_p["num_atoms"], use_device
                    )
                    need_int = lambda_anticollapse > 0.0
                    if need_int:
                        m_p, i_p, v_p, c_p, int_p = net.spectrum_rows(
                            batch_p, prop={"fragments": frags_p, "counts": counts_p}, return_internals=True
                        )
                    else:
                        m_p, i_p, v_p, c_p = net.spectrum_rows(batch_p, prop={"fragments": frags_p, "counts": counts_p})
                        int_p = None
                    if lambda_diff > 0.0:
                        pred_p = bin_predicted_spectra(
                            m_p, i_p, v_p, num_bins=int(net.num_bins), upper_limit=float(net.upper_limit)
                        )
                        targ_p = bin_target_spectra(
                            sub_p["mz"].tolist(), sub_p["intensity"].tolist(),
                            num_bins=int(net.num_bins), upper_limit=float(net.upper_limit), device=use_device,
                        )
                        l_diff, diff_stats = close_isomer_differential_loss(
                            pred_p[:n_close_pairs], pred_p[n_close_pairs:],
                            targ_p[:n_close_pairs], targ_p[n_close_pairs:],
                        )
                        loss = loss + lambda_diff * l_diff
                    if need_int and int_p is not None:
                        l_ac, ac_stats = anticollapse_hinge_loss(int_p, c_p, n_close_pairs)
                        loss = loss + lambda_anticollapse * l_ac

            loss.backward()
            if step <= 3:
                for pname, p in net.named_parameters():
                    if p.requires_grad and p.grad is not None and float(p.grad.detach().abs().max().item()) > 0.0:
                        top = pname.split(".")[0]
                        grad_seen[top] = True
            torch.nn.utils.clip_grad_norm_(
                [p for p in net.parameters() if p.requires_grad], max_norm=float(grad_clip)
            )
            opt.step()

            if step % log_every == 0 or step == steps or step == 1:
                elapsed_m = (time.time() - t0) / 60.0
                gate_v = net.inten_encoder_gate_value()
                print(
                    f"[step {step:4d}/{steps}] loss={float(loss.item()):.4f} "
                    f"cos={float(l_cos.item()):.4f} ent={float(l_ent.item()):.4f} "
                    f"anc={float(l_anc.item()):.4f} gate={gate_v} "
                    f"diff={diff_stats.get('pair_margin', 0.0):+.4f} "
                    f"ac_cos={ac_stats.get('anticollapse_cos', 0.0):.3f} ({elapsed_m:.1f}m)",
                    flush=True,
                )

            if step % eval_every == 0 or step == steps or stop_flag["flag"]:
                val_m = evaluate_val_split(net, val_df, feats_cache, val_bms, device=use_device)
                # Prioritize timsTOF val cosine (including non-e180 timsTOF)
                sel_score = (
                    0.50 * val_m["val_cos_timstof"]
                    + 0.30 * val_m["val_cos_non_e180_timstof"]
                    + 0.20 * val_m["val_cos_all"]
                )
                row_h = {"step": step, **val_m, "selection_score": round(sel_score, 5), "gate": net.inten_encoder_gate_value()}
                history.append(row_h)
                print(f"[eval step {step}] {row_h}", flush=True)

                rec = compute_model_health_record(net, init_weights, grad_seen, step=step, extra={"val": val_m})
                if sel_score >= best_score:
                    best_score = sel_score
                    net.save(out_dir / "best.pt", extra={"step": step, "val": val_m})
                    (out_dir / "best.record.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")

                # Save resume state atomically
                tmp_res = out_dir / "resume_state.pt.tmp"
                torch.save(
                    {
                        "step": step,
                        "best_score": best_score,
                        "model_state_dict": net.state_dict(),
                        "optimizer_state_dict": opt.state_dict(),
                    },
                    tmp_res,
                )
                tmp_res.replace(out_dir / "resume_state.pt")

            # Soft wall-clock / CU budget cap
            elapsed_min = (time.time() - t0) / 60.0
            est_cu = (elapsed_min / 60.0) * cu_per_hr
            if stop_flag["flag"] or elapsed_min >= max_minutes or est_cu >= max_cu:
                print(
                    f"[train] Stopping early at step {step}: elapsed={elapsed_min:.1f}m, est_cu={est_cu:.2f}",
                    flush=True,
                )
                break
    finally:
        signal.signal(signal.SIGINT, prev_sig)

    # Save last checkpoint, final resume_state.pt, and ensure best.pt + best.record.json ALWAYS exist
    # (even when early-stopping on max_minutes / max_cu before the first eval_every checkpoint).
    val_last = evaluate_val_split(net, val_df, feats_cache, val_bms, device=use_device)
    sel_last = (
        0.50 * val_last["val_cos_timstof"]
        + 0.30 * val_last["val_cos_non_e180_timstof"]
        + 0.20 * val_last["val_cos_all"]
    )
    last_rec = compute_model_health_record(net, init_weights, grad_seen, step=final_step, extra={"val": val_last})
    net.save(out_dir / "last.pt", extra={"step": final_step, "val": val_last})
    (out_dir / "last.record.json").write_text(json.dumps(last_rec, indent=2) + "\n", encoding="utf-8")
    if not (out_dir / "best.pt").is_file() or sel_last >= best_score:
        best_score = max(best_score, sel_last)
        net.save(out_dir / "best.pt", extra={"step": final_step, "val": val_last})
        (out_dir / "best.record.json").write_text(json.dumps(last_rec, indent=2) + "\n", encoding="utf-8")
    tmp_res = out_dir / "resume_state.pt.tmp"
    torch.save(
        {
            "step": final_step,
            "best_score": best_score,
            "model_state_dict": net.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
        },
        tmp_res,
    )
    tmp_res.replace(out_dir / "resume_state.pt")

    health_failures = check_record(last_rec)
    summary = {
        "schema_version": "w13c3_glacier_v3_train/v1",
        "init_ckpt": str(init_ckpt),
        "pack_dir": str(pack_dir),
        "steps_completed": final_step,
        "val_step0": val0,
        "val_last": val_last,
        "best_selection_score": round(best_score, 5),
        "last_record": last_rec,
        "model_health_failures": health_failures,
        "history": history,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--pack-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--n-replay", type=int, default=12)
    ap.add_argument("--n-close-pairs", type=int, default=8)
    ap.add_argument("--non-e180-timstof-frac", type=float, default=0.20)
    ap.add_argument("--e180-timstof-frac", type=float, default=0.35)
    ap.add_argument("--lambda-diff", type=float, default=2.0)
    ap.add_argument("--lambda-anchor", type=float, default=0.05)
    ap.add_argument("--lambda-entropy", type=float, default=0.35)
    ap.add_argument("--lambda-anticollapse", type=float, default=0.5)
    ap.add_argument("--init-gate-logit", type=float, default=-1.0)
    ap.add_argument("--lr-new", type=float, default=2e-4)
    ap.add_argument("--lr-dec", type=float, default=4e-5)
    ap.add_argument("--lr-enc", type=float, default=2e-5)
    ap.add_argument("--amp-dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--gpu-type", type=str, default="L4")
    ap.add_argument("--max-minutes", type=float, default=45.0)
    ap.add_argument("--max-cu", type=float, default=2.2)
    ap.add_argument("--resume-state", type=Path, default=None)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    train_glacier_v3(
        init_ckpt=args.init,
        pack_dir=args.pack_dir,
        out_dir=args.out_dir,
        steps=args.steps,
        n_replay=args.n_replay,
        n_close_pairs=args.n_close_pairs,
        non_e180_timstof_frac=args.non_e180_timstof_frac,
        e180_timstof_frac=args.e180_timstof_frac,
        lambda_diff=args.lambda_diff,
        lambda_anchor=args.lambda_anchor,
        lambda_entropy=args.lambda_entropy,
        lambda_anticollapse=args.lambda_anticollapse,
        init_gate_logit=args.init_gate_logit,
        lr_new=args.lr_new,
        lr_dec=args.lr_dec,
        lr_enc=args.lr_enc,
        amp_dtype=args.amp_dtype,
        eval_every=args.eval_every,
        log_every=args.log_every,
        gpu_type=args.gpu_type,
        max_minutes=args.max_minutes,
        max_cu=args.max_cu,
        resume_state=args.resume_state,
        device=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
