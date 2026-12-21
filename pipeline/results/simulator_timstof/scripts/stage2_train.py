"""Stage 2 joint fragment-decoder + intensity-head GPU trainer for TrainableGLACIER.

Starts from a converged Stage 1 checkpoint (e.g., Arm 3 or Arm 2) and unfreezes the fragment stage
(`root_module`, `formula_mapper`, `fragment_decoder`, `frag_card_mapper`) jointly with the intensity stage:
- Fragment supervision: exact depth-<=3 MAGMa breakpoint targets (`labels.parquet`, strictly `split == "train"`)
  augmented with within-train multi-energy union breakpoints per molecule, matched one-to-one to the 200
  decoder slots via vectorized GPU cost matrix (scaled by `linsat_tau = 15.0`) + `scipy.optimize.linear_sum_assignment`
  across all 4 decoder layers (`enable_aux_loss = True`).
- Anti-collapse / anti-forgetting anchor: all `200 - M` unmatched slots are gently distilled toward the frozen
  starting Stage 1 teacher checkpoint (`kl_card + sum_atom_mse`), guaranteeing zero slot collapse and preserving
  MassSpecGym fragmentation knowledge while freeing matched slots to learn missing C,H,O and large-NP cleavages.
- Fragment-intensity alignment (simulator-timstof.md §9): NO full teacher-forcing warmup reset; `spectrum_loss`
  always runs on the model's own predicted fragments from `proposals_with_logits()`.
- Exact resume (`--resume`) always preserves the original frozen teacher checkpoint (`--init` / saved `teacher_path`).

Usage:
  .venv/bin/python -I pipeline/results/simulator_timstof/scripts/stage2_train.py \
      --name s2_arm3 --init build/simulator_timstof/stage1/arm3/best.pt \
      --labels build/simulator_timstof/stage2/labels/labels.parquet \
      --steps 20000 --batch 32 --device cuda
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402
import train as S1  # noqa: E402
from pipeline.glacier.timstof import (  # noqa: E402
    TrainableGLACIER,
    features_of,
    merged,
    prepare,
    to_device,
)
from pipeline.paths import lock  # noqa: E402

STAGE2_DIR = C.BUILD / "stage2"
LINSAT_TAU = 15.0  # Exact linsat_tau from glacier_msg.ckpt hyper_parameters
MAX_STAGE2_TARGETS = 80


# ------------------------------------------------------------------------------------------------ breakpoint loss


class FrozenFragmentTeacher(torch.nn.Module):
    """Lightweight frozen copy of only the fragment stage (~6M params) for unmatched-slot distillation."""

    def __init__(self, src: TrainableGLACIER):
        super().__init__()
        self.adduct_embedder = src.adduct_embedder.detach().clone()
        self.collision_embedder_denominators = src.collision_embedder_denominators.detach().clone()
        self.collision_embed_merged = src.collision_embed_merged.detach().clone()
        self.instrument_embedder = src.instrument_embedder.detach().clone()
        self.root_module = copy.deepcopy(src.root_module)
        self.embedder = copy.deepcopy(src.embedder)
        self.formula_mapper = copy.deepcopy(src.formula_mapper)
        self.fragment_decoder = copy.deepcopy(src.fragment_decoder)
        self.frag_encoder_layers = int(src.frag_encoder_layers)
        if self.frag_encoder_layers > 0:
            self.fragment_encoder = copy.deepcopy(src.fragment_encoder)
        self.frag_card_mapper = copy.deepcopy(src.frag_card_mapper)
        self.max_breakpoints = int(src.max_breakpoints)
        self.hidden_size = int(src.hidden_size)
        self.encode_forms = bool(src.encode_forms)
        self.eval()
        self.requires_grad_(False)

    @torch.no_grad()
    def forward(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        gi = batch["graphormer"]
        x = gi["x"]
        b, n = x.shape[0], x.shape[1]
        ce = batch["collision_engs"]
        den = self.collision_embedder_denominators.to(x.device)
        cm = self.collision_embed_merged.to(x.device)
        ce_emb = torch.cat((torch.sin(ce.unsqueeze(1) / den.unsqueeze(0)), torch.cos(ce.unsqueeze(1) / den.unsqueeze(0))), dim=1)
        ce_emb = torch.where(torch.isnan(ce_emb), cm.unsqueeze(0), ce_emb)
        parts = [
            x,
            self.adduct_embedder.to(x.device)[batch["adducts"].long()].unsqueeze(1).expand(b, n, -1),
            ce_emb.unsqueeze(1).expand(b, n, -1),
            self.instrument_embedder.to(x.device)[batch["instruments"].long()].unsqueeze(1).expand(b, n, -1),
        ]
        inner, graph_rep = self.root_module({**gi, "x": torch.cat(parts, dim=-1)})
        root_tokens = graph_rep.unsqueeze(1)
        nodes = inner[-1][1:].transpose(0, 1)

        node_mask = torch.arange(n, device=x.device).unsqueeze(0) >= batch["num_atoms"].unsqueeze(1)
        frag_mask = F.pad(node_mask, (1, 0, 0, 0), mode="constant", value=0).bool()
        encoded_form = self.embedder(batch["root_form_vecs"])[:, None, :]
        rt = self.formula_mapper(torch.cat((root_tokens, encoded_form), dim=-1))
        frag_vecs = self.fragment_decoder(rt, nodes, memory_key_padding_mask=frag_mask)
        if self.frag_encoder_layers > 0:
            nl = frag_vecs.shape[0]
            frag_vecs = self.fragment_encoder(frag_vecs.reshape(-1, self.max_breakpoints, self.hidden_size)).reshape(
                nl, b, self.max_breakpoints, self.hidden_size
            )
        frag_card_logits = self.frag_card_mapper(frag_vecs)
        frag_logits = torch.einsum("nbij,bkj->nbik", frag_vecs, nodes)
        return frag_logits, frag_card_logits


def breakpoint_set_loss(
    frag_logits: torch.Tensor,
    frag_card_logits: torch.Tensor,
    num_atoms: torch.Tensor,
    targets: list[dict],
    ref_logits: torch.Tensor | None = None,
    ref_card_logits: torch.Tensor | None = None,
    tau: float = LINSAT_TAU,
    distill_weight: float = 0.25,
    distill_logits: torch.Tensor | None = None,
    distill_card_logits: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Vectorized Hungarian-matched breakpoint set loss across all decoder layers + batched unmatched-slot teacher distillation.

    Computes the full [L, B, S, M_max] cost tensor in one batched GPU pass (1 GPU->CPU transfer per batch
    instead of B synchronous transfers) and computes matched + unmatched distillation losses in one batched GPU pass.
    Optional `distill_logits` / `distill_card_logits` allow evaluating the student distillation term in eval/no-dropout
    mode so step-0 distillation is identically 0.0 even when dropout is active on the training pass.
    """
    L, B, S, N_max = frag_logits.shape
    device = frag_logits.device
    if L > 1:
        lw = torch.full((L,), 0.5, device=device, dtype=torch.float32)
        lw[-1] = 1.0
        lw = lw / lw.sum()
    else:
        lw = torch.ones((1,), device=device, dtype=torch.float32)

    m_counts = [min(len(t["cards"]), S) for t in targets]
    nat_list = num_atoms.detach().cpu().tolist()
    valid_bs = [b for b in range(B) if m_counts[b] > 0 and nat_list[b] > 0]
    if not valid_bs:
        z = frag_logits.sum() * 0.0
        return z, {"frag_match": 0.0, "frag_distill": 0.0, "n_valid": 0}

    M_max = max(m_counts[b] for b in valid_bs)
    t_cards_cpu = torch.zeros((B, M_max), dtype=torch.long)
    t_masks_cpu = torch.zeros((B, M_max, N_max), dtype=torch.float32)
    t_weights_cpu = torch.zeros((B, M_max), dtype=torch.float32)
    for b in valid_bs:
        m_b = m_counts[b]
        nat_b = int(nat_list[b])
        t = targets[b]
        t_cards_cpu[b, :m_b] = t["cards"][:m_b]
        t_masks_cpu[b, :m_b, :nat_b] = t["masks"][:m_b, :nat_b]
        t_weights_cpu[b, :m_b] = t["weights"][:m_b]

    t_cards = t_cards_cpu.to(device, non_blocking=True)
    t_masks = t_masks_cpu.to(device, non_blocking=True)
    t_weights = t_weights_cpu.to(device, non_blocking=True)
    atom_valid = (torch.arange(N_max, device=device)[None, :] < num_atoms[:, None]).float()  # [B, N_max]

    fl = frag_logits / tau                                                # [L, B, S, N_max]
    log_p_card = F.log_softmax(frag_card_logits, dim=-1)                  # [L, B, S, 4]
    card_cost = -torch.gather(
        log_p_card, 3, t_cards[None, :, None, :].expand(L, B, S, M_max)
    )                                                                     # [L, B, S, M_max]

    av4 = atom_valid[None, :, None, :]
    sp_pos = F.softplus(-fl) * av4
    sp_neg = F.softplus(fl) * av4
    pos_sum = torch.einsum("lbsn,bmn->lbsm", sp_pos, t_masks)
    neg_sum = sp_neg.sum(dim=-1, keepdim=True) - torch.einsum("lbsn,bmn->lbsm", sp_neg, t_masks)
    k_denom = t_cards.clamp(min=1).float()[None, :, None, :]
    has_atoms = (t_cards > 0).float()[None, :, None, :]
    atom_cost = ((pos_sum + neg_sum) / k_denom) * has_atoms
    pair_cost = card_cost + atom_cost                                     # [L, B, S, M_max]

    # Single GPU -> CPU transfer for the entire batch
    cost_np = pair_cost.detach().clamp(max=1e4).cpu().numpy()

    # Solve Hungarian assignment for each (l, b) on CPU
    tot_pairs = L * sum(m_counts[b] for b in valid_bs)
    ml_arr = np.empty(tot_pairs, dtype=np.int64)
    mb_arr = np.empty(tot_pairs, dtype=np.int64)
    ms_arr = np.empty(tot_pairs, dtype=np.int64)
    mt_arr = np.empty(tot_pairs, dtype=np.int64)
    unm_np = np.zeros((L, B, S), dtype=np.float32)
    cur = 0
    for b in valid_bs:
        m_b = m_counts[b]
        for l in range(L):
            row_ind, col_ind = linear_sum_assignment(cost_np[l, b, :, :m_b])
            k = len(row_ind)
            ml_arr[cur : cur + k] = l
            mb_arr[cur : cur + k] = b
            ms_arr[cur : cur + k] = row_ind
            mt_arr[cur : cur + k] = col_ind
            cur += k
            if k < S:
                unm_np[l, b, :] = 1.0
                unm_np[l, b, row_ind] = 0.0

    # Single CPU -> GPU transfer + batched matched loss
    ml_t = torch.from_numpy(ml_arr[:cur]).to(device, non_blocking=True)
    mb_t = torch.from_numpy(mb_arr[:cur]).to(device, non_blocking=True)
    ms_t = torch.from_numpy(ms_arr[:cur]).to(device, non_blocking=True)
    mt_t = torch.from_numpy(mt_arr[:cur]).to(device, non_blocking=True)

    w_sum = t_weights.sum(dim=-1).clamp(min=1e-6)  # [B]
    matched_c = pair_cost[ml_t, mb_t, ms_t, mt_t]
    pair_w = lw[ml_t] * (t_weights[mb_t, mt_t] / w_sum[mb_t])
    n_valid = float(len(valid_bs))
    mean_m = (matched_c * pair_w).sum() / n_valid

    # Single batched GPU teacher-distillation kernel across all [L, B, S] unmatched slots
    if distill_weight > 0.0 and ref_logits is not None and ref_card_logits is not None:
        unm_t = torch.from_numpy(unm_np).to(device, non_blocking=True)    # [L, B, S]
        unm_cnt = unm_t.sum(dim=-1)                                       # [L, B]
        has_unm = (unm_cnt > 0).float()
        d_fl = (distill_logits / tau) if distill_logits is not None else fl
        d_log_p_card = (
            F.log_softmax(distill_card_logits, dim=-1) if distill_card_logits is not None else log_p_card
        )
        log_p_ref = F.log_softmax(ref_card_logits, dim=-1)
        kl_slot = F.kl_div(d_log_p_card, log_p_ref, reduction="none", log_target=True).sum(dim=-1).clamp(min=0.0)
        mse_slot = (((torch.sigmoid(d_fl) - torch.sigmoid(ref_logits / tau)) ** 2) * av4).sum(dim=-1)
        dist_lb = ((kl_slot + mse_slot) * unm_t).sum(dim=-1) / unm_cnt.clamp(min=1.0)
        mean_d = (dist_lb * has_unm * lw[:, None]).sum() / n_valid
    else:
        mean_d = frag_logits.sum() * 0.0

    return mean_m + distill_weight * mean_d, {
        "frag_match": float(mean_m.detach().item()),
        "frag_distill": float(mean_d.detach().item()),
        "n_valid": int(len(valid_bs)),
    }


def compute_stage2_frag_loss(
    net: TrainableGLACIER,
    batch: dict,
    prop: dict,
    bp_targets: list[dict],
    teacher: FrozenFragmentTeacher | None,
    tau: float = LINSAT_TAU,
    distill_weight: float = 0.25,
    anchor_eval_mode: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute Stage 2 breakpoint loss + teacher distillation, optionally evaluating the student anchor pass in eval mode."""
    ref_fl = ref_fc = None
    distill_fl = distill_fc = None
    if teacher is not None and distill_weight > 0.0:
        ref_fl, ref_fc = teacher(batch)
        if anchor_eval_mode:
            prev_modes = [(m, m.training) for m in net.modules()]
            try:
                for name in ("root_module", "formula_mapper", "fragment_decoder", "fragment_encoder", "frag_card_mapper"):
                    mod = getattr(net, name, None)
                    if isinstance(mod, torch.nn.Module):
                        mod.eval()
                eval_rt, eval_nodes = net._embed(batch, net.root_module, append_is_timstof=False)
                eval_pred = net.breakpoint_forward(eval_nodes, eval_rt, batch["num_atoms"], batch["root_form_vecs"])
            finally:
                for m, was in prev_modes:
                    m.train(was)
            distill_fl = eval_pred["frag_logits"]
            distill_fc = eval_pred["frag_card_logits"]
    return breakpoint_set_loss(
        prop["frag_logits"],
        prop["frag_card_logits"],
        batch["num_atoms"],
        bp_targets,
        ref_logits=ref_fl,
        ref_card_logits=ref_fc,
        tau=tau,
        distill_weight=distill_weight,
        distill_logits=distill_fl,
        distill_card_logits=distill_fc,
    )


def split_stage2_param_groups(net: TrainableGLACIER) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    """Return disjoint `(frag_params, inten_params)` lists of trainable parameters for independent gradient clipping."""
    from pipeline.glacier.timstof import FRAGMENT_STAGE, INTENSITY_STAGE

    frag_params: list[torch.nn.Parameter] = []
    inten_params: list[torch.nn.Parameter] = []
    seen: set[int] = set()
    for name, p in net.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        top = name.split(".")[0]
        if top in FRAGMENT_STAGE:
            frag_params.append(p)
        elif top in INTENSITY_STAGE:
            inten_params.append(p)
        else:
            raise RuntimeError(f"trainable parameter {name!r} is neither in FRAGMENT_STAGE nor INTENSITY_STAGE")
    return frag_params, inten_params


def clip_stage2_grad_norms(
    frag_params: list[torch.nn.Parameter],
    inten_params: list[torch.nn.Parameter],
    frag_max_norm: float = 1.0,
    inten_max_norm: float = 1.0,
) -> dict[str, float]:
    """Clip fragment-stage and intensity-stage parameter groups independently and return pre-clip norms & clip flags."""
    fmax = float(frag_max_norm)
    imax = float(inten_max_norm)
    if math.isnan(fmax) or fmax <= 0.0:
        raise ValueError(f"frag_max_norm must be > 0, got {frag_max_norm}")
    if math.isnan(imax) or imax <= 0.0:
        raise ValueError(f"inten_max_norm must be > 0, got {inten_max_norm}")
    gn_frag = float(torch.nn.utils.clip_grad_norm_(frag_params, fmax).item()) if frag_params else 0.0
    gn_inten = float(torch.nn.utils.clip_grad_norm_(inten_params, imax).item()) if inten_params else 0.0
    return {
        "grad_norm_frag": gn_frag,
        "grad_norm_inten": gn_inten,
        "clipped_frag": 1.0 if gn_frag > fmax else 0.0,
        "clipped_inten": 1.0 if gn_inten > imax else 0.0,
    }


# ------------------------------------------------------------------------------------------------ dataset & sampling


def compute_stage2_draw_weights(
    df: pd.DataFrame,
    timstof_share: float = 0.35,
    cho_weight: float = 5.0,
    large_weight: float = 2.0,
    np_weight: float = 1.5,
) -> np.ndarray:
    """Per-molecule balanced draw weights upsampling C,H,O and large (>30 heavy atom) natural products while capping enveda-180."""
    _, mol_inv = np.unique(df["molecule_key"].to_numpy(), return_inverse=True)
    per_mol = np.bincount(mol_inv)
    cho = df["cho_only"].to_numpy(dtype=bool)
    large = df["heavy_atoms"].to_numpy() > 30
    libs = df["ingest_lib"].astype(str).to_numpy()
    is_tims = libs == "enveda-180"
    is_np = np.isin(libs, list(S1.NP_LIBS)) & (~is_tims)
    w = np.ones(len(df), dtype=np.float64)
    w *= np.where(cho, cho_weight, 1.0)
    w *= np.where(large & (~is_tims), large_weight, 1.0)
    w *= np.where(is_np, np_weight, 1.0)
    w /= per_mol[mol_inv]
    if is_tims.any() and (~is_tims).any():
        w[is_tims] *= timstof_share / w[is_tims].sum()
        w[~is_tims] *= (1.0 - timstof_share) / w[~is_tims].sum()
    return w / w.sum()


class CompactLabelStore:
    """Flat contiguous uint8/int64 numpy store for Stage 2 breakpoint labels (zero Python dict COW bloat across DataLoader forks)."""

    def __init__(
        self,
        row_to_pos: np.ndarray,
        bp_off: np.ndarray,
        atom_off: np.ndarray,
        cards_flat: np.ndarray,
        atoms_flat: np.ndarray,
        weights_flat: np.ndarray,
    ):
        self.row_to_pos = row_to_pos
        self.bp_off = bp_off
        self.atom_off = atom_off
        self.cards_flat = cards_flat
        self.atoms_flat = atoms_flat
        self.weights_flat = weights_flat

    def get(self, row_idx: int):
        if row_idx < 0 or row_idx >= len(self.row_to_pos):
            return None
        pos = int(self.row_to_pos[row_idx])
        if pos < 0:
            return None
        b0, b1 = int(self.bp_off[pos]), int(self.bp_off[pos + 1])
        a0, a1 = int(self.atom_off[pos]), int(self.atom_off[pos + 1])
        return self.cards_flat[b0:b1], self.atoms_flat[a0:a1], self.weights_flat[b0:b1]


def load_label_store(labels_path: Path, df: pd.DataFrame, max_mol_extra: int = 20) -> tuple[CompactLabelStore, CompactLabelStore, np.ndarray]:
    """Load compact Stage 2 breakpoint labels into flat contiguous numpy arrays + within-TRAIN-only per-molecule union.

    NEVER mixes val rows into train molecule unions (zero split leakage).
    """
    import pyarrow.parquet as pq

    tbl = pq.read_table(labels_path, columns=["row_idx", "bp_cards", "bp_atoms", "bp_weights"])
    row_idx_arr = tbl["row_idx"].to_numpy(zero_copy_only=False).astype(np.int64)
    # Extract pyarrow ListArray value/offset buffers directly (zero Python loop over 688k rows!)
    cards_col = tbl["bp_cards"].combine_chunks()
    atoms_col = tbl["bp_atoms"].combine_chunks()
    weights_col = tbl["bp_weights"].combine_chunks()

    bp_off = np.asarray(cards_col.offsets.to_numpy(zero_copy_only=False), dtype=np.int64)
    atom_off = np.asarray(atoms_col.offsets.to_numpy(zero_copy_only=False), dtype=np.int64)
    cards_flat = np.asarray(cards_col.values.to_numpy(zero_copy_only=False), dtype=np.uint8)
    atoms_flat = np.asarray(atoms_col.values.to_numpy(zero_copy_only=False), dtype=np.uint8)
    weights_flat = np.asarray(weights_col.values.to_numpy(zero_copy_only=False), dtype=np.uint8)

    n_df = len(df)
    row_to_pos = np.full(n_df, -1, dtype=np.int32)
    valid_r = (row_idx_arr >= 0) & (row_idx_arr < n_df)
    row_to_pos[row_idx_arr[valid_r]] = np.flatnonzero(valid_r).astype(np.int32)
    row_store = CompactLabelStore(row_to_pos, bp_off, atom_off, cards_flat, atoms_flat, weights_flat)

    # Build within-TRAIN-only multi-energy union per molecule_key, packed into a second CompactLabelStore!
    splits = df["split"].to_numpy()
    mkeys = df["molecule_key"].to_numpy()
    _, mol_id_arr = np.unique(mkeys, return_inverse=True)
    n_mols = int(mol_id_arr.max()) + 1 if len(mol_id_arr) else 0
    # Identify molecules that have >= 2 train spectra (single-spectrum molecules need no extra union!)
    tr_mask = (splits == "train") & (row_to_pos >= 0)
    tr_rows = np.flatnonzero(tr_mask)
    mol_counts = np.bincount(mol_id_arr[tr_rows], minlength=n_mols)
    multi_rows = tr_rows[mol_counts[mol_id_arr[tr_rows]] >= 2]

    mol_bp_agg: dict[int, dict[tuple[int, ...], int]] = {}
    for ri in multi_rows:
        pos = int(row_to_pos[ri])
        mid = int(mol_id_arr[ri])
        d = mol_bp_agg.setdefault(mid, {})
        b0, b1 = int(bp_off[pos]), int(bp_off[pos + 1])
        a_cur = int(atom_off[pos])
        for p in range(b0, b1):
            c_i = int(cards_flat[p])
            w_i = int(weights_flat[p])
            if c_i > 0:
                key = tuple(int(atoms_flat[a_cur + j]) for j in range(c_i))
                prev = d.get(key, 0)
                if w_i > prev:
                    d[key] = w_i
            a_cur += c_i

    mol_to_pos = np.full(n_mols, -1, dtype=np.int32)
    u_bp_off = [0]
    u_atom_off = [0]
    u_cards, u_atoms, u_weights = [], [], []
    for mpos, (mid, d) in enumerate(mol_bp_agg.items()):
        mol_to_pos[mid] = mpos
        items = sorted(d.items(), key=lambda kv: (-kv[1], len(kv[0]), kv[0]))[:max_mol_extra]
        for key, w_i in items:
            u_cards.append(len(key))
            u_weights.append(w_i)
            u_atoms.extend(key)
        u_bp_off.append(len(u_cards))
        u_atom_off.append(len(u_atoms))

    mol_store = CompactLabelStore(
        mol_to_pos,
        np.asarray(u_bp_off, dtype=np.int64),
        np.asarray(u_atom_off, dtype=np.int64),
        np.asarray(u_cards, dtype=np.uint8),
        np.asarray(u_atoms, dtype=np.uint8),
        np.asarray(u_weights, dtype=np.uint8),
    )
    return row_store, mol_store, mol_id_arr.astype(np.int32)


def _unpack_targets(
    row_idx: int,
    mol_id: int,
    nat: int,
    row_store: CompactLabelStore,
    mol_store: CompactLabelStore | None,
    use_mol_union: bool,
    max_targets: int = MAX_STAGE2_TARGETS,
) -> dict:
    """Build `(cards, masks, weights)` tensors for one training spectrum."""
    seen: set[tuple[int, ...]] = set()
    cards_l: list[int] = []
    atoms_l: list[tuple[int, ...]] = []
    weights_l: list[float] = []

    rec = row_store.get(row_idx)
    if rec is not None:
        cards, atoms, weights = rec
        off = 0
        for c, w in zip(cards, weights):
            c_i = int(c)
            key = tuple(int(atoms[off + j]) for j in range(c_i))
            off += c_i
            if key in seen or any(a >= nat for a in key):
                continue
            seen.add(key)
            cards_l.append(c_i)
            atoms_l.append(key)
            weights_l.append(1.0 + 2.0 * (float(w) / 255.0))
            if len(cards_l) >= max_targets:
                break

    if () not in seen:
        seen.add(())
        cards_l.insert(0, 0)
        atoms_l.insert(0, ())
        weights_l.insert(0, 1.5)

    if use_mol_union and mol_store is not None and len(cards_l) < max_targets:
        mrec = mol_store.get(mol_id)
        if mrec is not None:
            mcards, matoms, mweights = mrec
            off = 0
            for c, w in zip(mcards, mweights):
                c_i = int(c)
                key = tuple(int(matoms[off + j]) for j in range(c_i))
                off += c_i
                if key in seen or any(a >= nat for a in key):
                    continue
                seen.add(key)
                cards_l.append(c_i)
                atoms_l.append(key)
                weights_l.append(0.5 + 0.5 * (float(w) / 255.0))
                if len(cards_l) >= max_targets:
                    break

    M = len(cards_l)
    masks = torch.zeros((M, nat), dtype=torch.float32)
    for m, key in enumerate(atoms_l):
        for a in key:
            masks[m, a] = 1.0
    return {
        "cards": torch.tensor(cards_l, dtype=torch.long),
        "masks": masks,
        "weights": torch.tensor(weights_l, dtype=torch.float32),
    }


class Stage2BatchDataset(torch.utils.data.Dataset):
    """On-the-fly CPU Graphormer featurization + compact flat Stage 2 breakpoint targets."""

    def __init__(
        self,
        table_dir: Path,
        batches: list[np.ndarray],
        smiles: np.ndarray,
        mol_ids: np.ndarray,
        instruments: np.ndarray,
        energies: np.ndarray,
        precursor_mz: np.ndarray,
        cut_precursor: bool,
        inten_instruments: tuple[str, ...],
        row_store: CompactLabelStore | None = None,
        mol_store: CompactLabelStore | None = None,
        use_mol_union: bool = True,
        cache_max_mols: int = 4000,
    ):
        self.table_dir = Path(table_dir)
        self.batches = batches
        self.smiles = smiles
        self.mol_ids = mol_ids
        self.instruments = instruments
        self.energies = energies
        self.precursor_mz = precursor_mz
        self.cut_precursor = bool(cut_precursor)
        self.inten_instruments = tuple(inten_instruments)
        self.row_store = row_store
        self.mol_store = mol_store
        self.use_mol_union = bool(use_mol_union)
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
        feats, en_list, inst_list, kept_rows = [], [], [], []
        cuts, tgt_mzs, tgt_ws = [], [], []
        bp_targets = [] if self.row_store is not None else None

        for r in rows_in:
            r = int(r)
            s = str(self.smiles[r])
            f = self._feat(s)
            if f is None:
                continue
            a, b = int(self._off[r]), int(self._off[r + 1])
            pmz = float(self.precursor_mz[r])
            mz = np.asarray(self._mz[a:b], dtype=np.float64)
            it = np.asarray(self._it[a:b], dtype=np.float64)
            if self.cut_precursor:
                cut = min(pmz - C.TERM_BELOW_PRECURSOR, S1.UPPER - 1e-6)
                m = mz <= cut
                mz, it = mz[m], it[m]
            else:
                cut = min(pmz + C.FULL_ABOVE_PRECURSOR, S1.UPPER - 1e-6)
            if len(mz) == 0:
                continue
            w = np.sqrt(np.clip(it, 0.0, None))
            nw = float(np.linalg.norm(w))
            if nw <= 0.0:
                continue
            w = (w / nw).astype(np.float32)

            feats.append(f)
            en_list.append(float(self.energies[r]))
            inst_list.append(str(self.instruments[r]))
            kept_rows.append(r)
            cuts.append(cut)
            tgt_mzs.append(mz)
            tgt_ws.append(w)
            if bp_targets is not None:
                nat = int(f["g"]["num_atoms"])
                bp_targets.append(
                    _unpack_targets(r, int(self.mol_ids[r]), nat, self.row_store, self.mol_store, self.use_mol_union)
                )

        if not kept_rows:
            return None
        n = len(kept_rows)
        batch = prepare(feats, en_list, ["[M+H]+"] * n, inst_list, self.inten_instruments)
        tgt_bin = torch.zeros((n, S1.MAX_PEAKS), dtype=torch.long)
        tgt_w = torch.zeros((n, S1.MAX_PEAKS), dtype=torch.float32)
        for j, (mz, w) in enumerate(zip(tgt_mzs, tgt_ws)):
            k = min(len(mz), S1.MAX_PEAKS)
            tgt_bin[j, :k] = torch.from_numpy(np.floor(mz[:k] * S1.SCALE).astype(np.int64) + 1)
            tgt_w[j, :k] = torch.from_numpy(w[:k])
        cut_bin = torch.tensor([int(math.floor(c * S1.SCALE)) + 1 for c in cuts], dtype=torch.long)
        return {
            "batch": batch,
            "rows": torch.tensor(kept_rows, dtype=torch.long),
            "tgt_bin": tgt_bin,
            "tgt_w": tgt_w,
            "cut_bin": cut_bin,
            "bp_targets": bp_targets,
        }


# ------------------------------------------------------------------------------------------------ validation


@torch.no_grad()
def evaluate_validation_stage2(
    net: TrainableGLACIER,
    val_loader,
    df_all: pd.DataFrame,
    peaks_mz: np.ndarray,
    peaks_it: np.ndarray,
    offsets: np.ndarray,
    device: str,
    selection_weights: tuple[float, float, float] = (0.45, 0.40, 0.15),
) -> dict:
    """Evaluate strictly on the 2% held-out validation split: cosines + fragment coverage + fragment counts."""
    net.dropout_joint(False, False)
    t0 = time.time()
    loss_sum = 0.0
    n_tot = 0
    row_records = []
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*nested tensors is in prototype.*")
        for item in val_loader:
            if item is None:
                continue
            batch = to_device(item["batch"], device)
            cut_bin = item["cut_bin"].to(device, non_blocking=True)
            tgt_bin = item["tgt_bin"].to(device, non_blocking=True)
            tgt_w = item["tgt_w"].to(device, non_blocking=True)
            prop = net.proposals(batch)
            masses, inten, valid_pos, counts = net.spectrum_rows(batch, prop=prop)
            losses = S1.spectrum_loss(masses, inten, valid_pos, cut_bin, tgt_bin, tgt_w)
            loss_sum += float(losses.sum().item())
            n_tot += len(losses)

            # Valid candidate masses for exact fragment coverage tracking on val
            cand_m_list = net.valid_candidate_masses(batch, prop=prop, extra_losses=net.losses)

            rows_cpu = item["rows"].tolist()
            counts_cpu = counts.detach().cpu().tolist()
            m_cpu = masses.detach().cpu()
            i_cpu = inten.detach().cpu()
            l_cpu = losses.detach().cpu().tolist()
            for j, r in enumerate(rows_cpu):
                smz, sit = merged(net, m_cpu[j], i_cpu[j], counts_cpu[j])
                a, b = int(offsets[r]), int(offsets[r + 1])
                pmz = float(df_all["precursor_mz"].iat[r])
                rmz = np.asarray(peaks_mz[a:b], dtype=np.float64)
                rit = np.asarray(peaks_it[a:b], dtype=np.float64)
                fv = C.full_cleaned_peaks(rmz, rit, pmz)
                cos_full = C.cosine_against_sim(fv[0], fv[1], fv[2], smz, sit) if fv is not None else float("nan")
                tv = C.term_peaks(rmz, rit, pmz, "[M+H]+")
                if tv is not None:
                    t_cut, t_mz, t_w, t_it = tv
                    cos_term = C.cosine_against_sim(t_cut, t_mz, t_w, smz, sit)
                    cm = cand_m_list[j]
                    frag_cov = C.coverage_forward(t_mz, t_it, cm[cm <= t_cut])
                else:
                    cos_term = float("nan")
                    frag_cov = float("nan")
                row_records.append((
                    str(df_all["molecule_key"].iat[r]),
                    str(df_all["ingest_lib"].iat[r]),
                    bool(df_all["cho_only"].iat[r]),
                    int(df_all["heavy_atoms"].iat[r]),
                    int(counts_cpu[j]),
                    float(l_cpu[j]),
                    cos_full,
                    cos_term,
                    frag_cov,
                ))
    net.dropout_joint(True, True)
    if not row_records:
        return {"n_spectra": 0, "n_molecules": 0, "seconds": round(time.time() - t0, 1)}
    vdf = pd.DataFrame(
        row_records,
        columns=["molecule_key", "ingest_lib", "cho_only", "heavy_atoms", "n_frags", "loss", "cos_full", "cos_term", "frag_cov"],
    )
    mol_agg = vdf.groupby("molecule_key", as_index=False).agg(
        loss=("loss", "mean"),
        cos_full=("cos_full", "mean"),
        cos_term=("cos_term", "mean"),
        frag_cov=("frag_cov", "mean"),
        n_frags=("n_frags", "mean"),
        cho_only=("cho_only", "first"),
        heavy_atoms=("heavy_atoms", "first"),
        is_enveda180=("ingest_lib", lambda x: (x == "enveda-180").any()),
    )
    m_env = mol_agg["is_enveda180"]
    m_cho = mol_agg["cho_only"]
    m_chol = m_cho & (mol_agg["heavy_atoms"] > 30)
    m_oth = ~m_env

    env_ct = float(mol_agg.loc[m_env, "cos_term"].mean()) if m_env.any() else float("nan")
    oth_ct = float(mol_agg.loc[m_oth, "cos_term"].mean()) if m_oth.any() else float("nan")
    cho_ct = float(mol_agg.loc[m_cho, "cos_term"].mean()) if m_cho.any() else float("nan")
    chol_ct = float(mol_agg.loc[m_chol, "cos_term"].mean()) if m_chol.any() else float("nan")
    balanced = S1.compute_balanced_score(env_ct, oth_ct, cho_ct, float(mol_agg["cos_term"].mean()), weights=selection_weights)

    return {
        "n_spectra": int(n_tot),
        "n_molecules": int(len(mol_agg)),
        "val_loss_spec": round(loss_sum / max(n_tot, 1), 6),
        "val_loss_mol": round(float(mol_agg["loss"].mean()), 6),
        "cos_full_mol": round(float(mol_agg["cos_full"].mean()), 6),
        "cos_term_mol": round(float(mol_agg["cos_term"].mean()), 6),
        "balanced_score": round(float(balanced), 6),
        "enveda180_cos_term": round(env_ct, 6) if np.isfinite(env_ct) else None,
        "other_cos_term": round(oth_ct, 6) if np.isfinite(oth_ct) else None,
        "cho_cos_term": round(cho_ct, 6) if np.isfinite(cho_ct) else None,
        "cho_large_cos_term": round(chol_ct, 6) if np.isfinite(chol_ct) else None,
        "frag_cov_all": round(float(mol_agg["frag_cov"].mean()), 5),
        "frag_cov_cho": round(float(mol_agg.loc[m_cho, "frag_cov"].mean()), 5) if m_cho.any() else None,
        "frag_cov_cho_large": round(float(mol_agg.loc[m_chol, "frag_cov"].mean()), 5) if m_chol.any() else None,
        "mean_n_frags": round(float(mol_agg["n_frags"].mean()), 2),
        "seconds": round(time.time() - t0, 1),
    }


def make_stage2_optimizer(
    net: TrainableGLACIER,
    frag_enc_lr: float,
    frag_dec_lr: float,
    inten_enc_lr: float,
    inten_dec_lr: float,
    gate_lr: float,
    weight_decay: float,
    freeze_frag_encoder: bool = False,
):
    """Build AdamW with differential learning rates for fragment encoder/decoder and intensity encoder/decoder."""
    gmap = net.trainable_joint(frag_encoder=not freeze_frag_encoder, inten_encoder=True)
    lr_by_group = {
        "frag_encoder": frag_enc_lr,
        "frag_decoder": frag_dec_lr,
        "inten_encoder": inten_enc_lr,
        "inten_decoder": inten_dec_lr,
        "gate": gate_lr,
    }
    param_to_name = {id(p): n for n, p in net.named_parameters()}
    opt_groups = []
    all_params = []
    for gname, plist in gmap.items():
        if not plist:
            continue
        all_params.extend(plist)
        lr = lr_by_group[gname]
        if gname == "gate":
            opt_groups.append({"params": plist, "lr": lr, "weight_decay": 0.0, "group_name": gname})
            continue
        dec, nodec = [], []
        for p in plist:
            nm = param_to_name[id(p)]
            if p.ndim <= 1 or nm.endswith(".bias") or "norm" in nm.lower():
                nodec.append(p)
            else:
                dec.append(p)
        if dec:
            opt_groups.append({"params": dec, "lr": lr, "weight_decay": weight_decay, "group_name": gname})
        if nodec:
            opt_groups.append({"params": nodec, "lr": lr, "weight_decay": 0.0, "group_name": gname})
    return torch.optim.AdamW(opt_groups), all_params


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--table", default=str(C.TABLE_DIR))
    ap.add_argument("--labels", default=str(STAGE2_DIR / "labels" / "labels.parquet"))
    ap.add_argument("--out-root", default=str(STAGE2_DIR))
    ap.add_argument("--init", required=True, help="converged Stage 1 checkpoint (also used as frozen teacher anchor)")
    ap.add_argument("--teacher-ckpt", default=None, help="explicit frozen teacher checkpoint (defaults to --init)")
    ap.add_argument("--resume", default=None, help="resume from a Stage 2 run directory containing train_state.pt")
    ap.add_argument("--cut-precursor", action="store_true")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--stop-step", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--frag-enc-lr", type=float, default=1e-5)
    ap.add_argument("--frag-dec-lr", type=float, default=3e-5)
    ap.add_argument("--inten-enc-lr", type=float, default=1e-5)
    ap.add_argument("--inten-dec-lr", type=float, default=3e-5)
    ap.add_argument("--gate-lr", type=float, default=2e-3)
    ap.add_argument("--frag-weight", type=float, default=0.1)
    ap.add_argument("--distill-weight", type=float, default=0.25)
    ap.add_argument("--tau", type=float, default=LINSAT_TAU)
    ap.add_argument("--freeze-frag-encoder", action="store_true")
    ap.add_argument("--no-mol-union", action="store_true")
    ap.add_argument("--anchor-eval-mode", action="store_true", help="compute student teacher-distillation logits in eval (no-dropout) mode so step-0 distill is 0.0")
    ap.add_argument("--frag-grad-clip", type=float, default=1.0, help="gradient clip max norm for fragment stage")
    ap.add_argument("--inten-grad-clip", type=float, default=1.0, help="gradient clip max norm for intensity stage")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--min-lr-ratio", type=float, default=0.01, help="cosine LR decay floor as fraction of base LR")
    ap.add_argument("--scale-microbatch-loss", action="store_true", default=True, help="scale microbatch loss by len(batch)/batch to eliminate size-bucket distortion")
    ap.add_argument("--no-scale-microbatch-loss", dest="scale_microbatch_loss", action="store_false")
    ap.add_argument("--selection-smooth-window", type=int, default=2, help="rolling-mean eval window for checkpoint selection (1 = raw)")
    ap.add_argument("--keep-top-k", type=int, default=3, help="retain top-K validation checkpoints on disk (0 = disabled)")
    ap.add_argument("--selection-weights", nargs=3, type=float, default=[0.45, 0.40, 0.15], metavar=("W_ENV", "W_OTH", "W_CHO"))
    ap.add_argument("--timstof-share", type=float, default=0.35)
    ap.add_argument("--cho-weight", type=float, default=5.0)
    ap.add_argument("--large-weight", type=float, default=2.0)
    ap.add_argument("--np-weight", type=float, default=1.5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--val-limit", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    warnings.filterwarnings("ignore", message=".*nested tensors is in prototype.*")
    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    if torch.cuda.is_available():
        # Match Stage 1 training: enable TF32 on Ada/Ampere GPUs for ~1.8x faster fp32 matmuls
        # (TF32 remains disabled in simulate_gpu.py for exact GPU-CPU parity)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    table_dir = Path(args.table)
    out = Path(args.out_root) / args.name
    out.mkdir(parents=True, exist_ok=True)

    with lock(out):
        C.write_json(vars(args), out / "config.json")
        df = pd.read_parquet(table_dir / "spectra.parquet")
        peaks_mz = np.load(table_dir / "peaks_mz.npy", mmap_mode="r")
        peaks_it = np.load(table_dir / "peaks_it.npy", mmap_mode="r")
        offsets = np.load(table_dir / "offsets.npy")

        C.log(f"Loading Stage 2 breakpoint labels from {args.labels}...")
        row_store, mol_store, mol_ids = load_label_store(Path(args.labels), df)
        labelled_mask = row_store.row_to_pos >= 0

        peak_col = "n_peaks_frag" if args.cut_precursor else "n_peaks_full"
        valid_rows = (df[peak_col] > 0).to_numpy()
        train_mask = (df["split"] == "train").to_numpy() & valid_rows & labelled_mask
        val_mask = (df["split"] == "val").to_numpy() & valid_rows
        train_idx = np.flatnonzero(train_mask)
        val_idx = np.flatnonzero(val_mask)
        if args.val_limit > 0 and len(val_idx) > args.val_limit:
            rng_v = np.random.default_rng(args.seed)
            val_idx = np.sort(rng_v.choice(val_idx, size=args.val_limit, replace=False))

        train_df = df.iloc[train_idx].reset_index(drop=True)
        probs = compute_stage2_draw_weights(
            train_df, args.timstof_share, args.cho_weight, args.large_weight, args.np_weight
        )
        train_batches = S1.build_size_bucketed_plan(
            train_idx, train_df["heavy_atoms"].to_numpy(), probs, args.steps, args.batch, args.seed
        )
        val_batches = S1.build_eval_batches(val_idx, df["heavy_atoms"].to_numpy()[val_idx], args.batch)

        bucket_weights = S1.effective_bucket_weights(
            train_batches, df["heavy_atoms"].to_numpy(), args.batch, S1.SIZE_BUCKETS, scale_microbatch=args.scale_microbatch_loss
        )
        C.log(
            f"Stage 2 {args.name}: device={args.device}, train_rows={len(train_idx):,} ({train_df['molecule_key'].nunique():,} mols), "
            f"val_rows={len(val_idx):,} ({df.iloc[val_idx]['molecule_key'].nunique():,} mols), "
            f"enveda180_draw={probs[train_df['ingest_lib'] == 'enveda-180'].sum():.3f}, "
            f"cho_draw={probs[train_df['cho_only']].sum():.3f}, large_draw={probs[train_df['heavy_atoms'] > 30].sum():.3f}, "
            f"scale_mb={args.scale_microbatch_loss}, anchor_eval={args.anchor_eval_mode}, min_lr_ratio={args.min_lr_ratio}"
        )
        C.log(f"Effective size-bucket weights: {json.dumps(bucket_weights)}")

        # Load model and immutable frozen teacher anchor
        start_step = 0
        best_balanced = -1e9
        best_overall = -1e9
        resume_state = None
        teacher_ckpt_path = args.teacher_ckpt or args.init
        if args.resume:
            rpath = Path(args.resume) / "train_state.pt" if Path(args.resume).is_dir() else Path(args.resume)
            resume_state = torch.load(rpath, map_location="cpu", weights_only=False)
            net = TrainableGLACIER.load(resume_state["model_path"], device=args.device)
            start_step = int(resume_state["step"])
            best_balanced = float(resume_state["best_balanced"])
            best_overall = float(resume_state.get("best_overall", -1e9))
            teacher_ckpt_path = args.teacher_ckpt or resume_state.get("teacher_path", args.init)
            C.log(f"Resumed {args.name} from step {start_step} (best_balanced={best_balanced:.6f}, teacher={teacher_ckpt_path})")
        else:
            net = TrainableGLACIER.load(args.init, device=args.device)

        teacher = None
        if args.distill_weight > 0.0:
            t_src = TrainableGLACIER.load(teacher_ckpt_path, device="cpu")
            teacher = FrozenFragmentTeacher(t_src).to(args.device)
            del t_src

        sm_arr = df["glacier_smiles"].to_numpy()
        inst_arr = df["instrument_class"].astype(str).to_numpy()
        en_arr = df["energy"].to_numpy(dtype=np.float64)
        pmz_arr = df["precursor_mz"].to_numpy(dtype=np.float64)
        cho_arr = df["cho_only"].to_numpy(dtype=bool)

        stop_target = args.stop_step if args.stop_step > 0 else args.steps
        remaining_batches = train_batches[start_step:stop_target]
        train_ds = Stage2BatchDataset(
            table_dir, remaining_batches, sm_arr, mol_ids, inst_arr, en_arr, pmz_arr,
            args.cut_precursor, net.inten_instruments,
            row_store=row_store, mol_store=mol_store, use_mol_union=not args.no_mol_union,
        )
        val_ds = Stage2BatchDataset(
            table_dir, val_batches, sm_arr, mol_ids, inst_arr, en_arr, pmz_arr,
            args.cut_precursor, net.inten_instruments, row_store=None,
        )
        pin_mem = args.device.startswith("cuda") and torch.cuda.is_available()
        train_loader = torch.utils.data.DataLoader(
            train_ds, batch_size=None, shuffle=False, num_workers=args.workers,
            prefetch_factor=4 if args.workers else None, persistent_workers=bool(args.workers),
            pin_memory=pin_mem,
        )
        val_loader = torch.utils.data.DataLoader(
            val_ds, batch_size=None, shuffle=False, num_workers=args.workers,
            prefetch_factor=2 if args.workers else None, persistent_workers=False,
            pin_memory=pin_mem,
        )

        opt, params = make_stage2_optimizer(
            net,
            frag_enc_lr=args.frag_enc_lr,
            frag_dec_lr=args.frag_dec_lr,
            inten_enc_lr=args.inten_enc_lr,
            inten_dec_lr=args.inten_dec_lr,
            gate_lr=args.gate_lr,
            weight_decay=args.weight_decay,
            freeze_frag_encoder=args.freeze_frag_encoder,
        )
        frag_params, inten_params = split_stage2_param_groups(net)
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

        C.log(
            f"Stage 2 trainable params: {sum(p.numel() for p in params):,} "
            f"(frag={sum(p.numel() for p in frag_params):,}, inten={sum(p.numel() for p in inten_params):,}) | "
            f"losses={list(net.losses)} | own_encoder={net.own_encoder} | frag_w={args.frag_weight} | "
            f"distill_w={args.distill_weight} | tau={args.tau} | sel_weights={sel_weights}"
        )
        net.dropout_joint(True, True)
        log_path = out / "log.jsonl"
        t0 = time.time()

        def write_log(rec: dict) -> None:
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

        if start_step == 0:
            vres = evaluate_validation_stage2(
                net, val_loader, df, peaks_mz, peaks_it, offsets, args.device, selection_weights=sel_weights
            )
            best_balanced = float(vres["balanced_score"]) if np.isfinite(vres.get("balanced_score", float("nan"))) else -1e9
            best_overall = float(vres["cos_term_mol"]) if np.isfinite(vres.get("cos_term_mol", float("nan"))) else -1e9
            C.log(f"step 0 val: {json.dumps(vres)}")
            write_log({"step": 0, "seconds": round(time.time() - t0, 1), "val": vres, "bucket_weights": bucket_weights})
            meta0 = {"step": 0, "val": vres, "config": vars(args)}
            net.save(out / "step_0.pt", meta0)
            net.save(out / "best.pt", meta0)
            net.save(out / "best_overall.pt", meta0)

        run_spec, run_cho, run_fm, run_fd, n_all, n_cho, n_steps = 0.0, 0.0, 0.0, 0.0, 0, 0, 0
        run_gn_frag = run_gn_inten = run_clip_frag = run_clip_inten = 0.0
        t_last = time.time()

        for offset_step, item in enumerate(train_loader, start=1):
            step = start_step + offset_step
            if item is None:
                continue
            sc = S1.lr_scale(step, args.warmup, args.steps, min_lr_ratio=args.min_lr_ratio)
            for g, b in zip(opt.param_groups, base_lrs):
                g["lr"] = b * sc

            batch = to_device(item["batch"], args.device)
            cut_bin = item["cut_bin"].to(args.device, non_blocking=True)
            tgt_bin = item["tgt_bin"].to(args.device, non_blocking=True)
            tgt_w = item["tgt_w"].to(args.device, non_blocking=True)

            # Differentiable fragment proposals + model's own discrete fragments (NO full teacher forcing!)
            prop = net.proposals_with_logits(batch)
            masses, inten, valid_pos, _ = net.spectrum_rows(batch, prop=prop)
            spec_losses = S1.spectrum_loss(masses, inten, valid_pos, cut_bin, tgt_bin, tgt_w)
            spec_mb_scale = S1.microbatch_loss_scale(len(spec_losses), args.batch, grad_accum=1, enabled=args.scale_microbatch_loss)
            spec_loss = spec_losses.mean() * spec_mb_scale

            frag_loss_raw, fparts = compute_stage2_frag_loss(
                net,
                batch,
                prop,
                item["bp_targets"],
                teacher,
                tau=args.tau,
                distill_weight=args.distill_weight,
                anchor_eval_mode=args.anchor_eval_mode,
            )
            frag_mb_scale = S1.microbatch_loss_scale(
                int(fparts.get("n_valid", len(spec_losses))), args.batch, grad_accum=1, enabled=args.scale_microbatch_loss
            )
            loss = spec_loss + args.frag_weight * (frag_loss_raw * frag_mb_scale)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            clip_info = clip_stage2_grad_norms(
                frag_params, inten_params, frag_max_norm=args.frag_grad_clip, inten_max_norm=args.inten_grad_clip
            )
            opt.step()
            net.clamp_gates_()

            with torch.no_grad():
                l_cpu = spec_losses.detach().cpu().numpy()
                r_cpu = item["rows"].numpy()
                is_cho = cho_arr[r_cpu]
                run_spec += float(l_cpu.sum())
                n_all += len(l_cpu)
                run_fm += fparts["frag_match"]
                run_fd += fparts["frag_distill"]
                run_gn_frag += clip_info["grad_norm_frag"]
                run_gn_inten += clip_info["grad_norm_inten"]
                run_clip_frag += clip_info["clipped_frag"]
                run_clip_inten += clip_info["clipped_inten"]
                n_steps += 1
                if is_cho.any():
                    run_cho += float(l_cpu[is_cho].sum())
                    n_cho += int(is_cho.sum())

            if step % args.log_every == 0 or step == args.steps or step == stop_target:
                el = time.time() - t_last
                denom_st = max(1, n_steps)
                gate_vals = net.ext_gate_values()
                rec = {
                    "step": step,
                    "seconds": round(time.time() - t0, 1),
                    "sec_per_step": round(el / denom_st, 4),
                    "lr_scale": round(sc, 6),
                    "train_spec_loss": round(run_spec / max(n_all, 1), 6),
                    "train_spec_cho": round(run_cho / max(n_cho, 1), 6) if n_cho else None,
                    "train_frag_match": round(run_fm / denom_st, 5),
                    "train_frag_distill": round(run_fd / denom_st, 5),
                    "grad_norm_frag": round(run_gn_frag / denom_st, 4),
                    "grad_norm_inten": round(run_gn_inten / denom_st, 4),
                    "clip_rate_frag": round(run_clip_frag / denom_st, 4),
                    "clip_rate_inten": round(run_clip_inten / denom_st, 4),
                    "ext_gate": gate_vals,
                }
                C.log(
                    f"step {step}/{args.steps}: spec={rec['train_spec_loss']:.4f} "
                    f"(cho={rec['train_spec_cho'] if rec['train_spec_cho'] is not None else 'n/a'}) "
                    f"frag_m={rec['train_frag_match']:.3f} dist={rec['train_frag_distill']:.4f} "
                    f"gn=(f:{rec['grad_norm_frag']:.2f},i:{rec['grad_norm_inten']:.2f}) "
                    f"{rec['sec_per_step']:.3f}s/step gate={gate_vals}"
                )
                write_log(rec)
                run_spec, run_cho, run_fm, run_fd, n_all, n_cho, n_steps = 0.0, 0.0, 0.0, 0.0, 0, 0, 0
                run_gn_frag = run_gn_inten = run_clip_frag = run_clip_inten = 0.0
                t_last = time.time()

            if step % args.eval_every == 0 or step == args.steps or step == stop_target:
                vres = evaluate_validation_stage2(
                    net, val_loader, df, peaks_mz, peaks_it, offsets, args.device, selection_weights=sel_weights
                )
                raw_bal = float(vres.get("balanced_score", float("nan")))
                bal = smoother.update(raw_bal)
                vres["selection_score_raw"] = round(raw_bal, 6) if np.isfinite(raw_bal) and raw_bal > S1.INVALID_SCORE_SENTINEL else None
                vres["selection_score_smooth"] = round(bal, 6) if np.isfinite(bal) else None
                ov = float(vres.get("cos_term_mol", float("nan")))
                is_best_bal = bool(np.isfinite(bal) and bal > best_balanced)
                is_best_ov = bool(np.isfinite(ov) and ov > best_overall)
                meta_s = {"step": step, "val": vres, "config": vars(args)}
                if is_best_bal:
                    best_balanced = bal
                    net.save(out / "best.pt", meta_s)
                if is_best_ov:
                    best_overall = ov
                    net.save(out / "best_overall.pt", meta_s)
                net.save(out / "last.pt", meta_s)
                net.save(out / f"step_{step}.pt", meta_s)
                top_k_mgr.record(net, step, bal, meta_s)
                state_tmp = out / "train_state.pt.tmp"
                torch.save(
                    {
                        "step": step,
                        "best_balanced": best_balanced,
                        "best_overall": best_overall,
                        "selection_smoother": smoother.state_dict(),
                        "top_k_manager": top_k_mgr.state_dict(),
                        "model_path": str(out / "last.pt"),
                        "teacher_path": str(teacher_ckpt_path),
                        "optimizer_state": opt.state_dict(),
                    },
                    state_tmp,
                )
                state_tmp.rename(out / "train_state.pt")
                C.log(f"step {step} val (best_bal={is_best_bal}, smooth={bal:.6f}, best_ov={is_best_ov}): {json.dumps(vres)}")
                write_log({"step": step, "seconds": round(time.time() - t0, 1), "val": vres, "is_best_bal": is_best_bal, "is_best_ov": is_best_ov})


if __name__ == "__main__":
    main()
