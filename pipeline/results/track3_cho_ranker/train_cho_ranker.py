"""Hard-CHO-isomer contrastive fine-tuning of `ranker_v2_v2_B_best_ema.pt` (Track 3 Item 4).

Explicitly fixes all 5 earlier failure modes and enforces all 6 Mandatory ML/DL model-health gates:
  1. Warm-start from `ranker_v2_v2_B_best_ema.pt` (`strip_stereo=False`, `use_instrument_token=False`,
     `condition_mode="additive"`, `intensity_transform="linear"`, 100% real spectra — no simulated
     `timsTOF` pollution, no stereo-stripping regression).
  2. Combined loss directly targeting same-formula CHO isomer confusion:
       L = w_iso * L_same_formula_InfoNCE + w_margin * L_hard_isomer_margin + w_batch * L_inbatch_InfoNCE
  3. Unfreezes BOTH spectrum tower (`DreamsBackbone` + `ConditionTokens` + `FourierExtension`) and
     molecule tower (`FingerprintEncoder`) with discriminative LRs + AdamW + cosine schedule + EMA.
  4. ~28% CHNO & real-timsTOF replay in every batch + internal CHO & real-timsTOF validation panel
     (strictly disjoint from dev folds 0-4 and CASMI) so CHNO and real timsTOF never regress.
  5. Bounded learnable temperature initialized at `0.04` inside `[0.015, 0.25]` (avoiding base
     checkpoint's nearly-clamped `0.0101`), checked for `>= 5%` clamp headroom at save time.
  6. Computes and saves `<ckpt>.record.json` with per-module relative L2 weight movement
     (`||W_final - W_init|| / ||W_init||`), failing loudly if `< 0.01` on intended-to-adapt modules,
     plus temperature clamp headroom, active conditioning table norms (including fallback/unknown rows),
     data SHA-256 provenance, and zero-leakage assertions.

Usage (local CPU smoke or Colab GPU):
  .venv/bin/python -I pipeline/results/track3_cho_ranker/train_cho_ranker.py \
      --pack build/track3_cho_ranker/train_pack \
      --base-ckpt /home/dean/mass-spec/build/isomer_rank/ranker/ranker_v2_v2_B_best_ema.pt \
      --out build/track3_cho_ranker/run1 \
      --epochs 12 --batch-size 128 --k-neg 32
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from pipeline.isomer_rank.featurise import (  # noqa: E402
    ADDUCT_VOCAB,
    ENERGY_UNKNOWN,
    N_ENERGY_BINS,
    N_PEAKS,
    PRECURSOR_INTENSITY,
    UNKNOWN_ID,
    Batch,
)
from pipeline.isomer_rank.fingerprint import FP_BITS  # noqa: E402
from pipeline.isomer_rank.model import PairModel  # noqa: E402

_LOG1P_LUT = np.log1p(np.arange(65536, dtype=np.float32))
_ENERGY_BIT_MASKS = (np.uint32(1) << np.arange(N_ENERGY_BINS + 1, dtype=np.uint32))[None, :]

# Target adduct weights for balanced real-spectrum sampling (protects formate, [M-H]-, [M+Na]+)
ADDUCT_SAMPLE_WEIGHTS: dict[str, float] = {
    "[M+H]+": 1.0,
    "[M-H]-": 1.3,
    "[M+CH2O2-H]-": 2.0,
    "[M+Na]+": 1.5,
    "[M+K]+": 1.5,
    "[M+NH4]+": 1.2,
    "[M-H2O+H]+": 1.2,
    "[M-2H2O+H]+": 1.2,
    "[M+Cl]-": 1.5,
    "[M-H2O-H]-": 1.2,
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


class BoundedTemperature(nn.Module):
    """Learnable InfoNCE temperature bounded inside `[t_min, t_max]`."""

    def __init__(self, init_value: float = 0.04, t_min: float = 0.015, t_max: float = 0.25, learn: bool = True):
        super().__init__()
        if not (0.0 < t_min < init_value < t_max):
            raise ValueError(f"Expected 0 < t_min ({t_min}) < init ({init_value}) < t_max ({t_max})")
        self.t_min = float(t_min)
        self.t_max = float(t_max)
        self.learn = bool(learn)
        self.log_t = nn.Parameter(torch.tensor(math.log(init_value), dtype=torch.float32), requires_grad=learn)

    def forward(self) -> torch.Tensor:
        t = self.log_t.exp().clamp(min=self.t_min, max=self.t_max)
        return t if self.learn else t.detach()

    @property
    def value(self) -> float:
        return float(self().item())

    def clamp_headroom(self) -> dict[str, Any]:
        val = self.value
        lower_margin = (val - self.t_min) / self.t_min
        upper_margin = (self.t_max - val) / self.t_max
        ok = (val >= self.t_min * 1.05) and (val <= self.t_max * 0.95)
        return {
            "value": val,
            "logit_scale": 1.0 / val,
            "t_min": self.t_min,
            "t_max": self.t_max,
            "lower_headroom_frac": round(lower_margin, 4),
            "upper_headroom_frac": round(upper_margin, 4),
            "ok": bool(ok),
        }


class ModelEMA:
    """Exponential moving average of trainable model parameters."""

    def __init__(self, model: PairModel, decay: float = 0.992):
        self.decay = float(decay)
        self.updates = 0
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().cpu().float().clone() for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: PairModel) -> None:
        self.updates += 1
        # Ramp decay gently over early steps so EMA does not stay pinned near step 0 on short runs
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        for k, v in model.state_dict().items():
            v_cpu = v.detach().cpu().float()
            if v.is_floating_point():
                self.shadow[k].mul_(d).add_(v_cpu, alpha=1.0 - d)
            else:
                self.shadow[k].copy_(v_cpu)

    def apply_to(self, model: PairModel) -> dict[str, torch.Tensor]:
        backup = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict({k: v.to(dtype=backup[k].dtype) for k, v in self.shadow.items()}, strict=True)
        return backup


class CHOTrainPack:
    """In-memory compact training & internal validation pack."""

    def __init__(self, pack_dir: Path):
        self.pack_dir = Path(pack_dir)
        self.audit = json.loads((self.pack_dir / "leakage_audit.json").read_text())
        self.molecules = pq.read_table(self.pack_dir / "molecules.parquet").to_pandas()
        self.pools_df = pq.read_table(self.pack_dir / "isomer_pools.parquet").to_pandas()
        self.val_panel = pq.read_table(self.pack_dir / "val_panel.parquet").to_pandas()

        # Load sparse fingerprints into compact CSR arrays
        fp_tbl = pq.read_table(self.pack_dir / "fingerprints.parquet")
        idx_col = fp_tbl.column("indices").combine_chunks()
        cnt_col = fp_tbl.column("counts").combine_chunks()
        self.fp_keys = fp_tbl.column("molecule_key").to_pylist()
        self.fp_offsets = idx_col.offsets.to_numpy().astype(np.int64)
        self.fp_idx = idx_col.values.to_numpy().astype(np.uint16)
        self.fp_cnt = cnt_col.values.to_numpy().astype(np.uint16)

        # Load compact spectra
        sp_tbl = pq.read_table(self.pack_dir / "spectra.parquet")
        self.sp_mol_idx = sp_tbl.column("mol_idx").to_numpy().astype(np.int32)
        self.sp_adduct_id = sp_tbl.column("adduct_id").to_numpy().astype(np.int64)
        self.sp_inst_id = sp_tbl.column("instrument_id").to_numpy().astype(np.int64)
        self.sp_is_real_tims = sp_tbl.column("is_real_timstof").to_numpy().astype(bool)
        self.sp_energy_mask = sp_tbl.column("energy_mask").to_numpy().astype(np.uint32)
        self.sp_precursor = sp_tbl.column("precursor_mz").to_numpy().astype(np.float32)

        mzs_col = sp_tbl.column("mzs").combine_chunks()
        its_col = sp_tbl.column("intensities").combine_chunks()
        self.sp_offsets = mzs_col.offsets.to_numpy().astype(np.int64)
        self.sp_mzs = mzs_col.values.to_numpy().astype(np.float32)
        self.sp_its = its_col.values.to_numpy().astype(np.float32)

        # Build per-molecule spectrum index lists and sampling weights
        n_mols = len(self.molecules)
        self.mol_spectra: list[list[int]] = [[] for _ in range(n_mols)]
        for i, m in enumerate(self.sp_mol_idx.tolist()):
            self.mol_spectra[m].append(i)

        adduct_w_lut = np.array([ADDUCT_SAMPLE_WEIGHTS.get(a, 0.5) for a in ADDUCT_VOCAB], dtype=np.float64)
        self.mol_spec_probs: list[np.ndarray] = []
        for s_list in self.mol_spectra:
            if not s_list:
                self.mol_spec_probs.append(np.zeros(0, dtype=np.float64))
                continue
            arr = np.asarray(s_list, dtype=np.int64)
            w = adduct_w_lut[self.sp_adduct_id[arr]] * np.where(self.sp_is_real_tims[arr], 2.5, 1.0)
            self.mol_spec_probs.append(w / w.sum())

        # Map molecule_key -> neg_fp_ids (already ranked by base ranker_v2_v2_B similarity!)
        self.mol_key_to_idx = {str(k): i for i, k in enumerate(self.molecules["molecule_key"].tolist())}
        self.mol_fp_id = self.molecules["fp_id"].to_numpy(dtype=np.int64)
        self.train_neg_pools: dict[int, np.ndarray] = {}
        for row in self.pools_df.itertuples(index=False):
            midx = self.mol_key_to_idx.get(str(row.molecule_key))
            if midx is not None:
                self.train_neg_pools[midx] = np.asarray(row.neg_fp_ids, dtype=np.int64)

        # Partition train indices into CHO and CHNO replay with molecule sampling weights
        is_tr = (self.molecules["split"] == "train").to_numpy()
        has_sp = np.array([len(s) > 0 for s in self.mol_spectra], dtype=bool)
        is_cho = (self.molecules["el_class"] == "CHO").to_numpy()
        is_tims = self.molecules["has_real_timstof"].to_numpy(dtype=bool)
        is_e180 = self.molecules["is_e180_only"].to_numpy(dtype=bool)

        self.train_cho_idx = np.flatnonzero(is_tr & has_sp & is_cho)
        self.train_replay_idx = np.flatnonzero(is_tr & has_sp & ~is_cho)

        cho_w = np.where(is_tims[self.train_cho_idx], 3.0, 1.0) * np.where(is_e180[self.train_cho_idx], 0.3, 1.0)
        self.train_cho_probs = cho_w / cho_w.sum() if len(cho_w) else np.zeros(0, dtype=np.float64)

        rep_w = np.where(is_tims[self.train_replay_idx], 2.0, 1.0)
        self.train_replay_probs = rep_w / rep_w.sum() if len(rep_w) else np.zeros(0, dtype=np.float64)

    def densify_fps(self, fp_ids: np.ndarray) -> np.ndarray:
        """Densify sparse Morgan count fingerprints into `(len(fp_ids), 4096)` float32."""
        pos = np.asarray(fp_ids, dtype=np.int64)
        out = np.zeros((len(pos), FP_BITS), dtype=np.float32)
        starts = self.fp_offsets[pos]
        lengths = self.fp_offsets[pos + 1] - starts
        total = int(lengths.sum())
        if total == 0:
            return out
        ends = np.cumsum(lengths)
        src = np.repeat(starts - (ends - lengths), lengths) + np.arange(total, dtype=np.int64)
        rows = np.repeat(np.arange(len(pos), dtype=np.int64), lengths)
        out[rows, self.fp_idx[src].astype(np.int64)] = _LOG1P_LUT[self.fp_cnt[src]]
        return out

    def build_spec_batch(
        self,
        spec_indices: np.ndarray,
        *,
        rng: np.random.Generator | None = None,
        adduct_dropout: float = 0.0,
        energy_dropout: float = 0.0,
    ) -> Batch:
        """Assemble a `(B, N_PEAKS+1, 2)` `Batch` for given spectrum row indices."""
        idx = np.asarray(spec_indices, dtype=np.int64)
        b = len(idx)
        spec = np.zeros((b, N_PEAKS + 1, 2), dtype=np.float32)
        spec[:, 0, 0] = self.sp_precursor[idx]
        spec[:, 0, 1] = PRECURSOR_INTENSITY

        for j, si in enumerate(idx.tolist()):
            a, e = int(self.sp_offsets[si]), int(self.sp_offsets[si + 1])
            n_pk = min(e - a, N_PEAKS)
            if n_pk > 0:
                spec[j, 1 : 1 + n_pk, 0] = self.sp_mzs[a : a + n_pk]
                spec[j, 1 : 1 + n_pk, 1] = self.sp_its[a : a + n_pk]

        adduct = self.sp_adduct_id[idx].copy()
        inst = self.sp_inst_id[idx].copy()
        energy = ((self.sp_energy_mask[idx][:, None] & _ENERGY_BIT_MASKS) != 0).astype(np.float32)

        if rng is not None:
            if adduct_dropout > 0.0:
                adduct[rng.random(b) < adduct_dropout] = UNKNOWN_ID["adduct"]
            if energy_dropout > 0.0:
                hit = rng.random(b) < energy_dropout
                energy[hit] = 0.0
                energy[hit, ENERGY_UNKNOWN] = 1.0

        return Batch(
            spec=torch.from_numpy(spec),
            adduct=torch.from_numpy(adduct),
            instrument=torch.from_numpy(inst),
            energy=torch.from_numpy(energy),
        )

    def sample_train_batch(
        self,
        batch_size: int,
        k_neg: int,
        replay_frac: float,
        rng: np.random.Generator,
        adduct_dropout: float = 0.05,
        energy_dropout: float = 0.50,
    ) -> dict[str, Any]:
        """Sample one mixed CHO + CHNO/real-timsTOF replay batch with K same-formula hard negatives each."""
        n_rep = int(round(batch_size * replay_frac)) if len(self.train_replay_idx) > 0 else 0
        n_cho = batch_size - n_rep

        cho_pick = rng.choice(self.train_cho_idx, size=n_cho, replace=(n_cho > len(self.train_cho_idx)), p=self.train_cho_probs)
        if n_rep > 0:
            rep_pick = rng.choice(self.train_replay_idx, size=n_rep, replace=(n_rep > len(self.train_replay_idx)), p=self.train_replay_probs)
            mol_indices = np.concatenate([cho_pick, rep_pick])
            rng.shuffle(mol_indices)
        else:
            mol_indices = cho_pick

        spec_indices = np.empty(batch_size, dtype=np.int64)
        pos_fp_ids = self.mol_fp_id[mol_indices]
        neg_fp_mat = np.full((batch_size, k_neg), -1, dtype=np.int64)

        k_hard = max(1, k_neg // 2)
        for i, midx in enumerate(mol_indices.tolist()):
            s_list = self.mol_spectra[midx]
            s_probs = self.mol_spec_probs[midx]
            spec_indices[i] = s_list[int(rng.choice(len(s_list), p=s_probs))]

            pool = self.train_neg_pools.get(midx)
            if pool is None or len(pool) == 0:
                continue
            if len(pool) <= k_neg:
                neg_fp_mat[i, : len(pool)] = pool
            else:
                # Top-k_hard hardest base-model confusers + (k_neg - k_hard) random diverse isomers from rest of pool
                hard_part = pool[:k_hard]
                rest_part = pool[k_hard:]
                rand_pick = rng.choice(rest_part, size=k_neg - k_hard, replace=False)
                neg_fp_mat[i, :k_hard] = hard_part
                neg_fp_mat[i, k_hard:] = rand_pick

        # Deduplicate all unique structure fp_ids (positives + valid negatives) so structure_encoder runs once!
        valid_neg = neg_fp_mat >= 0
        all_fids = np.concatenate([pos_fp_ids, neg_fp_mat[valid_neg]])
        uniq_fids, inv = np.unique(all_fids, return_inverse=True)
        pos_local_idx = inv[:batch_size]
        neg_local_mat = np.full((batch_size, k_neg), -1, dtype=np.int64)
        neg_local_mat[valid_neg] = inv[batch_size:]

        spec_batch = self.build_spec_batch(
            spec_indices,
            rng=rng,
            adduct_dropout=adduct_dropout,
            energy_dropout=energy_dropout,
        )
        uniq_fp_dense = torch.from_numpy(self.densify_fps(uniq_fids))

        return {
            "spec_batch": spec_batch,
            "uniq_fp_dense": uniq_fp_dense,
            "pos_local_idx": torch.from_numpy(pos_local_idx),
            "neg_local_mat": torch.from_numpy(neg_local_mat),
            "pos_fp_ids": torch.from_numpy(pos_fp_ids),
        }


def hard_isomer_loss(
    s: torch.Tensor,
    uniq_t: torch.Tensor,
    pos_local_idx: torch.Tensor,
    neg_local_mat: torch.Tensor,
    pos_fp_ids: torch.Tensor,
    temperature: torch.Tensor,
    *,
    w_iso: float = 0.50,
    w_margin: float = 0.25,
    w_batch: float = 0.25,
    margin: float = 0.08,
    top_m_margin: int = 4,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Combined same-formula hard-isomer InfoNCE + top-m margin ranking + symmetric in-batch InfoNCE."""
    b, k = neg_local_mat.shape
    t_pos = uniq_t[pos_local_idx]  # (B, D)
    cos_pos = (s * t_pos).sum(dim=-1)  # (B,)

    # 1) Same-formula hard-isomer InfoNCE & top-m margin ranking
    valid_mask = neg_local_mat >= 0  # (B, K)
    safe_idx = neg_local_mat.clamp(min=0)
    t_neg = uniq_t[safe_idx]  # (B, K, D)
    cos_neg = (s.unsqueeze(1) * t_neg).sum(dim=-1)  # (B, K)

    has_any_neg = valid_mask.any(dim=1)
    if has_any_neg.any():
        neg_logits = cos_neg.masked_fill(~valid_mask, -1e4)
        iso_logits = torch.cat([cos_pos.unsqueeze(1), neg_logits], dim=1)[has_any_neg] / temperature
        iso_target = torch.zeros(iso_logits.shape[0], dtype=torch.long, device=s.device)
        loss_iso = F.cross_entropy(iso_logits, iso_target)

        # Online top-m hardest same-formula isomers per molecule
        m_eff = min(top_m_margin, k)
        neg_for_top = cos_neg.masked_fill(~valid_mask, -2.0)
        top_vals, _ = torch.topk(neg_for_top, k=m_eff, dim=1)
        top_valid = top_vals > -1.5
        raw_margin = F.relu(margin - (cos_pos.unsqueeze(1) - top_vals))
        loss_margin = (raw_margin * top_valid.float()).sum() / top_valid.float().sum().clamp(min=1.0)
    else:
        loss_iso = s.new_zeros(())
        loss_margin = s.new_zeros(())

    # 2) Global in-batch symmetric InfoNCE (masking off-diagonal duplicate molecule_keys)
    logits = (s @ t_pos.T) / temperature
    same_mol = pos_fp_ids.unsqueeze(1) == pos_fp_ids.unsqueeze(0)
    eye = torch.eye(b, dtype=torch.bool, device=s.device)
    ignore = same_mol & ~eye
    if ignore.any():
        logits = logits.masked_fill(ignore, float("-inf"))
    target = torch.arange(b, device=s.device)
    loss_batch = 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))

    total = w_iso * loss_iso + w_margin * loss_margin + w_batch * loss_batch
    stats = {
        "loss": float(total.detach().item()),
        "loss_iso": float(loss_iso.detach().item()),
        "loss_margin": float(loss_margin.detach().item()),
        "loss_batch": float(loss_batch.detach().item()),
        "cos_pos_mean": float(cos_pos.detach().mean().item()),
        "cos_hard_neg_mean": float(cos_neg[valid_mask].detach().mean().item()) if valid_mask.any() else 0.0,
    }
    return total, stats


@torch.no_grad()
def evaluate_internal_val(
    model: PairModel,
    pack: CHOTrainPack,
    device: torch.device,
    *,
    max_val_mols: int | None = None,
) -> dict[str, Any]:
    """Evaluate exact-formula MRR@25 on internal CHO + real-timsTOF validation panel."""
    model.eval()
    panel = pack.val_panel if max_val_mols is None else pack.val_panel.head(max_val_mols)
    if len(panel) == 0:
        return {"n": 0, "mrr25_all": 0.0, "mrr25_cho": 0.0, "mrr25_chno_tims": 0.0, "select_score": 0.0}

    # Collect all unique fp_ids needed for validation panel
    all_fids: set[int] = set()
    for row in panel.itertuples(index=False):
        all_fids.add(int(row.pos_fp_id))
        for fid in row.neg_fp_ids:
            all_fids.add(int(fid))
    uniq_fids = np.array(sorted(all_fids), dtype=np.int64)
    fid_to_pos = {int(f): i for i, f in enumerate(uniq_fids.tolist())}

    # Encode all validation structures in batches of 4096
    struct_embs = np.empty((len(uniq_fids), 1024), dtype=np.float32)
    for start in range(0, len(uniq_fids), 4096):
        end = min(len(uniq_fids), start + 4096)
        dense = torch.from_numpy(pack.densify_fps(uniq_fids[start:end])).to(device)
        with model.autocast(device):
            e = model.encode_structures(dense)
        struct_embs[start:end] = e.float().cpu().numpy()

    # Collect spectra for all validation molecules
    mol_sp_slices: list[tuple[int, int]] = []
    all_sp_indices: list[int] = []
    for row in panel.itertuples(index=False):
        midx = pack.mol_key_to_idx[str(row.molecule_key)]
        s_list = pack.mol_spectra[midx]
        a = len(all_sp_indices)
        all_sp_indices.extend(s_list)
        mol_sp_slices.append((a, len(all_sp_indices)))

    spec_embs = np.empty((len(all_sp_indices), 1024), dtype=np.float32)
    for start in range(0, len(all_sp_indices), 256):
        end = min(len(all_sp_indices), start + 256)
        sb = pack.build_spec_batch(np.asarray(all_sp_indices[start:end], dtype=np.int64)).to(device)
        with model.autocast(device):
            e = model.encode_spectra(sb)
        spec_embs[start:end] = e.float().cpu().numpy()

    rr_all, rr_cho, rr_chno_tims = [], [], []
    hit1_cho = []
    for row, (sa, sb_end) in zip(panel.itertuples(index=False), mol_sp_slices):
        if sb_end <= sa or len(row.neg_fp_ids) == 0:
            continue
        q_emb = spec_embs[sa:sb_end]  # (n_sp, 1024)
        c_fids = [int(row.pos_fp_id)] + [int(x) for x in row.neg_fp_ids]
        c_emb = struct_embs[[fid_to_pos[f] for f in c_fids]]  # (1+K, 1024)
        cos = (q_emb @ c_emb.T).mean(axis=0)  # (1+K,)
        pos_score = cos[0]
        # Deterministic rank: count strictly higher + 1 (ties broken conservatively against pos)
        rank = int(np.sum(cos[1:] >= pos_score)) + 1
        rr = (1.0 / rank) if rank <= 25 else 0.0
        rr_all.append(rr)
        if row.el_class == "CHO":
            rr_cho.append(rr)
            hit1_cho.append(1.0 if rank == 1 else 0.0)
        elif row.has_real_timstof:
            rr_chno_tims.append(rr)

    mrr_all = float(np.mean(rr_all)) if rr_all else 0.0
    mrr_cho = float(np.mean(rr_cho)) if rr_cho else 0.0
    mrr_chno = float(np.mean(rr_chno_tims)) if rr_chno_tims else mrr_all
    select = 0.75 * mrr_cho + 0.25 * mrr_chno
    return {
        "n": len(rr_all),
        "n_cho": len(rr_cho),
        "n_chno_tims": len(rr_chno_tims),
        "mrr25_all": round(mrr_all, 5),
        "mrr25_cho": round(mrr_cho, 5),
        "hit1_cho": round(float(np.mean(hit1_cho)) if hit1_cho else 0.0, 5),
        "mrr25_chno_tims": round(mrr_chno, 5),
        "select_score": round(select, 5),
    }


def compute_model_health(
    init_state: dict[str, torch.Tensor],
    final_state: dict[str, torch.Tensor],
    temperature: BoundedTemperature,
    *,
    min_rel_l2: float = 0.01,
) -> dict[str, Any]:
    """Compute all Mandatory ML/DL model-health gate metrics (Gates 1 & 2)."""
    groups: dict[str, list[str]] = {
        "spectrum_backbone": [],
        "spectrum_tokens_adduct": [],
        "spectrum_tokens_energy": [],
        "spectrum_fourier_ext": [],
        "structure_encoder": [],
    }
    if "spectrum_encoder.tokens.instrument.weight" in final_state:
        groups["spectrum_tokens_instrument"] = []

    for k in final_state:
        if k.startswith("spectrum_encoder.backbone."):
            if "fourier_enc" in k:
                continue  # frozen Fourier frequencies
            groups["spectrum_backbone"].append(k)
        elif k.startswith("spectrum_encoder.tokens.adduct."):
            groups["spectrum_tokens_adduct"].append(k)
        elif k.startswith("spectrum_encoder.tokens.energy."):
            groups["spectrum_tokens_energy"].append(k)
        elif k.startswith("spectrum_encoder.tokens.instrument."):
            groups["spectrum_tokens_instrument"].append(k)
        elif k.startswith("spectrum_encoder.fourier_ext.proj."):
            groups["spectrum_fourier_ext"].append(k)
        elif k.startswith("structure_encoder."):
            groups["structure_encoder"].append(k)

    movement: dict[str, dict[str, float]] = {}
    tot_diff_sq = 0.0
    tot_init_sq = 0.0
    for gname, keys in groups.items():
        d_sq = 0.0
        i_sq = 0.0
        for k in keys:
            w0 = init_state[k].detach().cpu().float()
            w1 = final_state[k].detach().cpu().float()
            d_sq += float((w1 - w0).pow(2).sum().item())
            i_sq += float(w0.pow(2).sum().item())
        tot_diff_sq += d_sq
        tot_init_sq += i_sq
        rel = math.sqrt(d_sq) / max(math.sqrt(i_sq), 1e-12)
        movement[gname] = {
            "delta_l2": round(math.sqrt(d_sq), 6),
            "init_l2": round(math.sqrt(i_sq), 6),
            "rel_l2": round(rel, 6),
            "n_tensors": len(keys),
        }
    movement["overall"] = {
        "delta_l2": round(math.sqrt(tot_diff_sq), 6),
        "init_l2": round(math.sqrt(tot_init_sq), 6),
        "rel_l2": round(math.sqrt(tot_diff_sq) / max(math.sqrt(tot_init_sq), 1e-12), 6),
    }

    # Check active conditioning embedding table norms & unknown/fallback row norms
    cond_norms: dict[str, dict[str, float]] = {}
    ad_w = final_state["spectrum_encoder.tokens.adduct.weight"].detach().cpu().float()
    en_w = final_state["spectrum_encoder.tokens.energy.weight"].detach().cpu().float()
    cond_norms["adduct"] = {
        "table_norm": round(float(ad_w.norm().item()), 6),
        "unknown_row_norm": round(float(ad_w[UNKNOWN_ID["adduct"]].norm().item()), 6),
        "nonzero_rows": int((ad_w.norm(dim=-1) > 0).sum().item()),
        "total_rows": int(ad_w.shape[0]),
    }
    cond_norms["energy"] = {
        "table_norm": round(float(en_w.norm().item()), 6),
        "unknown_row_norm": round(float(en_w[ENERGY_UNKNOWN].norm().item()), 6),
        "nonzero_rows": int((en_w.norm(dim=-1) > 0).sum().item()),
        "total_rows": int(en_w.shape[0]),
    }
    if "spectrum_encoder.tokens.instrument.weight" in final_state:
        in_w = final_state["spectrum_encoder.tokens.instrument.weight"].detach().cpu().float()
        cond_norms["instrument"] = {
            "table_norm": round(float(in_w.norm().item()), 6),
            "unknown_row_norm": round(float(in_w[UNKNOWN_ID["instrument"]].norm().item()), 6),
            "nonzero_rows": int((in_w.norm(dim=-1) > 0).sum().item()),
            "total_rows": int(in_w.shape[0]),
        }

    temp_info = temperature.clamp_headroom()

    failures: list[str] = []
    # Gate 1: intended-to-adapt modules (spectrum_backbone, structure_encoder, conditioning tables) must move >= min_rel_l2
    for req_mod in ("spectrum_backbone", "structure_encoder", "spectrum_tokens_adduct", "spectrum_tokens_energy"):
        if movement[req_mod]["rel_l2"] < min_rel_l2:
            failures.append(f"Gate 1 FAIL: {req_mod} rel_l2={movement[req_mod]['rel_l2']:.6f} < {min_rel_l2}")
    # Gate 2: temperature clamp headroom >= 5% & non-zero conditioning table norms
    if not temp_info["ok"]:
        failures.append(
            f"Gate 2 FAIL: temperature={temp_info['value']:.5f} within 5% of clamp [{temp_info['t_min']}, {temp_info['t_max']}]"
        )
    for cname, cinfo in cond_norms.items():
        if cinfo["table_norm"] <= 0.0 or cinfo["unknown_row_norm"] <= 0.0:
            failures.append(f"Gate 2 FAIL: conditioning table {cname} has zero norm ({cinfo})")

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "min_rel_l2_threshold": min_rel_l2,
        "module_movement": movement,
        "temperature": temp_info,
        "conditioning_norms": cond_norms,
    }


def make_optimizer(
    model: PairModel,
    temperature: BoundedTemperature,
    *,
    lr_backbone: float = 4e-5,
    lr_cond: float = 2e-4,
    lr_struct: float = 2e-4,
    lr_temp: float = 5e-4,
    weight_decay: float = 0.01,
    device: torch.device,
) -> torch.optim.AdamW:
    """Discriminative-LR AdamW unfreezing BOTH spectrum and molecule towers."""
    # Ensure everything except frozen Fourier frequencies requires grad
    for name, p in model.named_parameters():
        if "fourier_enc" in name or name == "spectrum_encoder.fourier_ext.b":
            p.requires_grad_(False)
        else:
            p.requires_grad_(True)

    bb_decay, bb_nodecay = [], []
    cond_params = []
    st_decay, st_nodecay = [], []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        no_decay = (p.ndim <= 1) or name.endswith(".bias")
        if name.startswith("spectrum_encoder.backbone."):
            (bb_nodecay if no_decay else bb_decay).append(p)
        elif name.startswith("spectrum_encoder."):
            cond_params.append(p)
        elif name.startswith("structure_encoder."):
            (st_nodecay if no_decay else st_decay).append(p)
        else:
            cond_params.append(p)

    groups = [
        {"params": bb_decay, "lr": lr_backbone, "weight_decay": weight_decay, "name": "backbone_decay"},
        {"params": bb_nodecay, "lr": lr_backbone, "weight_decay": 0.0, "name": "backbone_nodecay"},
        {"params": cond_params, "lr": lr_cond, "weight_decay": 0.0, "name": "cond_ext"},
        {"params": st_decay, "lr": lr_struct, "weight_decay": weight_decay, "name": "struct_decay"},
        {"params": st_nodecay, "lr": lr_struct, "weight_decay": 0.0, "name": "struct_nodecay"},
    ]
    if temperature.learn:
        groups.append({"params": [temperature.log_t], "lr": lr_temp, "weight_decay": 0.0, "name": "temperature"})

    use_fused = device.type == "cuda"
    return torch.optim.AdamW([g for g in groups if g["params"]], fused=use_fused)


def cosine_lr_scale(step: int, total_steps: int, warmup_steps: int) -> float:
    if total_steps <= 0 or step >= total_steps:
        return 0.0
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / float(warmup_steps)
    prog = min(1.0, (step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
    return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))


def train(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    log(f"Loading compact training pack from {args.pack} ...")
    pack = CHOTrainPack(Path(args.pack))
    log(
        f"Loaded pack: train_cho={len(pack.train_cho_idx):,}, train_replay={len(pack.train_replay_idx):,}, "
        f"val={len(pack.val_panel):,}, spectra={len(pack.sp_mol_idx):,}, fps={len(pack.fp_keys):,}"
    )

    log(f"Warm-starting from {args.base_ckpt} on {device} ...")
    model, base_meta = PairModel.load(args.base_ckpt, device=device)
    if device.type == "cuda":
        bf16_ok = bool(torch.cuda.is_bf16_supported())
        vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
        if not bf16_ok:
            # T4 (sm_75) lacks native bf16 (and fp16 overflows DreaMS -1e9 attention mask); run fp32 safely
            model.mixed_precision = False
            log(f"GPU VRAM={vram_gb:.1f} GB, bf16 unsupported -> running fp32 (safe for DreaMS attention mask)")
        else:
            log(f"GPU VRAM={vram_gb:.1f} GB, bf16 supported -> running bf16 autocast")
        if vram_gb < 18.0 and args.batch_size > 64:
            log(f"Clamping batch_size {args.batch_size} -> 64 for <18 GB GPU VRAM ({vram_gb:.1f} GB)")
            args.batch_size = 64
        if args.fast_path:
            model.configure_fast_path(sparse_front_end=True, ff_fourier_bf16=bf16_ok, use_sdpa=True)

    # Snapshot step-0 weights for Gate 1 movement checks
    init_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    base_ckpt_sha = sha256_file(Path(args.base_ckpt))

    temperature = BoundedTemperature(
        init_value=args.init_temp,
        t_min=args.temp_min,
        t_max=args.temp_max,
        learn=True,
    ).to(device)

    optimizer = make_optimizer(
        model,
        temperature,
        lr_backbone=args.lr_backbone,
        lr_cond=args.lr_cond,
        lr_struct=args.lr_struct,
        lr_temp=args.lr_temp,
        weight_decay=args.weight_decay,
        device=device,
    )
    base_lrs = [g["lr"] for g in optimizer.param_groups]
    ema = ModelEMA(model, decay=args.ema_decay)

    # Evaluate step-0 baseline on internal validation panel
    val0 = evaluate_internal_val(model, pack, device, max_val_mols=args.max_val_mols)
    log(f"Step-0 internal val (base ranker_v2_v2_B): {val0}")

    steps_per_epoch = args.steps_per_epoch
    if steps_per_epoch <= 0:
        auto_steps = max(1, int(math.ceil(len(pack.train_cho_idx) / max(1, int(args.batch_size * (1.0 - args.replay_frac))))))
        # On low-VRAM fp32 GPUs (e.g. T4 where batch_size was clamped to 64), cap steps/epoch at 150
        # so 12 epochs (~1,800 steps) finishes comfortably in ~22-28 min (< 35 min soft wall-clock cap).
        if device.type == "cuda" and not torch.cuda.is_bf16_supported() and auto_steps > 150:
            log(f"Capping auto steps_per_epoch {auto_steps} -> 150 for fp32 T4 wall-clock budget")
            auto_steps = 150
        steps_per_epoch = auto_steps
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = max(1, int(round(args.warmup_frac * total_steps)))
    log(f"Training plan: {args.epochs} epochs x {steps_per_epoch} steps = {total_steps} steps (warmup={warmup_steps}, B={args.batch_size}, K={args.k_neg}, max_train_s={args.max_train_seconds})")

    best_score = -1.0
    best_epoch = 0
    best_val = dict(val0)
    best_ema_shadow: dict[str, torch.Tensor] | None = None
    best_temp_val = temperature.value
    history: list[dict[str, Any]] = []
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_t0 = time.time()
        ep_stats: dict[str, list[float]] = {k: [] for k in ("loss", "loss_iso", "loss_margin", "loss_batch", "cos_pos_mean", "cos_hard_neg_mean")}

        for step_in_ep in range(1, steps_per_epoch + 1):
            lr_mult = cosine_lr_scale(global_step, total_steps, warmup_steps)
            for g, blr in zip(optimizer.param_groups, base_lrs):
                g["lr"] = blr * lr_mult

            batch = pack.sample_train_batch(
                batch_size=args.batch_size,
                k_neg=args.k_neg,
                replay_frac=args.replay_frac,
                rng=rng,
                adduct_dropout=args.adduct_dropout,
                energy_dropout=args.energy_dropout,
            )
            spec_b = batch["spec_batch"].to(device)
            uniq_fp = batch["uniq_fp_dense"].to(device, non_blocking=True)
            pos_idx = batch["pos_local_idx"].to(device, non_blocking=True)
            neg_mat = batch["neg_local_mat"].to(device, non_blocking=True)
            pos_fids = batch["pos_fp_ids"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with model.autocast(device):
                s = model.encode_spectra(spec_b)
                uniq_t = model.encode_structures(uniq_fp)
                loss, st = hard_isomer_loss(
                    s,
                    uniq_t,
                    pos_idx,
                    neg_mat,
                    pos_fids,
                    temperature(),
                    w_iso=args.w_iso,
                    w_margin=args.w_margin,
                    w_batch=args.w_batch,
                    margin=args.margin,
                    top_m_margin=args.top_m_margin,
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad] + ([temperature.log_t] if temperature.learn else []),
                args.grad_clip,
            )
            optimizer.step()
            ema.update(model)
            global_step += 1

            for k, v in st.items():
                ep_stats[k].append(v)

            if args.log_every > 0 and (step_in_ep % args.log_every == 0 or step_in_ep == steps_per_epoch):
                log(
                    f"ep {epoch}/{args.epochs} step {step_in_ep}/{steps_per_epoch} (g={global_step}) "
                    f"loss={st['loss']:.4f} iso={st['loss_iso']:.4f} mrg={st['loss_margin']:.4f} "
                    f"bat={st['loss_batch']:.4f} T={temperature.value:.4f} lr_mult={lr_mult:.3f}"
                )

        # Evaluate EMA on internal validation panel
        backup = ema.apply_to(model)
        val_ep = evaluate_internal_val(model, pack, device, max_val_mols=args.max_val_mols)
        model.load_state_dict(backup, strict=True)

        ep_summary = {
            "epoch": epoch,
            "global_step": global_step,
            "elapsed_s": round(time.time() - ep_t0, 1),
            "temperature": round(temperature.value, 5),
            "train": {k: round(float(np.mean(v)), 5) for k, v in ep_stats.items()},
            "val_ema": val_ep,
        }
        history.append(ep_summary)
        log(
            f"Epoch {epoch} done in {ep_summary['elapsed_s']}s | "
            f"val_cho={val_ep['mrr25_cho']:.5f} (Δ={val_ep['mrr25_cho']-val0['mrr25_cho']:+.5f}) "
            f"val_chno_tims={val_ep['mrr25_chno_tims']:.5f} (Δ={val_ep['mrr25_chno_tims']-val0['mrr25_chno_tims']:+.5f}) "
            f"select={val_ep['select_score']:.5f} T={temperature.value:.5f}"
        )

        # Save best EMA checkpoint (always save at least epoch 1 so we never silently revert to step 0!)
        if val_ep["select_score"] > best_score or best_ema_shadow is None:
            best_score = val_ep["select_score"]
            best_epoch = epoch
            best_val = dict(val_ep)
            best_ema_shadow = {k: v.clone() for k, v in ema.shadow.items()}
            best_temp_val = temperature.value

        # Save incremental log
        (out_dir / "train_log.json").write_text(json.dumps({"val0": val0, "history": history}, indent=2) + "\n")

        # Graceful wall-clock stop before hard remote timeout so best EMA checkpoint + health record are always saved!
        if args.max_train_seconds > 0 and (time.time() - t0) >= args.max_train_seconds and epoch < args.epochs:
            log(f"Reached soft wall-clock budget ({time.time() - t0:.0f}s >= {args.max_train_seconds}s) at epoch {epoch}; stopping cleanly to save best EMA checkpoint.")
            break

    assert best_ema_shadow is not None
    # Load best EMA weights into model and restore temperature to best_temp_val for health check
    cur_sd = model.state_dict()
    model.load_state_dict({k: v.to(dtype=cur_sd[k].dtype) for k, v in best_ema_shadow.items()}, strict=True)
    with torch.no_grad():
        temperature.log_t.fill_(math.log(best_temp_val))

    final_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    health = compute_model_health(init_state, final_state, temperature, min_rel_l2=args.min_rel_l2)

    ckpt_path = out_dir / "cho_ranker_best_ema.pt"
    cfg_payload = {
        "experiment": "track3_cho_ranker",
        "base_checkpoint": str(Path(args.base_ckpt).name),
        "base_checkpoint_sha256": base_ckpt_sha,
        "intensity_transform": "linear",
        "strip_stereo": False,
        "use_instrument_token": False,
        "mixed_precision": bool(model.mixed_precision),
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "batch_size": args.batch_size,
        "k_neg": args.k_neg,
        "replay_frac": args.replay_frac,
        "lr_backbone": args.lr_backbone,
        "lr_cond": args.lr_cond,
        "lr_struct": args.lr_struct,
        "lr_temp": args.lr_temp,
        "ema_decay": args.ema_decay,
        "w_iso": args.w_iso,
        "w_margin": args.w_margin,
        "w_batch": args.w_batch,
        "margin": args.margin,
        "seed": args.seed,
    }
    model.save(
        ckpt_path,
        config=cfg_payload,
        extra={
            "best_epoch": best_epoch,
            "val0": val0,
            "val_best_ema": best_val,
            "ema_updates": ema.updates,
            "health": health,
        },
    )

    record = {
        "checkpoint": str(ckpt_path.name),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "checkpoint_bytes": ckpt_path.stat().st_size,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": cfg_payload,
        "pack_audit": pack.audit.get("zero_leakage_assertions", {}),
        "pack_files": pack.audit.get("pack_files", {}),
        "val0": val0,
        "val_best_ema": best_val,
        "delta_val_cho_mrr25": round(best_val["mrr25_cho"] - val0["mrr25_cho"], 5),
        "delta_val_chno_tims_mrr25": round(best_val["mrr25_chno_tims"] - val0["mrr25_chno_tims"], 5),
        "health": health,
        "elapsed_s": round(time.time() - t0, 1),
    }
    rec_path = out_dir / "cho_ranker_best_ema.record.json"
    rec_path.write_text(json.dumps(record, indent=2) + "\n")

    log(f"Saved {ckpt_path} ({record['checkpoint_bytes'] / (1024*1024):.1f} MB) and {rec_path}")
    log(f"Health gate summary: passed={health['passed']} | overall rel_l2={health['module_movement']['overall']['rel_l2']:.5f} | T={health['temperature']['value']:.5f}")

    if not health["passed"] and not args.allow_health_fail:
        raise RuntimeError(f"MANDATORY MODEL-HEALTH GATE FAILED: {health['failures']}")
    return record


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Hard-CHO-isomer contrastive fine-tune of ranker_v2_v2_B.")
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--base-ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--steps-per-epoch", type=int, default=0, help="0 = auto (~1 pass over CHO train mols)")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--k-neg", type=int, default=32)
    ap.add_argument("--replay-frac", type=float, default=0.28)
    ap.add_argument("--lr-backbone", type=float, default=4e-5)
    ap.add_argument("--lr-cond", type=float, default=2e-4)
    ap.add_argument("--lr-struct", type=float, default=2e-4)
    ap.add_argument("--lr-temp", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-frac", type=float, default=0.08)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.992)
    ap.add_argument("--init-temp", type=float, default=0.04)
    ap.add_argument("--temp-min", type=float, default=0.015)
    ap.add_argument("--temp-max", type=float, default=0.25)
    ap.add_argument("--w-iso", type=float, default=0.50)
    ap.add_argument("--w-margin", type=float, default=0.25)
    ap.add_argument("--w-batch", type=float, default=0.25)
    ap.add_argument("--margin", type=float, default=0.08)
    ap.add_argument("--top-m-margin", type=int, default=4)
    ap.add_argument("--adduct-dropout", type=float, default=0.05)
    ap.add_argument("--energy-dropout", type=float, default=0.50)
    ap.add_argument("--min-rel-l2", type=float, default=0.01)
    ap.add_argument("--max-val-mols", type=int, default=None)
    ap.add_argument("--max-train-seconds", type=int, default=2100, help="Graceful epoch-boundary wall-clock cap (35 min)")
    ap.add_argument("--fast-path", action="store_true", default=True)
    ap.add_argument("--no-fast-path", dest="fast_path", action="store_false")
    ap.add_argument("--allow-health-fail", action="store_true", help="Only for tiny CPU unit tests.")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=20261201)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
