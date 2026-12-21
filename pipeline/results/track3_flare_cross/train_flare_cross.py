"""Trainer + post-training dev04_cube scorer for FLARE-Cross (`flare_cross_bond_v1`).

Warm-starts:
  - Spectrum encoder from `build/flare/flare_v2_ema.pt` (`strip_stereo=False`,
    `use_instrument_token=False`, `attention_mask_mode="keys"`).
  - Molecule Graphormer from `build/glacier/s3_arm3_v2.pt` (`inten_root_module`).

Every training batch mixes ~55% real spectra (all 10 adducts, pos+neg, upweighted CHO 3x /
real timsTOF 3x / neg-mode 2x) and ~45% simulated COCONUT/annotated structural diversity,
paired with dynamic same-formula hard negatives + in-batch negatives.

Enforces ALL mandatory ML/DL model-health gates (AGENTS.md Gates 1-6) in `.record.json`.
If `--dev04-pack` is provided, immediately scores all 337,406 shortlisted `dev04_cube` rows
on the same GPU and writes `dev04_flare_cross_scores.parquet`.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

_THIS = Path(__file__).resolve()
for _cand in (_THIS.parents[3] if len(_THIS.parents) >= 4 else None, _THIS.parents[1] if len(_THIS.parents) >= 2 else None):
    if _cand is not None and (_cand / "pipeline").is_dir():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from pipeline.flare._dreams import ScaleNorm  # noqa: E402
from pipeline.isomer_rank.featurise import (  # noqa: E402
    ENERGY_UNKNOWN,
    N_ENERGY_BINS,
    N_PEAKS,
    PRECURSOR_INTENSITY,
    UNKNOWN_ID,
    Batch,
)
from pipeline.isomer_rank.flare_cross import (  # noqa: E402
    ARCH_NAME,
    BondGraphCache,
    FlareCrossBondModel,
    collate_bond_graphs,
    score_shortlist_cross,
    validate_bond_graph_batch,
)

_NO_DECAY_TYPES = (
    nn.LayerNorm,
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.GroupNorm,
    nn.Embedding,
    ScaleNorm,
) + ((nn.RMSNorm,) if hasattr(nn, "RMSNorm") else ())


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def _system_ram_gib() -> float:
    try:
        with open("/proc/meminfo") as f:
            for ln in f:
                if ln.startswith("MemTotal:"):
                    return int(ln.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    return 32.0


def unpack_energy_bits(bits: int) -> np.ndarray:
    vec = np.zeros(N_ENERGY_BINS + 1, dtype=np.float32)
    b = int(bits)
    for i in range(N_ENERGY_BINS + 1):
        if (b >> i) & 1:
            vec[i] = 1.0
    if vec.sum() == 0.0:
        vec[ENERGY_UNKNOWN] = 1.0
    return vec


def build_spec_tensor(precursor_mz: float, mzs: list[float], intensities: list[float]) -> np.ndarray:
    out = np.zeros((N_PEAKS + 1, 2), dtype=np.float32)
    out[0, 0] = float(precursor_mz)
    out[0, 1] = PRECURSOR_INTENSITY
    n = min(len(mzs), N_PEAKS)
    if n > 0:
        mz_a = np.asarray(mzs[:n], dtype=np.float32)
        it_a = np.asarray(intensities[:n], dtype=np.float32)
        mx = float(it_a.max())
        if mx > 0.0:
            it_a = it_a / mx
        out[1 : 1 + n, 0] = mz_a
        out[1 : 1 + n, 1] = it_a
    return out


class ModelEMA:
    """EMA with exact frozen-buffer protection."""

    def __init__(self, model: FlareCrossBondModel, decay: float = 0.992):
        if not 0.0 < float(decay) < 1.0:
            raise ValueError(f"ema_decay must lie strictly in (0, 1), got {decay}")
        self.decay = float(decay)
        self.num_updates = 0
        self._buffer_keys = {k for k, _ in model.named_buffers()}
        self.shadow: dict[str, torch.Tensor] = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: FlareCrossBondModel) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        req_grad = {k: bool(p.requires_grad) for k, p in model.named_parameters(remove_duplicate=False)}
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            vd = v.detach()
            if k in self._buffer_keys or not vd.is_floating_point() or not req_grad.get(k, False):
                s.copy_(vd.to(device=s.device, dtype=s.dtype))
            else:
                s.mul_(d).add_(vd.to(device=s.device, dtype=s.dtype), alpha=1.0 - d)

    def load_into(self, model: FlareCrossBondModel) -> dict[str, torch.Tensor]:
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow, strict=True)
        return backup


def classify_param_group(name: str) -> str:
    if name.startswith("maxsim_scorer.") or name == "beta_logit":
        return "scorer"
    if name.startswith("cross_fusion."):
        return "cross_fusion"
    if (
        name.startswith("mol_encoder.bond_type_emb.")
        or name.startswith("mol_encoder.bond_mlp.")
        or name.startswith("mol_encoder.bond_cross_norm.")
        or name.startswith("mol_encoder.token_type_emb.")
    ):
        return "bond_encoder"
    if name.startswith("spec_encoder.encoder.tokens.") or name.startswith("spec_encoder.encoder.fourier_ext."):
        return "spec_cond"
    if (
        name.startswith("spec_encoder.encoder.peak_proj.")
        or name.startswith("spec_encoder.encoder.global_proj.")
        or name.startswith("spec_encoder.encoder.peak_gate.")
        or name.startswith("spec_encoder.cross_")
    ):
        return "spec_heads"
    if name.startswith("spec_encoder."):
        return "spec_backbone"
    if (
        name.startswith("mol_encoder.mol_encoder.atom_proj.")
        or name.startswith("mol_encoder.mol_encoder.global_proj.")
        or name.startswith("mol_encoder.atom_cross_")
    ):
        return "mol_heads"
    if name.startswith("mol_encoder."):
        return "mol_graphormer"
    return "other"


def build_optimizer(
    model: FlareCrossBondModel,
    *,
    lr_spec_backbone: float = 2.0e-5,
    lr_spec_cond: float = 1.0e-4,
    lr_mol_graphormer: float = 4.0e-5,
    lr_heads: float = 2.5e-4,
    lr_cross_fusion: float = 5.0e-4,
    lr_scorer: float = 2.0e-4,
    weight_decay: float = 0.01,
) -> torch.optim.AdamW:
    no_decay_params: set[int] = set()
    for mod in model.modules():
        if isinstance(mod, _NO_DECAY_TYPES):
            for p in mod.parameters(recurse=False):
                no_decay_params.add(id(p))

    lr_map = {
        "spec_backbone": float(lr_spec_backbone),
        "spec_cond": float(lr_spec_cond),
        "spec_heads": float(lr_heads),
        "mol_graphormer": float(lr_mol_graphormer),
        "mol_heads": float(lr_heads),
        "bond_encoder": float(lr_cross_fusion),
        "cross_fusion": float(lr_cross_fusion),
        "scorer": float(lr_scorer),
        "other": float(lr_heads),
    }

    buckets: dict[tuple[str, float], list[nn.Parameter]] = collections.defaultdict(list)
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        grp = classify_param_group(name)
        wd = 0.0 if (id(p) in no_decay_params or name.endswith(".bias") or p.ndim < 2 or grp == "scorer") else float(weight_decay)
        buckets[(grp, wd)].append(p)

    param_groups = [
        {"params": params, "lr": lr_map[grp], "weight_decay": wd, "group_name": grp}
        for (grp, wd), params in sorted(buckets.items())
    ]
    return torch.optim.AdamW(param_groups)


def compute_module_rel_l2(
    init_sd: dict[str, torch.Tensor],
    final_sd: dict[str, torch.Tensor],
    *,
    trainable_keys: set[str] | None = None,
) -> dict[str, float]:
    """Compute per-module relative L2 weight movement `||W_final - W_init|| / ||W_init||`."""
    sq_diff: dict[str, float] = collections.defaultdict(float)
    sq_init: dict[str, float] = collections.defaultdict(float)
    tot_diff = 0.0
    tot_init = 0.0
    for k, w0 in init_sd.items():
        if not w0.is_floating_point() or k not in final_sd:
            continue
        if trainable_keys is not None and k not in trainable_keys:
            continue
        w1 = final_sd[k].detach().cpu().float()
        w0f = w0.detach().cpu().float()
        d2 = float((w1 - w0f).pow(2).sum().item())
        n2 = float(w0f.pow(2).sum().item())
        grp = classify_param_group(k)
        sq_diff[grp] += d2
        sq_init[grp] += n2
        tot_diff += d2
        tot_init += n2
    out = {g: round(math.sqrt(sq_diff[g]) / max(math.sqrt(sq_init[g]), 1e-12), 6) for g in sorted(sq_init)}
    adapt_diff = sum(v for g, v in sq_diff.items() if g != "spec_backbone")
    adapt_init = sum(v for g, v in sq_init.items() if g != "spec_backbone")
    out["adapted_params"] = round(math.sqrt(adapt_diff) / max(math.sqrt(adapt_init), 1e-12), 6)
    out["all_trainable_params"] = round(math.sqrt(tot_diff) / max(math.sqrt(tot_init), 1e-12), 6)
    return out


def evaluate_model_health(
    model: FlareCrossBondModel,
    init_sd: dict[str, torch.Tensor],
    *,
    best_epoch: int,
    min_rel_l2: float = 0.01,
    clamp_margin: float = 0.05,
) -> dict[str, Any]:
    """Check Mandatory ML/DL Model-Health Gates (AGENTS.md Gates 1-3)."""
    final_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    trainable_keys = {k for k, p in model.named_parameters(remove_duplicate=False) if p.requires_grad}
    rel_l2 = compute_module_rel_l2(init_sd, final_sd, trainable_keys=trainable_keys)

    sc = model.scalar_values()
    alpha = float(sc["alpha"])
    gamma = float(sc["gamma"])
    beta = float(sc["beta"])
    max_gamma = float(model.maxsim_scorer.max_gamma)
    scale = float(sc["scale"])
    min_scale = float(model.maxsim_scorer.min_scale)
    max_scale = float(model.maxsim_scorer.max_scale)

    alpha_ok = clamp_margin <= alpha <= (1.0 - clamp_margin)
    gamma_ok = (clamp_margin * max_gamma) <= gamma <= ((1.0 - clamp_margin) * max_gamma)
    beta_ok = clamp_margin <= beta <= (1.0 - clamp_margin)
    scale_ok = ((1.0 + clamp_margin) * min_scale) <= scale <= ((1.0 - clamp_margin) * max_scale)

    # Conditioning table norms (active tables + unknown/fallback rows)
    cond_norms: dict[str, float] = {}
    add_w = final_sd["spec_encoder.encoder.tokens.adduct.weight"].float()
    cond_norms["adduct_table_norm"] = round(float(add_w.norm().item()), 6)
    cond_norms["adduct_unknown_row_norm"] = round(float(add_w[UNKNOWN_ID["adduct"]].norm().item()), 6)
    eng_w = final_sd["spec_encoder.encoder.tokens.energy.weight"].float()
    cond_norms["energy_table_norm"] = round(float(eng_w.norm().item()), 6)
    cond_norms["energy_unknown_row_norm"] = round(float(eng_w[ENERGY_UNKNOWN].norm().item()), 6)
    bt_w = final_sd["mol_encoder.bond_type_emb.weight"].float()
    cond_norms["bond_type_emb_norm"] = round(float(bt_w.norm().item()), 6)
    cond_ok = all(v > 0.0 for v in cond_norms.values())

    # Adapted modules must move >= min_rel_l2 (1%); low-LR spec_backbone is logged separately
    moved_modules = [g for g in ("cross_fusion", "bond_encoder", "spec_heads", "mol_heads", "mol_graphormer", "spec_cond") if g in rel_l2]
    movement_ok = all(rel_l2[g] >= min_rel_l2 for g in moved_modules) and (rel_l2["adapted_params"] >= min_rel_l2)

    checks = {
        "best_epoch_ge_1": int(best_epoch) >= 1,
        "module_movement_ge_1pct": movement_ok,
        "alpha_clamp_headroom_ge_5pct": alpha_ok,
        "gamma_clamp_headroom_ge_5pct": gamma_ok,
        "beta_clamp_headroom_ge_5pct": beta_ok,
        "scale_clamp_headroom_ge_5pct": scale_ok,
        "conditioning_and_unknown_norms_nonzero": cond_ok,
        "strip_stereo_false": not bool(model.strip_stereo),
        "use_instrument_token_false": not bool(model.use_instrument_token),
        "attention_mask_mode_keys": model.attention_mask_mode == "keys",
        "all_params_finite": all(bool(torch.isfinite(v).all().item()) for v in final_sd.values() if v.is_floating_point()),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "module_rel_l2": rel_l2,
        "scalars": {
            "alpha": alpha,
            "gamma": gamma,
            "beta": beta,
            "max_gamma": max_gamma,
            "scale": scale,
            "min_scale": min_scale,
            "max_scale": max_scale,
            "scale_ceiling_frac": round(scale / max(max_scale, 1e-12), 6),
        },
        "conditioning_norms": cond_norms,
    }


def flare_cross_loss(
    model: FlareCrossBondModel,
    spec_out: dict[str, torch.Tensor],
    mol_out: dict[str, torch.Tensor],
    pos_mol_indices: torch.Tensor,
    neg_mol_indices: torch.Tensor,
    *,
    k_inbatch: int = 7,
    margin: float = 0.08,
    margin_weight: float = 0.30,
    aux_cross_weight: float = 0.35,
    inbatch_maxsim_weight: float = 0.25,
    top_k_margin: int = 3,
    barrier_weight: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Hard-isomer + in-batch Cross-Attention InfoNCE + Margin + Aux Cross + In-Batch MaxSim + Scalar Barrier."""
    b = spec_out["global_vec"].shape[0]
    dev = spec_out["global_vec"].device
    k_neg = neg_mol_indices.shape[1]
    scale = model.scale

    # 1) Build aligned (spec_idx, mol_idx) pairs for each query: [1 positive + K_neg hard isomers + K_inbatch other positives]
    k_ib = min(int(k_inbatch), max(0, b - 1))
    if k_ib > 0:
        offsets = torch.arange(1, k_ib + 1, device=dev)
        ib_q = (torch.arange(b, device=dev).unsqueeze(1) + offsets.unsqueeze(0)) % b
        ib_mol = pos_mol_indices[ib_q]  # (B, k_ib)
        cand_mol = torch.cat([pos_mol_indices.unsqueeze(1), neg_mol_indices, ib_mol], dim=1)  # (B, 1 + k_neg + k_ib)
    else:
        cand_mol = torch.cat([pos_mol_indices.unsqueeze(1), neg_mol_indices], dim=1)

    n_cands = cand_mol.shape[1]
    pair_spec_idx = torch.arange(b, device=dev).unsqueeze(1).expand(b, n_cands).reshape(-1)
    pair_mol_idx = cand_mol.reshape(-1)

    pair_out = model.score_pairs(spec_out, mol_out, pair_spec_idx, pair_mol_idx)
    s_mat = pair_out["score"].view(b, n_cands)
    cr_mat = pair_out["cross_score"].view(b, n_cands)

    target0 = torch.zeros(b, dtype=torch.long, device=dev)
    loss_main_nce = F.cross_entropy(scale * s_mat, target0)
    loss_aux_cross = F.cross_entropy(scale * cr_mat, target0)

    # Top-K hard-isomer margin loss on the K_neg same-formula negatives (columns 1..1+k_neg)
    if k_neg > 0:
        s_pos = s_mat[:, 0:1]
        s_hard = s_mat[:, 1 : 1 + k_neg]
        k_eff = min(int(top_k_margin), k_neg)
        top_neg = torch.topk(s_hard, k=k_eff, dim=1).values
        loss_margin = F.relu(float(margin) - (s_pos - top_neg)).mean()
    else:
        loss_margin = loss_main_nce.new_zeros(())

    # 2) Full (B, B) in-batch symmetric InfoNCE on the MaxSim anchor
    pos_mol_sub = {
        "atom_tokens": mol_out["atom_tokens"].index_select(0, pos_mol_indices),
        "atom_mask": mol_out["atom_mask"].index_select(0, pos_mol_indices),
        "global_vec": mol_out["global_vec"].index_select(0, pos_mol_indices),
    }
    ms_mat = model.score_maxsim_matrix(spec_out, pos_mol_sub)["score"]
    diag_t = torch.arange(b, device=dev)
    loss_inbatch_ms = 0.5 * (F.cross_entropy(scale * ms_mat, diag_t) + F.cross_entropy(scale * ms_mat.T, diag_t))

    # 3) Soft scalar barrier keeping scale, alpha, gamma, beta comfortably away from clamp bounds (>= 10% headroom)
    min_s = float(model.maxsim_scorer.min_scale)
    max_s = float(model.maxsim_scorer.max_scale)
    alpha = model.maxsim_scorer.alpha
    gamma = model.maxsim_scorer.gamma
    max_g = float(model.maxsim_scorer.max_gamma)
    beta = model.beta

    b_scale = F.relu(scale - 0.88 * max_s).pow(2) / (max_s * max_s) + F.relu(1.25 * min_s - scale).pow(2) / (min_s * min_s)
    b_alpha = F.relu(alpha - 0.88).pow(2) + F.relu(0.12 - alpha).pow(2)
    b_gamma = F.relu(gamma - 0.88 * max_g).pow(2) + F.relu(0.12 * max_g - gamma).pow(2)
    b_beta = F.relu(beta - 0.85).pow(2) + F.relu(0.15 - beta).pow(2)
    loss_barrier = b_scale + b_alpha + b_gamma + b_beta

    total = (
        loss_main_nce
        + float(aux_cross_weight) * loss_aux_cross
        + float(margin_weight) * loss_margin
        + float(inbatch_maxsim_weight) * loss_inbatch_ms
        + float(barrier_weight) * loss_barrier
    )
    metrics = {
        "loss": float(total.detach().item()),
        "main_nce": float(loss_main_nce.detach().item()),
        "aux_cross": float(loss_aux_cross.detach().item()),
        "margin": float(loss_margin.detach().item()),
        "inbatch_ms": float(loss_inbatch_ms.detach().item()),
        "barrier": float(loss_barrier.detach().item()),
    }
    return total, metrics


class FlareCrossPackData:
    """In-memory loader for `train_pack/` with weighted real + uniform simulated COCONUT sampling."""

    def __init__(self, pack_dir: Path):
        self.pack_dir = Path(pack_dir)
        mols_df = pq.read_table(self.pack_dir / "molecules.parquet").to_pandas()
        specs_df = pq.read_table(self.pack_dir / "spectra.parquet").to_pandas()
        struct_df = pq.read_table(self.pack_dir / "structures.parquet").to_pandas()
        pool_df = pq.read_table(self.pack_dir / "isomer_pools.parquet").to_pandas()
        self.val_panel = pq.read_table(self.pack_dir / "val_panel.parquet").to_pandas()

        self.struct_smiles: list[str] = struct_df["smiles"].astype(str).tolist()
        self.struct_prefix14: list[str] = struct_df["molecule_key"].astype(str).str[:14].tolist()
        self.n_structs = len(self.struct_smiles)

        self.mol_to_struct: dict[int, int] = dict(zip(mols_df["mol_id"].tolist(), mols_df["struct_id"].tolist()))
        self.mol_to_fkey: dict[int, int] = dict(zip(mols_df["mol_id"].tolist(), mols_df["formula_key"].tolist()))
        self.mol_to_split: dict[int, str] = dict(zip(mols_df["mol_id"].tolist(), mols_df["split"].astype(str).tolist()))
        self.fkey_to_train_sids: dict[int, list[int]] = {
            int(fk): [int(x) for x in sids]
            for fk, sids in zip(pool_df["formula_key"].tolist(), pool_df["train_struct_ids"].tolist())
        }

        train_mol_ids = set(mols_df.loc[mols_df["split"] == "train", "mol_id"].tolist())
        train_specs = specs_df[specs_df["mol_id"].isin(train_mol_ids)].reset_index(drop=True)
        self.train_specs = train_specs

        is_sim = train_specs["is_simulated"].to_numpy(dtype=bool)
        self.real_indices = np.flatnonzero(~is_sim)
        self.sim_indices = np.flatnonzero(is_sim)
        real_w = train_specs.loc[self.real_indices, "sample_weight"].to_numpy(dtype=np.float64)
        self.real_probs = real_w / np.maximum(real_w.sum(), 1e-12)

        # Fallback pool of train-safe struct_ids for sparse formulas
        train_sids_all = sorted(set(mols_df.loc[mols_df["split"] == "train", "struct_id"].tolist()))
        self.fallback_sids = np.asarray(train_sids_all, dtype=np.int64)

        # Fast column lists for O(1) batch indexing
        self.sp_mol_id = train_specs["mol_id"].to_numpy(dtype=np.int64)
        self.sp_pmz = train_specs["precursor_mz"].to_numpy(dtype=np.float32)
        self.sp_add = train_specs["adduct_id"].to_numpy(dtype=np.int64)
        self.sp_inst = train_specs["instrument_id"].to_numpy(dtype=np.int64)
        self.sp_ev = train_specs["energy_bits"].to_numpy(dtype=np.int64)
        self.sp_mz = train_specs["mz"].tolist()
        self.sp_it = train_specs["intensity"].tolist()

    def sample_batch(
        self,
        batch_size: int,
        k_neg: int,
        real_frac: float,
        rng: np.random.Generator,
        graph_cache: BondGraphCache,
    ) -> dict[str, Any]:
        n_real = min(len(self.real_indices), max(1, int(round(batch_size * real_frac)))) if len(self.real_indices) else 0
        n_sim = min(len(self.sim_indices), batch_size - n_real) if len(self.sim_indices) else 0
        if n_real + n_sim < batch_size and len(self.real_indices) > 0:
            n_real = batch_size - n_sim

        chosen_rows: list[int] = []
        if n_real > 0:
            r_pick = rng.choice(self.real_indices, size=n_real, replace=True, p=self.real_probs)
            chosen_rows.extend(int(x) for x in r_pick)
        if n_sim > 0:
            s_pick = rng.choice(self.sim_indices, size=n_sim, replace=True)
            chosen_rows.extend(int(x) for x in s_pick)
        rng.shuffle(chosen_rows)

        b = len(chosen_rows)
        spec_arr = np.zeros((b, N_PEAKS + 1, 2), dtype=np.float32)
        add_arr = np.empty(b, dtype=np.int64)
        inst_arr = np.empty(b, dtype=np.int64)
        eng_arr = np.empty((b, N_ENERGY_BINS + 1), dtype=np.float32)

        # Deduplicate graphs within the batch so Graphormer runs once per unique structure!
        uniq_sids: list[int] = []
        sid_to_local: dict[int, int] = {}
        pos_local = np.empty(b, dtype=np.int64)
        neg_local = np.empty((b, k_neg), dtype=np.int64)

        def _get_local(sid: int) -> int | None:
            loc = sid_to_local.get(sid)
            if loc is not None:
                return loc
            if graph_cache.get(self.struct_smiles[sid]) is None:
                return None
            loc = len(uniq_sids)
            sid_to_local[sid] = loc
            uniq_sids.append(sid)
            return loc

        for i, row_i in enumerate(chosen_rows):
            spec_arr[i] = build_spec_tensor(float(self.sp_pmz[row_i]), self.sp_mz[row_i], self.sp_it[row_i])
            add_arr[i] = int(self.sp_add[row_i])
            inst_arr[i] = int(self.sp_inst[row_i])
            eng_arr[i] = unpack_energy_bits(int(self.sp_ev[row_i]))

            mid = int(self.sp_mol_id[row_i])
            pos_sid = int(self.mol_to_struct[mid])
            pos_p14 = self.struct_prefix14[pos_sid]
            p_loc = _get_local(pos_sid)
            if p_loc is None:
                raise RuntimeError(f"Positive structure {pos_sid} failed bond-graph featurization")
            pos_local[i] = p_loc

            # Dynamic same-formula hard negatives
            fk = int(self.mol_to_fkey[mid])
            pool = [s for s in self.fkey_to_train_sids.get(fk, []) if s != pos_sid and self.struct_prefix14[s] != pos_p14]
            picked: list[int] = []
            if pool:
                n_take = min(k_neg, len(pool))
                for s in rng.choice(pool, size=n_take, replace=False):
                    loc = _get_local(int(s))
                    if loc is not None:
                        picked.append(loc)
            # Fill remaining with random train structures if formula pool < k_neg
            attempts = 0
            while len(picked) < k_neg and attempts < k_neg * 6:
                attempts += 1
                s = int(self.fallback_sids[int(rng.integers(0, len(self.fallback_sids)))])
                if s == pos_sid or self.struct_prefix14[s] == pos_p14:
                    continue
                loc = _get_local(s)
                if loc is not None and loc not in picked:
                    picked.append(loc)
            while len(picked) < k_neg:
                picked.append(picked[-1] if picked else p_loc)
            neg_local[i] = picked[:k_neg]

        graphs = [graph_cache.get(self.struct_smiles[s]) for s in uniq_sids]
        gb = collate_bond_graphs(graphs)  # type: ignore[arg-type]
        validate_bond_graph_batch(gb)

        spec_batch = Batch(
            spec=torch.from_numpy(spec_arr),
            adduct=torch.from_numpy(add_arr),
            instrument=torch.from_numpy(inst_arr),
            energy=torch.from_numpy(eng_arr),
        )
        return {
            "spec_batch": spec_batch,
            "graph_batch": gb,
            "pos_mol_idx": torch.from_numpy(pos_local),
            "neg_mol_idx": torch.from_numpy(neg_local),
        }


@torch.no_grad()
def evaluate_val_panel(
    model: FlareCrossBondModel,
    data: FlareCrossPackData,
    graph_cache: BondGraphCache,
    device: torch.device,
    *,
    max_mols: int = 800,
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, float]:
    """Evaluate disjoint internal validation panel (`val_cho_mrr`, `val_neg_mrr`, `val_tims_mrr`, `val_chno_mrr`)."""
    model.eval()
    vp = data.val_panel
    if len(vp) == 0:
        return {"val_cho_mrr": 0.0, "val_neg_mrr": 0.0, "val_tims_mrr": 0.0, "val_chno_mrr": 0.0, "val_composite": 0.0}
    if len(vp) > max_mols:
        vp = vp.iloc[:max_mols]

    # Collect unique structures across val panel and encode once
    uniq_sids: list[int] = []
    sid_to_vid: dict[int, int] = {}
    for pos_s, negs in zip(vp["pos_struct_id"].tolist(), vp["neg_struct_ids"].tolist()):
        for s in [int(pos_s)] + [int(x) for x in negs]:
            if s not in sid_to_vid and graph_cache.get(data.struct_smiles[s]) is not None:
                sid_to_vid[s] = len(uniq_sids)
                uniq_sids.append(s)

    # Encode all val structures in chunks
    a_tok_l, a_m_l, mg_l, mc_l, mcm_l = [], [], [], [], []
    max_a, max_m = 1, 1
    for start in range(0, len(uniq_sids), 128):
        chunk = [graph_cache.get(data.struct_smiles[s]) for s in uniq_sids[start : start + 128]]
        gb = collate_bond_graphs(chunk)  # type: ignore[arg-type]
        gb = {k: v.to(device) for k, v in gb.items()}
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            mo = model.encode_molecules(gb)
        max_a = max(max_a, int(mo["atom_tokens"].shape[1]))
        max_m = max(max_m, int(mo["mol_cross"].shape[1]))
        a_tok_l.append(mo["atom_tokens"].cpu())
        a_m_l.append(mo["atom_mask"].cpu())
        mg_l.append(mo["global_vec"].cpu())
        mc_l.append(mo["mol_cross"].cpu())
        mcm_l.append(mo["mol_cross_mask"].cpu())

    def _pcat(chunks: list[torch.Tensor], tlen: int, pv: float | bool = 0) -> torch.Tensor:
        out = []
        for t in chunks:
            if t.shape[1] < tlen:
                sh = list(t.shape)
                sh[1] = tlen - t.shape[1]
                t = torch.cat([t, torch.full(sh, pv, dtype=t.dtype)], dim=1)
            out.append(t)
        return torch.cat(out, dim=0)

    mol_cache = {
        "atom_tokens": _pcat(a_tok_l, max_a, 0.0),
        "atom_mask": _pcat(a_m_l, max_a, False),
        "global_vec": torch.cat(mg_l, dim=0),
        "mol_cross": _pcat(mc_l, max_m, 0.0),
        "mol_cross_mask": _pcat(mcm_l, max_m, False),
    }

    # Score val molecules in chunks of 32 queries
    rrs: list[float] = []
    el_classes = vp["el_class"].astype(str).tolist()
    is_neg_l = vp["is_negative"].astype(bool).tolist()
    is_tims_l = vp["is_real_timstof"].astype(bool).tolist()

    rows_list = vp.to_dict(orient="records")
    for start in range(0, len(rows_list), 32):
        sub = rows_list[start : start + 32]
        b = len(sub)
        spec_arr = np.zeros((b, N_PEAKS + 1, 2), dtype=np.float32)
        add_arr = np.empty(b, dtype=np.int64)
        inst_arr = np.empty(b, dtype=np.int64)
        eng_arr = np.empty((b, N_ENERGY_BINS + 1), dtype=np.float32)
        for i, r in enumerate(sub):
            spec_arr[i] = build_spec_tensor(float(r["precursor_mz"]), r["mz"], r["intensity"])
            add_arr[i] = int(r["adduct_id"])
            inst_arr[i] = int(r["instrument_id"])
            eng_arr[i] = unpack_energy_bits(int(r["energy_bits"]))
        sb = Batch(
            spec=torch.from_numpy(spec_arr).to(device),
            adduct=torch.from_numpy(add_arr).to(device),
            instrument=torch.from_numpy(inst_arr).to(device),
            energy=torch.from_numpy(eng_arr).to(device),
        )
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            so = model.encode_spectra(sb)

        p_sidx, p_vids, q_offsets = [], [], [0]
        for i, r in enumerate(sub):
            cands = [int(r["pos_struct_id"])] + [int(x) for x in r["neg_struct_ids"]]
            vids = [sid_to_vid[s] for s in cands if s in sid_to_vid]
            for v in vids:
                p_sidx.append(i)
                p_vids.append(v)
            q_offsets.append(len(p_sidx))

        if not p_sidx:
            rrs.extend([0.0] * b)
            continue

        s_t = torch.tensor(p_sidx, dtype=torch.long, device=device)
        v_t = torch.tensor(p_vids, dtype=torch.long)
        sub_mol = {k: val.index_select(0, v_t).to(device) for k, val in mol_cache.items()}
        loc_m = torch.arange(len(p_vids), device=device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            sc = model.score_pairs(so, sub_mol, s_t, loc_m)["score"].float().cpu().numpy()

        for i in range(b):
            lo, hi = q_offsets[i], q_offsets[i + 1]
            if hi <= lo:
                rrs.append(0.0)
                continue
            q_sc = sc[lo:hi]
            rank = int(np.sum(q_sc[1:] >= q_sc[0])) + 1
            rrs.append(1.0 / rank)

    rr_arr = np.asarray(rrs, dtype=np.float64)
    cho_m = np.array([e == "CHO" for e in el_classes], dtype=bool)
    chno_m = np.array([e == "CHNO" for e in el_classes], dtype=bool)
    neg_m = np.asarray(is_neg_l, dtype=bool)
    tims_m = np.asarray(is_tims_l, dtype=bool)

    val_cho = float(rr_arr[cho_m].mean()) if cho_m.any() else 0.0
    val_neg = float(rr_arr[neg_m].mean()) if neg_m.any() else 0.0
    val_tims = float(rr_arr[tims_m].mean()) if tims_m.any() else 0.0
    val_chno = float(rr_arr[chno_m].mean()) if chno_m.any() else 0.0
    val_comp = 0.40 * val_cho + 0.25 * val_neg + 0.20 * val_tims + 0.15 * val_chno
    return {
        "val_cho_mrr": round(val_cho, 5),
        "val_neg_mrr": round(val_neg, 5),
        "val_tims_mrr": round(val_tims, 5),
        "val_chno_mrr": round(val_chno, 5),
        "val_composite": round(val_comp, 5),
    }


def score_dev04_eval_pack(
    ckpt_path: Path,
    dev04_pack_dir: Path,
    out_parquet: Path,
    *,
    device: str = "cuda",
    max_unique_smiles_per_chunk: int = 25_000,
) -> dict[str, Any]:
    """Score the pre-packed dev04_cube shortlist (`337,406` rows, 4 dev datasets ONLY) on GPU."""
    t0 = time.time()
    sl_df = pq.read_table(dev04_pack_dir / "shortlist.parquet").to_pandas()
    spec_tbl = pq.read_table(dev04_pack_dir / "spectra.parquet")
    # Verify ZERO CASMI datasets
    for ds in sl_df["dataset"].astype(str).unique().tolist():
        if "casmi" in ds.lower():
            raise RuntimeError(f"STRICT CASMI LOCK violated: {ds}")

    # Rename eval_mol_idx -> mol_idx expected by score_shortlist_cross
    spec_tbl = spec_tbl.rename_columns(
        ["mol_idx" if c == "eval_mol_idx" else c for c in spec_tbl.column_names]
    )
    mol_idx = sl_df["eval_mol_idx"].to_numpy(dtype=np.int64)
    n_mols = int(mol_idx.max()) + 1 if len(mol_idx) > 0 else 0
    smis = sl_df["smiles"].astype(str).tolist()

    log(
        f"Scoring dev04_eval_pack ({len(sl_df):,} shortlisted rows, {n_mols:,} mols, "
        f"chunk<={int(max_unique_smiles_per_chunk):,} SMILES) on {device}..."
    )
    res = score_shortlist_cross(
        ckpt_path,
        mol_idx,
        smis,
        spec_tbl,
        n_mols,
        adduct_weights_table="formate_equal",
        device=device,
        spec_batch_size=128,
        mol_batch_size=128,
        pair_batch_size=1024,
        max_unique_smiles_per_chunk=int(max_unique_smiles_per_chunk),
        verbose=True,
    )
    out_df = pd.DataFrame(
        {
            "dataset": sl_df["dataset"],
            "molecule_id": sl_df["molecule_id"],
            "key": sl_df["key"],
            "orig_row": sl_df["orig_row"],
            "flare_cross_score": res["score"],
            "flare_cross_only": res["cross_score"],
            "flare_cross_maxsim": res["maxsim_anchor"],
            "simulable": res["simulable"],
        }
    )
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(out_df, preserve_index=False), out_parquet, compression="zstd")
    elapsed = round(time.time() - t0, 2)
    n_fin = int(np.isfinite(res["score"]).sum())
    log(f"Scored dev04_eval_pack -> {out_parquet} ({n_fin:,}/{len(sl_df):,} finite) in {elapsed:.1f}s")
    return {
        "elapsed_seconds": elapsed,
        "n_rows": len(sl_df),
        "n_finite": n_fin,
        "max_unique_smiles_per_chunk": int(max_unique_smiles_per_chunk),
        "path": str(out_parquet),
    }


def train(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.time()
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    rng = np.random.default_rng(int(args.seed))

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    log(f"Device={device} | amp={use_amp} ({amp_dtype}) | RAM={_system_ram_gib():.1f} GiB")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    log(f"Loading pack from {args.pack}...")
    data = FlareCrossPackData(Path(args.pack))
    log(
        f"Pack loaded: real_specs={len(data.real_indices):,}, sim_specs={len(data.sim_indices):,}, "
        f"structs={data.n_structs:,}, val_panel={len(data.val_panel):,}"
    )

    cache_sz = 30_000 if _system_ram_gib() < 20.0 else 100_000
    graph_cache = BondGraphCache(max_size=cache_sz, canonicalized=True, strip_stereo=False)

    log("Initializing FlareCrossBondModel from flare_v2_ema.pt + s3_arm3_v2.pt...")
    model = FlareCrossBondModel(
        d_int=128,
        d_cross=int(args.d_cross),
        n_cross_layers=int(args.n_cross_layers),
        n_cross_heads=int(args.n_cross_heads),
        cross_dropout=float(args.cross_dropout),
        strip_stereo=False,
        use_instrument_token=False,
        attention_mask_mode="keys",
        init_scale=float(args.init_scale),
        min_scale=5.0,
        max_scale=150.0,
        init_beta=float(args.init_beta),
    )
    init_info = model.init_from_pretrained(
        flare_v2_ckpt=args.flare_v2_ckpt,
        glacier_v2_ckpt=args.glacier_v2_ckpt,
    )
    model.to(device)
    # Snapshot initial weights BEFORE training for Gate 1 rel_l2 calculation
    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    optimizer = build_optimizer(
        model,
        lr_spec_backbone=args.lr_spec_backbone,
        lr_spec_cond=args.lr_spec_cond,
        lr_mol_graphormer=args.lr_mol_graphormer,
        lr_heads=args.lr_heads,
        lr_cross_fusion=args.lr_cross_fusion,
        lr_scorer=args.lr_scorer,
        weight_decay=args.weight_decay,
    )
    total_steps = int(args.epochs) * int(args.steps_per_epoch)
    warmup_steps = max(1, int(round(total_steps * 0.08)))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    ema = ModelEMA(model, decay=float(args.ema_decay))

    # Epoch 0 baseline eval
    val0 = evaluate_val_panel(
        model, data, graph_cache, device, max_mols=args.val_max_mols, use_amp=use_amp, amp_dtype=amp_dtype
    )
    log(f"Epoch 0 (init): {val0} | scalars={model.scalar_values()}")

    train_log: list[dict[str, Any]] = [{"epoch": 0, "step": 0, **val0, "scalars": model.scalar_values()}]
    best_val = -1.0
    best_epoch = 0
    best_ckpt_path = out_dir / "flare_cross_best_ema.pt"
    global_step = 0

    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        ep_t0 = time.time()
        ep_metrics: collections.defaultdict[str, float] = collections.defaultdict(float)
        steps_done = 0

        for step_i in range(1, int(args.steps_per_epoch) + 1):
            if (time.time() - t_start) >= float(args.max_train_seconds):
                log(f"Reached --max-train-seconds={args.max_train_seconds}s at epoch {epoch} step {step_i}; stopping cleanly.")
                break

            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            for _ in range(int(args.grad_accum)):
                batch = data.sample_batch(
                    batch_size=int(args.batch_size),
                    k_neg=int(args.k_neg),
                    real_frac=float(args.real_frac),
                    rng=rng,
                    graph_cache=graph_cache,
                )
                sb = Batch(
                    spec=batch["spec_batch"].spec.to(device, non_blocking=True),
                    adduct=batch["spec_batch"].adduct.to(device, non_blocking=True),
                    instrument=batch["spec_batch"].instrument.to(device, non_blocking=True),
                    energy=batch["spec_batch"].energy.to(device, non_blocking=True),
                )
                gb = {k: v.to(device, non_blocking=True) for k, v in batch["graph_batch"].items()}
                pos_idx = batch["pos_mol_idx"].to(device, non_blocking=True)
                neg_idx = batch["neg_mol_idx"].to(device, non_blocking=True)

                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    spec_out = model.encode_spectra(sb)
                    mol_out = model.encode_molecules(gb)
                    loss, m = flare_cross_loss(
                        model,
                        spec_out,
                        mol_out,
                        pos_idx,
                        neg_idx,
                        k_inbatch=int(args.k_inbatch),
                    )
                    loss = loss / float(args.grad_accum)

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                accum_loss += m["loss"] / float(args.grad_accum)
                for mk, mv in m.items():
                    ep_metrics[mk] += mv / float(args.grad_accum)

            if scaler.is_enabled():
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            scheduler.step()
            ema.update(model)
            global_step += 1
            steps_done += 1

            if step_i % max(1, int(args.log_every)) == 0:
                log(
                    f"  ep={epoch} step={step_i}/{args.steps_per_epoch} (tot={global_step}) "
                    f"loss={accum_loss:.4f} scale={float(model.scale.item()):.2f} beta={float(model.beta.item()):.3f}"
                )

        if steps_done == 0:
            break

        # Evaluate EMA weights on internal validation panel
        backup = ema.load_into(model)
        val_m = evaluate_val_panel(
            model, data, graph_cache, device, max_mols=args.val_max_mols, use_amp=use_amp, amp_dtype=amp_dtype
        )
        sc_vals = model.scalar_values()
        avg_m = {k: round(v / max(steps_done, 1), 5) for k, v in ep_metrics.items()}
        rec = {
            "epoch": epoch,
            "step": global_step,
            "epoch_seconds": round(time.time() - ep_t0, 1),
            **avg_m,
            **val_m,
            "scalars": sc_vals,
        }
        train_log.append(rec)
        log(f"Epoch {epoch} done ({rec['epoch_seconds']}s): {val_m} | loss={avg_m.get('loss', 0.0):.4f} | scalars={sc_vals}")

        if val_m["val_composite"] > best_val or best_epoch == 0:
            best_val = val_m["val_composite"]
            best_epoch = epoch
            model.save(best_ckpt_path, extra={"best_epoch": best_epoch, "global_step": global_step, "val": val_m})
            log(f"  -> New best EMA checkpoint saved (epoch={best_epoch}, val_composite={best_val:.5f})")

        # Persist train_log.json after every epoch so progress is never lost
        (out_dir / "train_log.json").write_text(json.dumps(train_log, indent=2) + "\n")

        model.load_state_dict(backup, strict=True)
        if (time.time() - t_start) >= float(args.max_train_seconds):
            break

    # Load best EMA checkpoint and run mandatory ML/DL Health Gates (AGENTS.md Gates 1-3)
    best_model, _ = FlareCrossBondModel.load(best_ckpt_path, device="cpu", strict=True)
    health = evaluate_model_health(best_model, init_sd, best_epoch=best_epoch)

    record = {
        "schema": "flare_cross_record/v1",
        "arch": ARCH_NAME,
        "checkpoint": str(best_ckpt_path.name),
        "checkpoint_sha256": sha256_file(best_ckpt_path),
        "best_epoch": int(best_epoch),
        "best_val_composite": float(best_val),
        "total_steps": int(global_step),
        "elapsed_seconds": round(time.time() - t_start, 2),
        "init_info": init_info,
        "health": health,
    }

    # Write record.json and train_log.json IMMEDIATELY after training (before optional dev04 scoring!)
    (out_dir / "flare_cross_best_ema.record.json").write_text(json.dumps(record, indent=2) + "\n")
    (out_dir / "train_log.json").write_text(json.dumps(train_log, indent=2) + "\n")
    log(f"Saved training record -> {out_dir / 'flare_cross_best_ema.record.json'}")

    if args.dev04_pack is not None and Path(args.dev04_pack).is_dir():
        dev04_res = score_dev04_eval_pack(
            best_ckpt_path,
            Path(args.dev04_pack),
            out_dir / "dev04_flare_cross_scores.parquet",
            device=str(device),
            max_unique_smiles_per_chunk=int(args.max_unique_smiles_per_chunk),
        )
        record["dev04_scoring"] = dev04_res
        (out_dir / "flare_cross_best_ema.record.json").write_text(json.dumps(record, indent=2) + "\n")

    log(f"Health gates passed={health['passed']} | checks={health['checks']}")
    log(f"module_rel_l2={health['module_rel_l2']}")
    if not health["passed"] and not args.allow_health_fail:
        raise RuntimeError(f"Mandatory ML/DL health gates FAILED: {health['checks']}")
    return record


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train FLARE-Cross (2-layer bidirectional peak-to-bond/atom cross-attention).")
    ap.add_argument("--pack", type=Path, default=None)
    ap.add_argument("--flare-v2-ckpt", type=Path, default=None)
    ap.add_argument("--glacier-v2-ckpt", type=Path, default=None)
    ap.add_argument("--dev04-pack", type=Path, default=None)
    ap.add_argument("--score-only-ckpt", type=Path, default=None)
    ap.add_argument("--max-unique-smiles-per-chunk", type=int, default=25_000)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--d-cross", type=int, default=192)
    ap.add_argument("--n-cross-layers", type=int, default=2)
    ap.add_argument("--n-cross-heads", type=int, default=4)
    ap.add_argument("--cross-dropout", type=float, default=0.1)
    ap.add_argument("--init-scale", type=float, default=40.0)
    ap.add_argument("--init-beta", type=float, default=0.50)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--steps-per-epoch", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--k-neg", type=int, default=8)
    ap.add_argument("--k-inbatch", type=int, default=7)
    ap.add_argument("--real-frac", type=float, default=0.55)
    ap.add_argument("--lr-spec-backbone", type=float, default=2.0e-5)
    ap.add_argument("--lr-spec-cond", type=float, default=1.5e-4)
    ap.add_argument("--lr-mol-graphormer", type=float, default=6.0e-5)
    ap.add_argument("--lr-heads", type=float, default=2.5e-4)
    ap.add_argument("--lr-cross-fusion", type=float, default=5.0e-4)
    ap.add_argument("--lr-scorer", type=float, default=2.0e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--ema-decay", type=float, default=0.992)
    ap.add_argument("--val-max-mols", type=int, default=800)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--max-train-seconds", type=int, default=2400)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--allow-health-fail", action="store_true")
    args = ap.parse_args(argv)

    if args.score_only_ckpt is not None:
        if args.dev04_pack is None or not Path(args.dev04_pack).is_dir():
            raise SystemExit("--score-only-ckpt requires --dev04-pack <dir>")
        dev = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        args.out.mkdir(parents=True, exist_ok=True)
        dev04_res = score_dev04_eval_pack(
            Path(args.score_only_ckpt),
            Path(args.dev04_pack),
            args.out / "dev04_flare_cross_scores.parquet",
            device=str(dev),
            max_unique_smiles_per_chunk=int(args.max_unique_smiles_per_chunk),
        )
        rec_p = args.out / "flare_cross_best_ema.record.json"
        if rec_p.is_file():
            rec = json.loads(rec_p.read_text())
            rec["dev04_scoring"] = dev04_res
            rec_p.write_text(json.dumps(rec, indent=2) + "\n")
        return 0

    for req_name, req_val in (
        ("--pack", args.pack),
        ("--flare-v2-ckpt", args.flare_v2_ckpt),
        ("--glacier-v2-ckpt", args.glacier_v2_ckpt),
    ):
        if req_val is None:
            raise SystemExit(f"Training mode requires {req_name}")
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
