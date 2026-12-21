"""Hard-CHO-isomer Peak-to-Atom MaxSim fine-tuner for FLARE v2 (Track 3 Item 4).

Warm-starts from `build/flare/flare_v2_ema.pt` (`strip_stereo=False`, `use_instrument_token=False`,
pure real spectra, ZERO simulated timsTOF pollution) and fine-tunes on the zero-leakage hard-CHO-isomer
pack built by `prepare_cho_flare_pack.py`.

Training objective:
  - Hard same-formula isomer InfoNCE on FLARE `combined` score (matching inference `flare_mode="combined"`)
  - Top-K hard-isomer margin loss on FLARE `combined` score (directly separating true CHO isomers
    from their top-3 hardest same-formula regioisomers)
  - In-batch symmetric InfoNCE + auxiliary MaxSim-only hard-isomer InfoNCE (prevents global-vector collapse)
  - Soft scalar barrier keeping `scorer.scale`, `alpha`, `gamma` strictly >= 5% away from clamp bounds

Mandatory ML/DL Model-Health Gates (AGENTS.md):
  1. Per-module relative L2 weight movement (`||W_final - W_init|| / ||W_init||`) saved in `.record.json`;
     fails if adapted modules move < 1% (`rel_l2 < 0.01`) or if best checkpoint reverts to epoch 0.
  2. Raises `scorer.max_scale` to `150.0` and initializes `scorer.log_scale` to `log(90.0)` (close to
     `flare_v2_ema.pt`'s trained `99.99` -> zero temperature shock, 40% clamp headroom) with soft
     barrier so every scalar finishes >= 5% away from its clamp bounds.
  3. Verifies non-zero trained norms on all active conditioning tables (`adduct`, `energy`) AND their
     unknown/fallback rows (`adduct[51]`, `energy[30]`).
  4. T4 `sm_75` safety: disables `bf16` autocast when `torch.cuda.is_bf16_supported()` is False,
     clamps LRU graph cache on low-RAM VMs (< 20 GiB), and uses `0` DataLoader workers.
  5. Graceful epoch-boundary stop via `--max-train-seconds` (default 2000s) so `cho_flare_best_ema.pt`,
     `cho_flare_best_ema.record.json`, and `train_log.json` always save cleanly.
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
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from pipeline.flare._dreams import ScaleNorm  # noqa: E402
from pipeline.flare.graph_data import (  # noqa: E402
    CompactGraphCache,
    collate_compact_graphs,
    move_graph_batch,
    validate_compact_graph_batch,
)
from pipeline.flare.model import FlareMaxSimModel, score_candidates  # noqa: E402
from pipeline.isomer_rank import contrastive  # noqa: E402
from pipeline.isomer_rank.featurise import (  # noqa: E402
    ADDUCT_VOCAB,
    ENERGY_UNKNOWN,
    N_ENERGY_BINS,
    N_PEAKS,
    PRECURSOR_INTENSITY,
    UNKNOWN_ID,
    Batch,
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
                    kb = int(ln.split()[1])
                    return kb / (1024.0 * 1024.0)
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
    """EMA with exact 0 ULP frozen-tensor protection."""

    def __init__(self, model: FlareMaxSimModel, decay: float = 0.992):
        if not 0.0 < float(decay) < 1.0:
            raise ValueError(f"ema_decay must lie strictly in (0, 1), got {decay}")
        self.decay = float(decay)
        self.num_updates = 0
        self._buffer_keys = {k for k, _ in model.named_buffers()}
        self.shadow: dict[str, torch.Tensor] = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: FlareMaxSimModel) -> None:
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

    def load_into(self, model: FlareMaxSimModel) -> dict[str, torch.Tensor]:
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow, strict=True)
        return backup


def classify_param_group(name: str) -> str:
    if name.startswith("scorer."):
        return "scorer"
    if name.startswith("spec_encoder.tokens.") or name.startswith("spec_encoder.fourier_ext."):
        return "spec_cond"
    if (
        name.startswith("spec_encoder.peak_proj.")
        or name.startswith("spec_encoder.global_proj.")
        or name.startswith("spec_encoder.peak_gate.")
    ):
        return "spec_heads"
    if name.startswith("spec_encoder."):
        return "spec_backbone"
    if name.startswith("mol_encoder.atom_proj.") or name.startswith("mol_encoder.global_proj."):
        return "mol_heads"
    if name.startswith("mol_encoder."):
        return "mol_graphormer"
    return "other"


def build_optimizer(
    model: FlareMaxSimModel,
    *,
    lr_spec_backbone: float = 3e-5,
    lr_spec_cond: float = 1.5e-4,
    lr_mol_graphormer: float = 6e-5,
    lr_heads: float = 3e-4,
    lr_scorer: float = 3e-4,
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

    param_groups = []
    for (grp, wd), params in sorted(buckets.items()):
        param_groups.append({"params": params, "lr": lr_map[grp], "weight_decay": wd, "group_name": grp})
    return torch.optim.AdamW(param_groups)


def compute_module_rel_l2(
    init_sd: dict[str, torch.Tensor],
    final_sd: dict[str, torch.Tensor],
    *,
    trainable_keys: set[str] | None = None,
) -> dict[str, float]:
    """Compute per-module relative L2 weight movement `||W_final - W_init|| / ||W_init||` over trainable float params."""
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
    out["all_trainable_params"] = round(math.sqrt(tot_diff) / max(math.sqrt(tot_init), 1e-12), 6)
    return out


def evaluate_model_health(
    model: FlareMaxSimModel,
    init_sd: dict[str, torch.Tensor],
    *,
    best_epoch: int,
    min_rel_l2: float = 0.01,
    clamp_margin: float = 0.05,
) -> dict[str, Any]:
    """Check Mandatory ML/DL Model-Health Gates (AGENTS.md Gates 1-2)."""
    final_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    trainable_keys = {k for k, p in model.named_parameters(remove_duplicate=False) if p.requires_grad}
    rel_l2 = compute_module_rel_l2(init_sd, final_sd, trainable_keys=trainable_keys)

    # Scalar clamp headroom checks
    sc = model.scorer.scalar_values()
    alpha = float(sc["alpha"])
    gamma = float(sc["gamma"])
    max_gamma = float(model.scorer.max_gamma)
    scale = float(sc["scale"])
    min_scale = float(math.exp(model.scorer.min_log_scale))
    max_scale = float(math.exp(model.scorer.max_log_scale))

    alpha_ok = (clamp_margin <= alpha <= (1.0 - clamp_margin))
    gamma_ok = (clamp_margin * max_gamma <= gamma <= (1.0 - clamp_margin) * max_gamma)
    scale_ok = ((1.0 + clamp_margin) * min_scale <= scale <= (1.0 - clamp_margin) * max_scale)

    # Conditioning table norms (active rows + unknown/fallback rows)
    cond_norms: dict[str, float] = {}
    add_w = final_sd["spec_encoder.tokens.adduct.weight"].float()
    cond_norms["adduct_table_norm"] = round(float(add_w.norm().item()), 6)
    cond_norms["adduct_unknown_row_norm"] = round(float(add_w[UNKNOWN_ID["adduct"]].norm().item()), 6)
    eng_w = final_sd["spec_encoder.tokens.energy.weight"].float()
    cond_norms["energy_table_norm"] = round(float(eng_w.norm().item()), 6)
    cond_norms["energy_unknown_row_norm"] = round(float(eng_w[ENERGY_UNKNOWN].norm().item()), 6)
    if "spec_encoder.tokens.instrument.weight" in final_sd:
        ins_w = final_sd["spec_encoder.tokens.instrument.weight"].float()
        cond_norms["instrument_table_norm"] = round(float(ins_w.norm().item()), 6)
        cond_norms["instrument_unknown_row_norm"] = round(float(ins_w[UNKNOWN_ID["instrument"]].norm().item()), 6)

    cond_ok = all(v > 0.0 for v in cond_norms.values())

    # Module movement checks: adapted modules must move >= min_rel_l2 (1%)
    moved_modules = [g for g in ("spec_heads", "mol_heads", "mol_graphormer", "spec_cond") if g in rel_l2]
    movement_ok = all(rel_l2[g] >= min_rel_l2 for g in moved_modules) and (rel_l2["all_trainable_params"] >= min_rel_l2)

    checks = {
        "best_epoch_ge_1": int(best_epoch) >= 1,
        "module_movement_ge_1pct": movement_ok,
        "alpha_clamp_headroom_ge_5pct": alpha_ok,
        "gamma_clamp_headroom_ge_5pct": gamma_ok,
        "scale_clamp_headroom_ge_5pct": scale_ok,
        "conditioning_and_unknown_norms_nonzero": cond_ok,
        "strip_stereo_false": not bool(model.strip_stereo),
        "all_params_finite": all(bool(torch.isfinite(v).all().item()) for v in final_sd.values() if v.is_floating_point()),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "module_rel_l2": rel_l2,
        "scalars": {
            "alpha": alpha,
            "gamma": gamma,
            "max_gamma": max_gamma,
            "scale": scale,
            "min_scale": min_scale,
            "max_scale": max_scale,
            "scale_ceiling_frac": round(scale / max(max_scale, 1e-12), 6),
        },
        "conditioning_norms": cond_norms,
    }


def hard_isomer_flare_loss(
    model: FlareMaxSimModel,
    spec_out: dict[str, torch.Tensor],
    pos_mol_out: dict[str, torch.Tensor],
    neg_mol_out: dict[str, torch.Tensor],
    neg_owner_idx: torch.Tensor,
    *,
    margin: float = 0.08,
    margin_weight: float = 0.50,
    inbatch_weight: float = 0.35,
    aux_maxsim_weight: float = 0.20,
    top_k_margin: int = 3,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Combined Hard-CHO-Isomer InfoNCE + Top-K Margin + In-Batch InfoNCE + Soft Scalar Barrier on FLARE `combined` score."""
    b = spec_out["global_vec"].shape[0]
    dev = spec_out["global_vec"].device
    target = torch.arange(b, device=dev)
    scale = model.scorer.scale

    # 1) Score all (B, B) positive pairs for in-batch InfoNCE + diagonal positive scores
    pos_scores = model.score_all_pairs(spec_out, pos_mol_out)
    s_pos_mat = pos_scores["score"]  # (B, B)
    ms_pos_mat = pos_scores["maxsim"]  # (B, B)
    s_pos_diag = s_pos_mat.diagonal()  # (B,)
    ms_pos_diag = ms_pos_mat.diagonal()  # (B,)

    logits_s2m = scale * s_pos_mat
    loss_inbatch = 0.5 * (
        F.cross_entropy(logits_s2m, target) + F.cross_entropy(logits_s2m.T, target)
    )

    # 2) Score each query against its own K_neg same-formula hard isomers
    owner = neg_owner_idx.to(dev)
    neg_scores = model.score_all_pairs(spec_out, neg_mol_out)
    s_neg_mat = neg_scores["score"]  # (B, M)
    ms_neg_mat = neg_scores["maxsim"]  # (B, M)

    own_mask = owner[None, :] == target[:, None]  # (B, M)
    has_own = own_mask.any(dim=1)

    if bool(has_own.any()):
        # Hard-isomer InfoNCE on combined score
        s_neg_own = s_neg_mat.masked_fill(~own_mask, -1e4)
        iso_logits = scale * torch.cat([s_pos_diag.unsqueeze(1), s_neg_own], dim=1)[has_own]
        # Re-mask non-owned columns to -inf after scaling
        iso_mask = torch.cat([torch.ones((b, 1), dtype=torch.bool, device=dev), own_mask], dim=1)[has_own]
        iso_logits = iso_logits.masked_fill(~iso_mask, float("-inf"))
        iso_target = torch.zeros(iso_logits.shape[0], dtype=torch.long, device=dev)
        loss_hard_nce = F.cross_entropy(iso_logits, iso_target)

        # Auxiliary MaxSim-only hard-isomer InfoNCE
        ms_neg_own = ms_neg_mat.masked_fill(~own_mask, -1e4)
        iso_ms_logits = scale * torch.cat([ms_pos_diag.unsqueeze(1), ms_neg_own], dim=1)[has_own]
        iso_ms_logits = iso_ms_logits.masked_fill(~iso_mask, float("-inf"))
        loss_hard_ms = F.cross_entropy(iso_ms_logits, iso_target)

        # Top-K hard-isomer margin loss on combined score
        k_eff = min(int(top_k_margin), int(s_neg_own.shape[1]))
        top_neg = torch.topk(s_neg_own[has_own], k=k_eff, dim=1).values  # (B_own, k_eff)
        top_valid = top_neg > -1e3
        gap = s_pos_diag[has_own].unsqueeze(1) - top_neg
        m_viol = F.relu(float(margin) - gap) * top_valid.float()
        loss_margin = m_viol.sum() / top_valid.float().sum().clamp(min=1.0)
    else:
        loss_hard_nce = loss_inbatch.new_zeros(())
        loss_hard_ms = loss_inbatch.new_zeros(())
        loss_margin = loss_inbatch.new_zeros(())

    # 3) Soft scalar barrier keeping scale, alpha, gamma comfortably inside clamp bounds (>= 10% headroom)
    max_s = float(math.exp(model.scorer.max_log_scale))
    min_s = float(math.exp(model.scorer.min_log_scale))
    alpha = model.scorer.alpha
    gamma = model.scorer.gamma
    max_g = float(model.scorer.max_gamma)
    barrier = (
        0.05 * (F.relu(scale - 0.80 * max_s) / (0.20 * max_s)).pow(2)
        + 0.05 * (F.relu(5.0 * min_s - scale) / (4.0 * min_s)).pow(2)
        + 0.05 * (F.relu(alpha - 0.85) / 0.15).pow(2)
        + 0.05 * (F.relu(0.15 - alpha) / 0.15).pow(2)
        + 0.05 * (F.relu(gamma - 0.85 * max_g) / (0.15 * max_g)).pow(2)
        + 0.05 * (F.relu(0.15 * max_g - gamma) / (0.15 * max_g)).pow(2)
    )

    total = (
        loss_hard_nce
        + float(margin_weight) * loss_margin
        + float(inbatch_weight) * loss_inbatch
        + float(aux_maxsim_weight) * loss_hard_ms
        + barrier
    )
    metrics = {
        "loss_total": float(total.detach().item()),
        "loss_hard_nce": float(loss_hard_nce.detach().item()),
        "loss_margin": float(loss_margin.detach().item()),
        "loss_inbatch": float(loss_inbatch.detach().item()),
        "loss_hard_ms": float(loss_hard_ms.detach().item()),
    }
    return total, metrics


class ChoFlarePack:
    """In-memory loader for the compact CHO FLARE training pack + bounded LRU graph cache."""

    def __init__(self, pack_dir: Path, *, max_graph_cache: int = 100_000):
        self.pack_dir = Path(pack_dir)
        mol_df = pq.read_table(self.pack_dir / "molecules.parquet").to_pandas()
        spec_tbl = pq.read_table(self.pack_dir / "spectra.parquet")
        struct_df = pq.read_table(self.pack_dir / "structures.parquet").to_pandas()
        pool_tbl = pq.read_table(self.pack_dir / "isomer_pools.parquet")
        val_tbl = pq.read_table(self.pack_dir / "val_panel.parquet")

        self.struct_smiles: list[str] = struct_df["smiles"].astype(str).tolist()
        self.mol_struct_id: np.ndarray = mol_df["struct_id"].to_numpy(dtype=np.int32)
        self.mol_el_class: np.ndarray = mol_df["el_class"].astype(str).to_numpy()
        self.mol_split: np.ndarray = mol_df["split"].astype(str).to_numpy()
        self.mol_is_tims: np.ndarray = mol_df["has_real_timstof"].to_numpy(dtype=bool)

        # Spectra indexed by mol_id
        s_mol = spec_tbl["mol_id"].to_numpy(zero_copy_only=False).astype(np.int32)
        self.s_prec = spec_tbl["precursor_mz"].to_numpy(zero_copy_only=False).astype(np.float32)
        self.s_add = spec_tbl["adduct_id"].to_numpy(zero_copy_only=False).astype(np.int64)
        self.s_inst = spec_tbl["instrument_id"].to_numpy(zero_copy_only=False).astype(np.int64)
        self.s_ev_bits = spec_tbl["energy_bits"].to_numpy(zero_copy_only=False).astype(np.uint32)
        self.s_is_tims = spec_tbl["is_real_timstof"].to_numpy(zero_copy_only=False).astype(bool)
        self.s_mzs: list[list[float]] = spec_tbl["mzs"].to_pylist()
        self.s_its: list[list[float]] = spec_tbl["intensities"].to_pylist()

        self.mol_to_specs: dict[int, np.ndarray] = {}
        by_m: dict[int, list[int]] = collections.defaultdict(list)
        for idx_s, mid in enumerate(s_mol.tolist()):
            by_m[int(mid)].append(idx_s)
        for mid, lst in by_m.items():
            self.mol_to_specs[mid] = np.asarray(lst, dtype=np.int64)

        self.train_pools: dict[int, list[int]] = {
            int(m): list(negs)
            for m, negs in zip(
                pool_tbl["mol_id"].to_pylist(),
                pool_tbl["neg_struct_ids"].to_pylist(),
            )
            if len(negs) > 0 and int(m) in self.mol_to_specs
        }
        self.val_panels: dict[int, list[int]] = {
            int(m): list(negs)
            for m, negs in zip(
                val_tbl["mol_id"].to_pylist(),
                val_tbl["neg_struct_ids"].to_pylist(),
            )
            if len(negs) > 0 and int(m) in self.mol_to_specs
        }

        self.train_cho_mids = np.array(
            [m for m in self.train_pools if self.mol_el_class[m] == "CHO"],
            dtype=np.int32,
        )
        self.train_chno_mids = np.array(
            [m for m in self.train_pools if self.mol_el_class[m] != "CHO"],
            dtype=np.int32,
        )
        self.val_mids = np.array(sorted(self.val_panels.keys()), dtype=np.int32)
        self.graph_cache = CompactGraphCache(max_size=max_graph_cache, strip_stereo=False)

    def get_graph(self, struct_id: int) -> dict[str, Any]:
        smi = self.struct_smiles[int(struct_id)]
        g = self.graph_cache.get(smi)
        if g is None:
            raise RuntimeError(f"Unexpected unsimulable SMILES in pre-verified pack: struct_id={struct_id}, smi={smi!r}")
        return g

    def sample_spec_index(self, mol_id: int, rng: np.random.Generator) -> int:
        sp = self.mol_to_specs[int(mol_id)]
        if len(sp) == 1:
            return int(sp[0])
        # Upweight real timsTOF spectra 2x
        w = np.where(self.s_is_tims[sp], 2.0, 1.0)
        w /= w.sum()
        return int(rng.choice(sp, p=w))

    def make_spec_batch(
        self,
        spec_indices: list[int],
        *,
        rng: np.random.Generator | None = None,
        adduct_dropout: float = 0.0,
        energy_dropout: float = 0.0,
    ) -> Batch:
        b = len(spec_indices)
        specs = np.zeros((b, N_PEAKS + 1, 2), dtype=np.float32)
        adds = np.zeros(b, dtype=np.int64)
        insts = np.zeros(b, dtype=np.int64)
        engs = np.zeros((b, N_ENERGY_BINS + 1), dtype=np.float32)
        for i, si in enumerate(spec_indices):
            specs[i] = build_spec_tensor(self.s_prec[si], self.s_mzs[si], self.s_its[si])
            aid = int(self.s_add[si])
            if rng is not None and adduct_dropout > 0.0 and rng.random() < adduct_dropout:
                aid = UNKNOWN_ID["adduct"]
            adds[i] = aid
            insts[i] = int(self.s_inst[si])
            if rng is not None and energy_dropout > 0.0 and rng.random() < energy_dropout:
                engs[i, ENERGY_UNKNOWN] = 1.0
            else:
                engs[i] = unpack_energy_bits(int(self.s_ev_bits[si]))
        return Batch(
            torch.from_numpy(specs),
            torch.from_numpy(adds),
            torch.from_numpy(insts),
            torch.from_numpy(engs),
        )


def _move_spec_batch(batch: Batch, device: torch.device) -> Batch:
    return Batch(
        batch.spec.to(device),
        batch.adduct.to(device),
        batch.instrument.to(device),
        batch.energy.to(device),
    )


@torch.no_grad()
def evaluate_internal_val(
    model: FlareMaxSimModel,
    pack: ChoFlarePack,
    device: torch.device,
    *,
    max_mols: int | None = None,
    mol_batch_size: int = 128,
) -> dict[str, float]:
    """Deterministic internal validation (fp32, autocast off, `adduct_weights="formate_equal"`)."""
    was_training = model.training
    model.eval()
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else None
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False

    try:
        if max_mols is None or len(pack.val_mids) <= int(max_mols):
            mids = pack.val_mids
        else:
            cap = int(max_mols)
            v_chno = np.array([m for m in pack.val_mids.tolist() if pack.mol_el_class[m] != "CHO"], dtype=np.int32)
            v_cho = np.array([m for m in pack.val_mids.tolist() if pack.mol_el_class[m] == "CHO"], dtype=np.int32)
            n_chno = min(len(v_chno), max(1, cap // 3))
            n_cho = min(len(v_cho), cap - n_chno)
            mids = np.concatenate([v_cho[:n_cho], v_chno[:n_chno]])
        if len(mids) == 0:
            return {"val_cho_mrr": 0.0, "val_chno_tims_mrr": 0.0, "val_tims_mrr": 0.0, "val_composite": 0.0}

        # Collect all unique struct_ids needed across val positives + panels
        uniq_sids_set: set[int] = set()
        for m in mids.tolist():
            uniq_sids_set.add(int(pack.mol_struct_id[m]))
            uniq_sids_set.update(pack.val_panels[m])
        uniq_sids = sorted(uniq_sids_set)

        # Encode all unique val molecules once (fp32, autocast off)
        mol_enc_map: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        with torch.autocast(device_type=device.type, enabled=False):
            for bi in range(0, len(uniq_sids), mol_batch_size):
                sub_sids = uniq_sids[bi : bi + mol_batch_size]
                gs = [pack.get_graph(s) for s in sub_sids]
                gb = collate_compact_graphs(gs)
                validate_compact_graph_batch(gb)
                mo = model.encode_molecules(move_graph_batch(gb, device))
                at = mo["atom_tokens"].detach().cpu()
                gv = mo["global_vec"].detach().cpu()
                for j, sid in enumerate(sub_sids):
                    na = int(gs[j]["num_atoms"])
                    mol_enc_map[sid] = (at[j, :na], gv[j])

        # Score each val molecule with formate_equal adduct-weighted pooling
        adduct_tbl = contrastive.resolve_adduct_weights("formate_equal")
        alpha = float(model.scorer.alpha.detach().item())
        gamma = float(model.scorer.gamma.detach().item())
        d_int = int(model.spec_encoder.d_int)

        rr_cho: list[float] = []
        rr_chno_tims: list[float] = []
        rr_tims: list[float] = []

        with torch.autocast(device_type=device.type, enabled=False):
            for m in mids.tolist():
                sp_idx = pack.mol_to_specs[m].tolist()
                sb = pack.make_spec_batch(sp_idx)
                so = model.encode_spectra(_move_spec_batch(sb, device))

                cand_sids = [int(pack.mol_struct_id[m])] + list(pack.val_panels[m])
                k_n = len(cand_sids)
                max_na = max(int(mol_enc_map[s][0].shape[0]) for s in cand_sids)
                a_t = torch.zeros((k_n, max_na, d_int), dtype=torch.float32)
                a_m = torch.zeros((k_n, max_na), dtype=torch.bool)
                a_g = torch.zeros((k_n, d_int), dtype=torch.float32)
                for j, s in enumerate(cand_sids):
                    t_a, g_a = mol_enc_map[s]
                    na = int(t_a.shape[0])
                    a_t[j, :na] = t_a
                    a_m[j, :na] = True
                    a_g[j] = g_a

                res = score_candidates(
                    so["peak_tokens"],
                    so["peak_mask"],
                    so["peak_weights"],
                    so["global_vec"],
                    a_t.to(device),
                    a_m.to(device),
                    a_g.to(device),
                    alpha=alpha,
                    gamma=gamma,
                )
                mat = res["score"].detach().cpu().numpy().astype(np.float64)  # (S, K)
                add_names = [ADDUCT_VOCAB[int(pack.s_add[si])] for si in sp_idx]
                w_sp = contrastive.adduct_weights(add_names, adduct_tbl)
                pooled = contrastive.weighted_mean(mat, w_sp, capped=False)
                # Conservative tie-breaking (strictly > plus half ties, zero index-0 bias)
                pos_s = pooled[0]
                gt = int(np.sum(pooled[1:] > pos_s))
                eq = int(np.sum(pooled[1:] == pos_s))
                rank = 1.0 + gt + 0.5 * eq
                rr = (1.0 / rank) if rank <= 25.0 else 0.0

                if pack.mol_el_class[m] == "CHO":
                    rr_cho.append(rr)
                elif pack.mol_is_tims[m]:
                    rr_chno_tims.append(rr)
                if pack.mol_is_tims[m]:
                    rr_tims.append(rr)

        m_cho = float(np.mean(rr_cho)) if rr_cho else 0.0
        m_chno = float(np.mean(rr_chno_tims)) if rr_chno_tims else 0.0
        m_tims = float(np.mean(rr_tims)) if rr_tims else 0.0
        comp = 0.65 * m_cho + 0.35 * m_chno if rr_chno_tims else m_cho
        return {
            "val_cho_mrr": round(m_cho, 5),
            "val_chno_tims_mrr": round(m_chno, 5),
            "val_tims_mrr": round(m_tims, 5),
            "val_composite": round(comp, 5),
            "n_val_cho": len(rr_cho),
            "n_val_chno_tims": len(rr_chno_tims),
        }
    finally:
        if prev_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        if was_training:
            model.train()


def train(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    rng = np.random.default_rng(int(args.seed))

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    use_bf16 = (device.type == "cuda") and bool(torch.cuda.is_bf16_supported()) and (not bool(args.no_bf16))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    ram_gib = _system_ram_gib()
    max_cache = 60_000 if ram_gib < 20.0 else 120_000
    eff_bs = int(args.batch_size)
    if device.type == "cuda":
        vram_gib = torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 3)
        if vram_gib < 16.5 and eff_bs > 24:
            log(f"  T4/15GB VRAM guard ({vram_gib:.1f} GiB): clamping batch_size {eff_bs} -> 24")
            eff_bs = 24
    log(f"Device={device}, use_bf16={use_bf16}, RAM={ram_gib:.1f} GiB, graph_cache={max_cache:,}, batch_size={eff_bs}, grad_accum={args.grad_accum}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    log(f"Loading base FLARE v2 checkpoint: {args.base_ckpt}")
    base_sha = sha256_file(Path(args.base_ckpt))
    model, base_meta = FlareMaxSimModel.load(args.base_ckpt, device=device)
    if model.strip_stereo:
        raise RuntimeError("Base checkpoint has strip_stereo=True; refusing to fine-tune stereo-stripped FLARE!")
    model.mixed_precision = use_bf16
    model.configure_fast_path(
        sparse_front_end=True,
        ff_fourier_bf16=use_bf16,
        use_sdpa=True,
        compile_dreams=False,
        compile_graphormer=False,
    )

    # Save exact initial weights BEFORE adjusting log_scale headroom
    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Raise max_scale ceiling to 150.0 and initialize scale=90.0 (close to flare_v2's 99.99 -> zero
    # temperature shock, while giving 40% clamp headroom well above the 5% ML/DL Health Gate 2!).
    with torch.no_grad():
        old_scale = float(model.scorer.scale.item())
        model.scorer.max_log_scale = math.log(float(args.max_scale))
        model.scorer.log_scale.fill_(math.log(float(args.init_scale)))
        new_scale = float(model.scorer.scale.item())
    log(
        f"  Warm-start scorer.scale: {old_scale:.2f} -> {new_scale:.2f} "
        f"(clamp bounds [{math.exp(model.scorer.min_log_scale):.1f}, {math.exp(model.scorer.max_log_scale):.1f}], "
        f"headroom={100.0 * (1.0 - new_scale / math.exp(model.scorer.max_log_scale)):.1f}%)"
    )

    log(f"Loading CHO FLARE training pack: {args.pack}")
    pack = ChoFlarePack(Path(args.pack), max_graph_cache=max_cache)
    log(
        f"  Train pools: CHO={len(pack.train_cho_mids):,}, CHNO={len(pack.train_chno_mids):,}; "
        f"Val panels: {len(pack.val_mids):,}; unique structures: {len(pack.struct_smiles):,}"
    )

    ema = ModelEMA(model, decay=float(args.ema_decay))
    opt = build_optimizer(
        model,
        lr_spec_backbone=float(args.lr_spec_backbone),
        lr_spec_cond=float(args.lr_spec_cond),
        lr_mol_graphormer=float(args.lr_mol_graphormer),
        lr_heads=float(args.lr_heads),
        lr_scorer=float(args.lr_scorer),
        weight_decay=float(args.weight_decay),
    )

    # Estimate steps per epoch
    n_cho = len(pack.train_cho_mids)
    n_cho_per_batch = max(1, int(round(eff_bs * (1.0 - float(args.replay_frac)))))
    n_chno_per_batch = max(0, eff_bs - n_cho_per_batch)
    steps_per_epoch = max(1, n_cho // n_cho_per_batch)
    if args.max_steps_per_epoch is not None and int(args.max_steps_per_epoch) > 0:
        steps_per_epoch = min(steps_per_epoch, int(args.max_steps_per_epoch))
    total_opt_steps = max(1, (steps_per_epoch * int(args.epochs)) // max(1, int(args.grad_accum)))
    warmup_steps = max(10, int(0.08 * total_opt_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = min(1.0, float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps)))
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    # Epoch-0 baseline validation (logged only — NEVER saved as best_ema.pt!)
    val0 = evaluate_internal_val(model, pack, device, max_mols=args.val_max_mols)
    log(f"[epoch 0 baseline] {val0}")

    history: list[dict[str, Any]] = [{"epoch": 0, "step": 0, "val": val0, "scalars": model.scorer.scalar_values()}]
    best_score = float("-inf")
    best_epoch = 0
    best_step = 0
    best_val: dict[str, float] = {}
    best_ema_sd: dict[str, torch.Tensor] | None = None

    global_step = 0
    opt_step = 0
    for epoch in range(1, int(args.epochs) + 1):
        ep_t0 = time.time()
        model.train()
        cho_order = rng.permutation(pack.train_cho_mids)
        chno_pool = pack.train_chno_mids

        ep_losses: list[float] = []
        ep_hard_nce: list[float] = []
        ep_margin: list[float] = []
        opt.zero_grad(set_to_none=True)

        for st in range(steps_per_epoch):
            c_lo = (st * n_cho_per_batch) % len(cho_order)
            c_mids = cho_order[c_lo : c_lo + n_cho_per_batch].tolist()
            if len(c_mids) < n_cho_per_batch:
                c_mids.extend(cho_order[: n_cho_per_batch - len(c_mids)].tolist())
            r_mids = (
                rng.choice(chno_pool, size=n_chno_per_batch, replace=len(chno_pool) < n_chno_per_batch).tolist()
                if (n_chno_per_batch > 0 and len(chno_pool) > 0)
                else []
            )
            batch_mids = c_mids + r_mids
            spec_ids = [pack.sample_spec_index(m, rng) for m in batch_mids]
            sb = _move_spec_batch(
                pack.make_spec_batch(
                    spec_ids,
                    rng=rng,
                    adduct_dropout=float(args.adduct_dropout),
                    energy_dropout=float(args.energy_dropout),
                ),
                device,
            )

            pos_gs = [pack.get_graph(int(pack.mol_struct_id[m])) for m in batch_mids]
            pos_gb = move_graph_batch(collate_compact_graphs(pos_gs), device)

            neg_gs: list[dict[str, Any]] = []
            neg_owners: list[int] = []
            k_neg = int(args.k_neg)
            for bi, m in enumerate(batch_mids):
                pool = pack.train_pools[int(m)]
                if len(pool) <= k_neg:
                    chosen = pool
                else:
                    # Mix top-hardest half + random from remaining pool
                    half = max(1, k_neg // 2)
                    top_p = pool[: min(len(pool), half * 2)]
                    p1 = rng.choice(top_p, size=min(half, len(top_p)), replace=False).tolist()
                    rem_p = [x for x in pool if x not in set(p1)]
                    need = k_neg - len(p1)
                    p2 = rng.choice(rem_p, size=min(need, len(rem_p)), replace=False).tolist() if rem_p and need > 0 else []
                    chosen = p1 + p2
                for sid in chosen:
                    neg_gs.append(pack.get_graph(int(sid)))
                    neg_owners.append(bi)

            neg_gb = move_graph_batch(collate_compact_graphs(neg_gs), device)
            neg_owner_t = torch.tensor(neg_owners, dtype=torch.long, device=device)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                spec_out = model.encode_spectra(sb)
                pos_out = model.encode_molecules(pos_gb)
                neg_out = model.encode_molecules(neg_gb)

            # Losses strictly in fp32 (autocast off)
            with torch.autocast(device_type=device.type, enabled=False):
                loss, l_metrics = hard_isomer_flare_loss(
                    model,
                    spec_out,
                    pos_out,
                    neg_out,
                    neg_owner_t,
                    margin=float(args.margin),
                    margin_weight=float(args.margin_weight),
                    inbatch_weight=float(args.inbatch_weight),
                    aux_maxsim_weight=float(args.aux_maxsim_weight),
                )

            scaled_loss = loss / float(max(1, int(args.grad_accum)))
            scaled_loss.backward()
            global_step += 1

            if (st + 1) % max(1, int(args.grad_accum)) == 0 or (st + 1) == steps_per_epoch:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(args.grad_clip))
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                ema.update(model)
                opt_step += 1

            ep_losses.append(l_metrics["loss_total"])
            ep_hard_nce.append(l_metrics["loss_hard_nce"])
            ep_margin.append(l_metrics["loss_margin"])

            if (st + 1) % max(1, int(args.log_every)) == 0 or (st + 1) == steps_per_epoch:
                sc = model.scorer.scalar_values()
                log(
                    f"  ep {epoch}/{args.epochs} st {st + 1}/{steps_per_epoch} "
                    f"loss={np.mean(ep_losses[-20:]):.4f} hard={np.mean(ep_hard_nce[-20:]):.4f} "
                    f"mgn={np.mean(ep_margin[-20:]):.4f} scale={sc['scale']:.1f} a={sc['alpha']:.3f} g={sc['gamma']:.3f}"
                )

        # Evaluate EMA model on internal validation panel
        backup = ema.load_into(model)
        val_m = evaluate_internal_val(model, pack, device, max_mols=args.val_max_mols)
        ep_s = round(time.time() - ep_t0, 1)
        sc_ema = model.scorer.scalar_values()
        log(f"[epoch {epoch} EMA | {ep_s}s] {val_m} scalars={sc_ema}")

        score_cur = float(val_m["val_composite"])
        if score_cur > best_score:
            best_score = score_cur
            best_epoch = epoch
            best_step = opt_step
            best_val = dict(val_m)
            best_ema_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            # Save best EMA checkpoint atomically right away so partial runs are never lost
            ckpt_path = out_dir / "cho_flare_best_ema.pt"
            model.save(
                ckpt_path,
                config={
                    "run_name": "track3_cho_flare",
                    "base_checkpoint": Path(args.base_ckpt).name,
                    "base_checkpoint_sha256": base_sha,
                    "strip_stereo": False,
                    "intensity_transform": str(base_meta.get("intensity_transform", "linear")),
                    "epochs": int(args.epochs),
                    "batch_size": eff_bs,
                    "grad_accum": int(args.grad_accum),
                    "k_neg": int(args.k_neg),
                    "replay_frac": float(args.replay_frac),
                    "seed": int(args.seed),
                },
                extra={
                    "epoch": best_epoch,
                    "step": best_step,
                    "val": best_val,
                    "scalars": sc_ema,
                    "ema_decay": float(args.ema_decay),
                    "ema_updates": ema.num_updates,
                },
            )
            log(f"  -> New best EMA saved (epoch={best_epoch}, val_composite={best_score:.5f})")

        # Restore live model weights for next epoch
        model.load_state_dict(backup, strict=True)
        history.append(
            {
                "epoch": epoch,
                "step": opt_step,
                "epoch_seconds": ep_s,
                "train_loss": round(float(np.mean(ep_losses)), 5),
                "train_hard_nce": round(float(np.mean(ep_hard_nce)), 5),
                "train_margin": round(float(np.mean(ep_margin)), 5),
                "val": val_m,
                "scalars": sc_ema,
            }
        )

        # Graceful wall-clock stop at epoch boundary (always after >= 1 epoch!)
        elapsed = time.time() - t0
        if float(args.max_train_seconds) > 0 and (elapsed + ep_s * 0.9) >= float(args.max_train_seconds):
            log(f"Graceful wall-clock stop after epoch {epoch} (elapsed={elapsed:.1f}s, limit={args.max_train_seconds}s)")
            break

    # Load best EMA weights back to compute exact health record
    assert best_ema_sd is not None and best_epoch >= 1
    model.load_state_dict(best_ema_sd, strict=True)
    ckpt_path = out_dir / "cho_flare_best_ema.pt"
    ckpt_sha = sha256_file(ckpt_path)

    health = evaluate_model_health(
        model,
        init_sd,
        best_epoch=best_epoch,
        min_rel_l2=float(args.min_rel_l2),
    )
    record = {
        "schema": "track3_cho_flare_record/v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint": ckpt_path.name,
        "checkpoint_sha256": ckpt_sha,
        "base_checkpoint": Path(args.base_ckpt).name,
        "base_checkpoint_sha256": base_sha,
        "best_epoch": best_epoch,
        "best_step": best_step,
        "val_baseline": val0,
        "val_best": best_val,
        "health": health,
        "elapsed_seconds": round(time.time() - t0, 1),
    }

    (out_dir / "cho_flare_best_ema.record.json").write_text(json.dumps(record, indent=2) + "\n")
    (out_dir / "train_log.json").write_text(json.dumps(history, indent=2) + "\n")
    log(f"FINISHED in {record['elapsed_seconds']}s | best_epoch={best_epoch} | health.passed={health['passed']}")
    if not health["passed"]:
        log(f"WARNING: Health checks failed: {json.dumps(health['checks'])}")
    return record


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Hard-CHO-isomer Peak-to-Atom MaxSim fine-tuner for FLARE v2.")
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--base-ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--k-neg", type=int, default=12)
    ap.add_argument("--replay-frac", type=float, default=0.28)
    ap.add_argument("--lr-spec-backbone", type=float, default=1.5e-5)
    ap.add_argument("--lr-spec-cond", type=float, default=5e-5)
    ap.add_argument("--lr-mol-graphormer", type=float, default=3.0e-5)
    ap.add_argument("--lr-heads", type=float, default=1.2e-4)
    ap.add_argument("--lr-scorer", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.990)
    ap.add_argument("--init-scale", type=float, default=90.0)
    ap.add_argument("--max-scale", type=float, default=150.0)
    ap.add_argument("--margin", type=float, default=0.08)
    ap.add_argument("--margin-weight", type=float, default=0.50)
    ap.add_argument("--inbatch-weight", type=float, default=0.35)
    ap.add_argument("--aux-maxsim-weight", type=float, default=0.20)
    ap.add_argument("--adduct-dropout", type=float, default=0.05)
    ap.add_argument("--energy-dropout", type=float, default=0.35)
    ap.add_argument("--max-train-seconds", type=float, default=2000.0)
    ap.add_argument("--max-steps-per-epoch", type=int, default=300)
    ap.add_argument("--val-max-mols", type=int, default=600)
    ap.add_argument("--min-rel-l2", type=float, default=0.01)
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261201)
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
