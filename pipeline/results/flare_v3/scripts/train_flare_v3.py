"""FLARE v3 Trainer: fixes every FLARE v2 / DreaMS audit finding with strict zero-leakage & multi-simulator support.

Audit fixes integrated cleanly:
  1. `attention_mask_mode="key"` + `use_instrument_token=True` + `condition_dropout=0.10` (unknown & rare
     adduct/instrument embeddings actively receive gradients instead of remaining 0.0000).
  2. Selective unfreezing of the top 3-4 DreaMS transformer layers (`unfreeze_top_layers=4`) with layerwise
     LR decay (`lr_dreams_top=8e-5`, `dreams_layer_decay=0.75`) eliminating the 0.21%-0.38% frozen-backbone stall,
     plus per-layer `rel_l2` movement logged every epoch.
  3. Removed `100.0` scale clamp: configurable `max_scale=400.0` saved in checkpoint metadata, with explicit
     warning whenever `scale >= 0.95 * max_scale`.
  4. Widened `d_int=256` with 2-layer LayerNorm+GELU residual projections (`proj_kind="res_ln"`) fixing the
     34/128 effective-rank collapse, plus `k_negatives=16` (configurable up to 32) exact-formula hard isomers.
  5. `(adduct, collision_energy, instrument)` conditioned Graphormer (`condition_molecule=True`, zero-initialized
     input additive + output FiLM preserving exact step-0 GLACIER warm-start!) trained with owner-matched
     hard-negative conditions + shortcut-proof `mask_mismatched_conditions=True` + `hard_isomer_weight=0.30`.
  6. Multi-simulator synthetic manifests (`--simulated-manifests` supporting `sim_factory` + `sim_factory_v2`
     + future GLACIER v3 stores seamlessly) with superset zero-leakage assertions.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
from typing import Any

_THIS = Path(__file__).resolve()
for _cand in (_THIS.parents[4] if len(_THIS.parents) >= 5 else None, _THIS.parents[1] if len(_THIS.parents) >= 2 else None, Path("/content/work")):
    if _cand is not None and (_cand / "pipeline").is_dir():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from clean.adducts import ADDUCTS  # noqa: E402
from pipeline.flare._dreams import ScaleNorm  # noqa: E402
from pipeline.flare.data import (  # noqa: E402
    ExactFormulaGraphSampler,
    LIBRARY_COLUMNS,
    MoleculeSampler,
    ParallelGraphFeaturizer,
    SpectrumStore,
    SubsetSampler,
    assert_zero_leakage,
    build_row_sampling_cdfs,
    featurize_smiles_parallel,
    filter_simulable_parallel,
    interleave,
    key_hash,
    move_spec_batch,
    parse_adduct_or_source_weights,
    pin_spec_batch,
    read_key_file,
    resolve_simulated_manifests,
    split_val_neg_pool_keys,
)
from pipeline.flare.graph_data import (  # noqa: E402
    collate_compact_graphs,
    move_graph_batch,
    strip_stereo_smiles,
    validate_compact_graph_batch,
)
from pipeline.flare.model import FlareMaxSimModel  # noqa: E402
from pipeline.isomer_rank import contrastive  # noqa: E402
from pipeline.isomer_rank.featurise import (  # noqa: E402
    ADDUCT_VOCAB,
    ENERGY_UNKNOWN,
    N_ENERGY_BINS,
    SIMULATED_INSTRUMENT_ID,
    UNKNOWN_ID,
    VOCAB_SIZES,
    VOCAB_SIZES_V31,
)

SIMULATED_SEED_OFFSET = 7919
DEFAULT_RANKER_INIT = "/home/dean/mass-spec/build/isomer_rank/ranker/ranker_v2_v2_B_best.pt"
DEFAULT_GLACIER_INIT = "/home/dean/mass-spec/build/glacier/s3_arm3_v2.pt"

TARGET_10_ADDUCTS: tuple[str, ...] = (
    "[M+H]+",
    "[M-H]-",
    "[M+CH2O2-H]-",
    "[M+Na]+",
    "[M+K]+",
    "[M+NH4]+",
    "[M-H2O+H]+",
    "[M-2H2O+H]+",
    "[M+Cl]-",
    "[M-H2O-H]-",
)
RARE_ADDUCTS: frozenset[str] = frozenset(TARGET_10_ADDUCTS) - {"[M+H]+"}
LIBRARY_ADDUCT_PRESETS: dict[str, dict[str, float]] = {
    "balanced_target": {
        "[M+H]+": 1.0,
        "[M-H]-": 2.0,
        "[M+CH2O2-H]-": 3.0,
        "[M+Na]+": 5.0,
        "[M+K]+": 6.0,
        "[M+NH4]+": 4.0,
        "[M-H2O+H]+": 6.0,
        "[M-2H2O+H]+": 6.0,
        "[M+Cl]-": 5.0,
        "[M-H2O-H]-": 8.0,
        "__other__": 0.1,
    },
    "equal_adduct": {a: 1.0 for a in ADDUCT_VOCAB},
}
_NO_DECAY_MODULE_TYPES = (
    nn.LayerNorm,
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.GroupNorm,
    nn.Embedding,
    ScaleNorm,
) + ((nn.RMSNorm,) if hasattr(nn, "RMSNorm") else ())


class HealthGateError(RuntimeError):
    """Raised when a training run violates Mandatory ML/DL Model-Health Gates under strict mode."""


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp.write_text(text)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_torch_save(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _adduct_polarity(adduct: str) -> str:
    info = ADDUCTS.get(adduct)
    if info is None:
        return "unknown"
    return "positive" if int(info[0]) > 0 else "negative"


def parse_library_adduct_weights(spec: str) -> dict[int, float] | None:
    spec = (spec or "").strip()
    if not spec:
        return None
    if spec in LIBRARY_ADDUCT_PRESETS:
        raw_map = dict(LIBRARY_ADDUCT_PRESETS[spec])
        other_w = float(raw_map.pop("__other__", 1.0))
        return {i: float(raw_map.get(ad, other_w)) for i, ad in enumerate(ADDUCT_VOCAB)}
    parsed: dict[str, float] = {}
    for item in [x.strip() for x in spec.split(",") if x.strip()]:
        key, sep, val = item.rpartition(":")
        if not sep or not key.strip():
            raise ValueError(f"cannot parse library_adduct_weights {item!r}")
        w = float(val.strip())
        if w < 0.0 or not math.isfinite(w):
            raise ValueError(f"invalid weight {w} for {key!r}")
        parsed[key.strip()] = w
    other_w = parsed.pop("__other__", 1.0)
    unknown = [k for k in parsed if k not in ADDUCT_VOCAB]
    if unknown:
        raise ValueError(f"unknown adduct(s) in library_adduct_weights: {unknown}")
    out = {i: float(parsed.get(ad, other_w)) for i, ad in enumerate(ADDUCT_VOCAB)}
    if sum(out.values()) <= 0.0:
        raise ValueError(f"library_adduct_weights {spec!r} must have positive sum")
    return out


def compute_condition_signature(adduct: torch.Tensor, instrument: torch.Tensor, energy: torch.Tensor) -> torch.Tensor:
    """Exact bijective `(adduct, instrument, 31-bit energy_multihot)` int64 signature for shortcut-proof masking.

    Layout (41 bits, fits collision-free in signed int64):
      - bits [0..30]: exact 31-channel binary energy multi-hot (`energy > 0.5`)
      - bits [31..35]: instrument ID (5 bits, vocab size <= 32)
      - bits [36..41]: adduct ID (6 bits, vocab size <= 64)

    Two spectra share the same signature IF AND ONLY IF they supply the exact same `(adduct, instrument, energy)`
    inputs to `ConditionTokens` and `MoleculeConditioner`, eliminating any coarse-bucket CE leakage.
    """
    n_e = int(energy.shape[1])
    if n_e > 31:
        raise ValueError(f"energy vector dim {n_e} exceeds 31-bit bijective signature layout")
    bits = (energy > 0.5).to(torch.int64)
    shifts = torch.arange(n_e, device=energy.device, dtype=torch.int64)
    energy_mask = (bits << shifts).sum(dim=1)
    return (adduct.to(torch.int64) << 36) | (instrument.to(torch.int64) << 31) | energy_mask


def _flare_conditioning_tables(model: FlareMaxSimModel) -> dict[str, tuple[str, nn.Parameter]]:
    """Map every active FLARE conditioning embedding table to `(kind, weight_param)`."""
    toks = model.spec_encoder.tokens
    tables: dict[str, tuple[str, nn.Parameter]] = {
        "spec.tokens.adduct": ("adduct", toks.adduct.weight),
        "spec.tokens.energy": ("energy", toks.energy.weight),
    }
    if toks.instrument is not None:
        tables["spec.tokens.instrument"] = ("instrument", toks.instrument.weight)
    mc = model.mol_encoder.conditioner
    if mc is not None:
        tables["mol.conditioner.in_adduct"] = ("adduct", mc.in_adduct.weight)
        tables["mol.conditioner.in_energy"] = ("energy", mc.in_energy.weight)
        tables["mol.conditioner.out_adduct"] = ("adduct", mc.out_adduct.weight)
        tables["mol.conditioner.out_energy"] = ("energy", mc.out_energy.weight)
        if mc.in_instrument is not None:
            tables["mol.conditioner.in_instrument"] = ("instrument", mc.in_instrument.weight)
        if mc.out_instrument is not None:
            tables["mol.conditioner.out_instrument"] = ("instrument", mc.out_instrument.weight)
    return tables


def _check_embedding_table_rows(
    weight: torch.Tensor,
    active_rows: list[int] | None = None,
    *,
    init_weight: torch.Tensor | None = None,
    min_norm: float = 1e-6,
    min_delta: float = 1e-6,
) -> dict[str, Any]:
    w = weight.detach().float().cpu()
    n_total = int(w.shape[0])
    rows = sorted({int(r) for r in active_rows if 0 <= int(r) < n_total}) if active_rows is not None else list(range(n_total))
    row_norms = w.norm(dim=-1)
    row_deltas = (w - init_weight.detach().float().cpu()).norm(dim=-1) if init_weight is not None else None
    dead: list[int] = []
    unmoved: list[int] = []
    min_seen = float("inf")
    min_delta_seen = float("inf")
    for r in rows:
        nv = float(row_norms[r].item())
        if not math.isfinite(nv) or nv <= min_norm:
            dead.append(r)
        if math.isfinite(nv) and nv < min_seen:
            min_seen = nv
        if row_deltas is not None:
            dv = float(row_deltas[r].item())
            if not math.isfinite(dv) or dv <= min_delta:
                unmoved.append(r)
            if math.isfinite(dv) and dv < min_delta_seen:
                min_delta_seen = dv
    return {
        "total_rows": n_total,
        "checked_rows": len(rows),
        "dead_rows": dead,
        "unmoved_rows": unmoved,
        "min_row_l2": round(0.0 if not rows or not math.isfinite(min_seen) else min_seen, 6),
        "min_row_delta_l2": (
            round(0.0 if not rows or not math.isfinite(min_delta_seen) else min_delta_seen, 6)
            if row_deltas is not None
            else None
        ),
        "ok": len(dead) == 0 and len(unmoved) == 0 and len(rows) > 0,
    }


def evaluate_flare_health_gate(
    model: FlareMaxSimModel,
    movement: dict[str, Any],
    best_epoch: int,
    completed_epochs: int,
    cfg: "TrainConfig",
    *,
    active_rows: dict[str, list[int]] | None = None,
    cond_init_weights: dict[str, torch.Tensor] | None = None,
    rare_rows: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Mandatory ML/DL Health Gates (#1 & #2): movement >= 1%, no step-0 revert, scalar headroom >= 5%, per-row norms & deltas."""
    te = model.spec_encoder.backbone.transformer_encoder
    n_layers = int(te.n_layers)
    n_unf = n_layers if (cfg.unfreeze_top_layers < 0 or cfg.unfreeze_top_layers >= n_layers) else int(cfg.unfreeze_top_layers)
    first_unf = n_layers - n_unf
    unfrozen_rels = [
        float(movement[f"dreams_layer_{i}"]["rel_l2"])
        for i in range(first_unf, n_layers)
        if f"dreams_layer_{i}" in movement
    ]
    unfrozen_min_rel = min(unfrozen_rels) if unfrozen_rels else 0.0

    n_gr_layers = len(model.mol_encoder.graphormer.layers)
    gr_rels = [
        float(movement[f"graphormer_layer_{i}"]["rel_l2"])
        for i in range(n_gr_layers)
        if f"graphormer_layer_{i}" in movement
    ]
    if "graphormer_input" in movement:
        gr_rels.append(float(movement["graphormer_input"]["rel_l2"]))
    graphormer_min_rel = min(gr_rels) if gr_rels else 0.0
    heads_rel = float((movement.get("heads") or {}).get("rel_l2", 0.0))
    mol_cond_rel = float((movement.get("mol_conditioner") or {}).get("rel_l2", 0.0))

    sc = model.scorer.scalar_values()
    min_sc = float(model.scorer.min_scale)
    max_sc = float(model.scorer.max_scale)
    max_g = float(model.scorer.max_gamma)
    scale_clamped = bool(sc["scale"] <= min_sc * 1.05 or sc["scale"] >= max_sc * 0.95)
    alpha_clamped = bool(sc["alpha"] <= 0.05 or sc["alpha"] >= 0.95)
    gamma_clamped = bool(sc["gamma"] <= 0.05 * max_g or sc["gamma"] >= 0.95 * max_g)
    within_5pct = bool(scale_clamped or alpha_clamped or gamma_clamped)

    unk_ad = float(movement.get("probe_adduct_unknown_l2", 0.0))
    unk_in = float(movement.get("probe_instrument_unknown_l2", 0.0))

    table_checks: dict[str, Any] = {}
    rare_checks: dict[str, Any] = {}
    for tname, (kind, param) in _flare_conditioning_tables(model).items():
        rows_k = active_rows.get(kind) if active_rows is not None else None
        init_w = cond_init_weights.get(tname) if cond_init_weights is not None else None
        table_checks[tname] = _check_embedding_table_rows(param, rows_k, init_weight=init_w)
        if rare_rows is not None:
            r_list = rare_rows.get(kind) or []
            if r_list:
                rc = _check_embedding_table_rows(param, r_list, init_weight=init_w)
                rare_checks[tname] = {
                    "checked_rare_rows": rc["checked_rows"],
                    "dead_rows": rc["dead_rows"],
                    "unmoved_rows": rc["unmoved_rows"],
                }
    all_cond_rows_live = all(bool(tc["ok"]) for tc in table_checks.values())

    checks = {
        "not_step0_revert": bool(best_epoch > 0),
        "unfrozen_moved_ge_1pct": bool((unfrozen_min_rel >= 0.01) if n_unf > 0 else True),
        "graphormer_moved_ge_1pct": bool(graphormer_min_rel >= 0.01),
        "heads_moved_ge_1pct": bool(heads_rel >= 0.01),
        "mol_conditioner_moved_ge_1pct": bool((mol_cond_rel >= 0.01) if model.is_molecule_conditioned else True),
        "unknown_adduct_nonzero": bool(unk_ad > 1e-6),
        "unknown_instrument_nonzero": bool((unk_in > 1e-6) if cfg.use_instrument_token else True),
        "conditioning_rows_live": bool(all_cond_rows_live),
        "scalar_unclamped": bool(not within_5pct),
    }
    failures = [k for k, ok in checks.items() if not ok]
    enforced = int(completed_epochs) >= int(cfg.min_epochs_for_health_gate)
    return {
        "enforced": enforced,
        "strict": bool(cfg.strict_health_gate),
        "completed_epochs": int(completed_epochs),
        "min_epochs_for_health_gate": int(cfg.min_epochs_for_health_gate),
        "best_epoch": int(best_epoch),
        "reverted_to_step0": bool(best_epoch == 0),
        "unfrozen_dreams_layers": list(range(first_unf, n_layers)),
        "unfrozen_min_rel_l2": round(unfrozen_min_rel, 6),
        "dreams_final_norm_rel_l2": (
            round(float(movement["dreams_final_norm"]["rel_l2"]), 6)
            if "dreams_final_norm" in movement
            else None
        ),
        "gate1_1pct_exempt_buckets": {
            "dreams_final_norm": (
                "1D LayerNorm scale/bias initialized at 1.0 (~1K params); naturally moves 0.1-0.8% "
                "under healthy training and is exempt from the >=1% dense-matrix floor (logged for observability)."
            )
        },
        "graphormer_min_rel_l2": round(graphormer_min_rel, 6),
        "heads_rel_l2": round(heads_rel, 6),
        "mol_conditioner_rel_l2": round(mol_cond_rel, 6),
        "probe_adduct_unknown_l2": round(unk_ad, 6),
        "probe_instrument_unknown_l2": round(unk_in, 6),
        "conditioning_row_checks": table_checks,
        "informational_rare_row_checks": rare_checks,
        "scalar_headroom": {
            "scale": sc["scale"],
            "min_scale": min_sc,
            "max_scale": max_sc,
            "scale_ceiling_frac": sc["scale_ceiling_frac"],
            "scale_clamped": scale_clamped,
            "alpha": sc["alpha"],
            "alpha_clamped": alpha_clamped,
            "gamma": sc["gamma"],
            "max_gamma": max_g,
            "gamma_clamped": gamma_clamped,
            "within_5pct_of_bound": within_5pct,
        },
        "checks": checks,
        "health_gate_failures": failures,
        "health_gate_passed": len(failures) == 0,
    }


def evaluate_flare_epoch1_sanity(
    model: FlareMaxSimModel,
    movement: dict[str, Any],
    cfg: "TrainConfig",
    *,
    backbones_unfrozen: bool = True,
) -> dict[str, Any]:
    """Fast-fail Epoch-1 health probe: catches NaN/Inf weights, clamped scalars, or frozen optimizer after 1 epoch."""
    nonfinite: list[str] = []
    for name, p in model.named_parameters():
        if not torch.isfinite(p.detach()).all():
            nonfinite.append(name)
    for name, b in model.named_buffers():
        if b.is_floating_point() and not torch.isfinite(b.detach()).all():
            nonfinite.append(name)

    sc = model.scorer.scalar_values()
    for sk in ("scale", "alpha", "gamma"):
        if not math.isfinite(float(sc[sk])):
            nonfinite.append(f"scorer.{sk}")
    finite_ok = len(nonfinite) == 0

    min_sc = float(model.scorer.min_scale)
    max_sc = float(model.scorer.max_scale)
    max_g = float(model.scorer.max_gamma)
    scale_clamped = bool(sc["scale"] <= min_sc * 1.05 or sc["scale"] >= max_sc * 0.95)
    alpha_clamped = bool(sc["alpha"] <= 0.05 or sc["alpha"] >= 0.95)
    gamma_clamped = bool(sc["gamma"] <= 0.05 * max_g or sc["gamma"] >= 0.95 * max_g)
    within_5pct = bool(scale_clamped or alpha_clamped or gamma_clamped)

    te = model.spec_encoder.backbone.transformer_encoder
    n_layers = int(te.n_layers)
    n_unf = n_layers if (cfg.unfreeze_top_layers < 0 or cfg.unfreeze_top_layers >= n_layers) else int(cfg.unfreeze_top_layers)
    top_l = n_layers - 1
    top_rel = float((movement.get(f"dreams_layer_{top_l}") or {}).get("rel_l2", 0.0))
    heads_rel = float((movement.get("heads") or {}).get("rel_l2", 0.0))
    mol_cond_rel = float((movement.get("mol_conditioner") or {}).get("rel_l2", 0.0))

    top_dreams_ok = bool((top_rel > 1e-4) if (n_unf > 0 and backbones_unfrozen) else True)
    heads_ok = bool(heads_rel > 1e-4)
    mol_cond_ok = bool((mol_cond_rel > 1e-4) if model.is_molecule_conditioned else True)

    checks = {
        "finite_weights_and_scalars": finite_ok,
        "scalars_unclamped": bool(not within_5pct),
        "heads_moved_gt_1e4": heads_ok,
        "mol_conditioner_moved_gt_1e4": mol_cond_ok,
        "top_dreams_moved_gt_1e4": top_dreams_ok,
    }
    failures = [k for k, ok in checks.items() if not ok]
    enforced = int(cfg.epochs) >= int(cfg.min_epochs_for_health_gate)
    return {
        "epoch": 1,
        "enforced": enforced,
        "fatal_nonfinite": not finite_ok,
        "nonfinite_tensors": nonfinite[:10],
        "scalars": sc,
        "top_dreams_layer": top_l,
        "top_dreams_rel_l2": round(top_rel, 6),
        "heads_rel_l2": round(heads_rel, 6),
        "mol_conditioner_rel_l2": round(mol_cond_rel, 6),
        "checks": checks,
        "failures": failures,
        "passed": len(failures) == 0,
    }


def _select_flare_val_mrr(
    val: dict[str, Any],
    cfg: "TrainConfig",
    *,
    has_exact_sampler: bool = True,
) -> tuple[float, str]:
    comb = val.get("combined") or {}
    in_blk = comb.get("rest_in_neg_pool") or {}
    if (
        has_exact_sampler
        and cfg.val_select_metric == "in_neg_pool"
        and float(cfg.val_in_neg_pool_frac) > 0.0
        and int(in_blk.get("n", 0)) > 0
    ):
        return float(in_blk.get("mrr@25", 0.0)), "in_neg_pool"
    return float((comb.get("rest") or {}).get("mrr@25", 0.0)), "all"


def _write_checkpoint_record(
    ckpt_path: Path,
    *,
    epoch: int,
    step: int,
    val: dict[str, Any],
    scalars: dict[str, Any],
    movement: dict[str, Any],
    health_gate: dict[str, Any],
    is_ema: bool,
    strip_stereo: bool = True,
    use_simulated_inst_token: bool = True,
    val_select_metric: str = "all",
) -> Path:
    rec_path = ckpt_path.with_suffix(".record.json")
    comb = val.get("combined") or {}
    val_all = float((comb.get("rest") or {}).get("mrr@25", 0.0))
    val_in = float(val.get("val_mrr_in_neg_pool", (comb.get("rest_in_neg_pool") or {}).get("mrr@25", 0.0)))
    val_out = float(val.get("val_mrr_out_neg_pool", (comb.get("rest_out_neg_pool") or {}).get("mrr@25", 0.0)))
    payload = {
        "checkpoint": ckpt_path.name,
        "version": "flare_v3.1",
        "strip_stereo": bool(strip_stereo),
        "use_simulated_inst_token": bool(use_simulated_inst_token),
        "is_ema": bool(is_ema),
        "epoch": int(epoch),
        "step": int(step),
        "val_rest_mrr25": val_all,
        "val_mrr_all": val_all,
        "val_mrr_in_neg_pool": val_in,
        "val_mrr_out_neg_pool": val_out,
        "val_mrr_neg_pool_gap": float(val.get("val_mrr_neg_pool_gap", 0.0)),
        "val_select_metric": str(val_select_metric),
        "scalars": scalars,
        "movement_rel_l2": movement,
        "health_gate": health_gate,
        "health_gate_passed": bool(health_gate["health_gate_passed"]),
        "health_gate_failures": list(health_gate.get("health_gate_failures") or []),
    }
    _atomic_write_text(rec_path, json.dumps(_json_safe(payload), indent=2, default=str) + "\n")
    return rec_path


def _encode_neg_molecules_chunked(
    model: FlareMaxSimModel,
    neg_gb: dict[str, torch.Tensor],
    *,
    adduct: torch.Tensor | None,
    instrument: torch.Tensor | None,
    energy: torch.Tensor | None,
    chunk_size: int,
    use_checkpoint: bool,
    force_checkpoint: bool = False,
) -> dict[str, torch.Tensor]:
    """Encode negative molecule graphs in bounded-VRAM chunks (with activation checkpointing on CUDA)."""
    n_neg = int(neg_gb["num_atoms"].shape[0])
    if chunk_size <= 0 or n_neg <= chunk_size:
        if model.is_molecule_conditioned and adduct is not None:
            return model.encode_molecules(neg_gb, adduct=adduct, instrument=instrument, energy=energy)
        return model.encode_molecules(neg_gb)

    atom_tok_parts: list[torch.Tensor] = []
    atom_msk_parts: list[torch.Tensor] = []
    glob_parts: list[torch.Tensor] = []
    use_ckpt = bool(use_checkpoint and torch.is_grad_enabled() and (force_checkpoint or neg_gb["x"].is_cuda))
    for c0 in range(0, n_neg, chunk_size):
        c1 = min(c0 + chunk_size, n_neg)
        sub_gb = {k: v[c0:c1] for k, v in neg_gb.items()}
        sub_ad = adduct[c0:c1] if adduct is not None else None
        sub_in = instrument[c0:c1] if instrument is not None else None
        sub_en = energy[c0:c1] if energy is not None else None
        if use_ckpt:
            def _fn(x, deg, sp, bf, pei, na, am_in, ad, ins, en):
                gb_d = {
                    "x": x, "degree": deg, "spatial_pos": sp,
                    "bond_feats": bf, "path_edge_idx": pei,
                    "num_atoms": na, "atom_mask": am_in,
                }
                if model.is_molecule_conditioned and ad is not None:
                    mo_c = model.encode_molecules(gb_d, adduct=ad, instrument=ins, energy=en)
                else:
                    mo_c = model.encode_molecules(gb_d)
                return mo_c["atom_tokens"], mo_c["atom_mask"], mo_c["global_vec"]

            at, am, gv = torch.utils.checkpoint.checkpoint(
                _fn,
                sub_gb["x"], sub_gb["degree"], sub_gb["spatial_pos"],
                sub_gb["bond_feats"], sub_gb["path_edge_idx"],
                sub_gb["num_atoms"], sub_gb["atom_mask"],
                sub_ad, sub_in, sub_en,
                use_reentrant=False,
            )
            atom_tok_parts.append(at)
            atom_msk_parts.append(am)
            glob_parts.append(gv)
        else:
            if model.is_molecule_conditioned and sub_ad is not None:
                mo_c = model.encode_molecules(sub_gb, adduct=sub_ad, instrument=sub_in, energy=sub_en)
            else:
                mo_c = model.encode_molecules(sub_gb)
            atom_tok_parts.append(mo_c["atom_tokens"])
            atom_msk_parts.append(mo_c["atom_mask"])
            glob_parts.append(mo_c["global_vec"])
    return {
        "atom_tokens": torch.cat(atom_tok_parts, dim=0),
        "atom_mask": torch.cat(atom_msk_parts, dim=0),
        "global_vec": torch.cat(glob_parts, dim=0),
    }


# ---------------------------------------------------------------------------------------------------
# Per-layer rel_l2 Movement Tracker + ModelEMA (0 ULP frozen-tensor protection)
# ---------------------------------------------------------------------------------------------------

def _clean_state_key(key: str) -> str:
    return key.replace("._orig_mod.", ".").removeprefix("_orig_mod.")


def _host_rss_gb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 3)


def _peak_vram_gb(device: torch.device) -> float:
    if device.type == "cuda" and torch.cuda.is_available():
        return round(float(torch.cuda.max_memory_allocated(device)) / 1e9, 3)
    return 0.0


def _maybe_sync(do_sync: bool) -> None:
    if do_sync:
        torch.cuda.synchronize()


def _module_buckets(model: FlareMaxSimModel) -> dict[str, list[nn.Parameter]]:
    """Group model parameters into clean per-layer and per-module observability buckets."""
    buckets: dict[str, list[nn.Parameter]] = {}

    def _uniq(mod: nn.Module | None) -> list[nn.Parameter]:
        if mod is None:
            return []
        seen: dict[int, nn.Parameter] = {}
        for p in mod.parameters():
            seen.setdefault(id(p), p)
        return list(seen.values())

    bb = model.spec_encoder.backbone
    te = bb.transformer_encoder
    buckets["dreams_front_end"] = _uniq(bb.ff_fourier) + _uniq(bb.ff_peak)
    for i in range(te.n_layers):
        buckets[f"dreams_layer_{i}"] = (
            _uniq(te.atts[i]) + _uniq(te.ffs[i]) + _uniq(te.scales[2 * i]) + _uniq(te.scales[2 * i + 1])
        )
    if te.pre_norm:
        buckets["dreams_final_norm"] = _uniq(te.scales[-1])
    buckets["cond_tokens_adduct"] = [model.spec_encoder.tokens.adduct.weight]
    if model.spec_encoder.tokens.instrument is not None:
        buckets["cond_tokens_instrument"] = [model.spec_encoder.tokens.instrument.weight]
    buckets["cond_tokens_energy"] = [model.spec_encoder.tokens.energy.weight]
    if model.spec_encoder.fourier_ext is not None:
        buckets["fourier_ext"] = [model.spec_encoder.fourier_ext.proj.weight]

    gr = model.mol_encoder.graphormer
    buckets["graphormer_input"] = _uniq(gr.graph_node_feature) + _uniq(gr.graph_attn_bias)
    for i, layer in enumerate(gr.layers):
        buckets[f"graphormer_layer_{i}"] = _uniq(layer)
    if model.mol_encoder.conditioner is not None:
        buckets["mol_conditioner"] = _uniq(model.mol_encoder.conditioner)
    buckets["heads"] = (
        _uniq(model.spec_encoder.peak_proj)
        + _uniq(model.spec_encoder.global_proj)
        + _uniq(model.spec_encoder.peak_gate)
        + _uniq(model.mol_encoder.atom_proj)
        + _uniq(model.mol_encoder.global_proj)
        + _uniq(model.scorer)
    )
    return buckets


class MovementTracker:
    """Snapshots step-0 parameters and computes per-layer `rel_l2` and `abs_l2` movement every epoch."""

    def __init__(self, model: FlareMaxSimModel):
        self.init_tensors: dict[str, list[torch.Tensor]] = {}
        self.init_norms: dict[str, float] = {}
        for name, params in _module_buckets(model).items():
            snaps = [p.detach().float().cpu().clone() for p in params]
            self.init_tensors[name] = snaps
            sq = sum(float((t * t).sum().item()) for t in snaps)
            self.init_norms[name] = math.sqrt(sq)
        self.cond_init_weights: dict[str, torch.Tensor] = {
            tname: param.detach().float().cpu().clone()
            for tname, (_, param) in _flare_conditioning_tables(model).items()
        }

    def load_cond_init_weights(self, saved: dict[str, torch.Tensor] | None) -> None:
        if not isinstance(saved, dict):
            return
        for k, v in saved.items():
            if k in self.cond_init_weights and isinstance(v, torch.Tensor) and v.shape == self.cond_init_weights[k].shape:
                self.cond_init_weights[k] = v.detach().float().cpu().clone()

    @torch.no_grad()
    def measure(self, model: FlareMaxSimModel) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name, params in _module_buckets(model).items():
            snaps = self.init_tensors[name]
            diff_sq = 0.0
            cur_sq = 0.0
            for p, p0 in zip(params, snaps):
                pc = p.detach().float().cpu()
                d = pc - p0
                diff_sq += float((d * d).sum().item())
                cur_sq += float((pc * pc).sum().item())
            abs_l2 = math.sqrt(diff_sq)
            n0 = self.init_norms[name]
            rel_l2 = (abs_l2 / n0) if n0 > 1e-12 else abs_l2
            out[name] = {
                "rel_l2": round(rel_l2, 6),
                "abs_l2": round(abs_l2, 6),
                "cur_l2": round(math.sqrt(cur_sq), 6),
            }
        # Explicit unknown-adduct, instrument, & energy embedding health probes
        unk_a = model.spec_encoder.tokens.adduct.weight[UNKNOWN_ID["adduct"]].detach().float().cpu()
        out["probe_adduct_unknown_l2"] = round(float(unk_a.norm().item()), 6)
        unk_e = model.spec_encoder.tokens.energy.weight[ENERGY_UNKNOWN].detach().float().cpu()
        out["probe_energy_unknown_l2"] = round(float(unk_e.norm().item()), 6)
        if model.spec_encoder.tokens.instrument is not None:
            inst_w = model.spec_encoder.tokens.instrument.weight.detach().float().cpu()
            out["probe_instrument_timstof_l2"] = round(float(inst_w[0].norm().item()), 6)
            out["probe_instrument_unknown_l2"] = round(float(inst_w[UNKNOWN_ID["instrument"]].norm().item()), 6)
            if inst_w.shape[0] > SIMULATED_INSTRUMENT_ID:
                out["probe_instrument_simulated_l2"] = round(float(inst_w[SIMULATED_INSTRUMENT_ID].norm().item()), 6)
        return out


class ModelEMA:
    """Exponential Moving Average for `FlareMaxSimModel` with exact 0 ULP frozen-tensor protection."""

    def __init__(self, model: FlareMaxSimModel, decay: float = 0.999):
        if not 0.0 < float(decay) < 1.0:
            raise ValueError(f"ema_decay must lie strictly in (0, 1), got {decay}")
        self.decay = float(decay)
        self.num_updates = 0
        self._buffer_keys: set[str] = {_clean_state_key(k) for k, _ in model.named_buffers()}
        self.shadow: dict[str, torch.Tensor] = {
            _clean_state_key(k): v.detach().clone()
            for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: FlareMaxSimModel) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        req_grad = {_clean_state_key(k): bool(p.requires_grad) for k, p in model.named_parameters(remove_duplicate=False)}
        s_float: list[torch.Tensor] = []
        v_float: list[torch.Tensor] = []
        for raw_k, v in model.state_dict().items():
            k = _clean_state_key(raw_k)
            s = self.shadow[k]
            vd = v.detach()
            if k in self._buffer_keys or not vd.is_floating_point() or not req_grad.get(k, False):
                s.copy_(vd.to(device=s.device, dtype=s.dtype))
            elif vd.device == s.device and vd.dtype == s.dtype:
                s_float.append(s)
                v_float.append(vd)
            else:
                s.mul_(d).add_(vd.to(device=s.device, dtype=s.dtype), alpha=1.0 - d)
        if s_float:
            torch._foreach_mul_(s_float, d)
            torch._foreach_add_(s_float, v_float, alpha=1.0 - d)

    @contextlib.contextmanager
    def apply_to(self, model: FlareMaxSimModel):
        sd = model.state_dict()
        backup = {k: v.detach().cpu().clone() for k, v in sd.items()}
        try:
            with torch.no_grad():
                for raw_k, v in sd.items():
                    k = _clean_state_key(raw_k)
                    v.copy_(self.shadow[k].to(device=v.device, dtype=v.dtype))
            yield model
        finally:
            with torch.no_grad():
                for raw_k, v in sd.items():
                    v.copy_(backup[raw_k].to(device=v.device, dtype=v.dtype))

    def save(
        self,
        path: str | Path,
        model: FlareMaxSimModel,
        config: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        with self.apply_to(model):
            ext = {**(extra or {}), "ema_decay": self.decay, "ema_updates": self.num_updates, "val_is_raw_model": False}
            model.save(path, config=config, extra=ext)


# ---------------------------------------------------------------------------------------------------
# Layerwise-Decay AdamW Parameter Groups
# ---------------------------------------------------------------------------------------------------

def _is_no_decay_param(mod: nn.Module, param_name: str, param: nn.Parameter) -> bool:
    if isinstance(mod, _NO_DECAY_MODULE_TYPES):
        return True
    if param_name in ("bias", "biases", "b", "Fourier frequencies", "alpha_logit", "gamma_logit", "log_scale", "scale"):
        return True
    if param_name.endswith(".bias") or param_name.endswith(".biases"):
        return True
    return param.ndim <= 1


def _split_module_decay(root: nn.Module, seen: set[int]) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for _, mod in root.named_modules():
        for pname, p in mod.named_parameters(recurse=False):
            pid = id(p)
            if pid in seen or not p.requires_grad:
                continue
            seen.add(pid)
            if _is_no_decay_param(mod, pname, p):
                no_decay.append(p)
            else:
                decay.append(p)
    return decay, no_decay


def build_parameter_groups(model: FlareMaxSimModel, cfg: "TrainConfig") -> list[dict[str, Any]]:
    """Build layerwise-decay AdamW parameter groups for FLARE v3.

    - Top `cfg.unfreeze_top_layers` DreaMS layers train with layerwise decay (`lr_dreams_top * decay^(top - i)`).
    - Lower DreaMS layers (and front-end unless `cfg.train_dreams_front_end`) remain frozen.
    - ConditionTokens (`adduct`, `instrument`, `energy`) train at `lr_cond_tokens` with `wd=0`.
    - Graphormer trains at `lr_graphormer`; `MoleculeConditioner` trains at `lr_mol_cond`.
    - Projection heads, peak gate, and MaxSim scorer scalars train at `lr_heads`.
    """
    model.spec_encoder.set_dreams_trainable(
        unfreeze_top_layers=cfg.unfreeze_top_layers,
        train_front_end=cfg.train_dreams_front_end,
        train_tokens=True,
        train_fourier_ext=True,
    )
    model.mol_encoder.set_backbone_trainable(True)

    seen: set[int] = set()
    groups: list[dict[str, Any]] = []

    def _add(name: str, params: list[nn.Parameter], base_lr: float, wd: float, role: str) -> None:
        if params:
            groups.append({
                "name": name,
                "role": role,
                "base_lr": float(base_lr),
                "params": params,
                "lr": float(base_lr),
                "weight_decay": float(wd),
            })

    # 1. DreaMS transformer layers with layerwise LR decay
    te = model.spec_encoder.backbone.transformer_encoder
    n_layers = int(te.n_layers)
    for i in range(n_layers):
        depth_from_top = (n_layers - 1) - i
        layer_lr = cfg.lr_dreams_top * (cfg.dreams_layer_decay ** depth_from_top)
        ld, lnd = [], []
        for mod in (te.atts[i], te.ffs[i], te.scales[2 * i], te.scales[2 * i + 1]):
            d_p, nd_p = _split_module_decay(mod, seen)
            ld.extend(d_p)
            lnd.extend(nd_p)
        _add(f"dreams_L{i}_decay", ld, layer_lr, cfg.weight_decay, "backbone")
        _add(f"dreams_L{i}_no_decay", lnd, layer_lr, 0.0, "backbone")

    if te.pre_norm:
        fn_d, fn_nd = _split_module_decay(te.scales[-1], seen)
        _add("dreams_final_norm_decay", fn_d, cfg.lr_dreams_top, cfg.weight_decay, "backbone")
        _add("dreams_final_norm_no_decay", fn_nd, cfg.lr_dreams_top, 0.0, "backbone")

    if cfg.train_dreams_front_end:
        fe_lr = cfg.lr_dreams_top * (cfg.dreams_layer_decay ** n_layers)
        fe_d, fe_nd = [], []
        for mod in (model.spec_encoder.backbone.ff_fourier, model.spec_encoder.backbone.ff_peak):
            d_p, nd_p = _split_module_decay(mod, seen)
            fe_d.extend(d_p)
            fe_nd.extend(nd_p)
        _add("dreams_fe_decay", fe_d, fe_lr, cfg.weight_decay, "backbone")
        _add("dreams_fe_no_decay", fe_nd, fe_lr, 0.0, "backbone")

    # 2. ConditionTokens (always active, higher LR so new instrument + unknown adduct embeddings learn cleanly)
    tok_d, tok_nd = _split_module_decay(model.spec_encoder.tokens, seen)
    _add("cond_tokens_decay", tok_d, cfg.lr_cond_tokens, cfg.weight_decay, "head")
    _add("cond_tokens_no_decay", tok_nd, cfg.lr_cond_tokens, 0.0, "head")

    # 3. FourierExtension
    if model.spec_encoder.fourier_ext is not None:
        fx_d, fx_nd = _split_module_decay(model.spec_encoder.fourier_ext, seen)
        _add("fourier_ext_decay", fx_d, cfg.lr_fourier_ext, cfg.weight_decay, "backbone")
        _add("fourier_ext_no_decay", fx_nd, cfg.lr_fourier_ext, 0.0, "backbone")

    # 4. Graphormer backbone
    gr_d, gr_nd = _split_module_decay(model.mol_encoder.graphormer, seen)
    _add("graphormer_decay", gr_d, cfg.lr_graphormer, cfg.weight_decay, "backbone")
    _add("graphormer_no_decay", gr_nd, cfg.lr_graphormer, 0.0, "backbone")

    # 5. MoleculeConditioner (Graphormer adduct/CE/instrument FiLM + additive tables)
    if model.mol_encoder.conditioner is not None:
        mc_d, mc_nd = _split_module_decay(model.mol_encoder.conditioner, seen)
        _add("mol_cond_decay", mc_d, cfg.lr_mol_cond, cfg.weight_decay, "head")
        _add("mol_cond_no_decay", mc_nd, cfg.lr_mol_cond, 0.0, "head")

    # 6. MaxSim projection heads, peak gate, and scorer scalars
    hd_d: list[nn.Parameter] = []
    hd_nd: list[nn.Parameter] = []
    for mod in (
        model.spec_encoder.peak_proj,
        model.spec_encoder.global_proj,
        model.spec_encoder.peak_gate,
        model.mol_encoder.atom_proj,
        model.mol_encoder.global_proj,
        model.scorer,
    ):
        d_p, nd_p = _split_module_decay(mod, seen)
        hd_d.extend(d_p)
        hd_nd.extend(nd_p)
    _add("heads_decay", hd_d, cfg.lr_heads, cfg.weight_decay, "head")
    _add("heads_no_decay", hd_nd, cfg.lr_heads, 0.0, "head")

    all_ids = [id(p) for g in groups for p in g["params"]]
    if len(all_ids) != len(set(all_ids)):
        raise RuntimeError("build_parameter_groups invariant violated: duplicate parameter across groups")
    trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
    missing = trainable_ids - set(all_ids)
    if missing:
        raise RuntimeError(f"build_parameter_groups invariant violated: {len(missing)} trainable params missing")
    return groups


# ---------------------------------------------------------------------------------------------------
# Config & Multi-Simulator Zero-Leakage Data Loader
# ---------------------------------------------------------------------------------------------------

@dataclass
class TrainConfig:
    run_name: str = "flare_v3"
    ranker_init: str = DEFAULT_RANKER_INIT
    glacier_init: str = DEFAULT_GLACIER_INIT
    glacier_source: str = "inten_root_module"
    library: str = ""
    pool_a: str = ""
    library_keys: str = ""
    banned_keys: str = ""
    sim_exclude_keys: str = ""
    simulated_manifests: str = ""  # comma-separated manifest JSONs or parquets (sim_factory + sim_factory_v2 + ...)
    simulated_molecules: str = ""
    library_adduct_weights: str = "balanced_target"
    simulated_adduct_weights: str = ""  # source-name or canonical-adduct weights
    exact_formula_negatives: str = ""
    train_molecule_formulas: str = ""
    val_exact_formula_panel: str = ""
    out_dir: str = ""

    # FLARE v3/v3.1 architecture upgrades
    attention_mask_mode: str = "key"
    use_instrument_token: bool = True
    use_simulated_inst_token: bool = True
    strip_stereo: bool = True
    d_int: int = 256
    proj_kind: str = "res_ln"
    proj_dropout: float = 0.05
    condition_molecule: bool = True
    mol_cond_dim: int = 128
    init_alpha: float = 0.5
    init_gamma: float = 0.10
    max_gamma: float = 0.30
    init_scale: float = 20.0
    min_scale: float = 1.0
    max_scale: float = 400.0
    aux_maxsim_weight: float = 0.20
    hard_isomer_weight: float = 0.30
    mask_mismatched_conditions: bool = True
    min_same_cond_negs: int = 1

    # Training schedule & hard-negative curriculum (14 epochs completes full cosine schedule cleanly on L4 < 24h cap!)
    epochs: int = 14
    batch_size: int = 128
    grad_accum: int = 2
    synthetic_cap: float = 0.30
    simulated_cap: float = 0.6666667
    batch_mode: str = "mixed"
    condition_dropout: float = 0.10
    energy_dropout: float = 0.50
    intensity_transform: str = "linear"

    hard_negatives: bool = True
    k_negatives: int = 16
    max_neg_per_batch: int = 2048
    neg_encode_chunk: int = 512
    checkpoint_neg_graphs: bool = True
    exact_pubchem_share: float = 0.50
    negative_library_share: float = 0.50
    curriculum_final_share: float = 1.0
    curriculum_lr_restart: float = 0.35
    curriculum_warmup_steps: int = 150
    min_epochs_for_health_gate: int = 5
    strict_health_gate: bool = True

    # Selective unfreezing + layerwise LR decay
    unfreeze_top_layers: int = 4
    train_dreams_front_end: bool = False
    lr_dreams_top: float = 8e-5
    dreams_layer_decay: float = 0.75
    lr_cond_tokens: float = 3e-4
    lr_fourier_ext: float = 8e-5
    lr_graphormer: float = 8e-5
    lr_mol_cond: float = 4e-4
    lr_heads: float = 6e-4
    weight_decay: float = 0.01
    warmup_epochs: int = 0
    head_warmup_steps: int = 250
    backbone_warmup_steps: int = 300
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    mixed_precision: bool = True

    # Validation & system
    verify_sim_simulable: bool = False
    n_val_molecules: int = 3000
    val_eval_rest_cap: int = 1000
    val_eval_syn_cap: int = 200
    val_max_spectra_per_mol: int = 12
    val_adduct_weights: str = "multi_adduct"
    val_in_neg_pool_frac: float = 0.5
    val_select_metric: str = "in_neg_pool"
    n_train_molecules: int | None = None
    n_simulated_molecules: int | None = None
    max_steps_per_epoch: int | None = None
    workers: int = 0
    worker_cache_size: int = 80000
    prefetch_depth: int = 16
    use_tf32: bool = True
    compile_dreams: bool = True
    compile_graphormer: bool = False
    seed: int = 0
    device: str = "auto"
    log_every: int = 50
    profile_sync: bool = False
    max_wall_seconds: float = 0.0
    resume: str = ""
    tiny_model_test: bool = False


def resolve_default_workers(requested: int = 0) -> int:
    """Auto-size CPU graph-featurization workers to `min(max(os.cpu_count() or 8, 4), 12)` when `<= 0`."""
    if int(requested) > 0:
        return int(requested)
    return min(max(os.cpu_count() or 8, 4), 12)


def make_log(path: Path | None):
    def log(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a") as f:
                f.write(line + "\n")

    return log


def cosine_decay(step: int, total: int, warmup: int = 0) -> float:
    if warmup and step < warmup:
        return (step + 1) / warmup
    if total <= warmup:
        return 1.0
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def lr_schedule_mult(
    step: int,
    total_steps: int,
    head_warmup: int,
    backbone_warmup: int,
    curriculum_start: int | None,
    curriculum_restart: float,
    curriculum_warmup: int,
) -> tuple[float, float]:
    if head_warmup > 0 and step < head_warmup:
        h_mult = (step + 1) / max(1, head_warmup)
        return 0.0, h_mult
    if curriculum_start is not None and step >= curriculum_start:
        s = step - curriculum_start
        if curriculum_warmup and s < curriculum_warmup:
            m = curriculum_restart * (s + 1) / curriculum_warmup
        else:
            m = curriculum_restart * cosine_decay(
                s - curriculum_warmup,
                max(1, total_steps - curriculum_start - curriculum_warmup),
            )
        return m, m
    s_post = step - head_warmup
    t_post = max(1, total_steps - head_warmup)
    base = cosine_decay(s_post, t_post, warmup=0)
    b_warm = min(1.0, (s_post + 1) / max(1, backbone_warmup)) if backbone_warmup > 0 else 1.0
    return base * b_warm, base


def epoch_batches(sampler: MoleculeSampler, sim_sampler: SubsetSampler | None, offset: int):
    if sim_sampler is None:
        for mols, rows in sampler.epoch():
            yield mols, rows, False
        return
    real, sim = sampler.epoch(), sim_sampler.epoch()
    for kind in interleave(sampler.batches_per_epoch(), sim_sampler.batches_per_epoch()):
        got = next(sim if kind else real, None)
        if got is not None:
            yield (got[0] + offset if kind else got[0]), got[1], bool(kind)


class FlareV3TrainingData:
    """Zero-leakage FLARE v3 data loader supporting multi-simulator manifests (`sim_factory` + `sim_factory_v2` + ...)."""

    def __init__(self, cfg: TrainConfig, log=print):
        t0 = time.time()
        self.strip_stereo = bool(cfg.strip_stereo)
        self.use_simulated_inst_token = bool(cfg.use_instrument_token and cfg.use_simulated_inst_token)
        self.banned = read_key_file(cfg.banned_keys, required=True)
        self.banned14 = {k[:14] for k in self.banned}
        if not self.banned:
            raise RuntimeError(f"banned_keys file is empty: {cfg.banned_keys}")
        self.sim_exclude = read_key_file(cfg.sim_exclude_keys, required=True) if cfg.sim_exclude_keys else set()

        lib_path = Path(cfg.library)
        schema_names = set(pq.read_schema(lib_path).names)
        read_meta = ["molecule_key", "normalized_smiles"]
        for opt_c in ("exact_mass", "ingest_lib", "inchikey14"):
            if opt_c in schema_names:
                read_meta.append(opt_c)
        lib_tbl = pq.read_table(lib_path, columns=read_meta)
        row_keys = lib_tbl.column("molecule_key").to_pylist()
        row_smiles = lib_tbl.column("normalized_smiles").to_pylist()
        row_mass = lib_tbl.column("exact_mass").to_numpy(zero_copy_only=False) if "exact_mass" in schema_names else None
        row_ing = lib_tbl.column("ingest_lib").to_pylist() if "ingest_lib" in schema_names else None
        row_ik = lib_tbl.column("inchikey14").to_pylist() if "inchikey14" in schema_names else None

        smiles_of: dict[str, str] = {}
        mass_of: dict[str, float] = {}
        ik14_of: dict[str, str] = {}
        ik14_banned_keys: set[str] = set()
        e180_from_lib: dict[str, bool] = {}
        for i, (k, s) in enumerate(zip(row_keys, row_smiles)):
            if k not in smiles_of and s:
                smiles_of[k] = s
                if row_mass is not None:
                    mass_of[k] = float(row_mass[i])
            if row_ing is not None:
                e180_from_lib[k] = e180_from_lib.get(k, True) and (row_ing[i] == "enveda-180")
            if row_ik is not None and row_ik[i]:
                ik_val = str(row_ik[i])[:14]
                if k not in ik14_of:
                    ik14_of[k] = ik_val
                if ik_val in self.banned14:
                    ik14_banned_keys.add(k)

        if ik14_banned_keys:
            self.banned |= ik14_banned_keys
            self.banned14 = {k[:14] for k in self.banned}

        all_lib_keys = set(smiles_of.keys())
        kept = sorted((k for k in all_lib_keys if k not in self.banned and k[:14] not in self.banned14), key=key_hash)
        val_keys_raw = kept[: cfg.n_val_molecules]
        train_keys_raw = (
            kept[cfg.n_val_molecules :]
            if cfg.n_train_molecules is None
            else kept[cfg.n_val_molecules : cfg.n_val_molecules + cfg.n_train_molecules]
        )

        cand_lib_keys = train_keys_raw + val_keys_raw
        n_workers = resolve_default_workers(cfg.workers)
        canon_list = filter_simulable_parallel(
            [smiles_of[k] for k in cand_lib_keys],
            processes=n_workers,
            strip_stereo=self.strip_stereo,
        )
        canon_of: dict[str, str] = {}
        for k, cs in zip(cand_lib_keys, canon_list):
            if cs is not None:
                canon_of[k] = cs

        train_keys = [k for k in train_keys_raw if k in canon_of]
        val_keys = [k for k in val_keys_raw if k in canon_of]
        dropped_unsim = len(cand_lib_keys) - (len(train_keys) + len(val_keys))

        if cfg.library_keys and Path(cfg.library_keys).is_file():
            lk = pq.read_table(cfg.library_keys)
            e180 = {
                k
                for k, e in zip(
                    lk.column("molecule_key").to_pylist(),
                    lk.column("enveda180_only").to_numpy(zero_copy_only=False),
                )
                if e
            }
        else:
            e180 = {k for k, fl in e180_from_lib.items() if fl}

        # Load deduplicated simulated molecules across 1+ simulator manifests (sim_factory + sim_factory_v2 + ...)
        self.n_library_train = len(train_keys)
        val_set = set(val_keys)
        val14 = {k[:14] for k in val_keys} | {ik14_of[k] for k in val_keys if k in ik14_of}
        sim_keys: list[str] = []
        sim_sources: list[tuple[str, Path]] = []
        if cfg.simulated_manifests:
            sim_sources, sim_mol_paths = resolve_simulated_manifests(cfg.simulated_manifests, cfg.simulated_molecules)
            lib14 = {k[:14] for k in all_lib_keys}
            seen_sim: set[str] = set()
            filtered_sim: list[tuple[str, str, float]] = []
            for mp in sim_mol_paths:
                if not mp.is_file():
                    raise FileNotFoundError(f"Simulated molecules table not found: {mp}")
                st = pq.read_table(mp, columns=["molecule_key", "smiles", "exact_mass"])
                for k, s, m in zip(
                    st.column("molecule_key").to_pylist(),
                    st.column("smiles").to_pylist(),
                    st.column("exact_mass").to_numpy(zero_copy_only=False),
                ):
                    if k in seen_sim:
                        continue
                    if (
                        k in self.banned
                        or k[:14] in self.banned14
                        or k in self.sim_exclude
                        or k in all_lib_keys
                        or k[:14] in lib14
                        or k in val_set
                        or k[:14] in val14
                    ):
                        continue
                    seen_sim.add(k)
                    filtered_sim.append((k, s, float(m)))
            if cfg.n_simulated_molecules is not None:
                filtered_sim = filtered_sim[: cfg.n_simulated_molecules]
            if cfg.verify_sim_simulable and filtered_sim:
                sim_canon = filter_simulable_parallel(
                    [s for _, s, _ in filtered_sim],
                    processes=n_workers,
                    strip_stereo=self.strip_stereo,
                )
                filtered_sim = [
                    (k, cs, m)
                    for (k, _, m), cs in zip(filtered_sim, sim_canon)
                    if cs is not None
                ]
            elif self.strip_stereo and filtered_sim:
                # Strip stereo marks from any simulated molecule carrying @ / \ stereo tokens
                stereo_idx = [i for i, (_, s, _) in enumerate(filtered_sim) if any(ch in s for ch in ("@", "/", "\\"))]
                if stereo_idx:
                    stripped = filter_simulable_parallel(
                        [filtered_sim[i][1] for i in stereo_idx],
                        processes=n_workers,
                        strip_stereo=True,
                    )
                    drop_idx: set[int] = set()
                    for pos_i, cs in zip(stereo_idx, stripped):
                        if cs is None:
                            drop_idx.add(pos_i)
                        else:
                            k0, _, m0 = filtered_sim[pos_i]
                            filtered_sim[pos_i] = (k0, cs, m0)
                    if drop_idx:
                        filtered_sim = [row for i, row in enumerate(filtered_sim) if i not in drop_idx]
                    log(f"simulated stereo-stripped: {len(stereo_idx):,} molecules cleaned ({len(drop_idx)} dropped)")
            for k, s, m in filtered_sim:
                sim_keys.append(k)
                canon_of[k] = s
                mass_of[k] = m
            train_keys = train_keys + sim_keys

        # Hard zero-leakage assertions!
        self.leakage_audit: dict[str, Any] = {
            "banned_total": len(self.banned),
            "banned14_total": len(self.banned14),
            "real_train": assert_zero_leakage("real_train", train_keys[: self.n_library_train], self.banned, self.banned14),
            "sim_train": assert_zero_leakage("sim_train", sim_keys, self.banned, self.banned14),
            "val": assert_zero_leakage("val", val_keys, self.banned, self.banned14),
            "train_vs_val_overlap": 0,
        }
        tv_overlap = sum(1 for k in train_keys if k in val_set or k[:14] in val14)
        if tv_overlap > 0:
            raise RuntimeError(f"ZERO-LEAKAGE VIOLATION: train_vs_val overlap={tv_overlap}")

        self.molecules = train_keys + val_keys
        self.smiles = [canon_of[k] for k in self.molecules]
        self.n_train = len(train_keys)
        self.n_val = len(val_keys)
        self.index = {k: i for i, k in enumerate(self.molecules)}
        self.synthetic = np.fromiter((k in e180 for k in self.molecules), bool, len(self.molecules))
        self.simulated = np.zeros(len(self.molecules), bool)
        self.simulated[self.n_library_train : self.n_train] = True

        if any(k not in mass_of for k in self.molecules):
            from rdkit import Chem
            from rdkit.Chem.Descriptors import ExactMolWt

            for k, s in zip(self.molecules, self.smiles):
                if k not in mass_of:
                    mol = Chem.MolFromSmiles(s)
                    mass_of[k] = float(ExactMolWt(mol)) if mol is not None else 0.0
        self.masses = np.array([mass_of[k] for k in self.molecules], dtype=np.float64)

        log(
            f"molecules: {self.n_library_train:,} real train + {len(sim_keys):,} sim train + {self.n_val:,} val "
            f"(banned={len(self.banned):,}, dropped_unsimulable={dropped_unsim}, runtime_leakage=0)"
        )

        # Load real spectra
        keep_real = set(self.molecules[: self.n_library_train]) | val_set
        mask_real = np.fromiter((k in keep_real for k in row_keys), bool, len(row_keys))
        real_parts: list[SpectrumStore] = []
        start = 0
        pf = pq.ParquetFile(lib_path)
        for b in pf.iter_batches(batch_size=100_000, columns=LIBRARY_COLUMNS):
            m = mask_real[start : start + b.num_rows]
            start += b.num_rows
            if not m.any():
                continue
            t = pa.Table.from_batches([b]) if m.all() else pa.Table.from_batches([b]).filter(pa.array(m))
            real_parts.append(SpectrumStore.from_arrow(t, self.index, intensity_transform=cfg.intensity_transform))
        self.store = SpectrumStore.concat(real_parts)
        n_lib_spectra = self.store.n
        log(f"real spectra loaded: {n_lib_spectra:,} rows, {len(self.store.mz):,} peaks ({time.time() - t0:.1f} s)")

        # Load multi-simulator synthetic spectra
        self.sim_row_sampling = None
        if sim_keys and sim_sources:
            keep_sim = set(sim_keys)
            sim_parts: list[SpectrumStore] = []
            src_parts: list[np.ndarray] = []
            per_src: dict[str, int] = {}
            t_sim = time.time()
            for src_i, (src_name, src_path) in enumerate(sim_sources):
                cnt = 0
                f_sim = pq.ParquetFile(src_path)
                for b in f_sim.iter_batches(batch_size=200_000, columns=LIBRARY_COLUMNS):
                    t = pa.Table.from_batches([b])
                    m = np.fromiter((k in keep_sim for k in t.column("molecule_key").to_pylist()), bool, t.num_rows)
                    if not m.any():
                        continue
                    t = t if m.all() else t.filter(pa.array(m))
                    st_part = SpectrumStore.from_arrow(
                        t,
                        self.index,
                        intensity_transform=cfg.intensity_transform,
                        instrument_override=SIMULATED_INSTRUMENT_ID if self.use_simulated_inst_token else None,
                    )
                    sim_parts.append(st_part)
                    src_parts.append(np.full(st_part.n, src_i, dtype=np.int16))
                    cnt += st_part.n
                per_src[src_name] = cnt
            sim_store = SpectrumStore.concat(sim_parts)
            sim_src_ids = np.concatenate(src_parts) if src_parts else np.zeros(0, dtype=np.int16)
            self.store = SpectrumStore.concat([self.store, sim_store])
            del sim_store, sim_parts, src_parts
            log(f"simulated spectra loaded: {self.store.n - n_lib_spectra:,} rows {per_src} ({time.time() - t_sim:.1f} s)")
            self.rows = self.store.rows_by_molecule(len(self.molecules))
            parsed_w = parse_adduct_or_source_weights(cfg.simulated_adduct_weights, [n for n, _ in sim_sources])
            if parsed_w is not None:
                w_mode, w_map = parsed_w
                if w_mode == "source":
                    full_groups = np.full(self.store.n, -1, dtype=np.int64)
                    full_groups[n_lib_spectra:] = sim_src_ids
                    n_grp = len(sim_sources)
                else:
                    full_groups = self.store.adduct
                    n_grp = len(ADDUCT_VOCAB)
                self.sim_row_sampling = build_row_sampling_cdfs(
                    self.rows[self.n_library_train : self.n_train], full_groups, w_map, n_grp
                )
                log(f"simulated weighted sampling ({w_mode}): {cfg.simulated_adduct_weights}")
        else:
            self.rows = self.store.rows_by_molecule(len(self.molecules))

        # Balanced real-library 10-adduct sampling
        self.lib_row_sampling = None
        if cfg.library_adduct_weights and self.n_library_train > 0:
            lib_w_map = parse_library_adduct_weights(cfg.library_adduct_weights)
            if lib_w_map is not None:
                self.lib_row_sampling = build_row_sampling_cdfs(
                    self.rows[: self.n_library_train], self.store.adduct, lib_w_map, len(ADDUCT_VOCAB)
                )
                log(f"real-library weighted 10-adduct sampling: {cfg.library_adduct_weights}")

        # Track mandatory core+populated conditioning rows vs informational ultra-rare rows (Gate #2)
        if self.n_train > 0 and self.store.n > 0:
            tr_rows_list = [r for r in self.rows[: self.n_train] if len(r) > 0]
            tr_rows = np.concatenate(tr_rows_list) if tr_rows_list else np.zeros(0, dtype=np.int64)
        else:
            tr_rows = np.zeros(0, dtype=np.int64)
        if len(tr_rows) > 0:
            tr_mols = self.store.molecule[tr_rows]
            tr_ads = self.store.adduct[tr_rows]
            tr_ins = self.store.instrument[tr_rows]
            tr_ens = self.store.energy[tr_rows]

            ad_mol_counts: dict[int, int] = {}
            for aid in np.unique(tr_ads).tolist():
                ad_mol_counts[int(aid)] = int(np.unique(tr_mols[tr_ads == aid]).size)
            en_mol_counts: dict[int, int] = {}
            for eid in np.flatnonzero(tr_ens.any(axis=0)).tolist():
                en_mol_counts[int(eid)] = int(np.unique(tr_mols[tr_ens[:, eid] > 0]).size)

            small_ds = self.n_train < 100
            target10_ids = {ADDUCT_VOCAB.index(a) for a in TARGET_10_ADDUCTS}
            present_ad = set(ad_mol_counts.keys())
            if small_ds:
                act_ad = set(present_ad)
            else:
                act_ad = (present_ad & target10_ids) | {aid for aid, cnt in ad_mol_counts.items() if cnt >= 200}
            if cfg.condition_dropout > 0:
                act_ad.add(int(UNKNOWN_ID["adduct"]))
            rare_ad = sorted(present_ad - act_ad)

            act_in = set(int(x) for x in np.unique(tr_ins).tolist())
            if cfg.condition_dropout > 0 and self.n_library_train > 0:
                act_in.add(int(UNKNOWN_ID["instrument"]))
            if self.use_simulated_inst_token and self.n_train > self.n_library_train:
                act_in.add(int(SIMULATED_INSTRUMENT_ID))

            present_en = set(en_mol_counts.keys())
            if small_ds:
                act_en = set(present_en)
            else:
                act_en = {eid for eid, cnt in en_mol_counts.items() if cnt >= 50}
            if cfg.energy_dropout > 0 or int(ENERGY_UNKNOWN) in present_en:
                act_en.add(int(ENERGY_UNKNOWN))
            rare_en = sorted(present_en - act_en)

            self.active_conditioning_rows: dict[str, list[int]] = {
                "adduct": sorted(act_ad),
                "instrument": sorted(act_in),
                "energy": sorted(act_en),
            }
            self.informational_rare_conditioning_rows: dict[str, Any] = {
                "adduct": rare_ad,
                "energy": rare_en,
                "adduct_mol_counts": {ADDUCT_VOCAB[a]: ad_mol_counts[a] for a in rare_ad},
                "energy_mol_counts": {int(e): en_mol_counts[e] for e in rare_en},
            }
        else:
            self.active_conditioning_rows = {"adduct": [], "instrument": [], "energy": []}
            self.informational_rare_conditioning_rows = {
                "adduct": [], "energy": [], "adduct_mol_counts": {}, "energy_mol_counts": {}
            }

        # Deterministic connected-component split of internal validation molecules by {k[:14], inchikey14}:
        #   - val_in_neg_pool: injected/kept in exact_formula_negatives as decoys (honest hidden-test proxy;
        #     still 100% excluded from positive train rows & 100% disjoint from banned/banned14!)
        #   - val_out_neg_pool: excluded from exact_formula_negatives (both k[:14] and inchikey14!)
        exneg_p = Path(cfg.exact_formula_negatives) if cfg.exact_formula_negatives else None
        tmf_p = (
            Path(cfg.train_molecule_formulas)
            if cfg.train_molecule_formulas
            else (exneg_p.with_name("train_molecule_formulas.parquet") if exneg_p is not None else None)
        )
        if tmf_p is not None and tmf_p.is_file():
            tmf_ik_tbl = pq.read_table(tmf_p, columns=["molecule_key", "inchikey14"])
            for mk, ikv in zip(tmf_ik_tbl.column("molecule_key").to_pylist(), tmf_ik_tbl.column("inchikey14").to_pylist()):
                if mk in val_set and mk not in ik14_of and ikv:
                    ik14_of[mk] = str(ikv)[:14]

        (
            self.val_in_neg_pool_keys,
            self.val_out_neg_pool_keys,
            in_v14,
            out_v14,
        ) = split_val_neg_pool_keys(val_keys, ik14_of, cfg.val_in_neg_pool_frac, self.banned, self.banned14)
        self.val_in_neg_pool_v14 = in_v14
        self.val_out_neg_pool_v14 = out_v14
        self.leakage_audit["val_neg_pool_split"] = {
            "val_in_neg_pool_frac": float(cfg.val_in_neg_pool_frac),
            "n_val_in_neg_pool": len(self.val_in_neg_pool_keys),
            "n_val_out_neg_pool": len(self.val_out_neg_pool_keys),
            "n_val_in_v14": len(in_v14),
            "n_val_out_v14": len(out_v14),
        }

        self.val_eval_mols: np.ndarray = np.zeros(0, dtype=np.int64)
        self.val_windows: list[tuple[list[int], list[bool]]] = []
        self.val_cand_smiles: list[str] = []
        self.val_source: str = "none"
        self._build_validation_windows(cfg, log)
        self.val_eval_in_neg_pool = np.array(
            [self.molecules[int(m)] in self.val_in_neg_pool_keys for m in self.val_eval_mols.tolist()],
            dtype=bool,
        )

        self.exact_sampler: ExactFormulaGraphSampler | None = None
        if exneg_p is not None:
            if not exneg_p.is_file():
                raise FileNotFoundError(f"--exact-formula-negatives not found: {exneg_p}")
            if tmf_p is None or not tmf_p.is_file():
                raise FileNotFoundError(f"--train-molecule-formulas not found: {tmf_p}")
            neg_ban = self.banned | self.val_out_neg_pool_keys
            neg_ban14 = self.banned14 | out_v14
            extra_negs = (
                [(None, k, ik14_of.get(k, ""), canon_of[k]) for k in sorted(self.val_in_neg_pool_keys) if k in canon_of]
                if float(cfg.val_in_neg_pool_frac) > 0.0
                else None
            )
            self.exact_sampler = ExactFormulaGraphSampler.load(
                exneg_p,
                tmf_p,
                self.molecules[: self.n_train],
                neg_ban,
                neg_ban14,
                log=log,
                extra_negatives=extra_negs,
                strip_stereo=self.strip_stereo,
            )
            self.leakage_audit["exact_formula_negatives"] = self.exact_sampler.summary["runtime_leakage"]
            n_shared = int(self.exact_sampler.summary.get("extra_negatives_shared_formula", 0))
            n_inj = int(self.exact_sampler.summary.get("extra_negatives_injected", 0))
            n_in_samp = int(self.exact_sampler.summary.get("extra_negatives_in_sampler", 0))
            self.leakage_audit["val_neg_pool_split"].update(
                {
                    "n_val_in_neg_pool_shared_formula": n_shared,
                    "n_val_in_neg_pool_injected": n_inj,
                    "n_val_in_neg_pool_in_sampler": n_in_samp,
                }
            )
            if float(cfg.val_in_neg_pool_frac) > 0.0 and n_shared > 0 and n_in_samp == 0:
                raise RuntimeError(
                    f"Split-val negative-pool injection failed: val_in_neg_pool_frac={cfg.val_in_neg_pool_frac}, "
                    f"n_val_in_neg_pool_shared_formula={n_shared}, but n_val_in_neg_pool_in_sampler=0!"
                )

        log(f"FlareV3TrainingData ready in {time.time() - t0:.1f} s")

    def _select_val_eval_mols(self, eligible_val_idx: np.ndarray, rest_cap: int, syn_cap: int) -> np.ndarray:
        if len(eligible_val_idx) == 0:
            return np.zeros(0, dtype=np.int64)
        syn_flag = self.synthetic[eligible_val_idx]
        rest_all = eligible_val_idx[~syn_flag]
        syn_all = eligible_val_idx[syn_flag]
        rare_aids = {ADDUCT_VOCAB.index(a) for a in RARE_ADDUCTS}
        has_rare = np.array(
            [any(int(a) in rare_aids for a in self.store.adduct[self.rows[int(m)]].tolist()) for m in rest_all.tolist()],
            dtype=bool,
        )
        rest_ordered = np.concatenate([rest_all[has_rare], rest_all[~has_rare]])
        rest_sel = rest_ordered[:rest_cap] if rest_cap > 0 else rest_ordered
        syn_sel = syn_all[:syn_cap] if syn_cap > 0 else syn_all
        return np.concatenate([rest_sel, syn_sel])

    def _build_validation_windows(self, cfg: TrainConfig, log) -> None:
        if self.n_val == 0:
            return
        panel_p = Path(cfg.val_exact_formula_panel) if cfg.val_exact_formula_panel else None
        if panel_p is not None and not panel_p.is_file():
            raise FileNotFoundError(f"--val-exact-formula-panel not found: {panel_p}")
        if panel_p is not None and panel_p.is_file():
            self.val_source = "exact_formula_panel"
            tbl = pq.read_table(panel_p, columns=["molecule_key", "candidate_key", "smiles", "is_answer"])
            m_ks = tbl.column("molecule_key").to_pylist()
            c_ks = tbl.column("candidate_key").to_pylist()
            smis = tbl.column("smiles").to_pylist()
            is_a = tbl.column("is_answer").to_numpy(zero_copy_only=False).astype(bool)
            assert_zero_leakage("val_exact_formula_panel", c_ks, self.banned, self.banned14)

            val_key_to_idx = {self.molecules[i]: i for i in range(self.n_train, self.n_train + self.n_val)}
            by_mol: dict[int, list[tuple[str, str, bool]]] = {}
            for mk, ck, smi, ans in zip(m_ks, c_ks, smis, is_a.tolist()):
                mi = val_key_to_idx.get(mk)
                if mi is not None:
                    by_mol.setdefault(mi, []).append((ck, smi, bool(ans)))

            eligible = np.array(sorted(by_mol.keys()), dtype=np.int64)
            self.val_eval_mols = self._select_val_eval_mols(eligible, cfg.val_eval_rest_cap, cfg.val_eval_syn_cap)
            cand_key_to_cid: dict[str, int] = {}
            cand_raw_smis: list[str] = []
            raw_windows: list[tuple[list[int], list[bool]]] = []
            for mi in self.val_eval_mols.tolist():
                cids, flags = [], []
                for ck, smi, ans in sorted(by_mol[mi], key=lambda x: x[0]):
                    cid = cand_key_to_cid.get(ck)
                    if cid is None:
                        cid = len(cand_raw_smis)
                        cand_key_to_cid[ck] = cid
                        cand_raw_smis.append(smi)
                    cids.append(cid)
                    flags.append(ans)
                raw_windows.append((cids, flags))

            val_canon = filter_simulable_parallel(
                cand_raw_smis,
                processes=resolve_default_workers(cfg.workers),
                strip_stereo=self.strip_stereo,
            )
            old_to_new: dict[int, int] = {}
            for oid, cs in enumerate(val_canon):
                if cs is not None:
                    old_to_new[oid] = len(self.val_cand_smiles)
                    self.val_cand_smiles.append(cs)
            for cids, flags in raw_windows:
                nc, nf = [], []
                for c, fl in zip(cids, flags):
                    nid = old_to_new.get(c)
                    if nid is not None:
                        nc.append(nid)
                        nf.append(fl)
                self.val_windows.append((nc, nf))
            self.leakage_audit["val_exact_formula_panel"] = 0
            log(
                f"validation exact-formula panel: {len(self.val_eval_mols):,} mols, "
                f"{len(self.val_cand_smiles):,} unique simulable cands"
            )
            return

        pool_p = Path(cfg.pool_a) if cfg.pool_a else None
        if pool_p is None or not pool_p.is_file():
            # Self-contained fallback across all validation molecules (unit/smoke tests without pool_A)
            self.val_source = "self_val"
            self.val_eval_mols = np.arange(self.n_train, self.n_train + self.n_val, dtype=np.int64)
            self.val_cand_smiles = [self.smiles[int(mi)] for mi in self.val_eval_mols.tolist()]
            n_v = len(self.val_cand_smiles)
            for j in range(n_v):
                self.val_windows.append((list(range(n_v)), [i == j for i in range(n_v)]))
            return
        self.val_source = "pool_a"
        pool_tbl = pq.read_table(pool_p, columns=["molecule_key", "smiles", "exact_mass"])
        p_mass = pool_tbl.column("exact_mass").to_numpy(zero_copy_only=False).astype(np.float64)
        p_keys = pool_tbl.column("molecule_key").to_pylist()
        p_smis = pool_tbl.column("smiles").to_pylist()
        order_p = np.argsort(p_mass, kind="stable")
        p_mass = p_mass[order_p]
        p_keys = [p_keys[i] for i in order_p.tolist()]
        p_smis = [p_smis[i] for i in order_p.tolist()]

        all_val_idx = np.arange(self.n_train, self.n_train + self.n_val, dtype=np.int64)
        self.val_eval_mols = self._select_val_eval_mols(all_val_idx, cfg.val_eval_rest_cap, cfg.val_eval_syn_cap)
        v_masses = self.masses[self.val_eval_mols]
        lo = np.searchsorted(p_mass, v_masses * (1.0 - 5.0 * 1e-6))
        hi = np.searchsorted(p_mass, v_masses * (1.0 + 5.0 * 1e-6))

        cand_key_to_cid = {}
        cand_raw_smis = []
        raw_windows = []
        for m_idx, a, b in zip(self.val_eval_mols.tolist(), lo.tolist(), hi.tolist()):
            own_k = self.molecules[m_idx]
            bucket: dict[str, tuple[str, bool]] = {}
            for r in range(a, b):
                pk = p_keys[r]
                if pk != own_k and (pk in self.banned or pk[:14] in self.banned14):
                    continue
                bucket[pk] = (p_smis[r], pk == own_k)
            if own_k not in bucket:
                bucket[own_k] = (self.smiles[m_idx], True)
            cids, flags = [], []
            for pk in sorted(bucket.keys()):
                smi, fl = bucket[pk]
                cid = cand_key_to_cid.get(pk)
                if cid is None:
                    cid = len(cand_raw_smis)
                    cand_key_to_cid[pk] = cid
                    cand_raw_smis.append(smi)
                cids.append(cid)
                flags.append(fl)
            raw_windows.append((cids, flags))

        val_canon = filter_simulable_parallel(
            cand_raw_smis,
            processes=resolve_default_workers(cfg.workers),
            strip_stereo=self.strip_stereo,
        )
        old_to_new = {}
        for oid, cs in enumerate(val_canon):
            if cs is not None:
                old_to_new[oid] = len(self.val_cand_smiles)
                self.val_cand_smiles.append(cs)
        for cids, flags in raw_windows:
            nc, nf = [], []
            for c, fl in zip(cids, flags):
                nid = old_to_new.get(c)
                if nid is not None:
                    nc.append(nid)
                    nf.append(fl)
            self.val_windows.append((nc, nf))
        log(f"validation pool_A windows: {len(self.val_eval_mols):,} mols, {len(self.val_cand_smiles):,} cands")


# ---------------------------------------------------------------------------------------------------
# Deterministic FP32 Validation (supports both unconditioned and conditioned Graphormer!)
# ---------------------------------------------------------------------------------------------------

def _deterministic_val_rows_for_mol(rows: np.ndarray, adducts: np.ndarray, max_per_mol: int) -> np.ndarray:
    if max_per_mol <= 0 or len(rows) <= max_per_mol:
        return rows
    by_ad: dict[int, list[int]] = {}
    for r in rows.tolist():
        by_ad.setdefault(int(adducts[r]), []).append(r)
    chosen: list[int] = []
    target_order = [ADDUCT_VOCAB.index(a) for a in TARGET_10_ADDUCTS if ADDUCT_VOCAB.index(a) in by_ad]
    other_order = [a for a in sorted(by_ad.keys()) if a not in set(target_order)]
    ad_order = target_order + other_order
    round_i = 0
    while len(chosen) < max_per_mol:
        added = False
        for aid in ad_order:
            lst = by_ad[aid]
            if round_i < len(lst):
                chosen.append(lst[round_i])
                added = True
                if len(chosen) >= max_per_mol:
                    break
        if not added:
            break
        round_i += 1
    return np.array(chosen, dtype=np.int64)


@torch.no_grad()
def validate(
    model: FlareMaxSimModel,
    data: FlareV3TrainingData,
    val_cand_graphs: list[dict[str, Any]],
    device: torch.device,
    *,
    spec_batch_size: int = 256,
    mol_batch_size: int = 256,
    max_spectra_per_mol: int = 12,
    adduct_weights_preset: str = "multi_adduct",
) -> dict[str, Any]:
    was_training = [(m, m.training) for m in model.modules()]
    prev_tf32_matmul = torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else False
    prev_tf32_cudnn = torch.backends.cudnn.allow_tf32 if device.type == "cuda" else False
    prev_ff_bf16 = model.spec_encoder.ff_fourier_bf16
    prev_spec_compiled = dict(model.spec_encoder._compiled)
    prev_mol_compiled = dict(model.mol_encoder._compiled)
    model.eval()
    model.spec_encoder.ff_fourier_bf16 = False
    model.spec_encoder._compiled.clear()
    model.mol_encoder._compiled.clear()
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    try:
        mols = data.val_eval_mols
        n_q = len(mols)
        if n_q == 0 or not val_cand_graphs:
            empty_m = {"n": 0, "mrr@25": 0.0, "hit@1": 0.0, "hit@25": 0.0}
            return {
                "val_source": data.val_source,
                "n": 0,
                "n_rest": 0,
                "n_enveda180": 0,
                "spectra_evaluated": 0,
                "adduct_weights_preset": adduct_weights_preset,
                "scalars": model.scorer.scalar_values(),
                "by_polarity": {"pos_only": dict(empty_m), "neg_only": dict(empty_m), "dual": dict(empty_m)},
                "by_adduct_10": {a: {"n": 0, "mrr@25": 0.0, "hit@1": 0.0} for a in TARGET_10_ADDUCTS},
                "val_mrr_all": 0.0,
                "val_mrr_in_neg_pool": 0.0,
                "val_mrr_out_neg_pool": 0.0,
                "val_mrr_neg_pool_gap": 0.0,
                **{
                    m: {
                        "overall": dict(empty_m),
                        "rest": dict(empty_m),
                        "rest_in_neg_pool": dict(empty_m),
                        "rest_out_neg_pool": dict(empty_m),
                        "enveda180": dict(empty_m),
                    }
                    for m in ("combined", "maxsim", "p2a", "a2p", "global")
                },
            }

        ad_tbl = contrastive.resolve_adduct_weights(adduct_weights_preset)
        per_mol_rows = [
            _deterministic_val_rows_for_mol(data.rows[int(m)], data.store.adduct, max_spectra_per_mol)
            for m in mols.tolist()
        ]
        lengths = np.fromiter((len(r) for r in per_mol_rows), dtype=np.int64, count=n_q)
        mol_off = np.concatenate([[0], np.cumsum(lengths)])
        all_rows = np.concatenate(per_mol_rows)
        all_aids = data.store.adduct[all_rows]
        all_iids = data.store.instrument[all_rows]
        all_ens = data.store.energy[all_rows]
        all_ad_names = [ADDUCT_VOCAB[int(a)] for a in all_aids.tolist()]
        all_w = np.array([float(ad_tbl.get(a, contrastive.DEFAULT_ADDUCT_WEIGHT)) for a in all_ad_names], dtype=np.float32)

        # 1. Encode all selected validation query spectra in strict FP32
        spec_outputs: list[dict[str, torch.Tensor]] = []
        with torch.autocast(device_type=device.type, enabled=False):
            for i in range(0, len(all_rows), spec_batch_size):
                sb = move_spec_batch(
                    data.store.batch(all_rows[i : i + spec_batch_size], condition_dropout=0.0, energy_dropout=0.0),
                    device,
                )
                so = model.encode_spectra(sb)
                spec_outputs.append({k: v.detach().cpu() for k, v in so.items()})

        max_p = max(int(so["peak_tokens"].shape[1]) for so in spec_outputs)
        d = int(spec_outputs[0]["peak_tokens"].shape[2])
        n_s = len(all_rows)
        all_p = torch.zeros((n_s, max_p, d), dtype=torch.float32)
        all_pm = torch.zeros((n_s, max_p), dtype=torch.bool)
        all_pw = torch.zeros((n_s, max_p), dtype=torch.float32)
        all_pg = torch.zeros((n_s, d), dtype=torch.float32)
        cur = 0
        for so in spec_outputs:
            b, np_c, _ = so["peak_tokens"].shape
            all_p[cur : cur + b, :np_c] = so["peak_tokens"]
            all_pm[cur : cur + b, :np_c] = so["peak_mask"]
            all_pw[cur : cur + b, :np_c] = so["peak_weights"]
            all_pg[cur : cur + b] = so["global_vec"]
            cur += b

        # 2. Encode validation candidate molecules (conditioned by (cid, cond_id) if condition_molecule=True)
        is_cond = model.is_molecule_conditioned
        cand_atom_tok: list[torch.Tensor | None] = []
        cand_glob = torch.zeros((0, d), dtype=torch.float32)
        cond_enc_map: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        spec_cond_ids = np.zeros(n_s, dtype=np.int64)

        if is_cond:
            cond_to_id: dict[tuple[int, int, bytes], int] = {}
            u_ad, u_in, u_en = [], [], []
            for si in range(n_s):
                key = (int(all_aids[si]), int(all_iids[si]), all_ens[si].tobytes())
                cid_c = cond_to_id.get(key)
                if cid_c is None:
                    cid_c = len(u_ad)
                    cond_to_id[key] = cid_c
                    u_ad.append(int(all_aids[si]))
                    u_in.append(int(all_iids[si]))
                    u_en.append(all_ens[si])
                spec_cond_ids[si] = cid_c
            u_ad_t = torch.tensor(u_ad, dtype=torch.long)
            u_in_t = torch.tensor(u_in, dtype=torch.long)
            u_en_t = torch.from_numpy(np.stack(u_en).astype(np.float32))

            needed_pairs: set[tuple[int, int]] = set()
            for j in range(n_q):
                cids, is_self = data.val_windows[j]
                if not cids or not any(is_self):
                    continue
                s0, s1 = int(mol_off[j]), int(mol_off[j + 1])
                for cid_c in np.unique(spec_cond_ids[s0:s1]).tolist():
                    for c in cids:
                        needed_pairs.add((int(c), int(cid_c)))
            pairs_sorted = sorted(needed_pairs, key=lambda pr: int(val_cand_graphs[pr[0]]["num_atoms"]))
            with torch.autocast(device_type=device.type, enabled=False):
                for i in range(0, len(pairs_sorted), mol_batch_size):
                    bp = pairs_sorted[i : i + mol_batch_size]
                    gb_cpu = collate_compact_graphs([val_cand_graphs[c] for c, _ in bp])
                    validate_compact_graph_batch(gb_cpu)
                    cids_t = torch.tensor([cc for _, cc in bp], dtype=torch.long)
                    mo = model.encode_molecules(
                        move_graph_batch(gb_cpu, device),
                        adduct=u_ad_t[cids_t].to(device),
                        instrument=u_in_t[cids_t].to(device),
                        energy=u_en_t[cids_t].to(device),
                    )
                    at_cpu = mo["atom_tokens"].detach().cpu().to(torch.float16)
                    gv_cpu = mo["global_vec"].detach().cpu().float()
                    for k_i, pr in enumerate(bp):
                        na = int(val_cand_graphs[pr[0]]["num_atoms"])
                        cond_enc_map[pr] = (at_cpu[k_i, :na], gv_cpu[k_i])
        else:
            n_c = len(val_cand_graphs)
            order_c = sorted(range(n_c), key=lambda i: int(val_cand_graphs[i]["num_atoms"]))
            cand_atom_tok = [None] * n_c
            cand_glob = torch.zeros((n_c, d), dtype=torch.float32)
            with torch.autocast(device_type=device.type, enabled=False):
                for i in range(0, n_c, mol_batch_size):
                    idxs = order_c[i : i + mol_batch_size]
                    gb_cpu = collate_compact_graphs([val_cand_graphs[j] for j in idxs])
                    validate_compact_graph_batch(gb_cpu)
                    mo = model.encode_molecules(move_graph_batch(gb_cpu, device))
                    at_cpu = mo["atom_tokens"].detach().cpu().to(torch.float16)
                    gv_cpu = mo["global_vec"].detach().cpu().float()
                    for k_i, cid in enumerate(idxs):
                        na = int(val_cand_graphs[cid]["num_atoms"])
                        cand_atom_tok[cid] = at_cpu[k_i, :na]
                        cand_glob[cid] = gv_cpu[k_i]

        # 3. Score each validation molecule
        modes = ("combined", "maxsim", "p2a", "a2p", "global")
        mode_to_key = (("combined", "score"), ("maxsim", "maxsim"), ("p2a", "p2a"), ("a2p", "a2p"), ("global", "global"))
        rr_map = {m: np.zeros(n_q, dtype=np.float64) for m in modes}
        h1_map = {m: np.zeros(n_q, dtype=np.float64) for m in modes}
        h25_map = {m: np.zeros(n_q, dtype=np.float64) for m in modes}
        adduct_rr: dict[str, list[float]] = {a: [] for a in TARGET_10_ADDUCTS}
        adduct_h1: dict[str, list[float]] = {a: [] for a in TARGET_10_ADDUCTS}
        target_aid_to_name = {ADDUCT_VOCAB.index(a): a for a in TARGET_10_ADDUCTS}

        with torch.autocast(device_type=device.type, enabled=False):
            for j in range(n_q):
                cids, is_self = data.val_windows[j]
                if not cids or not any(is_self):
                    continue
                s0, s1 = int(mol_off[j]), int(mol_off[j + 1])
                if s1 <= s0:
                    continue
                k_w = len(cids)
                n_sj = s1 - s0
                max_na = max(int(val_cand_graphs[c]["num_atoms"]) for c in cids)
                mats = {res_k: np.empty((n_sj, k_w), dtype=np.float32) for _, res_k in mode_to_key}

                if is_cond:
                    sp_cids_j = spec_cond_ids[s0:s1]
                    for cid_c in np.unique(sp_cids_j).tolist():
                        pos = np.flatnonzero(sp_cids_j == cid_c)
                        g_idx = s0 + pos
                        a_tok = torch.zeros((k_w, max_na, d), dtype=torch.float32)
                        a_msk = torch.zeros((k_w, max_na), dtype=torch.bool)
                        a_glb = torch.zeros((k_w, d), dtype=torch.float32)
                        for ci, c in enumerate(cids):
                            t_a, g_a = cond_enc_map[(int(c), int(cid_c))]
                            na = int(t_a.shape[0])
                            a_tok[ci, :na] = t_a.float()
                            a_msk[ci, :na] = True
                            a_glb[ci] = g_a
                        pm_g = all_pm[g_idx]
                        col_any = pm_g.any(dim=0)
                        last_p = int(torch.nonzero(col_any, as_tuple=False)[-1].item()) + 1 if col_any.any() else 1
                        res = model.scorer.score_all_pairs(
                            all_p[g_idx, :last_p].to(device),
                            pm_g[:, :last_p].to(device),
                            all_pw[g_idx, :last_p].to(device),
                            all_pg[g_idx].to(device),
                            a_tok.to(device),
                            a_msk.to(device),
                            a_glb.to(device),
                            chunk_m=256,
                        )
                        for _, res_k in mode_to_key:
                            mats[res_k][pos] = res[res_k].detach().cpu().numpy().astype(np.float32)
                else:
                    a_tok = torch.zeros((k_w, max_na, d), dtype=torch.float32)
                    a_msk = torch.zeros((k_w, max_na), dtype=torch.bool)
                    for ci, c in enumerate(cids):
                        t = cand_atom_tok[c]
                        assert t is not None
                        na = int(t.shape[0])
                        a_tok[ci, :na] = t.float()
                        a_msk[ci, :na] = True
                    a_glb = cand_glob[cids]
                    pm_j = all_pm[s0:s1]
                    col_any = pm_j.any(dim=0)
                    last_p = int(torch.nonzero(col_any, as_tuple=False)[-1].item()) + 1 if col_any.any() else 1
                    res = model.scorer.score_all_pairs(
                        all_p[s0:s1, :last_p].to(device),
                        pm_j[:, :last_p].to(device),
                        all_pw[s0:s1, :last_p].to(device),
                        all_pg[s0:s1].to(device),
                        a_tok.to(device),
                        a_msk.to(device),
                        a_glb.to(device),
                        chunk_m=256,
                    )
                    for _, res_k in mode_to_key:
                        mats[res_k] = res[res_k].detach().cpu().numpy().astype(np.float32)

                w_j = all_w[s0:s1]
                self_arr = np.asarray(is_self, dtype=bool)
                for mode, key in mode_to_key:
                    mat = mats[key]
                    sc = contrastive.weighted_mean(mat, w_j, capped=False)
                    sc = np.where(np.isfinite(sc), sc, -np.inf)
                    ord_s = np.argsort(-sc, kind="stable")
                    rk = int(np.flatnonzero(self_arr[ord_s])[0]) + 1
                    if rk <= 25:
                        rr_map[mode][j] = 1.0 / rk
                        h25_map[mode][j] = 1.0
                    if rk == 1:
                        h1_map[mode][j] = 1.0
                    if mode == "combined":
                        aids_j = all_aids[s0:s1]
                        for aid_u in np.unique(aids_j).tolist():
                            aname = target_aid_to_name.get(int(aid_u))
                            if aname is None:
                                continue
                            sub_m = aids_j == aid_u
                            sc_ad = mat[sub_m].mean(axis=0)
                            sc_ad = np.where(np.isfinite(sc_ad), sc_ad, -np.inf)
                            ord_ad = np.argsort(-sc_ad, kind="stable")
                            rk_ad = int(np.flatnonzero(self_arr[ord_ad])[0]) + 1
                            adduct_rr[aname].append(1.0 / rk_ad if rk_ad <= 25 else 0.0)
                            adduct_h1[aname].append(1.0 if rk_ad == 1 else 0.0)

        syn = data.synthetic[mols]
        pol_code = np.array(
            [1 if _adduct_polarity(a) == "positive" else (-1 if _adduct_polarity(a) == "negative" else 0) for a in ADDUCT_VOCAB],
            dtype=np.int8,
        )
        has_pos = np.zeros(n_q, dtype=bool)
        has_neg = np.zeros(n_q, dtype=bool)
        for j, m in enumerate(mols.tolist()):
            pc = pol_code[data.store.adduct[data.rows[int(m)]]]
            has_pos[j] = bool((pc > 0).any())
            has_neg[j] = bool((pc < 0).any())
        pol_masks = {
            "pos_only": has_pos & ~has_neg,
            "neg_only": has_neg & ~has_pos,
            "dual": has_pos & has_neg,
        }

        def _summ(mode_k: str, mask: np.ndarray) -> dict[str, Any]:
            n = int(mask.sum())
            return {
                "n": n,
                "mrr@25": round(float(rr_map[mode_k][mask].mean()), 4) if n else 0.0,
                "hit@1": round(float(h1_map[mode_k][mask].mean()), 4) if n else 0.0,
                "hit@25": round(float(h25_map[mode_k][mask].mean()), 4) if n else 0.0,
            }

        out: dict[str, Any] = {
            "val_source": data.val_source,
            "n": int(n_q),
            "n_rest": int((~syn).sum()),
            "n_enveda180": int(syn.sum()),
            "spectra_evaluated": int(n_s),
            "adduct_weights_preset": adduct_weights_preset,
            "scalars": model.scorer.scalar_values(),
            "by_polarity": {pn: _summ("combined", pm) for pn, pm in pol_masks.items()},
            "by_adduct_10": {
                a: {
                    "n": len(adduct_rr[a]),
                    "mrr@25": round(float(np.mean(adduct_rr[a])), 4) if adduct_rr[a] else 0.0,
                    "hit@1": round(float(np.mean(adduct_h1[a])), 4) if adduct_h1[a] else 0.0,
                }
                for a in TARGET_10_ADDUCTS
            },
        }
        in_neg_mask = (
            data.val_eval_in_neg_pool
            if hasattr(data, "val_eval_in_neg_pool") and len(data.val_eval_in_neg_pool) == n_q
            else np.zeros(n_q, dtype=bool)
        )
        rest_m = ~syn
        rest_in_m = rest_m & in_neg_mask
        rest_out_m = rest_m & ~in_neg_mask
        for mode in modes:
            out[mode] = {
                "overall": _summ(mode, np.ones(n_q, dtype=bool)),
                "rest": _summ(mode, rest_m),
                "rest_in_neg_pool": _summ(mode, rest_in_m),
                "rest_out_neg_pool": _summ(mode, rest_out_m),
                "enveda180": _summ(mode, syn),
            }
        mrr_all = float(out["combined"]["rest"]["mrr@25"])
        mrr_in = float(out["combined"]["rest_in_neg_pool"]["mrr@25"])
        mrr_out = float(out["combined"]["rest_out_neg_pool"]["mrr@25"])
        out["val_mrr_all"] = mrr_all
        out["val_mrr_in_neg_pool"] = mrr_in
        out["val_mrr_out_neg_pool"] = mrr_out
        out["val_mrr_neg_pool_gap"] = round(mrr_out - mrr_in, 4) if (rest_in_m.any() and rest_out_m.any()) else 0.0
        return out
    finally:
        model.spec_encoder.ff_fourier_bf16 = prev_ff_bf16
        model.spec_encoder._compiled.clear()
        model.spec_encoder._compiled.update(prev_spec_compiled)
        model.mol_encoder._compiled.clear()
        model.mol_encoder._compiled.update(prev_mol_compiled)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32_matmul
            torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn
        for mod, tr in was_training:
            mod.train(tr)


def gpu_stats() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
    except Exception:
        return "n/a"


def build_model_and_opt(
    cfg: TrainConfig,
    device: torch.device,
    log,
) -> tuple[FlareMaxSimModel, torch.optim.Optimizer, dict[str, Any]]:
    if cfg.tiny_model_test:
        model = FlareMaxSimModel.build(
            d_int=cfg.d_int,
            dreams_args={
                "d_fourier": 48, "d_peak": 16, "n_layers": 4, "n_heads": 4,
                "ff_fourier_depth": 2, "ff_fourier_d": 32, "fourier_strategy": "voronov_et_al",
                "fourier_num_freqs": 32, "fourier_min_freq": 1e-3,
                "attention_mask_mode": cfg.attention_mask_mode,
            },
            graphormer_args={
                "num_atom_features": 89, "num_degree": 8, "num_edge_features": 30,
                "num_spatial": 1025, "num_edge_dis": 10, "edge_type": "multi_hop",
                "multi_hop_max_dist": 10, "num_encoder_layers": 2, "embedding_dim": 32,
                "ffn_embedding_dim": 64, "num_attention_heads": 4,
                "dropout": 0.0, "attention_dropout": 0.0, "activation_dropout": 0.0,
            },
            use_instrument_token=cfg.use_instrument_token,
            use_simulated_inst_token=bool(cfg.use_instrument_token and cfg.use_simulated_inst_token),
            strip_stereo=cfg.strip_stereo,
            attention_mask_mode=cfg.attention_mask_mode,
            proj_kind=cfg.proj_kind,
            proj_dropout=cfg.proj_dropout,
            condition_molecule=cfg.condition_molecule,
            mol_cond_dim=min(cfg.mol_cond_dim, 32),
            init_alpha=cfg.init_alpha,
            init_gamma=cfg.init_gamma,
            max_gamma=cfg.max_gamma,
            init_scale=cfg.init_scale,
            min_scale=cfg.min_scale,
            max_scale=cfg.max_scale,
            mixed_precision=cfg.mixed_precision,
        )
        init_info: dict[str, Any] = {"tiny_model_test": True}
    elif cfg.ranker_init or cfg.glacier_init:
        r_p = Path(cfg.ranker_init)
        g_p = Path(cfg.glacier_init)
        if not r_p.is_file():
            raise FileNotFoundError(f"FLARE v3 --ranker-init checkpoint not found: {r_p}")
        if not g_p.is_file():
            raise FileNotFoundError(f"FLARE v3 --glacier-init checkpoint not found: {g_p}")
        model, init_info = FlareMaxSimModel.from_pretrained(
            r_p,
            g_p,
            d_int=cfg.d_int,
            init_alpha=cfg.init_alpha,
            init_gamma=cfg.init_gamma,
            max_gamma=cfg.max_gamma,
            init_scale=cfg.init_scale,
            min_scale=cfg.min_scale,
            max_scale=cfg.max_scale,
            mixed_precision=cfg.mixed_precision,
            glacier_source=cfg.glacier_source,
            attention_mask_mode=cfg.attention_mask_mode,
            use_instrument_token=cfg.use_instrument_token,
            use_simulated_inst_token=bool(cfg.use_instrument_token and cfg.use_simulated_inst_token),
            strip_stereo=cfg.strip_stereo,
            proj_kind=cfg.proj_kind,
            proj_dropout=cfg.proj_dropout,
            condition_molecule=cfg.condition_molecule,
            mol_cond_dim=cfg.mol_cond_dim,
        )
        init_info["ranker_init"]["sha256"] = _file_sha256(r_p)
        init_info["glacier_init"]["sha256"] = _file_sha256(g_p)
        log(
            f"Warm-start verified (weights_only=True): ranker={r_p.name} "
            f"({init_info['ranker_init']['loaded_tensors']} tensors, inst={init_info['ranker_init']['instrument_token_init']}), "
            f"glacier={g_p.name} ({init_info['glacier_init']['loaded_tensors']} tensors)"
        )
    else:
        model = FlareMaxSimModel.build(
            d_int=cfg.d_int,
            use_instrument_token=cfg.use_instrument_token,
            use_simulated_inst_token=bool(cfg.use_instrument_token and cfg.use_simulated_inst_token),
            strip_stereo=cfg.strip_stereo,
            attention_mask_mode=cfg.attention_mask_mode,
            proj_kind=cfg.proj_kind,
            proj_dropout=cfg.proj_dropout,
            condition_molecule=cfg.condition_molecule,
            mol_cond_dim=cfg.mol_cond_dim,
            init_alpha=cfg.init_alpha,
            init_gamma=cfg.init_gamma,
            max_gamma=cfg.max_gamma,
            init_scale=cfg.init_scale,
            min_scale=cfg.min_scale,
            max_scale=cfg.max_scale,
            mixed_precision=cfg.mixed_precision,
        )
        init_info = {"scratch": True}

    model.to(device)
    is_cuda = device.type == "cuda"
    model.configure_fast_path(
        sparse_front_end=True,
        ff_fourier_bf16=is_cuda,
        use_sdpa=True,
        compile_dreams=bool(cfg.compile_dreams and is_cuda),
        compile_graphormer=bool(cfg.compile_graphormer and is_cuda),
    )

    groups = build_parameter_groups(model, cfg)
    log(
        "param groups: "
        + ", ".join(
            f"{g['name']}(lr={g['base_lr']:g},wd={g['weight_decay']:g},{sum(p.numel() for p in g['params']):,})"
            for g in groups
        )
    )
    opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay, fused=is_cuda)
    return model, opt, init_info


def _save_resume_state(
    path: Path,
    *,
    epoch: int,
    step: int,
    best_mrr: float,
    best_epoch: int,
    best_ema_mrr: float,
    best_ema_epoch: int,
    model: FlareMaxSimModel,
    opt: torch.optim.Optimizer,
    ema: ModelEMA | None,
    rng: np.random.Generator,
    rng_sim: np.random.Generator | None,
    record: dict[str, Any],
    cond_init_weights: dict[str, torch.Tensor] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "epoch": int(epoch),
        "step": int(step),
        "best_mrr": float(best_mrr),
        "best_epoch": int(best_epoch),
        "best_ema_mrr": float(best_ema_mrr),
        "best_ema_epoch": int(best_ema_epoch),
        "model_state_dict": {_clean_state_key(k): v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer_state_dict": opt.state_dict(),
        "ema_shadow": ({k: v.detach().cpu() for k, v in ema.shadow.items()} if ema is not None else None),
        "ema_num_updates": (int(ema.num_updates) if ema is not None else 0),
        "cond_init_weights": (
            {k: v.detach().cpu() for k, v in cond_init_weights.items()} if cond_init_weights is not None else None
        ),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        "numpy_rng_state": rng.bit_generator.state,
        "numpy_rng_sim_state": (rng_sim.bit_generator.state if rng_sim is not None else None),
        "record": record,
    }
    _atomic_torch_save(payload, path)


def train(cfg: TrainConfig) -> dict[str, Any]:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = make_log(out_dir / "train.log")
    metrics_jsonl = out_dir / "metrics.jsonl"
    t_run0 = time.monotonic()

    def _write_jsonl(payload: dict[str, Any]) -> None:
        with open(metrics_jsonl, "a") as mf:
            mf.write(json.dumps(_json_safe(payload), allow_nan=False, default=str) + "\n")

    device = torch.device(
        "cuda" if (cfg.device == "auto" and torch.cuda.is_available()) else ("cpu" if cfg.device == "auto" else cfg.device)
    )
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = bool(cfg.use_tf32)
        torch.backends.cudnn.allow_tf32 = bool(cfg.use_tf32)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    eff_workers = resolve_default_workers(cfg.workers)
    preserve_inst_ids = (SIMULATED_INSTRUMENT_ID,) if (cfg.use_instrument_token and cfg.use_simulated_inst_token) else ()
    log(f"=== FLARE v3.1 Training: {cfg.run_name} on {device} ({gpu_stats()}) ===")
    log(
        f"v3.1 config: attn_mask={cfg.attention_mask_mode}, inst_tok={cfg.use_instrument_token}, "
        f"sim_inst_tok={bool(preserve_inst_ids)}, strip_stereo={cfg.strip_stereo}, "
        f"d_int={cfg.d_int}, proj={cfg.proj_kind}, cond_mol={cfg.condition_molecule}, "
        f"max_scale={cfg.max_scale:g}, unfreeze_top={cfg.unfreeze_top_layers} "
        f"(lr_top={cfg.lr_dreams_top:g}, decay={cfg.dreams_layer_decay}), "
        f"k_neg={cfg.k_negatives}(max={cfg.max_neg_per_batch}), cond_drop={cfg.condition_dropout}, "
        f"workers={eff_workers}, prefetch={cfg.prefetch_depth}"
    )

    t_startup0 = time.perf_counter()
    data = FlareV3TrainingData(cfg, log=log)

    raw_val_graphs = featurize_smiles_parallel(
        data.val_cand_smiles,
        processes=eff_workers,
        canonicalized=True,
        strip_stereo=cfg.strip_stereo,
        log=log,
    )
    if any(g is None for g in raw_val_graphs):
        raise RuntimeError(f"Expected 100% simulable val_cand_smiles, got {sum(g is None for g in raw_val_graphs)} bad")
    val_cand_graphs = [g for g in raw_val_graphs if g is not None]
    startup_s = round(time.perf_counter() - t_startup0, 2)
    startup_rss_gb = _host_rss_gb()
    log(f"startup: startup_s={startup_s:.2f}s host_rss_gb={startup_rss_gb:.3f}")

    model, opt, init_info = build_model_and_opt(cfg, device, log)
    tracker = MovementTracker(model)
    ema = ModelEMA(model, cfg.ema_decay) if cfg.ema_decay > 0.0 else None

    n_lib = data.n_library_train
    sampler = MoleculeSampler(
        data.rows[:n_lib],
        cfg.batch_size,
        rng,
        data.masses[:n_lib],
        data.synthetic[:n_lib],
        cfg.synthetic_cap,
        cfg.batch_mode,
        row_sampling=data.lib_row_sampling,
    )
    sim_sampler, rng_sim = None, None
    if data.n_train > n_lib:
        rng_sim = np.random.default_rng(cfg.seed + SIMULATED_SEED_OFFSET)
        n_sim_epoch = int(np.floor(cfg.simulated_cap / (1.0 - cfg.simulated_cap) * sampler.n_epoch))
        sim_sampler = SubsetSampler(
            data.rows[n_lib : data.n_train],
            cfg.batch_size,
            rng_sim,
            data.masses[n_lib : data.n_train],
            n_sim_epoch,
            cfg.batch_mode,
            row_sampling=data.sim_row_sampling,
        )

    grad_accum = max(1, int(cfg.grad_accum))
    micro_steps_per_epoch = min(
        sampler.batches_per_epoch() + (sim_sampler.batches_per_epoch() if sim_sampler else 0),
        cfg.max_steps_per_epoch or 10**9,
    )
    steps_per_epoch = max(1, math.ceil(micro_steps_per_epoch / grad_accum))
    total_steps = steps_per_epoch * cfg.epochs
    curr_start = (
        int(round(total_steps * max(0.0, 1.0 - cfg.curriculum_final_share)))
        if (cfg.hard_negatives and data.exact_sampler is not None)
        else None
    )
    if cfg.warmup_epochs > 0:
        head_warmup = cfg.warmup_epochs * steps_per_epoch
    elif cfg.head_warmup_steps > 0:
        head_warmup = min(cfg.head_warmup_steps, max(1, steps_per_epoch // 2))
    else:
        head_warmup = 0
    # Only apply mid-run curriculum LR restart when hard negatives transition AFTER head warmup
    lr_curr_start = curr_start if (curr_start is not None and curr_start > head_warmup) else None

    record: dict[str, Any] = {
        "run": cfg.run_name,
        "version": "flare_v3.1",
        "strip_stereo": bool(cfg.strip_stereo),
        "use_simulated_inst_token": bool(preserve_inst_ids),
        "config": asdict(cfg),
        "init": init_info,
        "leakage_audit": data.leakage_audit,
        "active_conditioning_rows": data.active_conditioning_rows,
        "informational_rare_conditioning_rows": data.informational_rare_conditioning_rows,
        "runtime_leakage": 0,
        "hardware": {
            "platform": platform.platform(),
            "torch": torch.__version__,
            "device": str(device),
            "gpu": gpu_stats(),
            "cpu_count": os.cpu_count(),
        },
        "schedule": {
            "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps,
            "head_warmup_steps": head_warmup,
            "backbone_warmup_steps": cfg.backbone_warmup_steps,
            "curriculum_start_step": curr_start,
        },
        "step0_val": None,
        "epochs": [],
        "best": None,
        "best_ema": None,
    }

    start_epoch = 0
    step = 0
    best_mrr = -1.0
    best_epoch = 0
    best_ema_mrr = -1.0
    best_ema_epoch = 0

    resume_path: Path | None = None
    if cfg.resume:
        cand_r = (out_dir / "resume_state.pt") if cfg.resume == "auto" else Path(cfg.resume)
        if cand_r.is_file():
            resume_path = cand_r
        elif cfg.resume != "auto":
            raise FileNotFoundError(f"--resume checkpoint does not exist: {cand_r}")

    if resume_path is not None:
        rs = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(rs["model_state_dict"], strict=True)
        model.to(device)
        opt.load_state_dict(rs["optimizer_state_dict"])
        if ema is not None and rs.get("ema_shadow") is not None:
            for k, v in rs["ema_shadow"].items():
                ema.shadow[k].copy_(v.to(device=ema.shadow[k].device, dtype=ema.shadow[k].dtype))
            ema.num_updates = int(rs.get("ema_num_updates", 0))
        if rs.get("torch_rng_state") is not None:
            torch.set_rng_state(rs["torch_rng_state"])
        if device.type == "cuda" and rs.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state(rs["cuda_rng_state"])
        if rs.get("numpy_rng_state") is not None:
            rng.bit_generator.state = rs["numpy_rng_state"]
        if rng_sim is not None and rs.get("numpy_rng_sim_state") is not None:
            rng_sim.bit_generator.state = rs["numpy_rng_sim_state"]
        start_epoch = int(rs["epoch"])
        step = int(rs["step"])
        best_mrr = float(rs["best_mrr"])
        best_epoch = int(rs["best_epoch"])
        best_ema_mrr = float(rs["best_ema_mrr"])
        best_ema_epoch = int(rs["best_ema_epoch"])
        if isinstance(rs.get("record"), dict):
            record = rs["record"]
        tracker.load_cond_init_weights(rs.get("cond_init_weights"))
        best_hg = record.get("best_health_gate")
        best_ema_hg = record.get("best_ema_health_gate")
    else:
        best_hg = None
        best_ema_hg = None
        metrics_jsonl.write_text("")
        t_v0 = time.monotonic()
        val0 = validate(
            model, data, val_cand_graphs, device,
            max_spectra_per_mol=cfg.val_max_spectra_per_mol,
            adduct_weights_preset=cfg.val_adduct_weights,
        )
        v0_s = time.monotonic() - t_v0
        rest0 = float(val0["combined"]["rest"]["mrr@25"])
        sc0 = model.scorer.scalar_values()
        record["step0_val"] = {"val": val0, "val_s": round(v0_s, 1), "scalars": sc0}
        mv0 = tracker.measure(model)
        hg0 = evaluate_flare_health_gate(
            model,
            mv0,
            0,
            0,
            cfg,
            active_rows=data.active_conditioning_rows,
            cond_init_weights=tracker.cond_init_weights,
            rare_rows=data.informational_rare_conditioning_rows,
        )
        record["health_gate"] = hg0
        log(
            f"STEP 0 BASELINE VAL: rest_mrr25={rest0:.4f} (val_s={v0_s:.1f}s, not promoted as best.pt/best_ema.pt)"
        )
        # Gate #1: NEVER promote step-0 weights as best.pt/best_ema.pt; record baseline separately.
        _, step0_sel_name = _select_flare_val_mrr(val0, cfg, has_exact_sampler=(data.exact_sampler is not None))
        _write_checkpoint_record(
            out_dir / "step0_baseline.pt",
            epoch=0,
            step=0,
            val=val0,
            scalars=sc0,
            movement=mv0,
            health_gate=hg0,
            is_ema=False,
            strip_stereo=cfg.strip_stereo,
            use_simulated_inst_token=bool(preserve_inst_ids),
            val_select_metric=step0_sel_name,
        )
        _write_jsonl({"event": "step0_val", "epoch": 0, "step": 0, "rest_mrr25": rest0, "val": val0})

    record["startup_s"] = startup_s
    record["startup_host_rss_gb"] = startup_rss_gb
    _write_jsonl({"event": "startup", "startup_s": startup_s, "host_rss_gb": startup_rss_gb})

    backbones_unfrozen = (head_warmup == 0) or (step >= head_warmup)
    if not backbones_unfrozen:
        model.spec_encoder.set_dreams_trainable(0, train_front_end=False, train_tokens=True, train_fourier_ext=False)
        model.mol_encoder.set_backbone_trainable(False)
    else:
        model.spec_encoder.set_dreams_trainable(
            cfg.unfreeze_top_layers, train_front_end=cfg.train_dreams_front_end, train_tokens=True, train_fourier_ext=True
        )
        model.mol_encoder.set_backbone_trainable(True)

    target_aid_vec = torch.tensor([ADDUCT_VOCAB.index(a) for a in TARGET_10_ADDUCTS], dtype=torch.long, device=device).unsqueeze(1)
    featurizer = ParallelGraphFeaturizer(
        workers=eff_workers,
        cache_size_per_worker=cfg.worker_cache_size,
        strip_stereo=cfg.strip_stereo,
    )
    featurizer.start()
    stopped_early_wall = False
    last_completed_epoch = start_epoch

    def _new_prof() -> dict[str, float]:
        return {
            "prefetch_wait": 0.0, "h2d": 0.0, "fwd_spec": 0.0, "fwd_pos": 0.0, "fwd_neg": 0.0,
            "loss": 0.0, "bwd": 0.0, "opt": 0.0, "step": 0.0,
            "s2m_valid": 0.0, "m2s_valid": 0.0, "mb": 0.0, "n": 0.0, "sync_n": 0.0,
        }

    def _prof_summary(p: dict[str, float], unfrozen_flag: int) -> dict[str, Any]:
        n = max(1.0, p["n"])
        mb = max(1.0, p["mb"])
        st_ms = p["step"] / n
        return {
            "prefetch_wait_ms": round(p["prefetch_wait"] / n, 2),
            "h2d_ms": round(p["h2d"] / n, 2),
            "fwd_spec_ms": round(p["fwd_spec"] / n, 2),
            "fwd_pos_ms": round(p["fwd_pos"] / n, 2),
            "fwd_neg_ms": round(p["fwd_neg"] / n, 2),
            "loss_ms": round(p["loss"] / n, 2),
            "bwd_ms": round(p["bwd"] / n, 2),
            "opt_ms": round(p["opt"] / n, 2),
            "step_ms": round(st_ms, 2),
            "steps_per_s": round(1000.0 / max(st_ms, 1e-6), 3),
            "peak_vram_gb": _peak_vram_gb(device),
            "host_rss_gb": _host_rss_gb(),
            "unfrozen": int(unfrozen_flag),
            "s2m_valid": round(p["s2m_valid"] / mb, 4),
            "m2s_valid": round(p["m2s_valid"] / mb, 4),
            "cuda_synced": bool(device.type == "cuda" and p["n"] > 0 and p["sync_n"] == p["n"]),
        }

    run_total_opt_steps = max(1, (cfg.epochs - start_epoch) * steps_per_epoch)
    opt_steps_in_run = 0

    try:
        for epoch in range(start_epoch, cfg.epochs):
            t_ep = time.monotonic()
            model.train()
            if not backbones_unfrozen:
                model.spec_encoder.backbone.eval()
                model.mol_encoder.graphormer.eval()

            raw_iter = epoch_batches(sampler, sim_sampler, n_lib)
            pending: collections.deque = collections.deque()
            epoch_start_step = step
            submitted = 0

            def _enqueue() -> bool:
                nonlocal submitted
                if submitted >= micro_steps_per_epoch:
                    return False
                item = next(raw_iter, None)
                if item is None:
                    return False
                mols, rows, is_sim = item
                st_idx = epoch_start_step + (submitted // grad_accum)
                step_rng = rng_sim if is_sim else rng
                raw_aids = torch.from_numpy(data.store.adduct[np.asarray(rows, dtype=np.int64)].copy())
                sb = data.store.batch(
                    rows,
                    cfg.condition_dropout,
                    step_rng,
                    cfg.energy_dropout,
                    preserve_instrument_ids=preserve_inst_ids,
                )
                pos_smis = [data.smiles[int(m)] for m in mols]
                neg_smis: list[str] = []
                neg_owners = np.zeros(0, dtype=np.int64)
                active_curr = curr_start is not None and st_idx >= curr_start and data.exact_sampler is not None
                # When condition_molecule=True, ALWAYS supply owner-matched same-condition hard negatives from Epoch 1!
                use_hard_negs = (
                    data.exact_sampler is not None
                    and cfg.hard_negatives
                    and (active_curr or model.is_molecule_conditioned)
                )
                if use_hard_negs:
                    k_now = cfg.k_negatives if active_curr else min(cfg.k_negatives, 8)
                    ex14 = {data.molecules[int(m)][:14] for m in mols}
                    ex14 |= {data.exact_sampler.mol_ik14[int(m)] for m in mols if data.exact_sampler.mol_ik14[int(m)]}
                    neg_smis, neg_owners = data.exact_sampler.sample_smiles_with_owners(
                        mols,
                        k_now,
                        cfg.exact_pubchem_share,
                        0.0 if is_sim else cfg.negative_library_share,
                        step_rng,
                        ex14,
                        max_total_neg=cfg.max_neg_per_batch,
                    )
                fut = featurizer.submit(pos_smis, pos_canonicalized=True, neg_smiles=neg_smis, return_neg_kept=True)
                pending.append((is_sim, use_hard_negs, sb, raw_aids, neg_owners, fut, len(neg_smis)))
                submitted += 1
                return True

            for _ in range(min(cfg.prefetch_depth, micro_steps_per_epoch)):
                if not _enqueue():
                    break

            losses_main: list[float] = []
            losses_ms: list[float] = []
            losses_hard: list[float] = []
            adduct_loss_sum = torch.zeros(len(TARGET_10_ADDUCTS), dtype=torch.float64, device=device)
            adduct_loss_cnt = torch.zeros(len(TARGET_10_ADDUCTS), dtype=torch.float64, device=device)
            n_neg_epoch = 0
            scale_ceiling_warnings = 0
            b_idx = 0
            accum_count = 0
            win_prof = _new_prof()
            ep_prof = _new_prof()
            do_sync = False
            t_ostep0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)

            while pending:
                if accum_count == 0:
                    do_sync = bool(cfg.profile_sync and device.type == "cuda" and (run_total_opt_steps <= 100 or opt_steps_in_run < 30))
                    _maybe_sync(do_sync)
                    t_ostep0 = time.perf_counter()
                is_sim, active_curr, sb_cpu, raw_aids_cpu, neg_owners_np, fut, n_neg_s = pending.popleft()
                _enqueue()

                if accum_count == 0:
                    if not backbones_unfrozen and step >= head_warmup:
                        backbones_unfrozen = True
                        model.spec_encoder.set_dreams_trainable(
                            cfg.unfreeze_top_layers,
                            train_front_end=cfg.train_dreams_front_end,
                            train_tokens=True,
                            train_fourier_ext=True,
                        )
                        model.mol_encoder.set_backbone_trainable(True)
                        model.train()
                        log(f"step {step}: head warmup complete -> unfroze top-{cfg.unfreeze_top_layers} DreaMS + Graphormer!")

                    b_mult, h_mult = lr_schedule_mult(
                        step, total_steps, head_warmup, cfg.backbone_warmup_steps,
                        lr_curr_start, cfg.curriculum_lr_restart, cfg.curriculum_warmup_steps,
                    )
                    for g in opt.param_groups:
                        mult = b_mult if g["role"] == "backbone" else h_mult
                        g["lr"] = g["base_lr"] * mult

                t_pf0 = time.perf_counter()
                pos_gb_cpu, neg_gb_cpu, kept_neg_idx = featurizer.resolve(fut, pin_memory=(device.type == "cuda"))
                t_h2d0 = time.perf_counter()
                if device.type == "cuda":
                    sb_cpu = pin_spec_batch(sb_cpu)
                    raw_aids_cpu = raw_aids_cpu.pin_memory()
                sb = move_spec_batch(sb_cpu, device, non_blocking=(device.type == "cuda"))
                raw_aids = raw_aids_cpu.to(device, non_blocking=(device.type == "cuda"))
                pos_gb = move_graph_batch(pos_gb_cpu, device, non_blocking=(device.type == "cuda"))
                neg_gb = move_graph_batch(neg_gb_cpu, device, non_blocking=(device.type == "cuda")) if neg_gb_cpu is not None else None
                n_neg_epoch += n_neg_s

                neg_owner_t: torch.Tensor | None = None
                if neg_gb is not None and len(kept_neg_idx) > 0 and len(neg_owners_np) > 0:
                    neg_owner_t = torch.from_numpy(neg_owners_np[kept_neg_idx]).to(device, non_blocking=(device.type == "cuda"))
                _maybe_sync(do_sync)
                t_fs0 = time.perf_counter()

                with model.autocast(device):
                    so = model.encode_spectra(sb)
                    _maybe_sync(do_sync)
                    t_fp0 = time.perf_counter()
                    if model.is_molecule_conditioned:
                        mo = model.encode_molecules(pos_gb, adduct=sb.adduct, instrument=sb.instrument, energy=sb.energy)
                        _maybe_sync(do_sync)
                        t_fn0 = time.perf_counter()
                        if neg_gb is not None:
                            nmo = _encode_neg_molecules_chunked(
                                model,
                                neg_gb,
                                adduct=sb.adduct[neg_owner_t] if neg_owner_t is not None else None,
                                instrument=sb.instrument[neg_owner_t] if neg_owner_t is not None else None,
                                energy=sb.energy[neg_owner_t] if neg_owner_t is not None else None,
                                chunk_size=cfg.neg_encode_chunk,
                                use_checkpoint=cfg.checkpoint_neg_graphs,
                            )
                            _maybe_sync(do_sync)
                        else:
                            nmo = None
                    else:
                        mo = model.encode_molecules(pos_gb)
                        _maybe_sync(do_sync)
                        t_fn0 = time.perf_counter()
                        if neg_gb is not None:
                            nmo = _encode_neg_molecules_chunked(
                                model,
                                neg_gb,
                                adduct=None,
                                instrument=None,
                                energy=None,
                                chunk_size=cfg.neg_encode_chunk,
                                use_checkpoint=cfg.checkpoint_neg_graphs,
                            )
                            _maybe_sync(do_sync)
                        else:
                            nmo = None
                t_ls0 = time.perf_counter()

                spec_sig = compute_condition_signature(sb.adduct, sb.instrument, sb.energy) if model.is_molecule_conditioned else None

                with torch.autocast(device_type=device.type, enabled=False):
                    loss, linfo = model.contrastive_loss(
                        so,
                        mo,
                        nmo,
                        aux_maxsim_weight=cfg.aux_maxsim_weight,
                        return_per_sample=True,
                        spec_cond_sig=spec_sig,
                        neg_owner_idx=neg_owner_t,
                        mask_mismatched_conditions=bool(cfg.mask_mismatched_conditions and model.is_molecule_conditioned),
                        min_same_cond_negs=cfg.min_same_cond_negs,
                        hard_isomer_weight=cfg.hard_isomer_weight if active_curr else 0.0,
                    )
                if not bool(torch.isfinite(loss).item()):
                    raise RuntimeError(f"Non-finite loss detected at epoch {epoch + 1}, step {step}")
                _maybe_sync(do_sync)
                t_bw0 = time.perf_counter()

                valid_s2m = linfo.get("valid_s2m")
                ad_mask = (raw_aids.unsqueeze(0) == target_aid_vec).to(torch.float64)
                if valid_s2m is not None:
                    ad_mask = ad_mask * valid_s2m.to(torch.float64).unsqueeze(0)
                per_s_f64 = linfo["per_sample_s2m"].to(torch.float64)
                adduct_loss_sum.add_(ad_mask @ per_s_f64)
                adduct_loss_cnt.add_(ad_mask.sum(dim=1))

                # Determine true micro-batch divisor for exact gradient accumulation (handles final partial window cleanly)
                remaining_after = len(pending)
                cur_window = min(grad_accum, accum_count + 1 + remaining_after) if (accum_count + 1 + remaining_after) < grad_accum else grad_accum
                (loss / float(cur_window)).backward()
                _maybe_sync(do_sync)
                t_bw1 = time.perf_counter()

                for acc_p in (win_prof, ep_prof):
                    acc_p["prefetch_wait"] += (t_h2d0 - t_pf0) * 1000.0
                    acc_p["h2d"] += (t_fs0 - t_h2d0) * 1000.0
                    acc_p["fwd_spec"] += (t_fp0 - t_fs0) * 1000.0
                    acc_p["fwd_pos"] += (t_fn0 - t_fp0) * 1000.0
                    acc_p["fwd_neg"] += (t_ls0 - t_fn0) * 1000.0
                    acc_p["loss"] += (t_bw0 - t_ls0) * 1000.0
                    acc_p["bwd"] += (t_bw1 - t_bw0) * 1000.0
                    acc_p["s2m_valid"] += float(linfo.get("frac_valid_s2m", 1.0))
                    acc_p["m2s_valid"] += float(linfo.get("frac_valid_m2s", 1.0))
                    acc_p["mb"] += 1.0

                accum_count += 1
                b_idx += 1
                losses_main.append(linfo["loss_main"])
                losses_ms.append(linfo["loss_maxsim"])
                if "loss_hard_isomer" in linfo:
                    losses_hard.append(linfo["loss_hard_isomer"])

                if accum_count >= grad_accum or remaining_after == 0:
                    t_opt0 = time.perf_counter()
                    if cfg.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(
                            [p for g in opt.param_groups for p in g["params"] if p.grad is not None],
                            cfg.grad_clip,
                        )
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    if ema is not None:
                        ema.update(model)
                    _maybe_sync(do_sync)
                    t_opt1 = time.perf_counter()

                    for acc_p in (win_prof, ep_prof):
                        acc_p["opt"] += (t_opt1 - t_opt0) * 1000.0
                        acc_p["step"] += (t_opt1 - t_ostep0) * 1000.0
                        acc_p["n"] += 1.0
                        acc_p["sync_n"] += 1.0 if do_sync else 0.0

                    step += 1
                    opt_steps_in_run += 1
                    accum_count = 0

                    if model.scorer.is_near_scale_ceiling(0.95):
                        scale_ceiling_warnings += 1
                        if scale_ceiling_warnings <= 3:
                            sc_w = model.scorer.scalar_values()
                            log(
                                f"WARNING: FLARE scale={sc_w['scale']:.2f} reached "
                                f"{sc_w['scale_ceiling_frac'] * 100:.1f}% of max_scale={sc_w['max_scale']:.1f}!"
                            )

                    is_sync_flush = bool(cfg.profile_sync and device.type == "cuda" and run_total_opt_steps > 100 and opt_steps_in_run == 30)
                    if (cfg.log_every and (step % cfg.log_every == 0 or remaining_after == 0)) or is_sync_flush:
                        sc = model.scorer.scalar_values()
                        prof_w = _prof_summary(win_prof, 1 if backbones_unfrozen else 0)
                        lm_w = round(float(np.mean(losses_main[-max(1, cfg.log_every):])), 4)
                        lms_w = round(float(np.mean(losses_ms[-max(1, cfg.log_every):])), 4)
                        log(
                            f"ep {epoch + 1}/{cfg.epochs} micro {b_idx}/{micro_steps_per_epoch} opt_step={step} "
                            f"loss={lm_w:.4f} ms={lms_w:.4f} "
                            f"s2m_valid={prof_w['s2m_valid']:.2f} m2s_valid={prof_w['m2s_valid']:.2f} "
                            f"a={sc['alpha']:.3f} g={sc['gamma']:.3f} s={sc['scale']:.1f}/{sc['max_scale']:.0f} | "
                            f"step={prof_w['step_ms']:.1f}ms ({prof_w['steps_per_s']:.2f}/s) "
                            f"pf={prof_w['prefetch_wait_ms']:.1f} h2d={prof_w['h2d_ms']:.1f} "
                            f"fspec={prof_w['fwd_spec_ms']:.1f} fpos={prof_w['fwd_pos_ms']:.1f} fneg={prof_w['fwd_neg_ms']:.1f} "
                            f"ls={prof_w['loss_ms']:.1f} bwd={prof_w['bwd_ms']:.1f} opt={prof_w['opt_ms']:.1f} "
                            f"vram={prof_w['peak_vram_gb']:.2f}GB rss={prof_w['host_rss_gb']:.2f}GB unf={prof_w['unfrozen']}"
                        )
                        _write_jsonl({
                            "event": "step",
                            "epoch": epoch + 1,
                            "step": step,
                            "micro": b_idx,
                            "micro_steps_per_epoch": micro_steps_per_epoch,
                            "loss_main": lm_w,
                            "loss_maxsim": lms_w,
                            "profile": prof_w,
                        })
                        win_prof = _new_prof()

            prof_ep = _prof_summary(ep_prof, 1 if backbones_unfrozen else 0)
            train_s = time.monotonic() - t_ep
            t_val = time.monotonic()
            val = validate(
                model, data, val_cand_graphs, device,
                max_spectra_per_mol=cfg.val_max_spectra_per_mol,
                adduct_weights_preset=cfg.val_adduct_weights,
            )
            val_ema = None
            if ema is not None:
                with ema.apply_to(model):
                    val_ema = validate(
                        model, data, val_cand_graphs, device,
                        max_spectra_per_mol=cfg.val_max_spectra_per_mol,
                        adduct_weights_preset=cfg.val_adduct_weights,
                    )
            val_s = time.monotonic() - t_val

            movement = tracker.measure(model)
            sc = model.scorer.scalar_values()
            rest_comb = float(val["combined"]["rest"]["mrr@25"])
            ad_sum_cpu = adduct_loss_sum.detach().cpu().tolist()
            ad_cnt_cpu = adduct_loss_cnt.detach().cpu().tolist()
            loss_by_adduct_10 = {
                a: {"loss": (round(float(s / c), 4) if c > 0 else None), "n": int(round(c))}
                for a, s, c in zip(TARGET_10_ADDUCTS, ad_sum_cpu, ad_cnt_cpu)
            }

            has_ex = data.exact_sampler is not None
            sel_comb, sel_metric_name = _select_flare_val_mrr(val, cfg, has_exact_sampler=has_ex)
            entry: dict[str, Any] = {
                "epoch": epoch + 1,
                "steps": step,
                "loss_main": round(float(np.mean(losses_main)), 4) if losses_main else None,
                "loss_maxsim": round(float(np.mean(losses_ms)), 4) if losses_ms else None,
                "loss_hard_isomer": round(float(np.mean(losses_hard)), 4) if losses_hard else None,
                "loss_by_adduct_10": loss_by_adduct_10,
                "negatives_used": int(n_neg_epoch),
                "scale_ceiling_warnings": int(scale_ceiling_warnings),
                "profile": prof_ep,
                "scalars": sc,
                "movement_rel_l2": movement,
                "train_s": round(train_s, 1),
                "val_s": round(val_s, 1),
                "val_mrr_all": float(val.get("val_mrr_all", rest_comb)),
                "val_mrr_in_neg_pool": float(val.get("val_mrr_in_neg_pool", 0.0)),
                "val_mrr_out_neg_pool": float(val.get("val_mrr_out_neg_pool", 0.0)),
                "val_mrr_neg_pool_gap": float(val.get("val_mrr_neg_pool_gap", 0.0)),
                "val_select_metric": sel_metric_name,
                "val": val,
                **({"val_ema": val_ema} if val_ema is not None else {}),
            }
            record["epochs"].append(entry)
            top_l = model.spec_encoder.backbone.transformer_encoder.n_layers - 1
            if val_ema is not None:
                ema_sel_log, _ = _select_flare_val_mrr(val_ema, cfg, has_exact_sampler=has_ex)
                ema_str = (
                    f" | ema_all={val_ema.get('val_mrr_all', val_ema['combined']['rest']['mrr@25']):.4f} "
                    f"ema_in={val_ema.get('val_mrr_in_neg_pool', 0.0):.4f} "
                    f"ema_gap={val_ema.get('val_mrr_neg_pool_gap', 0.0):+.4f} "
                    f"(ema_sel={ema_sel_log:.4f})"
                )
            else:
                ema_str = ""
            log(
                f"EPOCH {epoch + 1}/{cfg.epochs}: loss={entry['loss_main']:.4f} | "
                f"val_all={entry['val_mrr_all']:.4f} in_neg={entry['val_mrr_in_neg_pool']:.4f} "
                f"out_neg={entry['val_mrr_out_neg_pool']:.4f} (sel={sel_metric_name}:{sel_comb:.4f}){ema_str} | "
                f"scale={sc['scale']:.1f}/{sc['max_scale']:.0f} | "
                f"dreams_L{top_l}_rel={movement[f'dreams_layer_{top_l}']['rel_l2']:.4f} "
                f"ad_unk={movement['probe_adduct_unknown_l2']:.4f} | "
                f"step={prof_ep['step_ms']:.1f}ms ({prof_ep['steps_per_s']:.2f}/s) "
                f"vram={prof_ep['peak_vram_gb']:.2f}GB rss={prof_ep['host_rss_gb']:.2f}GB"
            )
            if sc["scale_ceiling_frac"] >= 0.95:
                log(
                    f"WARNING [epoch {epoch + 1}]: scale={sc['scale']:.2f} is at "
                    f"{sc['scale_ceiling_frac'] * 100:.1f}% of max_scale={sc['max_scale']:.1f}!"
                )
            _write_jsonl({"event": "epoch", **entry})

            cand_raw_ep = (epoch + 1) if (best_epoch == 0 or sel_comb > best_mrr) else best_epoch
            hg_raw = evaluate_flare_health_gate(
                model,
                movement,
                cand_raw_ep,
                epoch + 1,
                cfg,
                active_rows=data.active_conditioning_rows,
                cond_init_weights=tracker.cond_init_weights,
                rare_rows=data.informational_rare_conditioning_rows,
            )
            model.save(out_dir / "last.pt", asdict(cfg), {"epoch": epoch + 1, "step": step, "val": val, "scalars": sc, "movement": movement, "health_gate": hg_raw})
            _write_checkpoint_record(
                out_dir / "last.pt", epoch=epoch + 1, step=step, val=val, scalars=sc, movement=movement,
                health_gate=hg_raw, is_ema=False, strip_stereo=cfg.strip_stereo,
                use_simulated_inst_token=bool(preserve_inst_ids),
                val_select_metric=sel_metric_name,
            )
            if best_epoch == 0 or sel_comb > best_mrr:
                best_mrr = sel_comb
                best_epoch = epoch + 1
                hg_best = evaluate_flare_health_gate(
                    model,
                    movement,
                    best_epoch,
                    epoch + 1,
                    cfg,
                    active_rows=data.active_conditioning_rows,
                    cond_init_weights=tracker.cond_init_weights,
                    rare_rows=data.informational_rare_conditioning_rows,
                )
                best_hg = hg_best
                model.save(out_dir / "best.pt", asdict(cfg), {"epoch": epoch + 1, "step": step, "val": val, "scalars": sc, "movement": movement, "health_gate": hg_best})
                _write_checkpoint_record(
                    out_dir / "best.pt", epoch=epoch + 1, step=step, val=val, scalars=sc, movement=movement,
                    health_gate=hg_best, is_ema=False, strip_stereo=cfg.strip_stereo,
                    use_simulated_inst_token=bool(preserve_inst_ids),
                    val_select_metric=sel_metric_name,
                )
            if ema is not None:
                with ema.apply_to(model):
                    mv_ema = tracker.measure(model)
                    ema_sel, ema_sel_name = _select_flare_val_mrr(val_ema, cfg, has_exact_sampler=has_ex)
                    cand_ema_ep = (epoch + 1) if (best_ema_epoch == 0 or ema_sel > best_ema_mrr) else best_ema_epoch
                    hg_ema = evaluate_flare_health_gate(
                        model,
                        mv_ema,
                        cand_ema_ep,
                        epoch + 1,
                        cfg,
                        active_rows=data.active_conditioning_rows,
                        cond_init_weights=tracker.cond_init_weights,
                        rare_rows=data.informational_rare_conditioning_rows,
                    )
                ema.save(out_dir / "ema.pt", model, asdict(cfg), {"epoch": epoch + 1, "step": step, "val": val_ema, "scalars": val_ema["scalars"], "movement": mv_ema, "health_gate": hg_ema})
                _write_checkpoint_record(
                    out_dir / "ema.pt", epoch=epoch + 1, step=step, val=val_ema, scalars=val_ema["scalars"], movement=mv_ema,
                    health_gate=hg_ema, is_ema=True, strip_stereo=cfg.strip_stereo,
                    use_simulated_inst_token=bool(preserve_inst_ids),
                    val_select_metric=ema_sel_name,
                )
                if best_ema_epoch == 0 or ema_sel > best_ema_mrr:
                    best_ema_mrr = ema_sel
                    best_ema_epoch = epoch + 1
                    best_ema_hg = hg_ema
                    ema.save(out_dir / "best_ema.pt", model, asdict(cfg), {"epoch": epoch + 1, "step": step, "val": val_ema, "scalars": val_ema["scalars"], "movement": mv_ema, "health_gate": hg_ema})
                    _write_checkpoint_record(
                        out_dir / "best_ema.pt", epoch=epoch + 1, step=step, val=val_ema, scalars=val_ema["scalars"], movement=mv_ema,
                        health_gate=hg_ema, is_ema=True, strip_stereo=cfg.strip_stereo,
                        use_simulated_inst_token=bool(preserve_inst_ids),
                        val_select_metric=ema_sel_name,
                    )

            last_completed_epoch = epoch + 1
            record["best"] = {"epoch": best_epoch, "rest_mrr25_combined": best_mrr, "select_metric": sel_metric_name}
            record["best_health_gate"] = best_hg
            if ema is not None:
                record["best_ema"] = {"epoch": best_ema_epoch, "rest_mrr25_combined": best_ema_mrr, "select_metric": ema_sel_name}
                record["best_ema_health_gate"] = best_ema_hg
                record["last_health_gate"] = hg_ema
                promoted_hg = dict(best_ema_hg or hg_ema)
            else:
                record["last_health_gate"] = hg_raw
                promoted_hg = dict(best_hg or hg_raw)
            promoted_hg["enforced"] = int(last_completed_epoch) >= int(cfg.min_epochs_for_health_gate)
            promoted_hg["completed_epochs"] = int(last_completed_epoch)
            record["health_gate"] = promoted_hg
            record["health_gate_passed"] = bool(promoted_hg["health_gate_passed"])
            record["health_gate_failures"] = list(promoted_hg.get("health_gate_failures") or [])
            record["health_gate_terminal_failure"] = False
            record["elapsed_s"] = round(time.monotonic() - t_run0, 1)

            # Item #5: Fast-fail Epoch-1 sanity probe (catches NaN/clamped scalars/frozen weights after 1 epoch!)
            if epoch == 0:
                ep1_sanity = evaluate_flare_epoch1_sanity(
                    model, movement, cfg, backbones_unfrozen=backbones_unfrozen
                )
                record["epoch1_sanity"] = ep1_sanity
                _write_jsonl({"event": "epoch1_sanity", **ep1_sanity})
                log(
                    f"EPOCH 1 SANITY PROBE (enforced={ep1_sanity['enforced']}): "
                    f"passed={ep1_sanity['passed']} failures={ep1_sanity['failures']}"
                )
                if cfg.strict_health_gate and (ep1_sanity["fatal_nonfinite"] or (ep1_sanity["enforced"] and not ep1_sanity["passed"])):
                    record["health_gate_passed"] = False
                    record["health_gate_failures"] = [f"epoch1_sanity:{f}" for f in ep1_sanity["failures"]]
                    record["health_gate_terminal_failure"] = True
                    for stem in ("best", "best_ema"):
                        pt_p = out_dir / f"{stem}.pt"
                        if pt_p.is_file():
                            os.replace(pt_p, out_dir / f"{stem}.FAILED_HEALTH_GATE.pt")
                    _atomic_write_text(out_dir / f"{cfg.run_name}.json", json.dumps(_json_safe(record), indent=2, default=str) + "\n")
                    raise HealthGateError(
                        f"FLARE v3.1 epoch-1 fast-fail health gate FAILED: {ep1_sanity['failures']}"
                    )

            _atomic_write_text(out_dir / f"{cfg.run_name}.json", json.dumps(_json_safe(record), indent=2, default=str) + "\n")
            _save_resume_state(
                out_dir / "resume_state.pt",
                epoch=last_completed_epoch, step=step,
                best_mrr=best_mrr, best_epoch=best_epoch,
                best_ema_mrr=best_ema_mrr, best_ema_epoch=best_ema_epoch,
                model=model, opt=opt, ema=ema, rng=rng, rng_sim=rng_sim, record=record,
                cond_init_weights=tracker.cond_init_weights,
            )
            if cfg.max_wall_seconds > 0 and (time.monotonic() - t_run0) >= cfg.max_wall_seconds:
                stopped_early_wall = True
                break
    finally:
        featurizer.close()

    final_hg = record.get("health_gate") or {}
    record["health_gate_passed"] = bool(final_hg.get("health_gate_passed", False))
    record["health_gate_failures"] = list(final_hg.get("health_gate_failures") or [])
    record["stopped_early_wall"] = stopped_early_wall
    record["elapsed_s"] = round(time.monotonic() - t_run0, 1)
    if final_hg.get("enforced") and not final_hg.get("health_gate_passed", False):
        log(f"HEALTH GATE FAILED (epoch {last_completed_epoch}): {final_hg.get('health_gate_failures')} | {final_hg}")
        record["health_gate_terminal_failure"] = True
        if cfg.strict_health_gate:
            for stem in ("best", "best_ema"):
                pt_p = out_dir / f"{stem}.pt"
                if pt_p.is_file():
                    os.replace(pt_p, out_dir / f"{stem}.FAILED_HEALTH_GATE.pt")
        _atomic_write_text(out_dir / f"{cfg.run_name}.json", json.dumps(_json_safe(record), indent=2, default=str) + "\n")
        if cfg.strict_health_gate:
            raise HealthGateError(
                f"FLARE v3.1 health gate FAILED (epoch {last_completed_epoch}): {final_hg.get('health_gate_failures')}"
            )
    else:
        record["health_gate_terminal_failure"] = False
        log(f"HEALTH GATE STATUS (epoch {last_completed_epoch}, enforced={final_hg.get('enforced')}): passed={final_hg.get('health_gate_passed')} failures={final_hg.get('health_gate_failures')}")
        _atomic_write_text(out_dir / f"{cfg.run_name}.json", json.dumps(_json_safe(record), indent=2, default=str) + "\n")
    return record


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="FLARE v3 Trainer")
    ap.add_argument("--run-name", default="flare_v3")
    ap.add_argument("--ranker-init", default=DEFAULT_RANKER_INIT)
    ap.add_argument("--glacier-init", default=DEFAULT_GLACIER_INIT)
    ap.add_argument("--glacier-source", default="inten_root_module")
    ap.add_argument("--library", required=True)
    ap.add_argument("--pool-a", default="")
    ap.add_argument("--library-keys", default="")
    ap.add_argument("--banned-keys", required=True)
    ap.add_argument("--sim-exclude-keys", default="")
    ap.add_argument("--simulated-manifests", default="")
    ap.add_argument("--simulated-molecules", default="")
    ap.add_argument("--verify-sim-simulable", type=int, default=0)
    ap.add_argument("--library-adduct-weights", default="balanced_target")
    ap.add_argument("--simulated-adduct-weights", default="")
    ap.add_argument("--exact-formula-negatives", default="")
    ap.add_argument("--train-molecule-formulas", default="")
    ap.add_argument("--val-exact-formula-panel", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--attention-mask-mode", default="key", choices=("legacy_query", "key"))
    ap.add_argument("--use-instrument-token", type=int, default=1)
    ap.add_argument("--use-simulated-inst-token", type=int, default=1)
    ap.add_argument("--strip-stereo", type=int, default=1)
    ap.add_argument("--d-int", type=int, default=256)
    ap.add_argument("--proj-kind", default="res_ln", choices=("linear", "res_ln"))
    ap.add_argument("--proj-dropout", type=float, default=0.05)
    ap.add_argument("--condition-molecule", type=int, default=1)
    ap.add_argument("--mol-cond-dim", type=int, default=128)
    ap.add_argument("--max-scale", type=float, default=400.0)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--simulated-cap", type=float, default=0.6666667)
    ap.add_argument("--condition-dropout", type=float, default=0.10)
    ap.add_argument("--energy-dropout", type=float, default=0.50)
    ap.add_argument("--hard-negatives", type=int, default=1)
    ap.add_argument("--k-negatives", type=int, default=16)
    ap.add_argument("--max-neg-per-batch", type=int, default=2048)
    ap.add_argument("--neg-encode-chunk", type=int, default=512)
    ap.add_argument("--checkpoint-neg-graphs", type=int, default=1)
    ap.add_argument("--curriculum-final-share", type=float, default=1.0)
    ap.add_argument("--curriculum-lr-restart", type=float, default=0.35)
    ap.add_argument("--curriculum-warmup-steps", type=int, default=150)
    ap.add_argument("--hard-isomer-weight", type=float, default=0.30)
    ap.add_argument("--mask-mismatched-conditions", type=int, default=1)
    ap.add_argument("--min-same-cond-negs", type=int, default=1)
    ap.add_argument("--min-epochs-for-health-gate", type=int, default=5)
    ap.add_argument("--strict-health-gate", type=int, default=1)
    ap.add_argument("--unfreeze-top-layers", type=int, default=4)
    ap.add_argument("--train-dreams-front-end", type=int, default=0)
    ap.add_argument("--lr-dreams-top", type=float, default=8e-5)
    ap.add_argument("--dreams-layer-decay", type=float, default=0.75)
    ap.add_argument("--lr-cond-tokens", type=float, default=3e-4)
    ap.add_argument("--lr-fourier-ext", type=float, default=8e-5)
    ap.add_argument("--lr-graphormer", type=float, default=8e-5)
    ap.add_argument("--lr-mol-cond", type=float, default=4e-4)
    ap.add_argument("--lr-heads", type=float, default=6e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--aux-maxsim-weight", type=float, default=0.20)
    ap.add_argument("--head-warmup-steps", type=int, default=250)
    ap.add_argument("--backbone-warmup-steps", type=int, default=300)
    ap.add_argument("--n-val-molecules", type=int, default=3000)
    ap.add_argument("--val-eval-rest-cap", type=int, default=1000)
    ap.add_argument("--val-eval-syn-cap", type=int, default=200)
    ap.add_argument("--val-max-spectra-per-mol", type=int, default=12)
    ap.add_argument("--val-adduct-weights", default="multi_adduct")
    ap.add_argument("--val-in-neg-pool-frac", type=float, default=0.5, help="Fraction of internal val mols left in exact-formula neg pool as honest hidden-test proxy (0.0 = legacy)")
    ap.add_argument("--val-select-metric", default="in_neg_pool", choices=("in_neg_pool", "all"))
    ap.add_argument("--workers", type=int, default=0, help="0 = auto: min(max(os.cpu_count() or 8, 4), 12)")
    ap.add_argument("--worker-cache-size", type=int, default=80000)
    ap.add_argument("--prefetch-depth", type=int, default=16)
    ap.add_argument("--compile-dreams", type=int, default=1)
    ap.add_argument("--compile-graphormer", type=int, default=0)
    ap.add_argument("--n-train-molecules", type=int, default=None)
    ap.add_argument("--n-simulated-molecules", type=int, default=None)
    ap.add_argument("--max-steps-per-epoch", type=int, default=None)
    ap.add_argument("--max-wall-seconds", type=float, default=0.0)
    ap.add_argument("--resume", default="")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--profile-sync", type=int, default=0)
    ap.add_argument("--tiny-model-test", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    a = parse_args(argv)
    cfg = TrainConfig(
        run_name=a.run_name,
        ranker_init=a.ranker_init,
        glacier_init=a.glacier_init,
        glacier_source=a.glacier_source,
        library=a.library,
        pool_a=a.pool_a,
        library_keys=a.library_keys,
        banned_keys=a.banned_keys,
        sim_exclude_keys=a.sim_exclude_keys,
        simulated_manifests=a.simulated_manifests,
        simulated_molecules=a.simulated_molecules,
        verify_sim_simulable=bool(a.verify_sim_simulable),
        library_adduct_weights=a.library_adduct_weights,
        simulated_adduct_weights=a.simulated_adduct_weights,
        exact_formula_negatives=a.exact_formula_negatives,
        train_molecule_formulas=a.train_molecule_formulas,
        val_exact_formula_panel=a.val_exact_formula_panel,
        out_dir=a.out_dir,
        attention_mask_mode=a.attention_mask_mode,
        use_instrument_token=bool(a.use_instrument_token),
        use_simulated_inst_token=bool(a.use_simulated_inst_token),
        strip_stereo=bool(a.strip_stereo),
        d_int=a.d_int,
        proj_kind=a.proj_kind,
        proj_dropout=a.proj_dropout,
        condition_molecule=bool(a.condition_molecule),
        mol_cond_dim=a.mol_cond_dim,
        max_scale=a.max_scale,
        epochs=a.epochs,
        batch_size=a.batch_size,
        grad_accum=a.grad_accum,
        simulated_cap=a.simulated_cap,
        condition_dropout=a.condition_dropout,
        energy_dropout=a.energy_dropout,
        hard_negatives=bool(a.hard_negatives),
        k_negatives=a.k_negatives,
        max_neg_per_batch=a.max_neg_per_batch,
        neg_encode_chunk=a.neg_encode_chunk,
        checkpoint_neg_graphs=bool(a.checkpoint_neg_graphs),
        curriculum_final_share=a.curriculum_final_share,
        curriculum_lr_restart=a.curriculum_lr_restart,
        curriculum_warmup_steps=a.curriculum_warmup_steps,
        hard_isomer_weight=a.hard_isomer_weight,
        mask_mismatched_conditions=bool(a.mask_mismatched_conditions),
        min_same_cond_negs=a.min_same_cond_negs,
        min_epochs_for_health_gate=a.min_epochs_for_health_gate,
        strict_health_gate=bool(a.strict_health_gate),
        unfreeze_top_layers=a.unfreeze_top_layers,
        train_dreams_front_end=bool(a.train_dreams_front_end),
        lr_dreams_top=a.lr_dreams_top,
        dreams_layer_decay=a.dreams_layer_decay,
        lr_cond_tokens=a.lr_cond_tokens,
        lr_fourier_ext=a.lr_fourier_ext,
        lr_graphormer=a.lr_graphormer,
        lr_mol_cond=a.lr_mol_cond,
        lr_heads=a.lr_heads,
        weight_decay=a.weight_decay,
        ema_decay=a.ema_decay,
        aux_maxsim_weight=a.aux_maxsim_weight,
        head_warmup_steps=a.head_warmup_steps,
        backbone_warmup_steps=a.backbone_warmup_steps,
        n_val_molecules=a.n_val_molecules,
        val_eval_rest_cap=a.val_eval_rest_cap,
        val_eval_syn_cap=a.val_eval_syn_cap,
        val_max_spectra_per_mol=a.val_max_spectra_per_mol,
        val_adduct_weights=a.val_adduct_weights,
        val_in_neg_pool_frac=a.val_in_neg_pool_frac,
        val_select_metric=a.val_select_metric,
        workers=a.workers,
        worker_cache_size=a.worker_cache_size,
        prefetch_depth=a.prefetch_depth,
        compile_dreams=bool(a.compile_dreams),
        compile_graphormer=bool(a.compile_graphormer),
        n_train_molecules=a.n_train_molecules,
        n_simulated_molecules=a.n_simulated_molecules,
        max_steps_per_epoch=a.max_steps_per_epoch,
        max_wall_seconds=a.max_wall_seconds,
        resume=a.resume,
        device=a.device,
        seed=a.seed,
        log_every=a.log_every,
        profile_sync=bool(a.profile_sync),
        tiny_model_test=bool(a.tiny_model_test),
    )
    train(cfg)


if __name__ == "__main__":
    main()
