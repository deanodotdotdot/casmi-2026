"""Track v3 Dev-Fold (0-4) Ablation, Combiner v3 OOF CV Fitting, Top-3 Sealing, and Shortlist Recall Check.

STRICT DEV FOLDS 0-4 ONLY — ZERO CASMI DATA READS, ZERO LEAKAGE:
  - Hard CASMI lock (`assert_no_casmi`) refuses any dataset containing `"casmi"` or outside `DEV_DATASETS`.
  - Excludes `fold == 'external_check'` from ALL fitting, scaling, variance locking, and model selection.
  - Verifies exact 100% row alignment across all 396,292 rows (`SETRANK_DEV_CACHE`, Wave A-D caches,
    Forensic S4 caches, and 1+ incremental v3 score directories such as `run1_models1_5` + `run2_flareB`).
  - Reproduces Wave D Primary (`0.476`) and Wave D + S4 on dev folds 0-4 as exact baselines.
  - Runs systematic molecule-by-molecule paired ablations (10,000-rep paired bootstrap 95% CIs across
    `np_folds_0_4`, `enveda_0_4`, `timsbench`, `public_np_0_4`, `np_annotated_0_4`, `np_pubchem_only_0_4`,
    `np_non_mh_0_4`, `np_na_k_0_4`, `gnps_stress_0_4`):
      1. Ranker ablations (`ens4` vs `r3_AB` vs `r3_AB_v2_AB` vs `r3_AB_ens4`; `calibrated_mean` vs `zscore_mean`; `fe` vs `ma`).
      2. GLACIER ablations (`GLACIER v2` vs every `(pos_ckpt, neg_ckpt)` v3 pair + mixed v3/v2, `ae` vs `mh`, `inh` vs `35ev`, exact ICEBERG backfill).
      3. FLARE ablations (`FLARE v1+v2` vs `v3A`, `v3A+v3B`, `v3A+v3B+v2`; `fe` vs `ma`; `combined` vs `maxsim`).
      4. Forensic S4 toggle (`with_s4` vs `without_s4`).
      5. Combining (MANDATORY: `weight >= 0`, exact `0%` spectral-to-prior variance shrinkage, frozen `0.425` priors,
         NP-balanced 5-fold OOF CV): `zero_refit_vp` vs `linear_vp` vs `context_vp` (strict dev promotion gate).
  - `--lock-top3`: locks the 3 strongest distinct arrangements, writes validated `combiner_v3_<id>.json`
    (`spectral_combiner_v2/v1` format), and seals SHA-256-verified `dev_locked_v3.json`.
  - `--check-shortlist-recall`: fast local dev-only (`enveda_natural_products` + `timsbench_plant_standards`, 188 mols)
    `K=100` pre-shortlist recall check comparing `Ranker v3` vs `ens4` (with & without S4 `npflag+npobt`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from clean.adducts import norm_adduct  # noqa: E402
from pipeline.evaluation import catalog  # noqa: E402
from pipeline.flare.scorer import blend_shortlist_cosines  # noqa: E402
from pipeline.isomer_rank import (  # noqa: E402
    annotation_kind,
    combiner,
    contrastive,
    cosine_cache,
    score,
    scorers,
    shortlist,
    simulated,
    spectral_combiner_v2 as scv2,
    stage,
    structure_prior,
)
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR  # noqa: E402
from pipeline.isomer_rank.featurise import INSTRUMENT_OVERRIDE_SLUGS, VALID_INSTRUMENT_OVERRIDES  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.v3_eval.scripts import infer_v3_bundle as IV3  # noqa: E402

DEV_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
NP_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
)
SHORTLIST_RECALL_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
)
NA_K_ADDUCTS: frozenset[str] = frozenset({"[M+Na]+", "[M+K]+"})
WATER_LOSS_ADDUCTS: frozenset[str] = frozenset({"[M-H2O+H]+", "[M-2H2O+H]+", "[M-H2O-H]-"})
FORMATE_CL_ADDUCTS: frozenset[str] = frozenset({"[M+CH2O2-H]-", "[M+Cl]-"})
PRESET_SHORT_TO_NAME: dict[str, str] = {"legacy": "legacy", "fe": "formate_equal", "ma": "multi_adduct"}

DEFAULT_SET = "ranker-mean-of-three-sim67timstof-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"
ENS4_SET = "ranker-mean-of-four-ens4-ab-ema-glacier-fragments-water-substructure-npshare-before-obtainable"

# Read-only verified dev caches
SETRANK_DEV_CACHE = Path("/home/dean/mass-spec-exp-setrank-structure/build/setrank/dev_cache")
DEV_CANDS = Path("/home/dean/mass-spec-exp-flare-maxsim/build/flare/colab/dev_infer_bundle/dev_unseen_candidates.parquet")
DEV_SPECTRA = Path("/home/dean/mass-spec-exp-flare-maxsim/build/flare/colab/dev_infer_bundle/dev_unseen_spectra.parquet")
FLARE_V1_DEV_SCORES = Path("/home/dean/mass-spec-exp-flare-maxsim/build/flare/dev_unseen_flare_scores.parquet")
FLARE_V2_EMA_DEV_SCORES = Path("/home/dean/mass-spec-exp-flare-v2/build/flare_v2/dev_scores/flare_v2_main/dev_unseen_flare_v2_ema.parquet")
ICEBERG_INTEN_DEV_SCORES = Path("/home/dean/mass-spec-exp-iceberg-timstof/build/iceberg_timstof/dev_scores/iceberg_timstof_v1/dev_unseen_iceberg_contr_best.parquet")
GLACIER_V2_DEV_SCORES = Path("/home/dean/mass-spec-exp-spectral-combiner-v2/build/combiner_v2/glacier_v2_dev_scores.parquet")
FORENSIC_0CU_DIR = Path("/home/dean/mass-spec-exp-forensic-0cu/build/forensic_0cu")
COMBINER_V2_JSON = ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json"

# Installed production checkpoints (read-only main build/)
CKPT_RANKER_A_EMA = INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_A_best_ema.pt"
CKPT_RANKER_B_EMA = INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_B_best_ema.pt"
CKPT_RANKER_SIM67 = INPUTS / "isomer_rank" / "ranker" / "sim67.pt"
CKPT_RANKER_FINAL30B = INPUTS / "isomer_rank" / "ranker" / "final30B.pt"
CKPT_GLACIER_V2_POS = INPUTS / "glacier" / "s3_arm3_v2.pt"
CKPT_GLACIER_V2_NEG = INPUTS / "glacier" / "s3_neg_v2.pt"
CKPT_FLARE_V1 = INPUTS / "flare" / "flare_v1_last.pt"
CKPT_FLARE_V2_EMA = INPUTS / "flare" / "flare_v2_ema.pt"
CKPT_ICEBERG_INTEN = INPUTS / "iceberg" / "iceberg_timstof_inten_best.pt"

EVAL_RUNS = INPUTS / "evaluation_runs"
OBTAINABLE_PATH = INPUTS / "isomer_rank" / "coconut_obtainable.parquet"
E180_KEYS_PATH = FORENSIC_0CU_DIR / "e180_only_keys.npy"
COSINE_DIRS_DEV = {
    "sim67": INPUTS / "evaluation_cosines" / "sim67",
    "final30B": Path("/home/dean/mass-spec-read-water-final30b/build/water_final30b_reading/cosines/final30B"),
    "v2v2_A": Path("/home/dean/mass-spec-exp-ranker-v2-v2/build/ranker_v2_v2/cosines/v2v2_A_best_ema"),
    "v2v2_B": Path("/home/dean/mass-spec-exp-ranker-v2-v2/build/ranker_v2_v2/cosines/v2v2_B_best_ema"),
}

ICEBERG_LOCKED_SETTINGS: dict[str, Any] = {
    "iceberg_instrument": "timsTOF",
    "iceberg_metric": "hybrid",
    "iceberg_entropy_weight": 0.5,
    "iceberg_energy_match": True,
    "iceberg_null_energy": "merge204060",
    "iceberg_max_nodes": 100,
}

FLARE_V1_LOCKED_W = 0.50
FLARE_V1_LOCKED_SCALE = 1.7380
FLARE_V1_LOCKED_RENORM = 1.1110

V3_OUT_DEFAULT = OUT / "v3_eval"
V3_RESULTS_DEFAULT = ROOT / "pipeline" / "results" / "v3_eval"
CUT = 25
BOOT = 10000


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def assert_no_casmi(datasets: list[str] | tuple[str, ...] | set[str]) -> None:
    """Hard CASMI lock: refuse any dataset containing 'casmi' or outside `DEV_DATASETS`."""
    bad = sorted({str(d) for d in datasets if "casmi" in str(d).lower() or str(d) not in DEV_DATASETS})
    if bad:
        raise RuntimeError(f"STRICT CASMI LOCK: fit_eval_v3_dev refuses non-dev/CASMI dataset(s): {bad}")


# ---------------------------------------------------------------------------------------------------
# Core Pure-NumPy Mathematical Helpers (unit-tested directly in test_v3_eval.py)
# ---------------------------------------------------------------------------------------------------

def combine_ranker_parts(
    parts: list[np.ndarray],
    mol_arr: np.ndarray,
    mode: str = "zscore_mean",
    *,
    stds: list[float] | None = None,
    valid_mol_mask: np.ndarray | None = None,
    n_molecules: int | None = None,
) -> tuple[np.ndarray, list[float]]:
    """Combine per-checkpoint ranker cosine arrays under `mean`, `zscore_mean`, or `calibrated_mean`.

    - `mean`: unweighted arithmetic mean (exact `scorers.combine_checkpoint_cosines(..., mode="mean")`).
    - `zscore_mean`: exact `scorers.combine_checkpoint_cosines(parts, mol_arr, mode="zscore_mean")`.
    - `calibrated_mean`: exact `scorers.checkpoint_mean` variance-calibrated mean:
      `ref_std = median(stds); scales = [ref_std / s for s in stds]; mean(part * scale)`.
      When `stds` is None, computes within-molecule sample stds strictly on `valid_mol_mask`!
    Returns `(combined_cos, scales_used)`.
    """
    if not parts:
        raise ValueError("combine_ranker_parts requires at least one part")
    arrs = [np.asarray(p, dtype=np.float64) for p in parts]
    if len(arrs) == 1:
        return arrs[0].copy(), [1.0]
    if mode == "mean":
        return scorers.combine_checkpoint_cosines(arrs, mol_arr, mode="mean"), [1.0] * len(arrs)
    if mode == "zscore_mean":
        return scorers.combine_checkpoint_cosines(arrs, mol_arr, mode="zscore_mean"), [1.0] * len(arrs)
    if mode == "calibrated_mean":
        n_mol = int(n_molecules) if n_molecules is not None else (int(np.max(mol_arr)) + 1 if len(mol_arr) else 0)
        if stds is None:
            est_stds = [
                scv2.mean_within_mol_std(a, mol_arr, n_mol, valid_mol_mask=valid_mol_mask)
                for a in arrs
            ]
        else:
            if len(stds) != len(arrs):
                raise ValueError(f"stds len {len(stds)} != parts len {len(arrs)}")
            est_stds = [float(s) for s in stds]
        clean_stds = [s if (np.isfinite(s) and s > 1e-6) else 1.0 for s in est_stds]
        ref_std = float(np.median(clean_stds))
        scales = [float(ref_std / s) for s in clean_stds]
        scaled = [a * sc for a, sc in zip(arrs, scales)]
        return np.mean(np.stack(scaled, axis=0), axis=0), scales
    raise ValueError(f"Unsupported ranker combine mode {mode!r}; choose from ('mean', 'zscore_mean', 'calibrated_mean')")


def combine_flare_parts(
    parts: list[np.ndarray],
    mol_arr: np.ndarray,
    n_molecules: int,
    *,
    valid_mol_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, list[float]]:
    """Variance-calibrated NaN-safe mean across 2+ FLARE checkpoints (fits scales strictly on `valid_mol_mask`)."""
    if not parts:
        raise ValueError("combine_flare_parts requires at least one array")
    arrs = [np.asarray(p, dtype=np.float64) for p in parts]
    if len(arrs) == 1:
        return arrs[0].copy(), [1.0]
    stds = [scv2.mean_within_mol_std(a, mol_arr, n_molecules, valid_mol_mask=valid_mol_mask) for a in arrs]
    clean_stds = [s if (np.isfinite(s) and s > 1e-6) else 1.0 for s in stds]
    ref_std = float(np.median(clean_stds))
    scales = [float(ref_std / s) for s in clean_stds]
    num = np.zeros_like(arrs[0], dtype=np.float64)
    den = np.zeros_like(arrs[0], dtype=np.float64)
    for a, sc in zip(arrs, scales):
        fin = np.isfinite(a)
        num = np.where(fin, num + a * sc, num)
        den = np.where(fin, den + 1.0, den)
    out = np.where(den > 0.0, num / np.maximum(den, 1.0), np.nan)
    return out, scales


def compute_iceberg_backfill_scale(
    glacier_short: np.ndarray,
    iceberg_short: np.ndarray | None,
    mol_short: np.ndarray,
    n_molecules: int,
    train_mol_mask: np.ndarray,
) -> float:
    """Compute ICEBERG->GLACIER backfill scale strictly on `train_mol_mask`."""
    if iceberg_short is None:
        return 1.0
    g_s = scv2.mean_within_mol_std(glacier_short, mol_short, n_molecules, valid_mol_mask=train_mol_mask)
    i_s = scv2.mean_within_mol_std(iceberg_short, mol_short, n_molecules, valid_mol_mask=train_mol_mask)
    return float(g_s / max(i_s, 1e-8)) if (np.isfinite(g_s) and np.isfinite(i_s) and g_s > 0.0) else 1.0


def fit_zero_refit_combiner_v3(
    mol_short: np.ndarray,
    n_molecules: int,
    channels: list[str],
    channel_values: Mapping[str, np.ndarray],
    target_spectral_short: np.ndarray,
    regimes: list[str],
    train_mol_mask: np.ndarray,
    *,
    frozen_weights: Mapping[str, float],
    iceberg_backfill_into_glacier: bool = True,
    iceberg_backfill_scale: float = 1.0,
    flare_mode: str = "combined",
    flare_v1_adduct_weights: str | None = None,
    flare_v2_adduct_weights: str | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a zero-refit, exact 0%-variance-shrinkage `spectral_combiner_v2/v1` config using frozen non-negative weights.

    Strictly fits ONLY `channel_scales`, `channel_corr`, and `global_renorm` on `train_mol_mask` so
    `mean_within_mol_std(new_spectral) == mean_within_mol_std(target_spectral_short)` to `< 1e-9`!
    """
    m = np.asarray(mol_short, dtype=np.int64)
    tr_mask = np.asarray(train_mol_mask, dtype=bool)
    base_sp = np.asarray(target_spectral_short, dtype=np.float64)
    ch_list = [str(c) for c in channels]

    # Map & validate non-negative frozen weights
    raw_w: dict[str, float] = {}
    for ch in ch_list:
        wv = float(frozen_weights.get(ch, 0.0))
        if not np.isfinite(wv) or wv < 0.0:
            raise ValueError(f"Zero-refit frozen weight for {ch!r} must be finite and >= 0, got {wv}")
        raw_w[ch] = wv
    # If only one FLARE slot is active and Wave D's weights split flare_v1 + flare_v2, combine them symmetrically
    if "flare_v1" in ch_list and "flare_v2" not in ch_list and "flare_v2" in frozen_weights:
        raw_w["flare_v1"] = float(frozen_weights.get("flare_v1", 0.0)) + float(frozen_weights.get("flare_v2", 0.0))
    elif "flare_v2" in ch_list and "flare_v1" not in ch_list and "flare_v1" in frozen_weights:
        raw_w["flare_v2"] = float(frozen_weights.get("flare_v1", 0.0)) + float(frozen_weights.get("flare_v2", 0.0))
    w_sum = sum(raw_w.values())
    if w_sum <= 0.0:
        raise ValueError(f"Zero-refit frozen weights sum to <= 0 for channels {ch_list}: {raw_w}")
    global_w = {ch: float(raw_w[ch] / w_sum) for ch in ch_list}

    ch_map = dict(channel_values)
    if iceberg_backfill_into_glacier and "glacier" in ch_map and ch_map["glacier"] is not None and ch_map.get("iceberg") is not None:
        ch_map["glacier"] = scv2.prepare_glacier_with_backfill(
            ch_map["glacier"], ch_map["iceberg"], backfill=True, backfill_scale=iceberg_backfill_scale,
        )

    scales, corr = scv2.compute_channel_stats(m, n_molecules, ch_list, ch_map, valid_mol_mask=tr_mask)
    target_std = scv2.mean_within_mol_std(base_sp, m, n_molecules, valid_mol_mask=tr_mask)
    if not np.isfinite(target_std) or target_std <= 1e-12:
        raise ValueError(f"target_spectral_std is non-finite or zero ({target_std}) on training molecules")

    k = len(ch_list)
    z_mat = np.zeros((len(m), k), dtype=np.float64)
    mol_has_mat = np.zeros((n_molecules, k), dtype=bool)
    for ci, ch in enumerate(ch_list):
        filled, mol_has = scv2.fill_channel_within_mol_min(ch_map[ch], m, n_molecules)
        z_mat[:, ci] = filled / float(scales[ch])
        mol_has_mat[:, ci] = mol_has

    raw_g, scored_g, _ = scv2._raw_combine_unscaled(
        ch_list, z_mat, mol_has_mat, m, regimes,
        {r: global_w for r in scv2.REGIMES},
        {r: 1.0 for r in scv2.REGIMES},
        corr,
    )
    emp_std = scv2.mean_within_mol_std(raw_g, m, n_molecules, valid_mol_mask=(tr_mask & scored_g))
    global_renorm = float(target_std / emp_std) if (np.isfinite(emp_std) and emp_std > 1e-12) else float(target_std)

    fl1_aw = flare_v1_adduct_weights if flare_v1_adduct_weights is not None else ("legacy" if "flare_v1" in ch_list else None)
    fl2_aw = flare_v2_adduct_weights if flare_v2_adduct_weights is not None else ("formate_equal" if "flare_v2" in ch_list else None)

    cfg = {
        "format_version": scv2.FORMAT_VERSION,
        "family": "linear_vp",
        "channels": ch_list,
        "channel_scales": scales,
        "channel_corr": corr.tolist(),
        "target_spectral_std": float(target_std),
        "global_weights": global_w,
        "global_renorm": float(global_renorm),
        "regime_weights": {r: dict(global_w) for r in scv2.REGIMES},
        "regime_renorm": {r: float(global_renorm) for r in scv2.REGIMES},
        "preserve_shortlist_mean": True,
        "iceberg_backfill_into_glacier": bool(iceberg_backfill_into_glacier),
        "iceberg_backfill_scale": float(iceberg_backfill_scale),
        "aprior_weight": 0.0,
        "flare_mode": str(flare_mode),
        "flare_v1_adduct_weights": fl1_aw,
        "flare_v2_adduct_weights": fl2_aw,
        "provenance": {"combiner_method": "zero_refit_vp", **dict(provenance or {})},
    }
    return scv2.validate_config(cfg)


def assert_combiner_invariants(
    cfg: Mapping[str, Any],
    mol_short: np.ndarray,
    n_molecules: int,
    channel_values: Mapping[str, np.ndarray],
    target_spectral_short: np.ndarray,
    mean_anchor_short: np.ndarray,
    regimes: list[str],
    train_mol_mask: np.ndarray,
    *,
    without_cosine: np.ndarray | None = None,
    tol_std_ratio: float = 1e-6,
) -> dict[str, float]:
    """Assert ALL mandatory ML/DL combiner gates: valid schema, weights >= 0, exact 0% variance lock."""
    clean = scv2.validate_config(cfg)
    for ch, wv in clean["global_weights"].items():
        if wv < 0.0:
            raise AssertionError(f"Negative global weight for {ch}: {wv}")
    for r, rmap in clean["regime_weights"].items():
        for ch, wv in rmap.items():
            if wv < 0.0:
                raise AssertionError(f"Negative regime weight for {r}/{ch}: {wv}")

    short_idx = np.arange(len(mol_short), dtype=np.int64)
    pred, _ = scv2.apply_combiner(
        clean, mol_short, short_idx, n_molecules, channel_values, mean_anchor_short, regimes,
        without_cosine=without_cosine,
    )
    eval_mask = np.asarray(train_mol_mask, dtype=bool)
    if without_cosine is not None:
        eval_mask = eval_mask & (~np.asarray(without_cosine, dtype=bool))
    std_target = scv2.mean_within_mol_std(target_spectral_short, mol_short, n_molecules, valid_mol_mask=eval_mask)
    std_new = scv2.mean_within_mol_std(pred, mol_short, n_molecules, valid_mol_mask=eval_mask)
    ratio = float(std_new / max(std_target, 1e-12))
    if abs(ratio - 1.0) > tol_std_ratio:
        raise AssertionError(
            f"Exact 0% variance-shrinkage lock violated: std_new={std_new:.8f}, "
            f"std_target={std_target:.8f}, ratio={ratio:.8f} (tol={tol_std_ratio})"
        )
    return {
        "std_target": round(float(std_target), 6),
        "std_new": round(float(std_new), 6),
        "std_ratio": round(ratio, 8),
        "shrinkage_pct": round(100.0 * (1.0 - ratio), 6),
    }


def run_oof_cv_combiner_v3(
    *,
    method: str,
    mol_short: np.ndarray,
    n_molecules: int,
    channels: list[str],
    channel_values: Mapping[str, np.ndarray],
    target_spectral_short: np.ndarray,
    mean_anchor_short: np.ndarray,
    frozen_prior_formula_short: np.ndarray,
    is_answer_short: np.ndarray,
    regimes: list[str],
    fold_strs: np.ndarray,
    mol_sample_weights: np.ndarray,
    without_cosine: np.ndarray | None = None,
    frozen_weights: Mapping[str, float] | None = None,
    iceberg_backfill: bool = True,
    flare_mode: str = "combined",
    flare_v1_adduct_weights: str | None = None,
    flare_v2_adduct_weights: str | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """Run strict 5-fold OOF CV on folds 0-4 (EXCLUDING `fold == 'external_check'`) + full 0-4 fit!

    `method` in `('zero_refit_vp', 'linear_vp', 'context_vp')`.
    Returns `(oof_new_spectral_short, full_dev04_cfg, health_stats)`.
    """
    if method not in ("zero_refit_vp", "linear_vp", "context_vp"):
        raise ValueError(f"Unknown combiner method {method!r}")
    f_arr = np.asarray(fold_strs, dtype=object)
    is_dev04 = np.isin(f_arr, ["0", "1", "2", "3", "4"])
    if not is_dev04.any():
        raise ValueError("No training molecules found in dev folds 0-4!")

    has_cos_mol = np.ones(n_molecules, dtype=bool) if without_cosine is None else (~np.asarray(without_cosine, dtype=bool))
    mw_clean = np.where(is_dev04 & has_cos_mol, np.asarray(mol_sample_weights, dtype=np.float64), 0.0)
    short_idx = np.arange(len(mol_short), dtype=np.int64)

    def _fit_one(tr_mask: np.ndarray, extra_prov: dict[str, Any] | None = None) -> dict[str, Any]:
        # Hard guard: external_check MUST NEVER enter tr_mask
        assert not np.any(tr_mask & (f_arr == "external_check")), "ZERO-LEAKAGE VIOLATION: external_check in train mask!"
        tr_eff = tr_mask & has_cos_mol
        bf_scale = (
            compute_iceberg_backfill_scale(
                channel_values["glacier"], channel_values.get("iceberg"), mol_short, n_molecules, tr_eff
            )
            if (iceberg_backfill and "glacier" in channel_values)
            else 1.0
        )
        if method == "zero_refit_vp":
            assert frozen_weights is not None
            return fit_zero_refit_combiner_v3(
                mol_short, n_molecules, channels, channel_values, target_spectral_short, regimes, tr_eff,
                frozen_weights=frozen_weights,
                iceberg_backfill_into_glacier=iceberg_backfill,
                iceberg_backfill_scale=bf_scale,
                flare_mode=flare_mode,
                flare_v1_adduct_weights=flare_v1_adduct_weights,
                flare_v2_adduct_weights=flare_v2_adduct_weights,
                provenance={**dict(provenance or {}), **dict(extra_prov or {})},
            )
        return scv2.fit_combiner_v2(
            mol_short, n_molecules, channels, channel_values, target_spectral_short,
            frozen_prior_formula_short, is_answer_short, regimes, tr_eff,
            family=method,
            mol_sample_weights=mw_clean,
            iceberg_backfill_into_glacier=iceberg_backfill,
            iceberg_backfill_scale=bf_scale,
            flare_mode=flare_mode,
            flare_v1_adduct_weights=flare_v1_adduct_weights,
            flare_v2_adduct_weights=flare_v2_adduct_weights,
            provenance={"combiner_method": method, **dict(provenance or {}), **dict(extra_prov or {})},
        )

    oof_new_sp = mean_anchor_short.copy()
    for fold_id in ("0", "1", "2", "3", "4"):
        val_m = f_arr == fold_id
        if not val_m.any():
            continue
        tr_m = is_dev04 & (~val_m)
        if not tr_m.any():
            continue
        f_cfg = _fit_one(tr_m)
        pred_sp, _ = scv2.apply_combiner(
            f_cfg, mol_short, short_idx, n_molecules, channel_values, mean_anchor_short, regimes,
            without_cosine=without_cosine,
        )
        val_rows = val_m[mol_short]
        oof_new_sp[val_rows] = pred_sp[val_rows]

    full_cfg = _fit_one(is_dev04, extra_prov={"fitted_folds": ["0", "1", "2", "3", "4"], "excluded_external_check": True})
    full_health = assert_combiner_invariants(
        full_cfg, mol_short, n_molecules, channel_values,
        target_spectral_short, mean_anchor_short, regimes, is_dev04,
        without_cosine=without_cosine,
    )
    full_sp, full_apply_stats = scv2.apply_combiner(
        full_cfg, mol_short, short_idx, n_molecules, channel_values, mean_anchor_short, regimes,
        without_cosine=without_cosine,
    )
    ext_rows = (~is_dev04)[mol_short]
    oof_new_sp[ext_rows] = full_sp[ext_rows]
    return oof_new_sp, full_cfg, {**full_apply_stats, **full_health}


# ---------------------------------------------------------------------------------------------------
# Paired Bootstrap & Dev Evaluation Slices
# ---------------------------------------------------------------------------------------------------

def paired_stats(
    a: np.ndarray, b: np.ndarray, pa_: np.ndarray, pb_: np.ndarray, rng: np.random.Generator, n_boot: int = BOOT
) -> dict[str, Any]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    x = b - a
    if len(x) == 0:
        return {"n": 0}
    if np.all(np.abs(x) <= 1e-15):
        ci = [0.0, 0.0]
    else:
        boot = rng.choice(x, (n_boot, len(x))).mean(axis=1)
        ci = [round(float(np.quantile(boot, 0.025)), 4), round(float(np.quantile(boot, 0.975)), 4)]
    return {
        "n": int(len(x)),
        "base": round(float(a.mean()), 4),
        "variant": round(float(b.mean()), 4),
        "diff": round(float(x.mean()), 4),
        "ci95": ci,
        "better": int((x > 1e-12).sum()),
        "worse": int((x < -1e-12).sum()),
        "top1_base": int((pa_ == 1).sum()),
        "top1_variant": int((pb_ == 1).sum()),
    }


def eval_mrr_fast(
    mol_arr: np.ndarray,
    n_mol: int,
    scores: np.ndarray,
    formula_rank: np.ndarray,
    is_ans: np.ndarray,
    lib_arr: np.ndarray | None = None,
    cutoff: float | np.ndarray = score.CUTOFF,
) -> tuple[np.ndarray, np.ndarray]:
    perm, _ = score.order(mol_arr, np.nan_to_num(scores, nan=-1e9), formula_rank, lib_arr, cutoff)
    pm = mol_arr[perm]
    starts = np.searchsorted(pm, np.arange(n_mol))
    ends = np.r_[starts[1:], len(perm)]
    place = np.full(n_mol, np.nan, dtype=np.float64)
    for mi in range(n_mol):
        a, b = int(starts[mi]), int(ends[mi])
        for k_idx, r in enumerate(perm[a : min(b, a + CUT)]):
            if is_ans[r]:
                place[mi] = float(k_idx + 1)
                break
    rr = np.where(np.isfinite(place) & (place <= CUT), 1.0 / np.where(np.isfinite(place), place, 1.0), 0.0)
    return place, rr


def summarize_dev_slices(
    meta: pd.DataFrame,
    rr_base: pd.Series,
    p_base: pd.Series,
    rr_var: pd.Series,
    p_var: pd.Series,
    rng: np.random.Generator,
) -> dict[str, Any]:
    is_dev04 = np.isin(meta["fold"].astype(str).to_numpy(), ["0", "1", "2", "3", "4"])
    is_np = meta["dataset"].isin(NP_DATASETS).to_numpy(bool)
    is_pub = meta["pubchem_only"].astype(bool).to_numpy(bool)
    slices: list[tuple[str, np.ndarray]] = [
        ("np_folds_0_4", is_np & is_dev04),
        ("enveda_0_4", (meta["dataset"].to_numpy() == "enveda_natural_products") & is_dev04),
        ("timsbench", (meta["dataset"].to_numpy() == "timsbench_plant_standards") & is_dev04),
        ("public_np_0_4", (meta["dataset"].to_numpy() == "public_natural_products") & is_dev04),
        ("np_annotated_0_4", is_np & is_dev04 & (~is_pub)),
        ("np_pubchem_only_0_4", is_np & is_dev04 & is_pub),
        ("np_non_mh_0_4", is_np & is_dev04 & meta["has_non_mh"].to_numpy(bool)),
        ("np_na_k_0_4", is_np & is_dev04 & meta["has_na_k"].to_numpy(bool)),
        ("gnps_stress_0_4", (meta["dataset"].to_numpy() == "gnps_timstof_stress") & is_dev04),
        ("dev_folds_0_4", is_dev04),
        ("dev_pubchem_only_0_4", is_dev04 & is_pub),
        ("np_pos_only_0_4", is_np & is_dev04 & (meta["polarity"].to_numpy() == "pos_only")),
        ("np_both_0_4", is_np & is_dev04 & (meta["polarity"].to_numpy() == "both")),
        ("np_neg_only_0_4", is_np & is_dev04 & (meta["polarity"].to_numpy() == "neg_only")),
        ("adduct_water_loss_0_4", is_dev04 & meta["has_water_loss"].to_numpy(bool)),
        ("adduct_formate_cl_0_4", is_dev04 & meta["has_formate_cl"].to_numpy(bool)),
    ]
    out: dict[str, Any] = {}
    for name, mask in slices:
        mids = meta.loc[mask, "molecule_id"].tolist()
        if not mids:
            continue
        out[name] = paired_stats(
            rr_base.reindex(mids).to_numpy(np.float64),
            rr_var.reindex(mids).to_numpy(np.float64),
            p_base.reindex(mids).to_numpy(np.float64),
            p_var.reindex(mids).to_numpy(np.float64),
            rng,
        )
    return out


# ---------------------------------------------------------------------------------------------------
# Top-3 Sealing (`dev_locked_v3.json`)
# ---------------------------------------------------------------------------------------------------

def _resolve_global_flare_strip_stereo(slot_pairs: list[tuple[bool, bool]]) -> bool | None:
    """Return global `flare_strip_stereo` bool reproducing every slot's `(eff_ss, ckpt_native_ss)`, or `None` if impossible.

    Production `pipeline/flare/scorer.py` computes `eff_ss = bool(model.strip_stereo) or bool(flare_strip_stereo)`:
      - `global=False` reproduces `slot_pairs` iff every slot runs its native `ckpt_strip_stereo` (enabling mixed
        legacy `FLARE v2` (`False`) + clean `FLARE v3.1` (`True`) natively in one 2-slot deployment!).
      - `global=True` reproduces `slot_pairs` iff every slot has `eff_ss=True`.
      - Otherwise (e.g. mixing two legacy checkpoints with `eff_ss=False` and `eff_ss=True`), impossible -> `None`.
    """
    if all(bool(eff) == bool(ckpt) for eff, ckpt in slot_pairs):
        return False
    if all(bool(eff) for eff, _ in slot_pairs):
        return True
    return None


def build_dev_locked_v3(
    arrangements_payload: list[dict[str, Any]],
    out_path: Path,
    *,
    verify_files_on_disk: bool = True,
) -> dict[str, Any]:
    """Seal 1..3 locked arrangements into a SHA-256-verified `dev_locked_v3.json` artifact."""
    if not (1 <= len(arrangements_payload) <= 3):
        raise ValueError(f"dev_locked_v3 requires 1..3 arrangements, got {len(arrangements_payload)}")
    locked_ckpts: dict[str, str] = {}

    def _register(cp_s: str | None, sha_s: str | None) -> None:
        if not cp_s:
            return
        cp = Path(str(cp_s)).resolve()
        sha = str(sha_s or "").strip().lower()
        if not sha and cp.is_file():
            sha = IV3.file_sha256(cp)
        locked_ckpts[str(cp)] = sha

    for arr in arrangements_payload:
        rk = arr.get("ranker") or {}
        rk_preset = rk.get("preset")
        rk_inst = rk.get("instrument_override")
        if rk_inst is not None and rk_inst not in VALID_INSTRUMENT_OVERRIDES:
            raise ValueError(f"Arrangement {arr.get('id')!r} ranker instrument_override invalid: {rk_inst!r}")
        rk_ckpts = rk.get("checkpoints") or ()
        if rk_ckpts:
            if rk_preset not in ("fe", "ma", "legacy"):
                raise ValueError(f"Arrangement {arr.get('id')!r} ranker preset must be 'fe'|'ma'|'legacy', got {rk_preset!r}")
            rk_cmode = rk.get("combine_mode")
            if rk_cmode not in IV3.VALID_RANKER_COMBINE_MODES:
                raise ValueError(
                    f"Arrangement {arr.get('id')!r} ranker combine_mode must be "
                    f"{'|'.join(repr(m) for m in IV3.VALID_RANKER_COMBINE_MODES)}, got {rk_cmode!r}"
                )
            for item in rk_ckpts:
                if item.get("preset") is not None and item.get("preset") != rk_preset:
                    raise ValueError(
                        f"Arrangement {arr.get('id')!r} mixes ranker presets: {item.get('tag')!r} has "
                        f"{item.get('preset')!r} != {rk_preset!r}"
                    )
                if "instrument_override" in item and item["instrument_override"] != rk_inst:
                    raise ValueError(
                        f"Arrangement {arr.get('id')!r} mixes ranker instrument_override: {item.get('tag')!r} has "
                        f"{item['instrument_override']!r} != {rk_inst!r}"
                    )
                _register(item.get("path"), item.get("sha256"))
        gl = arr.get("glacier") or {}
        if gl.get("pos_checkpoint"):
            if not isinstance(gl.get("pos_tag"), str) or not gl["pos_tag"].strip():
                raise ValueError(
                    f"Arrangement {arr.get('id')!r} glacier missing non-empty pos_tag for pos_checkpoint "
                    f"(got {gl.get('pos_tag')!r})"
                )
        _register(gl.get("pos_checkpoint"), gl.get("pos_sha256"))
        _register(gl.get("neg_checkpoint"), gl.get("neg_sha256"))
        if gl.get("neg_checkpoint"):
            if not isinstance(gl.get("neg_tag"), str) or not gl["neg_tag"].strip():
                raise ValueError(
                    f"Arrangement {arr.get('id')!r} glacier missing non-empty neg_tag for neg_checkpoint "
                    f"(got {gl.get('neg_tag')!r})"
                )
            if gl.get("neg_mode") not in ("adduct_energy", "mh") or gl.get("neg_null_energy") not in ("inherit", "35ev"):
                raise ValueError(
                    f"Arrangement {arr.get('id')!r} glacier must specify neg_mode='adduct_energy'|'mh' and "
                    f"neg_null_energy='inherit'|'35ev' (got neg_mode={gl.get('neg_mode')!r}, neg_null_energy={gl.get('neg_null_energy')!r})"
                )
        fl = arr.get("flare") or {}
        fl_slots = fl.get("slots") or {}
        if set(fl_slots.keys()) - {"flare_v1", "flare_v2"}:
            raise ValueError(f"Arrangement {arr.get('id')!r} has unsupported FLARE slots: {sorted(fl_slots.keys())}")
        fl_ss = fl.get("strip_stereo")
        if fl_ss is not None and not isinstance(fl_ss, bool):
            raise ValueError(f"Arrangement {arr.get('id')!r} FLARE strip_stereo must be bool, got {fl_ss!r}")
        fl_inst = fl.get("instrument_override")
        if fl_inst is not None and fl_inst not in VALID_INSTRUMENT_OVERRIDES:
            raise ValueError(f"Arrangement {arr.get('id')!r} FLARE instrument_override invalid: {fl_inst!r}")
        slot_ss_seen: set[bool] = set()
        slot_true_all_native = True
        slot_inst_seen: set[str | None] = set()
        for slot_name, slot_info in fl_slots.items():
            if not isinstance(slot_info, dict):
                raise ValueError(f"Arrangement {arr.get('id')!r} FLARE slot {slot_name!r} must be a dict")
            ckpts_slot = slot_info.get("checkpoints") or ()
            if len(ckpts_slot) != 1:
                raise ValueError(
                    f"Arrangement {arr.get('id')!r} FLARE slot {slot_name!r} has {len(ckpts_slot)} checkpoint(s); "
                    "production stage.py requires EXACTLY 1 checkpoint per FLARE slot"
                )
            if "ckpt_strip_stereo" in slot_info and not isinstance(slot_info["ckpt_strip_stereo"], bool):
                raise ValueError(
                    f"Arrangement {arr.get('id')!r} FLARE slot {slot_name!r} ckpt_strip_stereo must be bool, got {slot_info['ckpt_strip_stereo']!r}"
                )
            has_native_ss = "ckpt_strip_stereo" in slot_info
            native_ss = bool(slot_info.get("ckpt_strip_stereo", False))
            if "strip_stereo" in slot_info:
                if not isinstance(slot_info["strip_stereo"], bool):
                    raise ValueError(
                        f"Arrangement {arr.get('id')!r} FLARE slot {slot_name!r} strip_stereo must be bool, got {slot_info['strip_stereo']!r}"
                    )
                s_ss = slot_info["strip_stereo"]
                slot_ss_seen.add(s_ss)
                if s_ss and not native_ss:
                    slot_true_all_native = False
                if has_native_ss:
                    exp_eff_ss = native_ss or bool(fl_ss)
                    if s_ss != exp_eff_ss:
                        raise ValueError(
                            f"Arrangement {arr.get('id')!r} FLARE slot {slot_name!r} strip_stereo mismatch: "
                            f"{s_ss!r} != {exp_eff_ss!r} (ckpt_strip_stereo={native_ss!r}, arrangement strip_stereo={fl_ss!r})"
                        )
                elif s_ss != bool(fl_ss):
                    raise ValueError(
                        f"Arrangement {arr.get('id')!r} FLARE slot {slot_name!r} strip_stereo mismatch: "
                        f"{s_ss!r} != {bool(fl_ss)!r}"
                    )
            if "instrument_override" in slot_info:
                s_inst = slot_info["instrument_override"]
                if s_inst is not None and s_inst not in VALID_INSTRUMENT_OVERRIDES:
                    raise ValueError(
                        f"Arrangement {arr.get('id')!r} FLARE slot {slot_name!r} instrument_override invalid: {s_inst!r}"
                    )
                slot_inst_seen.add(s_inst)
                if s_inst != fl_inst:
                    raise ValueError(
                        f"Arrangement {arr.get('id')!r} FLARE slot {slot_name!r} instrument_override mismatch: "
                        f"{s_inst!r} != {fl_inst!r}"
                    )
            for item in ckpts_slot:
                _register(item.get("path"), item.get("sha256"))
        if len(slot_ss_seen) > 1 and (bool(fl_ss) or not slot_true_all_native):
            raise ValueError(f"Arrangement {arr.get('id')!r} mixes strip_stereo across FLARE slots: {sorted(slot_ss_seen)}")
        if len(slot_inst_seen) > 1:
            raise ValueError(f"Arrangement {arr.get('id')!r} mixes instrument_override across FLARE slots: {slot_inst_seen!r}")
        ice_bf = arr.get("iceberg_backfill")
        if ice_bf is not None and not isinstance(ice_bf, bool):
            raise ValueError(f"Arrangement {arr.get('id')!r} iceberg_backfill must be bool, got {ice_bf!r}")
        ice_raw = arr.get("iceberg")
        if ice_raw is not None and not isinstance(ice_raw, dict):
            raise RuntimeError(
                f"STRICT DEPLOYABILITY LOCK: arrangement {arr.get('id')!r} iceberg must be a dict or None, "
                f"got {type(ice_raw).__name__}"
            )
        ice = ice_raw or {}
        if ice_bf is False and ice.get("checkpoint"):
            raise ValueError(f"Arrangement {arr.get('id')!r} has iceberg_backfill=False but still specifies an iceberg checkpoint")
        comb_ice_bf: bool | None = None
        comb_p_s = arr.get("combiner_path")
        if verify_files_on_disk and comb_p_s:
            comb_p = Path(str(comb_p_s))
            comb_sha = str(arr.get("combiner_sha256") or "").strip().lower()
            if comb_p.is_file() and len(comb_sha) == 64:
                comb_cfg_chk, _ = scv2.load_config(comb_p, expected_sha256=comb_sha)
                comb_ice_bf = bool(comb_cfg_chk.get("iceberg_backfill_into_glacier", False))
                if ice_bf is not None and comb_ice_bf != ice_bf:
                    raise RuntimeError(
                        f"STRICT DEPLOYABILITY LOCK: arrangement {arr.get('id')!r} iceberg_backfill={ice_bf!r} "
                        f"!= combiner config iceberg_backfill_into_glacier={comb_ice_bf!r}"
                    )
        need_ice = bool(ice_bf is True or comb_ice_bf is True)
        if need_ice:
            IV3.validate_iceberg_spec(str(arr.get("id")), ice_raw)
        _register(ice.get("checkpoint"), ice.get("sha256"))

    doc = {
        "format_version": IV3.DEV_LOCKED_FORMAT,
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "strict_dev_folds_0_4_only": True,
        "casmi_read": False,
        "n_arrangements": len(arrangements_payload),
        "locked_checkpoint_sha256s": locked_ckpts,
        "arrangements": arrangements_payload,
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name}.tmp")
    tmp.write_text(json.dumps(doc, indent=2) + "\n")
    try:
        IV3.verify_dev_locked_v3(tmp, verify_files_on_disk=verify_files_on_disk)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(out_path)
    return doc


# ---------------------------------------------------------------------------------------------------
# Loading & 100% Row-Alignment Verification Across All 396,292 Dev Rows + Incremental v3 Score Dirs
# ---------------------------------------------------------------------------------------------------

def _verify_aligned_396k(name: str, df_tab: pd.DataFrame, ref_ds: np.ndarray, ref_orig: np.ndarray, ref_key: np.ndarray) -> None:
    if len(df_tab) != len(ref_orig):
        raise AssertionError(f"{name}: row count {len(df_tab)} != expected {len(ref_orig)}")
    if "dataset" in df_tab.columns and not (df_tab["dataset"].astype(str).to_numpy() == ref_ds).all():
        raise AssertionError(f"{name}: dataset column mismatch vs SETRANK_DEV_CACHE")
    if "orig_row" in df_tab.columns and not (df_tab["orig_row"].to_numpy(np.int64) == ref_orig).all():
        raise AssertionError(f"{name}: orig_row alignment mismatch vs SETRANK_DEV_CACHE")
    if "key" in df_tab.columns and not (df_tab["key"].astype(str).to_numpy() == ref_key).all():
        raise AssertionError(f"{name}: key alignment mismatch vs SETRANK_DEV_CACHE")


def _load_or_build_e180_dev_lib_cache(packs: dict[str, dict[str, Any]], cache_path: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Compute/cache exact S4 `e180 high_gate` library similarities on the 4 dev datasets (0 CASMI)."""
    if cache_path.is_file():
        tbl = pq.read_table(cache_path).to_pandas()
        out: dict[str, dict[str, dict[str, Any]]] = {}
        ok = True
        for ds in DEV_DATASETS:
            sub = tbl[tbl["dataset"] == ds].reset_index(drop=True)
            if len(sub) != len(packs[ds]["orig_row"]) or not (sub["orig_row"].to_numpy(np.int64) == packs[ds]["orig_row"]).all():
                ok = False
                break
            e180_m = sub["e180_mask"].to_numpy(bool)
            out[ds] = {
                "noref": {
                    "off": sub["lib_noref_off"].to_numpy(np.float64),
                    "hg": sub["lib_noref_hg"].to_numpy(np.float64),
                    "cut_hg": np.where(e180_m, 0.90, 0.70),
                },
                "twins": {
                    "off": sub["lib_twins_off"].to_numpy(np.float64),
                    "hg": sub["lib_twins_hg"].to_numpy(np.float64),
                    "cut_hg": np.where(e180_m, 0.90, 0.70),
                },
            }
        if ok:
            log(f"Loaded cached dev e180 library arrays from {cache_path}")
            return out

    log("Computing & caching dev e180 high_gate library arrays (strictly dev datasets, 0 CASMI)...")
    ref = Reference(INPUTS / "isomer_rank" / "reference")
    excl_keys = score.load_excluded_keys(E180_KEYS_PATH)
    out = {}
    frames: list[pd.DataFrame] = []
    for ds in DEV_DATASETS:
        pk = packs[ds]
        mols = pk["mols"]
        mol_arr = pk["mol_arr"]
        keys_pa = pa.array(pk["keys"].tolist(), type=pa.string())
        key_index = ref.key_index(keys_pa)
        e180_mask = score.mask_excluded_keys(keys_pa, excl_keys)
        spec_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        spec = stage.read_spectra(spec_p, mols)
        ds_lib: dict[str, dict[str, Any]] = {}
        for hk in ("noref", "twins"):
            hide_p = EVAL_RUNS / ds / "up_to_3_spectra" / f"hide_{hk}.parquet"
            hidden, _ = stage.read_hide(hide_p, mols, ref)
            l_off, _, _, _ = stage.library_matches(
                ref, mol_arr, key_index, spec, hidden, log=lambda *a: None,
                metric="entropy", cross_adduct=True, below_precursor=BELOW_PRECURSOR, min_matched_peaks=2,
            )
            l_hg, _, _, _ = stage.library_matches(
                ref, mol_arr, key_index, spec, hidden, log=lambda *a: None,
                metric="entropy", cross_adduct=True, below_precursor=BELOW_PRECURSOR, min_matched_peaks=2,
                per_candidate_min_matched=np.where(e180_mask, 4, 2).astype(np.int64),
            )
            ds_lib[hk] = {"off": l_off, "hg": l_hg, "cut_hg": np.where(e180_mask, 0.90, 0.70)}
        out[ds] = ds_lib
        frames.append(pd.DataFrame({
            "dataset": ds,
            "orig_row": pk["orig_row"],
            "e180_mask": e180_mask,
            "lib_noref_off": ds_lib["noref"]["off"].astype(np.float32),
            "lib_noref_hg": ds_lib["noref"]["hg"].astype(np.float32),
            "lib_twins_off": ds_lib["twins"]["off"].astype(np.float32),
            "lib_twins_hg": ds_lib["twins"]["hg"].astype(np.float32),
        }))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(pd.concat(frames, ignore_index=True), preserve_index=False), cache_path, compression="zstd")
    return out


def _compute_glacier_v2_spectrum_counts(meta: pd.DataFrame, packs: dict[str, dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact per-shortlist-row comparable pos/neg spectrum counts for GLACIER v2 (`pos_mode='mh'`, legacy ION_LOSS)."""
    spec_df = pq.read_table(DEV_SPECTRA).to_pandas()
    n_pos_list: list[np.ndarray] = []
    n_neg_list: list[np.ndarray] = []
    import tempfile
    with tempfile.TemporaryDirectory(prefix="v3_g2_cnt_") as td:
        td_p = Path(td)
        for ds in DEV_DATASETS:
            pk = packs[ds]
            ds_s = spec_df[spec_df["dataset"].astype(str) == ds]
            sp_p = td_p / f"{ds}.parquet"
            pq.write_table(pa.Table.from_pandas(ds_s, preserve_index=False), sp_p)
            null_pol = "35ev" if ds == "gnps_timstof_stress" else "merge204060"
            em = False if ds == "gnps_timstof_stress" else True
            q_r, _ = simulated.query_spectra_routed(
                sp_p, pk["mols"], null_policy=null_pol, merge_mode="bpi",
                energy_match=em, neg_mode="adduct_energy", neg_instrument="timsTOF", pos_mode="mh",
            )
            np_m = np.array([sum(1 for e in q_r.get(i, ()) if e[4] != "N") for i in range(pk["n_mol"])], dtype=np.int16)
            nn_m = np.array([sum(1 for e in q_r.get(i, ()) if e[4] == "N") for i in range(pk["n_mol"])], dtype=np.int16)
            sl = pk["short"]
            n_pos_list.append(np_m[pk["mol_arr"][sl]])
            n_neg_list.append(nn_m[pk["mol_arr"][sl]])
    return np.concatenate(n_pos_list), np.concatenate(n_neg_list)


def load_dev_bundle(
    v3_score_dirs: list[Path],
    *,
    ckpt_overrides: dict[str, Path] | None = None,
    exclude_ranker_v3: bool = False,
    exclude_glacier_v3: bool = False,
    with_e180_lib: bool = True,
    work_dir: Path = V3_OUT_DEFAULT,
) -> dict[str, Any]:
    """Load and verify 100% alignment across all 396,292 dev rows + all incremental v3 score directories."""
    assert_no_casmi(DEV_DATASETS)
    meta = pq.read_table(SETRANK_DEV_CACHE / "meta.parquet").to_pandas()
    assert_no_casmi(meta["dataset"].unique().tolist())

    sp = pq.read_table(DEV_SPECTRA, columns=["dataset", "molecule_id", "adduct"]).to_pandas()
    assert_no_casmi(sp["dataset"].unique().tolist())
    sp["na"] = sp["adduct"].map(norm_adduct)
    ads_by_mol = sp.groupby("molecule_id")["na"].agg(set).to_dict()
    mids_meta = meta["molecule_id"].tolist()
    meta["fold_str"] = meta["fold"].astype(str)
    meta["regime"] = [scv2.classify_regime(ads_by_mol.get(m, ())) for m in mids_meta]
    meta["has_non_mh"] = [any(a != "[M+H]+" for a in ads_by_mol.get(m, ())) for m in mids_meta]
    meta["has_na_k"] = [bool(ads_by_mol.get(m, set()) & NA_K_ADDUCTS) for m in mids_meta]
    meta["has_water_loss"] = [bool(ads_by_mol.get(m, set()) & WATER_LOSS_ADDUCTS) for m in mids_meta]
    meta["has_formate_cl"] = [bool(ads_by_mol.get(m, set()) & FORMATE_CL_ADDUCTS) for m in mids_meta]

    # Load SETRANK_DEV_CACHE packs (reference 396,292 row order)
    ds_frames: dict[str, pd.DataFrame] = {}
    ref_ds_parts, ref_orig_parts, ref_key_parts = [], [], []
    for ds in DEV_DATASETS:
        df = pq.read_table(SETRANK_DEV_CACHE / f"{ds}.parquet").to_pandas()
        ds_frames[ds] = df
        ref_ds_parts.append(np.full(len(df), ds, dtype=object))
        ref_orig_parts.append(df["orig_row"].to_numpy(np.int64))
        ref_key_parts.append(df["key"].astype(str).to_numpy(dtype=object))
    ref_ds = np.concatenate(ref_ds_parts)
    ref_orig = np.concatenate(ref_orig_parts)
    ref_key = np.concatenate(ref_key_parts)
    n_total = len(ref_orig)

    # Load verified Wave A-D & Forensic S4 caches
    rk4 = pq.read_table(FORENSIC_0CU_DIR / "ranker_4ckpt_dev.parquet").to_pandas()
    fv2_frag = pq.read_table(FORENSIC_0CU_DIR / "frag_v2_dev.parquet").to_pandas()
    f3_llr = pq.read_table(FORENSIC_0CU_DIR / "fix3_formula_llr_dev.parquet").to_pandas()
    g2_dev = pq.read_table(GLACIER_V2_DEV_SCORES).to_pandas()
    fl1 = pq.read_table(FLARE_V1_DEV_SCORES, columns=["dataset", "molecule_id", "key", "orig_row", "flare_score", "flare_maxsim"]).to_pandas()
    fl2 = pq.read_table(
        FLARE_V2_EMA_DEV_SCORES,
        columns=["dataset", "molecule_id", "key", "orig_row", "flare_score_legacy", "flare_score_fe", "flare_score_ma", "flare_maxsim_fe", "flare_maxsim_ma"],
    ).to_pandas()
    ice = pq.read_table(ICEBERG_INTEN_DEV_SCORES, columns=["dataset", "molecule_id", "key", "orig_row", "iceberg_hybrid"]).to_pandas()

    for nm, tab in (
        ("ranker_4ckpt_dev", rk4),
        ("frag_v2_dev", fv2_frag),
        ("fix3_formula_llr_dev", f3_llr),
        ("glacier_v2_dev_scores", g2_dev),
        ("flare_v1", fl1),
        ("flare_v2_ema", fl2),
        ("iceberg_inten_best", ice),
    ):
        _verify_aligned_396k(nm, tab, ref_ds, ref_orig, ref_key)

    # Load incremental v3 score directories (ranker, flare, glacier) & track checkpoint provenance
    v3_ranker_cols: dict[str, np.ndarray] = {}
    v3_flare_cols: dict[str, np.ndarray] = {}
    v3_glacier_cols: dict[str, np.ndarray] = {}
    ckpt_registry: dict[str, dict[str, dict[str, Any]]] = {
        "ranker": {},
        "flare": {},
        "glacier_pos": {},
        "glacier_neg": {},
    }

    for sdir in v3_score_dirs:
        sdir = Path(sdir)
        if not sdir.is_dir():
            raise FileNotFoundError(f"--v3-scores-dir does not exist: {sdir}")
        local_man = json.loads((sdir / "local_manifest.json").read_text()) if (sdir / "local_manifest.json").is_file() else {}
        rem_sum = json.loads((sdir / "inference_summary.json").read_text()) if (sdir / "inference_summary.json").is_file() else {}
        if rem_sum:
            assert_no_casmi(rem_sum.get("datasets", []))

        # Register checkpoints from local_manifest.json (preferred local path) + inference_summary.json (calibration/caps)
        man_ck = local_man.get("checkpoints") or {}
        rk_out_sum = (rem_sum.get("outputs") or {}).get("ranker") or {}
        dir_rk_inst = rk_out_sum.get(
            "instrument_override", rem_sum.get("ranker_instrument_override", local_man.get("ranker_instrument_override", None))
        )
        fl_out_sum = (rem_sum.get("outputs") or {}).get("flare") or {}
        dir_fl_ss = bool(
            fl_out_sum.get("strip_stereo", rem_sum.get("flare_strip_stereo", local_man.get("flare_strip_stereo", False)))
        )
        dir_fl_inst = fl_out_sum.get(
            "instrument_override", rem_sum.get("flare_instrument_override", local_man.get("flare_instrument_override", None))
        )
        for fam, sub_k, man_k in (
            ("ranker", "checkpoints", "ranker"),
            ("flare", "checkpoints", "flare"),
            ("glacier", "pos_checkpoints", "glacier_pos"),
            ("glacier", "neg_checkpoints", "glacier_neg"),
        ):
            if exclude_ranker_v3 and fam == "ranker":
                continue
            if exclude_glacier_v3 and fam == "glacier":
                continue
            rem_map = (rem_sum.get("outputs", {}).get(fam) or {}).get(sub_k) or {}
            loc_map = man_ck.get(man_k) or {}
            for tag in sorted(set(rem_map) | set(loc_map)):
                info = dict(rem_map.get(tag) or {})
                if fam == "ranker":
                    info.setdefault("instrument_override", dir_rk_inst)
                if fam == "flare":
                    info.setdefault("strip_stereo", dir_fl_ss)
                    info.setdefault("ckpt_strip_stereo", False)
                    info.setdefault("instrument_override", dir_fl_inst)
                if tag in loc_map:
                    info["path"] = loc_map[tag]["path"]
                    info["sha256"] = loc_map[tag]["sha256"]
                if ckpt_overrides and tag in ckpt_overrides:
                    ov = ckpt_overrides[tag].resolve()
                    info["path"] = str(ov)
                    if ov.is_file():
                        info["sha256"] = IV3.file_sha256(ov)
                ckpt_registry[man_k][tag] = info

        load_specs: list[tuple[str, dict[str, np.ndarray]]] = [("flare_v3_scores.parquet", v3_flare_cols)]
        if not exclude_ranker_v3:
            load_specs.insert(0, ("ranker_v3_scores.parquet", v3_ranker_cols))
        if not exclude_glacier_v3:
            load_specs.append(("glacier_v3_scores.parquet", v3_glacier_cols))
        for fname, target_dict in load_specs:
            fp = sdir / fname
            if not fp.is_file():
                continue
            tab = pq.read_table(fp).to_pandas()
            _verify_aligned_396k(f"{sdir.name}/{fname}", tab, ref_ds, ref_orig, ref_key)
            meta_skip = {"dataset", "molecule_id", "key", "orig_row", "simulable", "n_pos_spec_raw", "n_neg_spec_raw", "has_na_k_spec", "has_non_mh_spec", "polarity"}
            for c in tab.columns:
                if c in meta_skip:
                    continue
                arr = tab[c].to_numpy(np.int16 if c.endswith("_n") else np.float64)
                if c in target_dict:
                    if not np.allclose(target_dict[c], arr, equal_nan=True, rtol=0, atol=1e-12):
                        raise ValueError(f"Conflicting duplicate v3 column {c!r} found across score dirs (in {fp})")
                else:
                    target_dict[c] = arr

    # Pre-built dataset packs & shortlist indexing
    cv2_cfg, _ = scv2.load_config(COMBINER_V2_JSON)
    w_ship = combiner.resolve(ENS4_SET)
    a_w, b_w, c_w = float(w_ship["a"]), float(w_ship["b"]), float(w_ship["c"])
    f_w, l_w_raw, an_w = float(w_ship["f"]), float(w_ship["l"]), float(w_ship["an"])

    packs: dict[str, dict[str, Any]] = {}
    sl_slices_by_ds: dict[str, slice] = {}
    off = 0
    sl_off = 0
    all_sl_mask = np.zeros(n_total, dtype=bool)
    for ds in DEV_DATASETS:
        df = ds_frames[ds]
        n = len(df)
        sl_rows = slice(off, off + n)
        in_sl = df["in_shortlist"].to_numpy(bool)
        all_sl_mask[sl_rows] = in_sl
        short = np.flatnonzero(in_sl)
        n_sl = int(len(short))
        sl_slices_by_ds[ds] = slice(sl_off, sl_off + n_sl)

        mols = sorted(df["molecule_id"].unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = df["molecule_id"].map(mp).to_numpy(np.int64)

        # Compute exact 0.473 neural spectral std reference (matching fit_eval_combiner_v2.py bit-for-bit!)
        t2_c = (df["cos_sim67"].to_numpy(np.float64) + df["cos_sim67_timstof"].to_numpy(np.float64) + df["cos_final30b"].to_numpy(np.float64)) / 3.0
        fl1_sl = fl1["flare_score"].iloc[sl_rows].to_numpy(np.float64)[short]
        cos_0473, _ = blend_shortlist_cosines(
            t2_c, mol_arr, short, fl1_sl, len(mols),
            weight=FLARE_V1_LOCKED_W, scale=FLARE_V1_LOCKED_SCALE, renorm=FLARE_V1_LOCKED_RENORM,
            preserve_shortlist_mean=True,
        )
        g_v1_term = np.where(df["has_glacier"].to_numpy(bool), c_w * df["glacier_hybrid"].to_numpy(np.float64), 0.0)
        spec_0473_neural = b_w * cos_0473 + g_v1_term

        packs[ds] = {
            "row_slice": sl_rows,
            "sl_slice": sl_slices_by_ds[ds],
            "mols": mols,
            "n_mol": len(mols),
            "mol_arr": mol_arr,
            "in_shortlist": in_sl,
            "short": short,
            "orig_row": df["orig_row"].to_numpy(np.int64),
            "keys": df["key"].astype(str).to_numpy(dtype=object),
            "formula_rank": df["formula_rank"].to_numpy(np.int64),
            "is_ans": df["is_answer"].to_numpy(bool),
            "prior": df["prior"].to_numpy(np.float64),
            "fllr_v1": df["formula_llr"].to_numpy(np.float64),
            "fllr_f3": f3_llr["fix3_formula_llr"].iloc[sl_rows].to_numpy(np.float64),
            "fla_v1": f_w * df["raw_frag_water"].to_numpy(np.float64) + l_w_raw * df["raw_loss"].to_numpy(np.float64) + an_w * df["raw_ana"].to_numpy(np.float64),
            "fla_s4": f_w * fv2_frag["raw_frag_v2"].iloc[sl_rows].to_numpy(np.float64) + an_w * df["raw_ana"].to_numpy(np.float64),
            "spectral_0473_neural": spec_0473_neural,
            "lib_noref_any": df["lib_noref_any"].to_numpy(np.float64),
            "lib_twins_any": df["lib_twins_any"].to_numpy(np.float64),
        }
        off += n
        sl_off += n_sl

    e180_lib = _load_or_build_e180_dev_lib_cache(packs, work_dir / "dev_lib_e180_cache.parquet") if with_e180_lib else None

    # Build global molecule mapping & shortlist-aligned arrays across all 4 dev datasets
    mid_to_i = {m: i for i, m in enumerate(mids_meta)}
    n_mol_all = len(mids_meta)
    sl_mol_all = np.concatenate([
        np.array([mid_to_i[m] for m in ds_frames[ds]["molecule_id"].iloc[packs[ds]["short"]].tolist()], dtype=np.int64)
        for ds in DEV_DATASETS
    ])
    full_mol_all = np.concatenate([
        np.array([mid_to_i[m] for m in ds_frames[ds]["molecule_id"].tolist()], dtype=np.int64)
        for ds in DEV_DATASETS
    ])
    fold_strs = meta["fold_str"].to_numpy()
    is_dev04 = np.isin(fold_strs, ["0", "1", "2", "3", "4"])
    is_np = meta["dataset"].isin(NP_DATASETS).to_numpy(bool)
    n_np_04 = max(int((is_dev04 & is_np).sum()), 1)
    n_gnps_04 = max(int((is_dev04 & (~is_np)).sum()), 1)
    mol_weights = np.where(is_dev04, np.where(is_np, 0.65 / n_np_04, 0.35 / n_gnps_04), 0.0)

    g2_pos_n, g2_neg_n = _compute_glacier_v2_spectrum_counts(meta, packs)

    # Convenience flat 396k arrays & shortlist views
    base_arrays = {
        "cos_A_ema": rk4["cos_A_ema"].to_numpy(np.float64),
        "cos_B_ema": rk4["cos_B_ema"].to_numpy(np.float64),
        "cos_sim67": rk4["cos_sim67"].to_numpy(np.float64),
        "cos_final30B": rk4["cos_final30B"].to_numpy(np.float64),
        "cos_ens4_mean": rk4["cos_ens4_mean"].to_numpy(np.float64),
        "cos_ens4_zscore_mean": rk4["cos_ens4_zscore_mean"].to_numpy(np.float64),
        "glacier_v2_pos": g2_dev["glacier_v2_pos"].to_numpy(np.float64),
        "glacier_v2_neg": g2_dev["glacier_v2_neg"].to_numpy(np.float64),
        "glacier_v2_hybrid": g2_dev["glacier_v2_hybrid"].to_numpy(np.float64),
        "flare_v1_score_legacy": fl1["flare_score"].to_numpy(np.float64),
        "flare_v1_maxsim_legacy": fl1["flare_maxsim"].to_numpy(np.float64),
        "flare_v2_score_legacy": fl2["flare_score_legacy"].to_numpy(np.float64),
        "flare_v2_score_fe": fl2["flare_score_fe"].to_numpy(np.float64),
        "flare_v2_score_ma": fl2["flare_score_ma"].to_numpy(np.float64),
        "flare_v2_maxsim_fe": fl2["flare_maxsim_fe"].to_numpy(np.float64),
        "flare_v2_maxsim_ma": fl2["flare_maxsim_ma"].to_numpy(np.float64),
        "iceberg_hybrid": ice["iceberg_hybrid"].to_numpy(np.float64),
    }

    return {
        "meta": meta,
        "packs": packs,
        "all_sl_mask": all_sl_mask,
        "full_mol_all": full_mol_all,
        "sl_mol_all": sl_mol_all,
        "n_mol_all": n_mol_all,
        "regimes_all": meta["regime"].tolist(),
        "fold_strs": fold_strs,
        "is_dev04": is_dev04,
        "mol_weights": mol_weights,
        "cv2_cfg": cv2_cfg,
        "w_ship": w_ship,
        "e180_lib": e180_lib,
        "base": base_arrays,
        "g2_pos_n_sl": g2_pos_n,
        "g2_neg_n_sl": g2_neg_n,
        "v3_ranker": v3_ranker_cols,
        "v3_flare": v3_flare_cols,
        "v3_glacier": v3_glacier_cols,
        "ckpt_registry": ckpt_registry,
    }


# ---------------------------------------------------------------------------------------------------
# Systematic Evaluation of Any Stack Arrangement on Dev Folds 0-4
# ---------------------------------------------------------------------------------------------------

def _discover_tags(col_dict: dict[str, np.ndarray], pattern: str) -> list[str]:
    rx = re.compile(pattern)
    found: list[str] = []
    for c in sorted(col_dict):
        m = rx.match(c)
        if m and m.group(1) not in found:
            found.append(m.group(1))
    return found


def build_ranker_configs_dev(
    r3_tags: list[str],
    v3_ranker: dict[str, np.ndarray],
    base_arrays: dict[str, np.ndarray],
    ranker_registry: dict[str, dict[str, Any]],
    full_mol_all: np.ndarray,
    n_mol_all: int,
    is_dev04: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
    """Build baseline + v3 Ranker ensembles across native AND targeted instrument overrides (`timsTOF->QTOF`, etc.).

    Legacy checkpoints (`A_ema`, `B_ema`, `sim67`, `final30B`) have `use_instrument_token=False`, so their
    cached `fe` cosines are bit-for-bit invariant to `ranker_instrument_override` and pair cleanly into
    4-ckpt (`v2_AB + r3`) and 6-ckpt (`ens4 + r3`) ensembles under any uniform `instrument_override`.
    """
    ranker_arrays: dict[str, np.ndarray] = {"ens4_zmean_fe": base_arrays["cos_ens4_zscore_mean"]}
    ranker_specs: dict[str, dict[str, Any]] = {
        "ens4_zmean_fe": {
            "tags": ["A_ema", "B_ema", "sim67", "final30B"],
            "preset": "fe",
            "combine_mode": "zscore_mean",
            "instrument_override": None,
        }
    }
    if not r3_tags:
        return ranker_arrays, ranker_specs

    v2_ab_parts = [base_arrays["cos_A_ema"], base_arrays["cos_B_ema"]]
    ens4_parts = [
        base_arrays["cos_A_ema"],
        base_arrays["cos_B_ema"],
        base_arrays["cos_sim67"],
        base_arrays["cos_final30B"],
    ]
    inst_passes: list[tuple[str, str, str | None]] = [
        ("", "", None),
        *((f"_inst_{slug}", f"inst_{slug}_", ov) for ov, slug in INSTRUMENT_OVERRIDE_SLUGS.items()),
    ]
    for inst_suf, col_infix, forced_inst_ov in inst_passes:
        for preset in ("fe", "ma"):
            present_tags = [t for t in r3_tags if f"cos_{t}_{col_infix}{preset}" in v3_ranker]
            if not present_tags:
                continue
            # Group by effective instrument_override (uniform override across ensemble matches production scorers.checkpoint_mean)
            by_inst: dict[str | None, list[str]] = {}
            for t in present_tags:
                eff_io = (
                    forced_inst_ov
                    if col_infix
                    else (ranker_registry.get(t) or {}).get("instrument_override", None)
                )
                by_inst.setdefault(eff_io, []).append(t)

            for eff_io, grp_tags in by_inst.items():
                io_suf = inst_suf
                if not col_infix and len(by_inst) > 1:
                    io_suf = "" if eff_io is None else f"_inst_{INSTRUMENT_OVERRIDE_SLUGS[eff_io]}"
                r3_parts = [v3_ranker[f"cos_{t}_{col_infix}{preset}"] for t in grp_tags]
                r3_cal_stds = []
                for t in grp_tags:
                    cm = (ranker_registry.get(t) or {}).get("calibration_within_mol_std")
                    r3_cal_stds.append(float(cm) if cm else None)
                all_r3_cal = all(x is not None for x in r3_cal_stds)

                groups: list[tuple[str, list[np.ndarray], list[str], list[float] | None]] = [
                    (
                        f"r3_pure_{preset}{io_suf}",
                        r3_parts,
                        list(grp_tags),
                        [float(x) for x in r3_cal_stds] if all_r3_cal else None,
                    ),
                ]
                if preset == "fe":
                    groups.extend([
                        (f"r3_v2AB_{preset}{io_suf}", r3_parts + v2_ab_parts, list(grp_tags) + ["A_ema", "B_ema"], None),
                        (f"r3_ens4_{preset}{io_suf}", r3_parts + ens4_parts, list(grp_tags) + ["A_ema", "B_ema", "sim67", "final30B"], None),
                    ])
                for gname, gparts, gtags, gstds in groups:
                    for cmode in ("calibrated_mean", "zscore_mean"):
                        vname = f"{gname}__{cmode}"
                        arr, scales_u = combine_ranker_parts(
                            gparts, full_mol_all, mode=cmode,
                            stds=gstds if cmode == "calibrated_mean" else None,
                            valid_mol_mask=is_dev04, n_molecules=n_mol_all,
                        )
                        ranker_arrays[vname] = arr
                        ranker_specs[vname] = {
                            "tags": gtags,
                            "preset": preset,
                            "combine_mode": cmode,
                            "instrument_override": eff_io,
                            "scales": [float(x) for x in scales_u],
                        }
    return ranker_arrays, ranker_specs


def build_flare_configs_dev(
    fl3_tags: list[str],
    v3_flare: dict[str, np.ndarray],
    base_arrays: dict[str, np.ndarray],
    flare_registry: dict[str, dict[str, Any]],
    wd_fl: dict[str, np.ndarray],
    sl_mask: np.ndarray,
    sl_mol_all: np.ndarray,
    n_mol_all: int,
    is_dev04: np.ndarray,
    *,
    v2_inst_invariant: bool = False,
) -> dict[str, dict[str, Any]]:
    """Build all single-slot, pairwise 2-slot, and diagnostic-only FLARE configs for dev folds 0-4.

    Deployability rules (Blocker 1, W4, W1, & v3.1 per-checkpoint `strip_stereo`):
      - Production `stage.py` / Kaggle supports <= 2 single-checkpoint FLARE slots (`flare_v1`, `flare_v2`).
      - Single-slot FLARE v3 unifies onto `flare_v1` (matching `pipeline/profiles/v3_template.json`).
      - Production `flare_instrument_override` applies globally across BOTH slots, while effective `strip_stereo`
        per slot is `bool(model.strip_stereo) or bool(flare_strip_stereo)`: therefore any unordered pair `(t0, t1)`
        with matching `instrument_override` and a valid global `flare_strip_stereo` (`_resolve_global_flare_strip_stereo`,
        including mixed legacy `FLARE v2` [`False`] + native `FLARE v3.1` [`True`] under global `False`) is enumerated
        as a deployable 2-slot config `fl3_2slot_{t0}__{t1}_{mode}_{preset}{inst_suffix}`.
      - Multi-checkpoint-per-slot (`fl3_AB_ens_*`, `fl3_AB_plus_v2_*`) are grouped by matching `(strip_stereo,
        instrument_override)` and marked `deployable=False` (diagnostic-only; never selectable or lockable).
    """
    flare_configs: dict[str, dict[str, Any]] = {
        "flare_v1_v2_base": {
            "channels": wd_fl,
            "mode": "combined",
            "fl1_aw": "legacy",
            "fl2_aw": "formate_equal",
            "slots": {"flare_v1": ["flare_v1"], "flare_v2": ["flare_v2_ema"]},
            "strip_stereo": False,
            "slot_strip_stereo": {"flare_v1": False, "flare_v2": False},
            "slot_ckpt_strip_stereo": {"flare_v1": False, "flare_v2": False},
            "instrument_override": None,
            "deployable": True,
        }
    }

    def _fl_tag_flags(tag: str, forced_inst_ov: str | None) -> tuple[bool, bool, str | None]:
        reg = flare_registry.get(tag) or {}
        eff_ss = bool(reg.get("strip_stereo", False))
        ckpt_ss = bool(reg.get("ckpt_strip_stereo", False))
        inst = forced_inst_ov if forced_inst_ov is not None else reg.get("instrument_override", None)
        return eff_ss, ckpt_ss, inst

    inst_passes_fl: list[tuple[str, str, str | None]] = [
        ("", "", None),
        ("_unkinst", "unkinst_", "unknown"),
        *((f"_inst_{slug}", f"inst_{slug}_", ov) for ov, slug in INSTRUMENT_OVERRIDE_SLUGS.items()),
    ]
    for inst_suffix, col_infix, forced_inst_ov in inst_passes_fl:
        for mode_k, col_mid in (("combined", "score"), ("maxsim", "maxsim")):
            for preset in ("fe", "ma"):
                aw_name = PRESET_SHORT_TO_NAME[preset]
                avail_v3 = [t for t in fl3_tags if f"flare_{t}_{col_infix}{col_mid}_{preset}" in v3_flare]
                if not avail_v3:
                    continue
                flags_by_tag = {t: _fl_tag_flags(t, forced_inst_ov) for t in avail_v3}
                arr_by_tag = {t: v3_flare[f"flare_{t}_{col_infix}{col_mid}_{preset}"][sl_mask] for t in avail_v3}

                # Individual v3 tags (unified onto `flare_v1` matching `v3_template.json:31-33`)
                for t in avail_v3:
                    arr_t = arr_by_tag[t]
                    tag_ss, tag_ckpt_ss, eff_inst = flags_by_tag[t]
                    g_ss_single = _resolve_global_flare_strip_stereo([(tag_ss, tag_ckpt_ss)])
                    flare_configs[f"fl3_{t}_{mode_k}_{preset}{inst_suffix}"] = {
                        "channels": {"flare_v1": arr_t},
                        "mode": mode_k,
                        "fl1_aw": aw_name,
                        "fl2_aw": None,
                        "slots": {"flare_v1": [t]},
                        "strip_stereo": bool(g_ss_single) if g_ss_single is not None else tag_ss,
                        "slot_strip_stereo": {"flare_v1": tag_ss},
                        "slot_ckpt_strip_stereo": {"flare_v1": tag_ckpt_ss},
                        "instrument_override": eff_inst,
                        "deployable": g_ss_single is not None,
                    }
                    # v3 single + cached legacy v2: deployable when global strip_stereo exists AND either
                    # eff_inst is None OR cached flare_v2_ema is verified instrument-token-free (`v2_inst_invariant=True`)
                    v2_col = f"flare_v2_{col_mid}_{preset}"
                    if v2_col in base_arrays:
                        g_ss_p2 = _resolve_global_flare_strip_stereo([(False, False), (tag_ss, tag_ckpt_ss)])
                        flare_configs[f"fl3_{t}_plus_v2_{mode_k}_{preset}{inst_suffix}"] = {
                            "channels": {"flare_v1": base_arrays[v2_col][sl_mask], "flare_v2": arr_t},
                            "mode": mode_k,
                            "fl1_aw": aw_name,
                            "fl2_aw": aw_name,
                            "slots": {"flare_v1": ["flare_v2_ema"], "flare_v2": [t]},
                            "strip_stereo": bool(g_ss_p2) if g_ss_p2 is not None else tag_ss,
                            "slot_strip_stereo": {"flare_v1": False, "flare_v2": tag_ss},
                            "slot_ckpt_strip_stereo": {"flare_v1": False, "flare_v2": tag_ckpt_ss},
                            "instrument_override": eff_inst,
                            "deployable": (g_ss_p2 is not None) and (eff_inst is None or bool(v2_inst_invariant)),
                        }

                # ALL unordered pairs `(t0, t1)` with matching `instrument_override` and valid global `flare_strip_stereo`
                for i in range(len(avail_v3)):
                    t0 = avail_v3[i]
                    ss0, ck0, io0 = flags_by_tag[t0]
                    for j in range(i + 1, len(avail_v3)):
                        t1 = avail_v3[j]
                        ss1, ck1, io1 = flags_by_tag[t1]
                        g_ss_pair = _resolve_global_flare_strip_stereo([(ss0, ck0), (ss1, ck1)])
                        if (g_ss_pair is None) or (io0 != io1):
                            continue
                        flare_configs[f"fl3_2slot_{t0}__{t1}_{mode_k}_{preset}{inst_suffix}"] = {
                            "channels": {"flare_v1": arr_by_tag[t0], "flare_v2": arr_by_tag[t1]},
                            "mode": mode_k,
                            "fl1_aw": aw_name,
                            "fl2_aw": aw_name,
                            "slots": {"flare_v1": [t0], "flare_v2": [t1]},
                            "strip_stereo": g_ss_pair,
                            "slot_strip_stereo": {"flare_v1": ss0, "flare_v2": ss1},
                            "slot_ckpt_strip_stereo": {"flare_v1": ck0, "flare_v2": ck1},
                            "instrument_override": io0,
                            "deployable": True,
                        }

                # Diagnostic-only multi-ckpt ensembles grouped by matching `(strip_stereo, instrument_override)`
                by_flags: dict[tuple[bool, str | None], list[str]] = {}
                for t in avail_v3:
                    t_ss, _, t_io = flags_by_tag[t]
                    by_flags.setdefault((t_ss, t_io), []).append(t)
                multi_groups = [(fl_k, g_tags) for fl_k, g_tags in by_flags.items() if len(g_tags) >= 2]
                for (g_ss, g_io), g_tags in multi_groups:
                    grp_suf = "" if len(multi_groups) == 1 else f"_ss{int(g_ss)}_{g_io or 'raw'}"
                    parts_g = [arr_by_tag[t] for t in g_tags]
                    v3_ens, v3_fl_scales = combine_flare_parts(parts_g, sl_mol_all, n_mol_all, valid_mol_mask=is_dev04)
                    flare_configs[f"fl3_AB_ens{grp_suf}_{mode_k}_{preset}{inst_suffix}"] = {
                        "channels": {"flare_v1": v3_ens},
                        "mode": mode_k,
                        "fl1_aw": aw_name,
                        "fl2_aw": None,
                        "slots": {"flare_v1": list(g_tags)},
                        "slot_scales": {"flare_v1": [float(x) for x in v3_fl_scales]},
                        "strip_stereo": g_ss,
                        "instrument_override": g_io,
                        "deployable": False,
                    }
                    v2_col = f"flare_v2_{col_mid}_{preset}"
                    if v2_col in base_arrays:
                        flare_configs[f"fl3_AB_plus_v2{grp_suf}_{mode_k}_{preset}{inst_suffix}"] = {
                            "channels": {"flare_v1": base_arrays[v2_col][sl_mask], "flare_v2": v3_ens},
                            "mode": mode_k,
                            "fl1_aw": aw_name,
                            "fl2_aw": aw_name,
                            "slots": {"flare_v1": ["flare_v2_ema"], "flare_v2": list(g_tags)},
                            "slot_scales": {"flare_v1": [1.0], "flare_v2": [float(x) for x in v3_fl_scales]},
                            "strip_stereo": g_ss,
                            "instrument_override": g_io,
                            "deployable": False,
                        }
    return flare_configs


def evaluate_arrangement_dev(
    bundle: dict[str, Any],
    *,
    ranker_full: np.ndarray,
    glacier_sl: np.ndarray,
    flare_channels: dict[str, np.ndarray],
    flare_mode: str = "combined",
    flare_v1_aw: str | None = None,
    flare_v2_aw: str | None = None,
    with_s4: bool = True,
    iceberg_backfill: bool = True,
    combiner_method: str = "linear_vp",
    use_fixed_wave_d_cfg: bool = False,
    provenance: dict[str, Any] | None = None,
) -> tuple[dict[str, tuple[pd.Series, pd.Series]], dict[str, Any], dict[str, Any]]:
    """Evaluate one stack arrangement on dev folds 0-4 across `nolib`, `noref`, and `twins`."""
    packs = bundle["packs"]
    meta = bundle["meta"]
    sl_mask = bundle["all_sl_mask"]
    sl_mol_all = bundle["sl_mol_all"]
    n_mol_all = bundle["n_mol_all"]
    regimes_all = bundle["regimes_all"]
    w_ship = bundle["w_ship"]
    a_w, b_w, c_w = float(w_ship["a"]), float(w_ship["b"]), float(w_ship["c"])
    cv2_cfg = bundle["cv2_cfg"]

    full_mol_all = bundle["full_mol_all"]
    rk_filled, without_cos, _ = scorers.fill_missing_cosines(ranker_full, full_mol_all, n_mol_all)
    rk_base_full = np.where(without_cos[full_mol_all], 0.0, rk_filled)
    rk_sl = rk_filled[sl_mask]
    rk_base_sl = rk_base_full[sl_mask]
    gl_sl = np.asarray(glacier_sl, dtype=np.float64)
    ice_sl = bundle["base"]["iceberg_hybrid"][sl_mask]

    # Build frozen prior + formula + frag/loss/ana and 0.473 neural variance target
    frozen_pf_parts, fla_parts, target_parts, ans_parts = [], [], [], []
    for ds in DEV_DATASETS:
        pk = packs[ds]
        sl = pk["short"]
        fllr = pk["fllr_f3"] if with_s4 else pk["fllr_v1"]
        fla = pk["fla_s4"] if with_s4 else pk["fla_v1"]
        frozen_pf_parts.append(pk["prior"][sl] + a_w * fllr[sl] + fla[sl])
        fla_parts.append(fla[sl])
        target_parts.append(pk["spectral_0473_neural"][sl])
        ans_parts.append(pk["is_ans"][sl])

    frozen_pf_sl = np.concatenate(frozen_pf_parts)
    target_std_sl = np.concatenate(target_parts)
    ans_sl = np.concatenate(ans_parts)
    mean_anchor_sl = b_w * rk_base_sl + np.where(np.isfinite(gl_sl), c_w * gl_sl, 0.0)

    channels = ["ranker", "glacier"] + list(flare_channels.keys())
    ch_vals: dict[str, np.ndarray] = {
        "ranker": rk_sl,
        "glacier": gl_sl,
        **({"iceberg": ice_sl} if iceberg_backfill else {}),
        **{k: np.asarray(v, dtype=np.float64) for k, v in flare_channels.items()},
    }

    if use_fixed_wave_d_cfg:
        oof_new_sp, stats = scv2.apply_combiner(
            cv2_cfg, sl_mol_all, np.arange(len(sl_mol_all), dtype=np.int64), n_mol_all,
            ch_vals, mean_anchor_sl, regimes_all, without_cosine=without_cos,
        )
        full_cfg = dict(cv2_cfg)
    else:
        oof_new_sp, full_cfg, stats = run_oof_cv_combiner_v3(
            method=combiner_method,
            mol_short=sl_mol_all,
            n_molecules=n_mol_all,
            channels=channels,
            channel_values=ch_vals,
            target_spectral_short=target_std_sl,
            mean_anchor_short=mean_anchor_sl,
            frozen_prior_formula_short=frozen_pf_sl,
            is_answer_short=ans_sl,
            regimes=regimes_all,
            fold_strs=bundle["fold_strs"],
            mol_sample_weights=bundle["mol_weights"],
            without_cosine=without_cos,
            frozen_weights=cv2_cfg["global_weights"] if combiner_method == "zero_refit_vp" else None,
            iceberg_backfill=bool(iceberg_backfill),
            flare_mode=flare_mode,
            flare_v1_adduct_weights=flare_v1_aw,
            flare_v2_adduct_weights=flare_v2_aw,
            provenance=provenance,
        )

    # Assemble per-dataset totals and score across nolib, noref, twins
    tot_by_ds: dict[str, np.ndarray] = {}
    for ds in DEV_DATASETS:
        pk = packs[ds]
        r_sl = pk["row_slice"]
        s_sl = pk["sl_slice"]
        short = pk["short"]
        fllr = pk["fllr_f3"] if with_s4 else pk["fllr_v1"]
        fla = pk["fla_s4"] if with_s4 else pk["fla_v1"]
        rk_ds = rk_base_full[r_sl]
        tot = pk["prior"] + a_w * fllr + b_w * rk_ds
        tot[short] = pk["prior"][short] + a_w * fllr[short] + fla[short] + oof_new_sp[s_sl]
        tot_by_ds[ds] = tot

    e180_lib = bundle["e180_lib"]
    eval_out: dict[str, tuple[pd.Series, pd.Series]] = {}
    idx_meta = pd.Index(meta["molecule_id"].tolist(), name="molecule_id")
    for cond in ("nolib", "noref", "twins"):
        p_map, rr_map = {}, {}
        for ds in DEV_DATASETS:
            pk = packs[ds]
            if cond == "nolib":
                lib_v, cut_v = None, score.CUTOFF
            elif e180_lib is not None:
                ld = e180_lib[ds][cond]
                if with_s4:
                    lib_v, cut_v = ld["hg"], ld["cut_hg"]
                else:
                    lib_v, cut_v = ld["off"], 0.70
            else:
                lib_v, cut_v = pk[f"lib_{cond}_any"], score.CUTOFF
            pl, rr = eval_mrr_fast(pk["mol_arr"], pk["n_mol"], tot_by_ds[ds], pk["formula_rank"], pk["is_ans"], lib_arr=lib_v, cutoff=cut_v)
            for mi, mid in enumerate(pk["mols"]):
                p_map[mid] = float(pl[mi])
                rr_map[mid] = float(rr[mi])
        eval_out[cond] = (pd.Series(p_map).reindex(idx_meta), pd.Series(rr_map).reindex(idx_meta).fillna(0.0))
    return eval_out, full_cfg, stats


# ---------------------------------------------------------------------------------------------------
# Full Systematic Dev Ablation + Auto / Spec Top-3 Locking
# ---------------------------------------------------------------------------------------------------

def run_dev_ablation_and_lock(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.monotonic()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_overrides = IV3.parse_tag_paths(args.ckpt_map, "--ckpt-map") if args.ckpt_map else None

    bundle = load_dev_bundle(
        [Path(d) for d in args.v3_scores_dir],
        ckpt_overrides=ckpt_overrides,
        exclude_ranker_v3=bool(getattr(args, "exclude_ranker_v3", False)),
        exclude_glacier_v3=bool(getattr(args, "exclude_glacier_v3", False)),
        with_e180_lib=not bool(args.skip_e180_lib),
        work_dir=out_dir,
    )
    meta = bundle["meta"]
    sl_mask = bundle["all_sl_mask"]
    sl_mol_all = bundle["sl_mol_all"]
    full_mol_all = bundle["full_mol_all"]
    n_mol_all = bundle["n_mol_all"]
    is_dev04 = bundle["is_dev04"]
    rng = np.random.default_rng(20261129)

    # 0. Exact Wave D Primary (0.476) & Wave D + S4 Baselines
    log("=== 0. Reproducing Wave D Primary (0.476) & Wave D + S4 Baselines on Dev Folds 0-4 ===")
    wd_fl = {
        "flare_v1": bundle["base"]["flare_v1_score_legacy"][sl_mask],
        "flare_v2": bundle["base"]["flare_v2_score_fe"][sl_mask],
    }
    ev_wd, _, st_wd = evaluate_arrangement_dev(
        bundle,
        ranker_full=bundle["base"]["cos_ens4_mean"],
        glacier_sl=bundle["base"]["glacier_v2_hybrid"][sl_mask],
        flare_channels=wd_fl,
        with_s4=False,
        use_fixed_wave_d_cfg=True,
    )
    ev_s4, _, st_s4 = evaluate_arrangement_dev(
        bundle,
        ranker_full=bundle["base"]["cos_ens4_zscore_mean"],
        glacier_sl=bundle["base"]["glacier_v2_hybrid"][sl_mask],
        flare_channels=wd_fl,
        with_s4=True,
        use_fixed_wave_d_cfg=True,
    )
    sum_s4_vs_wd = {c: summarize_dev_slices(meta, ev_wd[c][1], ev_wd[c][0], ev_s4[c][1], ev_s4[c][0], rng) for c in ("nolib", "noref", "twins")}
    log(
        f"  Wave D (0.476) nolib NP04={sum_s4_vs_wd['nolib']['np_folds_0_4']['base']:.4f} | "
        f"Wave D+S4 nolib NP04={sum_s4_vs_wd['nolib']['np_folds_0_4']['variant']:.4f} "
        f"({sum_s4_vs_wd['nolib']['np_folds_0_4']['diff']:+.4f}), noref diff={sum_s4_vs_wd['noref']['np_folds_0_4']['diff']:+.4f}"
    )

    def _cmp_both(ev_v):
        return {
            "vs_wave_d": {c: summarize_dev_slices(meta, ev_wd[c][1], ev_wd[c][0], ev_v[c][1], ev_v[c][0], rng) for c in ("nolib", "noref", "twins")},
            "vs_wave_d_s4": {c: summarize_dev_slices(meta, ev_s4[c][1], ev_s4[c][0], ev_v[c][1], ev_v[c][0], rng) for c in ("nolib", "noref", "twins")},
        }

    # Discover available v3 tags across loaded score parquets (strip `_inst_<slug>` / `_unkinst` before tag extraction)
    _slug_pat = "|".join(re.escape(s) for s in INSTRUMENT_OVERRIDE_SLUGS.values())
    r3_tags = _discover_tags(bundle["v3_ranker"], rf"^cos_(.+?)(?:_inst_(?:{_slug_pat}))?_(?:fe|ma|legacy)$")
    fl3_tags = _discover_tags(bundle["v3_flare"], rf"^flare_(.+?)(?:_unkinst|_inst_(?:{_slug_pat}))?_(?:score|maxsim)_(?:fe|ma)$")
    g3p_tags = _discover_tags(bundle["v3_glacier"], r"^g3p_(.+)_ae$")
    g3n_tags = _discover_tags(bundle["v3_glacier"], r"^g3n_(.+)_inh$")
    log(f"Discovered v3 tags: ranker={r3_tags}, flare={fl3_tags}, glacier_pos={g3p_tags}, glacier_neg={g3n_tags}")

    def _fmt_slice_summary(s_dict: dict[str, Any]) -> str:
        def _fd(k: str) -> str:
            d = s_dict.get(k)
            return f"{d['variant']:.4f}({d['diff']:+.4f})" if d and "variant" in d else "n/a"
        return (
            f"NP04={_fd('np_folds_0_4')} | Env={_fd('enveda_0_4')} | TIMS={_fd('timsbench')} | "
            f"PubNP={_fd('public_np_0_4')} | GNPS={_fd('gnps_stress_0_4')} | "
            f"Dev04={_fd('dev_folds_0_4')} | NPPub={_fd('np_pubchem_only_0_4')}"
        )

    # 1. Ranker Ablations (apples-to-apples on Wave D + S4 backbone, zero-refit 0% variance lock)
    log("=== 1. Ranker v3 Ablations (Dev Folds 0-4) ===")
    ranker_variants: dict[str, dict[str, Any]] = {}
    ranker_arrays, ranker_specs = build_ranker_configs_dev(
        r3_tags=r3_tags,
        v3_ranker=bundle["v3_ranker"],
        base_arrays=bundle["base"],
        ranker_registry=bundle["ckpt_registry"]["ranker"],
        full_mol_all=full_mol_all,
        n_mol_all=n_mol_all,
        is_dev04=is_dev04,
    )

    for vname, rk_arr in ranker_arrays.items():
        ev_r, _, st_r = evaluate_arrangement_dev(
            bundle,
            ranker_full=rk_arr,
            glacier_sl=bundle["base"]["glacier_v2_hybrid"][sl_mask],
            flare_channels=wd_fl,
            with_s4=True,
            combiner_method="zero_refit_vp",
            provenance={"ablation": "ranker", "variant": vname, "instrument_override": ranker_specs[vname].get("instrument_override")},
        )
        cmp_r = _cmp_both(ev_r)
        ranker_variants[vname] = {"spec": ranker_specs[vname], "stats": st_r, **cmp_r}
        log(f"  [Ranker {vname:38s}] {_fmt_slice_summary(cmp_r['vs_wave_d_s4']['nolib'])}")

    best_ranker_name = max(
        ranker_variants,
        key=lambda k: (
            ranker_variants[k]["vs_wave_d_s4"]["nolib"]["np_folds_0_4"]["variant"],
            ranker_variants[k]["vs_wave_d_s4"]["nolib"]["enveda_0_4"]["variant"],
        ),
    )
    log(f"  -> Best Dev Ranker: {best_ranker_name}")

    # 2. GLACIER Ablations (every pos x neg v3 pair + mixed v3/v2, ae vs mh, inh vs 35ev)
    log("=== 2. GLACIER v3 Ablations (Dev Folds 0-4) ===")
    glacier_variants: dict[str, dict[str, Any]] = {}
    glacier_arrays_sl: dict[str, np.ndarray] = {"glacier_v2": bundle["base"]["glacier_v2_hybrid"][sl_mask]}
    glacier_specs: dict[str, dict[str, Any]] = {
        "glacier_v2": {
            "pos_tag": "glacier_v2_pos",
            "pos_mode": "mh",
            "neg_tag": "glacier_v2_neg",
            "neg_mode": "adduct_energy",
            "neg_null_energy": "35ev",
        }
    }

    g2_p_sl = bundle["base"]["glacier_v2_pos"][sl_mask]
    g2_n_sl = bundle["base"]["glacier_v2_neg"][sl_mask]
    g2_pn = bundle["g2_pos_n_sl"]
    g2_nn = bundle["g2_neg_n_sl"]

    pos_candidates: list[tuple[str, str, np.ndarray, np.ndarray]] = [("glacier_v2_pos", "mh", g2_p_sl, g2_pn)]
    for pt in g3p_tags:
        for pm in ("ae", "mh"):
            ck = f"g3p_{pt}_{pm}"
            nk = f"g3p_{pt}_{pm}_n"
            if ck in bundle["v3_glacier"] and nk in bundle["v3_glacier"]:
                pos_candidates.append((pt, pm, bundle["v3_glacier"][ck][sl_mask], bundle["v3_glacier"][nk][sl_mask]))

    neg_candidates: list[tuple[str, str, np.ndarray, np.ndarray]] = [("glacier_v2_neg", "35ev", g2_n_sl, g2_nn)]
    for nt in g3n_tags:
        for nm in ("inh", "35ev"):
            ck = f"g3n_{nt}_{nm}"
            nk = f"g3n_{nt}_{nm}_n"
            if ck in bundle["v3_glacier"] and nk in bundle["v3_glacier"]:
                neg_candidates.append((nt, nm, bundle["v3_glacier"][ck][sl_mask], bundle["v3_glacier"][nk][sl_mask]))

    for pt, pm, gp_v, gp_n in pos_candidates:
        for nt, nm, gn_v, gn_n in neg_candidates:
            if pt == "glacier_v2_pos" and nt == "glacier_v2_neg":
                continue
            vname = f"pos_{pt}_{pm}__neg_{nt}_{nm}"
            glacier_arrays_sl[vname] = IV3.compose_glacier_pos_neg(gp_v, gp_n, gn_v, gn_n)
            glacier_specs[vname] = {
                "pos_tag": pt,
                "pos_mode": "adduct_energy" if pm == "ae" else "mh",
                "neg_tag": nt,
                "neg_mode": "adduct_energy",
                "neg_null_energy": "inherit" if nm == "inh" else "35ev",
            }

    for vname, gl_arr in glacier_arrays_sl.items():
        ev_g, _, st_g = evaluate_arrangement_dev(
            bundle,
            ranker_full=bundle["base"]["cos_ens4_zscore_mean"],
            glacier_sl=gl_arr,
            flare_channels=wd_fl,
            with_s4=True,
            combiner_method="zero_refit_vp",
            provenance={"ablation": "glacier", "variant": vname},
        )
        cmp_g = _cmp_both(ev_g)
        glacier_variants[vname] = {"spec": glacier_specs[vname], "stats": st_g, **cmp_g}
        d_np = cmp_g["vs_wave_d_s4"]["nolib"]["np_folds_0_4"]
        log(f"  [GLACIER {vname:38s}] NP04={d_np['variant']:.4f} ({d_np['diff']:+.4f} vs S4) | NaK={cmp_g['vs_wave_d_s4']['nolib']['np_na_k_0_4']['diff']:+.4f} | nonMH={cmp_g['vs_wave_d_s4']['nolib']['np_non_mh_0_4']['diff']:+.4f}")

    best_glacier_name = max(
        glacier_variants,
        key=lambda k: (
            glacier_variants[k]["vs_wave_d_s4"]["nolib"]["np_folds_0_4"]["variant"],
            glacier_variants[k]["vs_wave_d_s4"]["nolib"]["enveda_0_4"]["variant"],
        ),
    )
    log(f"  -> Best Dev GLACIER: {best_glacier_name}")

    # 3. FLARE Ablations (`v1+v2` vs single-slot v3, ALL flag-matched 2-slot pairs `(t0, t1)`, raw vs `unkinst` vs targeted overrides)
    log("=== 3. FLARE v3 Ablations (Dev Folds 0-4) ===")
    v2_inst_invariant = False
    if CKPT_FLARE_V2_EMA.is_file():
        import torch
        _v2_meta = torch.load(CKPT_FLARE_V2_EMA, map_location="cpu", weights_only=True)
        v2_inst_invariant = (
            not bool(_v2_meta.get("use_instrument_token", False))
            and not bool(_v2_meta.get("condition_molecule", False))
        )
        del _v2_meta
    flare_variants: dict[str, dict[str, Any]] = {}
    flare_configs = build_flare_configs_dev(
        fl3_tags=fl3_tags,
        v3_flare=bundle["v3_flare"],
        base_arrays=bundle["base"],
        flare_registry=bundle["ckpt_registry"]["flare"],
        wd_fl=wd_fl,
        sl_mask=sl_mask,
        sl_mol_all=sl_mol_all,
        n_mol_all=n_mol_all,
        is_dev04=is_dev04,
        v2_inst_invariant=v2_inst_invariant,
    )

    for vname, fc in flare_configs.items():
        ev_f, _, st_f = evaluate_arrangement_dev(
            bundle,
            ranker_full=bundle["base"]["cos_ens4_zscore_mean"],
            glacier_sl=bundle["base"]["glacier_v2_hybrid"][sl_mask],
            flare_channels=fc["channels"],
            flare_mode=fc["mode"],
            flare_v1_aw=fc["fl1_aw"],
            flare_v2_aw=fc["fl2_aw"],
            with_s4=True,
            combiner_method="zero_refit_vp",
            provenance={
                "ablation": "flare",
                "variant": vname,
                "deployable": bool(fc["deployable"]),
                "strip_stereo": bool(fc["strip_stereo"]),
                "instrument_override": fc["instrument_override"],
            },
        )
        cmp_f = _cmp_both(ev_f)
        flare_variants[vname] = {
            "spec": {
                "mode": fc["mode"],
                "fl1_aw": fc["fl1_aw"],
                "fl2_aw": fc["fl2_aw"],
                "slots": fc["slots"],
                "strip_stereo": bool(fc["strip_stereo"]),
                "instrument_override": fc["instrument_override"],
                "deployable": bool(fc["deployable"]),
            },
            "stats": st_f,
            **cmp_f,
        }
        dep_lbl = "" if fc["deployable"] else " [diag-only]"
        log(f"  [FLARE {vname:46s}] {_fmt_slice_summary(cmp_f['vs_wave_d_s4']['nolib'])}{dep_lbl}")

    deployable_flare_names = [k for k in flare_variants if flare_configs[k]["deployable"]]
    best_flare_name = max(
        deployable_flare_names,
        key=lambda k: (
            flare_variants[k]["vs_wave_d_s4"]["nolib"]["np_folds_0_4"]["variant"],
            flare_variants[k]["vs_wave_d_s4"]["nolib"]["enveda_0_4"]["variant"],
        ),
    )
    log(f"  -> Best Deployable Dev FLARE: {best_flare_name}")

    # 4 & 5. Combined Stack + S4 Toggle + ICEBERG Toggle + Combiner Family (`zero_refit_vp` vs `linear_vp` vs `context_vp`)
    log("=== 4 & 5. Full v3 Stack Combinations, S4 & ICEBERG Toggles & Combiner v3 OOF CV (Dev Folds 0-4) ===")
    # Assemble candidate distinct arrangements for full OOF CV comparison
    candidate_stacks: list[tuple[str, str, str, str, bool, bool, str, str]] = [
        # (id, ranker_key, glacier_key, flare_key, with_s4, iceberg_backfill, combiner_method, rationale)
        ("v3_best_lin_s4", best_ranker_name, best_glacier_name, best_flare_name, True, True, "linear_vp", "Dev-best Ranker + GLACIER + FLARE with S4, ICEBERG backfill ON, and 5-fold OOF linear_vp (0% shrinkage)"),
        ("v3_best_zref_s4", best_ranker_name, best_glacier_name, best_flare_name, True, True, "zero_refit_vp", "Zero-refit variance-matched blend hedge on dev-best v3 stack + S4 + ICEBERG ON (0 weight DOF)"),
        ("v3_best_ctx_s4", best_ranker_name, best_glacier_name, best_flare_name, True, True, "context_vp", "5-regime L2-shrunk context_vp on dev-best v3 stack + S4 + ICEBERG ON (strict dev gate)"),
        ("v3_best_lin_s4_noice", best_ranker_name, best_glacier_name, best_flare_name, True, False, "linear_vp", "ICEBERG backfill OFF ablation on dev-best v3 stack + S4 + 5-fold OOF linear_vp (0% shrinkage)"),
        ("v3_best_zref_s4_noice", best_ranker_name, best_glacier_name, best_flare_name, True, False, "zero_refit_vp", "ICEBERG backfill OFF ablation on dev-best v3 stack + S4 + zero_refit_vp (0 weight DOF)"),
        ("v3_best_lin_nos4", best_ranker_name, best_glacier_name, best_flare_name, False, True, "linear_vp", "Forensic S4 toggle ablation (without S4) on dev-best v3 stack + linear_vp"),
    ]
    # Add distinct ensemble hedges (ONLY deployable FLARE variants!)
    best_rk_inst = ranker_specs[best_ranker_name].get("instrument_override")
    alt_rankers = [k for k in ranker_variants if k != best_ranker_name]
    seen_alt_rk: set[str] = {best_ranker_name}
    if alt_rankers:
        second_r = max(alt_rankers, key=lambda k: ranker_variants[k]["vs_wave_d_s4"]["nolib"]["np_folds_0_4"]["variant"])
        seen_alt_rk.add(second_r)
        candidate_stacks.append((
            "v3_altranker_lin_s4", second_r, best_glacier_name, best_flare_name, True, True, "linear_vp",
            f"Distinct ranker arrangement ({second_r}) + dev-best GLACIER/FLARE + S4 + linear_vp",
        ))
    alt_inst_rankers = [
        k for k in ranker_variants
        if k not in seen_alt_rk and ranker_specs[k].get("instrument_override") != best_rk_inst
    ]
    if alt_inst_rankers:
        best_alt_inst_r = max(alt_inst_rankers, key=lambda k: ranker_variants[k]["vs_wave_d_s4"]["nolib"]["np_folds_0_4"]["variant"])
        seen_alt_rk.add(best_alt_inst_r)
        candidate_stacks.append((
            "v3_altranker_inst_lin_s4", best_alt_inst_r, best_glacier_name, best_flare_name, True, True, "linear_vp",
            f"Distinct Ranker instrument_override ({best_alt_inst_r}, inst={ranker_specs[best_alt_inst_r].get('instrument_override')!r}) + S4 + linear_vp",
        ))
    def _fl_sort_key(k: str) -> tuple[float, float]:
        return (
            flare_variants[k]["vs_wave_d_s4"]["nolib"]["np_folds_0_4"]["variant"],
            flare_variants[k]["vs_wave_d_s4"]["nolib"]["enveda_0_4"]["variant"],
        )

    def _fl_ckpt_sig(k: str) -> frozenset[str]:
        return frozenset(t for ts in flare_configs[k]["slots"].values() for t in ts)

    best_fl_sig = _fl_ckpt_sig(best_flare_name)
    best_fl_inst = flare_configs[best_flare_name].get("instrument_override")
    seen_alt_fl_keys: set[str] = {best_flare_name}
    seen_alt_fl_sigs: set[frozenset[str]] = {best_fl_sig}

    # Pick genuinely distinct deployable FLARE checkpoint pairs (preferring distinct 2-slot pairs, then any distinct set)
    distinct_2slot_flares = [
        k for k in deployable_flare_names
        if len(flare_configs[k]["slots"]) == 2 and _fl_ckpt_sig(k) not in seen_alt_fl_sigs
    ]
    distinct_any_flares = [
        k for k in deployable_flare_names
        if _fl_ckpt_sig(k) not in seen_alt_fl_sigs
    ]
    alt_pool_1 = distinct_2slot_flares if distinct_2slot_flares else (
        distinct_any_flares if distinct_any_flares else [k for k in deployable_flare_names if k != best_flare_name]
    )
    if alt_pool_1:
        second_f = max(alt_pool_1, key=_fl_sort_key)
        seen_alt_fl_keys.add(second_f)
        seen_alt_fl_sigs.add(_fl_ckpt_sig(second_f))
        candidate_stacks.append((
            "v3_altflare_lin_s4", best_ranker_name, best_glacier_name, second_f, True, True, "linear_vp",
            f"Runner-up distinct deployable FLARE arrangement ({second_f}) + dev-best Ranker/GLACIER + S4 + linear_vp",
        ))
    # Also include 3rd distinct 2-slot pair when >= 3 FLARE tags are scored (e.g. fl2_ss+fl3A_ss vs fl2_ss+fl3B_ss vs fl3A_ss+fl3B_ss)
    rem_2slot_flares = [
        k for k in deployable_flare_names
        if len(flare_configs[k]["slots"]) == 2 and _fl_ckpt_sig(k) not in seen_alt_fl_sigs
    ]
    if rem_2slot_flares:
        third_f = max(rem_2slot_flares, key=_fl_sort_key)
        seen_alt_fl_keys.add(third_f)
        seen_alt_fl_sigs.add(_fl_ckpt_sig(third_f))
        candidate_stacks.append((
            "v3_altflare2_lin_s4", best_ranker_name, best_glacier_name, third_f, True, True, "linear_vp",
            f"Third distinct 2-slot deployable FLARE arrangement ({third_f}) + dev-best Ranker/GLACIER + S4 + linear_vp",
        ))
    # Also include best deployable FLARE with opposite instrument_override (e.g. raw vs 'unknown') if not already covered
    alt_inst_flares = [
        k for k in deployable_flare_names
        if k not in seen_alt_fl_keys and flare_configs[k].get("instrument_override") != best_fl_inst
    ]
    if alt_inst_flares:
        best_alt_inst_f = max(alt_inst_flares, key=_fl_sort_key)
        seen_alt_fl_keys.add(best_alt_inst_f)
        candidate_stacks.append((
            "v3_altinst_lin_s4", best_ranker_name, best_glacier_name, best_alt_inst_f, True, True, "linear_vp",
            f"Opposite FLARE instrument_override ({best_alt_inst_f}, inst={flare_configs[best_alt_inst_f].get('instrument_override')!r}) + S4 + linear_vp",
        ))
    alt_glaciers = [k for k in glacier_variants if k != best_glacier_name]
    if alt_glaciers:
        second_g = max(alt_glaciers, key=lambda k: glacier_variants[k]["vs_wave_d_s4"]["nolib"]["np_folds_0_4"]["variant"])
        candidate_stacks.append((
            "v3_altglacier_lin_s4", best_ranker_name, second_g, best_flare_name, True, True, "linear_vp",
            f"Distinct GLACIER arrangement ({second_g}) + dev-best Ranker/FLARE + S4 + linear_vp",
        ))

    stack_results: dict[str, dict[str, Any]] = {}
    stack_cfgs: dict[str, dict[str, Any]] = {}
    stack_evals: dict[str, dict[str, tuple[pd.Series, pd.Series]]] = {}

    for sid, rk_k, gl_k, fl_k, w_s4, ice_bf, cmeth, rationale in candidate_stacks:
        fc = flare_configs[fl_k]
        ev_s, cfg_s, st_s = evaluate_arrangement_dev(
            bundle,
            ranker_full=ranker_arrays[rk_k],
            glacier_sl=glacier_arrays_sl[gl_k],
            flare_channels=fc["channels"],
            flare_mode=fc["mode"],
            flare_v1_aw=fc["fl1_aw"],
            flare_v2_aw=fc["fl2_aw"],
            with_s4=w_s4,
            iceberg_backfill=ice_bf,
            combiner_method=cmeth,
            provenance={
                "arrangement_id": sid,
                "ranker_key": rk_k,
                "ranker_instrument_override": ranker_specs[rk_k].get("instrument_override"),
                "glacier_key": gl_k,
                "flare_key": fl_k,
                "with_s4": w_s4,
                "iceberg_backfill": ice_bf,
                "flare_slots": fc["slots"],
                "flare_strip_stereo": bool(fc["strip_stereo"]),
                "flare_instrument_override": fc["instrument_override"],
            },
        )
        stack_cfgs[sid] = cfg_s
        stack_evals[sid] = ev_s
        cmp_s = _cmp_both(ev_s)
        stack_results[sid] = {
            "id": sid,
            "rationale": rationale,
            "ranker_key": rk_k,
            "ranker_instrument_override": ranker_specs[rk_k].get("instrument_override"),
            "glacier_key": gl_k,
            "flare_key": fl_k,
            "with_s4": w_s4,
            "iceberg_backfill": ice_bf,
            "flare_strip_stereo": bool(fc["strip_stereo"]),
            "flare_instrument_override": fc["instrument_override"],
            "combiner_method": cmeth,
            "global_weights": cfg_s["global_weights"],
            "global_renorm": cfg_s["global_renorm"],
            "stats": st_s,
            **cmp_s,
        }
        log(
            f"  [Stack {sid:22s}] {_fmt_slice_summary(cmp_s['vs_wave_d']['nolib'])} | "
            f"nonMH={cmp_s['vs_wave_d']['nolib']['np_non_mh_0_4']['diff']:+.4f} | "
            f"NaK={cmp_s['vs_wave_d']['nolib']['np_na_k_0_4']['diff']:+.4f} | shrink={st_s['shrinkage_pct']:+.4f}%"
        )

    # ICEBERG backfill OFF vs ON paired comparison on dev folds 0-4
    ice_noice_vs_on = summarize_dev_slices(
        meta,
        stack_evals["v3_best_lin_s4"]["nolib"][1], stack_evals["v3_best_lin_s4"]["nolib"][0],
        stack_evals["v3_best_lin_s4_noice"]["nolib"][1], stack_evals["v3_best_lin_s4_noice"]["nolib"][0],
        rng,
    )
    log(
        f"  ICEBERG backfill OFF vs ON (linear_vp): NP04={ice_noice_vs_on['np_folds_0_4']['diff']:+.4f}, "
        f"NaK={ice_noice_vs_on['np_na_k_0_4']['diff']:+.4f}, Env={ice_noice_vs_on['enveda_0_4']['diff']:+.4f}, "
        f"PubChem={ice_noice_vs_on['np_pubchem_only_0_4']['diff']:+.4f}"
    )

    # Strict context_vp promotion gate vs linear_vp
    ctx_vs_lin = summarize_dev_slices(
        meta,
        stack_evals["v3_best_lin_s4"]["nolib"][1], stack_evals["v3_best_lin_s4"]["nolib"][0],
        stack_evals["v3_best_ctx_s4"]["nolib"][1], stack_evals["v3_best_ctx_s4"]["nolib"][0],
        rng,
    )
    ctx_passes_gate = (
        ctx_vs_lin["np_folds_0_4"]["diff"] > 0.0010
        and ctx_vs_lin["enveda_0_4"]["diff"] >= 0.0
        and ctx_vs_lin["np_non_mh_0_4"]["diff"] > 0.0
        and ctx_vs_lin["np_pubchem_only_0_4"]["diff"] >= -0.0010
    )
    log(f"  context_vp gate vs linear_vp: passed={ctx_passes_gate} (NP04={ctx_vs_lin['np_folds_0_4']['diff']:+.4f}, Env={ctx_vs_lin['enveda_0_4']['diff']:+.4f}, nonMH={ctx_vs_lin['np_non_mh_0_4']['diff']:+.4f}, PubChem={ctx_vs_lin['np_pubchem_only_0_4']['diff']:+.4f})")

    report: dict[str, Any] = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "strict_dev_folds_0_4_only": True,
        "casmi_read": False,
        "seconds": round(time.monotonic() - t0, 1),
        "wave_d_stats": st_wd,
        "wave_d_s4_stats": st_s4,
        "wave_d_s4_vs_wave_d": sum_s4_vs_wd,
        "discovered_v3_tags": {"ranker": r3_tags, "flare": fl3_tags, "glacier_pos": g3p_tags, "glacier_neg": g3n_tags},
        "ablations": {
            "ranker": ranker_variants,
            "glacier": glacier_variants,
            "flare": flare_variants,
        },
        "stacks": stack_results,
        "iceberg_backfill_off_vs_on": {"slices": ice_noice_vs_on},
        "context_vp_vs_linear_vp": {"passed_gate": ctx_passes_gate, "slices": ctx_vs_lin},
    }

    # Optional --lock-top3 sealing
    if args.lock_top3:
        log("=== Locking Top-3 Distinct Arrangements into dev_locked_v3.json ===")
        eligible_ids = [sid for sid in stack_results if sid != "v3_best_ctx_s4" or ctx_passes_gate]
        if args.lock_ids:
            chosen_ids = [x.strip() for x in args.lock_ids.split(",") if x.strip()]
            for cid in chosen_ids:
                if cid not in stack_results:
                    raise ValueError(f"--lock-ids requested unknown stack id {cid!r}; available: {sorted(stack_results)}")
        else:
            # Auto-select 3 strongest distinct arrangements:
            #  1) Overall best (preferring ctx if passed gate, else best linear_vp)
            #  2) Conservative zero-refit hedge (v3_best_zref_s4)
            #  3) Best distinct architectural variant (different ranker/flare/glacier/S4 from #1 and #2)
            ordered = sorted(
                eligible_ids,
                key=lambda k: (
                    stack_results[k]["vs_wave_d"]["nolib"]["np_folds_0_4"]["variant"],
                    stack_results[k]["vs_wave_d"]["nolib"]["enveda_0_4"]["variant"],
                ),
                reverse=True,
            )
            chosen_ids = [ordered[0]]
            if "v3_best_zref_s4" in ordered and "v3_best_zref_s4" not in chosen_ids:
                chosen_ids.append("v3_best_zref_s4")
            for cand_id in ordered:
                if len(chosen_ids) >= 3:
                    break
                if cand_id in chosen_ids:
                    continue
                chosen_ids.append(cand_id)
            chosen_ids = chosen_ids[:3]

        def _resolve_ckpt_entry(kind: str, tag: str) -> dict[str, Any]:
            builtin = {
                ("ranker", "A_ema"): CKPT_RANKER_A_EMA,
                ("ranker", "B_ema"): CKPT_RANKER_B_EMA,
                ("ranker", "sim67"): CKPT_RANKER_SIM67,
                ("ranker", "final30B"): CKPT_RANKER_FINAL30B,
                ("glacier_pos", "glacier_v2_pos"): CKPT_GLACIER_V2_POS,
                ("glacier_neg", "glacier_v2_neg"): CKPT_GLACIER_V2_NEG,
                ("flare", "flare_v1"): CKPT_FLARE_V1,
                ("flare", "flare_v2_ema"): CKPT_FLARE_V2_EMA,
            }
            if (kind, tag) in builtin:
                p = builtin[(kind, tag)].resolve()
                return {"tag": tag, "path": str(p), "sha256": IV3.file_sha256(p)}
            reg = bundle["ckpt_registry"].get(kind, {}).get(tag) or {}
            p_s = reg.get("path")
            if not p_s and ckpt_overrides and tag in ckpt_overrides:
                p_s = str(ckpt_overrides[tag].resolve())
            if not p_s:
                raise RuntimeError(f"Cannot lock {kind}/{tag}: local checkpoint path unknown (pass --ckpt-map {tag}=/path/to.pt)")
            p = Path(p_s).resolve()
            if not p.is_file():
                raise FileNotFoundError(f"Locked checkpoint {kind}/{tag} not found locally: {p}")
            entry = {"tag": tag, "path": str(p), "sha256": IV3.file_sha256(p)}
            if kind == "ranker" and reg.get("calibration_within_mol_std"):
                entry["within_mol_std"] = float(reg["calibration_within_mol_std"])
            return entry

        arr_payloads: list[dict[str, Any]] = []
        for idx, cid in enumerate(chosen_ids, 1):
            sr = stack_results[cid]
            cfg_c = stack_cfgs[cid]
            comb_p = out_dir / f"combiner_v3_{cid}.json"
            comb_sha = scv2.save_config(cfg_c, comb_p)

            rk_sp = ranker_specs[sr["ranker_key"]]
            gl_sp = glacier_specs[sr["glacier_key"]]
            fl_sp = flare_configs[sr["flare_key"]]
            if not fl_sp.get("deployable", True):
                raise RuntimeError(f"Refusing to lock undeployable FLARE configuration {sr['flare_key']!r} in arrangement {cid!r}")
            pos_ck = _resolve_ckpt_entry("glacier_pos", gl_sp["pos_tag"])
            neg_ck = _resolve_ckpt_entry("glacier_neg", gl_sp["neg_tag"])

            fl_strip_stereo = bool(fl_sp.get("strip_stereo", False))
            fl_slot_ss = fl_sp.get("slot_strip_stereo") or {}
            fl_slot_ckpt_ss = fl_sp.get("slot_ckpt_strip_stereo") or {}
            fl_inst_ov = fl_sp.get("instrument_override", None)
            ice_bf = bool(sr["iceberg_backfill"])
            if bool(cfg_c.get("iceberg_backfill_into_glacier", True)) != ice_bf:
                raise RuntimeError(
                    f"Arrangement {cid!r} combiner iceberg_backfill_into_glacier={cfg_c.get('iceberg_backfill_into_glacier')!r} "
                    f"!= stack iceberg_backfill={ice_bf!r}"
                )

            flare_slots_payload: dict[str, Any] = {}
            for slot_name, tag_list in fl_sp["slots"].items():
                if len(tag_list) != 1:
                    raise RuntimeError(
                        f"Refusing to lock arrangement {cid!r}: FLARE slot {slot_name!r} has {len(tag_list)} checkpoints "
                        "(production stage.py supports EXACTLY 1 checkpoint per slot)"
                    )
                aw = fl_sp["fl1_aw"] if slot_name == "flare_v1" else fl_sp["fl2_aw"]
                s_ckpt_ss = bool(fl_slot_ckpt_ss.get(slot_name, False))
                s_eff_ss = bool(fl_slot_ss.get(slot_name, s_ckpt_ss or fl_strip_stereo))
                flare_slots_payload[slot_name] = {
                    "adduct_weights": aw,
                    "scales": [1.0],
                    "ckpt_strip_stereo": s_ckpt_ss,
                    "strip_stereo": s_eff_ss,
                    "instrument_override": fl_inst_ov,
                    "checkpoints": [_resolve_ckpt_entry("flare", tag_list[0])],
                }

            arr_payloads.append({
                "id": cid,
                "rank_index": idx,
                "label": cid,
                "rationale": sr["rationale"],
                "with_s4": bool(sr["with_s4"]),
                "iceberg_backfill": ice_bf,
                "ranker": {
                    "key": sr["ranker_key"],
                    "preset": rk_sp["preset"],
                    "adduct_weights": PRESET_SHORT_TO_NAME[rk_sp["preset"]],
                    "combine_mode": rk_sp["combine_mode"],
                    "instrument_override": rk_sp.get("instrument_override"),
                    "scales": rk_sp.get("scales"),
                    "checkpoints": [
                        {
                            **_resolve_ckpt_entry("ranker", t),
                            "preset": rk_sp["preset"],
                            "instrument_override": rk_sp.get("instrument_override"),
                        }
                        for t in rk_sp["tags"]
                    ],
                },
                "glacier": {
                    "key": sr["glacier_key"],
                    "pos_tag": gl_sp["pos_tag"],
                    "pos_mode": gl_sp["pos_mode"],
                    "pos_checkpoint": pos_ck["path"],
                    "pos_sha256": pos_ck["sha256"],
                    "neg_tag": gl_sp["neg_tag"],
                    "neg_mode": gl_sp["neg_mode"],
                    "neg_null_energy": gl_sp["neg_null_energy"],
                    "neg_checkpoint": neg_ck["path"],
                    "neg_sha256": neg_ck["sha256"],
                },
                "flare": {
                    "key": sr["flare_key"],
                    "mode": fl_sp["mode"],
                    "flare_mode": fl_sp["mode"],
                    "flare_v1_adduct_weights": fl_sp["fl1_aw"],
                    "flare_v2_adduct_weights": fl_sp["fl2_aw"],
                    "strip_stereo": fl_strip_stereo,
                    "instrument_override": fl_inst_ov,
                    "slots": flare_slots_payload,
                },
                "iceberg": (
                    {
                        "mode": "backfill",
                        "checkpoint": str(CKPT_ICEBERG_INTEN.resolve()),
                        "sha256": IV3.file_sha256(CKPT_ICEBERG_INTEN),
                        **ICEBERG_LOCKED_SETTINGS,
                    }
                    if ice_bf
                    else None
                ),
                "combiner_method": sr["combiner_method"],
                "combiner_family": cfg_c["family"],
                "combiner_path": str(comb_p.resolve()),
                "combiner_sha256": comb_sha,
                "dev_oof_metrics": {
                    "nolib_vs_wave_d": sr["vs_wave_d"]["nolib"],
                    "noref_vs_wave_d": sr["vs_wave_d"]["noref"],
                    "stats": sr["stats"],
                },
            })

        locked_path = Path(args.dev_locked_out) if args.dev_locked_out else (out_dir / "dev_locked_v3.json")
        locked_doc = build_dev_locked_v3(arr_payloads, locked_path, verify_files_on_disk=True)
        report["dev_locked_v3_path"] = str(locked_path.resolve())
        report["dev_locked_v3"] = locked_doc
        log(f"Sealed & verified {len(arr_payloads)} arrangements -> {locked_path}")

    out_json = Path(args.out_json) if args.out_json else (out_dir / "v3_dev_ablation.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    log(f"Dev ablation complete in {report['seconds']}s -> {out_json}")
    return report


# ---------------------------------------------------------------------------------------------------
# Fast Dev-Only Pre-Shortlist K=100 Recall Check (Enveda 171 + TIMS Bench 17 = 188 mols, 0 CASMI!)
# ---------------------------------------------------------------------------------------------------

def run_shortlist_recall_check(
    ranker_v3_ckpts: dict[str, Path],
    *,
    out_json: Path | None = None,
    device: str = "auto",
    processes: int = 8,
    threads: int = 8,
    k_shortlist: int = 100,
) -> dict[str, Any]:
    """Fast local dev-only (`enveda_natural_products` + `timsbench_plant_standards`, 188 mols) K=100 shortlist recall check."""
    assert_no_casmi(SHORTLIST_RECALL_DATASETS)
    if not ranker_v3_ckpts:
        raise ValueError("--check-shortlist-recall requires at least one --ranker TAG=PATH checkpoint")
    t0 = time.monotonic()
    log(f"=== Dev-Only Pre-Shortlist K={k_shortlist} Recall Check on {SHORTLIST_RECALL_DATASETS} (0 CASMI) ===")

    rankers = {tag: contrastive.Ranker(p, threads=threads, device=device, log=log) for tag, p in ranker_v3_ckpts.items()}
    r3_tags = list(rankers.keys())
    per_ds: dict[str, Any] = {}
    agg_hits: dict[str, int] = {}
    agg_total = 0

    for ds in SHORTLIST_RECALL_DATASETS:
        tree = EVAL_RUNS / ds / "up_to_3_spectra"
        cand_dir = tree / "formula_to_isomer"
        spec_p = tree / "spectra" / "spectra.parquet"
        mols = sorted(pq.read_table(cand_dir / "molecules.parquet", columns=["molecule_id"]).column("molecule_id").to_pylist())
        n_mol = len(mols)
        accepted = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()

        t = pq.read_table(cand_dir / "candidates.parquet", columns=stage.CANDIDATE_COLUMNS)
        fm = pc.index_in(t.column("molecule_id"), value_set=pa.array(mols, pa.string())).to_numpy().astype(np.int64)
        fk = t.column("key").combine_chunks().cast(pa.string())
        fki = pc.dictionary_encode(fk).indices.to_numpy().astype(np.int64)
        _, first = np.unique(fm * (int(fki.max()) + 1 if len(fki) else 1) + fki, return_index=True)
        rows = np.sort(first)
        mol = fm[rows]
        col = {c: t.column(c).to_numpy(zero_copy_only=False)[rows] for c in stage.CANDIDATE_COLUMNS if c not in ("molecule_id", "key")}
        keys = fk.take(pa.array(rows))
        keys_np = keys.to_numpy(zero_copy_only=False)
        del t, fm, fk, fki

        cfg = combiner.configure(DEFAULT_SET, mols, score.Q, log=lambda *a: None)
        ann = score.annotated(col)
        np_vals, _ = structure_prior.resolve_np_scores(
            cand_dir / "candidates.parquet", rows, keys=keys, np_scores=None, processes=processes,
            smiles_loader=lambda idx: stage.smiles_of(cand_dir / "candidates.parquet", idx),
        )
        share = structure_prior.share_spread(mol, ann, np_vals, float(cfg.weights["np_annotated"]), float(cfg.weights["np_pubchem_only"]))
        fl = annotation_kind.flagged(col)
        flag_np = annotation_kind.spread(ann, fl, float(cfg.weights["npflag"]))
        ob = annotation_kind.obtainable(keys, OBTAINABLE_PATH)
        flag_obt = annotation_kind.spread(ann, ob, float(cfg.weights["npobt"]))

        # Baseline ens4 cosines from read-only caches
        c_a = cosine_cache.Cache(COSINE_DIRS_DEV["v2v2_A"] / ds).combine("formate_equal", pooling="weighted-mean")[rows]
        c_b = cosine_cache.Cache(COSINE_DIRS_DEV["v2v2_B"] / ds).combine("formate_equal", pooling="weighted-mean")[rows]
        c_s67 = cosine_cache.Cache(COSINE_DIRS_DEV["sim67"] / ds).combine("formate_equal", pooling="weighted-mean")[rows]
        c_f30 = cosine_cache.Cache(COSINE_DIRS_DEV["final30B"] / ds).combine("formate_equal", pooling="weighted-mean")[rows]
        ens4_parts = [c_a, c_b, c_s67, c_f30]

        # Score Ranker v3 checkpoints on ALL candidates of this dev dataset (shared HybridWorkers pass!)
        spec_r = stage.read_spectra(spec_p, mols, ranker_columns=True)
        smis = stage.smiles_of(cand_dir / "candidates.parquet", rows).astype(str).tolist()
        uniq_s = sorted(set(smis))
        s2i = {s: i for i, s in enumerate(uniq_s)}
        kc = np.fromiter((s2i[s] for s in smis), dtype=np.int64, count=len(smis))
        r3_fe_res = contrastive.cosines_of_several(
            [rankers[t] for t in r3_tags], mol, kc, lambda codes: [uniq_s[int(x)] for x in codes],
            spec_r, n_mol, weights="formate_equal", processes=processes, log=log,
        )
        r3_fe_parts = [x["cosine"] for x in r3_fe_res]
        r3_ma_res = contrastive.cosines_of_several(
            [rankers[t] for t in r3_tags], mol, kc, lambda codes: [uniq_s[int(x)] for x in codes],
            spec_r, n_mol, weights="multi_adduct", processes=processes, log=log,
        )
        r3_ma_parts = [x["cosine"] for x in r3_ma_res]

        is_ans = np.array([keys_np[i] in accepted.get(mols[mol[i]], ()) for i in range(len(mol))], dtype=bool)
        sw = cfg.shortlist_weights
        configs: list[tuple[str, np.ndarray, np.ndarray]] = [
            ("ens4_mean_base", scorers.combine_checkpoint_cosines(ens4_parts, mol, mode="mean"), share),
            ("ens4_mean_s4prior", scorers.combine_checkpoint_cosines(ens4_parts, mol, mode="mean"), share * flag_np * flag_obt),
            ("ens4_zmean_s4prior", scorers.combine_checkpoint_cosines(ens4_parts, mol, mode="zscore_mean"), share * flag_np * flag_obt),
            ("r3_fe_zmean_s4prior", scorers.combine_checkpoint_cosines(r3_fe_parts, mol, mode="zscore_mean") if len(r3_fe_parts) > 1 else r3_fe_parts[0], share * flag_np * flag_obt),
            ("r3_ma_zmean_s4prior", scorers.combine_checkpoint_cosines(r3_ma_parts, mol, mode="zscore_mean") if len(r3_ma_parts) > 1 else r3_ma_parts[0], share * flag_np * flag_obt),
            ("r3_fe_ens4_zmean_s4prior", scorers.combine_checkpoint_cosines(r3_fe_parts + ens4_parts, mol, mode="zscore_mean"), share * flag_np * flag_obt),
        ]

        ds_res: dict[str, Any] = {"n_molecules": n_mol, "n_candidates": int(len(rows)), "variants": {}}
        for cname, raw_cos, sp_v in configs:
            cos_f, _, _ = scorers.fill_missing_cosines(raw_cos, mol, n_mol)
            s1 = score.terms(
                ann, mol, col["formula_llr"], col["pmid_count"], col["patent_count"],
                sw["a"], sw["lambda"], score.Q, n_mol, cosine=cos_f, b=sw["b"],
                n_taxa=col["n_taxa"], organism=0.0, spread=sp_v,
            )["score"]
            sl_r = shortlist.rows(mol, s1, col["formula_rank"], int(k_shortlist))
            in_sl = np.zeros(len(mol), dtype=bool)
            in_sl[sl_r] = True
            hits = int((np.bincount(mol[in_sl & is_ans], minlength=n_mol) > 0).sum())
            ds_res["variants"][cname] = {"hits": hits, "recall": round(hits / max(n_mol, 1), 4)}
            agg_hits[cname] = agg_hits.get(cname, 0) + hits
        agg_total += n_mol
        per_ds[ds] = ds_res
        log(f"  [{ds}] n={n_mol}: " + " | ".join(f"{k}={v['recall']:.4f}({v['hits']})" for k, v in ds_res["variants"].items()))

    report = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "strict_dev_only": True,
        "casmi_read": False,
        "k_shortlist": int(k_shortlist),
        "rankers": {t: str(p.resolve()) for t, p in ranker_v3_ckpts.items()},
        "datasets": per_ds,
        "pooled_188": {
            k: {"n": agg_total, "hits": h, "recall": round(h / max(agg_total, 1), 4)}
            for k, h in agg_hits.items()
        },
        "seconds": round(time.monotonic() - t0, 1),
    }
    if out_json is not None:
        out_json = Path(out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2) + "\n")
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Track v3 Dev Folds 0-4 Ablation, Combiner v3 CV, Top-3 Sealing, and Shortlist Recall")
    ap.add_argument("--v3-scores-dir", action="append", default=[], help="Directory containing v3 score parquets (repeatable for incremental runs)")
    ap.add_argument("--ckpt-map", action="append", default=[], help="Optional TAG=/local/path/ckpt.pt override (repeatable)")
    ap.add_argument("--exclude-ranker-v3", action="store_true", help="Ignore ranker_v3_scores.parquet in --v3-scores-dir (keep legacy ens4 only)")
    ap.add_argument("--exclude-glacier-v3", action="store_true", help="Ignore glacier_v3_scores.parquet in --v3-scores-dir (keep legacy GLACIER v2 only)")
    ap.add_argument("--out-dir", default=str(V3_OUT_DEFAULT), help="Output directory for combiner_v3 JSONs & dev_locked_v3.json")
    ap.add_argument("--out-json", default=None, help="Output ablation JSON path")
    ap.add_argument("--dev-locked-out", default=None, help="Explicit output path for dev_locked_v3.json")
    ap.add_argument("--lock-top3", action="store_true", help="Seal Top-3 distinct arrangements into dev_locked_v3.json")
    ap.add_argument("--lock-ids", default=None, help="Optional comma-separated 1..3 stack IDs to lock instead of auto-selection")
    ap.add_argument("--skip-e180-lib", action="store_true", help="Skip computing e180 high_gate library cache (use SETRANK_DEV_CACHE lib columns)")
    ap.add_argument("--check-shortlist-recall", action="store_true", help="Run fast local dev-only (Enveda+TIMS Bench, 188 mols) K=100 shortlist recall check")
    ap.add_argument("--ranker", action="append", default=[], help="TAG=/path/to/ranker_v3.pt (for --check-shortlist-recall)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--processes", type=int, default=8)
    ap.add_argument("--threads", type=int, default=8)
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.check_shortlist_recall:
        ckpts = IV3.parse_tag_paths(args.ranker, "--ranker")
        out_p = Path(args.out_json) if args.out_json else (Path(args.out_dir) / "shortlist_recall_dev188.json")
        run_shortlist_recall_check(
            ckpts, out_json=out_p, device=args.device, processes=int(args.processes), threads=int(args.threads),
        )
        return
    if not args.v3_scores_dir:
        raise SystemExit("Must pass at least one --v3-scores-dir (or --check-shortlist-recall)")
    run_dev_ablation_and_lock(args)


if __name__ == "__main__":
    main()
