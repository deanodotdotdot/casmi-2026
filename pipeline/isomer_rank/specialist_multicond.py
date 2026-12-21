"""Multi-Condition Database Episode Specialist & Tier Calibration (`specialist_multicond.py`).

Implements LocalIsomerSpecialist v3 trained and tier-calibrated over a 5-condition mixture of
database states per training molecule:
  1. `lao` (`Class 3A`): answer deleted only (`regime="tier3a"`).
  2. `lao_nearest_parent_out`: answer + highest-`parent_modcos` surviving parent deleted.
  3. `cluster_out_072` (`Class 3B`): answer + all Morgan-2048 `T >= 0.72` congeners deleted,
     with shortlist & priors recomputed cleanly and `strict_tier3b=True` parent filtering.
  4. `cluster_out_065`: deeper scaffold-novel deletion (`T >= 0.65`, `strict_tier3b=True`).
  5. `class2b_masked_indb` (`Class 2B` negative control): true answer stays in shortlist with
     curated DB annotation flags masked (`PubChem-only` prior regime, exact shortlist recompute),
     and `y_gen = 0` for all novel candidates so the specialist learns NOT to displace unannotated
     in-DB answers at Places 1-3.

Hard invariants:
  - Pure zero-prior spectral & provenance features (ZERO DB prior, ZERO NP_Score on generated rows).
  - Un-aliased source provenance (`is_p59_pred`, `is_mmp`, `is_2hop`, `is_formula_rescue`, etc.),
    `parent_modcos_pool_z`, `n_distinct_parent_scaffolds`, and optional shortlist-z-scored `W13-C1`
    known-shortlist context features (computed strictly via `scorer._zscore_1d` over each molecule's
    recomputed shortlist, NEVER all-candidate parquet z-scores).
  - Strict monotone `+1` constraints on positive spectral/evidence features in both Logistic and HGBR.
  - Pure-NumPy JSON export (`monotone_logistic.json` + `monotone_hgbr.json`, `max_abs_diff <= 1e-12`,
    zero `.joblib` or pickle files).
  - Strict `IK14` + `T >= 0.72` congener cluster-disjoint 5-fold nested OOF.
  - `H_top1 == 0.0000` guard on in-DB / Class 2B episodes.
  - Zero imports from `pipeline.results.*` or `legacy-pipeline/`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.isomer_rank import combiner
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import score as rank_score
from pipeline.subformula_ranker import scorer as SR_SCORER

# ---------------------------------------------------------------------------
# Condition & Feature Schema Definitions
# ---------------------------------------------------------------------------

CONDITION_NAMES: tuple[str, ...] = (
    "lao",
    "lao_nearest_parent_out",
    "cluster_out_072",
    "cluster_out_065",
    "class2b_masked_indb",
)

FEATURE_SCHEMA_V3 = "v3_multicond"
FEATURE_SCHEMA_V3_W13C1 = "v3_multicond_w13c1"
HGBR_MULTICOND_JSON_SCHEMA = "multicond_specialist_hgbr/v1"
LOGIT_MULTICOND_JSON_SCHEMA = "multicond_specialist_logit/v1"
RECORD_MULTICOND_JSON_SCHEMA = "multicond_specialist_record/v1"

SPECIALIST_FEATURES_V3_EXTRA: tuple[str, ...] = (
    # Un-aliased Reach v2+ source provenance
    "has_glyco_parent",
    "has_glyco_core",
    "has_mmp_parent",
    "has_mmp_seed",
    "log1p_mmp_count",
    "is_p59_pred",
    "is_mmp",
    "is_2hop",
    "is_formula_rescue",
    # Pure-spectral margins vs top-2/top-3 knowns and within-pool context
    "sp_minus_rank2k",
    "sp_minus_rank3k",
    "flare2_vs_pool_second",
    "parent_modcos_pool_z",
    "n_distinct_parent_scaffolds",
    "n_routes_vs_pool_max",
    # Pure-spectral known-shortlist shape (zero DB prior; signals Class 2B unannotated answer)
    "known_top1_minus_maxk_sp",
    "known_sp_top1_minus_rank2",
    "known_sp_max_minus_med",
)

SPECIALIST_FEATURES_V3: tuple[str, ...] = LIR.SPECIALIST_FEATURES + SPECIALIST_FEATURES_V3_EXTRA

W13C1_KNOWN_CONTEXT_FEATURES: tuple[str, ...] = (
    "known_max_w13c1_h2",
    "known_top1_w13c1_z_h2",
    "known_top1_w13c1_z_h1_bce",
    "known_rank23_max_w13c1_z_h2",
    "known_top1_minus_max_w13c1_h2",
    "known_max_w13c1_h1_bce",
)

SPECIALIST_FEATURES_V3_W13C1: tuple[str, ...] = SPECIALIST_FEATURES_V3 + W13C1_KNOWN_CONTEXT_FEATURES

MONOTONE_POS_FEATURES_V3: frozenset[str] = LIR.MONOTONE_POS_FEATURES | frozenset({
    "log1p_mmp_count",
    "sp_minus_rank2k",
    "sp_minus_rank3k",
    "flare2_vs_pool_second",
    "parent_modcos_pool_z",
    "n_routes_vs_pool_max",
})

# Known-shortlist W13-C1 features describe the strength of the KNOWN shortlist (not the novel row),
# so their sign is unconstrained (0); higher known W13-C1 match can lower novel admission probability.
MONOTONE_POS_FEATURES_V3_W13C1: frozenset[str] = MONOTONE_POS_FEATURES_V3

FEATURES_BY_SCHEMA: dict[str, tuple[str, ...]] = {
    FEATURE_SCHEMA_V3: SPECIALIST_FEATURES_V3,
    FEATURE_SCHEMA_V3_W13C1: SPECIALIST_FEATURES_V3_W13C1,
}

MONOTONE_BY_SCHEMA: dict[str, frozenset[str]] = {
    FEATURE_SCHEMA_V3: MONOTONE_POS_FEATURES_V3,
    FEATURE_SCHEMA_V3_W13C1: MONOTONE_POS_FEATURES_V3_W13C1,
}


def check_schema(schema: str) -> str:
    if schema not in FEATURES_BY_SCHEMA:
        raise ValueError(f"Unknown multicond schema {schema!r}; expected one of {sorted(FEATURES_BY_SCHEMA)}")
    return schema


def schema_of_features(features: Sequence[str]) -> str:
    feats = tuple(features)
    for name, tup in FEATURES_BY_SCHEMA.items():
        if feats == tup:
            return name
    raise ValueError("Feature list matches no known multicond specialist schema")


def monotone_constraints_vector(schema: str = FEATURE_SCHEMA_V3) -> list[int]:
    check_schema(schema)
    mono = MONOTONE_BY_SCHEMA[schema]
    return [1 if f in mono else 0 for f in FEATURES_BY_SCHEMA[schema]]


def _safe_float(v: Any, default: float = 0.0) -> float:
    if v is None:
        return default
    try:
        fv = float(v)
        return fv if math.isfinite(fv) else default
    except (TypeError, ValueError):
        return default


def _inv_rank_desc(arr: np.ndarray) -> np.ndarray:
    n = len(arr)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    order = np.argsort(-arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(1, n + 1, dtype=np.float64)
    return 1.0 / ranks


def _pool_max_and_second(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(arr)
    if n == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    if n == 1:
        return np.zeros(1, dtype=np.float64), np.zeros(1, dtype=np.float64)
    order = np.argsort(-arr, kind="mergesort")
    top1 = float(arr[order[0]])
    top2 = float(arr[order[1]])
    vs_max = arr - top1
    vs_sec = np.where(np.arange(n) == order[0], arr - top2, arr - top1)
    return vs_max, vs_sec


def _parse_sources(raw: Any) -> set[str]:
    if raw is None:
        return set()
    if isinstance(raw, str):
        return {tok.strip().lower() for tok in raw.split(",") if tok.strip()}
    try:
        return {str(tok).strip().lower() for tok in raw if str(tok).strip()}
    except TypeError:
        return set()


# ---------------------------------------------------------------------------
# Known-Shortlist Context (Pure Zero-Prior Spectral + Optional Shortlist W13-C1)
# ---------------------------------------------------------------------------

def build_known_context(
    known_rows: Sequence[Mapping[str, Any]],
    *,
    shortlist_df: pd.DataFrame | None = None,
    include_w13c1: bool = False,
) -> dict[str, float]:
    """Build pure zero-prior spectral known context + optional shortlist-z-scored W13-C1 context.

    CRITICAL (T05 invariant): When `include_w13c1=True`, `z_h2` and `z_h1_bce` are ALWAYS computed
    from raw `w13c1_h2` and `w13c1_h1_bce` strictly over `shortlist_df` (where `in_shortlist==True`)
    using `SR_SCORER._zscore_1d`, NEVER from all-candidate parquet `z_h2`/`z_h1_bce`.
    """
    k_sp = [LIR.known_pure_sp_plus_f(r) for r in known_rows]
    k_sp_fin = [x for x in k_sp if math.isfinite(x)]
    max_k = max(k_sp_fin) if k_sp_fin else 0.0
    top1_k = k_sp[0] if (k_sp and math.isfinite(k_sp[0])) else max_k
    top5_k = float(np.mean(k_sp_fin[:5])) if k_sp_fin else max_k
    med_k = float(np.median(k_sp_fin)) if k_sp_fin else max_k
    rk_ctx = LIR.known_rank_context(k_sp_fin)

    def _max_col(col: str) -> float:
        vals = [_safe_float(r.get(col), float("nan")) for r in known_rows]
        fin = [v for v in vals if math.isfinite(v)]
        if fin:
            return max(fin)
        if shortlist_df is not None and col in shortlist_df.columns and not shortlist_df.empty:
            arr = shortlist_df[col].to_numpy(dtype=np.float64)
            arr = arr[np.isfinite(arr)]
            if len(arr):
                return float(np.max(arr))
        return 0.0

    ctx: dict[str, float] = {
        "max_known_sp": float(max_k),
        "top1_known_sp": float(top1_k),
        "top5_known_sp": float(top5_k),
        "med_known_sp": float(med_k),
        "max_known_glacier_v2": _max_col("glacier_v2"),
        "max_known_ranker_z": _max_col("cos_ens4"),
        "max_known_flare_v1": _max_col("flare_v1"),
        "max_known_flare_v2": _max_col("flare_v2"),
        **rk_ctx,
    }

    if include_w13c1:
        w13 = compute_shortlist_w13c1_context(known_rows, shortlist_df)
        ctx.update(w13)
    return ctx


def compute_shortlist_w13c1_context(
    known_rows: Sequence[Mapping[str, Any]],
    shortlist_df: pd.DataFrame | None,
) -> dict[str, float]:
    """Compute W13-C1 known-shortlist context strictly from raw `h2`/`h1_bce` z-scored on shortlist."""
    defaults = {k: 0.0 for k in W13C1_KNOWN_CONTEXT_FEATURES}
    if shortlist_df is None or shortlist_df.empty:
        return defaults
    if "w13c1_h2" not in shortlist_df.columns or "w13c1_h1_bce" not in shortlist_df.columns:
        return defaults

    sl_mask = (
        shortlist_df["in_shortlist"].to_numpy(dtype=bool)
        if "in_shortlist" in shortlist_df.columns
        else np.ones(len(shortlist_df), dtype=bool)
    )
    if int(sl_mask.sum()) < 2:
        return defaults

    sub = shortlist_df.loc[sl_mask]
    h2_raw = sub["w13c1_h2"].to_numpy(dtype=np.float64)
    h1_raw = sub["w13c1_h1_bce"].to_numpy(dtype=np.float64)
    if not (np.isfinite(h2_raw).any() or np.isfinite(h1_raw).any()):
        return defaults

    # Strictly z-score over THIS molecule's recomputed shortlist (`scorer.py:97-108`)
    z_h2 = SR_SCORER._zscore_1d(h2_raw)
    z_h1 = SR_SCORER._zscore_1d(h1_raw)
    keys = sub["key"].astype(str).tolist()
    by_key: dict[str, tuple[float, float, float, float]] = {
        k: (float(h2_raw[i]), float(h1_raw[i]), float(z_h2[i]), float(z_h1[i]))
        for i, k in enumerate(keys)
    }

    fin_h2 = h2_raw[np.isfinite(h2_raw)]
    fin_h1 = h1_raw[np.isfinite(h1_raw)]
    max_h2 = float(np.max(fin_h2)) if len(fin_h2) else 0.0
    max_h1 = float(np.max(fin_h1)) if len(fin_h1) else 0.0

    top1_h2 = max_h2
    top1_z_h2 = 0.0
    top1_z_h1 = 0.0
    if known_rows:
        k0 = str(known_rows[0]["key"])
        hit0 = by_key.get(k0)
        if hit0 is not None:
            top1_h2 = hit0[0] if math.isfinite(hit0[0]) else max_h2
            top1_z_h2 = hit0[2]
            top1_z_h1 = hit0[3]

    r23_z_h2_vals: list[float] = []
    for r in known_rows[1:3]:
        hit = by_key.get(str(r["key"]))
        if hit is not None:
            r23_z_h2_vals.append(hit[2])
    rank23_max_z_h2 = max(r23_z_h2_vals) if r23_z_h2_vals else top1_z_h2

    return {
        "known_max_w13c1_h2": max_h2,
        "known_top1_w13c1_z_h2": top1_z_h2,
        "known_top1_w13c1_z_h1_bce": top1_z_h1,
        "known_rank23_max_w13c1_z_h2": rank23_max_z_h2,
        "known_top1_minus_max_w13c1_h2": float(top1_h2 - max_h2),
        "known_max_w13c1_h1_bce": max_h1,
    }


# ---------------------------------------------------------------------------
# Feature Extraction (`v3_multicond` & `v3_multicond_w13c1`)
# ---------------------------------------------------------------------------

def count_distinct_parent_scaffolds(
    novel_rows: Sequence[Mapping[str, Any]],
    *,
    parent_smiles_map: Mapping[str, str] | None = None,
    murcko_cache: dict[str, str] | None = None,
) -> int:
    """Count distinct generic Murcko scaffolds (or parent keys if acyclic/unmapped) in a pool."""
    scaffolds: set[str] = set()
    mcache = murcko_cache if murcko_cache is not None else {}
    psmap = parent_smiles_map or {}
    for r in novel_rows:
        pk = str(r.get("best_parent_key") or r.get("parent_key") or "").strip()
        if not pk:
            continue
        smi = str(r.get("best_parent_smiles") or psmap.get(pk) or "").strip()
        if smi:
            scaf = mcache.get(smi)
            if scaf is None:
                scaf = BAD.generic_murcko_scaffold(smi)
                mcache[smi] = scaf
            scaffolds.add(scaf if scaf else f"KEY:{pk}")
        else:
            scaffolds.add(f"KEY:{pk}")
    return len(scaffolds)


def extract_multicond_features(
    novel_rows: Sequence[Mapping[str, Any]],
    known_ctx: Mapping[str, float],
    *,
    schema: str = FEATURE_SCHEMA_V3,
    parent_smiles_map: Mapping[str, str] | None = None,
    murcko_cache: dict[str, str] | None = None,
) -> np.ndarray:
    """Extract zero-prior local-isomer specialist v3 features for one molecule's generated pool."""
    check_schema(schema)
    n = len(novel_rows)
    n_feats = len(FEATURES_BY_SCHEMA[schema])
    if n == 0:
        return np.zeros((0, n_feats), dtype=np.float64)

    sp = np.array([_safe_float(r.get("sp_plus_f"), 0.0) for r in novel_rows], dtype=np.float64)
    rk = np.array([_safe_float(r.get("ranker_z", r.get("rk_v", 0.0)), 0.0) for r in novel_rows], dtype=np.float64)
    gl = np.array([_safe_float(r.get("glacier_v2"), 0.0) for r in novel_rows], dtype=np.float64)
    f1_raw = np.array([_safe_float(r.get("flare_v1"), float("nan")) for r in novel_rows], dtype=np.float64)
    f2 = np.array([_safe_float(r.get("flare_v2"), 0.0) for r in novel_rows], dtype=np.float64)
    f1_absent = not np.isfinite(f1_raw).any()
    f1 = f2.copy() if f1_absent else np.where(np.isfinite(f1_raw), f1_raw, 0.0)
    ice_raw = np.array([_safe_float(r.get("iceberg_bf"), float("nan")) for r in novel_rows], dtype=np.float64)
    has_ice = np.isfinite(ice_raw).astype(np.float64)
    ice_fill = np.where(np.isfinite(ice_raw), ice_raw, 0.0)

    ens4_mat = np.column_stack([rk, gl, f1, f2])
    ens4_min = np.min(ens4_mat, axis=1)
    ens4_std = np.std(ens4_mat, axis=1)

    max_k = _safe_float(known_ctx.get("max_known_sp"), 0.0)
    top5_k = _safe_float(known_ctx.get("top5_known_sp"), max_k)
    med_k = _safe_float(known_ctx.get("med_known_sp"), max_k)
    top1_k = _safe_float(known_ctx.get("top1_known_sp"), max_k)
    rank2_k = _safe_float(known_ctx.get("rank2_known_sp"), top1_k)
    rank3_k = _safe_float(known_ctx.get("rank3_known_sp"), rank2_k)
    max_gl_k = _safe_float(known_ctx.get("max_known_glacier_v2"), 0.0)
    max_rk_k = _safe_float(known_ctx.get("max_known_ranker_z"), 0.0)
    max_f2_k = _safe_float(known_ctx.get("max_known_flare_v2"), 0.0)
    if f1_absent and "max_known_flare_v1" in known_ctx:
        max_f1_k = max_f2_k
    else:
        max_f1_k = _safe_float(known_ctx.get("max_known_flare_v1"), 0.0)

    sp_minus_maxk = sp - max_k
    sp_minus_top5 = sp - top5_k
    sp_minus_medk = sp - med_k
    sp_minus_top1k = sp - top1_k
    sp_minus_rank2k = sp - rank2_k
    sp_minus_rank3k = sp - rank3_k
    gl_minus_maxk = gl - max_gl_k
    rk_minus_maxk = rk - max_rk_k
    f1_minus_maxk = f1 - max_f1_k
    f2_minus_maxk = f2 - max_f2_k
    n_beat = (
        (gl_minus_maxk > 0.0).astype(np.float64)
        + (rk_minus_maxk > 0.0).astype(np.float64)
        + (f1_minus_maxk > 0.0).astype(np.float64)
        + (f2_minus_maxk > 0.0).astype(np.float64)
    )

    pool_log_size = np.full(n, math.log1p(float(n)), dtype=np.float64)
    sp_vs_max, sp_vs_sec = _pool_max_and_second(sp)
    sp_sd = float(np.std(sp))
    sp_z = (sp - float(np.mean(sp))) / sp_sd if sp_sd > 1e-8 else np.zeros(n, dtype=np.float64)
    gl_vs_max, gl_vs_sec = _pool_max_and_second(gl)
    rk_vs_max, rk_vs_sec = _pool_max_and_second(rk)
    f1_vs_max, _ = _pool_max_and_second(f1)
    f2_vs_max, f2_vs_sec = _pool_max_and_second(f2)
    mc = np.array([_safe_float(r.get("parent_modcos"), 0.0) for r in novel_rows], dtype=np.float64)
    mc_vs_max, _ = _pool_max_and_second(mc)
    mc_sd = float(np.std(mc))
    mc_pool_z = (mc - float(np.mean(mc))) / mc_sd if mc_sd > 1e-8 else np.zeros(n, dtype=np.float64)

    inv_r_sp = _inv_rank_desc(sp)
    inv_r_gl = _inv_rank_desc(gl)
    inv_r_rk = _inv_rank_desc(rk)

    # Strictly UN-ALIASED source provenance
    src_sets = [_parse_sources(r.get("sources")) for r in novel_rows]
    has_v1 = np.array([1.0 if bool(r.get("has_vnp1", False)) else 0.0 for r in novel_rows], dtype=np.float64)
    has_v2 = np.array([1.0 if bool(r.get("has_vnp2", False)) else 0.0 for r in novel_rows], dtype=np.float64)
    has_rg = np.array([1.0 if bool(r.get("has_regio", False)) else 0.0 for r in novel_rows], dtype=np.float64)
    has_gp = np.array([1.0 if bool(r.get("has_glyco_parent", False)) else 0.0 for r in novel_rows], dtype=np.float64)
    has_gc = np.array([1.0 if bool(r.get("has_glyco_core", False)) else 0.0 for r in novel_rows], dtype=np.float64)
    has_mp = np.array([1.0 if bool(r.get("has_mmp_parent", False)) else 0.0 for r in novel_rows], dtype=np.float64)
    has_ms = np.array([1.0 if bool(r.get("has_mmp_seed", False)) else 0.0 for r in novel_rows], dtype=np.float64)
    is_p59 = np.array([
        1.0 if (bool(r.get("is_p59_pred", False)) or bool(r.get("has_p59_pred", False)) or any("p59" in s or "predicted_parent" in s for s in ss)) else 0.0
        for r, ss in zip(novel_rows, src_sets)
    ], dtype=np.float64)
    is_mmp = ((has_mp > 0.5) | (has_ms > 0.5)).astype(np.float64)
    is_2hop = (has_v2 > 0.5).astype(np.float64)
    is_fr = np.array([
        1.0 if (bool(r.get("is_formula_rescue", False)) or bool(r.get("has_formula_rescue", False)) or any("formula_rescue" in s for s in ss)) else 0.0
        for r, ss in zip(novel_rows, src_sets)
    ], dtype=np.float64)

    n_src = has_v1 + has_v2 + has_rg + has_gp + has_gc + has_mp + has_ms + is_p59 + is_fr
    multi_src = (n_src >= 2.0).astype(np.float64)
    log_nmp = np.array([
        math.log1p(max(0.0, _safe_float(r.get("parent_n_matched"), _safe_float(r.get("matched_peaks"), 0.0))))
        for r in novel_rows
    ], dtype=np.float64)
    log_nrt = np.array([math.log1p(max(1.0, _safe_float(r.get("n_routes"), 1.0))) for r in novel_rows], dtype=np.float64)
    nrt_vs_max, _ = _pool_max_and_second(log_nrt)
    inv_seed = np.array([
        0.0
        if _safe_float(r.get("min_seed_rank"), _safe_float(r.get("seed_rank"), 99.0)) >= 50.0
        else 1.0 / max(1.0, _safe_float(r.get("min_seed_rank"), _safe_float(r.get("seed_rank"), 99.0)))
        for r in novel_rows
    ], dtype=np.float64)
    is_paired = np.array([1.0 if str(r.get("regio_subfamily", "")) == "paired_fg_swap" else 0.0 for r in novel_rows], dtype=np.float64)
    log_mmp = np.array([math.log1p(max(0.0, _safe_float(r.get("mmp_count"), 0.0))) for r in novel_rows], dtype=np.float64)

    n_scaf = float(count_distinct_parent_scaffolds(novel_rows, parent_smiles_map=parent_smiles_map, murcko_cache=murcko_cache))
    n_scaf_arr = np.full(n, math.log1p(n_scaf), dtype=np.float64)

    known_top1_minus_maxk_sp = np.full(n, top1_k - max_k, dtype=np.float64)
    known_sp_top1_minus_rank2 = np.full(n, top1_k - rank2_k, dtype=np.float64)
    known_sp_max_minus_med = np.full(n, max_k - med_k, dtype=np.float64)

    cols = [
        # 42 v1 positions (un-aliased has_v1/has_rg)
        sp, rk, gl, f1, f2, ens4_min, ens4_std, has_ice, ice_fill,
        sp_minus_maxk, sp_minus_top5, sp_minus_medk, sp_minus_top1k,
        gl_minus_maxk, rk_minus_maxk, f1_minus_maxk, f2_minus_maxk, n_beat,
        pool_log_size, sp_vs_max, sp_vs_sec, sp_z,
        gl_vs_max, gl_vs_sec, rk_vs_max, rk_vs_sec,
        f1_vs_max, f2_vs_max, mc_vs_max,
        inv_r_sp, inv_r_gl, inv_r_rk,
        has_v1, has_v2, has_rg, n_src, multi_src,
        mc, log_nmp, log_nrt, inv_seed, is_paired,
        # 18 v3 extras
        has_gp, has_gc, has_mp, has_ms, log_mmp,
        is_p59, is_mmp, is_2hop, is_fr,
        sp_minus_rank2k, sp_minus_rank3k, f2_vs_sec,
        mc_pool_z, n_scaf_arr, nrt_vs_max,
        known_top1_minus_maxk_sp, known_sp_top1_minus_rank2, known_sp_max_minus_med,
    ]

    if schema == FEATURE_SCHEMA_V3_W13C1:
        for fname in W13C1_KNOWN_CONTEXT_FEATURES:
            cols.append(np.full(n, _safe_float(known_ctx.get(fname), 0.0), dtype=np.float64))

    X = np.column_stack(cols)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


# ---------------------------------------------------------------------------
# 5-Condition Database Episode Generator
# ---------------------------------------------------------------------------

@dataclass
class EpisodeRecord:
    """One database-condition training/calibration episode for a single molecule."""
    dataset: str
    molecule_id: str
    cluster_id: str
    condition: str
    truth_keys: frozenset[str]
    known_rows: list[dict[str, Any]]
    novel_rows: list[dict[str, Any]]
    known_ctx: dict[str, float]
    y_gen: np.ndarray
    is_indb_negative: bool


def _rank_known_rows(
    df_m: pd.DataFrame,
    molecule_id: str,
    *,
    top_k: int = LIR.CUT,
) -> tuple[list[dict[str, Any]], dict[int, tuple[float, int]], tuple[float, int]]:
    """Rank known candidates by `tot_base` (and `formula_rank` tie-break) into top-`top_k` rows."""
    if df_m.empty:
        return [], {}, (0.0, 1)
    tot = df_m["tot_base"].to_numpy(dtype=np.float64)
    frank = df_m["formula_rank"].to_numpy(dtype=np.int32)
    mol0 = np.zeros(len(df_m), dtype=np.int64)
    lib_m = np.full(len(df_m), np.nan, dtype=np.float64)
    cut_m = np.full(len(df_m), 1.0, dtype=np.float64)
    perm, prom = rank_score.order(mol0, np.nan_to_num(tot, nan=-1e9), frank, lib_m, cut_m)
    top_perm = perm[:top_k]
    sp_f = df_m["sp_plus_f"].to_numpy(dtype=np.float64)
    f_arr = df_m["formula"].to_numpy(dtype=np.float64)
    fk_arr = df_m["formula_key"].to_numpy(dtype=np.uint64)
    pr_arr = df_m["prior"].to_numpy(dtype=np.float64)
    gl_arr = df_m["glacier_v2"].to_numpy(dtype=np.float64) if "glacier_v2" in df_m.columns else np.full(len(df_m), np.nan)
    rk_arr = df_m["cos_ens4"].to_numpy(dtype=np.float64) if "cos_ens4" in df_m.columns else np.full(len(df_m), np.nan)
    f1_arr = df_m["flare_v1"].to_numpy(dtype=np.float64) if "flare_v1" in df_m.columns else np.full(len(df_m), np.nan)
    f2_arr = df_m["flare_v2"].to_numpy(dtype=np.float64) if "flare_v2" in df_m.columns else np.full(len(df_m), np.nan)

    known_rows: list[dict[str, Any]] = []
    fk_to_f: dict[int, tuple[float, int]] = {}
    for rnk, idx in enumerate(top_perm, start=1):
        ii = int(idx)
        fki = int(fk_arr[ii])
        if fki not in fk_to_f:
            fk_to_f[fki] = (float(f_arr[ii]), int(frank[ii]))
        known_rows.append({
            "molecule_id": molecule_id,
            "key": str(df_m["key"].iat[ii]),
            "rank": rnk,
            "score": float(tot[ii]),
            "sp_plus_f": float(sp_f[ii]),
            "prior": float(pr_arr[ii]),
            "formula_key": fki,
            "formula_rank": int(frank[ii]),
            "promoted": bool(prom[ii]),
            "is_generated": False,
            "source": "index",
            "glacier_v2": float(gl_arr[ii]),
            "cos_ens4": float(rk_arr[ii]),
            "flare_v1": float(f1_arr[ii]),
            "flare_v2": float(f2_arr[ii]),
        })
    default_f = fk_to_f[int(fk_arr[int(top_perm[0])])] if len(top_perm) else (0.0, 1)
    return known_rows, fk_to_f, default_f


def _recompute_candidate_df_state(
    cand_df: pd.DataFrame,
    flags_by_key: Mapping[str, Mapping[str, Any]],
    *,
    cfg: combiner.Configuration,
    excluded_keys: set[str] | None = None,
    mask_truth_keys: set[str] | None = None,
    shortlist_size: int = 100,
) -> pd.DataFrame:
    """Apply key exclusion and/or Class 2B flag masking and recompute exact priors & shortlist."""
    df = cand_df.copy()
    if excluded_keys:
        df = BAD.filter_candidates_by_exclusion(df, excluded_keys)
    if df.empty:
        return df

    new_prior, _s1, new_short = BAD.recompute_prior_and_shortlist_for_molecule(
        df,
        flags_by_key,
        cfg=cfg,
        cosine=df["cos_ens4"].to_numpy(dtype=np.float64),
        formula_llr=df["formula_llr"].to_numpy(dtype=np.float64),
        formula_rank=df["formula_rank"].to_numpy(dtype=np.int64),
        mask_truth_keys=mask_truth_keys,
        shortlist_size=shortlist_size,
    )
    old_prior = df["prior"].to_numpy(dtype=np.float64)
    tot = df["tot_base"].to_numpy(dtype=np.float64) + (new_prior - old_prior)
    sp_all = df["sp_all"].to_numpy(dtype=np.float64).copy()
    dropped = ~new_short
    if dropped.any():
        b_cos = df["b_w_cos"].to_numpy(dtype=np.float64)
        f_term = df["formula"].to_numpy(dtype=np.float64)
        tot[dropped] = new_prior[dropped] + f_term[dropped] + b_cos[dropped]
        sp_all[dropped] = b_cos[dropped]
    df["prior"] = new_prior
    df["in_shortlist"] = new_short
    df["tot_base"] = tot
    df["sp_all"] = sp_all
    df["sp_plus_f"] = sp_all + df["formula"].to_numpy(dtype=np.float64)
    return df


def _attach_formula_and_filter_knowns(
    raw_novels: Sequence[Mapping[str, Any]],
    known_keys: set[str],
    fk_to_f: Mapping[int, tuple[float, int]],
    default_f: tuple[float, int],
) -> list[dict[str, Any]]:
    novels: list[dict[str, Any]] = []
    seen: set[str] = set()
    for g in raw_novels:
        gk = str(g["key"])
        if gk in known_keys or gk in seen:
            continue
        sp_n = _safe_float(g.get("sp_neural"), float("nan"))
        if not math.isfinite(sp_n):
            continue
        seen.add(gk)
        f_val, f_rnk = fk_to_f.get(int(g.get("formula_key", 0)), default_f)
        gc = dict(g)
        gc["formula"] = f_val
        gc["formula_rank"] = f_rnk
        gc["sp_plus_f"] = sp_n + f_val
        novels.append(gc)
    return novels


def build_five_condition_episodes_for_molecule(
    *,
    dataset: str,
    molecule_id: str,
    cluster_id: str,
    truth_keys: set[str] | frozenset[str],
    truth_smiles: str,
    cand_df: pd.DataFrame,
    cond_b_novels: Sequence[Mapping[str, Any]],
    cond_a_novels: Sequence[Mapping[str, Any]],
    flags_by_key: Mapping[str, Mapping[str, Any]],
    weight_cfg: combiner.Configuration,
    parent_smiles_map: Mapping[str, str] | None = None,
    e180_keys: frozenset[str] = frozenset(),
    include_w13c1: bool = False,
    fp_cache: dict[str, Any] | None = None,
) -> list[EpisodeRecord]:
    """Generate all 5 database-condition episodes for one molecule.

    Conditions:
      1. `lao`: answer deleted (`tier3a`).
      2. `lao_nearest_parent_out`: answer + highest-`parent_modcos` surviving parent deleted.
      3. `cluster_out_072`: answer + all `T >= 0.72` congeners deleted (`strict_tier3b=True`).
      4. `cluster_out_065`: answer + all `T >= 0.65` congeners deleted (`strict_tier3b=True`).
      5. `class2b_masked_indb`: truth stays in shortlist with DB flags masked; `y_gen = 0` for all novels.
    """
    tkeys = frozenset(str(k) for k in truth_keys if k)
    if cand_df.empty or not tkeys:
        return []

    fpc = fp_cache if fp_cache is not None else {}
    psmap = parent_smiles_map or {}
    key_to_smiles: dict[str, str] = dict(zip(cand_df["key"].astype(str).tolist(), cand_df["smiles"].astype(str).tolist()))
    for r in cond_b_novels:
        pk = str(r.get("best_parent_key") or r.get("parent_key") or "").strip()
        if pk and pk not in key_to_smiles and pk in psmap:
            key_to_smiles[pk] = psmap[pk]

    # Original Condition-B seed order (for strict_tier3b deleted_seed_ranks)
    orig_b = cand_df[~cand_df["key"].astype(str).isin(tkeys)]
    orig_top15_keys: list[str] = []
    if not orig_b.empty:
        o_idx = np.argsort(-np.nan_to_num(orig_b["tot_base"].to_numpy(dtype=np.float64), nan=-1e9), kind="mergesort")
        orig_top15_keys = orig_b["key"].astype(str).to_numpy()[o_idx[:15]].tolist()

    episodes: list[EpisodeRecord] = []

    def _emit_episode(
        cond_name: str,
        df_state: pd.DataFrame,
        filt_novs: Sequence[Mapping[str, Any]],
        *,
        is_indb_neg: bool,
    ) -> None:
        if df_state.empty:
            return
        known_rows, fk_to_f, default_f = _rank_known_rows(df_state, molecule_id, top_k=LIR.CUT)
        if not known_rows:
            return
        known_keys = {str(r["key"]) for r in known_rows}
        novels = _attach_formula_and_filter_knowns(filt_novs, known_keys, fk_to_f, default_f)
        if not novels:
            return
        kctx = build_known_context(known_rows, shortlist_df=df_state, include_w13c1=include_w13c1)
        if is_indb_neg:
            y_gen = np.zeros(len(novels), dtype=np.float64)
        else:
            y_gen = np.array([1.0 if str(g["key"]) in tkeys else 0.0 for g in novels], dtype=np.float64)
        episodes.append(EpisodeRecord(
            dataset=dataset,
            molecule_id=molecule_id,
            cluster_id=cluster_id,
            condition=cond_name,
            truth_keys=tkeys,
            known_rows=known_rows,
            novel_rows=novels,
            known_ctx=kctx,
            y_gen=y_gen,
            is_indb_negative=is_indb_neg,
        ))

    # --- Condition 1: LAO (Class 3A) ---
    excl_lao = BAD.compute_congener_exclusions(tkeys, truth_smiles, key_to_smiles, regime="tier3a")
    parent_excl_lao = set(excl_lao) | set(e180_keys)
    df_lao = _recompute_candidate_df_state(cand_df, flags_by_key, cfg=weight_cfg, excluded_keys=excl_lao)
    novs_lao = BAD.filter_generated_by_parent_exclusion(cond_b_novels, parent_excl_lao)
    _emit_episode("lao", df_lao, novs_lao, is_indb_neg=False)

    # --- Condition 2: LAO + Nearest Parent Deleted ---
    best_parent_key = ""
    best_mc = -1.0
    for r in novs_lao:
        pk = str(r.get("best_parent_key") or r.get("parent_key") or "").strip()
        mc = _safe_float(r.get("parent_modcos"), -1.0)
        if pk and pk not in parent_excl_lao and mc > best_mc:
            best_mc = mc
            best_parent_key = pk
    if best_parent_key:
        excl_np = set(excl_lao) | {best_parent_key}
        parent_excl_np = set(parent_excl_lao) | {best_parent_key}
        df_np = _recompute_candidate_df_state(cand_df, flags_by_key, cfg=weight_cfg, excluded_keys=excl_np)
        novs_np = BAD.filter_generated_by_parent_exclusion(cond_b_novels, parent_excl_np)
        _emit_episode("lao_nearest_parent_out", df_np, novs_np, is_indb_neg=False)

    # --- Condition 3 & 4: Cluster-Out 0.72 & Cluster-Out 0.65 ---
    for cond_name, tau in (("cluster_out_072", 0.72), ("cluster_out_065", 0.65)):
        excl_co = BAD.compute_congener_exclusions(
            tkeys,
            truth_smiles,
            key_to_smiles,
            regime="tier3b",
            tau_cluster=tau,
            fp_cache=fpc,
        )
        parent_excl_co = set(excl_co) | set(e180_keys)
        df_co = _recompute_candidate_df_state(cand_df, flags_by_key, cfg=weight_cfg, excluded_keys=excl_co)
        del_ranks = {rnk for rnk, ok in enumerate(orig_top15_keys, start=1) if ok in excl_co}
        surv_smis: list[str] = []
        if not df_co.empty:
            top_i = np.argsort(-np.nan_to_num(df_co["tot_base"].to_numpy(dtype=np.float64), nan=-1e9), kind="mergesort")[:10]
            surv_smis = [str(df_co["smiles"].iat[int(idx)]) for idx in top_i]
        novs_co = BAD.filter_generated_by_parent_exclusion(
            cond_b_novels,
            parent_excl_co,
            strict_tier3b=True,
            deleted_seed_ranks=del_ranks,
            surviving_top_seed_smiles=surv_smis,
            fp_cache=fpc,
        )
        _emit_episode(cond_name, df_co, novs_co, is_indb_neg=False)

    # --- Condition 5: Annotation-Masked In-DB (Class 2B Negative Control) ---
    df_2b = _recompute_candidate_df_state(
        cand_df,
        flags_by_key,
        cfg=weight_cfg,
        excluded_keys=None,
        mask_truth_keys=set(tkeys),
    )
    novs_2b = BAD.filter_generated_by_parent_exclusion(cond_a_novels, set(e180_keys))
    _emit_episode("class2b_masked_indb", df_2b, novs_2b, is_indb_neg=True)

    return episodes


# ---------------------------------------------------------------------------
# Strict IK14 + T>=0.72 Cluster-Disjoint 5-Fold Assignment
# ---------------------------------------------------------------------------

def assign_cluster_disjoint_folds(
    molecules: Sequence[Mapping[str, Any]],
    *,
    n_folds: int = 5,
    tau_cluster: float = 0.72,
    salt: str = "w14_t15_cluster_folds_v1",
) -> dict[tuple[str, str], tuple[str, int]]:
    """Group molecules by IK14 + Morgan-2048 T>=tau_cluster connected components and assign folds 0..n_folds-1.

    Every molecule in a connected component receives the exact same `(cluster_id, fold)` so zero
    `IK14` or `T >= tau_cluster` congeners ever cross a train/val fold boundary.
    """
    from rdkit import DataStructs

    n = len(molecules)
    if n == 0:
        return {}

    keys = [str(m["primary_key"]) for m in molecules]
    smiles = [str(m.get("smiles") or "") for m in molecules]
    pairs = [(str(m["dataset"]), str(m["molecule_id"])) for m in molecules]

    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if keys[ra] <= keys[rb]:
                parent[rb] = ra
            else:
                parent[ra] = rb

    # 1. Union identical IK14s
    first_by_key: dict[str, int] = {}
    for i, k in enumerate(keys):
        if k in first_by_key:
            union(first_by_key[k], i)
        else:
            first_by_key[k] = i

    # 2. Union unique SMILES with Morgan-2048 Tanimoto >= tau_cluster
    uniq_key_rep = list(first_by_key.values())
    fps: list[Any] = []
    valid_reps: list[int] = []
    fp_cache: dict[str, Any] = {}
    for rep in uniq_key_rep:
        smi = smiles[rep]
        if not smi:
            continue
        fp = fp_cache.get(smi)
        if fp is None and smi not in fp_cache:
            fp = BAD.morgan2048_fp(smi)
            fp_cache[smi] = fp
        if fp is not None:
            valid_reps.append(rep)
            fps.append(fp)

    tau = float(tau_cluster)
    for idx_a in range(len(valid_reps)):
        if idx_a + 1 >= len(valid_reps):
            break
        sims = DataStructs.BulkTanimotoSimilarity(fps[idx_a], fps[idx_a + 1:])
        rep_a = valid_reps[idx_a]
        for off, sim in enumerate(sims):
            if float(sim) >= tau:
                union(rep_a, valid_reps[idx_a + 1 + off])

    # Collect components and deterministically assign to balanced folds
    comp_members: dict[int, list[int]] = {}
    for i in range(n):
        comp_members.setdefault(find(i), []).append(i)

    clusters: list[tuple[str, list[int]]] = []
    for members in comp_members.values():
        cid = min(keys[i] for i in members)
        clusters.append((cid, members))

    # Deterministic hash sort within descending cluster size for balanced fold sizes
    def _sort_key(item: tuple[str, list[int]]) -> tuple[int, str]:
        cid, members = item
        h = hashlib.sha256(f"{salt}:{cid}".encode("utf-8")).hexdigest()
        return (-len(members), h)

    clusters.sort(key=_sort_key)
    fold_counts = [0] * int(n_folds)
    out: dict[tuple[str, str], tuple[str, int]] = {}
    for cid, members in clusters:
        f_best = int(np.argmin(fold_counts))
        fold_counts[f_best] += len(members)
        for i in members:
            out[pairs[i]] = (cid, f_best)
    return out


# ---------------------------------------------------------------------------
# Monotone Logistic + Pure-NumPy HGBR Specialist (`MultiCondSpecialist`)
# ---------------------------------------------------------------------------

class MultiCondLogistic:
    """L2-regularized logistic specialist with strict `w_j >= 0` on monotone-positive features."""

    def __init__(self, l2: float = 5.0, *, feature_schema: str = FEATURE_SCHEMA_V3) -> None:
        self.l2 = float(l2)
        self.feature_schema = check_schema(feature_schema)
        self.mu_: np.ndarray | None = None
        self.sd_: np.ndarray | None = None
        self.b_: float = 0.0
        self.w_: np.ndarray | None = None
        self.converged_: bool = False

    @property
    def features(self) -> tuple[str, ...]:
        return FEATURES_BY_SCHEMA[self.feature_schema]

    @property
    def monotone_features(self) -> frozenset[str]:
        return MONOTONE_BY_SCHEMA[self.feature_schema]

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "MultiCondLogistic":
        from scipy.optimize import minimize
        from scipy.special import expit

        feats = self.features
        mono = self.monotone_features
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n, d = X.shape
        if d != len(feats):
            raise ValueError(f"Expected {len(feats)} features, got {d}")
        mu = X.mean(axis=0)
        sd = X.std(axis=0)
        sd = np.where(sd > 1e-8, sd, 1.0)
        Xs = (X - mu) / sd

        sw = np.ones(n, dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        sw = sw / max(float(np.mean(sw)), 1e-12)

        bounds = [(None, None)]
        for feat in feats:
            bounds.append((0.0, None) if feat in mono else (None, None))

        l2_n = self.l2 / max(n, 1)

        def obj_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            b = params[0]
            w = params[1:]
            z = b + Xs @ w
            p = expit(z)
            loss = float(np.mean(sw * (np.logaddexp(0.0, z) - y * z)) + 0.5 * l2_n * np.sum(w * w))
            diff = sw * (p - y) / n
            gb = float(np.sum(diff))
            gw = Xs.T @ diff + l2_n * w
            return loss, np.concatenate([[gb], gw])

        res = minimize(obj_and_grad, np.zeros(d + 1, dtype=np.float64), method="L-BFGS-B", jac=True, bounds=bounds)
        self.mu_ = mu
        self.sd_ = sd
        self.b_ = float(res.x[0])
        self.w_ = np.asarray(res.x[1:], dtype=np.float64).copy()
        self.converged_ = bool(res.success)
        for j, feat in enumerate(feats):
            if feat in mono and self.w_[j] < -1e-12:
                raise RuntimeError(f"Sign-bound violation on {feat}: {self.w_[j]}")
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        from scipy.special import expit

        if self.w_ is None or self.mu_ is None or self.sd_ is None:
            raise RuntimeError("MultiCondLogistic must be fitted before predict_proba")
        X = np.asarray(X, dtype=np.float64)
        if len(X) == 0:
            return np.zeros(0, dtype=np.float64)
        Xs = (X - self.mu_) / self.sd_
        return np.asarray(expit(self.b_ + Xs @ self.w_), dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        if self.w_ is None or self.mu_ is None or self.sd_ is None:
            raise RuntimeError("Model not fitted")
        return {
            "feature_schema": self.feature_schema,
            "features": list(self.features),
            "l2": self.l2,
            "b": self.b_,
            "w": self.w_.tolist(),
            "mu": self.mu_.tolist(),
            "sd": self.sd_.tolist(),
            "converged": self.converged_,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MultiCondLogistic":
        schema = schema_of_features(data["features"])
        if "feature_schema" in data and str(data["feature_schema"]) != schema:
            raise ValueError("Feature schema mismatch in MultiCondLogistic.from_dict")
        obj = cls(l2=float(data.get("l2", 5.0)), feature_schema=schema)
        obj.b_ = float(data["b"])
        obj.w_ = np.asarray(data["w"], dtype=np.float64)
        obj.mu_ = np.asarray(data["mu"], dtype=np.float64)
        obj.sd_ = np.asarray(data["sd"], dtype=np.float64)
        obj.converged_ = bool(data.get("converged", True))
        if len(obj.w_) != len(obj.features):
            raise ValueError("Weight vector length does not match schema")
        return obj


def export_hgbr_to_dict(hgbr: Any, *, feature_schema: str = FEATURE_SCHEMA_V3) -> dict[str, Any]:
    """Export fitted binary `HistGradientBoostingClassifier` to pure-NumPy JSON dict."""
    import sklearn

    check_schema(feature_schema)
    if int(getattr(hgbr, "n_trees_per_iteration_", 1)) != 1:
        raise ValueError("Only binary HistGradientBoostingClassifier models are supported")
    is_cat = getattr(hgbr, "is_categorical_", None)
    if is_cat is not None and bool(np.any(is_cat)):
        raise ValueError("Categorical features are not supported by the pure-NumPy exporter")
    n_feat = int(hgbr.n_features_in_)
    if n_feat != len(FEATURES_BY_SCHEMA[feature_schema]):
        raise ValueError(f"Model has {n_feat} features, schema {feature_schema} has {len(FEATURES_BY_SCHEMA[feature_schema])}")

    trees = []
    for preds_iter in hgbr._predictors:
        if len(preds_iter) != 1:
            raise ValueError("Expected one tree per boosting iteration")
        nodes = preds_iter[0].nodes
        if bool(np.any(nodes["is_categorical"])):
            raise ValueError("Categorical split found; unsupported by pure-NumPy exporter")
        trees.append({
            "feature_idx": nodes["feature_idx"].astype(np.int64).tolist(),
            "num_threshold": nodes["num_threshold"].astype(np.float64).tolist(),
            "missing_go_to_left": nodes["missing_go_to_left"].astype(np.int64).tolist(),
            "left": nodes["left"].astype(np.int64).tolist(),
            "right": nodes["right"].astype(np.int64).tolist(),
            "is_leaf": nodes["is_leaf"].astype(np.int64).tolist(),
            "value": nodes["value"].astype(np.float64).tolist(),
        })
    base = np.asarray(hgbr._baseline_prediction, dtype=np.float64).reshape(-1)
    if base.shape != (1,):
        raise ValueError(f"Unexpected baseline shape {base.shape}")
    cst = getattr(hgbr, "monotonic_cst", None)
    return {
        "schema_version": HGBR_MULTICOND_JSON_SCHEMA,
        "feature_schema": feature_schema,
        "features": list(FEATURES_BY_SCHEMA[feature_schema]),
        "n_features": n_feat,
        "baseline": float(base[0]),
        "n_trees": len(trees),
        "monotonic_cst": [int(c) for c in cst] if cst is not None else None,
        "fitted_sklearn_version": str(sklearn.__version__),
        "trees": trees,
    }


class MultiCondHGBClassifier:
    """Pure-NumPy inference for exported `HistGradientBoostingClassifier` JSON (zero pickle)."""

    def __init__(self, data: Mapping[str, Any]) -> None:
        if data.get("schema_version") != HGBR_MULTICOND_JSON_SCHEMA:
            raise ValueError(f"Unsupported HGBR JSON schema {data.get('schema_version')!r}")
        self.feature_schema = check_schema(str(data["feature_schema"]))
        self.n_features_in_ = int(data["n_features"])
        if self.n_features_in_ != len(FEATURES_BY_SCHEMA[self.feature_schema]):
            raise ValueError("n_features mismatch with feature_schema")
        self.baseline_ = float(data["baseline"])
        cst = data.get("monotonic_cst")
        self.monotonic_cst = [int(c) for c in cst] if cst is not None else None
        self.fitted_sklearn_version = str(data.get("fitted_sklearn_version", ""))
        self.trees_: list[dict[str, np.ndarray]] = []
        for t in data["trees"]:
            tree = {
                "feature_idx": np.asarray(t["feature_idx"], dtype=np.int64),
                "num_threshold": np.asarray(t["num_threshold"], dtype=np.float64),
                "missing_go_to_left": np.asarray(t["missing_go_to_left"], dtype=bool),
                "left": np.asarray(t["left"], dtype=np.int64),
                "right": np.asarray(t["right"], dtype=np.int64),
                "is_leaf": np.asarray(t["is_leaf"], dtype=bool),
                "value": np.asarray(t["value"], dtype=np.float64),
            }
            n_nodes = len(tree["value"])
            if any(len(v) != n_nodes for v in tree.values()):
                raise ValueError("Ragged tree arrays in HGBR JSON")
            self.trees_.append(tree)

    def raw_predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected X with {self.n_features_in_} columns, got {X.shape}")
        n = X.shape[0]
        raw = np.full(n, self.baseline_, dtype=np.float64)
        rows = np.arange(n)
        for t in self.trees_:
            node = np.zeros(n, dtype=np.int64)
            for _ in range(len(t["value"])):
                leaf = t["is_leaf"][node]
                if bool(leaf.all()):
                    break
                x = X[rows, t["feature_idx"][node]]
                go_left = np.where(np.isnan(x), t["missing_go_to_left"][node], x <= t["num_threshold"][node])
                nxt = np.where(go_left, t["left"][node], t["right"][node])
                node = np.where(leaf, node, nxt)
            raw += t["value"][node]
        return raw

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        from scipy.special import expit

        p1 = np.asarray(expit(self.raw_predict(X)), dtype=np.float64)
        return np.column_stack([1.0 - p1, p1])


def hgbr_json_parity(hgbr: Any, hgbr_json: Mapping[str, Any], X: np.ndarray) -> float:
    """Return max |p_numpy - p_sklearn| on `X`."""
    X = np.asarray(X, dtype=np.float64)
    if len(X) == 0:
        return 0.0
    p_sk = np.asarray(hgbr.predict_proba(X)[:, 1], dtype=np.float64)
    p_np = MultiCondHGBClassifier(hgbr_json).predict_proba(X)[:, 1]
    return float(np.max(np.abs(p_sk - p_np)))


class MultiCondSpecialist:
    """Calibrated blend of MultiCondLogistic + Monotone HistGradientBoosting (`v3_multicond`)."""

    def __init__(
        self,
        *,
        l2: float = 5.0,
        hgbr_max_iter: int = 180,
        hgbr_lr: float = 0.05,
        hgbr_max_depth: int = 3,
        hgbr_max_leaf_nodes: int = 12,
        hgbr_min_samples_leaf: int = 30,
        hgbr_l2: float = 5.0,
        blend_logit_weight: float = 0.5,
        random_state: int = 42,
        feature_schema: str = FEATURE_SCHEMA_V3,
    ) -> None:
        self.l2 = float(l2)
        self.hgbr_max_iter = int(hgbr_max_iter)
        self.hgbr_lr = float(hgbr_lr)
        self.hgbr_max_depth = int(hgbr_max_depth)
        self.hgbr_max_leaf_nodes = int(hgbr_max_leaf_nodes)
        self.hgbr_min_samples_leaf = int(hgbr_min_samples_leaf)
        self.hgbr_l2 = float(hgbr_l2)
        self.blend_logit_weight = float(blend_logit_weight)
        self.random_state = int(random_state)
        self.feature_schema = check_schema(feature_schema)
        self.logit_: MultiCondLogistic | None = None
        self.hgbr_: Any = None

    @property
    def features(self) -> tuple[str, ...]:
        return FEATURES_BY_SCHEMA[self.feature_schema]

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "MultiCondSpecialist":
        from sklearn.ensemble import HistGradientBoostingClassifier

        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.logit_ = MultiCondLogistic(l2=self.l2, feature_schema=self.feature_schema).fit(X, y, sample_weight=sample_weight)
        self.hgbr_ = HistGradientBoostingClassifier(
            max_iter=self.hgbr_max_iter,
            learning_rate=self.hgbr_lr,
            max_depth=self.hgbr_max_depth,
            max_leaf_nodes=self.hgbr_max_leaf_nodes,
            min_samples_leaf=self.hgbr_min_samples_leaf,
            l2_regularization=self.hgbr_l2,
            monotonic_cst=monotone_constraints_vector(self.feature_schema),
            random_state=self.random_state,
        )
        self.hgbr_.fit(X, y.astype(int), sample_weight=sample_weight)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.logit_ is None or self.hgbr_ is None:
            raise RuntimeError("MultiCondSpecialist must be fitted before predict_proba")
        X = np.asarray(X, dtype=np.float64)
        if len(X) == 0:
            return np.zeros(0, dtype=np.float64)
        p_l = self.logit_.predict_proba(X)
        p_h = np.asarray(self.hgbr_.predict_proba(X)[:, 1], dtype=np.float64)
        w = self.blend_logit_weight
        return w * p_l + (1.0 - w) * p_h


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_multicond_specialist(
    specialist: MultiCondSpecialist,
    out_dir: str | Path,
    *,
    policy: LIR.SpecialistAdmissionPolicy,
    provenance: Mapping[str, Any] | None = None,
    parity_X: np.ndarray | None = None,
    max_parity_tol: float = 1e-12,
) -> dict[str, Any]:
    """Export `MultiCondSpecialist` to pure-NumPy JSONs (zero `.joblib` or pickle files)."""
    if specialist.logit_ is None or specialist.hgbr_ is None:
        raise RuntimeError("MultiCondSpecialist must be fitted before saving")
    if isinstance(specialist.hgbr_, MultiCondHGBClassifier):
        raise RuntimeError("save_multicond_specialist requires fitted scikit-learn HGBR")
    policy.validate()

    schema = specialist.feature_schema
    feats = FEATURES_BY_SCHEMA[schema]
    mono = MONOTONE_BY_SCHEMA[schema]

    out_path = Path(out_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    logit_path = out_path / "monotone_logistic.json"
    hgbr_json_path = out_path / "monotone_hgbr.json"
    record_path = out_path / "specialist.record.json"

    hgbr_dict = export_hgbr_to_dict(specialist.hgbr_, feature_schema=schema)
    parity = hgbr_json_parity(specialist.hgbr_, hgbr_dict, parity_X) if parity_X is not None else 0.0
    if parity > float(max_parity_tol):
        raise RuntimeError(f"Pure-NumPy HGBR parity violation: max |dp| = {parity:.3e} > {max_parity_tol:.3e}")

    mono_weights = [float(specialist.logit_.w_[j]) for j, f in enumerate(feats) if f in mono]
    min_mono_w = float(min(mono_weights)) if mono_weights else 0.0
    if min_mono_w < -1e-12:
        raise RuntimeError(f"Monotone logistic sign violation: min_w = {min_mono_w}")
    expected_cst = monotone_constraints_vector(schema)
    actual_cst = [int(c) for c in getattr(specialist.hgbr_, "monotonic_cst", ())]
    if actual_cst != expected_cst:
        raise RuntimeError(f"HGBR monotonic_cst mismatch: {actual_cst} != {expected_cst}")

    logit_payload = {
        "schema_version": LOGIT_MULTICOND_JSON_SCHEMA,
        "feature_schema": schema,
        "blend_logit_weight": specialist.blend_logit_weight,
        "policy": asdict(policy),
        "monotone_pos_features": sorted(mono),
        "logistic": specialist.logit_.to_dict(),
    }
    logit_path.write_text(json.dumps(logit_payload, indent=2) + "\n", encoding="utf-8")
    hgbr_json_path.write_text(json.dumps(hgbr_dict) + "\n", encoding="utf-8")

    record = {
        "schema_version": RECORD_MULTICOND_JSON_SCHEMA,
        "feature_schema": schema,
        "n_features": len(feats),
        "n_monotone_pos_features": len(mono),
        "blend_logit_weight": specialist.blend_logit_weight,
        "policy": asdict(policy),
        "logit_converged": bool(specialist.logit_.converged_),
        "min_monotone_weight": round(min_mono_w, 8),
        "all_monotone_pos_ge_zero": bool(min_mono_w >= -1e-12),
        "hgbr_monotonic_cst_verified": bool(actual_cst == expected_cst),
        "hgbr_json_parity_max_abs_dp": float(parity),
        "hgbr_fitted_sklearn_version": hgbr_dict["fitted_sklearn_version"],
        "weights_by_feature": {f: round(float(specialist.logit_.w_[j]), 6) for j, f in enumerate(feats)},
        "artifacts": {
            "monotone_logistic_json": {
                "path": str(logit_path),
                "bytes": logit_path.stat().st_size,
                "sha256": _sha256_file(logit_path),
            },
            "monotone_hgbr_json": {
                "path": str(hgbr_json_path),
                "bytes": hgbr_json_path.stat().st_size,
                "sha256": _sha256_file(hgbr_json_path),
            },
        },
        "provenance": dict(provenance or {}),
    }
    record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def load_multicond_specialist(
    model_dir: str | Path,
) -> tuple[MultiCondSpecialist, LIR.SpecialistAdmissionPolicy, dict[str, Any]]:
    """Load pure-NumPy `MultiCondSpecialist` from JSON artifacts with SHA-256 verification."""
    mdir = Path(model_dir).expanduser().resolve()
    logit_path = mdir / "monotone_logistic.json"
    hgbr_path = mdir / "monotone_hgbr.json"
    record_path = mdir / "specialist.record.json"

    record = json.loads(record_path.read_text(encoding="utf-8"))
    arts = record.get("artifacts") or {}
    for key, path in (("monotone_logistic_json", logit_path), ("monotone_hgbr_json", hgbr_path)):
        expected_sha = (arts.get(key) or {}).get("sha256")
        if expected_sha and expected_sha != _sha256_file(path):
            raise ValueError(f"SHA-256 mismatch for {path}")

    logit_payload = json.loads(logit_path.read_text(encoding="utf-8"))
    logit = MultiCondLogistic.from_dict(logit_payload["logistic"])
    hgbr = MultiCondHGBClassifier(json.loads(hgbr_path.read_text(encoding="utf-8")))
    if hgbr.feature_schema != logit.feature_schema:
        raise ValueError("feature_schema mismatch between logistic and HGBR JSON")

    spec = MultiCondSpecialist(
        blend_logit_weight=float(logit_payload.get("blend_logit_weight", 0.5)),
        feature_schema=logit.feature_schema,
    )
    spec.logit_ = logit
    spec.hgbr_ = hgbr
    policy = LIR.SpecialistAdmissionPolicy(**logit_payload["policy"])
    policy.validate()
    return spec, policy, record


# ---------------------------------------------------------------------------
# Episode Evaluation & Strict 5-Fold Nested OOF Tier Calibration
# ---------------------------------------------------------------------------

def _mrr_at_k(keys: Sequence[str], truth_keys: frozenset[str], k: int = LIR.CUT) -> float:
    for rnk, key in enumerate(keys[:k], start=1):
        if key in truth_keys:
            return 1.0 / float(rnk)
    return 0.0


def evaluate_policy_on_episodes(
    episodes: Sequence[EpisodeRecord],
    episode_probs: Sequence[np.ndarray],
    policy: LIR.SpecialistAdmissionPolicy,
    *,
    top_k: int = LIR.CUT,
) -> dict[str, Any]:
    """Evaluate a `SpecialistAdmissionPolicy` across a list of `EpisodeRecord`s.

    Returns per-condition mean MRR@25, exact `H_top1` on in-DB negative controls (`class2b_masked_indb`),
    and exact `class2b_delta` vs known-only baseline (zero Track 2 displacement).
    """
    by_cond_mrr: dict[str, list[float]] = {c: [] for c in CONDITION_NAMES}
    by_cond_base: dict[str, list[float]] = {c: [] for c in CONDITION_NAMES}
    h_top1_flips = 0
    indb_count = 0

    for ep, probs in zip(episodes, episode_probs):
        base_keys = [str(r["key"]) for r in ep.known_rows[:top_k]]
        base_mrr = _mrr_at_k(base_keys, ep.truth_keys, k=top_k)
        merged = LIR.admit_specialist_candidates(ep.known_rows, ep.novel_rows, probs, policy, top_k=top_k)
        new_keys = [str(r["key"]) for r in merged[:top_k]]
        new_mrr = _mrr_at_k(new_keys, ep.truth_keys, k=top_k)

        by_cond_mrr.setdefault(ep.condition, []).append(new_mrr)
        by_cond_base.setdefault(ep.condition, []).append(base_mrr)

        if ep.is_indb_negative:
            indb_count += 1
            was_top1 = bool(base_keys and base_keys[0] in ep.truth_keys)
            now_top1 = bool(new_keys and new_keys[0] in ep.truth_keys)
            if was_top1 and not now_top1:
                h_top1_flips += 1

    cond_mrr = {c: (float(np.mean(v)) if v else 0.0) for c, v in by_cond_mrr.items()}
    cond_base = {c: (float(np.mean(v)) if v else 0.0) for c, v in by_cond_base.items()}
    cond_delta = {c: float(cond_mrr[c] - cond_base[c]) for c in cond_mrr}
    h_top1 = float(-h_top1_flips / indb_count) if indb_count else 0.0

    return {
        "cond_mrr": cond_mrr,
        "cond_base_mrr": cond_base,
        "cond_delta": cond_delta,
        "h_top1_flips": int(h_top1_flips),
        "indb_count": int(indb_count),
        "h_top1": h_top1,
        "class2b_delta": cond_delta.get("class2b_masked_indb", 0.0),
    }


def default_tier_policy_grid() -> dict[str, LIR.SpecialistAdmissionPolicy]:
    """Bounded tier-calibration grid covering conservative H_top1==0 and Place-1-unlocked arms."""
    base = LIR.SpecialistAdmissionPolicy(
        kmax=2,
        protect_top_m=2,
        min_place=4,
        protect_library_hits=True,
        prob_threshold_slot1=0.12,
        prob_threshold_slot2=0.12,
        min_sp_minus_maxk=-3.0,
        sp_slot_margin=1.0,
        regio_slot_margin=2.5,
        tier3_prob=0.70,
        tier2_prob=0.90,
        tier2_margin=1.5,
        tier1_prob=0.96,
        tier1_margin=2.5,
        tier1_require_multi_parent=True,
        tail_kmax=5,
        tail_prob_threshold=0.04,
        tail_min_place=8,
        tail_slot_margin=0.0,
    )
    # (name, p1, p2, t3p, t2p, t2m, t1p, t1m, t1_mp, tail_p, tail_min_place)
    specs: list[tuple[str, float, float, float, float, float, float | None, float, bool, float, int]] = [
        ("shipped_v4_base",       0.12, 0.12, 0.70, 0.90, 1.5, 0.96, 2.5, True,  0.04, 8),
        ("shipped_tier_cal",      0.12, 0.12, 0.60, 0.70, 1.0, 0.82, 1.5, True,  0.04, 8),
        # Conservative Place-2+ / high-threshold Tier-1 arms
        ("mc_safe_not1_t2p70",    0.12, 0.12, 0.55, 0.70, 1.5, None, 2.5, True,  0.04, 8),
        ("mc_safe_not1_t2p60",    0.10, 0.10, 0.50, 0.60, 1.5, None, 2.5, True,  0.03, 8),
        ("mc_safe_not1_t2p55m12", 0.10, 0.10, 0.45, 0.55, 1.2, None, 2.5, True,  0.03, 8),
        ("mc_safe_not1_t2p50m15", 0.08, 0.10, 0.40, 0.50, 1.5, None, 2.5, True,  0.03, 8),
        ("mc_t1p90_m25_t2p70",    0.12, 0.12, 0.55, 0.70, 1.5, 0.90, 2.5, True,  0.04, 8),
        ("mc_t1p85_m20_t2p65",    0.10, 0.12, 0.50, 0.65, 1.5, 0.85, 2.0, True,  0.03, 8),
        ("mc_t1p80_m20_t2p60",    0.10, 0.10, 0.45, 0.60, 1.5, 0.80, 2.0, True,  0.03, 8),
        ("mc_t1p80_m18_t2p55",    0.08, 0.10, 0.45, 0.55, 1.2, 0.80, 1.8, True,  0.03, 8),
        ("mc_t1p75_m20_t2p55",    0.08, 0.10, 0.40, 0.55, 1.5, 0.75, 2.0, True,  0.03, 8),
        ("mc_t1p75_m15_t2p50",    0.08, 0.10, 0.40, 0.50, 1.2, 0.75, 1.5, True,  0.03, 8),
        ("mc_t1p70_m20_t2p50",    0.08, 0.10, 0.40, 0.50, 1.5, 0.70, 2.0, True,  0.03, 8),
        ("mc_t1p70_m15_t2p45",    0.08, 0.10, 0.35, 0.45, 1.2, 0.70, 1.5, True,  0.03, 8),
        # Place-1-unlocked Joint Expected-MRR arms (protect_library_hits=True strictly enforced!)
        ("mc_p1_p65_m15_mp",      0.08, 0.10, 0.35, 0.45, 1.0, 0.65, 1.5, True,  0.03, 7),
        ("mc_p1_p60_m15_mp",      0.08, 0.10, 0.30, 0.40, 1.0, 0.60, 1.5, True,  0.03, 7),
        ("mc_p1_p55_m15_mp",      0.08, 0.10, 0.30, 0.40, 1.0, 0.55, 1.5, True,  0.03, 7),
        ("mc_p1_p50_m15_mp",      0.08, 0.10, 0.25, 0.35, 1.0, 0.50, 1.5, True,  0.02, 7),
        ("mc_p1_p65_m10_mp",      0.08, 0.10, 0.35, 0.45, 0.8, 0.65, 1.0, True,  0.03, 7),
        ("mc_p1_p55_m10_mp",      0.08, 0.10, 0.30, 0.40, 0.8, 0.55, 1.0, True,  0.03, 7),
        ("mc_p1_p45_m12_mp",      0.08, 0.10, 0.25, 0.35, 0.8, 0.45, 1.2, True,  0.02, 7),
        ("mc_p1_p60_m15_any",     0.08, 0.10, 0.30, 0.40, 1.0, 0.60, 1.5, False, 0.03, 7),
        ("mc_p1_p50_m15_any",     0.08, 0.10, 0.25, 0.35, 1.0, 0.50, 1.5, False, 0.02, 7),
        ("mc_p1_p45_m10_any",     0.08, 0.10, 0.25, 0.35, 0.8, 0.45, 1.0, False, 0.02, 7),
        ("mc_p1_p40_m10_any",     0.06, 0.08, 0.20, 0.30, 0.8, 0.40, 1.0, False, 0.02, 6),
    ]
    grid: dict[str, LIR.SpecialistAdmissionPolicy] = {}
    for name, p1, p2, t3p, t2p, t2m, t1p, t1m, t1_mp, tp, tmp in specs:
        pol = replace(
            base,
            prob_threshold_slot1=p1,
            prob_threshold_slot2=p2,
            tier3_prob=t3p,
            tier2_prob=t2p,
            tier2_margin=t2m,
            tier1_prob=t1p,
            tier1_margin=t1m,
            tier1_require_multi_parent=t1_mp,
            tail_prob_threshold=tp,
            tail_min_place=tmp,
        )
        pol.validate()
        grid[name] = pol
    return grid


def calibrate_tiers_nested_oof(
    episodes: Sequence[EpisodeRecord],
    episode_probs: Sequence[np.ndarray],
    episode_folds: Sequence[int],
    policy_grid: Mapping[str, LIR.SpecialistAdmissionPolicy] | None = None,
    *,
    c2b_min_delta: float = -0.0020,
    require_zero_htop1: bool = True,
    objective_mode: str = "joint_board_mrr",
) -> dict[str, Any]:
    """Select placement tier policy strictly via 5-fold cluster-disjoint nested OOF.

    Supported `objective_mode`:
      - `"joint_board_mrr"`: directly optimizes expected board MRR across Class 2B + Class 3A + Class 3B
        (`0.20 * class2b_masked_indb + 0.23 * lao + 0.15 * cluster_out_072 + 0.05 * lao_nearest_parent_out + 0.05 * cluster_out_065`).
      - `"class3_focused"`: optimizes Class 3A/3B subject to `h_top1 == 0` and `class2b_delta >= c2b_min_delta`.
    """
    grid = dict(policy_grid) if policy_grid is not None else default_tier_policy_grid()
    folds = sorted({int(f) for f in episode_folds})
    ep_f = np.asarray(episode_folds, dtype=np.int64)

    def _objective(res: Mapping[str, Any]) -> float:
        cm = res["cond_mrr"]
        if objective_mode == "joint_board_mrr":
            return (
                0.20 * cm.get("class2b_masked_indb", 0.0)
                + 0.23 * cm.get("lao", 0.0)
                + 0.15 * cm.get("cluster_out_072", 0.0)
                + 0.05 * cm.get("lao_nearest_parent_out", 0.0)
                + 0.05 * cm.get("cluster_out_065", 0.0)
            )
        return (
            0.55 * cm.get("cluster_out_072", 0.0)
            + 0.25 * cm.get("lao", 0.0)
            + 0.10 * cm.get("lao_nearest_parent_out", 0.0)
            + 0.10 * cm.get("cluster_out_065", 0.0)
        )

    outer_selected: dict[int, str] = {}
    outer_evals: dict[int, dict[str, Any]] = {}
    nested_by_cond: dict[str, list[float]] = {c: [] for c in CONDITION_NAMES}
    nested_base_by_cond: dict[str, list[float]] = {c: [] for c in CONDITION_NAMES}
    nested_h_top1_flips = 0
    nested_indb_count = 0

    for f_out in folds:
        in_idx = np.flatnonzero(ep_f != f_out)
        out_idx = np.flatnonzero(ep_f == f_out)
        in_eps = [episodes[i] for i in in_idx]
        in_pr = [episode_probs[i] for i in in_idx]
        out_eps = [episodes[i] for i in out_idx]
        out_pr = [episode_probs[i] for i in out_idx]

        best_name = "shipped_v4_base" if "shipped_v4_base" in grid else next(iter(grid))
        best_obj = -1e18
        for pname, pol in grid.items():
            res_in = evaluate_policy_on_episodes(in_eps, in_pr, pol)
            if require_zero_htop1 and res_in["h_top1_flips"] > 0:
                continue
            if c2b_min_delta is not None and res_in["class2b_delta"] < float(c2b_min_delta):
                continue
            obj = _objective(res_in)
            if obj > best_obj:
                best_obj = obj
                best_name = pname

        outer_selected[f_out] = best_name
        res_out = evaluate_policy_on_episodes(out_eps, out_pr, grid[best_name])
        outer_evals[f_out] = {"selected_policy": best_name, **res_out}

        pol_sel = grid[best_name]
        for ep, pr in zip(out_eps, out_pr):
            bkeys = [str(r["key"]) for r in ep.known_rows[:LIR.CUT]]
            bmrr = _mrr_at_k(bkeys, ep.truth_keys)
            merged = LIR.admit_specialist_candidates(ep.known_rows, ep.novel_rows, pr, pol_sel, top_k=LIR.CUT)
            nkeys = [str(r["key"]) for r in merged[:LIR.CUT]]
            nmrr = _mrr_at_k(nkeys, ep.truth_keys)
            nested_by_cond.setdefault(ep.condition, []).append(nmrr)
            nested_base_by_cond.setdefault(ep.condition, []).append(bmrr)
            if ep.is_indb_negative:
                nested_indb_count += 1
                if (bkeys and bkeys[0] in ep.truth_keys) and not (nkeys and nkeys[0] in ep.truth_keys):
                    nested_h_top1_flips += 1

    counts: dict[str, int] = {}
    for pname in outer_selected.values():
        counts[pname] = counts.get(pname, 0) + 1
    full_evals = {pname: evaluate_policy_on_episodes(episodes, episode_probs, pol) for pname, pol in grid.items()}
    consensus_name = max(
        counts.keys(),
        key=lambda pn: (counts[pn], _objective(full_evals[pn])),
    )

    nested_cond_mrr = {c: (float(np.mean(v)) if v else 0.0) for c, v in nested_by_cond.items()}
    nested_cond_base = {c: (float(np.mean(v)) if v else 0.0) for c, v in nested_base_by_cond.items()}
    return {
        "objective_mode": objective_mode,
        "require_zero_htop1": bool(require_zero_htop1),
        "outer_selected_by_fold": {str(k): v for k, v in outer_selected.items()},
        "consensus_policy_name": consensus_name,
        "consensus_votes": counts[consensus_name],
        "n_folds": len(folds),
        "consensus_policy": asdict(grid[consensus_name]),
        "nested_oof_cond_mrr": nested_cond_mrr,
        "nested_oof_cond_delta": {c: float(nested_cond_mrr[c] - nested_cond_base[c]) for c in nested_cond_mrr},
        "nested_oof_h_top1_flips": int(nested_h_top1_flips),
        "nested_oof_h_top1": float(-nested_h_top1_flips / nested_indb_count) if nested_indb_count else 0.0,
        "full_grid_oof_evals": full_evals,
    }
