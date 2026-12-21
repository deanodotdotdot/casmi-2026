"""Bayes-Optimal Expected-MRR Rank-1..25 Allocator (`bayes_slot_allocator.py`).

Unifies three candidate families on unpromoted (`!promoted`) queries:
  1. Known-shortlist DB candidates (annotated & unannotated, Ranks 1..25)
  2. Known-unannotated / Reach-vouched DB candidates (`#78`, base Rank >= 4)
  3. Novel Reach-generated candidates (`T15` Specialist v3)

Given calibrated posterior correctness probabilities `(p_known, p_vouched, p_novel)`
under mutually exclusive truth events, the exact expected MRR@25
    E[MRR@25(pi)] = sum_{r=1}^{25} (1 / r) * P(truth = pi(r))
is uniquely maximized by sorting all deduplicated candidates in descending order of
calibrated posterior probability (rearrangement inequality, `< 0.05 ms/mol`).

Hard invariants:
  - Default-OFF (`enabled=False`) is 100% bit-exact (`0.0` diff).
  - Strict `protect_library_hits=True` (`promoted == True` queries returned untouched).
  - Zero duplicate keys in the returned top-25 list; vouched DB rows never demote below
    their known-head posterior.
  - Pure-NumPy JSON model serialization (`max|dp| == 0.0`), zero `.joblib`/pickle,
    zero imports from `pipeline.results.*` or `legacy-pipeline/`.
  - Shortlist 4-family rank consensus (`{cos_ens4, glacier_v2, flare_v2, w13c1_h2}`)
    and `W13-C1` shortlist z-scores (`0.75*z_h2 + 0.25*z_h1_bce`) are ALWAYS computed
    strictly over `in_shortlist == True` from raw `h2`/`h1_bce`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from pipeline.subformula_ranker import conditional_blend as CB

ALLOCATOR_JSON_SCHEMA = "bayes_slot_allocator/v1"
FOUR_FAMILY_COLS: tuple[str, ...] = ("cos_ens4", "glacier_v2", "flare_v2", "w13c1_h2")

KNOWN_FEATURES: tuple[str, ...] = (
    "inv_rank",
    "is_rank1",
    "is_rank2",
    "is_rank3",
    "tot_margin_next",
    "tot_minus_top1",
    "sp_margin_best_other",
    "sp_minus_maxk",
    "log1p_max_fam_rank",
    "log1p_med_fam_rank",
    "n_fams_top1",
    "n_fams_top3",
    "w13c1_z_blend",
    "is_annotated",
    "lib_sim",
    "best_novel_p",
)

KNOWN_MONO: dict[str, int] = {
    "inv_rank": 1,
    "tot_margin_next": 1,
    "tot_minus_top1": 1,
    "sp_margin_best_other": 1,
    "sp_minus_maxk": 1,
    "log1p_max_fam_rank": -1,
    "log1p_med_fam_rank": -1,
    "n_fams_top1": 1,
    "n_fams_top3": 1,
    "w13c1_z_blend": 1,
    "lib_sim": 1,
    "best_novel_p": -1,
}

NOVEL_FEATURES: tuple[str, ...] = (
    "logit_p_spec",
    "p_spec",
    "p_spec_vs_pool_second",
    "is_pool_top1",
    "sp_minus_top1k",
    "sp_minus_maxk",
    "parent_modcos",
    "dd_composite",
    "known_top1_log1p_max_fam_rank",
    "known_top1_tot_margin",
    "known_top1_is_annotated",
    "known_top1_lib_sim",
    "log1p_n_routes",
)

NOVEL_MONO: dict[str, int] = {
    "logit_p_spec": 1,
    "p_spec": 1,
    "p_spec_vs_pool_second": 1,
    "is_pool_top1": 1,
    "sp_minus_top1k": 1,
    "sp_minus_maxk": 1,
    "parent_modcos": 1,
    "dd_composite": 1,
    "known_top1_log1p_max_fam_rank": 1,
    "known_top1_tot_margin": -1,
    "known_top1_lib_sim": -1,
    "log1p_n_routes": 1,
}

VOUCHED_FEATURES: tuple[str, ...] = (
    "logit_p_vouch_spec",
    "p_vouch_spec",
    "parent_modcos",
    "dd_composite",
    "sp_minus_top1k",
    "sp_minus_maxk",
    "vouch_log1p_max_fam_rank",
    "vouch_n_fams_top3",
    "vouch_w13c1_z_blend",
    "inv_base_rank",
    "known_top1_log1p_max_fam_rank",
    "known_top1_is_annotated",
    "best_novel_p",
    "log1p_n_routes",
)

VOUCHED_MONO: dict[str, int] = {
    "logit_p_vouch_spec": 1,
    "p_vouch_spec": 1,
    "parent_modcos": 1,
    "dd_composite": 1,
    "sp_minus_top1k": 1,
    "sp_minus_maxk": 1,
    "vouch_log1p_max_fam_rank": -1,
    "vouch_n_fams_top3": 1,
    "vouch_w13c1_z_blend": 1,
    "inv_base_rank": 1,
    "known_top1_log1p_max_fam_rank": 1,
    "best_novel_p": -1,
    "log1p_n_routes": 1,
}


def _safe_float(v: Any, default: float = 0.0) -> float:
    if v is None:
        return default
    try:
        fv = float(v)
        return fv if math.isfinite(fv) else default
    except (TypeError, ValueError):
        return default


def _clip(v: float, lo: float, hi: float) -> float:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_c = np.clip(np.asarray(z, dtype=np.float64), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z_c))


def _logit(p: float, eps: float = 1e-5) -> float:
    pc = _clip(_safe_float(p, 0.5), eps, 1.0 - eps)
    return math.log(pc / (1.0 - pc))


# ---------------------------------------------------------------------------
# Shortlist 4-Family Rank Consensus & T07 W13-C1 Shortlist Z-Scores
# ---------------------------------------------------------------------------

def shortlist_desc_ranks(vals: np.ndarray) -> np.ndarray:
    """1-based descending average ranks over finite entries (non-finite -> NaN)."""
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    fin = np.isfinite(arr)
    n_fin = int(fin.sum())
    if n_fin == 0:
        return out
    fin_idx = np.flatnonzero(fin)
    v = arr[fin_idx]
    order = np.argsort(-v, kind="mergesort")
    v_sorted = v[order]
    ranks = np.empty(n_fin, dtype=np.float64)
    i = 0
    while i < n_fin:
        j = i + 1
        while j < n_fin and v_sorted[j] == v_sorted[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    out[fin_idx] = ranks
    return out


def compute_shortlist_consensus_by_key(
    keys: Sequence[str],
    in_shortlist: np.ndarray,
    family_scores: Mapping[str, np.ndarray],
    *,
    w13c1_h2: np.ndarray | None = None,
    w13c1_h1_bce: np.ndarray | None = None,
    h1_frac: float = CB.DEFAULT_H1_FRAC,
) -> dict[str, dict[str, float]]:
    """Compute per-key 4-family shortlist rank consensus and T07 W13-C1 shortlist z-scores.

    Strictly operates over `in_shortlist == True` rows (zero all-candidate leakage).
    """
    n = len(keys)
    sl_mask = np.asarray(in_shortlist, dtype=bool)
    if len(sl_mask) != n:
        raise ValueError(f"Length mismatch: keys={n}, in_shortlist={len(sl_mask)}")
    sl_idx = np.flatnonzero(sl_mask)
    n_sl = len(sl_idx)
    if n_sl == 0:
        return {}

    fam_ranks_sl: list[np.ndarray] = []
    for col in FOUR_FAMILY_COLS:
        arr = family_scores.get(col)
        if arr is None or len(arr) != n:
            continue
        r_sl = shortlist_desc_ranks(np.asarray(arr, dtype=np.float64)[sl_idx])
        if np.isfinite(r_sl).any():
            fam_ranks_sl.append(r_sl)

    z_blend_sl = np.zeros(n_sl, dtype=np.float64)
    if w13c1_h2 is not None and w13c1_h1_bce is not None and len(w13c1_h2) == n and len(w13c1_h1_bce) == n:
        h2_sl = np.asarray(w13c1_h2, dtype=np.float64)[sl_idx]
        h1_sl = np.asarray(w13c1_h1_bce, dtype=np.float64)[sl_idx]
        if np.isfinite(h2_sl).any() or np.isfinite(h1_sl).any():
            z_h2 = CB.zscore_1d(h2_sl)
            z_h1 = CB.zscore_1d(h1_sl)
            z_blend_sl = (1.0 - float(h1_frac)) * z_h2 + float(h1_frac) * z_h1

    default_rank = float(max(n_sl, 25))
    out: dict[str, dict[str, float]] = {}
    for pos, orig_i in enumerate(sl_idx):
        k = str(keys[int(orig_i)])
        r_vals = [float(fr[pos]) for fr in fam_ranks_sl if math.isfinite(float(fr[pos]))]
        if r_vals:
            max_r = max(r_vals)
            med_r = float(np.median(r_vals))
            n_top1 = sum(1 for r in r_vals if r <= 1.5) / float(len(r_vals))
            n_top3 = sum(1 for r in r_vals if r <= 3.5) / float(len(r_vals))
        else:
            max_r = default_rank
            med_r = default_rank
            n_top1 = 0.0
            n_top3 = 0.0
        out[k] = {
            "max_fam_rank": max_r,
            "med_fam_rank": med_r,
            "log1p_max_fam_rank": math.log1p(max(0.0, max_r)),
            "log1p_med_fam_rank": math.log1p(max(0.0, med_r)),
            "n_fams_top1": n_top1,
            "n_fams_top3": n_top3,
            "w13c1_z_blend": float(z_blend_sl[pos]),
        }
    return out


# ---------------------------------------------------------------------------
# Feature Extraction for the Three Heads
# ---------------------------------------------------------------------------

def _default_consensus() -> dict[str, float]:
    return {
        "max_fam_rank": 25.0,
        "med_fam_rank": 25.0,
        "log1p_max_fam_rank": math.log1p(25.0),
        "log1p_med_fam_rank": math.log1p(25.0),
        "n_fams_top1": 0.0,
        "n_fams_top3": 0.0,
        "w13c1_z_blend": 0.0,
    }


def extract_known_features(
    known_rows: Sequence[Mapping[str, Any]],
    consensus_by_key: Mapping[str, Mapping[str, float]],
    *,
    best_novel_p: float = 0.0,
) -> np.ndarray:
    """Extract `(K, len(KNOWN_FEATURES))` float64 matrix for known shortlist top-K rows."""
    k_n = len(known_rows)
    if k_n == 0:
        return np.zeros((0, len(KNOWN_FEATURES)), dtype=np.float64)

    tots = np.array([_safe_float(r.get("score"), 0.0) for r in known_rows], dtype=np.float64)
    sps = np.array([_safe_float(r.get("sp_plus_f"), 0.0) for r in known_rows], dtype=np.float64)
    top1_tot = float(tots[0])
    max_sp = float(np.max(sps)) if k_n else 0.0
    if k_n >= 2:
        order_sp = np.argsort(-sps, kind="mergesort")
        sp_best_idx = int(order_sp[0])
        sp_second = float(sps[int(order_sp[1])])
    else:
        sp_best_idx = 0
        sp_second = max_sp

    X = np.zeros((k_n, len(KNOWN_FEATURES)), dtype=np.float64)
    bn_p = _clip(_safe_float(best_novel_p, 0.0), 0.0, 1.0)
    def_c = _default_consensus()

    for i, r in enumerate(known_rows):
        rnk = i + 1
        key = str(r.get("key", ""))
        c = consensus_by_key.get(key, def_c)
        tot_next = float(tots[i + 1]) if (i + 1) < k_n else float(tots[i]) - 2.0
        tot_margin_next = _clip(float(tots[i]) - tot_next, -10.0, 10.0)
        tot_minus_top1 = _clip(float(tots[i]) - top1_tot, -15.0, 0.0)
        best_other_sp = sp_second if i == sp_best_idx else max_sp
        sp_margin_other = _clip(float(sps[i]) - best_other_sp, -10.0, 10.0)
        sp_minus_maxk = _clip(float(sps[i]) - max_sp, -10.0, 0.0)
        is_ann = 1.0 if bool(r.get("is_annotated", False)) else 0.0
        lib_sim = _clip(_safe_float(r.get("lib_sim"), 0.0), 0.0, 1.0)

        X[i, 0] = 1.0 / float(rnk)
        X[i, 1] = 1.0 if rnk == 1 else 0.0
        X[i, 2] = 1.0 if rnk == 2 else 0.0
        X[i, 3] = 1.0 if rnk == 3 else 0.0
        X[i, 4] = tot_margin_next
        X[i, 5] = tot_minus_top1
        X[i, 6] = sp_margin_other
        X[i, 7] = sp_minus_maxk
        X[i, 8] = _safe_float(c.get("log1p_max_fam_rank"), def_c["log1p_max_fam_rank"])
        X[i, 9] = _safe_float(c.get("log1p_med_fam_rank"), def_c["log1p_med_fam_rank"])
        X[i, 10] = _safe_float(c.get("n_fams_top1"), 0.0)
        X[i, 11] = _safe_float(c.get("n_fams_top3"), 0.0)
        X[i, 12] = _clip(_safe_float(c.get("w13c1_z_blend"), 0.0), -6.0, 6.0)
        X[i, 13] = is_ann
        X[i, 14] = lib_sim
        X[i, 15] = bn_p
    return X


def _known_top1_context(
    known_rows: Sequence[Mapping[str, Any]],
    consensus_by_key: Mapping[str, Mapping[str, float]],
) -> dict[str, float]:
    def_c = _default_consensus()
    if not known_rows:
        return {
            "top1_sp": 0.0,
            "max_sp": 0.0,
            "top1_log1p_max_fam_rank": def_c["log1p_max_fam_rank"],
            "top1_tot_margin": 0.0,
            "top1_is_annotated": 0.0,
            "top1_lib_sim": 0.0,
        }
    sps = [_safe_float(r.get("sp_plus_f"), 0.0) for r in known_rows]
    k0 = str(known_rows[0].get("key", ""))
    c0 = consensus_by_key.get(k0, def_c)
    tot0 = _safe_float(known_rows[0].get("score"), 0.0)
    tot1 = _safe_float(known_rows[1].get("score"), tot0 - 2.0) if len(known_rows) >= 2 else tot0 - 2.0
    return {
        "top1_sp": float(sps[0]),
        "max_sp": float(max(sps)),
        "top1_log1p_max_fam_rank": _safe_float(c0.get("log1p_max_fam_rank"), def_c["log1p_max_fam_rank"]),
        "top1_tot_margin": _clip(tot0 - tot1, -10.0, 10.0),
        "top1_is_annotated": 1.0 if bool(known_rows[0].get("is_annotated", False)) else 0.0,
        "top1_lib_sim": _clip(_safe_float(known_rows[0].get("lib_sim"), 0.0), 0.0, 1.0),
    }


def extract_novel_features(
    novel_rows: Sequence[Mapping[str, Any]],
    novel_spec_probs: np.ndarray,
    known_rows: Sequence[Mapping[str, Any]],
    consensus_by_key: Mapping[str, Mapping[str, float]],
) -> np.ndarray:
    """Extract `(N, len(NOVEL_FEATURES))` float64 matrix for Reach novel candidates."""
    n = len(novel_rows)
    if n == 0:
        return np.zeros((0, len(NOVEL_FEATURES)), dtype=np.float64)

    p_arr = np.clip(np.asarray(novel_spec_probs, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    if len(p_arr) != n:
        raise ValueError(f"Length mismatch: novel_rows={n}, novel_spec_probs={len(p_arr)}")
    kctx = _known_top1_context(known_rows, consensus_by_key)

    order = np.argsort(-p_arr, kind="mergesort")
    top1_idx = int(order[0])
    top1_p = float(p_arr[top1_idx])
    second_p = float(p_arr[int(order[1])]) if n >= 2 else 0.0

    X = np.zeros((n, len(NOVEL_FEATURES)), dtype=np.float64)
    for j, r in enumerate(novel_rows):
        pj = float(p_arr[j])
        p_vs_sec = (pj - second_p) if j == top1_idx else (pj - top1_p)
        sp_j = _safe_float(r.get("sp_plus_f"), 0.0)
        X[j, 0] = _logit(pj)
        X[j, 1] = pj
        X[j, 2] = p_vs_sec
        X[j, 3] = 1.0 if j == top1_idx else 0.0
        X[j, 4] = _clip(sp_j - kctx["top1_sp"], -10.0, 10.0)
        X[j, 5] = _clip(sp_j - kctx["max_sp"], -10.0, 10.0)
        X[j, 6] = _clip(_safe_float(r.get("parent_modcos"), 0.0), 0.0, 1.0)
        X[j, 7] = _clip(_safe_float(r.get("dd_composite"), 0.0), -2.0, 2.0)
        X[j, 8] = kctx["top1_log1p_max_fam_rank"]
        X[j, 9] = kctx["top1_tot_margin"]
        X[j, 10] = kctx["top1_is_annotated"]
        X[j, 11] = kctx["top1_lib_sim"]
        X[j, 12] = math.log1p(max(0.0, _safe_float(r.get("n_routes"), 1.0)))
    return X


def extract_vouched_features(
    vouched_rows: Sequence[Mapping[str, Any]],
    vouched_spec_probs: np.ndarray,
    known_rows: Sequence[Mapping[str, Any]],
    consensus_by_key: Mapping[str, Mapping[str, float]],
    *,
    best_novel_p: float = 0.0,
) -> np.ndarray:
    """Extract `(V, len(VOUCHED_FEATURES))` float64 matrix for `#78` vouched DB candidates."""
    v_n = len(vouched_rows)
    if v_n == 0:
        return np.zeros((0, len(VOUCHED_FEATURES)), dtype=np.float64)

    p_arr = np.clip(np.asarray(vouched_spec_probs, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    if len(p_arr) != v_n:
        raise ValueError(f"Length mismatch: vouched_rows={v_n}, vouched_spec_probs={len(p_arr)}")
    kctx = _known_top1_context(known_rows, consensus_by_key)
    def_c = _default_consensus()
    bn_p = _clip(_safe_float(best_novel_p, 0.0), 0.0, 1.0)

    X = np.zeros((v_n, len(VOUCHED_FEATURES)), dtype=np.float64)
    for i, r in enumerate(vouched_rows):
        pv = float(p_arr[i])
        key = str(r.get("key", ""))
        c = consensus_by_key.get(key, def_c)
        sp_v = _safe_float(r.get("sp_plus_f"), 0.0)
        base_rnk = max(4.0, _safe_float(r.get("base_rank", r.get("rank", 25)), 25.0))
        X[i, 0] = _logit(pv)
        X[i, 1] = pv
        X[i, 2] = _clip(_safe_float(r.get("parent_modcos"), 0.0), 0.0, 1.0)
        X[i, 3] = _clip(_safe_float(r.get("dd_composite"), 0.0), -2.0, 2.0)
        X[i, 4] = _clip(sp_v - kctx["top1_sp"], -10.0, 10.0)
        X[i, 5] = _clip(sp_v - kctx["max_sp"], -10.0, 10.0)
        X[i, 6] = _safe_float(c.get("log1p_max_fam_rank"), def_c["log1p_max_fam_rank"])
        X[i, 7] = _safe_float(c.get("n_fams_top3"), 0.0)
        X[i, 8] = _clip(_safe_float(c.get("w13c1_z_blend"), 0.0), -6.0, 6.0)
        X[i, 9] = 1.0 / base_rnk
        X[i, 10] = kctx["top1_log1p_max_fam_rank"]
        X[i, 11] = kctx["top1_is_annotated"]
        X[i, 12] = bn_p
        X[i, 13] = math.log1p(max(0.0, _safe_float(r.get("n_routes"), 1.0)))
    return X


# ---------------------------------------------------------------------------
# Pure-NumPy Calibrated Logistic Head (with Sign Constraints)
# ---------------------------------------------------------------------------

@dataclass
class PureNumpyLogisticHead:
    """Standardized L2-regularized logistic head with pure-NumPy inference & JSON export."""

    features: tuple[str, ...]
    mean: list[float]
    scale: list[float]
    coef: list[float]
    intercept: float
    monotone_signs: dict[str, int] = field(default_factory=dict)

    def predict_logit(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.size == 0:
            return np.zeros(0, dtype=np.float64)
        mu = np.asarray(self.mean, dtype=np.float64)
        sd = np.asarray(self.scale, dtype=np.float64)
        w = np.asarray(self.coef, dtype=np.float64)
        xs = (np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0) - mu) / sd
        return xs @ w + float(self.intercept)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _sigmoid(self.predict_logit(X))

    def to_dict(self) -> dict[str, Any]:
        return {
            "features": list(self.features),
            "mean": [float(x) for x in self.mean],
            "scale": [float(x) for x in self.scale],
            "coef": [float(x) for x in self.coef],
            "intercept": float(self.intercept),
            "monotone_signs": {str(k): int(v) for k, v in self.monotone_signs.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PureNumpyLogisticHead":
        return cls(
            features=tuple(str(f) for f in data["features"]),
            mean=[float(x) for x in data["mean"]],
            scale=[float(x) for x in data["scale"]],
            coef=[float(x) for x in data["coef"]],
            intercept=float(data["intercept"]),
            monotone_signs={str(k): int(v) for k, v in data.get("monotone_signs", {}).items()},
        )


def fit_monotone_logistic_head(
    X: np.ndarray,
    y: np.ndarray,
    features: Sequence[str],
    *,
    monotone_signs: Mapping[str, int] | None = None,
    sample_weight: np.ndarray | None = None,
    l2: float = 5.0,
) -> PureNumpyLogisticHead:
    """Fit a strictly convex sign-constrained L2 logistic head via L-BFGS-B."""
    from scipy.optimize import minimize

    arr = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    y_arr = np.asarray(y, dtype=np.float64)
    n, d = arr.shape
    if d != len(features):
        raise ValueError(f"Feature dim mismatch: X has {d}, features has {len(features)}")

    mono = dict(monotone_signs or {})
    if n == 0 or float(y_arr.sum()) <= 0.0 or float((1.0 - y_arr).sum()) <= 0.0:
        p0 = _clip(float(np.mean(y_arr)) if n > 0 else 1e-4, 1e-5, 1.0 - 1e-5)
        return PureNumpyLogisticHead(
            features=tuple(features),
            mean=[0.0] * d,
            scale=[1.0] * d,
            coef=[0.0] * d,
            intercept=math.log(p0 / (1.0 - p0)),
            monotone_signs=mono,
        )

    sw = (
        np.ones(n, dtype=np.float64)
        if sample_weight is None
        else np.maximum(np.asarray(sample_weight, dtype=np.float64), 0.0)
    )
    sw_sum = float(np.sum(sw))
    if sw_sum <= 0.0:
        sw = np.ones(n, dtype=np.float64)
        sw_sum = float(n)
    sw_norm = sw / sw_sum

    mu = np.sum(arr * sw_norm[:, None], axis=0)
    var = np.sum(((arr - mu[None, :]) ** 2) * sw_norm[:, None], axis=0)
    sd = np.sqrt(np.maximum(var, 0.0))
    sd = np.where(sd > 1e-8, sd, 1.0)
    Xs = (arr - mu[None, :]) / sd[None, :]

    p_bar = _clip(float(np.sum(sw_norm * y_arr)), 1e-5, 1.0 - 1e-5)
    x0 = np.zeros(d + 1, dtype=np.float64)
    x0[d] = math.log(p_bar / (1.0 - p_bar))

    bounds: list[tuple[float | None, float | None]] = []
    for f in features:
        sgn = int(mono.get(f, 0))
        if sgn > 0:
            bounds.append((0.0, None))
        elif sgn < 0:
            bounds.append((None, 0.0))
        else:
            bounds.append((None, None))
    bounds.append((None, None))  # intercept unconstrained

    reg = float(l2) / float(max(sw_sum, 1.0))

    def _loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[:d]
        b = params[d]
        z = np.clip(Xs @ w + b, -35.0, 35.0)
        # Stable log-loss: log(1 + exp(z)) - y * z
        loss_vec = np.logaddexp(0.0, z) - y_arr * z
        loss = float(np.sum(sw_norm * loss_vec)) + 0.5 * reg * float(np.dot(w, w))
        p = 1.0 / (1.0 + np.exp(-z))
        diff = sw_norm * (p - y_arr)
        grad = np.empty(d + 1, dtype=np.float64)
        grad[:d] = Xs.T @ diff + reg * w
        grad[d] = float(np.sum(diff))
        return loss, grad

    res = minimize(_loss_and_grad, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 400, "ftol": 1e-12})
    w_fit = res.x[:d]
    b_fit = float(res.x[d])
    # Enforce exact sign constraints against tiny floating rounding
    for j, f in enumerate(features):
        sgn = int(mono.get(f, 0))
        if sgn > 0 and w_fit[j] < 0.0:
            w_fit[j] = 0.0
        elif sgn < 0 and w_fit[j] > 0.0:
            w_fit[j] = 0.0

    return PureNumpyLogisticHead(
        features=tuple(features),
        mean=[float(x) for x in mu],
        scale=[float(x) for x in sd],
        coef=[float(x) for x in w_fit],
        intercept=b_fit,
        monotone_signs=mono,
    )


# ---------------------------------------------------------------------------
# Allocator Config, Model, and Exact Expected-MRR@25 Slot Assignment
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BayesSlotAllocatorConfig:
    """Configuration for the 3-way Bayes Expected-MRR Rank-1..25 allocator."""

    enabled: bool = False
    protect_library_hits: bool = True
    preserve_known_order: bool = True
    allow_novel: bool = True
    allow_vouched: bool = True
    # Conservative Rank-1 guard (Arm A: lock_rank1=True or rank1_known_scale > 1.0)
    lock_rank1: bool = False
    vouch_lock_rank1: bool = True
    rank1_known_scale: float = 1.0
    # Calibration multipliers on novel/vouched posterior probabilities (1.0 = pure Bayes)
    novel_prob_scale: float = 1.0
    vouch_prob_scale: float = 1.0
    # Optional minimum probability floors for admission
    min_novel_prob: float = 0.0
    min_vouch_prob: float = 0.0
    # Optional caps on inserted novel / vouched candidates in top-25
    max_novel_insertions: int = 25
    max_vouch_insertions: int = 25

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BayesSlotAllocatorConfig":
        valid = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in valid})


@dataclass
class BayesSlotAllocator:
    """Pure-NumPy 3-way Bayes Expected-MRR Rank-1..25 allocator."""

    known_head: PureNumpyLogisticHead
    novel_head: PureNumpyLogisticHead
    vouched_head: PureNumpyLogisticHead
    config: BayesSlotAllocatorConfig = field(default_factory=lambda: BayesSlotAllocatorConfig(enabled=True))
    metadata: dict[str, Any] = field(default_factory=dict)

    def predict_posteriors(
        self,
        known_rows: Sequence[Mapping[str, Any]],
        consensus_by_key: Mapping[str, Mapping[str, float]],
        *,
        novel_rows: Sequence[Mapping[str, Any]] = (),
        novel_spec_probs: np.ndarray | None = None,
        vouched_rows: Sequence[Mapping[str, Any]] = (),
        vouched_spec_probs: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict calibrated `(p_known, p_novel, p_vouched)` for a single query."""
        n_nov = len(novel_rows)
        if n_nov > 0:
            np_arr = (
                np.asarray(novel_spec_probs, dtype=np.float64)
                if novel_spec_probs is not None
                else np.full(n_nov, 0.5, dtype=np.float64)
            )
            best_nov_p = float(np.max(np_arr)) if len(np_arr) else 0.0
            X_nov = extract_novel_features(novel_rows, np_arr, known_rows, consensus_by_key)
            p_novel = self.novel_head.predict_proba(X_nov)
        else:
            best_nov_p = 0.0
            p_novel = np.zeros(0, dtype=np.float64)

        X_kn = extract_known_features(known_rows, consensus_by_key, best_novel_p=best_nov_p)
        p_known = self.known_head.predict_proba(X_kn)
        if self.config.preserve_known_order and len(p_known) > 1:
            p_known = np.minimum.accumulate(p_known)

        n_v = len(vouched_rows)
        if n_v > 0:
            vp_arr = (
                np.asarray(vouched_spec_probs, dtype=np.float64)
                if vouched_spec_probs is not None
                else np.full(n_v, 0.5, dtype=np.float64)
            )
            X_v = extract_vouched_features(
                vouched_rows, vp_arr, known_rows, consensus_by_key, best_novel_p=best_nov_p
            )
            p_vouched = self.vouched_head.predict_proba(X_v)
        else:
            p_vouched = np.zeros(0, dtype=np.float64)

        return p_known, p_novel, p_vouched

    def allocate(
        self,
        known_rows: Sequence[Mapping[str, Any]],
        consensus_by_key: Mapping[str, Mapping[str, float]],
        *,
        novel_rows: Sequence[Mapping[str, Any]] = (),
        novel_spec_probs: np.ndarray | None = None,
        vouched_rows: Sequence[Mapping[str, Any]] = (),
        vouched_spec_probs: np.ndarray | None = None,
        promoted_fallback_rows: Sequence[Mapping[str, Any]] | None = None,
        config_override: BayesSlotAllocatorConfig | None = None,
        top_k: int = 25,
    ) -> list[dict[str, Any]]:
        """Allocate top-K slots by exact Bayes expected-MRR@K maximization."""
        cfg = config_override if config_override is not None else self.config
        if not cfg.enabled or not known_rows:
            return [dict(r) for r in known_rows[:top_k]]

        # Hard invariant: allocator is trained strictly on !promoted molecules; on promoted
        # library hits return the baseline/specialist fallback list untouched (0 Cond A & Cond B harm).
        if cfg.protect_library_hits and any(bool(r.get("promoted", False)) for r in known_rows):
            fb = promoted_fallback_rows if promoted_fallback_rows is not None else known_rows
            return [dict(r) for r in fb[:top_k]]

        p_known, p_novel, p_vouched = self.predict_posteriors(
            known_rows,
            consensus_by_key,
            novel_rows=novel_rows if cfg.allow_novel else (),
            novel_spec_probs=novel_spec_probs if cfg.allow_novel else None,
            vouched_rows=vouched_rows if cfg.allow_vouched else (),
            vouched_spec_probs=vouched_spec_probs if cfg.allow_vouched else None,
        )
        return allocate_from_posteriors(
            known_rows=known_rows,
            p_known=p_known,
            novel_rows=novel_rows if cfg.allow_novel else (),
            p_novel=p_novel if cfg.allow_novel else np.zeros(0, dtype=np.float64),
            vouched_rows=vouched_rows if cfg.allow_vouched else (),
            p_vouched=p_vouched if cfg.allow_vouched else np.zeros(0, dtype=np.float64),
            promoted_fallback_rows=promoted_fallback_rows,
            config=cfg,
            top_k=top_k,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": ALLOCATOR_JSON_SCHEMA,
            "known_head": self.known_head.to_dict(),
            "novel_head": self.novel_head.to_dict(),
            "vouched_head": self.vouched_head.to_dict(),
            "config": self.config.to_dict(),
            "metadata": dict(self.metadata),
        }

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BayesSlotAllocator":
        if data.get("schema_version") != ALLOCATOR_JSON_SCHEMA:
            raise ValueError(f"Unexpected schema_version: {data.get('schema_version')!r}")
        return cls(
            known_head=PureNumpyLogisticHead.from_dict(data["known_head"]),
            novel_head=PureNumpyLogisticHead.from_dict(data["novel_head"]),
            vouched_head=PureNumpyLogisticHead.from_dict(data["vouched_head"]),
            config=BayesSlotAllocatorConfig.from_dict(data.get("config", {})),
            metadata=dict(data.get("metadata", {})),
        )

    @classmethod
    def load_json(cls, path: Path) -> "BayesSlotAllocator":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def allocate_from_posteriors(
    known_rows: Sequence[Mapping[str, Any]],
    p_known: np.ndarray,
    *,
    novel_rows: Sequence[Mapping[str, Any]] = (),
    p_novel: np.ndarray | None = None,
    vouched_rows: Sequence[Mapping[str, Any]] = (),
    p_vouched: np.ndarray | None = None,
    promoted_fallback_rows: Sequence[Mapping[str, Any]] | None = None,
    config: BayesSlotAllocatorConfig | None = None,
    top_k: int = 25,
) -> list[dict[str, Any]]:
    """Exact expected-MRR@K slot allocator from precomputed `(p_known, p_novel, p_vouched)`.

    Maximizes `sum_{r=1}^{top_k} (1/r) * p_eff(pi(r))` over deduplicated keys (`0` duplicates).
    """
    cfg = config if config is not None else BayesSlotAllocatorConfig(enabled=True)
    if not cfg.enabled or not known_rows:
        return [dict(r) for r in known_rows[:top_k]]

    # Hard invariant: allocator is trained strictly on !promoted molecules; on promoted
    # library hits preserve the baseline/specialist admitted list untouched.
    if cfg.protect_library_hits and any(bool(r.get("promoted", False)) for r in known_rows):
        fb = promoted_fallback_rows if promoted_fallback_rows is not None else known_rows
        return [dict(r) for r in fb[:top_k]]

    pk = np.asarray(p_known, dtype=np.float64).copy()
    if cfg.preserve_known_order and len(pk) > 1:
        pk = np.minimum.accumulate(pk)

    # Apply conservative Rank-1 scale if configured (1.0 = pure Bayes)
    if len(pk) > 0 and cfg.rank1_known_scale != 1.0:
        pk[0] = pk[0] * float(cfg.rank1_known_scale)

    # Unified candidate table keyed by physical molecule key (strict 0 duplicates)
    # Entry tuple: (p_eff, tie_src, tie_base_rank, tie_score, key, row_dict)
    # tie_src: 0=known, 1=vouched, 2=novel (preserves base known order on exact ties)
    by_key: dict[str, tuple[float, int, int, float, str, dict[str, Any]]] = {}

    for i, r in enumerate(known_rows):
        k = str(r["key"])
        if k in by_key:
            continue
        rc = dict(r)
        p_val = float(pk[i]) if i < len(pk) else 0.0
        rc["bayes_prob"] = p_val
        rc["bayes_origin"] = "known"
        by_key[k] = (p_val, 0, i + 1, -_safe_float(r.get("score"), 0.0), k, rc)

    # Vouched unannotated DB candidates (#78)
    if cfg.allow_vouched and len(vouched_rows) > 0 and p_vouched is not None and len(p_vouched) > 0:
        pv_arr = np.asarray(p_vouched, dtype=np.float64) * float(cfg.vouch_prob_scale)
        v_order = np.argsort(-pv_arr, kind="mergesort")
        n_v_used = 0
        rank1_cap = (float(pk[0]) - 1e-12) if (cfg.vouch_lock_rank1 and len(pk) > 0) else float("inf")
        for idx in v_order:
            if n_v_used >= cfg.max_vouch_insertions:
                break
            ii = int(idx)
            pv = float(pv_arr[ii])
            if pv < float(cfg.min_vouch_prob):
                break
            pv_eff = min(pv, rank1_cap)
            vr = vouched_rows[ii]
            vk = str(vr["key"])
            if vk in by_key:
                # Never demote an existing known row; promote only if vouched posterior is strictly higher
                prev = by_key[vk]
                if pv_eff > prev[0]:
                    rc = dict(prev[5])
                    rc["bayes_prob"] = pv_eff
                    rc["bayes_origin"] = "vouched_db"
                    by_key[vk] = (pv_eff, 1, prev[2], prev[3], vk, rc)
                    n_v_used += 1
            else:
                rc = dict(vr)
                rc["is_generated"] = False
                rc["promoted"] = False
                rc["source"] = str(vr.get("source", "vouched_db"))
                rc["score"] = _safe_float(vr.get("score", vr.get("sp_plus_f", 0.0)), 0.0)
                rc["bayes_prob"] = pv_eff
                rc["bayes_origin"] = "vouched_db"
                base_r = int(max(4, round(_safe_float(vr.get("base_rank", vr.get("rank", 999)), 999.0))))
                by_key[vk] = (pv_eff, 1, base_r, -rc["score"], vk, rc)
                n_v_used += 1

    # Novel Reach-generated candidates (T15 Specialist v3)
    if cfg.allow_novel and len(novel_rows) > 0 and p_novel is not None and len(p_novel) > 0:
        pn_arr = np.asarray(p_novel, dtype=np.float64) * float(cfg.novel_prob_scale)
        n_order = np.argsort(-pn_arr, kind="mergesort")
        n_nov_used = 0
        rank1_cap = (float(pk[0]) - 1e-12) if (cfg.lock_rank1 and len(pk) > 0) else float("inf")
        for idx in n_order:
            if n_nov_used >= cfg.max_novel_insertions:
                break
            ii = int(idx)
            pn = float(pn_arr[ii])
            if pn < float(cfg.min_novel_prob):
                break
            pn_eff = min(pn, rank1_cap)
            nr = novel_rows[ii]
            nk = str(nr["key"])
            if nk in by_key:
                # Never duplicate an existing DB candidate key
                continue
            rc = dict(nr)
            rc["is_generated"] = True
            rc["promoted"] = False
            rc["source"] = str(nr.get("primary_source") or nr.get("source") or "deep_reach")
            rc["score"] = _safe_float(nr.get("score", nr.get("sp_plus_f", 0.0)), 0.0)
            rc["spectral"] = _safe_float(nr.get("spectral", nr.get("sp_neural", 0.0)), 0.0)
            rc["formula"] = _safe_float(nr.get("formula", 0.0), 0.0)
            sim_v = nr.get("simulated", nr.get("glacier_v2", float("nan")))
            rc["simulated"] = float(sim_v) if sim_v is not None else float("nan")
            rc["bayes_prob"] = pn_eff
            rc["bayes_origin"] = "novel_gen"
            by_key[nk] = (pn_eff, 2, 10_000 + ii, -rc["score"], nk, rc)
            n_nov_used += 1

    # Pin known_rows[0] at slot 1 when lock_rank1 is True
    pinned_entries: list[tuple[float, int, int, float, str, dict[str, Any]]] = []
    if cfg.lock_rank1 and len(known_rows) > 0:
        k0 = str(known_rows[0]["key"])
        if k0 in by_key:
            pinned_entries.append(by_key.pop(k0))

    rest = sorted(by_key.values(), key=lambda t: (-t[0], t[1], t[2], t[3], t[4]))
    ordered = (pinned_entries + rest)[:top_k]

    out: list[dict[str, Any]] = []
    for rnk, entry in enumerate(ordered, start=1):
        row = dict(entry[5])
        row["rank"] = rnk
        out.append(row)
    return out


def extract_live_vouched_db_rows(
    raw_generated: Sequence[Mapping[str, Any]],
    shortlist_rows: Sequence[Mapping[str, Any]],
    *,
    min_base_rank: int = 4,
) -> list[dict[str, Any]]:
    """Extract live `#78` parent-grounded vouched unannotated shortlisted DB rows (zero offline cache).

    Matches live Reach-generated structures against unannotated (`is_annotated == False`)
    shortlisted DB candidates at base Rank `>= min_base_rank`, excluding self-seeding
    (`cand_key == best_parent_key`).
    """
    if not raw_generated or not shortlist_rows:
        return []
    elig_by_key: dict[str, Mapping[str, Any]] = {}
    for pos, r in enumerate(shortlist_rows, start=1):
        base_rnk = int(round(_safe_float(r.get("rank", pos), float(pos))))
        if base_rnk < int(min_base_rank):
            continue
        if bool(r.get("is_annotated", False)):
            continue
        elig_by_key[str(r["key"])] = r

    if not elig_by_key:
        return []

    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for g in raw_generated:
        is_pg = bool(
            g.get("has_vnp1", False)
            or g.get("has_vnp2", False)
            or g.get("has_glyco_parent", False)
            or g.get("has_mmp_parent", False)
        )
        if not is_pg:
            continue
        ck = str(g.get("key", ""))
        if not ck or ck in seen or ck not in elig_by_key:
            continue
        pk = str(g.get("best_parent_key") or "").strip()
        if pk and pk == ck:
            continue
        sr = elig_by_key[ck]
        seen.add(ck)
        f_val = _safe_float(sr.get("formula"), 0.0)
        sp_neural = _safe_float(sr.get("sp_neural", sr.get("sp_all", _safe_float(sr.get("sp_plus_f"), 0.0) - f_val)), 0.0)
        sp_plus_f = _safe_float(sr.get("sp_plus_f"), sp_neural + f_val)
        out.append({
            **dict(g),
            "key": ck,
            "smiles": str(sr.get("smiles") or g.get("smiles") or ""),
            "formula_key": int(sr.get("formula_key", g.get("formula_key", 0))),
            "formula_rank": int(sr.get("formula_rank", g.get("formula_rank", 1))),
            "formula": f_val,
            "sp_neural": sp_neural,
            "sp_plus_f": sp_plus_f,
            "score": _safe_float(sr.get("score"), sp_plus_f),
            "base_rank": int(sr.get("rank", min_base_rank)),
            "rank": int(sr.get("rank", min_base_rank)),
            "glacier_v2": _safe_float(sr.get("glacier_v2"), float("nan")),
            "ranker_z": _safe_float(sr.get("ranker_z", sr.get("cos_ens4")), float("nan")),
            "flare_v1": _safe_float(sr.get("flare_v1"), float("nan")),
            "flare_v2": _safe_float(sr.get("flare_v2"), float("nan")),
            "iceberg_bf": _safe_float(sr.get("iceberg_bf"), float("nan")),
        })
    return out

