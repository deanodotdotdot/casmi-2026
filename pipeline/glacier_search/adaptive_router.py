"""Adaptive Per-Query Kaggle Compute Router & Hard Wall-Clock Budget Controller (Track O5).

Routes W1-A v2 Class 3 search GPU compute strictly to uncertain queries using causal,
test-time-available confidence signals from the 0.494 known-DB shortlist (before seeing
any truth), and dynamically scales per-tier candidate widths so total batch runtime is
mathematically guaranteed <= target_minutes inside Kaggle's 9-hour (540 min) 2x T4 cap.

Tiers:
  - TIER_SKIP (0): High-confidence promoted or high-score/high-margin/high-spectral-match
    known-DB hits (0 search GPU sec, 0.0000 top-1 harm guaranteed).
  - TIER_STANDARD (1): Moderately uncertain queries (1x search width).
  - TIER_DEEP (2): Empty-DB (n_known == 0) or low-confidence unpromoted queries where
    Class 3 probability is highest (2x-4x wider search width).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

SCHEMA_VERSION = "w16_o5_adaptive_router/v1"

TIER_SKIP = 0
TIER_STANDARD = 1
TIER_DEEP = 2

TIER_NAMES: dict[int, str] = {
    TIER_SKIP: "SKIP",
    TIER_STANDARD: "STANDARD",
    TIER_DEEP: "DEEP",
}

# Forbidden truth / evaluation keys that must never enter routing decisions.
FORBIDDEN_TRUTH_KEYS: frozenset[str] = frozenset({
    "condition",
    "cond",
    "stratum",
    "is_c3",
    "is_truth",
    "truth_keys",
    "truth_smiles",
    "truth_key",
    "truth_in_set",
    "truth_in_known",
    "truth_in_novel",
    "top1_hit",
    "mrr",
    "base_mrr",
    "answer_key",
    "tanimoto_to_truth",
    "tanimoto_to_truth_eval_only",
    "is_answer",
    "round_found",
    "rescued",
})

# Kaggle 2x T4 runtime envelope constants & provenance:
# - KAGGLE_HARD_CAP_MIN (540.0) is Kaggle's hard 9-hour notebook limit.
# - Measured hidden-test runtimes on 2x T4 (pipeline/deploy/SUBMISSIONS.md):
#     * 59382872 (0.492 w13c1-p59v2): <= 103 min
#     * 59413117 (0.492 probe): <= 100 min
#     * 59421778 (w14-fast-bundle): <= 115 min
#     * 59542674 (0.494 + live 2-hop + C3Placer): ~155 min
#     * 59504538 (0.494 w15_0492_anacross): 10-query commit smoke = 546 s (350.7 s pipeline);
#       full hidden-test runtime is not logged separately, so 120.0 min is a planning projection
#       interpolated between 59421778 (<= 115 min) and 59542674 (~155 min).
# - W1-A v2 candidate latency (pipeline/results/w16_w1a_glacier_search/w1a_l4_analysis.json):
#     * Observed unaccelerated L4 measurement (pure-Python RDKit): 65.019 ms/row.
#     * Assumed accelerated FP16 2x T4 planning parameter: 18.0 ms/row (assumed_t4_s_per_row_fp16).
# - Per-query (2.0 s) and batch setup (60.0 s) overheads are planning allowances, not measured constants.
KAGGLE_HARD_CAP_MIN = 540.0
KAGGLE_SAFETY_MARGIN_MIN = 60.0
KAGGLE_USABLE_BUDGET_MIN = KAGGLE_HARD_CAP_MIN - KAGGLE_SAFETY_MARGIN_MIN  # 480.0 min
PROJECTED_BASELINE_0494_MIN = 120.0  # Planning projection for 0.494 on 2x T4 (see provenance above)
DEFAULT_BASELINE_0494_MIN = PROJECTED_BASELINE_0494_MIN  # Backwards-compatible alias
OBSERVED_W1A_MS_PER_CAND_L4_UNACCEL = 65.019  # Measured on Colab L4 without _fast_chem_native.so
ASSUMED_W1A_MS_PER_CAND_2XT4 = 18.0  # Assumed accelerated FP16 2x T4 planning rate (w1a_l4_analysis.json)
DEFAULT_W1A_MS_PER_CAND_2XT4 = ASSUMED_W1A_MS_PER_CAND_2XT4  # Backwards-compatible alias
PLANNING_FIXED_QUERY_OVERHEAD_S = 2.0  # Planning allowance per routed query
DEFAULT_FIXED_QUERY_OVERHEAD_S = PLANNING_FIXED_QUERY_OVERHEAD_S
PLANNING_BATCH_SETUP_OVERHEAD_S = 60.0  # Planning allowance for one-time setup
DEFAULT_BATCH_SETUP_OVERHEAD_S = PLANNING_BATCH_SETUP_OVERHEAD_S


def _finite_or_nan(val: Any) -> float:
    if val is None:
        return math.nan
    try:
        f = float(val)
    except (TypeError, ValueError):
        return math.nan
    return f if math.isfinite(f) else math.nan


def validate_causal_inputs(mapping: Mapping[str, Any]) -> None:
    """Raise ValueError if any forbidden truth/leakage key is present in mapping."""
    bad = sorted(k for k in mapping.keys() if str(k) in FORBIDDEN_TRUTH_KEYS)
    if bad:
        raise ValueError(f"Forbidden non-causal / truth keys passed to adaptive router: {bad}")


@dataclass(frozen=True)
class QueryConfidenceFeatures:
    """Strictly causal, test-time-available confidence features from the 0.494 known-DB shortlist."""

    query_id: str
    is_promoted: bool
    n_known_candidates: int
    top1_score: float = math.nan
    margin_12: float = math.nan
    top1_sp_plus_f: float = math.nan
    sp_margin_12: float = math.nan
    top1_glacier_v2: float = math.nan
    top1_flare_v2: float = math.nan
    top1_w13_c1: float = math.nan
    top1_anacross: float = math.nan
    formula_top1_prob: float = math.nan
    formula_entropy: float = math.nan

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_query_features(
    shortlist_df: Any,
    *,
    perm: Sequence[int] | np.ndarray | None = None,
    is_promoted: bool = False,
    query_id: str = "",
) -> QueryConfidenceFeatures:
    """Extract strictly causal confidence features from a 0.494 known-DB shortlist DataFrame.

    Handles edge cases cleanly:
      - Empty shortlist (`n_known_candidates == 0`): all score features are NaN.
      - Singleton shortlist (`n_known_candidates == 1`): `margin_12 = +inf`, `sp_margin_12 = +inf`.
      - Missing optional columns (`w13c1_h2`, `anacross_pot`, `formula_llr`): NaN.
    """
    if shortlist_df is None or len(shortlist_df) == 0:
        return QueryConfidenceFeatures(
            query_id=str(query_id),
            is_promoted=bool(is_promoted),
            n_known_candidates=0,
        )

    n_known = int(len(shortlist_df))
    cols = set(shortlist_df.columns)

    if perm is None:
        if "tot_base" in cols:
            vals = np.nan_to_num(shortlist_df["tot_base"].to_numpy(dtype=np.float64), nan=-1e9)
            order = np.argsort(-vals, kind="mergesort")
        elif "score" in cols:
            vals = np.nan_to_num(shortlist_df["score"].to_numpy(dtype=np.float64), nan=-1e9)
            order = np.argsort(-vals, kind="mergesort")
        else:
            order = np.arange(n_known, dtype=np.int64)
    else:
        order = np.asarray(perm, dtype=np.int64)
        if len(order) == 0:
            return QueryConfidenceFeatures(
                query_id=str(query_id),
                is_promoted=bool(is_promoted),
                n_known_candidates=0,
            )

    i0 = int(order[0])
    i1 = int(order[1]) if len(order) >= 2 else -1

    score_col = "tot_base" if "tot_base" in cols else ("score" if "score" in cols else None)
    if score_col is not None:
        top1_score = _finite_or_nan(shortlist_df[score_col].iat[i0])
        if i1 >= 0:
            s2 = _finite_or_nan(shortlist_df[score_col].iat[i1])
            margin_12 = (top1_score - s2) if (math.isfinite(top1_score) and math.isfinite(s2)) else math.nan
        else:
            margin_12 = math.inf if math.isfinite(top1_score) else math.nan
    else:
        top1_score = math.nan
        margin_12 = math.nan

    if "sp_plus_f" in cols:
        top1_sp_f = _finite_or_nan(shortlist_df["sp_plus_f"].iat[i0])
        if i1 >= 0:
            sp2 = _finite_or_nan(shortlist_df["sp_plus_f"].iat[i1])
            sp_margin_12 = (top1_sp_f - sp2) if (math.isfinite(top1_sp_f) and math.isfinite(sp2)) else math.nan
        else:
            sp_margin_12 = math.inf if math.isfinite(top1_sp_f) else math.nan
    else:
        top1_sp_f = math.nan
        sp_margin_12 = math.nan

    top1_g2 = _finite_or_nan(shortlist_df["glacier_v2"].iat[i0]) if "glacier_v2" in cols else math.nan
    top1_f2 = _finite_or_nan(shortlist_df["flare_v2"].iat[i0]) if "flare_v2" in cols else math.nan
    top1_w13 = _finite_or_nan(shortlist_df["w13c1_h2"].iat[i0]) if "w13c1_h2" in cols else math.nan
    top1_ana = _finite_or_nan(shortlist_df["anacross_pot"].iat[i0]) if "anacross_pot" in cols else math.nan

    f_top1_p = math.nan
    f_ent = math.nan
    if "formula_llr" in cols:
        if "formula_key" in cols:
            f_sub = shortlist_df.drop_duplicates("formula_key")
        else:
            f_sub = shortlist_df
        f_llrs = f_sub["formula_llr"].to_numpy(dtype=np.float64)
        f_llrs = f_llrs[np.isfinite(f_llrs)]
        if len(f_llrs) > 0:
            mx = float(np.max(f_llrs))
            ex = np.exp(np.clip(f_llrs - mx, -60.0, 0.0))
            denom = float(np.sum(ex))
            if denom > 0.0:
                probs = ex / denom
                f_top1_p = float(np.max(probs))
                f_ent = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))

    return QueryConfidenceFeatures(
        query_id=str(query_id),
        is_promoted=bool(is_promoted),
        n_known_candidates=n_known,
        top1_score=top1_score,
        margin_12=margin_12,
        top1_sp_plus_f=top1_sp_f,
        sp_margin_12=sp_margin_12,
        top1_glacier_v2=top1_g2,
        top1_flare_v2=top1_f2,
        top1_w13_c1=top1_w13,
        top1_anacross=top1_ana,
        formula_top1_prob=f_top1_p,
        formula_entropy=f_ent,
    )


@dataclass(frozen=True)
class AdaptiveRouterPolicy:
    """Interpretable, strictly monotone 3-tier per-query compute routing policy.

    All feature weights are strictly >= 0, guaranteeing that increasing top1_score,
    margin_12, or any positive spectral match score can ONLY increase confidence
    (moving a query monotonically DEEP -> STANDARD -> SKIP, never the reverse).
    """

    name: str = "o5_monotone_v1"
    skip_promoted: bool = True
    # Thresholds on monotone confidence score (higher = more confident in known-DB Rank-1):
    #   confidence >= tau_skip  -> TIER_SKIP (0)
    #   tau_deep <= confidence < tau_skip -> TIER_STANDARD (1)
    #   confidence < tau_deep   -> TIER_DEEP (2)
    tau_skip: float = 0.0
    tau_deep: float = -0.5

    # Non-negative feature weights (monotone positive evidence).
    w_score: float = 0.25
    w_margin: float = 0.40
    w_glacier: float = 0.30
    w_flare: float = 0.05
    w_w13: float = 0.0
    w_anacross: float = 0.0

    # Reference centering and scaling (fitted strictly on training folds during nested OOF).
    ref_score_med: float = 20.5
    ref_score_scale: float = 4.5
    ref_margin_med: float = 1.5
    ref_margin_scale: float = 2.0
    margin_cap: float = 10.0
    ref_glacier_med: float = 0.54
    ref_glacier_scale: float = 0.12
    ref_flare_med: float = 0.88
    ref_flare_scale: float = 0.06
    ref_w13_med: float = 0.0
    ref_w13_scale: float = 1.0
    ref_anacross_med: float = 0.0
    ref_anacross_scale: float = 1.0
    z_clip: float = 3.0

    def __post_init__(self) -> None:
        for wname in ("w_score", "w_margin", "w_glacier", "w_flare", "w_w13", "w_anacross"):
            w = float(getattr(self, wname))
            if not math.isfinite(w) or w < 0.0:
                raise ValueError(f"Monotone policy requires finite {wname} >= 0, got {w}")
        for sname in (
            "ref_score_scale",
            "ref_margin_scale",
            "ref_glacier_scale",
            "ref_flare_scale",
            "ref_w13_scale",
            "ref_anacross_scale",
            "margin_cap",
            "z_clip",
        ):
            s = float(getattr(self, sname))
            if not math.isfinite(s) or s <= 0.0:
                raise ValueError(f"Policy scale {sname} must be finite and > 0, got {s}")
        if self.tau_deep > self.tau_skip:
            raise ValueError(f"tau_deep ({self.tau_deep}) must be <= tau_skip ({self.tau_skip})")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AdaptiveRouterPolicy":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass(frozen=True)
class RouteDecision:
    """Routing decision for a single query."""

    query_id: str
    tier: int
    tier_name: str
    confidence_score: float
    uncertainty_score: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _z_term(value: float, med: float, scale: float, z_clip: float, cap: float | None = None) -> float:
    if math.isnan(value):
        return 0.0
    if math.isinf(value):
        v = cap if (cap is not None and value > 0) else (z_clip * scale + med if value > 0 else -z_clip * scale + med)
    else:
        v = min(value, cap) if cap is not None else value
    z = (v - med) / scale
    if z > z_clip:
        return z_clip
    if z < -z_clip:
        return -z_clip
    return float(z)


def compute_confidence_score(feat: QueryConfidenceFeatures, policy: AdaptiveRouterPolicy) -> float:
    """Compute strictly monotone known-DB confidence score (higher = more confident in DB Rank-1).

    For empty DB (`n_known_candidates <= 0`), returns `-policy.z_clip * 2.0` (lowest confidence).
    """
    if feat.n_known_candidates <= 0:
        return -float(policy.z_clip) * 2.0

    w_sum = 0.0
    acc = 0.0

    if policy.w_score > 0.0 and not math.isnan(feat.top1_score):
        acc += policy.w_score * _z_term(feat.top1_score, policy.ref_score_med, policy.ref_score_scale, policy.z_clip)
        w_sum += policy.w_score
    if policy.w_margin > 0.0 and not math.isnan(feat.margin_12):
        acc += policy.w_margin * _z_term(
            feat.margin_12, policy.ref_margin_med, policy.ref_margin_scale, policy.z_clip, cap=policy.margin_cap
        )
        w_sum += policy.w_margin
    if policy.w_glacier > 0.0 and not math.isnan(feat.top1_glacier_v2):
        acc += policy.w_glacier * _z_term(
            feat.top1_glacier_v2, policy.ref_glacier_med, policy.ref_glacier_scale, policy.z_clip
        )
        w_sum += policy.w_glacier
    if policy.w_flare > 0.0 and not math.isnan(feat.top1_flare_v2):
        acc += policy.w_flare * _z_term(feat.top1_flare_v2, policy.ref_flare_med, policy.ref_flare_scale, policy.z_clip)
        w_sum += policy.w_flare
    if policy.w_w13 > 0.0 and not math.isnan(feat.top1_w13_c1):
        acc += policy.w_w13 * _z_term(feat.top1_w13_c1, policy.ref_w13_med, policy.ref_w13_scale, policy.z_clip)
        w_sum += policy.w_w13
    if policy.w_anacross > 0.0 and not math.isnan(feat.top1_anacross):
        acc += policy.w_anacross * _z_term(
            feat.top1_anacross, policy.ref_anacross_med, policy.ref_anacross_scale, policy.z_clip
        )
        w_sum += policy.w_anacross

    if w_sum <= 0.0:
        return 0.0
    return float(acc / w_sum)


def _sigmoid(x: float) -> float:
    if x >= 35.0:
        return 1.0
    if x <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def route_query(feat: QueryConfidenceFeatures, policy: AdaptiveRouterPolicy) -> RouteDecision:
    """Assign a single query to Tier 0 (SKIP), Tier 1 (STANDARD), or Tier 2 (DEEP)."""
    if feat.n_known_candidates <= 0:
        return RouteDecision(
            query_id=feat.query_id,
            tier=TIER_DEEP,
            tier_name=TIER_NAMES[TIER_DEEP],
            confidence_score=-float(policy.z_clip) * 2.0,
            uncertainty_score=1.0,
            reason="empty_db",
        )

    conf = compute_confidence_score(feat, policy)
    if feat.is_promoted and policy.skip_promoted:
        return RouteDecision(
            query_id=feat.query_id,
            tier=TIER_SKIP,
            tier_name=TIER_NAMES[TIER_SKIP],
            confidence_score=max(conf, float(policy.z_clip) * 2.0),
            uncertainty_score=0.0,
            reason="promoted_library_hit",
        )

    unc = _sigmoid(-conf)
    if conf >= policy.tau_skip:
        tier = TIER_SKIP
        reason = "high_confidence_db_hit"
    elif conf < policy.tau_deep:
        tier = TIER_DEEP
        reason = "low_confidence_deep_search"
    else:
        tier = TIER_STANDARD
        reason = "moderate_uncertainty_standard_search"

    return RouteDecision(
        query_id=feat.query_id,
        tier=tier,
        tier_name=TIER_NAMES[tier],
        confidence_score=conf,
        uncertainty_score=unc,
        reason=reason,
    )


def route_batch(
    features: Sequence[QueryConfidenceFeatures],
    policy: AdaptiveRouterPolicy,
) -> list[RouteDecision]:
    """Deterministically route a batch of queries."""
    return [route_query(f, policy) for f in features]


def calibrate_policy_on_fold(
    train_features: Sequence[QueryConfidenceFeatures],
    *,
    target_routed_frac: float,
    deep_share_of_routed: float = 0.50,
    skip_promoted: bool = True,
    weights: Mapping[str, float] | None = None,
    name: str = "o5_calibrated",
) -> AdaptiveRouterPolicy:
    """Calibrate reference scales and (tau_skip, tau_deep) strictly on training-fold features.

    Uses ONLY causal feature distributions from `train_features` (zero truth labels needed,
    100% unsupervised quantile calibration on the training folds' feature distribution!).
    """
    if not (0.0 <= target_routed_frac <= 1.0):
        raise ValueError(f"target_routed_frac must be in [0, 1], got {target_routed_frac}")
    if not (0.0 <= deep_share_of_routed <= 1.0):
        raise ValueError(f"deep_share_of_routed must be in [0, 1], got {deep_share_of_routed}")
    if len(train_features) == 0:
        raise ValueError("train_features must be non-empty")

    w = {
        "w_score": 0.25,
        "w_margin": 0.40,
        "w_glacier": 0.30,
        "w_flare": 0.05,
        "w_w13": 0.0,
        "w_anacross": 0.0,
    }
    if weights:
        for k, v in weights.items():
            if k in w:
                w[k] = float(v)

    margin_cap = 10.0

    def _med_iqr(vals: list[float], default_med: float, default_scale: float) -> tuple[float, float]:
        arr = np.asarray([v for v in vals if math.isfinite(v)], dtype=np.float64)
        if len(arr) < 5:
            return default_med, default_scale
        med = float(np.median(arr))
        q75, q25 = np.percentile(arr, [75.0, 25.0])
        scale = max(float(q75 - q25) / 1.349, 1e-3)
        return med, scale

    non_empty = [f for f in train_features if f.n_known_candidates > 0]
    s_med, s_sc = _med_iqr([f.top1_score for f in non_empty], 20.5, 4.5)
    m_med, m_sc = _med_iqr(
        [min(f.margin_12, margin_cap) if math.isfinite(f.margin_12) else margin_cap for f in non_empty if not math.isnan(f.margin_12)],
        1.5,
        2.0,
    )
    g_med, g_sc = _med_iqr([f.top1_glacier_v2 for f in non_empty], 0.54, 0.12)
    f_med, f_sc = _med_iqr([f.top1_flare_v2 for f in non_empty], 0.88, 0.06)
    w13_med, w13_sc = _med_iqr([f.top1_w13_c1 for f in non_empty], 0.0, 1.0)
    ana_med, ana_sc = _med_iqr([f.top1_anacross for f in non_empty], 0.0, 1.0)

    base = AdaptiveRouterPolicy(
        name=name,
        skip_promoted=skip_promoted if target_routed_frac < 1.0 else False,
        tau_skip=0.0,
        tau_deep=-0.5,
        w_score=w["w_score"],
        w_margin=w["w_margin"],
        w_glacier=w["w_glacier"],
        w_flare=w["w_flare"],
        w_w13=w["w_w13"],
        w_anacross=w["w_anacross"],
        ref_score_med=s_med,
        ref_score_scale=s_sc,
        ref_margin_med=m_med,
        ref_margin_scale=m_sc,
        margin_cap=margin_cap,
        ref_glacier_med=g_med,
        ref_glacier_scale=g_sc,
        ref_flare_med=f_med,
        ref_flare_scale=f_sc,
        ref_w13_med=w13_med,
        ref_w13_scale=w13_sc,
        ref_anacross_med=ana_med,
        ref_anacross_scale=ana_sc,
    )

    if target_routed_frac >= 1.0:
        # Uniform 100% routing baseline: route every query to Tier 1 (STANDARD).
        return AdaptiveRouterPolicy(
            **{
                **base.to_dict(),
                "skip_promoted": False,
                "tau_skip": 1e6,
                "tau_deep": -1e6,
            }
        )

    if target_routed_frac <= 0.0:
        return AdaptiveRouterPolicy(
            **{
                **base.to_dict(),
                "skip_promoted": True,
                "tau_skip": -1e6,
                "tau_deep": -1e6,
            }
        )

    n_total = len(train_features)
    n_empty = sum(1 for f in train_features if f.n_known_candidates <= 0)
    eligible = [f for f in train_features if f.n_known_candidates > 0 and not (f.is_promoted and skip_promoted)]
    if not eligible:
        return AdaptiveRouterPolicy(**{**base.to_dict(), "tau_skip": -1e6, "tau_deep": -1e6})

    confs = np.asarray([compute_confidence_score(f, base) for f in eligible], dtype=np.float64)

    # Target total routed queries = target_routed_frac * n_total (including empty DB queries).
    need_routed_from_eligible = max(0.0, target_routed_frac * n_total - n_empty)
    q_skip = min(1.0, max(0.0, need_routed_from_eligible / len(eligible)))

    need_deep_from_eligible = max(0.0, target_routed_frac * deep_share_of_routed * n_total - n_empty)
    q_deep = min(q_skip, max(0.0, need_deep_from_eligible / len(eligible)))

    tau_skip = float(np.quantile(confs, q_skip)) if q_skip < 1.0 else (float(np.max(confs)) + 1.0)
    tau_deep = float(np.quantile(confs, q_deep)) if q_deep > 0.0 else (float(np.min(confs)) - 1.0)
    if tau_deep > tau_skip:
        tau_deep = tau_skip

    return AdaptiveRouterPolicy(**{**base.to_dict(), "tau_skip": tau_skip, "tau_deep": tau_deep})


@dataclass(frozen=True)
class BudgetConfig:
    """Wall-clock budget configuration for Kaggle 2x T4 batch execution."""

    target_minutes: float = KAGGLE_USABLE_BUDGET_MIN - DEFAULT_BASELINE_0494_MIN  # 360.0 min
    ms_per_candidate: float = DEFAULT_W1A_MS_PER_CAND_2XT4  # 18.0 ms/cand on 2x T4
    fixed_query_overhead_s: float = DEFAULT_FIXED_QUERY_OVERHEAD_S  # 2.0 s/routed query
    batch_setup_overhead_s: float = DEFAULT_BATCH_SETUP_OVERHEAD_S  # 60.0 s one-time setup
    tier2_multiplier: float = 3.0  # DEEP width / STANDARD width (2.0-4.0x)
    min_cands_routed: int = 50  # Minimum candidate width before shedding lowest-priority queries
    max_cands_per_query: int = 2000  # Upper safety cap per query

    def __post_init__(self) -> None:
        if not math.isfinite(self.target_minutes) or self.target_minutes < 0.0:
            raise ValueError(f"target_minutes must be finite >= 0, got {self.target_minutes}")
        if not math.isfinite(self.ms_per_candidate) or self.ms_per_candidate <= 0.0:
            raise ValueError(f"ms_per_candidate must be finite > 0, got {self.ms_per_candidate}")
        if not math.isfinite(self.fixed_query_overhead_s) or self.fixed_query_overhead_s < 0.0:
            raise ValueError(f"fixed_query_overhead_s must be finite >= 0, got {self.fixed_query_overhead_s}")
        if not math.isfinite(self.batch_setup_overhead_s) or self.batch_setup_overhead_s < 0.0:
            raise ValueError(f"batch_setup_overhead_s must be finite >= 0, got {self.batch_setup_overhead_s}")
        if not math.isfinite(self.tier2_multiplier) or self.tier2_multiplier < 1.0:
            raise ValueError(f"tier2_multiplier must be finite >= 1.0, got {self.tier2_multiplier}")
        if self.min_cands_routed < 1:
            raise ValueError(f"min_cands_routed must be >= 1, got {self.min_cands_routed}")
        if self.max_cands_per_query < self.min_cands_routed:
            raise ValueError(
                f"max_cands_per_query ({self.max_cands_per_query}) must be >= min_cands_routed ({self.min_cands_routed})"
            )


@dataclass(frozen=True)
class QueryBudgetAllocation:
    """Allocated candidate width and projected runtime for one query."""

    query_id: str
    original_tier: int
    effective_tier: int
    candidate_budget: int
    projected_seconds: float
    shed_by_budget_cap: bool = False


@dataclass(frozen=True)
class BatchBudgetPlan:
    """Complete wall-clock-guaranteed execution plan for a test batch of N queries."""

    n_queries: int
    n_skip: int
    n_standard: int
    n_deep: int
    n_shed: int
    routed_frac: float
    tier1_cands: int
    tier2_cands: int
    uniform_baseline_cands: int
    tier1_width_multiplier: float
    tier2_width_multiplier: float
    mean_routed_width_multiplier: float
    target_minutes: float
    projected_total_minutes: float
    utilization_frac: float
    allocations: list[QueryBudgetAllocation] = field(default_factory=list)

    def summary_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("allocations", None)
        return d


def _uniform_cands_for_n(n_queries: int, cfg: BudgetConfig) -> int:
    """Candidate width per query if all N queries run uniformly under cfg.target_minutes."""
    if n_queries <= 0:
        return 0
    total_s = cfg.target_minutes * 60.0
    avail_s = total_s - cfg.batch_setup_overhead_s - n_queries * cfg.fixed_query_overhead_s
    if avail_s <= 0.0:
        return 0
    sec_per_cand = cfg.ms_per_candidate / 1000.0
    c = int(math.floor(avail_s / (n_queries * sec_per_cand)))
    return max(0, min(cfg.max_cands_per_query, c))


def allocate_batch_budgets(
    decisions: Sequence[RouteDecision],
    config: BudgetConfig | None = None,
) -> BatchBudgetPlan:
    """Hard Wall-Clock Budget Controller.

    Takes any test batch of N routed queries and dynamically scales Tier-1 (STANDARD)
    and Tier-2 (DEEP) candidate widths so total projected batch runtime is mathematically
    guaranteed `<= config.target_minutes` (never risking a Kaggle 9-hour timeout).

    If even `min_cands_routed` on all routed queries exceeds the cap (extreme N_test or
    tight target_minutes), lowest-uncertainty Tier-1 queries are shed first, then
    lowest-uncertainty Tier-2 queries, until the remaining queries fit strictly within cap.
    """
    cfg = config if config is not None else BudgetConfig()
    n = len(decisions)
    uniform_cands = _uniform_cands_for_n(n, cfg)
    sec_per_cand = cfg.ms_per_candidate / 1000.0
    total_cap_s = cfg.target_minutes * 60.0

    if n == 0 or total_cap_s <= cfg.batch_setup_overhead_s:
        allocs = [
            QueryBudgetAllocation(
                query_id=d.query_id,
                original_tier=d.tier,
                effective_tier=TIER_SKIP,
                candidate_budget=0,
                projected_seconds=0.0,
                shed_by_budget_cap=(d.tier != TIER_SKIP),
            )
            for d in decisions
        ]
        n_shed = sum(1 for a in allocs if a.shed_by_budget_cap)
        return BatchBudgetPlan(
            n_queries=n,
            n_skip=n,
            n_standard=0,
            n_deep=0,
            n_shed=n_shed,
            routed_frac=0.0,
            tier1_cands=0,
            tier2_cands=0,
            uniform_baseline_cands=uniform_cands,
            tier1_width_multiplier=0.0,
            tier2_width_multiplier=0.0,
            mean_routed_width_multiplier=0.0,
            target_minutes=cfg.target_minutes,
            projected_total_minutes=0.0,
            utilization_frac=0.0,
            allocations=allocs,
        )

    avail_s = total_cap_s - cfg.batch_setup_overhead_s
    # Indices of routed queries; sort by priority (DEEP before STANDARD, higher uncertainty first,
    # deterministic tie-break on query_id).
    routed_indices = [i for i, d in enumerate(decisions) if d.tier != TIER_SKIP]
    if not routed_indices:
        allocs = [
            QueryBudgetAllocation(
                query_id=d.query_id,
                original_tier=d.tier,
                effective_tier=TIER_SKIP,
                candidate_budget=0,
                projected_seconds=0.0,
                shed_by_budget_cap=False,
            )
            for d in decisions
        ]
        return BatchBudgetPlan(
            n_queries=n,
            n_skip=n,
            n_standard=0,
            n_deep=0,
            n_shed=0,
            routed_frac=0.0,
            tier1_cands=0,
            tier2_cands=0,
            uniform_baseline_cands=uniform_cands,
            tier1_width_multiplier=0.0,
            tier2_width_multiplier=0.0,
            mean_routed_width_multiplier=0.0,
            target_minutes=cfg.target_minutes,
            projected_total_minutes=0.0,
            utilization_frac=0.0,
            allocations=allocs,
        )

    # Priority order for keeping queries if shedding is required.
    keep_order = sorted(
        routed_indices,
        key=lambda idx: (-decisions[idx].tier, -decisions[idx].uncertainty_score, decisions[idx].query_id),
    )

    min_query_s = cfg.fixed_query_overhead_s + cfg.min_cands_routed * sec_per_cand
    max_active = int(math.floor(avail_s / min_query_s)) if min_query_s > 0.0 else len(keep_order)
    max_active = max(0, min(len(keep_order), max_active))

    active_set = set(keep_order[:max_active])
    n_shed = len(routed_indices) - len(active_set)

    if not active_set:
        allocs = [
            QueryBudgetAllocation(
                query_id=d.query_id,
                original_tier=d.tier,
                effective_tier=TIER_SKIP,
                candidate_budget=0,
                projected_seconds=0.0,
                shed_by_budget_cap=(d.tier != TIER_SKIP),
            )
            for d in decisions
        ]
        return BatchBudgetPlan(
            n_queries=n,
            n_skip=n,
            n_standard=0,
            n_deep=0,
            n_shed=n_shed,
            routed_frac=0.0,
            tier1_cands=0,
            tier2_cands=0,
            uniform_baseline_cands=uniform_cands,
            tier1_width_multiplier=0.0,
            tier2_width_multiplier=0.0,
            mean_routed_width_multiplier=0.0,
            target_minutes=cfg.target_minutes,
            projected_total_minutes=0.0,
            utilization_frac=0.0,
            allocations=allocs,
        )

    n_t1 = sum(1 for idx in active_set if decisions[idx].tier == TIER_STANDARD)
    n_t2 = sum(1 for idx in active_set if decisions[idx].tier == TIER_DEEP)
    n_active = n_t1 + n_t2

    cand_budget_s = max(0.0, avail_s - n_active * cfg.fixed_query_overhead_s)
    total_cand_slots = int(math.floor(cand_budget_s / sec_per_cand))

    # Solve c1 * n_t1 + c2 * n_t2 <= total_cand_slots with c2 ~= tier2_multiplier * c1,
    # respecting [min_cands_routed, max_cands_per_query].
    if n_t1 > 0 and n_t2 > 0:
        eff_weight = n_t1 + cfg.tier2_multiplier * n_t2
        w1 = total_cand_slots / eff_weight
        c1 = int(math.floor(w1))
        c2 = int(math.floor(w1 * cfg.tier2_multiplier))
        if c1 < cfg.min_cands_routed:
            c1 = cfg.min_cands_routed
            rem = max(0, total_cand_slots - n_t1 * c1)
            c2 = max(cfg.min_cands_routed, int(math.floor(rem / n_t2)))
        c2 = min(cfg.max_cands_per_query, c2)
        if c2 == cfg.max_cands_per_query:
            rem = max(0, total_cand_slots - n_t2 * c2)
            c1 = min(cfg.max_cands_per_query, int(math.floor(rem / n_t1)))
        else:
            c1 = min(cfg.max_cands_per_query, c1)
    elif n_t2 > 0:
        c1 = 0
        c2 = min(cfg.max_cands_per_query, max(cfg.min_cands_routed, int(math.floor(total_cand_slots / n_t2))))
    else:
        c1 = min(cfg.max_cands_per_query, max(cfg.min_cands_routed, int(math.floor(total_cand_slots / n_t1))))
        c2 = 0

    # Hard safety guard against floating-point overshoot.
    while (n_t1 * c1 + n_t2 * c2) * sec_per_cand + n_active * cfg.fixed_query_overhead_s + cfg.batch_setup_overhead_s > total_cap_s + 1e-9:
        if n_t2 > 0 and c2 > 1:
            c2 -= 1
        elif n_t1 > 0 and c1 > 1:
            c1 -= 1
        else:
            break

    allocs: list[QueryBudgetAllocation] = []
    for i, d in enumerate(decisions):
        if i in active_set:
            cb = c2 if d.tier == TIER_DEEP else c1
            q_s = cfg.fixed_query_overhead_s + cb * sec_per_cand
            allocs.append(
                QueryBudgetAllocation(
                    query_id=d.query_id,
                    original_tier=d.tier,
                    effective_tier=d.tier,
                    candidate_budget=cb,
                    projected_seconds=q_s,
                    shed_by_budget_cap=False,
                )
            )
        else:
            allocs.append(
                QueryBudgetAllocation(
                    query_id=d.query_id,
                    original_tier=d.tier,
                    effective_tier=TIER_SKIP,
                    candidate_budget=0,
                    projected_seconds=0.0,
                    shed_by_budget_cap=(d.tier != TIER_SKIP),
                )
            )

    total_s = cfg.batch_setup_overhead_s + sum(a.projected_seconds for a in allocs)
    proj_min = total_s / 60.0
    # Floor/clamp to 4 decimal places so returned projected_total_minutes <= target_minutes ALWAYS holds
    # without upward rounding overshoot.
    proj_min_clamped = min(float(cfg.target_minutes), math.floor(proj_min * 10000.0 + 1e-12) / 10000.0)
    mean_routed_cands = (n_t1 * c1 + n_t2 * c2) / float(n_active)
    if uniform_cands > 0:
        t1_mult = c1 / float(uniform_cands) if n_t1 > 0 else 0.0
        t2_mult = c2 / float(uniform_cands) if n_t2 > 0 else 0.0
        mean_mult = mean_routed_cands / float(uniform_cands)
    else:
        t1_mult = t2_mult = mean_mult = 0.0

    return BatchBudgetPlan(
        n_queries=n,
        n_skip=n - n_active,
        n_standard=n_t1,
        n_deep=n_t2,
        n_shed=n_shed,
        routed_frac=n_active / float(n),
        tier1_cands=c1,
        tier2_cands=c2,
        uniform_baseline_cands=uniform_cands,
        tier1_width_multiplier=round(t1_mult, 4),
        tier2_width_multiplier=round(t2_mult, 4),
        mean_routed_width_multiplier=round(mean_mult, 4),
        target_minutes=cfg.target_minutes,
        projected_total_minutes=proj_min_clamped,
        utilization_frac=min(1.0, round(proj_min_clamped / cfg.target_minutes, 4)) if cfg.target_minutes > 0 else 0.0,
        allocations=allocs,
    )


class WallClockDeadlineController:
    """Live elapsed-time wall-clock deadline enforcer for Kaggle batch execution.

    Reads a real monotonic clock (`time.monotonic` by default, injectable for deterministic
    testing), tracks observed per-candidate latency online, and dynamically shrinks or halts
    candidate dispatch when elapsed wall-clock time approaches `effective_deadline_s`.
    """

    def __init__(
        self,
        target_minutes: float,
        *,
        hard_stop_margin_s: float = 120.0,
        min_cands_if_running: int = 1,
        initial_ms_per_cand: float = ASSUMED_W1A_MS_PER_CAND_2XT4,
        clock: Callable[[], float] = time.monotonic,
        start_monotonic_s: float | None = None,
    ) -> None:
        if not math.isfinite(target_minutes) or target_minutes < 0.0:
            raise ValueError(f"target_minutes must be finite >= 0, got {target_minutes}")
        if not math.isfinite(hard_stop_margin_s) or hard_stop_margin_s < 0.0:
            raise ValueError(f"hard_stop_margin_s must be finite >= 0, got {hard_stop_margin_s}")
        if not math.isfinite(initial_ms_per_cand) or initial_ms_per_cand <= 0.0:
            raise ValueError(f"initial_ms_per_cand must be finite > 0, got {initial_ms_per_cand}")
        self.target_minutes = float(target_minutes)
        self.target_seconds = self.target_minutes * 60.0
        self.hard_stop_margin_s = float(hard_stop_margin_s)
        self.effective_deadline_s = max(0.0, self.target_seconds - self.hard_stop_margin_s)
        self.min_cands_if_running = max(1, int(min_cands_if_running))
        self.initial_ms_per_cand = float(initial_ms_per_cand)
        self._clock = clock
        self.start_monotonic_s = float(start_monotonic_s) if start_monotonic_s is not None else float(clock())
        self._observed_cands: int = 0
        self._observed_seconds: float = 0.0
        self._ewma_ms_per_cand: float | None = None

    def elapsed_seconds(self) -> float:
        """Read live elapsed wall-clock seconds since `start_monotonic_s`."""
        return max(0.0, float(self._clock()) - self.start_monotonic_s)

    def record_observation(self, n_cands: int, duration_seconds: float, *, ewma_alpha: float = 0.5) -> None:
        """Record actual completed candidates and measured duration to adapt latency online."""
        if n_cands <= 0 or not math.isfinite(duration_seconds) or duration_seconds <= 0.0:
            return
        self._observed_cands += int(n_cands)
        self._observed_seconds += float(duration_seconds)
        inst_ms = (float(duration_seconds) * 1000.0) / float(n_cands)
        if self._ewma_ms_per_cand is None:
            self._ewma_ms_per_cand = inst_ms
        else:
            self._ewma_ms_per_cand = ewma_alpha * inst_ms + (1.0 - ewma_alpha) * self._ewma_ms_per_cand

    @property
    def effective_ms_per_cand(self) -> float:
        """Conservative live per-candidate latency (never underestimates once slowdown is observed)."""
        if self._observed_cands <= 0:
            return self.initial_ms_per_cand
        mean_ms = (self._observed_seconds * 1000.0) / float(self._observed_cands)
        ewma_ms = self._ewma_ms_per_cand if self._ewma_ms_per_cand is not None else mean_ms
        return max(self.initial_ms_per_cand, mean_ms, ewma_ms)

    def remaining_seconds(self, elapsed_seconds: float | None = None) -> float:
        """Return remaining usable seconds before the hard stop deadline (clamped >= 0)."""
        el = self.elapsed_seconds() if elapsed_seconds is None else float(elapsed_seconds)
        if not math.isfinite(el) or el < 0.0:
            raise ValueError(f"elapsed_seconds must be finite >= 0, got {el}")
        return max(0.0, self.effective_deadline_s - el)

    def should_stop(self, elapsed_seconds: float | None = None) -> bool:
        """Return True when live elapsed wall-clock time has reached the hard stop deadline."""
        return self.remaining_seconds(elapsed_seconds) <= 0.0

    def cap_candidates_for_query(
        self,
        planned_cands: int,
        *,
        elapsed_seconds: float | None = None,
        observed_ms_per_cand: float | None = None,
        fixed_query_overhead_s: float = PLANNING_FIXED_QUERY_OVERHEAD_S,
        remaining_routed_queries: int = 1,
    ) -> int:
        """Dynamically cap candidate width for the next query given live elapsed time and
        observed per-candidate latency. Returns 0 if the deadline is reached or insufficient
        time remains for even `min_cands_if_running` candidates.
        """
        if planned_cands <= 0:
            return 0
        ms_rate = self.effective_ms_per_cand if observed_ms_per_cand is None else float(observed_ms_per_cand)
        if not math.isfinite(ms_rate) or ms_rate <= 0.0:
            raise ValueError(f"observed_ms_per_cand must be finite > 0, got {ms_rate}")
        rem_s = self.remaining_seconds(elapsed_seconds)
        if rem_s <= fixed_query_overhead_s:
            return 0
        sec_per_cand = ms_rate / 1000.0
        n_rem = max(1, int(remaining_routed_queries))
        per_q_s = rem_s / float(n_rem)
        avail_cand_s = per_q_s - fixed_query_overhead_s
        if avail_cand_s <= 0.0:
            single_cand_s = rem_s - fixed_query_overhead_s
            max_single = int(math.floor(single_cand_s / sec_per_cand))
            if max_single < self.min_cands_if_running:
                return 0
            return min(int(planned_cands), max_single)
        allowed = int(math.floor(avail_cand_s / sec_per_cand))
        if allowed < self.min_cands_if_running:
            return 0
        return min(int(planned_cands), allowed)


@dataclass(frozen=True)
class QueryExecutionRecord:
    """Execution outcome for one query under `run_budgeted_search`."""

    query_id: str
    effective_tier: int
    planned_cands: int
    executed_cands: int
    chunks_run: int
    elapsed_query_s: float
    stopped_by_deadline: bool
    result: Any = None


@dataclass(frozen=True)
class BudgetedSearchReport:
    """Summary of a live clock-enforced budgeted batch search run."""

    n_queries: int
    n_skipped: int
    n_completed: int
    n_partial: int
    n_stopped_by_deadline: int
    total_candidates_executed: int
    elapsed_seconds: float
    effective_deadline_s: float
    target_seconds: float
    effective_ms_per_cand: float
    records: list[QueryExecutionRecord] = field(default_factory=list)


def run_budgeted_search(
    plan: BatchBudgetPlan,
    search_chunk_fn: Callable[[str, int, int], Any],
    deadline: WallClockDeadlineController,
    *,
    chunk_size: int = 32,
    fixed_query_overhead_s: float = 0.0,
) -> BudgetedSearchReport:
    """Execute a `BatchBudgetPlan` with live monotonic clock checks and chunked early-stopping.

    - Tier-0 (`SKIP`) queries are bypassed immediately (0 calls to `search_chunk_fn`).
    - Routed queries run in priority order (`DEEP` before `STANDARD`).
    - Before EVERY query and before EVERY chunk of `<= chunk_size` candidates, the live
      monotonic clock is checked against `deadline.effective_deadline_s`.
    - After every chunk, actual wall-clock duration updates `deadline.effective_ms_per_cand`,
      so any hardware slowdown immediately shrinks or interrupts remaining chunks and queries
      before exceeding the deadline.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    # Dispatch priority: DEEP before STANDARD, then SKIP (never executed).
    ordered = sorted(
        plan.allocations,
        key=lambda a: (0 if a.effective_tier == TIER_DEEP else (1 if a.effective_tier == TIER_STANDARD else 2)),
    )
    routed_total = sum(1 for a in ordered if a.effective_tier != TIER_SKIP and a.candidate_budget > 0)
    routed_remaining = routed_total

    records: list[QueryExecutionRecord] = []
    n_skipped = 0
    n_completed = 0
    n_partial = 0
    n_stopped = 0
    total_exec = 0

    for alloc in ordered:
        if alloc.effective_tier == TIER_SKIP or alloc.candidate_budget <= 0:
            n_skipped += 1
            records.append(
                QueryExecutionRecord(
                    query_id=alloc.query_id,
                    effective_tier=TIER_SKIP,
                    planned_cands=0,
                    executed_cands=0,
                    chunks_run=0,
                    elapsed_query_s=0.0,
                    stopped_by_deadline=False,
                    result=None,
                )
            )
            continue

        if deadline.should_stop():
            n_stopped += 1
            routed_remaining = max(0, routed_remaining - 1)
            records.append(
                QueryExecutionRecord(
                    query_id=alloc.query_id,
                    effective_tier=alloc.effective_tier,
                    planned_cands=alloc.candidate_budget,
                    executed_cands=0,
                    chunks_run=0,
                    elapsed_query_s=0.0,
                    stopped_by_deadline=True,
                    result=None,
                )
            )
            continue

        q_cap = deadline.cap_candidates_for_query(
            alloc.candidate_budget,
            fixed_query_overhead_s=fixed_query_overhead_s,
            remaining_routed_queries=max(1, routed_remaining),
        )
        if q_cap <= 0:
            n_stopped += 1
            routed_remaining = max(0, routed_remaining - 1)
            records.append(
                QueryExecutionRecord(
                    query_id=alloc.query_id,
                    effective_tier=alloc.effective_tier,
                    planned_cands=alloc.candidate_budget,
                    executed_cands=0,
                    chunks_run=0,
                    elapsed_query_s=0.0,
                    stopped_by_deadline=True,
                    result=None,
                )
            )
            continue

        q_start = deadline.elapsed_seconds()
        executed = 0
        chunks_run = 0
        stopped_mid_query = False
        last_res: Any = None

        while executed < q_cap:
            rem_s = deadline.remaining_seconds()
            if rem_s <= 0.0:
                stopped_mid_query = True
                break
            sec_per_cand = deadline.effective_ms_per_cand / 1000.0
            max_fitting_now = int(math.floor(rem_s / sec_per_cand))
            if max_fitting_now <= 0:
                stopped_mid_query = True
                break
            this_chunk = min(chunk_size, q_cap - executed, max_fitting_now)
            t_c0 = deadline.elapsed_seconds()
            last_res = search_chunk_fn(alloc.query_id, this_chunk, executed)
            t_c1 = deadline.elapsed_seconds()
            dt = max(0.0, t_c1 - t_c0)
            deadline.record_observation(this_chunk, dt)
            executed += this_chunk
            chunks_run += 1
            # Re-evaluate query cap after observing real latency on this chunk.
            if executed < q_cap and deadline.should_stop():
                stopped_mid_query = True
                break

        q_elapsed = max(0.0, deadline.elapsed_seconds() - q_start)
        total_exec += executed
        routed_remaining = max(0, routed_remaining - 1)
        hit_cutoff = stopped_mid_query or (executed < alloc.candidate_budget)
        if executed == alloc.candidate_budget:
            n_completed += 1
        elif executed > 0:
            n_partial += 1
            if stopped_mid_query:
                n_stopped += 1
        else:
            n_stopped += 1

        records.append(
            QueryExecutionRecord(
                query_id=alloc.query_id,
                effective_tier=alloc.effective_tier,
                planned_cands=alloc.candidate_budget,
                executed_cands=executed,
                chunks_run=chunks_run,
                elapsed_query_s=round(q_elapsed, 4),
                stopped_by_deadline=hit_cutoff and stopped_mid_query,
                result=last_res,
            )
        )

    return BudgetedSearchReport(
        n_queries=plan.n_queries,
        n_skipped=n_skipped,
        n_completed=n_completed,
        n_partial=n_partial,
        n_stopped_by_deadline=n_stopped,
        total_candidates_executed=total_exec,
        elapsed_seconds=round(deadline.elapsed_seconds(), 4),
        effective_deadline_s=deadline.effective_deadline_s,
        target_seconds=deadline.target_seconds,
        effective_ms_per_cand=round(deadline.effective_ms_per_cand, 4),
        records=records,
    )
