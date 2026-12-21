"""Zero-Prior Local-Isomer / Generated-Tier Specialist Reranker (`local_isomer_reranker.py`).

Operates on top of `deep_reach` Stage-1/Stage-2 generated candidates (`vnp_1step`, `vnp_2step`,
`regio_swap`) with strict adherence to all Track 2 / `graveyard.jsonl` zero-harm invariants:
  - Hard `1 <= kmax <= 2` (`mean_gen_in_top25 <= 2.0`).
  - Unconditional protection of places `1 .. max(protect_top_m, min_place - 1)` AND all
    library-promoted knowns (`promoted=True`) -> `H_top1 == 0.0000` guaranteed.
  - ZERO database prior, ZERO parent prior, ZERO `NP_Score` on generated candidates (`prior = 0.0`).
  - Specialist reranker score (`specialist_prob` / `specialist_logit`) is used STRICTLY for:
      (a) intra-generated ordering (picking the best 1-2 candidates from the generated pool), and
      (b) calibrated zero-prior admission gating into the `kmax <= 2` generated budget.
  - Placement of admitted generated candidates against unpromoted known candidates at ranks
    >= `min_place` uses PURE zero-prior spectral insertion (`sp_plus_f > known_sp + sp_slot_margin`;
    known wins ties; zero `parent_modcos` / route / specialist boost against knowns!).

Zero imports from `pipeline.results.*` or `legacy-pipeline/` — safe for offline Kaggle/Colab.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

CUT = 25
LOG2 = math.log(2.0)
MAX_TRACK2_KMAX = 2
MIN_TRACK2_PROTECT_TOP_M = 2
MIN_TRACK2_PLACE = 3

# Ordered feature names for the zero-prior local-isomer specialist.
# Positive-monotonicity features are listed in MONOTONE_POS_FEATURES so linear and tree
# models enforce physical sign bounds (`w >= 0` / monotone `+1`) per ML/DL Gate #5.
SPECIALIST_FEATURES: tuple[str, ...] = (
    # Core zero-prior neural spectral channels
    "sp_plus_f",
    "rk_v",
    "glacier_v2",
    "flare_v1",
    "flare_v2",
    "ens4_min",
    "ens4_std",
    "has_iceberg",
    "iceberg_bf_fill",
    # Pure-spectral deltas vs known shortlist (zero DB prior!)
    "sp_minus_maxk",
    "sp_minus_top5",
    "sp_minus_medk",
    "sp_minus_top1k",
    "glacier_minus_maxk",
    "rk_minus_maxk",
    "flare1_minus_maxk",
    "flare2_minus_maxk",
    "n_chans_beat_maxk",
    # Within-generated-pool relative margins (local-isomer specialist core)
    "pool_log_size",
    "sp_vs_pool_max",
    "sp_vs_pool_second",
    "sp_pool_z",
    "glacier_vs_pool_max",
    "glacier_vs_pool_second",
    "rk_vs_pool_max",
    "rk_vs_pool_second",
    "flare1_vs_pool_max",
    "flare2_vs_pool_max",
    "modcos_vs_pool_max",
    "inv_rank_sp_pool",
    "inv_rank_glacier_pool",
    "inv_rank_rk_pool",
    # Source & grounding metadata (strictly intra-generated, never vs knowns!)
    "has_vnp1",
    "has_vnp2",
    "has_regio",
    "n_src",
    "multi_src",
    "parent_modcos",
    "log1p_parent_n_matched",
    "log1p_n_routes",
    "inv_min_seed_rank",
    "is_paired_swap",
)

MONOTONE_POS_FEATURES: frozenset[str] = frozenset({
    "sp_plus_f",
    "rk_v",
    "glacier_v2",
    "flare_v1",
    "flare_v2",
    "ens4_min",
    "iceberg_bf_fill",
    "sp_minus_maxk",
    "sp_minus_top5",
    "sp_minus_medk",
    "sp_minus_top1k",
    "glacier_minus_maxk",
    "rk_minus_maxk",
    "flare1_minus_maxk",
    "flare2_minus_maxk",
    "n_chans_beat_maxk",
    "sp_vs_pool_max",
    "sp_vs_pool_second",
    "sp_pool_z",
    "glacier_vs_pool_max",
    "glacier_vs_pool_second",
    "rk_vs_pool_max",
    "rk_vs_pool_second",
    "flare1_vs_pool_max",
    "flare2_vs_pool_max",
    "modcos_vs_pool_max",
    "inv_rank_sp_pool",
    "inv_rank_glacier_pool",
    "inv_rank_rk_pool",
    "n_src",
    "multi_src",
    "parent_modcos",
    "log1p_parent_n_matched",
    "log1p_n_routes",
    "inv_min_seed_rank",
})

# ---------------------------------------------------------------------------
# Feature schema v2 (Reach v3, Deep Research Idea #15 (a))
# ---------------------------------------------------------------------------
# Schema v1 (above) aliases the Reach v2 sources onto older slots: `glyco_parent` and
# `mmp_ref_parent` share `has_vnp1`, `glyco_core` and `mmp_seed_df0` share `has_regio`.
# Schema v2 keeps every v1 column in the same position, UN-ALIASES `has_vnp1` / `has_regio`
# (they now mean only their own source), and appends one indicator per Reach v2 source plus four
# positive-evidence features. A saved specialist records its schema; files without one are v1,
# so the frozen production specialist keeps its exact v1 behaviour.
FEATURE_SCHEMA_V1 = "v1"
FEATURE_SCHEMA_V2 = "v2"
FEATURE_SCHEMA_V1_SHIFT = "v1_shift"

SPECIALIST_FEATURES_V1_SHIFT_EXTRA: tuple[str, ...] = (
    "dd_conserved_cos",
    "dd_gain_overlap",
    "dd_loss_overlap",
    "dd_rxn_shift_cos",
    "dd_simile_shift_cos",
    "dd_composite",
    "dd_composite_vs_pool_max",
    "dd_composite_vs_pool_second",
)
SPECIALIST_FEATURES_V1_SHIFT: tuple[str, ...] = SPECIALIST_FEATURES + SPECIALIST_FEATURES_V1_SHIFT_EXTRA
MONOTONE_POS_FEATURES_V1_SHIFT: frozenset[str] = MONOTONE_POS_FEATURES | frozenset(SPECIALIST_FEATURES_V1_SHIFT_EXTRA)

SPECIALIST_FEATURES_V2_EXTRA: tuple[str, ...] = (
    "has_glyco_parent",
    "has_glyco_core",
    "has_mmp_parent",
    "has_mmp_seed",
    "log1p_mmp_count",
    "sp_minus_rank2k",
    "sp_minus_rank3k",
    "flare2_vs_pool_second",
)
SPECIALIST_FEATURES_V2: tuple[str, ...] = SPECIALIST_FEATURES + SPECIALIST_FEATURES_V2_EXTRA
MONOTONE_POS_FEATURES_V2: frozenset[str] = MONOTONE_POS_FEATURES | frozenset({
    "log1p_mmp_count",
    "sp_minus_rank2k",
    "sp_minus_rank3k",
    "flare2_vs_pool_second",
})

FEATURES_BY_SCHEMA: dict[str, tuple[str, ...]] = {
    FEATURE_SCHEMA_V1: SPECIALIST_FEATURES,
    FEATURE_SCHEMA_V2: SPECIALIST_FEATURES_V2,
    FEATURE_SCHEMA_V1_SHIFT: SPECIALIST_FEATURES_V1_SHIFT,
}
MONOTONE_BY_SCHEMA: dict[str, frozenset[str]] = {
    FEATURE_SCHEMA_V1: MONOTONE_POS_FEATURES,
    FEATURE_SCHEMA_V2: MONOTONE_POS_FEATURES_V2,
    FEATURE_SCHEMA_V1_SHIFT: MONOTONE_POS_FEATURES_V1_SHIFT,
}


def _check_schema(schema: str) -> str:
    if schema not in FEATURES_BY_SCHEMA:
        raise ValueError(f"unknown specialist feature schema {schema!r}; expected one of {sorted(FEATURES_BY_SCHEMA)}")
    return schema


def schema_of_features(features: Sequence[str]) -> str:
    """Return the schema name whose ordered feature tuple equals `features` (raises otherwise)."""
    feats = tuple(features)
    for name, tup in FEATURES_BY_SCHEMA.items():
        if feats == tup:
            return name
    raise ValueError("Feature schema mismatch: saved features match no known specialist schema")


# Tiered placement (Reach v3, Idea #15 (c)) never opens place 1.
MIN_TIER_PLACE = 2


@dataclass(frozen=True)
class SpecialistAdmissionPolicy:
    """Zero-harm admission policy using a calibrated local-isomer specialist score."""
    kmax: int = 2
    protect_top_m: int = 2
    min_place: int = 4
    protect_library_hits: bool = True

    # Calibrated specialist probability thresholds for slot 1 and slot 2
    prob_threshold_slot1: float = 0.25
    prob_threshold_slot2: float = 0.35

    # Optional hard safety floor on raw zero-prior `sp_plus_f - max_known_sp`
    min_sp_minus_maxk: float = -3.0

    # Pure zero-prior spectral insertion margin vs unpromoted knowns
    sp_slot_margin: float = 1.0
    # Optional stricter spectral insertion margin for pure-regio (no parent spectrum) candidates
    regio_slot_margin: float | None = None

    # Reach v3 tiered placement (Idea #15 (c)). With both tiers `None` the legacy single-tier
    # path runs unchanged (bit-exact). Place 1 is never opened, a generated candidate never moves
    # above a library-promoted known, and known candidates never change their relative order.
    # Tier 3: an admitted candidate with `specialist_prob >= tier3_prob` may take place 3 when its
    # `sp_plus_f` beats the known at place 3 by its own slot margin (or `tier3_margin`, if larger).
    tier3_prob: float | None = None
    tier3_margin: float | None = None
    # Tier 2: an admitted candidate with `specialist_prob >= tier2_prob` may take place 2 only when
    # `sp_plus_f > known_sp[place 2] + max(own slot margin, tier2_margin)`.
    tier2_prob: float | None = None
    tier2_margin: float = 2.0

    # Reach v4 unlocked options (4 Dec 2026 ruling; all None -> legacy bit-exact):
    # Tier 1 (#57): an admitted multi-parent candidate on a !promoted query with
    # `specialist_prob >= tier1_prob` and `sp_plus_f - max_known_sp >= tier1_margin`
    # (and `sp_plus_f > known_sp[0] + tier1_margin`, finite known_sp[0]) may take place 1.
    tier1_prob: float | None = None
    tier1_margin: float = 2.5
    tier1_require_multi_parent: bool = True

    # Adaptive tail kmax (Places >= tail_min_place, >= 6) on !promoted queries:
    # Allows up to `tail_kmax` (<= 6) total generated candidates on !promoted queries,
    # inserting tail candidates (`prob >= tail_prob_threshold`) strictly at rank >= tail_min_place
    # using pure zero-prior spectral insertion (`sp_plus_f > known_sp + tail_slot_margin`).
    tail_kmax: int | None = None
    tail_prob_threshold: float = 0.04
    tail_min_place: int = 8
    tail_slot_margin: float = 0.0

    @property
    def tiered(self) -> bool:
        return self.tier3_prob is not None or self.tier2_prob is not None

    def validate(self) -> None:
        if isinstance(self.kmax, bool) or not (1 <= int(self.kmax) <= MAX_TRACK2_KMAX):
            raise ValueError(f"kmax must be in [1, {MAX_TRACK2_KMAX}], got {self.kmax!r}")
        if isinstance(self.protect_top_m, bool) or int(self.protect_top_m) < MIN_TRACK2_PROTECT_TOP_M:
            raise ValueError(f"protect_top_m must be >= {MIN_TRACK2_PROTECT_TOP_M}, got {self.protect_top_m!r}")
        if isinstance(self.min_place, bool) or int(self.min_place) < MIN_TRACK2_PLACE:
            raise ValueError(f"min_place must be >= {MIN_TRACK2_PLACE}, got {self.min_place!r}")
        if not (0.0 <= float(self.prob_threshold_slot1) <= 1.0):
            raise ValueError(f"prob_threshold_slot1 out of [0, 1]: {self.prob_threshold_slot1!r}")
        if not (0.0 <= float(self.prob_threshold_slot2) <= 1.0):
            raise ValueError(f"prob_threshold_slot2 out of [0, 1]: {self.prob_threshold_slot2!r}")
        if not math.isfinite(float(self.min_sp_minus_maxk)):
            raise ValueError(f"min_sp_minus_maxk must be finite: {self.min_sp_minus_maxk!r}")
        if not math.isfinite(float(self.sp_slot_margin)):
            raise ValueError(f"sp_slot_margin must be finite: {self.sp_slot_margin!r}")
        if self.regio_slot_margin is not None and not math.isfinite(float(self.regio_slot_margin)):
            raise ValueError(f"regio_slot_margin must be finite: {self.regio_slot_margin!r}")
        for name, val in (("tier3_prob", self.tier3_prob), ("tier2_prob", self.tier2_prob)):
            if val is not None and (isinstance(val, bool) or not (0.0 <= float(val) <= 1.0)):
                raise ValueError(f"{name} out of [0, 1]: {val!r}")
        if self.tier3_margin is not None and not math.isfinite(float(self.tier3_margin)):
            raise ValueError(f"tier3_margin must be finite: {self.tier3_margin!r}")
        if not math.isfinite(float(self.tier2_margin)) or float(self.tier2_margin) < 0.0:
            raise ValueError(f"tier2_margin must be finite and >= 0: {self.tier2_margin!r}")
        if (
            self.tier3_prob is not None
            and self.tier2_prob is not None
            and float(self.tier2_prob) < float(self.tier3_prob)
        ):
            raise ValueError("tier2_prob must be >= tier3_prob (place 2 needs at least the confidence of place 3)")
        if self.tier1_prob is not None:
            if isinstance(self.tier1_prob, bool) or not (0.0 <= float(self.tier1_prob) <= 1.0):
                raise ValueError(f"tier1_prob out of [0, 1]: {self.tier1_prob!r}")
            if self.tier2_prob is not None and float(self.tier1_prob) < float(self.tier2_prob):
                raise ValueError("tier1_prob must be >= tier2_prob")
        if not math.isfinite(float(self.tier1_margin)) or float(self.tier1_margin) < 0.0:
            raise ValueError(f"tier1_margin must be finite and >= 0: {self.tier1_margin!r}")
        if self.tail_kmax is not None:
            if isinstance(self.tail_kmax, bool) or not (int(self.kmax) <= int(self.tail_kmax) <= 6):
                raise ValueError(f"tail_kmax must be in [{self.kmax}, 6], got {self.tail_kmax!r}")
            if isinstance(self.tail_min_place, bool) or int(self.tail_min_place) < 6:
                raise ValueError(f"tail_min_place must be >= 6, got {self.tail_min_place!r}")
            if not (0.0 <= float(self.tail_prob_threshold) <= 1.0):
                raise ValueError(f"tail_prob_threshold out of [0, 1]: {self.tail_prob_threshold!r}")
            if not math.isfinite(float(self.tail_slot_margin)):
                raise ValueError(f"tail_slot_margin must be finite: {self.tail_slot_margin!r}")


def known_pure_sp_plus_f(row: Mapping[str, Any]) -> float:
    """Exact pure zero-prior neural spectral + formula score for a known `wave_d_s4_t1a` row."""
    if "sp_plus_f" in row and row["sp_plus_f"] is not None:
        v = float(row["sp_plus_f"])
        if math.isfinite(v):
            return v
    sp = float(row.get("spectral", 0.0) or 0.0)
    frag = float(row.get("fragment", 0.0) or 0.0)
    ana = float(row.get("analogue", 0.0) or 0.0)
    fm = float(row.get("formula", 0.0) or 0.0)
    return (sp - frag - ana) + fm


def _safe_float(v: Any, default: float = 0.0) -> float:
    if v is None:
        return default
    try:
        fv = float(v)
        return fv if math.isfinite(fv) else default
    except (TypeError, ValueError):
        return default


def _vs_second(arr: np.ndarray) -> np.ndarray:
    """For each index i, return arr[i] - max_{j != i} arr[j] (0.0 if len <= 1)."""
    n = len(arr)
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    order = np.argsort(-arr, kind="mergesort")
    top1_i = int(order[0])
    top1_v = float(arr[top1_i])
    top2_v = float(arr[int(order[1])])
    out = arr - top1_v
    out[top1_i] = top1_v - top2_v
    return out


def _inv_ranks(arr: np.ndarray) -> np.ndarray:
    """1 / rank (1-based, descending) inside a generated pool."""
    n = len(arr)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    order = np.argsort(-arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(1, n + 1, dtype=np.float64)
    return 1.0 / ranks


def known_rank_context(known_sp: Sequence[float]) -> dict[str, float]:
    """Pure zero-prior `sp_plus_f` of the knowns at places 2 and 3 (schema v2 context keys).

    `known_sp` is in known-list order (place 1 first). A missing or non-finite place falls back to
    the place above it, then to 0.0, so the features stay finite for short known lists.
    """
    vals = [float(x) for x in known_sp]
    top1 = vals[0] if vals and math.isfinite(vals[0]) else 0.0
    r2 = vals[1] if len(vals) > 1 and math.isfinite(vals[1]) else top1
    r3 = vals[2] if len(vals) > 2 and math.isfinite(vals[2]) else r2
    return {"rank2_known_sp": float(r2), "rank3_known_sp": float(r3)}


def extract_pool_features(
    novel_rows: Sequence[Mapping[str, Any]],
    known_ctx: Mapping[str, float],
    *,
    schema: str = FEATURE_SCHEMA_V1,
) -> np.ndarray:
    """Build the strictly zero-prior `(n_cands, n_features)` matrix of one molecule's generated pool.

    `schema="v1"` is the frozen Reach v2 layout (bit-exact). `schema="v2"` keeps the v1 columns in
    place, un-aliases `has_vnp1` / `has_regio` and appends `SPECIALIST_FEATURES_V2_EXTRA`
    (it reads `rank2_known_sp` / `rank3_known_sp` from `known_ctx`, see `known_rank_context`).
    """
    _check_schema(schema)
    X1 = _extract_pool_features_v1(novel_rows, known_ctx)
    if schema == FEATURE_SCHEMA_V1:
        return X1
    n = len(novel_rows)
    if schema == FEATURE_SCHEMA_V1_SHIFT:
        if n == 0:
            return np.zeros((0, len(SPECIALIST_FEATURES_V1_SHIFT)), dtype=np.float64)
        extra_sh = np.column_stack([
            np.array([_safe_float(r.get(col), 0.0) for r in novel_rows], dtype=np.float64)
            for col in SPECIALIST_FEATURES_V1_SHIFT_EXTRA
        ])
        return np.nan_to_num(np.hstack([X1, extra_sh]), nan=0.0, posinf=0.0, neginf=0.0)
    if n == 0:
        return np.zeros((0, len(SPECIALIST_FEATURES_V2)), dtype=np.float64)

    def _flag(name: str) -> np.ndarray:
        return np.array([1.0 if bool(r.get(name, False)) else 0.0 for r in novel_rows], dtype=np.float64)

    X = X1.copy()
    # Un-alias: in v2 `has_vnp1` / `has_regio` mean only their own sources.
    X[:, SPECIALIST_FEATURES.index("has_vnp1")] = _flag("has_vnp1")
    X[:, SPECIALIST_FEATURES.index("has_regio")] = _flag("has_regio")
    has_gp = _flag("has_glyco_parent")
    has_gc = _flag("has_glyco_core")
    has_mp = _flag("has_mmp_parent")
    has_ms = _flag("has_mmp_seed")
    log_mmp = np.array([math.log1p(max(0.0, _safe_float(r.get("mmp_count"), 0.0))) for r in novel_rows], dtype=np.float64)
    sp = X1[:, SPECIALIST_FEATURES.index("sp_plus_f")]
    f2 = X1[:, SPECIALIST_FEATURES.index("flare_v2")]
    maxk_sp = float(known_ctx.get("max_known_sp", 0.0))
    top1_sp = float(known_ctx.get("top1_known_sp", maxk_sp))
    r2_sp = float(known_ctx.get("rank2_known_sp", top1_sp))
    r3_sp = float(known_ctx.get("rank3_known_sp", r2_sp))
    extra = np.column_stack([
        has_gp, has_gc, has_mp, has_ms, log_mmp,
        sp - r2_sp, sp - r3_sp, _vs_second(f2),
    ])
    return np.nan_to_num(np.hstack([X, extra]), nan=0.0, posinf=0.0, neginf=0.0)


def _extract_pool_features_v1(
    novel_rows: Sequence[Mapping[str, Any]],
    known_ctx: Mapping[str, float],
) -> np.ndarray:
    """Build `(n_cands, len(SPECIALIST_FEATURES))` strictly zero-prior feature matrix for one molecule."""
    n = len(novel_rows)
    n_feat = len(SPECIALIST_FEATURES)
    if n == 0:
        return np.zeros((0, n_feat), dtype=np.float64)

    sp = np.array([_safe_float(r.get("sp_plus_f"), 0.0) for r in novel_rows], dtype=np.float64)
    rk = np.array([_safe_float(r.get("rk_v"), 0.0) for r in novel_rows], dtype=np.float64)
    gl = np.array([_safe_float(r.get("glacier_v2"), 0.0) for r in novel_rows], dtype=np.float64)
    f1_raw = np.array([_safe_float(r.get("flare_v1"), math.nan) for r in novel_rows], dtype=np.float64)
    f2 = np.array([_safe_float(r.get("flare_v2"), 0.0) for r in novel_rows], dtype=np.float64)
    # When FLARE v1 is dropped (all-NaN across the pool), fall back cleanly to FLARE v2 so
    # monotone-positive specialist features do not collapse to 0.0; bit-exact when FLARE v1 is present.
    f1_absent = not np.isfinite(f1_raw).any()
    f1 = f2.copy() if f1_absent else np.where(np.isfinite(f1_raw), f1_raw, 0.0)
    mc = np.array([
        max(_safe_float(r.get("parent_modcos"), 0.0), _safe_float(r.get("mmp_parent_modcos"), 0.0))
        for r in novel_rows
    ], dtype=np.float64)

    c_a = np.array([_safe_float(r.get("cos_A_ema"), rk[i]) for i, r in enumerate(novel_rows)], dtype=np.float64)
    c_b = np.array([_safe_float(r.get("cos_B_ema"), rk[i]) for i, r in enumerate(novel_rows)], dtype=np.float64)
    c_s = np.array([_safe_float(r.get("cos_sim67"), rk[i]) for i, r in enumerate(novel_rows)], dtype=np.float64)
    c_f = np.array([_safe_float(r.get("cos_final30B"), rk[i]) for i, r in enumerate(novel_rows)], dtype=np.float64)
    c_mat = np.stack([c_a, c_b, c_s, c_f], axis=1)
    ens4_min = np.min(c_mat, axis=1)
    ens4_std = np.std(c_mat, axis=1)

    ice_raw = np.array([
        float(r["iceberg_bf"]) if (r.get("iceberg_bf") is not None and math.isfinite(float(r["iceberg_bf"]))) else np.nan
        for r in novel_rows
    ], dtype=np.float64)
    has_ice = np.isfinite(ice_raw).astype(np.float64)
    ice_fill = np.where(np.isfinite(ice_raw), ice_raw, 0.0)

    maxk_sp = float(known_ctx.get("max_known_sp", 0.0))
    top5_sp = float(known_ctx.get("top5_known_sp", maxk_sp))
    medk_sp = float(known_ctx.get("med_known_sp", maxk_sp))
    top1_sp = float(known_ctx.get("top1_known_sp", maxk_sp))
    maxk_gl = float(known_ctx.get("max_known_glacier_v2", 0.0))
    maxk_rk = float(known_ctx.get("max_known_rk_v", 0.0))
    maxk_f2 = float(known_ctx.get("max_known_flare_v2", 0.0))
    if f1_absent and "max_known_flare_v1" in known_ctx:
        maxk_f1 = maxk_f2
    else:
        maxk_f1 = float(known_ctx.get("max_known_flare_v1", 0.0))

    sp_minus_maxk = sp - maxk_sp
    sp_minus_top5 = sp - top5_sp
    sp_minus_medk = sp - medk_sp
    sp_minus_top1k = sp - top1_sp
    gl_minus_maxk = gl - maxk_gl
    rk_minus_maxk = rk - maxk_rk
    f1_minus_maxk = f1 - maxk_f1
    f2_minus_maxk = f2 - maxk_f2
    n_beat = (
        (gl > maxk_gl).astype(np.float64)
        + (rk > maxk_rk).astype(np.float64)
        + (f1 > maxk_f1).astype(np.float64)
        + (f2 > maxk_f2).astype(np.float64)
    )

    pool_log_size = np.full(n, math.log1p(float(n)), dtype=np.float64)
    sp_vs_max = sp - float(np.max(sp))
    sp_vs_sec = _vs_second(sp)
    sp_sd = float(np.std(sp))
    sp_z = (sp - float(np.mean(sp))) / sp_sd if sp_sd > 1e-9 else np.zeros(n, dtype=np.float64)
    gl_vs_max = gl - float(np.max(gl))
    gl_vs_sec = _vs_second(gl)
    rk_vs_max = rk - float(np.max(rk))
    rk_vs_sec = _vs_second(rk)
    f1_vs_max = f1 - float(np.max(f1))
    f2_vs_max = f2 - float(np.max(f2))
    mc_vs_max = mc - float(np.max(mc))
    inv_r_sp = _inv_ranks(sp)
    inv_r_gl = _inv_ranks(gl)
    inv_r_rk = _inv_ranks(rk)

    has_v1_raw = np.array([1.0 if bool(r.get("has_vnp1", False)) else 0.0 for r in novel_rows], dtype=np.float64)
    has_v2_raw = np.array([1.0 if bool(r.get("has_vnp2", False)) else 0.0 for r in novel_rows], dtype=np.float64)
    has_rg_raw = np.array([1.0 if bool(r.get("has_regio", False)) else 0.0 for r in novel_rows], dtype=np.float64)
    has_gp_raw = np.array([1.0 if bool(r.get("has_glyco_parent", False)) else 0.0 for r in novel_rows], dtype=np.float64)
    has_gc_raw = np.array([1.0 if bool(r.get("has_glyco_core", False)) else 0.0 for r in novel_rows], dtype=np.float64)
    has_mp_raw = np.array([1.0 if bool(r.get("has_mmp_parent", False)) else 0.0 for r in novel_rows], dtype=np.float64)
    has_ms_raw = np.array([1.0 if bool(r.get("has_mmp_seed", False)) else 0.0 for r in novel_rows], dtype=np.float64)
    # Map Reach v2 1-step parent-grounded sources (`glyco_parent`, `mmp_ref_parent`) onto the `has_vnp1`
    # feature channel and ΔF=0 seed-edit sources (`glyco_core`, `mmp_seed_df0`) onto `has_regio`, while
    # preserving bit-exact behavior when only `vnp1`/`vnp2`/`regio` are present.
    has_v1 = np.maximum(has_v1_raw, np.maximum(has_gp_raw, has_mp_raw))
    has_v2 = has_v2_raw
    has_rg = np.maximum(has_rg_raw, np.maximum(has_gc_raw, has_ms_raw))
    n_src = has_v1_raw + has_v2_raw + has_rg_raw + has_gp_raw + has_gc_raw + has_mp_raw + has_ms_raw
    multi_src = (n_src >= 2.0).astype(np.float64)
    log_nmp = np.array([
        math.log1p(max(0.0, _safe_float(r.get("parent_n_matched"), _safe_float(r.get("matched_peaks"), 0.0))))
        for r in novel_rows
    ], dtype=np.float64)
    log_nrt = np.array([math.log1p(max(1.0, _safe_float(r.get("n_routes"), 1.0))) for r in novel_rows], dtype=np.float64)
    inv_seed = np.array([
        0.0
        if _safe_float(r.get("min_seed_rank"), _safe_float(r.get("seed_rank"), 99.0)) >= 50.0
        else 1.0 / max(1.0, _safe_float(r.get("min_seed_rank"), _safe_float(r.get("seed_rank"), 99.0)))
        for r in novel_rows
    ], dtype=np.float64)
    is_paired = np.array([1.0 if str(r.get("regio_subfamily", "")) == "paired_fg_swap" else 0.0 for r in novel_rows], dtype=np.float64)

    X = np.column_stack([
        sp, rk, gl, f1, f2, ens4_min, ens4_std, has_ice, ice_fill,
        sp_minus_maxk, sp_minus_top5, sp_minus_medk, sp_minus_top1k,
        gl_minus_maxk, rk_minus_maxk, f1_minus_maxk, f2_minus_maxk, n_beat,
        pool_log_size, sp_vs_max, sp_vs_sec, sp_z,
        gl_vs_max, gl_vs_sec, rk_vs_max, rk_vs_sec,
        f1_vs_max, f2_vs_max, mc_vs_max,
        inv_r_sp, inv_r_gl, inv_r_rk,
        has_v1, has_v2, has_rg, n_src, multi_src,
        mc, log_nmp, log_nrt, inv_seed, is_paired,
    ])
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def monotone_constraints_vector(schema: str = FEATURE_SCHEMA_V1) -> list[int]:
    """Return +1 for positive-evidence features and 0 otherwise (for LightGBM / HistGBR)."""
    _check_schema(schema)
    mono = MONOTONE_BY_SCHEMA[schema]
    return [1 if f in mono else 0 for f in FEATURES_BY_SCHEMA[schema]]


def admit_specialist_candidates(
    known_rows: Sequence[Mapping[str, Any]],
    novel_rows: Sequence[Mapping[str, Any]],
    specialist_probs: Sequence[float],
    policy: SpecialistAdmissionPolicy,
    *,
    top_k: int = CUT,
) -> list[dict[str, Any]]:
    """Admit up to `policy.kmax` (<= 2) novel candidates ordered by calibrated specialist score.

    Enforces all Track 2 / graveyard zero-harm invariants unconditionally:
      1. Places `1..max(protect_top_m, min_place - 1)` AND all library-promoted knowns NEVER displaced.
      2. At most `policy.kmax` (<= 2) generated candidates appear in the top `top_k`.
      3. Generated candidates carry `prior = 0.0`, `is_generated = True`, `promoted = False`.
      4. `specialist_prob` is used STRICTLY for intra-generated ordering and slot admission,
         NEVER for placement against known candidates.
      5. Placement against unpromoted knowns uses pure zero-prior `sp_plus_f > known_sp + margin`
         (known wins ties).
    """
    policy.validate()
    if not known_rows:
        return []
    if len(novel_rows) != len(specialist_probs):
        raise ValueError(f"novel_rows ({len(novel_rows)}) and specialist_probs ({len(specialist_probs)}) length mismatch")

    known_list: list[dict[str, Any]] = []
    known_sp_list: list[float] = []
    for r in known_rows:
        rec = dict(r)
        rec["key"] = str(rec["key"])
        rec["is_generated"] = False
        rec["promoted"] = bool(rec.get("promoted", False))
        rec.setdefault("source", "index")
        known_list.append(rec)
        known_sp_list.append(known_pure_sp_plus_f(rec))

    if not novel_rows:
        out = known_list[:top_k]
        for rnk, item in enumerate(out, 1):
            item["rank"] = rnk
        return out

    fin_all = [x for x in known_sp_list if math.isfinite(x)]
    max_known_sp = max(fin_all) if fin_all else 0.0
    known_keys = {r["key"] for r in known_list}
    seen_gen_keys: set[str] = set()

    scored: list[tuple[float, float, str, dict[str, Any]]] = []
    for g, prob_raw in zip(novel_rows, specialist_probs):
        gk = str(g["key"])
        if gk in known_keys or gk in seen_gen_keys:
            continue
        sp_v = float(g.get("sp_plus_f", np.nan))
        prob = float(prob_raw)
        if not math.isfinite(sp_v) or not math.isfinite(prob):
            continue
        if fin_all and (sp_v - max_known_sp) < float(policy.min_sp_minus_maxk):
            continue
        seen_gen_keys.add(gk)

        has_v1 = bool(g.get("has_vnp1", False))
        has_v2 = bool(g.get("has_vnp2", False))
        has_rg = bool(g.get("has_regio", False))
        has_gp = bool(g.get("has_glyco_parent", False))
        has_gc = bool(g.get("has_glyco_core", False))
        has_mp = bool(g.get("has_mmp_parent", False))
        has_ms = bool(g.get("has_mmp_seed", False))
        has_parent_grounded = has_v1 or has_v2 or has_gp or has_mp
        if has_v1 and has_rg:
            src_tag = "local_spec_v1_regio"
        elif has_v1:
            src_tag = "local_spec_vnp1"
        elif has_v2:
            src_tag = "local_spec_vnp2"
        elif has_gp:
            src_tag = "local_spec_glyco_parent"
        elif has_mp:
            src_tag = "local_spec_mmp_parent"
        elif has_gc:
            src_tag = "local_spec_glyco_core"
        elif has_ms:
            src_tag = "local_spec_mmp_seed"
        else:
            src_tag = "local_spec_regio"

        is_pure_regio = (has_rg or has_gc or has_ms) and (not has_parent_grounded)
        slot_margin = (
            float(policy.regio_slot_margin)
            if (is_pure_regio and policy.regio_slot_margin is not None)
            else float(policy.sp_slot_margin)
        )

        rec_g = {
            "molecule_id": str(g.get("molecule_id", known_list[0].get("molecule_id", ""))),
            "key": gk,
            "smiles": str(g.get("smiles", "")),
            "formula_key": int(g.get("formula_key", 0)),
            "formula_rank": int(g.get("formula_rank", 1)),
            "score": sp_v,           # strictly raw pure zero-prior sp_plus_f
            "prior": 0.0,            # ZERO database/parent prior!
            "formula": float(g.get("formula", 0.0) or 0.0),
            "spectral": float(g.get("sp_neural", sp_v)),
            "fragment": 0.0,
            "analogue": 0.0,
            "library_cosine": np.nan,
            "library_spectra": 0,
            "promoted": False,
            "source": src_tag,
            "is_generated": True,
            "simulated": float(g.get("glacier_v2", np.nan)),
            "parent_modcos": float(g.get("parent_modcos", 0.0) or 0.0),
            "n_routes": int(g.get("n_routes", 1) or 1),
            "best_reaction": str(g.get("best_reaction", "")),
            "specialist_prob": prob,
            "_sp_raw": sp_v,
            "_slot_margin": slot_margin,
            "_multi_parent": _is_multi_parent_candidate(g),
        }
        scored.append((prob, sp_v, gk, rec_g))

    if not scored:
        out = known_list[:top_k]
        for rnk, item in enumerate(out, 1):
            item["rank"] = rnk
        return out

    scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
    chosen: list[dict[str, Any]] = []
    if scored[0][0] >= float(policy.prob_threshold_slot1):
        chosen.append(scored[0][3])
        if int(policy.kmax) >= 2 and len(scored) >= 2 and scored[1][0] >= float(policy.prob_threshold_slot2):
            chosen.append(scored[1][3])

    if not chosen:
        out = known_list[:top_k]
        for rnk, item in enumerate(out, 1):
            item["rank"] = rnk
        if policy.tail_kmax is None or int(policy.tail_kmax) <= int(policy.kmax):
            return out
        return _apply_tier1_and_tail(out, known_list, known_sp_list, scored, policy, top_k=top_k)

    if policy.tiered:
        merged = _place_tiered(known_list, known_sp_list, chosen, policy, top_k=top_k)
        if policy.tier1_prob is None and (policy.tail_kmax is None or int(policy.tail_kmax) <= int(policy.kmax)):
            return merged
        return _apply_tier1_and_tail(merged, known_list, known_sp_list, scored, policy, top_k=top_k)

    min_idx = max(int(policy.protect_top_m), int(policy.min_place) - 1)
    head = known_list[:min_idx]
    rem = list(zip(known_list[min_idx:], known_sp_list[min_idx:]))
    if policy.protect_library_hits:
        k_prom = [r for r, _ in rem if r["promoted"]]
        rem_unp = [(r, sp_k) for r, sp_k in rem if not r["promoted"]]
    else:
        k_prom = []
        rem_unp = rem

    # Pure zero-prior spectral_insert: ordered by raw sp_plus_f desc (known wins ties)
    chosen_ins = sorted(chosen, key=lambda d: (-d["_sp_raw"], d["key"]))
    tail: list[dict[str, Any]] = []
    gi = 0
    ki = 0
    n_g = len(chosen_ins)
    n_k = len(rem_unp)
    while gi < n_g and ki < n_k:
        g_sp = float(chosen_ins[gi]["_sp_raw"])
        g_margin = float(chosen_ins[gi]["_slot_margin"])
        k_sp = float(rem_unp[ki][1])
        if g_sp > k_sp + g_margin:
            item_g = dict(chosen_ins[gi])
            item_g.pop("_sp_raw", None)
            item_g.pop("_slot_margin", None)
            item_g.pop("_multi_parent", None)
            tail.append(item_g)
            gi += 1
        else:
            tail.append(rem_unp[ki][0])
            ki += 1
    while ki < n_k:
        tail.append(rem_unp[ki][0])
        ki += 1
    while gi < n_g and (len(head) + len(k_prom) + len(tail)) < top_k:
        item_g = dict(chosen_ins[gi])
        item_g.pop("_sp_raw", None)
        item_g.pop("_slot_margin", None)
        item_g.pop("_multi_parent", None)
        tail.append(item_g)
        gi += 1

    merged = (head + k_prom + tail)[:top_k]
    for rnk, item in enumerate(merged, 1):
        item["rank"] = rnk
    if policy.tier1_prob is None and (policy.tail_kmax is None or int(policy.tail_kmax) <= int(policy.kmax)):
        return merged
    return _apply_tier1_and_tail(merged, known_list, known_sp_list, scored, policy, top_k=top_k)


def _is_multi_parent_candidate(g: Mapping[str, Any]) -> bool:
    """True when a generated candidate has multi-route / multi-source / multi-parent support."""
    n_routes = int(g.get("n_routes", 0) or 0)
    n_src = len(g.get("sources") or ())
    parents = g.get("parent_keys") or g.get("parents") or ()
    return n_routes >= 2 or n_src >= 2 or len(parents) >= 2


def _apply_tier1_and_tail(
    merged: list[dict[str, Any]],
    known_list: list[dict[str, Any]],
    known_sp_list: list[float],
    scored: list[tuple[float, float, str, dict[str, Any]]],
    policy: SpecialistAdmissionPolicy,
    *,
    top_k: int,
) -> list[dict[str, Any]]:
    """Apply opt-in Reach v4 Tier-1 Place-1 promotion (#57) and adaptive tail kmax (Places >= 6)
    strictly on !promoted queries."""
    has_prom = any(bool(r.get("promoted", False)) for r in known_list)
    if has_prom or not known_list or not scored:
        return merged

    fin_all = [x for x in known_sp_list if math.isfinite(x)]
    max_known_sp = max(fin_all) if fin_all else 0.0

    # 1. Opt-in Tier-1 Place-1 promotion on !promoted queries (#57)
    # Selects strictly from `scored[0]` (already filtered for finite prob/sp_plus_f & non-known keys).
    if (
        policy.tier1_prob is not None
        and fin_all
        and _known_row_tier_sp_finite(known_list[0], known_sp_list[0])
    ):
        pr, g_sp, gk, rec_top = scored[0]
        mp_ok = (not policy.tier1_require_multi_parent) or bool(rec_top.get("_multi_parent", False))
        if (
            pr >= float(policy.tier1_prob)
            and (g_sp - max_known_sp) >= float(policy.tier1_margin)
            and g_sp > float(known_sp_list[0]) + float(policy.tier1_margin)
            and mp_ok
        ):
            idx_m = next((i for i, r in enumerate(merged) if str(r["key"]) == gk and r.get("is_generated")), None)
            if idx_m is not None:
                merged = [dict(merged[idx_m])] + [dict(r) for i, r in enumerate(merged) if i != idx_m]
                merged[0]["tier_place"] = 1

    # 2. Opt-in adaptive tail kmax in Places >= tail_min_place (>= 6) on !promoted queries
    if policy.tail_kmax is not None and int(policy.tail_kmax) > int(policy.kmax):
        cur_gen = sum(1 for r in merged if r.get("is_generated"))
        slots_left = int(policy.tail_kmax) - cur_gen
        if slots_left > 0:
            present = {str(r["key"]) for r in merged}
            tail_pool = [
                (pr, sp_v, gk, rec_g)
                for pr, sp_v, gk, rec_g in scored
                if gk not in present and pr >= float(policy.tail_prob_threshold)
            ]
            if tail_pool:
                tail_pool.sort(key=lambda x: (-x[0], -x[1], x[2]))
                chosen_tail = [dict(x[3]) for x in tail_pool[:slots_left]]
                chosen_tail.sort(key=lambda d: (-d["_sp_raw"], d["key"]))
                # Tail candidates NEVER jump ahead of tail_min_place OR any already-admitted higher-prob generated candidate
                max_gen_idx = max((i for i, r in enumerate(merged) if r.get("is_generated")), default=-1)
                head_len = max(int(policy.tail_min_place) - 1, max_gen_idx + 1, 2)
                head = list(merged[:head_len])
                rem = list(merged[head_len:])
                out_tail: list[dict[str, Any]] = []
                gi = 0
                ri = 0
                while gi < len(chosen_tail) and ri < len(rem):
                    r_row = rem[ri]
                    if r_row.get("is_generated") or r_row.get("promoted"):
                        out_tail.append(r_row)
                        ri += 1
                        continue
                    k_sp = known_pure_sp_plus_f(r_row)
                    g_sp = float(chosen_tail[gi]["_sp_raw"])
                    if math.isfinite(k_sp) and g_sp > k_sp + float(policy.tail_slot_margin):
                        item_g = dict(chosen_tail[gi])
                        item_g.pop("_sp_raw", None)
                        item_g.pop("_slot_margin", None)
                        item_g.pop("_multi_parent", None)
                        item_g["tier_place"] = len(head) + len(out_tail) + 1
                        out_tail.append(item_g)
                        gi += 1
                    else:
                        out_tail.append(r_row)
                        ri += 1
                while ri < len(rem):
                    out_tail.append(rem[ri])
                    ri += 1
                while gi < len(chosen_tail) and (len(head) + len(out_tail)) < top_k:
                    item_g = dict(chosen_tail[gi])
                    item_g.pop("_sp_raw", None)
                    item_g.pop("_slot_margin", None)
                    item_g.pop("_multi_parent", None)
                    item_g["tier_place"] = len(head) + len(out_tail) + 1
                    out_tail.append(item_g)
                    gi += 1
                merged = (head + out_tail)[:top_k]

    out = merged[:top_k]
    for rnk, item in enumerate(out, 1):
        item["rank"] = rnk
    return out


def tier_min_index(prob: float, policy: SpecialistAdmissionPolicy) -> int:
    """0-based earliest known index a generated candidate may be inserted before (never 0)."""
    base_idx = max(int(policy.protect_top_m), int(policy.min_place) - 1)
    idx = base_idx
    if policy.tier3_prob is not None and float(prob) >= float(policy.tier3_prob):
        idx = min(idx, 2)
    if policy.tier2_prob is not None and float(prob) >= float(policy.tier2_prob):
        idx = min(idx, 1)
    return max(idx, MIN_TIER_PLACE - 1)


def _known_row_tier_sp_finite(krow: Mapping[str, Any], k_sp: float) -> bool:
    """True iff the known candidate's spectral/score fields are finite and safe to compare in the tier path."""
    if not math.isfinite(k_sp):
        return False
    has_sp = False
    for col in ("sp_plus_f", "score", "spectral", "fragment", "analogue", "formula"):
        if col not in krow:
            continue
        val = krow[col]
        if val is None:
            if col == "score":
                return False
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(fval):
            return False
        if col in ("sp_plus_f", "spectral"):
            has_sp = True
    return has_sp


def _place_tiered(
    known_list: list[dict[str, Any]],
    known_sp_list: list[float],
    chosen: list[dict[str, Any]],
    policy: SpecialistAdmissionPolicy,
    *,
    top_k: int,
) -> list[dict[str, Any]]:
    """Tiered zero-prior spectral insertion (Reach v3). Knowns keep their relative order.

    Each admitted candidate gets an earliest place from its tier (`tier_min_index`): place 2 for
    tier 2, place 3 for tier 3, `max(protect_top_m, min_place - 1) + 1` otherwise; never place 1,
    and never above the last library-promoted known (when `protect_library_hits`). Walking the
    known list in order, the first pending candidate (best `sp_plus_f` first) whose earliest place
    allows the current position is inserted before the known there when its `sp_plus_f` beats that
    known's by the slot margin (`max(own margin, tier2_margin)` at place 2, `max(own margin,
    tier3_margin)` at place 3). Known wins ties, and a known with any non-finite spectral/score
    field cannot be passed in the tier path. With no candidate in a tier this reproduces the
    legacy single-tier merge whenever no promoted known sits below the protected head.
    """
    floor_idx = MIN_TIER_PLACE - 1
    if policy.protect_library_hits:
        prom_idx = [i for i, r in enumerate(known_list) if r["promoted"]]
        if prom_idx:
            floor_idx = max(floor_idx, prom_idx[-1] + 1)
    pending = sorted(chosen, key=lambda d: (-d["_sp_raw"], d["key"]))
    g_min = {id(g): max(tier_min_index(float(g["specialist_prob"]), policy), floor_idx) for g in pending}

    def _emit(g: dict[str, Any], place_idx: int) -> dict[str, Any]:
        item = dict(g)
        item.pop("_sp_raw", None)
        item.pop("_slot_margin", None)
        item.pop("_multi_parent", None)
        item["tier_place"] = int(place_idx) + 1
        return item

    out: list[dict[str, Any]] = []
    for i, (krow, k_sp) in enumerate(zip(known_list, known_sp_list)):
        while pending:
            g = next((x for x in pending if g_min[id(x)] <= i), None)
            if g is None:
                break
            margin = float(g["_slot_margin"])
            if i == 1:
                margin = max(margin, float(policy.tier2_margin))
            elif i == 2 and policy.tier3_margin is not None:
                margin = max(margin, float(policy.tier3_margin))
            if _known_row_tier_sp_finite(krow, k_sp) and float(g["_sp_raw"]) > float(k_sp) + margin:
                out.append(_emit(g, len(out)))
                pending.remove(g)
            else:
                break
        out.append(krow)
    while pending and len(out) < top_k:
        g = pending.pop(0)
        out.append(_emit(g, len(out)))
    merged = out[:top_k]
    for rnk, item in enumerate(merged, 1):
        item["rank"] = rnk
    return merged



# ---------------------------------------------------------------------------
# Monotone-Constrained Specialist Models (ML/DL Gate #5: w >= 0 on pos evidence)
# ---------------------------------------------------------------------------

class MonotoneLogisticSpecialist:
    """L2-regularized logistic specialist with strict `w_j >= 0` on the schema's monotone features."""

    def __init__(self, l2: float = 5.0, *, feature_schema: str = FEATURE_SCHEMA_V1) -> None:
        self.l2 = float(l2)
        self.feature_schema = _check_schema(feature_schema)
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

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "MonotoneLogisticSpecialist":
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
        # Hard assert sign bounds (ML/DL Gate #5)
        for j, feat in enumerate(feats):
            if feat in mono and self.w_[j] < -1e-12:
                raise RuntimeError(f"Sign-bound violation on {feat}: {self.w_[j]}")
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        from scipy.special import expit

        if self.w_ is None or self.mu_ is None or self.sd_ is None:
            raise RuntimeError("MonotoneLogisticSpecialist must be fitted before predict_proba")
        X = np.asarray(X, dtype=np.float64)
        if len(X) == 0:
            return np.zeros(0, dtype=np.float64)
        Xs = (X - self.mu_) / self.sd_
        return np.asarray(expit(self.b_ + Xs @ self.w_), dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        if self.w_ is None or self.mu_ is None or self.sd_ is None:
            raise RuntimeError("Model not fitted")
        out = {
            "features": list(self.features),
            "l2": self.l2,
            "b": self.b_,
            "w": self.w_.tolist(),
            "mu": self.mu_.tolist(),
            "sd": self.sd_.tolist(),
            "converged": self.converged_,
        }
        if self.feature_schema != FEATURE_SCHEMA_V1:
            out["feature_schema"] = self.feature_schema
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MonotoneLogisticSpecialist":
        schema = schema_of_features(data["features"])
        if "feature_schema" in data and str(data["feature_schema"]) != schema:
            raise ValueError("Feature schema mismatch in MonotoneLogisticSpecialist.from_dict")
        obj = cls(l2=float(data.get("l2", 5.0)), feature_schema=schema)
        obj.b_ = float(data["b"])
        obj.w_ = np.asarray(data["w"], dtype=np.float64)
        obj.mu_ = np.asarray(data["mu"], dtype=np.float64)
        obj.sd_ = np.asarray(data["sd"], dtype=np.float64)
        obj.converged_ = bool(data.get("converged", True))
        if len(obj.w_) != len(obj.features):
            raise ValueError("Weight vector length does not match the feature schema")
        return obj


# ---------------------------------------------------------------------------
# Pure-NumPy HistGradientBoosting inference (Reach v3, Idea #15 (d))
# ---------------------------------------------------------------------------
# Kaggle runs scikit-learn 1.6.1; the specialist is fitted under a newer local version. Unpickling a
# joblib file across versions is unsupported, so the fitted trees are exported to plain JSON and
# evaluated here with NumPy only. The traversal and the summation order follow scikit-learn's
# `_raw_predict` (baseline first, then each tree in fit order), so probabilities match to float
# precision (unit-tested at 1e-12).
HGBR_JSON_SCHEMA = "local_isomer_specialist_hgbr/v1"


def export_hgbr_to_dict(hgbr: Any, *, feature_schema: str = FEATURE_SCHEMA_V1) -> dict[str, Any]:
    """Export a fitted binary `HistGradientBoostingClassifier` to a JSON-serialisable dict."""
    import sklearn

    _check_schema(feature_schema)
    if int(getattr(hgbr, "n_trees_per_iteration_", 1)) != 1:
        raise ValueError("only binary HistGradientBoostingClassifier models are supported")
    is_cat = getattr(hgbr, "is_categorical_", None)
    if is_cat is not None and bool(np.any(is_cat)):
        raise ValueError("categorical features are not supported by the NumPy exporter")
    n_feat = int(hgbr.n_features_in_)
    if n_feat != len(FEATURES_BY_SCHEMA[feature_schema]):
        raise ValueError(f"model has {n_feat} features, schema {feature_schema} has {len(FEATURES_BY_SCHEMA[feature_schema])}")
    trees = []
    for preds_iter in hgbr._predictors:
        if len(preds_iter) != 1:
            raise ValueError("expected one tree per boosting iteration")
        nodes = preds_iter[0].nodes
        if bool(np.any(nodes["is_categorical"])):
            raise ValueError("categorical split found; not supported by the NumPy exporter")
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
        raise ValueError(f"unexpected baseline shape {base.shape}")
    cst = getattr(hgbr, "monotonic_cst", None)
    return {
        "schema_version": HGBR_JSON_SCHEMA,
        "feature_schema": feature_schema,
        "n_features": n_feat,
        "baseline": float(base[0]),
        "n_trees": len(trees),
        "monotonic_cst": [int(c) for c in cst] if cst is not None else None,
        "fitted_sklearn_version": str(sklearn.__version__),
        "trees": trees,
    }


class NumpyHGBClassifier:
    """Binary HistGradientBoosting inference from `export_hgbr_to_dict` output (NumPy only, no pickle)."""

    def __init__(self, data: Mapping[str, Any]) -> None:
        if data.get("schema_version") != HGBR_JSON_SCHEMA:
            raise ValueError(f"unsupported HGBR JSON schema {data.get('schema_version')!r}")
        self.feature_schema = _check_schema(str(data.get("feature_schema", FEATURE_SCHEMA_V1)))
        self.n_features_in_ = int(data["n_features"])
        self.baseline_ = float(data["baseline"])
        cst = data.get("monotonic_cst")
        self.monotonic_cst = list(cst) if cst is not None else None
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
                raise ValueError("ragged tree arrays in HGBR JSON")
            internal = ~tree["is_leaf"]
            if np.any(tree["left"][internal] >= n_nodes) or np.any(tree["right"][internal] >= n_nodes):
                raise ValueError("child index out of range in HGBR JSON")
            if np.any(tree["feature_idx"][internal] < 0) or np.any(tree["feature_idx"][internal] >= self.n_features_in_):
                raise ValueError("feature index out of range in HGBR JSON")
            self.trees_.append(tree)

    def raw_predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError(f"expected X with {self.n_features_in_} columns, got shape {X.shape}")
        n = X.shape[0]
        raw = np.zeros(n, dtype=np.float64)
        raw += self.baseline_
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


class LocalIsomerSpecialist:
    """50/50 calibrated blend of MonotoneLogisticSpecialist + Monotone HistGradientBoosting."""

    def __init__(
        self,
        *,
        l2: float = 5.0,
        hgbr_max_iter: int = 150,
        hgbr_lr: float = 0.05,
        hgbr_max_depth: int = 3,
        hgbr_max_leaf_nodes: int = 12,
        hgbr_min_samples_leaf: int = 30,
        hgbr_l2: float = 5.0,
        blend_logit_weight: float = 0.5,
        random_state: int = 42,
        feature_schema: str = FEATURE_SCHEMA_V1,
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
        self.feature_schema = _check_schema(feature_schema)
        self.logit_: MonotoneLogisticSpecialist | None = None
        self.hgbr_: Any = None

    @property
    def features(self) -> tuple[str, ...]:
        return FEATURES_BY_SCHEMA[self.feature_schema]

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "LocalIsomerSpecialist":
        from sklearn.ensemble import HistGradientBoostingClassifier

        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.logit_ = MonotoneLogisticSpecialist(l2=self.l2, feature_schema=self.feature_schema).fit(X, y, sample_weight=sample_weight)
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
            raise RuntimeError("LocalIsomerSpecialist must be fitted before predict_proba")
        X = np.asarray(X, dtype=np.float64)
        if len(X) == 0:
            return np.zeros(0, dtype=np.float64)
        p_l = self.logit_.predict_proba(X)
        p_h = np.asarray(self.hgbr_.predict_proba(X)[:, 1], dtype=np.float64)
        w = self.blend_logit_weight
        return w * p_l + (1.0 - w) * p_h


DEFAULT_SPECIALIST_POLICY = SpecialistAdmissionPolicy(
    kmax=2,
    protect_top_m=2,
    min_place=4,
    protect_library_hits=True,
    prob_threshold_slot1=0.08,
    prob_threshold_slot2=0.08,
    min_sp_minus_maxk=-3.0,
    sp_slot_margin=1.0,
    regio_slot_margin=2.0,
)


# ---------------------------------------------------------------------------
# Deterministic Production Fit & Save/Load with Provenance Record
# ---------------------------------------------------------------------------

def _sha256_file(path: Any) -> str:
    import hashlib
    from pathlib import Path

    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _hgbr_monotonic_cst(hgbr: Any) -> list[int]:
    cst = getattr(hgbr, "monotonic_cst", None)
    return [int(c) for c in cst] if cst is not None else []


def hgbr_json_parity(hgbr: Any, hgbr_json: Mapping[str, Any], X: np.ndarray) -> float:
    """Max |p_numpy - p_sklearn| of class-1 probabilities on `X` (0.0 for an empty X)."""
    X = np.asarray(X, dtype=np.float64)
    if len(X) == 0:
        return 0.0
    p_sk = np.asarray(hgbr.predict_proba(X)[:, 1], dtype=np.float64)
    p_np = NumpyHGBClassifier(hgbr_json).predict_proba(X)[:, 1]
    return float(np.max(np.abs(p_sk - p_np)))


def save_production_specialist(
    specialist: LocalIsomerSpecialist,
    out_dir: Any,
    *,
    policy: SpecialistAdmissionPolicy = DEFAULT_SPECIALIST_POLICY,
    provenance: Mapping[str, Any] | None = None,
    parity_X: np.ndarray | None = None,
    write_joblib: bool = True,
) -> dict[str, Any]:
    """Save a fitted `LocalIsomerSpecialist` with a `.record.json` (SHA-256, sign audit).

    Writes `monotone_logistic.json`, `monotone_hgbr.json` (pure-NumPy trees, read by
    `load_production_specialist` in preference to joblib), and, when `write_joblib`, the legacy
    `monotone_hgbr.joblib`. When `parity_X` is given the record holds the max NumPy-vs-sklearn
    probability difference on it, and the save fails above 1e-9.
    """
    import json
    from pathlib import Path
    import joblib

    if specialist.logit_ is None or specialist.hgbr_ is None:
        raise RuntimeError("LocalIsomerSpecialist must be fitted before saving")
    if isinstance(specialist.hgbr_, NumpyHGBClassifier):
        raise RuntimeError("save_production_specialist needs the fitted scikit-learn model, not a JSON-loaded one")
    policy.validate()
    schema = specialist.feature_schema
    feats = FEATURES_BY_SCHEMA[schema]
    mono = MONOTONE_BY_SCHEMA[schema]

    out_path = Path(out_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    logit_path = out_path / "monotone_logistic.json"
    hgbr_path = out_path / "monotone_hgbr.joblib"
    hgbr_json_path = out_path / "monotone_hgbr.json"
    record_path = out_path / "specialist.record.json"

    logit_payload = {
        "schema_version": "local_isomer_specialist/v1",
        "blend_logit_weight": specialist.blend_logit_weight,
        "policy": asdict(policy),
        "monotone_pos_features": sorted(mono),
        "logistic": specialist.logit_.to_dict(),
    }
    if schema != FEATURE_SCHEMA_V1:
        logit_payload["feature_schema"] = schema
    logit_path.write_text(json.dumps(logit_payload, indent=2) + "\n", encoding="utf-8")
    hgbr_dict = export_hgbr_to_dict(specialist.hgbr_, feature_schema=schema)
    hgbr_json_path.write_text(json.dumps(hgbr_dict) + "\n", encoding="utf-8")
    if write_joblib:
        joblib.dump(specialist.hgbr_, hgbr_path, compress=3)
    parity = hgbr_json_parity(specialist.hgbr_, hgbr_dict, parity_X) if parity_X is not None else None
    if parity is not None and parity > 1e-9:
        raise RuntimeError(f"NumPy HGBR export parity failure: max |dp| = {parity}")

    # Direct weight & monotonicity audit
    weights_by_feature = {feat: round(float(specialist.logit_.w_[j]), 6) for j, feat in enumerate(feats)}
    mono_weights = [float(specialist.logit_.w_[j]) for j, feat in enumerate(feats) if feat in mono]
    min_mono_w = float(min(mono_weights)) if mono_weights else 0.0
    expected_cst = monotone_constraints_vector(schema)
    actual_cst = _hgbr_monotonic_cst(specialist.hgbr_)
    if min_mono_w < -1e-12:
        raise RuntimeError(f"ML/DL Gate #5 violation: min monotone weight {min_mono_w} < 0")
    if actual_cst != expected_cst:
        raise RuntimeError(f"HGBR monotonic_cst mismatch: {actual_cst} != {expected_cst}")

    artifacts = {
        "monotone_logistic_json": {"path": str(logit_path), "bytes": logit_path.stat().st_size, "sha256": _sha256_file(logit_path)},
        "monotone_hgbr_json": {"path": str(hgbr_json_path), "bytes": hgbr_json_path.stat().st_size, "sha256": _sha256_file(hgbr_json_path)},
    }
    if write_joblib:
        artifacts["monotone_hgbr_joblib"] = {"path": str(hgbr_path), "bytes": hgbr_path.stat().st_size, "sha256": _sha256_file(hgbr_path)}
    record = {
        "schema_version": "local_isomer_specialist_record/v1",
        "feature_schema": schema,
        "n_features": len(feats),
        "n_monotone_pos_features": len(mono),
        "blend_logit_weight": specialist.blend_logit_weight,
        "policy": asdict(policy),
        "logit_converged": bool(specialist.logit_.converged_),
        "min_monotone_weight": round(min_mono_w, 6),
        "all_monotone_pos_ge_zero": bool(min_mono_w >= -1e-12),
        "hgbr_monotonic_cst_verified": bool(actual_cst == expected_cst),
        "hgbr_json_parity_max_abs_dp": parity,
        "hgbr_fitted_sklearn_version": hgbr_dict["fitted_sklearn_version"],
        "weights_by_feature": weights_by_feature,
        "artifacts": artifacts,
        "provenance": dict(provenance or {}),
    }
    record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def load_production_specialist(
    model_dir: Any,
    *,
    prefer_json: bool = True,
) -> tuple[LocalIsomerSpecialist, SpecialistAdmissionPolicy, dict[str, Any]]:
    """Load a saved production `LocalIsomerSpecialist`, its `SpecialistAdmissionPolicy`, and `.record.json`.

    When `monotone_hgbr.json` exists (and `prefer_json`), the trees are evaluated with NumPy only and
    no joblib file is unpickled. Directories without it (the frozen Reach v2 specialist) load the
    joblib model exactly as before. A JSON file whose SHA-256 differs from the record is refused.
    """
    import json
    from pathlib import Path

    mdir = Path(model_dir).expanduser().resolve()
    logit_payload = json.loads((mdir / "monotone_logistic.json").read_text(encoding="utf-8"))
    record = json.loads((mdir / "specialist.record.json").read_text(encoding="utf-8"))
    logit = MonotoneLogisticSpecialist.from_dict(logit_payload["logistic"])
    schema = str(logit_payload.get("feature_schema", logit.feature_schema))
    if schema != logit.feature_schema:
        raise ValueError("feature_schema in monotone_logistic.json disagrees with its feature list")

    json_p = mdir / "monotone_hgbr.json"
    if prefer_json and json_p.is_file():
        rec_art = (record.get("artifacts") or {}).get("monotone_hgbr_json") or {}
        if rec_art.get("sha256") and rec_art["sha256"] != _sha256_file(json_p):
            raise ValueError(f"SHA-256 mismatch for {json_p}")
        hgbr: Any = NumpyHGBClassifier(json.loads(json_p.read_text(encoding="utf-8")))
        if hgbr.feature_schema != schema:
            raise ValueError("feature_schema of monotone_hgbr.json disagrees with monotone_logistic.json")
    else:
        import joblib

        hgbr = joblib.load(mdir / "monotone_hgbr.joblib")
    if int(getattr(hgbr, "n_features_in_", len(logit.features))) != len(logit.features):
        raise ValueError("HGBR feature count disagrees with the logistic feature schema")

    spec = LocalIsomerSpecialist(blend_logit_weight=float(logit_payload.get("blend_logit_weight", 0.5)), feature_schema=schema)
    spec.logit_ = logit
    spec.hgbr_ = hgbr
    policy = SpecialistAdmissionPolicy(**logit_payload["policy"])
    policy.validate()
    return spec, policy, record


def export_specialist_dir_to_json(
    src_dir: Any,
    dst_dir: Any,
    *,
    probe_X: np.ndarray | None = None,
    n_random_probe: int = 20000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Copy a joblib-based production specialist into `dst_dir` with a pure-NumPy `monotone_hgbr.json`.

    Verifies NumPy-vs-sklearn probability parity on `probe_X` (if given) and on `n_random_probe`
    random rows drawn around the logistic model's feature means / scales. `dst_dir` gets
    `monotone_logistic.json` (byte copy), `monotone_hgbr.json` and an updated `specialist.record.json`.
    The joblib file is not copied: the new directory needs no unpickling.
    """
    import json
    import shutil
    from pathlib import Path

    src = Path(src_dir).expanduser().resolve()
    dst = Path(dst_dir).expanduser().resolve()
    if src == dst:
        raise ValueError("src_dir and dst_dir must differ")
    spec, _policy, record = load_production_specialist(src, prefer_json=False)
    hgbr_dict = export_hgbr_to_dict(spec.hgbr_, feature_schema=spec.feature_schema)
    rng = np.random.default_rng(seed)
    mu = np.asarray(spec.logit_.mu_, dtype=np.float64)
    sd = np.asarray(spec.logit_.sd_, dtype=np.float64)
    X_rand = mu + rng.standard_normal((int(n_random_probe), len(mu))) * sd * 1.5
    parity_rand = hgbr_json_parity(spec.hgbr_, hgbr_dict, X_rand)
    parity_probe = hgbr_json_parity(spec.hgbr_, hgbr_dict, probe_X) if probe_X is not None else None
    worst = max(parity_rand, parity_probe or 0.0)
    if worst > 1e-9:
        raise RuntimeError(f"NumPy HGBR export parity failure: max |dp| = {worst}")

    dst.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src / "monotone_logistic.json", dst / "monotone_logistic.json")
    (dst / "monotone_hgbr.json").write_text(json.dumps(hgbr_dict) + "\n", encoding="utf-8")
    new_rec = dict(record)
    arts = {k: v for k, v in (record.get("artifacts") or {}).items() if k != "monotone_hgbr_joblib"}
    arts["monotone_logistic_json"] = {
        "path": str(dst / "monotone_logistic.json"),
        "bytes": (dst / "monotone_logistic.json").stat().st_size,
        "sha256": _sha256_file(dst / "monotone_logistic.json"),
    }
    arts["monotone_hgbr_json"] = {
        "path": str(dst / "monotone_hgbr.json"),
        "bytes": (dst / "monotone_hgbr.json").stat().st_size,
        "sha256": _sha256_file(dst / "monotone_hgbr.json"),
    }
    new_rec["artifacts"] = arts
    new_rec["feature_schema"] = spec.feature_schema
    new_rec["hgbr_json_export"] = {
        "source_dir": str(src),
        "source_joblib_sha256": _sha256_file(src / "monotone_hgbr.joblib"),
        "fitted_sklearn_version": hgbr_dict["fitted_sklearn_version"],
        "n_trees": hgbr_dict["n_trees"],
        "parity_random_rows": int(n_random_probe),
        "parity_random_max_abs_dp": parity_rand,
        "parity_probe_rows": int(len(probe_X)) if probe_X is not None else 0,
        "parity_probe_max_abs_dp": parity_probe,
    }
    new_rec["hgbr_json_parity_max_abs_dp"] = worst
    (dst / "specialist.record.json").write_text(json.dumps(new_rec, indent=2) + "\n", encoding="utf-8")
    return new_rec


def fit_production_specialist(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    out_dir: Any | None = None,
    policy: SpecialistAdmissionPolicy = DEFAULT_SPECIALIST_POLICY,
    provenance: Mapping[str, Any] | None = None,
    random_state: int = 42,
    feature_schema: str = FEATURE_SCHEMA_V1,
) -> tuple[LocalIsomerSpecialist, dict[str, Any] | None]:
    """Deterministically fit production `LocalIsomerSpecialist` (strictly dev folds 0-4) and optionally save."""
    spec = LocalIsomerSpecialist(random_state=random_state, feature_schema=feature_schema).fit(
        X_train, y_train, sample_weight=sample_weight
    )
    rec = None
    if out_dir is not None:
        rec = save_production_specialist(spec, out_dir, policy=policy, provenance=provenance, parity_X=X_train)
    return spec, rec
