"""Nested-OOF Pareto Evaluation & Kaggle 2x T4 Budget Analysis for Track O5 Adaptive Router.

Strictly CPU-only (0.0 CU), zero CASMI / external_check reads, and strictly ZERO sealed_1_3
molecules (stays 100% inside non-sealed dev_2_3 across boardsim_ac, Enveda, and TIMS Bench).
`identity.load_protected()` is called solely to assert zero overlap with protected keys, never
for truth evaluation or threshold tuning.

Note on replayed shortlist baseline:
  Offline replay runs `wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1` (the exact 0.492
  pre-AnaCross known-DB shortlist, `deep_reach=False`, `batch_delta_net=False`), because
  `BoardSimContext` / `dev04_cube` does not store precomputed `F7-AnaCross` potentials for all
  `dev_2_3` shortlists. Live `0.494` inference passes `top1_anacross` directly when available.

Usage:
    nice -n 10 .venv/bin/python -I pipeline/results/w16_o5_adaptive_routing/eval_adaptive_routing.py
"""
from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
import sys
import time
from typing import Any

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.c3_placer import replay as RP  # noqa: E402
from pipeline.c3_placer import schema as S  # noqa: E402
from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation import identity  # noqa: E402
from pipeline.glacier_search.adaptive_router import (  # noqa: E402
    ASSUMED_W1A_MS_PER_CAND_2XT4,
    AdaptiveRouterPolicy,
    BudgetConfig,
    KAGGLE_HARD_CAP_MIN,
    KAGGLE_SAFETY_MARGIN_MIN,
    KAGGLE_USABLE_BUDGET_MIN,
    OBSERVED_W1A_MS_PER_CAND_L4_UNACCEL,
    PLANNING_BATCH_SETUP_OVERHEAD_S,
    PLANNING_FIXED_QUERY_OVERHEAD_S,
    PROJECTED_BASELINE_0494_MIN,
    RouteDecision,
    SCHEMA_VERSION,
    TIER_DEEP,
    TIER_SKIP,
    TIER_STANDARD,
    allocate_batch_budgets,
    calibrate_policy_on_fold,
    compute_confidence_score,
    extract_query_features,
    route_query,
)
from pipeline.paths import INPUTS  # noqa: E402

HERE = Path(__file__).resolve().parent
FOLDS = [0, 1, 2, 3, 4]
# Exact 0.492 pre-AnaCross profile faithfully replayed by BoardSimContext (no AnaCross in dev04_cube).
PROFILE = "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1"
OPERATING_POINTS = [0.15, 0.25, 0.35, 0.50, 0.65, 1.00]
N_TEST_GRID = [1000, 2000, 3000, 4000]

# Hidden-board class composition from m7_probes (pipeline/results/w16_probe_calibration/README.md):
# Class 1 = 12.2%, Class 2A = 43.7%, Class 2B = 14.6%, Class 3 = 29.5% (split 50/50 3A/3B).
M7_BOARD_WEIGHTS: dict[str, float] = {
    "A_twins": 0.122,
    "A_noref": 0.437,
    "A_unannot": 0.146,
    "B_tier3a": 0.1475,
    "B_tier3b": 0.1475,
}


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values, kind="mergesort")
    v = values[order]
    w = weights[order]
    cdf = np.cumsum(w) / np.sum(w)
    idx = int(np.searchsorted(cdf, q, side="left"))
    idx = min(max(idx, 0), len(v) - 1)
    return float(v[idx])


def calibrate_policy_weighted_oof(
    train_df: pd.DataFrame,
    *,
    target_routed_frac: float,
    deep_share_of_routed: float = 0.50,
    skip_promoted: bool = True,
    name: str = "o5_oof",
) -> AdaptiveRouterPolicy:
    """Calibrate reference scales and (tau_skip, tau_deep) strictly on training-fold features
    weighted by the realistic m7_probes board composition. Zero truth labels are used.
    """
    feats = list(train_df["feat"])
    weights = train_df["board_weight"].to_numpy(dtype=np.float64)

    base = calibrate_policy_on_fold(
        feats,
        target_routed_frac=target_routed_frac,
        deep_share_of_routed=deep_share_of_routed,
        skip_promoted=skip_promoted,
        name=name,
    )
    if target_routed_frac >= 1.0 or target_routed_frac <= 0.0:
        return base

    total_w = float(np.sum(weights))
    empty_mask = np.asarray([f.n_known_candidates <= 0 for f in feats], dtype=bool)
    prom_mask = np.asarray([f.is_promoted and skip_promoted for f in feats], dtype=bool)
    elig_mask = (~empty_mask) & (~prom_mask)

    w_empty = float(np.sum(weights[empty_mask]))
    w_elig = float(np.sum(weights[elig_mask]))
    if w_elig <= 0.0:
        return base

    elig_confs = np.asarray(
        [compute_confidence_score(f, base) for f, ok in zip(feats, elig_mask) if ok],
        dtype=np.float64,
    )
    elig_w = weights[elig_mask]

    need_routed_w = max(0.0, target_routed_frac * total_w - w_empty)
    q_skip = min(1.0, max(0.0, need_routed_w / w_elig))

    need_deep_w = max(0.0, target_routed_frac * deep_share_of_routed * total_w - w_empty)
    q_deep = min(q_skip, max(0.0, need_deep_w / w_elig))

    tau_skip = _weighted_quantile(elig_confs, elig_w, q_skip) if q_skip < 1.0 else (float(np.max(elig_confs)) + 1.0)
    tau_deep = _weighted_quantile(elig_confs, elig_w, q_deep) if q_deep > 0.0 else (float(np.min(elig_confs)) - 1.0)
    if tau_deep > tau_skip:
        tau_deep = tau_skip

    return AdaptiveRouterPolicy(**{**base.to_dict(), "tau_skip": tau_skip, "tau_deep": tau_deep})


def aggregate_fold_median_policy(
    fold_policies: dict[str, AdaptiveRouterPolicy],
    *,
    name: str,
) -> tuple[AdaptiveRouterPolicy, dict[str, dict[str, float]]]:
    """Build an exported policy as the coordinate-wise median across the 5 nested-OOF fold
    policies (NEVER refitting thresholds on the full evaluation cohort), plus per-parameter
    stability stats across folds.
    """
    pols = [fold_policies[str(f)] for f in FOLDS]
    scalar_fields = (
        "tau_skip",
        "tau_deep",
        "ref_score_med",
        "ref_score_scale",
        "ref_margin_med",
        "ref_margin_scale",
        "ref_glacier_med",
        "ref_glacier_scale",
        "ref_flare_med",
        "ref_flare_scale",
        "ref_w13_med",
        "ref_w13_scale",
        "ref_anacross_med",
        "ref_anacross_scale",
    )
    merged = dict(pols[0].to_dict())
    merged["name"] = name
    stability: dict[str, dict[str, float]] = {}
    for k in scalar_fields:
        vals = np.asarray([float(getattr(p, k)) for p in pols], dtype=np.float64)
        med = float(np.median(vals))
        merged[k] = med
        stability[k] = {
            "min": round(float(np.min(vals)), 5),
            "median": round(med, 5),
            "max": round(float(np.max(vals)), 5),
            "std": round(float(np.std(vals)), 5),
        }
    if merged["tau_deep"] > merged["tau_skip"]:
        merged["tau_deep"] = merged["tau_skip"]
    return AdaptiveRouterPolicy.from_dict(merged), stability


def build_episode_table() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Replay exact 0.492 pre-AnaCross known-DB shortlists strictly on non-sealed dev_2_3
    (0 sealed_1_3 molecules, 0 CASMI molecules, 0 protected keys).
    """
    t0 = time.time()
    raw = pq.read_table(
        INPUTS / "eval_boardsim_ac/timstof_np_expanded.parquet",
        filters=[("is_dev04", "==", True), ("fold", "in", [str(f) for f in FOLDS])],
    ).to_pandas()
    assigned = BAD.assign_congener_clusters(raw, tau_cluster=0.72)

    # Strictly filter to non-sealed dev_2_3 split (ZERO sealed_1_3 molecules!).
    dev23 = BAD.filter_manifest_by_split(assigned, split="dev_2_3")
    q_all = dev23[dev23.in_primary_pool].copy().sort_values(["dataset", "molecule_id"]).reset_index(drop=True)

    # Hard guards: zero sealed_1_3, zero CASMI/external, zero protected keys.
    assert q_all["is_dev04"].all()
    assert q_all["fold"].astype(int).isin(FOLDS).all()
    assert (q_all["board_split"].astype(str) == "dev_2_3").all(), "Non-dev_2_3 molecule leaked into cohort!"
    assert not q_all["dataset"].astype(str).str.contains("casmi|sealed|external", case=False, regex=True).any()
    # Explicitly permitted exclusion-only check (never used for truth evaluation or tuning).
    protected = set(identity.load_protected(ROOT / "legacy-pipeline/benchmark/frozen")["keys"])
    assert not (set(q_all["primary_key"].astype(str)) & protected), "Protected key overlap detected"

    # Load W1-A cohort and rescues, strictly intersected with non-sealed dev_2_3.
    c124 = pd.read_parquet(INPUTS / "w16_w1a_glacier_search/cohort_124_truth.parquet")
    c124_dev23 = c124[c124["in_dev_2_3"].astype(bool)]
    c124_pairs = set(zip(c124_dev23["dataset"].astype(str), c124_dev23["molecule_id"].astype(str)))

    with open(ROOT / "pipeline/results/w16_w1a_glacier_search/w1a_l4_analysis.json", "r", encoding="utf-8") as fh:
        w1a_analysis = json.load(fh)
    rescued_all_pairs = {(str(r["dataset"]), str(r["molecule_id"])) for r in w1a_analysis["rescue_details"]}
    rescued_search_pairs = {
        (str(r["dataset"]), str(r["molecule_id"]))
        for r in w1a_analysis["rescue_details"]
        if int(r["round_found"]) >= 1
    }

    ctx = BAC.BoardSimContext(q_all, load_bdn=False, load_reach=False)
    spec = replace(BAC.profile_spec_from_json(PROFILE), batch_delta_net=False, deep_reach=False)

    rows: list[dict[str, Any]] = []
    for r in q_all.itertuples(index=False):
        ds, mid = str(r.dataset), str(r.molecule_id)
        in_c124 = (ds, mid) in c124_pairs
        in_r_all = (ds, mid) in rescued_all_pairs and in_c124
        in_r_search = (ds, mid) in rescued_search_pairs and in_c124
        for cond in S.CONDITIONS:
            rep = RP.replay_molecule(ctx, spec, ds, mid, S.COND_TO_STRATUM[cond])
            feat = extract_query_features(
                rep["df"],
                perm=rep["perm"],
                is_promoted=bool(rep["promoted"]),
                query_id=f"{ds}:{mid}:{cond}",
            )
            base = rep["base"]
            tkeys = set(rep["truth_keys"])
            top1_hit = bool(base and base[0] in tkeys)
            hit25 = bool(any(k in tkeys for k in base[:25]))
            mrr = float(RP.replay_mrr(rep))
            rows.append(
                {
                    "dataset": ds,
                    "molecule_id": mid,
                    "fold": int(r.fold),
                    "cluster_id": str(r.cluster_id),
                    "cond": cond,
                    "is_c3": cond in S.CLASS3_CONDITIONS,
                    "board_weight": M7_BOARD_WEIGHTS[cond],
                    "in_cohort_w1a_dev23": in_c124 and (cond == "B_tier3b"),
                    "in_w1a_rescued_dev23": in_r_all and (cond == "B_tier3b"),
                    "in_w1a_search_dev23": in_r_search and (cond == "B_tier3b"),
                    "feat": feat,
                    "n_known": feat.n_known_candidates,
                    "is_promoted": feat.is_promoted,
                    "top1_score": feat.top1_score,
                    "margin_12": feat.margin_12,
                    "top1_glacier_v2": feat.top1_glacier_v2,
                    "top1_flare_v2": feat.top1_flare_v2,
                    "top1_w13_c1": feat.top1_w13_c1,
                    "formula_top1_prob": feat.formula_top1_prob,
                    "formula_entropy": feat.formula_entropy,
                    "top1_hit": top1_hit,
                    "hit25": hit25,
                    "mrr": mrr,
                }
            )

    df = pd.DataFrame(rows)
    meta = {
        "split": "dev_2_3_only",
        "sealed_1_3_molecules_included": 0,
        "casmi_molecules_included": 0,
        "protected_key_overlap": 0,
        "n_molecules_dev_2_3": int(len(q_all)),
        "n_molecules_gnps_dev_2_3": int((q_all["dataset"] == "gnps_timstof_stress").sum()),
        "n_molecules_enveda_dev_2_3": int((q_all["dataset"] == "enveda_natural_products").sum()),
        "n_molecules_timsbench_dev_2_3": int((q_all["dataset"] == "timsbench_plant_standards").sum()),
        "n_cohort_w1a_dev23_matched": int(df["in_cohort_w1a_dev23"].sum()),
        "n_w1a_rescued_dev23_matched": int(df["in_w1a_rescued_dev23"].sum()),
        "n_w1a_search_dev23_matched": int(df["in_w1a_search_dev23"].sum()),
        "n_episodes": int(len(df)),
        "replay_seconds": round(time.time() - t0, 2),
    }
    return df, meta


def _rate(mask: np.ndarray, cond_mask: np.ndarray) -> dict[str, Any]:
    denom = int(np.sum(cond_mask))
    num = int(np.sum(mask & cond_mask))
    return {"n": denom, "hits": num, "rate": round(num / denom, 4) if denom > 0 else None}


def evaluate_operating_point(
    df: pd.DataFrame,
    target_frac: float,
) -> tuple[dict[str, Any], dict[str, AdaptiveRouterPolicy]]:
    """Run strict nested 5-fold OOF evaluation for one target routed fraction."""
    tiers = np.full(len(df), -1, dtype=np.int64)
    fold_policy_objs: dict[str, AdaptiveRouterPolicy] = {}
    fold_policies_summary: dict[str, dict[str, Any]] = {}

    for held_fold in FOLDS:
        # Calibrate strictly on the 4 training folds of non-sealed boardsim_ac dev_2_3.
        train_df = df[df["fold"] != held_fold]
        pol = calibrate_policy_weighted_oof(
            train_df,
            target_routed_frac=target_frac,
            deep_share_of_routed=0.50,
            skip_promoted=(target_frac < 1.0),
            name=f"o5_oof_f{held_fold}_r{int(round(target_frac * 100))}",
        )
        fold_policy_objs[str(held_fold)] = pol
        fold_policies_summary[str(held_fold)] = {
            "tau_skip": round(pol.tau_skip, 5),
            "tau_deep": round(pol.tau_deep, 5),
            "skip_promoted": pol.skip_promoted,
            "ref_score_med": round(pol.ref_score_med, 4),
            "ref_margin_med": round(pol.ref_margin_med, 4),
            "ref_glacier_med": round(pol.ref_glacier_med, 4),
        }

        val_indices = np.flatnonzero(df["fold"].to_numpy(dtype=np.int64) == held_fold)
        for idx in val_indices:
            dec = route_query(df["feat"].iat[idx], pol)
            tiers[idx] = dec.tier

    assert np.all(tiers >= 0), "All rows must receive an OOF routing decision"
    routed = tiers >= TIER_STANDARD
    deep = tiers == TIER_DEEP
    skipped = tiers == TIER_SKIP

    # Weighted m7_probes realistic board metrics on non-sealed boardsim_ac dev_2_3.
    w_all = df["board_weight"].to_numpy(dtype=np.float64)
    w_sum = float(np.sum(w_all))
    realized_routed_frac_m7 = float(np.sum(w_all[routed]) / w_sum)
    realized_deep_frac_m7 = float(np.sum(w_all[deep]) / w_sum)
    realized_std_frac_m7 = float(np.sum(w_all[tiers == TIER_STANDARD]) / w_sum)
    realized_skip_frac_m7 = float(np.sum(w_all[skipped]) / w_sum)

    # Class 3 recall captured (all strictly non-sealed dev_2_3).
    is_b3a = df["cond"].to_numpy() == "B_tier3a"
    is_b3b = df["cond"].to_numpy() == "B_tier3b"
    is_b_all = is_b3a | is_b3b

    is_env_noref = (df["dataset"].to_numpy() == "enveda_natural_products") & (df["cond"].to_numpy() == "A_noref")
    is_env_miss_top1 = is_env_noref & (~df["top1_hit"].to_numpy(dtype=bool))
    is_env_miss_top25 = is_env_noref & (~df["hit25"].to_numpy(dtype=bool))
    is_env_hit_top1 = is_env_noref & df["top1_hit"].to_numpy(dtype=bool)
    is_env_b3b = (df["dataset"].to_numpy() == "enveda_natural_products") & (df["cond"].to_numpy() == "B_tier3b")

    is_tims_noref = (df["dataset"].to_numpy() == "timsbench_plant_standards") & (df["cond"].to_numpy() == "A_noref")
    is_tims_miss_top1 = is_tims_noref & (~df["top1_hit"].to_numpy(dtype=bool))
    is_tims_hit_top1 = is_tims_noref & df["top1_hit"].to_numpy(dtype=bool)
    is_tims_b3b = (df["dataset"].to_numpy() == "timsbench_plant_standards") & (df["cond"].to_numpy() == "B_tier3b")

    is_c_w1a = df["in_cohort_w1a_dev23"].to_numpy(dtype=bool)
    is_r_w1a = df["in_w1a_rescued_dev23"].to_numpy(dtype=bool)
    is_r_search = df["in_w1a_search_dev23"].to_numpy(dtype=bool)

    # Cond A (Class 1 / Class 2A / Class 2B) Rank-1 DB-hit protection.
    is_a_twins_hit = (df["cond"].to_numpy() == "A_twins") & df["top1_hit"].to_numpy(dtype=bool)
    is_a_noref_hit = (df["cond"].to_numpy() == "A_noref") & df["top1_hit"].to_numpy(dtype=bool)
    is_a_unannot_hit = (df["cond"].to_numpy() == "A_unannot") & df["top1_hit"].to_numpy(dtype=bool)
    is_cond_a_hit = is_a_twins_hit | is_a_noref_hit | is_a_unannot_hit

    w_a_hit = np.where(is_cond_a_hit, w_all, 0.0)
    m7_cond_a_top1_bypass_rate = float(np.sum(w_a_hit[skipped]) / np.sum(w_a_hit)) if np.sum(w_a_hit) > 0 else 0.0
    m7_in_db_mask = ~df["is_c3"].to_numpy(dtype=bool)
    w_in_db = np.where(m7_in_db_mask, w_all, 0.0)
    m7_h_top1_routed_exposure = float(np.sum(w_a_hit[routed]) / np.sum(w_in_db))

    # Kaggle 2x T4 projected budget allocation across N_test in {1000, 2000, 3000, 4000}.
    budget_by_n_test: dict[str, dict[str, Any]] = {}
    cfg_default = BudgetConfig(
        target_minutes=KAGGLE_USABLE_BUDGET_MIN - PROJECTED_BASELINE_0494_MIN,  # 360.0 min projected
        ms_per_candidate=ASSUMED_W1A_MS_PER_CAND_2XT4,
        fixed_query_overhead_s=PLANNING_FIXED_QUERY_OVERHEAD_S,
        batch_setup_overhead_s=PLANNING_BATCH_SETUP_OVERHEAD_S,
        tier2_multiplier=3.0,
    )
    for n_test in N_TEST_GRID:
        n_deep = int(round(n_test * realized_deep_frac_m7))
        n_std = int(round(n_test * realized_std_frac_m7))
        n_skip = max(0, n_test - n_deep - n_std)
        if n_skip + n_std + n_deep != n_test:
            n_std = max(0, n_test - n_deep - n_skip)
        synth_decs = (
            [RouteDecision(f"q_{i}", TIER_DEEP, "DEEP", -1.0, 0.85, "oof") for i in range(n_deep)]
            + [RouteDecision(f"q_{n_deep + i}", TIER_STANDARD, "STANDARD", -0.2, 0.55, "oof") for i in range(n_std)]
            + [RouteDecision(f"q_{n_deep + n_std + i}", TIER_SKIP, "SKIP", 1.5, 0.10, "oof") for i in range(n_skip)]
        )
        plan = allocate_batch_budgets(synth_decs, cfg_default)
        assert plan.projected_total_minutes <= cfg_default.target_minutes
        budget_by_n_test[str(n_test)] = plan.summary_dict()

    pt = {
        "target_routed_frac": target_frac,
        "m7_board_realized": {
            "routed_frac": round(realized_routed_frac_m7, 4),
            "tier0_skip_frac": round(realized_skip_frac_m7, 4),
            "tier1_standard_frac": round(realized_std_frac_m7, 4),
            "tier2_deep_frac": round(realized_deep_frac_m7, 4),
        },
        "class3_recall_captured": {
            "boardsim_cond_b_all": {"tier1_plus_2": _rate(routed, is_b_all), "tier2_deep": _rate(deep, is_b_all)},
            "boardsim_b_tier3a": {"tier1_plus_2": _rate(routed, is_b3a), "tier2_deep": _rate(deep, is_b3a)},
            "boardsim_b_tier3b": {"tier1_plus_2": _rate(routed, is_b3b), "tier2_deep": _rate(deep, is_b3b)},
            "enveda_dev23_b_tier3b": {"tier1_plus_2": _rate(routed, is_env_b3b), "tier2_deep": _rate(deep, is_env_b3b)},
            "enveda_dev23_noref_missed_top1": {"tier1_plus_2": _rate(routed, is_env_miss_top1), "tier2_deep": _rate(deep, is_env_miss_top1)},
            "enveda_dev23_noref_missed_top25": {"tier1_plus_2": _rate(routed, is_env_miss_top25), "tier2_deep": _rate(deep, is_env_miss_top25)},
            "timsbench_dev23_b_tier3b": {"tier1_plus_2": _rate(routed, is_tims_b3b), "tier2_deep": _rate(deep, is_tims_b3b)},
            "timsbench_dev23_noref_missed_top1": {"tier1_plus_2": _rate(routed, is_tims_miss_top1), "tier2_deep": _rate(deep, is_tims_miss_top1)},
            "cohort_w1a_dev23": {"tier1_plus_2": _rate(routed, is_c_w1a), "tier2_deep": _rate(deep, is_c_w1a)},
            "w1a_v1_rescued_dev23": {"tier1_plus_2": _rate(routed, is_r_w1a), "tier2_deep": _rate(deep, is_r_w1a)},
            "w1a_v1_search_rescued_dev23": {"tier1_plus_2": _rate(routed, is_r_search), "tier2_deep": _rate(deep, is_r_search)},
        },
        "cond_a_safety": {
            "m7_in_db_top1_bypass_rate": round(m7_cond_a_top1_bypass_rate, 4),
            "tier0_guaranteed_h_top1": 0.0,
            "m7_worst_case_routed_top1_exposure": round(m7_h_top1_routed_exposure, 4),
            "a_twins_top1_bypass": _rate(skipped, is_a_twins_hit),
            "a_noref_top1_bypass": _rate(skipped, is_a_noref_hit),
            "a_unannot_top1_bypass": _rate(skipped, is_a_unannot_hit),
            "enveda_dev23_noref_top1_bypass": _rate(skipped, is_env_hit_top1),
            "timsbench_dev23_noref_top1_bypass": _rate(skipped, is_tims_hit_top1),
        },
        "kaggle_2x_t4_budget_projected_360m": budget_by_n_test,
        "fold_thresholds": fold_policies_summary,
    }
    return pt, fold_policy_objs


def main() -> int:
    t0 = time.time()
    print("[O5] Building 0.492 pre-AnaCross known-DB episode table strictly on non-sealed dev_2_3...", flush=True)
    df, meta = build_episode_table()
    print(f"[O5] Episode table ready: {meta}", flush=True)

    signal_audit: dict[str, dict[str, Any]] = {}
    for cond, g in df.groupby("cond"):
        m12_fin = g["margin_12"].replace([np.inf, -np.inf], np.nan)
        signal_audit[str(cond)] = {
            "n": int(len(g)),
            "n_empty_db": int((g["n_known"] == 0).sum()),
            "promoted_rate": round(float(g["is_promoted"].mean()), 4),
            "top1_hit_rate": round(float(g["top1_hit"].mean()), 4),
            "mrr": round(float(g["mrr"].mean()), 4),
            "median_top1_score": round(float(g["top1_score"].median()), 3),
            "median_margin_12": round(float(m12_fin.median()), 3),
            "median_top1_glacier_v2": round(float(g["top1_glacier_v2"].median()), 4),
            "median_top1_flare_v2": round(float(g["top1_flare_v2"].median()), 4),
            "median_top1_w13_c1": round(float(g["top1_w13_c1"].median()), 4),
            "median_formula_top1_prob": round(float(g["formula_top1_prob"].median()), 4),
            "median_formula_entropy": round(float(g["formula_entropy"].median()), 4),
        }

    print("[O5] Running nested 5-fold OOF Pareto evaluation...", flush=True)
    pareto_points: list[dict[str, Any]] = []
    fold_policies_by_point: dict[float, dict[str, AdaptiveRouterPolicy]] = {}
    for frac in OPERATING_POINTS:
        pt, fp_objs = evaluate_operating_point(df, frac)
        pareto_points.append(pt)
        fold_policies_by_point[frac] = fp_objs

    # Export recommended 50% policy via coordinate-wise median of the 5 nested-OOF fold policies
    # (ZERO full-evaluation-set threshold refitting!).
    rec_frac = 0.50
    rec_fold_pols = fold_policies_by_point[rec_frac]
    rec_pol_median, rec_stability = aggregate_fold_median_policy(rec_fold_pols, name="o5_routing_policy_v1_r50_oof_median")
    rec_point = next(p for p in pareto_points if abs(p["target_routed_frac"] - rec_frac) < 1e-6)

    # Runtime envelope with explicit measured vs projected/assumed provenance.
    runtime_envelope = {
        "kaggle_hard_cap_min": KAGGLE_HARD_CAP_MIN,
        "safety_margin_min": KAGGLE_SAFETY_MARGIN_MIN,
        "usable_budget_min": KAGGLE_USABLE_BUDGET_MIN,
        "measured_kaggle_2x_t4_runs_from_submissions_md": {
            "sub_59382872_0492_w13c1_p59v2_full_min_upper_bound": 103.0,
            "sub_59413117_0492_probe_full_min_upper_bound": 100.0,
            "sub_59421778_w14_fast_bundle_full_min_upper_bound": 115.0,
            "sub_59542674_0494_plus_c3placer_twohop_full_min_approx": 155.0,
            "sub_59504538_0494_anacross_commit_smoke_10q_total_s": 546.0,
            "sub_59504538_0494_anacross_commit_smoke_10q_pipeline_s": 350.7,
        },
        "planning_projections_and_assumptions": {
            "projected_baseline_0494_min": PROJECTED_BASELINE_0494_MIN,
            "projected_baseline_0494_note": "Interpolated between measured 59421778 (<=115 min) and 59542674 (~155 min); 59504538 full runtime not separately logged.",
            "projected_remaining_budget_0494_min": KAGGLE_USABLE_BUDGET_MIN - PROJECTED_BASELINE_0494_MIN,
            "projected_remaining_budget_0494_plus_c3placer_min": KAGGLE_USABLE_BUDGET_MIN - 155.0,
            "observed_w1a_ms_per_cand_l4_unaccel": OBSERVED_W1A_MS_PER_CAND_L4_UNACCEL,
            "observed_w1a_ms_per_cand_source": "pipeline/results/w16_w1a_glacier_search/w1a_l4_analysis.json (observed_gpu_ms_per_row without _fast_chem_native.so)",
            "assumed_w1a_ms_per_cand_2x_t4_fp16": ASSUMED_W1A_MS_PER_CAND_2XT4,
            "assumed_w1a_ms_per_cand_source": "pipeline/results/w16_w1a_glacier_search/w1a_l4_analysis.json (assumed_t4_s_per_row_fp16=0.018)",
            "planning_fixed_query_overhead_s": PLANNING_FIXED_QUERY_OVERHEAD_S,
            "planning_batch_setup_overhead_s": PLANNING_BATCH_SETUP_OVERHEAD_S,
            "live_deadline_enforcement": "WallClockDeadlineController enforces real elapsed-time cutoff during live execution.",
        },
        "sensitivity_r50_by_latency_and_n_test_projected": {},
    }
    for lat_label, ms_c in [
        ("assumed_fp16_2x_t4_18ms", ASSUMED_W1A_MS_PER_CAND_2XT4),
        ("conservative_2x_margin_36ms", 36.0),
        ("observed_unaccel_l4_65ms", OBSERVED_W1A_MS_PER_CAND_L4_UNACCEL),
    ]:
        row_s = {}
        for n_test in N_TEST_GRID:
            r_deep = rec_point["m7_board_realized"]["tier2_deep_frac"]
            r_std = rec_point["m7_board_realized"]["tier1_standard_frac"]
            n_deep = int(round(n_test * r_deep))
            n_std = int(round(n_test * r_std))
            n_skip = max(0, n_test - n_deep - n_std)
            decs = (
                [RouteDecision(f"q_{i}", TIER_DEEP, "DEEP", -1.0, 0.85, "oof") for i in range(n_deep)]
                + [RouteDecision(f"q_{n_deep + i}", TIER_STANDARD, "STANDARD", -0.2, 0.55, "oof") for i in range(n_std)]
                + [RouteDecision(f"q_{n_deep + n_std + i}", TIER_SKIP, "SKIP", 1.5, 0.10, "oof") for i in range(n_skip)]
            )
            plan = allocate_batch_budgets(
                decs,
                BudgetConfig(target_minutes=360.0, ms_per_candidate=ms_c, tier2_multiplier=3.0),
            )
            assert plan.projected_total_minutes <= 360.0
            row_s[str(n_test)] = plan.summary_dict()
        runtime_envelope["sensitivity_r50_by_latency_and_n_test_projected"][lat_label] = row_s

    pareto_out = {
        "schema_version": "w16_o5_pareto_curve/v1",
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "profile_replayed": PROFILE,
        "baseline_shortlist_note": "Exact 0.492 pre-AnaCross known-DB shortlist (deep_reach=False, batch_delta_net=False); dev04_cube does not cache F7-AnaCross potentials.",
        "m7_board_weights": M7_BOARD_WEIGHTS,
        "dataset_meta": meta,
        "signal_audit_dev_2_3": signal_audit,
        "runtime_envelope": runtime_envelope,
        "pareto_points": pareto_points,
    }
    with open(HERE / "pareto_curve.json", "w", encoding="utf-8") as fh:
        json.dump(pareto_out, fh, indent=2)

    policy_out = {
        "schema_version": SCHEMA_VERSION,
        "recommended_operating_point": rec_frac,
        "calibration_method": "Coordinate-wise fold-median across 5 nested-OOF fold policies (each fitted strictly on 4 training folds of non-sealed dev_2_3; ZERO full-evaluation-set fitting).",
        "profile_replayed": PROFILE,
        "policy": rec_pol_median.to_dict(),
        "fold_policies": {k: v.to_dict() for k, v in rec_fold_pols.items()},
        "fold_stability": rec_stability,
        "default_budget_config_projected": {
            "target_minutes": KAGGLE_USABLE_BUDGET_MIN - PROJECTED_BASELINE_0494_MIN,
            "ms_per_candidate": ASSUMED_W1A_MS_PER_CAND_2XT4,
            "fixed_query_overhead_s": PLANNING_FIXED_QUERY_OVERHEAD_S,
            "batch_setup_overhead_s": PLANNING_BATCH_SETUP_OVERHEAD_S,
            "tier2_multiplier": 3.0,
            "min_cands_routed": 50,
            "max_cands_per_query": 2000,
        },
        "oof_validation_r50": {
            "m7_routed_frac": rec_point["m7_board_realized"]["routed_frac"],
            "boardsim_cond_b_capture_t12": rec_point["class3_recall_captured"]["boardsim_cond_b_all"]["tier1_plus_2"]["rate"],
            "cohort_w1a_dev23_capture_t12": rec_point["class3_recall_captured"]["cohort_w1a_dev23"]["tier1_plus_2"]["rate"],
            "w1a_rescued_dev23_capture_t12": rec_point["class3_recall_captured"]["w1a_v1_rescued_dev23"]["tier1_plus_2"]["rate"],
            "m7_in_db_top1_bypass_rate": rec_point["cond_a_safety"]["m7_in_db_top1_bypass_rate"],
        },
    }
    with open(HERE / "routing_policy_v1.json", "w", encoding="utf-8") as fh:
        json.dump(policy_out, fh, indent=2)

    print("\n=== Nested 5-Fold OOF Pareto Summary (Non-Sealed dev_2_3 Only, 0.492 Pre-AnaCross) ===")
    print(
        f"{'Target':>6} {'Realized':>8} {'CondB T1+2':>10} {'CondB T2':>9} "
        f"{'W1A C113':>9} {'W1A Resc':>9} {'EnvMiss':>8} {'DB1 Bypass':>10} {'T2 Mult@2k':>10}"
    )
    for p in pareto_points:
        c3 = p["class3_recall_captured"]
        sa = p["cond_a_safety"]
        b2k = p["kaggle_2x_t4_budget_projected_360m"]["2000"]
        print(
            f"{p['target_routed_frac']*100:5.0f}% "
            f"{p['m7_board_realized']['routed_frac']*100:7.1f}% "
            f"{c3['boardsim_cond_b_all']['tier1_plus_2']['rate']*100:9.1f}% "
            f"{c3['boardsim_cond_b_all']['tier2_deep']['rate']*100:8.1f}% "
            f"{c3['cohort_w1a_dev23']['tier1_plus_2']['rate']*100:8.1f}% "
            f"{c3['w1a_v1_rescued_dev23']['tier1_plus_2']['rate']*100:8.1f}% "
            f"{c3['enveda_dev23_noref_missed_top1']['tier1_plus_2']['rate']*100:7.1f}% "
            f"{sa['m7_in_db_top1_bypass_rate']*100:9.1f}% "
            f"{b2k['tier2_width_multiplier']:9.2f}x"
        )
    print(f"\n[O5] Done in {time.time() - t0:.1f}s. Wrote pareto_curve.json and routing_policy_v1.json.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
