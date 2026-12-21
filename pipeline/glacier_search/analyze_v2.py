"""Post-run paired analyzer for W1-A v2 vs W1-A v1 with 95% cluster-bootstrap CIs, leak/novelty forensics,
Wall #1 + Wall #2 (`score_0494`) metrics, blind control, downstream shortlist check, and Kaggle 2x T4 projection.

Usage:
    nice -n 10 .venv/bin/python -I pipeline/glacier_search/analyze_v2.py \
        --scored build/w16_w1a_v2_search/out/all_scored_v2.parquet \
        --truth /home/dean/mass-spec/build/w16_w1a_glacier_search/cohort_124_truth.parquet \
        --out-json pipeline/results/w16_w1a_v2_search/w1a_v2_analysis.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.glacier_search import common as C  # noqa: E402
from pipeline.glacier_search import v2_engine as E  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402

V1_SCORED_DEFAULT = INPUTS / "w16_w1a_glacier_search" / "colab_w16-w1a-glacier-search" / "out" / "all_scored.parquet"
V1_TRUTH_DEFAULT = INPUTS / "w16_w1a_glacier_search" / "cohort_124_truth.parquet"
V1_EXCL_DEFAULT = INPUTS / "w16_w1a_glacier_search" / "w1a_gpu_pack" / "excluded_keys.parquet"
V1_SEEDS_DEFAULT = INPUTS / "w16_w1a_glacier_search" / "w1a_gpu_pack" / "seeds_round0.parquet"
V1_PROTECTED_DEFAULT = INPUTS / "w16_w1a_glacier_search" / "w1a_gpu_pack" / "protected_keys.txt"
V1_BLIND_MAP_DEFAULT = INPUTS / "w16_w1a_glacier_search" / "blind_control_map.json"


def _cluster_bootstrap_ci(
    vals: np.ndarray,
    clusters: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = C.DEFAULT_SEED,
) -> tuple[float, float, float]:
    """Mean and 95% cluster-bootstrap CI over `vals` grouped by `clusters`."""
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    mean_v = float(np.mean(arr))
    if len(arr) == 1:
        return round(mean_v, 4), round(mean_v, 4), round(mean_v, 4)

    cl_arr = np.asarray(clusters)
    uniq_cl = np.unique(cl_arr)
    if len(uniq_cl) <= 1:
        return round(mean_v, 4), round(mean_v, 4), round(mean_v, 4)

    # Pre-group sums and counts per cluster for fast vectorized resampling
    cl_sums = np.array([float(arr[cl_arr == c].sum()) for c in uniq_cl], dtype=np.float64)
    cl_cnts = np.array([int((cl_arr == c).sum()) for c in uniq_cl], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq_cl), size=(int(n_boot), len(uniq_cl)))
    boot_means = cl_sums[idx].sum(axis=1) / np.maximum(cl_cnts[idx].sum(axis=1), 1.0)
    lo, hi = np.quantile(boot_means, [0.025, 0.975])
    return round(mean_v, 4), round(float(lo), 4), round(float(hi), 4)


def _eval_query_pool(
    qsub: pd.DataFrame,
    tkey: str,
    u_base: set[str],
    rank_col: str,
    *,
    max_round: int,
) -> dict[str, Any]:
    """Compute Wall #1 & Wall #2 metrics for one query up to `max_round` ranked by `rank_col`."""
    cum = qsub[qsub["round_found"] <= int(max_round)].copy()
    if len(cum):
        cum = cum[~cum["key"].astype(str).isin(u_base)].drop_duplicates("key", keep="first")
    if len(cum) == 0:
        return {
            "n_cands": 0,
            "rank": 0,
            "hit@1": 0,
            "hit@5": 0,
            "hit@25": 0,
            "hit@100": 0,
            "hit@all": 0,
            "mrr": 0.0,
            "auroc": float("nan"),
            "hit_operator": "",
            "hit_round": -1,
            "hit_score": float("nan"),
            "best_glacier_v2": float("nan"),
        }

    sc = (
        pd.to_numeric(cum[rank_col], errors="coerce").to_numpy(dtype=np.float64)
        if rank_col in cum.columns
        else np.full(len(cum), -999.0, dtype=np.float64)
    )
    cum = cum.assign(_rank_score=np.where(np.isfinite(sc), sc, -999.0))
    cum = cum.sort_values("_rank_score", ascending=False, kind="mergesort").reset_index(drop=True)
    gl_vals = pd.to_numeric(cum["glacier_v2"], errors="coerce").to_numpy(dtype=np.float64)
    best_gl = float(np.nanmax(gl_vals)) if np.any(np.isfinite(gl_vals)) else float("nan")

    hits = cum[cum["key"].astype(str) == tkey]
    if len(hits):
        rk = int(hits.index[0]) + 1
        hit_op = str(hits.iloc[0]["operator"])
        hit_round = int(hits.iloc[0]["round_found"])
        hit_sc = float(hits.iloc[0]["_rank_score"])
        n_decoys = len(cum) - 1
        auroc = float((len(cum) - rk) / n_decoys) if n_decoys > 0 else 1.0
    else:
        rk = 0
        hit_op = ""
        hit_round = -1
        hit_sc = float("nan")
        auroc = float("nan")

    return {
        "n_cands": int(len(cum)),
        "rank": rk,
        "hit@1": int(rk == 1),
        "hit@5": int(1 <= rk <= 5),
        "hit@25": int(1 <= rk <= 25),
        "hit@100": int(1 <= rk <= 100),
        "hit@all": int(rk >= 1),
        "mrr": float(1.0 / rk) if rk >= 1 else 0.0,
        "auroc": auroc,
        "hit_operator": hit_op,
        "hit_round": hit_round,
        "hit_score": hit_sc,
        "best_glacier_v2": best_gl,
    }


def _fisher_exact_2x2(a: int, b: int, c: int, d: int) -> float:
    """One-sided hypergeometric p-value P(X >= a) for 2x2 table [[a, b], [c, d]]."""
    n = a + b + c + d
    r1 = a + b
    c1 = a + c
    if n == 0:
        return 1.0
    lo = max(0, r1 + c1 - n)
    hi = min(r1, c1)
    denom = math.comb(n, c1)
    p = 0.0
    for x in range(max(a, lo), hi + 1):
        p += math.comb(r1, x) * math.comb(n - r1, c1 - x) / denom
    return float(min(1.0, max(0.0, p)))


def analyze_v2_results(
    v2_df: pd.DataFrame,
    truth_df: pd.DataFrame,
    *,
    v1_df: pd.DataFrame | None = None,
    excluded_df: pd.DataFrame | None = None,
    seeds_df: pd.DataFrame | None = None,
    protected_keys: set[str] | None = None,
    blind_map: list[dict[str, Any]] | None = None,
    status_dict: dict[str, Any] | None = None,
    n_rounds: int = 2,
    rank_col: str = "score_0494",
    check_full_formula: bool = True,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Run comprehensive Wall #1 + Wall #2 + paired W1-A v1 comparison + integrity & novelty audit.

    Denominator is ALWAYS the full cohort size (`len(truth_df)` per stratum); missing/empty queries
    are explicitly counted as misses (`0` hits) and recorded in `missing_query_ids`. Raises
    `RuntimeError` when `n_missing_queries > 0` unless `allow_partial=True`.
    """
    truth_by_q = {int(r.query_id): r._asdict() for r in truth_df.itertuples(index=False)}
    u_base_by_q: dict[int, set[str]] = {}
    if excluded_df is not None and len(excluded_df):
        for r in excluded_df.itertuples(index=False):
            u_base_by_q.setdefault(int(r.query_id), set()).add(str(r.key))
    r0_seed_keys_by_q: dict[int, set[str]] = {}
    if seeds_df is not None and len(seeds_df):
        for r in seeds_df.itertuples(index=False):
            r0_seed_keys_by_q.setdefault(int(r.query_id), set()).add(str(r.key))
    prot = protected_keys or set()

    eff_rank_col = rank_col if rank_col in v2_df.columns else ("guide_score" if "guide_score" in v2_df.columns else "tier2_score")
    real_v2 = v2_df[~v2_df["is_blind_control"].astype(bool)].copy() if len(v2_df) else v2_df.copy()
    blind_v2 = v2_df[v2_df["is_blind_control"].astype(bool)].copy() if len(v2_df) else v2_df.copy()
    real_v1 = (
        v1_df[~v1_df["is_blind_control"].astype(bool)].copy()
        if (v1_df is not None and len(v1_df))
        else pd.DataFrame()
    )

    # Full cohort denominator ALWAYS (never drop missing/empty queries!)
    q_ids_cohort = sorted(truth_by_q.keys())
    v2_qids_present = set(real_v2["query_id"].astype(int)) if len(real_v2) else set()
    missing_query_ids = [q for q in q_ids_cohort if q not in v2_qids_present]
    if missing_query_ids and not allow_partial:
        raise RuntimeError(
            f"Incomplete cohort output: {len(missing_query_ids)}/{len(q_ids_cohort)} cohort queries have 0 rows "
            f"(first missing: {missing_query_ids[:10]}). Pass --allow-partial for smoke/partial runs."
        )
    q_ids_present = q_ids_cohort

    # 1. Global integrity audit across ALL rows of v2_df
    n_stereo_viol = 0
    n_excl_viol = 0
    n_prot_viol = 0
    n_nan_rank = 0
    n_formula_viol = 0
    if len(v2_df):
        smis_all = v2_df["smiles"].astype(str).tolist()
        for s in smis_all:
            if any(tok in s for tok in C.STEREO_TOKENS):
                n_stereo_viol += 1
        for r in v2_df.itertuples(index=False):
            ck = str(r.key)
            qid_i = int(r.query_id)
            if ck in u_base_by_q.get(qid_i, set()):
                n_excl_viol += 1
            if ck in prot:
                n_prot_viol += 1
        if eff_rank_col in v2_df.columns:
            n_nan_rank = int((~np.isfinite(pd.to_numeric(v2_df[eff_rank_col], errors="coerce"))).sum())
        if check_full_formula:
            for s, want_f in zip(smis_all, v2_df["formula"].astype(str).tolist()):
                if C.mol_formula(s) != want_f:
                    n_formula_viol += 1

    # 2. Per-query evaluation across rounds + paired vs W1-A v1 (Round 2)
    per_round_rows: dict[int, list[dict[str, Any]]] = {r: [] for r in range(n_rounds + 1)}
    paired_rows: list[dict[str, Any]] = []
    rescue_details: list[dict[str, Any]] = []
    monotonic_gl_ok = True

    for qid in q_ids_present:
        trow = truth_by_q[qid]
        tkey = str(trow["truth_key"])
        stratum = str(trow["stratum"])
        is_fw = bool(trow.get("is_formula_wall_4_10", False))
        cluster = str(trow.get("cluster_id", tkey))
        u_base = u_base_by_q.get(qid, set())
        r0_keys = r0_seed_keys_by_q.get(qid, set())

        qsub_v2 = real_v2[real_v2["query_id"] == qid]
        prev_gl = -np.inf
        r2_v2 = None
        for r in range(n_rounds + 1):
            ev = _eval_query_pool(qsub_v2, tkey, u_base, eff_rank_col, max_round=r)
            if np.isfinite(ev["best_glacier_v2"]) and np.isfinite(prev_gl) and ev["best_glacier_v2"] < prev_gl - 1e-9:
                monotonic_gl_ok = False
            if np.isfinite(ev["best_glacier_v2"]):
                prev_gl = ev["best_glacier_v2"]
            rec = {"query_id": qid, "stratum": stratum, "is_formula_wall_4_10": is_fw, "cluster": cluster, **ev}
            per_round_rows[r].append(rec)
            if r == n_rounds:
                r2_v2 = rec

        assert r2_v2 is not None
        # Paired v1 (Round 2)
        if len(real_v1):
            qsub_v1 = real_v1[real_v1["query_id"] == qid]
            ev_v1 = _eval_query_pool(qsub_v1, tkey, u_base, "tier2_score", max_round=min(2, n_rounds))
        else:
            ev_v1 = None

        # Also evaluate v2 ranked by guide_score and score_0492 for ablation visibility
        ev_v2_guide = _eval_query_pool(qsub_v2, tkey, u_base, "guide_score", max_round=n_rounds) if "guide_score" in qsub_v2.columns else None
        ev_v2_0492 = _eval_query_pool(qsub_v2, tkey, u_base, "score_0492", max_round=n_rounds) if "score_0492" in qsub_v2.columns else None

        is_search_created = bool(r2_v2["hit@all"] == 1 and r2_v2["hit_round"] >= 1)
        is_strictly_novel = bool(is_search_created and (tkey not in r0_keys) and (tkey not in u_base) and (tkey not in prot))

        paired_rows.append(
            {
                "query_id": qid,
                "dataset": str(trow["dataset"]),
                "molecule_id": str(trow["molecule_id"]),
                "stratum": stratum,
                "is_formula_wall_4_10": is_fw,
                "cluster": cluster,
                "v2_hit_all": r2_v2["hit@all"],
                "v2_hit1": r2_v2["hit@1"],
                "v2_hit5": r2_v2["hit@5"],
                "v2_hit25": r2_v2["hit@25"],
                "v2_hit100": r2_v2["hit@100"],
                "v2_mrr": r2_v2["mrr"],
                "v2_auroc": r2_v2["auroc"],
                "v2_rank": r2_v2["rank"],
                "v2_hit_round": r2_v2["hit_round"],
                "v2_hit_op": r2_v2["hit_operator"],
                "v2_search_created": int(is_search_created),
                "v2_strictly_novel": int(is_strictly_novel),
                "v2_guide_mrr": ev_v2_guide["mrr"] if ev_v2_guide else float("nan"),
                "v2_0492_mrr": ev_v2_0492["mrr"] if ev_v2_0492 else float("nan"),
                "v1_hit_all": ev_v1["hit@all"] if ev_v1 else np.nan,
                "v1_hit1": ev_v1["hit@1"] if ev_v1 else np.nan,
                "v1_hit5": ev_v1["hit@5"] if ev_v1 else np.nan,
                "v1_hit25": ev_v1["hit@25"] if ev_v1 else np.nan,
                "v1_mrr": ev_v1["mrr"] if ev_v1 else np.nan,
            }
        )
        if r2_v2["hit@all"] == 1:
            rescue_details.append(
                {
                    "query_id": qid,
                    "dataset": str(trow["dataset"]),
                    "molecule_id": str(trow["molecule_id"]),
                    "stratum": stratum,
                    "is_formula_wall_4_10": is_fw,
                    "final_rank": int(r2_v2["rank"]),
                    "round_found": int(r2_v2["hit_round"]),
                    "operator": str(r2_v2["hit_operator"]),
                    "strictly_novel_search_rescue": is_strictly_novel,
                    "v1_hit_all": int(ev_v1["hit@all"]) if ev_v1 is not None else None,
                    "v1_rank": int(ev_v1["rank"]) if ev_v1 is not None else None,
                }
            )

    paired_df = pd.DataFrame(paired_rows)

    def _agg_stratum(sub: pd.DataFrame) -> dict[str, Any]:
        if len(sub) == 0:
            return {"n": 0}
        cl = sub["cluster"].to_numpy()
        ha_m, ha_lo, ha_hi = _cluster_bootstrap_ci(sub["v2_hit_all"].to_numpy(), cl)
        h25_m, h25_lo, h25_hi = _cluster_bootstrap_ci(sub["v2_hit25"].to_numpy(), cl)
        mrr_m, mrr_lo, mrr_hi = _cluster_bootstrap_ci(sub["v2_mrr"].to_numpy(), cl)
        au_vals = sub["v2_auroc"].dropna().to_numpy(dtype=np.float64)
        res: dict[str, Any] = {
            "n": int(len(sub)),
            "hit@1": int(sub["v2_hit1"].sum()),
            "hit@5": int(sub["v2_hit5"].sum()),
            "hit@25": int(sub["v2_hit25"].sum()),
            "hit@100": int(sub["v2_hit100"].sum()),
            "hit@all": int(sub["v2_hit_all"].sum()),
            "search_created_rescues": int(sub["v2_search_created"].sum()),
            "strictly_novel_search_rescues": int(sub["v2_strictly_novel"].sum()),
            "hit@all_rate": ha_m,
            "hit@all_ci95": [ha_lo, ha_hi],
            "hit@25_rate": h25_m,
            "hit@25_ci95": [h25_lo, h25_hi],
            "mrr": mrr_m,
            "mrr_ci95": [mrr_lo, mrr_hi],
            "mean_auroc_rescued": round(float(np.mean(au_vals)), 4) if len(au_vals) else None,
        }
        if sub["v1_hit_all"].notna().all():
            d_ha = sub["v2_hit_all"].to_numpy(dtype=np.float64) - sub["v1_hit_all"].to_numpy(dtype=np.float64)
            d_h25 = sub["v2_hit25"].to_numpy(dtype=np.float64) - sub["v1_hit25"].to_numpy(dtype=np.float64)
            d_mrr = sub["v2_mrr"].to_numpy(dtype=np.float64) - sub["v1_mrr"].to_numpy(dtype=np.float64)
            dha_m, dha_lo, dha_hi = _cluster_bootstrap_ci(d_ha, cl)
            dh25_m, dh25_lo, dh25_hi = _cluster_bootstrap_ci(d_h25, cl)
            dmrr_m, dmrr_lo, dmrr_hi = _cluster_bootstrap_ci(d_mrr, cl)
            res["vs_v1_paired"] = {
                "v1_hit@all": int(sub["v1_hit_all"].sum()),
                "v1_hit@25": int(sub["v1_hit25"].sum()),
                "v1_mrr": round(float(sub["v1_mrr"].mean()), 4),
                "gained_hit@all": int((d_ha > 0).sum()),
                "lost_hit@all": int((d_ha < 0).sum()),
                "delta_hit@all_rate": dha_m,
                "delta_hit@all_ci95": [dha_lo, dha_hi],
                "delta_hit@25_rate": dh25_m,
                "delta_hit@25_ci95": [dh25_lo, dh25_hi],
                "delta_mrr": dmrr_m,
                "delta_mrr_ci95": [dmrr_lo, dmrr_hi],
            }
        return res

    strata_summary = {
        "all_124": _agg_stratum(paired_df),
        "enveda_24": _agg_stratum(paired_df[paired_df["stratum"] == "enveda"]) if len(paired_df) else {"n": 0},
        "boardsim_t_lt_060": _agg_stratum(paired_df[paired_df["stratum"] == "boardsim_t_lt_0.60"]) if len(paired_df) else {"n": 0},
        "boardsim_t_ge_060": _agg_stratum(paired_df[paired_df["stratum"] == "boardsim_t_ge_0.60"]) if len(paired_df) else {"n": 0},
        "formula_wall_4_10": _agg_stratum(paired_df[paired_df["is_formula_wall_4_10"]]) if len(paired_df) else {"n": 0},
    }

    rounds_summary: dict[str, dict[str, Any]] = {}
    for r in range(n_rounds + 1):
        dfr = pd.DataFrame(per_round_rows[r])
        rounds_summary[f"round_{r}"] = {
            "n": int(len(dfr)),
            "hit@1": int(dfr["hit@1"].sum()) if len(dfr) else 0,
            "hit@5": int(dfr["hit@5"].sum()) if len(dfr) else 0,
            "hit@25": int(dfr["hit@25"].sum()) if len(dfr) else 0,
            "hit@100": int(dfr["hit@100"].sum()) if len(dfr) else 0,
            "hit@all": int(dfr["hit@all"].sum()) if len(dfr) else 0,
            "mrr": round(float(dfr["mrr"].mean()), 4) if len(dfr) else 0.0,
            "mean_cands": round(float(dfr["n_cands"].mean()), 1) if len(dfr) else 0.0,
        }

    # Operator attribution
    op_counts: dict[str, int] = {}
    for rec in rescue_details:
        op_counts[rec["operator"]] = op_counts.get(rec["operator"], 0) + 1

    # Spectrum-blind control check (R0 seed vs R1..R2 search-created)
    blind_checked = 0
    blind_r0_rescues = 0
    blind_search_rescues = 0
    if blind_map and len(blind_v2):
        for bm in blind_map:
            bqid = int(bm["blind_query_id"])
            tqid = int(bm["target_query_id"])
            if tqid not in truth_by_q:
                continue
            tkey = str(truth_by_q[tqid]["truth_key"])
            bsub = blind_v2[blind_v2["query_id"] == bqid]
            if len(bsub) == 0:
                continue
            blind_checked += 1
            hits = bsub[bsub["key"].astype(str) == tkey]
            if len(hits):
                if int(hits["round_found"].min()) == 0:
                    blind_r0_rescues += 1
                else:
                    blind_search_rescues += 1

    real_search_n = int(paired_df["v2_search_created"].sum()) if len(paired_df) else 0
    real_n = len(paired_df)
    fisher_p = (
        _fisher_exact_2x2(real_search_n, real_n - real_search_n, blind_search_rescues, blind_checked - blind_search_rescues)
        if (real_n > 0 and blind_checked > 0)
        else None
    )

    # Kaggle 2x T4 projection
    kaggle_proj = (
        status_dict.get("kaggle_2x_t4_projection", {})
        if isinstance(status_dict, dict)
        else {}
    )

    integrity = {
        "total_rows_checked": int(len(v2_df)),
        "n_stereo_violations": int(n_stereo_viol),
        "n_excluded_key_leaks": int(n_excl_viol),
        "n_protected_key_leaks": int(n_prot_viol),
        "n_formula_violations": int(n_formula_viol),
        "n_nonfinite_rank_scores": int(n_nan_rank),
        "monotonic_best_glacier_v2": bool(monotonic_gl_ok),
        "total_violations": int(n_stereo_viol + n_excl_viol + n_prot_viol + n_formula_viol + n_nan_rank),
    }

    return {
        "schema": "w16_w1a_v2_analysis/v1",
        "rank_col": eff_rank_col,
        "n_cohort_queries": int(len(q_ids_cohort)),
        "n_queries_present": int(len(q_ids_cohort) - len(missing_query_ids)),
        "n_missing_queries": int(len(missing_query_ids)),
        "missing_query_ids": [int(q) for q in missing_query_ids],
        "n_queries_analyzed": int(len(q_ids_present)),
        "allow_partial": bool(allow_partial),
        "total_real_scored_rows": int(len(real_v2)),
        "integrity": integrity,
        "rounds": rounds_summary,
        "strata": strata_summary,
        "operator_attribution_rescues": op_counts,
        "rescue_details": rescue_details,
        "spectrum_blind_control": {
            "n_blind_queries_checked": int(blind_checked),
            "n_blind_r0_seed_rescues": int(blind_r0_rescues),
            "n_blind_search_rescues_r1_2": int(blind_search_rescues),
            "fisher_p_real_vs_blind_search": round(fisher_p, 6) if fisher_p is not None else None,
        },
        "kaggle_2x_t4_projection": kaggle_proj,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scored", type=Path, required=True)
    ap.add_argument("--truth", type=Path, default=V1_TRUTH_DEFAULT)
    ap.add_argument("--v1-scored", type=Path, default=V1_SCORED_DEFAULT)
    ap.add_argument("--excluded", type=Path, default=V1_EXCL_DEFAULT)
    ap.add_argument("--seeds", type=Path, default=V1_SEEDS_DEFAULT)
    ap.add_argument("--protected", type=Path, default=V1_PROTECTED_DEFAULT)
    ap.add_argument("--blind-map", type=Path, default=V1_BLIND_MAP_DEFAULT)
    ap.add_argument("--status-json", type=Path, default=None)
    ap.add_argument("--n-rounds", type=int, default=2)
    ap.add_argument("--rank-col", default="score_0494")
    ap.add_argument("--allow-partial", action="store_true", help="Allow missing cohort queries (for CPU smoke runs)")
    ap.add_argument("--out-json", type=Path, required=True)
    a = ap.parse_args(argv)

    rg = E.ReadGuard(allow_protected_file=False)
    v2_df = pd.read_parquet(rg.check(a.scored, kind="v2_scored"))
    truth_df = pd.read_parquet(rg.check(a.truth, kind="truth"))
    v1_df = pd.read_parquet(rg.check(a.v1_scored, kind="v1_scored")) if a.v1_scored and a.v1_scored.is_file() else None
    excl_df = pd.read_parquet(rg.check(a.excluded, kind="excluded")) if a.excluded and a.excluded.is_file() else None
    seeds_df = pd.read_parquet(rg.check(a.seeds, kind="seeds")) if a.seeds and a.seeds.is_file() else None
    prot = (
        {line.strip() for line in rg.check(a.protected, kind="protected").read_text().splitlines() if line.strip()}
        if a.protected and a.protected.is_file()
        else set()
    )
    bmap = json.loads(rg.check(a.blind_map, kind="blind_map").read_text()) if a.blind_map and a.blind_map.is_file() else None
    st = json.loads(rg.check(a.status_json, kind="status").read_text()) if a.status_json and a.status_json.is_file() else None

    res = analyze_v2_results(
        v2_df,
        truth_df,
        v1_df=v1_df,
        excluded_df=excl_df,
        seeds_df=seeds_df,
        protected_keys=prot,
        blind_map=bmap,
        status_dict=st,
        n_rounds=a.n_rounds,
        rank_col=a.rank_col,
        allow_partial=bool(a.allow_partial),
    )
    C.dump_json(a.out_json, res)
    rg.save(a.out_json.with_name(a.out_json.stem + "_read_guard.json"))
    all_st = res["strata"]["all_124"]
    C.log(
        f"W1-A v2 analysis -> {a.out_json} | queries={res['n_queries_analyzed']} "
        f"| integrity_violations={res['integrity']['total_violations']} "
        f"| Hit@all={all_st.get('hit@all')} Hit@25={all_st.get('hit@25')} MRR={all_st.get('mrr')} "
        f"| blind_search_rescues={res['spectrum_blind_control']['n_blind_search_rescues_r1_2']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
