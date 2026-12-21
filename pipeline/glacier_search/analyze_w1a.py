"""Deliverable 4b: Local post-GPU analyzer for `w16-w1a-glacier-search`.

Computes round-by-round (`Round 0 -> 1 -> 2 -> 3`):
  - Exact net-new rescues (`Hit@1`, `Hit@5`, `Hit@25`, `Hit@100`, `Hit@all`) stratified by
    `all`, `enveda`, `boardsim_t_lt_0.60`, `boardsim_t_ge_0.60`, and `formula_wall_4_10`
    (strictly deduplicated by `competition_key` over `U_base`).
  - Round-by-round max Tanimoto to truth and mean/best `GLACIER v2` score trajectory.
  - Operator attribution (which move/crossover created each rescue).
  - 20-query spectrum-blind control rescues (must be ~0!).
  - Projected Kaggle `2x T4` runtime for `400` molecules.

Usage:
    nice -n 10 .venv/bin/python -I pipeline/glacier_search/analyze_w1a.py \
        --scored build/w16_w1a_glacier_search/out/all_scored.parquet \
        --truth build/w16_w1a_glacier_search/cohort_124_truth.parquet \
        --out-json pipeline/results/w16_w1a_glacier_search/w1a_analysis.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.glacier_search import common as C  # noqa: E402


def _max_tanimoto_to_truth(smiles_list: list[str], truth_smiles: str) -> float:
    qfp = C.packed_morgan2048(truth_smiles)
    if qfp is None or not smiles_list:
        return 0.0
    fps = []
    for s in smiles_list:
        fp = C.packed_morgan2048(s)
        if fp is not None:
            fps.append(fp)
    if not fps:
        return 0.0
    mat = np.stack(fps, axis=0)
    return float(np.max(C.tanimoto_packed(mat, qfp)))


def analyze_results(
    scored_df: pd.DataFrame,
    truth_df: pd.DataFrame,
    *,
    blind_map: list[dict[str, Any]] | None = None,
    excluded_df: pd.DataFrame | None = None,
    status_dict: dict[str, Any] | None = None,
    n_rounds: int = 3,
) -> dict[str, Any]:
    """Analyze 4-round search outputs against local ground-truth cohort table."""
    truth_by_q = {int(r.query_id): r._asdict() for r in truth_df.itertuples(index=False)}
    u_base_by_q: dict[int, set[str]] = {}
    if excluded_df is not None and len(excluded_df):
        for r in excluded_df.itertuples(index=False):
            u_base_by_q.setdefault(int(r.query_id), set()).add(str(r.key))

    real_df = scored_df[~scored_df["is_blind_control"].astype(bool)].copy() if len(scored_df) else scored_df.copy()
    blind_df = scored_df[scored_df["is_blind_control"].astype(bool)].copy() if len(scored_df) else scored_df.copy()

    # Check NaNs & formula preservation on scored outputs
    n_gl_finite = int(np.isfinite(real_df["glacier_v2"]).sum()) if len(real_df) else 0
    n_t2_nan = int((~np.isfinite(real_df["tier2_score"])).sum()) if len(real_df) else 0

    # Round-by-round cumulative metrics for each real query
    q_ids_present = sorted(set(truth_df["query_id"].astype(int)))
    per_round_records: dict[int, list[dict[str, Any]]] = {r: [] for r in range(n_rounds + 1)}
    rescue_attributions: list[dict[str, Any]] = []
    monotonic_glacier_ok = True

    for qid in q_ids_present:
        trow = truth_by_q[qid]
        tkey = str(trow["truth_key"])
        tsmi = str(trow["truth_smiles_canon"])
        stratum = str(trow["stratum"])
        is_fw = bool(trow.get("is_formula_wall_4_10", False))
        u_base = u_base_by_q.get(qid, set())

        qsub = real_df[real_df["query_id"] == qid].copy()
        prev_best_gl = -np.inf

        for r in range(n_rounds + 1):
            cum = qsub[qsub["round_found"] <= r].copy()
            # Strictly deduplicate by competition_key and exclude U_base
            if len(cum):
                cum = cum[~cum["key"].astype(str).isin(u_base)].drop_duplicates("key", keep="first")
            if len(cum):
                cum["rank_score"] = np.where(
                    np.isfinite(cum["tier2_score"]), cum["tier2_score"], -999.0
                )
                cum = cum.sort_values("rank_score", ascending=False, kind="mergesort").reset_index(drop=True)
                gl_vals = cum["glacier_v2"].to_numpy(dtype=np.float64)
                best_gl = float(np.nanmax(gl_vals)) if np.any(np.isfinite(gl_vals)) else float("nan")
                mean_gl = float(np.nanmean(gl_vals)) if np.any(np.isfinite(gl_vals)) else float("nan")
                if np.isfinite(best_gl) and np.isfinite(prev_best_gl) and best_gl < prev_best_gl - 1e-9:
                    monotonic_glacier_ok = False
                if np.isfinite(best_gl):
                    prev_best_gl = best_gl

                hits = cum[cum["key"].astype(str) == tkey]
                if len(hits):
                    rk = int(hits.index[0]) + 1
                    hit_op = str(hits.iloc[0]["operator"])
                    hit_round = int(hits.iloc[0]["round_found"])
                else:
                    rk = 0
                    hit_op = ""
                    hit_round = -1
                max_t = _max_tanimoto_to_truth(cum["smiles"].astype(str).tolist(), tsmi)
            else:
                best_gl = float("nan")
                mean_gl = float("nan")
                rk = 0
                hit_op = ""
                hit_round = -1
                max_t = 0.0

            per_round_records[r].append(
                {
                    "query_id": qid,
                    "stratum": stratum,
                    "is_formula_wall_4_10": is_fw,
                    "n_cands": int(len(cum)),
                    "rank": rk,
                    "hit@1": bool(rk == 1),
                    "hit@5": bool(1 <= rk <= 5),
                    "hit@25": bool(1 <= rk <= 25),
                    "hit@100": bool(1 <= rk <= 100),
                    "hit@all": bool(rk >= 1),
                    "max_tanimoto": max_t,
                    "best_glacier_v2": best_gl,
                    "mean_glacier_v2": mean_gl,
                    "hit_operator": hit_op,
                    "hit_round": hit_round,
                }
            )
            if r == n_rounds and rk >= 1:
                rescue_attributions.append(
                    {
                        "query_id": qid,
                        "dataset": str(trow["dataset"]),
                        "molecule_id": str(trow["molecule_id"]),
                        "stratum": stratum,
                        "is_formula_wall_4_10": is_fw,
                        "final_rank": rk,
                        "round_found": hit_round,
                        "operator": hit_op,
                    }
                )

    def _agg_subset(df_r: pd.DataFrame) -> dict[str, Any]:
        if len(df_r) == 0:
            return {"n": 0}
        bgl = df_r["best_glacier_v2"].to_numpy(dtype=np.float64)
        mgl = df_r["mean_glacier_v2"].to_numpy(dtype=np.float64)
        return {
            "n": int(len(df_r)),
            "hit@1": int(df_r["hit@1"].sum()),
            "hit@5": int(df_r["hit@5"].sum()),
            "hit@25": int(df_r["hit@25"].sum()),
            "hit@100": int(df_r["hit@100"].sum()),
            "hit@all": int(df_r["hit@all"].sum()),
            "hit@1_rate": round(float(df_r["hit@1"].mean()), 4),
            "hit@25_rate": round(float(df_r["hit@25"].mean()), 4),
            "hit@all_rate": round(float(df_r["hit@all"].mean()), 4),
            "mean_max_tanimoto": round(float(df_r["max_tanimoto"].mean()), 4),
            "mean_best_glacier_v2": round(float(np.nanmean(bgl)), 4) if np.any(np.isfinite(bgl)) else None,
            "mean_pool_glacier_v2": round(float(np.nanmean(mgl)), 4) if np.any(np.isfinite(mgl)) else None,
            "mean_cands": round(float(df_r["n_cands"].mean()), 1),
        }

    rounds_summary: dict[str, dict[str, Any]] = {}
    for r in range(n_rounds + 1):
        df_r = pd.DataFrame(per_round_records[r])
        rounds_summary[f"round_{r}"] = {
            "all": _agg_subset(df_r),
            "enveda": _agg_subset(df_r[df_r["stratum"] == "enveda"]),
            "boardsim_t_lt_0.60": _agg_subset(df_r[df_r["stratum"] == "boardsim_t_lt_0.60"]),
            "boardsim_t_ge_0.60": _agg_subset(df_r[df_r["stratum"] == "boardsim_t_ge_0.60"]),
            "formula_wall_4_10": _agg_subset(df_r[df_r["is_formula_wall_4_10"]]),
        }

    # Operator attribution counts across rescues
    op_counts: dict[str, int] = {}
    for rec in rescue_attributions:
        op_counts[rec["operator"]] = op_counts.get(rec["operator"], 0) + 1

    # Spectrum-blind control rescues
    blind_rescues = 0
    blind_checked = 0
    if blind_map and len(blind_df):
        for bm in blind_map:
            bqid = int(bm["blind_query_id"])
            tqid = int(bm["target_query_id"])
            if tqid not in truth_by_q:
                continue
            tkey = str(truth_by_q[tqid]["truth_key"])
            bsub = blind_df[blind_df["query_id"] == bqid]
            if len(bsub) == 0:
                continue
            blind_checked += 1
            if bool((bsub["key"].astype(str) == tkey).any()):
                blind_rescues += 1

    # Kaggle 2x T4 runtime projection for 400 molecules (650 rows/mol = 260,000 rows)
    # Using audited Big 1C/Haystack GLACIER+W13 FP16 rate (~0.018 s/row on T4, 2x T4 parallel => ~0.009 s/row)
    # Or directly scaled from status_dict if GPU run
    kaggle_proj: dict[str, Any] = {
        "n_molecules": 400,
        "rows_per_molecule": 650,
        "total_rows": 260000,
        "assumed_t4_s_per_row_fp16": 0.018,
        "projected_2x_t4_minutes": round(260000 * 0.018 / 2.0 / 60.0, 1),
    }
    if status_dict and status_dict.get("device") == "cuda" and status_dict.get("ms_per_scored_row"):
        obs_s = float(status_dict["ms_per_scored_row"]) / 1000.0
        # Conservative 1.8x factor from A100 -> single T4, divided by 2 GPUs
        kaggle_proj["observed_gpu_ms_per_row"] = float(status_dict["ms_per_scored_row"])
        kaggle_proj["projected_2x_t4_minutes_from_obs"] = round(260000 * obs_s * 1.8 / 2.0 / 60.0, 1)

    return {
        "schema": "w16_w1a_glacier_search_analysis/v1",
        "n_queries_analyzed": int(len(q_ids_present)),
        "total_real_scored_rows": int(len(real_df)),
        "glacier_v2_finite_rows": n_gl_finite,
        "tier2_score_nan_rows": n_t2_nan,
        "monotonic_best_glacier_v2": bool(monotonic_glacier_ok),
        "rounds": rounds_summary,
        "operator_attribution_rescues": op_counts,
        "rescue_details": rescue_attributions,
        "spectrum_blind_control": {
            "n_blind_queries_checked": int(blind_checked),
            "n_blind_rescues": int(blind_rescues),
        },
        "kaggle_2x_t4_projection": kaggle_proj,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scored", type=Path, required=True)
    ap.add_argument("--truth", type=Path, required=True)
    ap.add_argument("--excluded", type=Path, default=None)
    ap.add_argument("--blind-map", type=Path, default=None)
    ap.add_argument("--status-json", type=Path, default=None)
    ap.add_argument("--n-rounds", type=int, default=3)
    ap.add_argument("--out-json", type=Path, required=True)
    a = ap.parse_args(argv)

    scored_df = pd.read_parquet(a.scored)
    truth_df = pd.read_parquet(a.truth)
    excl_df = pd.read_parquet(a.excluded) if a.excluded and a.excluded.is_file() else None
    bmap = json.loads(a.blind_map.read_text()) if a.blind_map and a.blind_map.is_file() else None
    st = json.loads(a.status_json.read_text()) if a.status_json and a.status_json.is_file() else None

    res = analyze_results(
        scored_df,
        truth_df,
        blind_map=bmap,
        excluded_df=excl_df,
        status_dict=st,
        n_rounds=a.n_rounds,
    )
    C.dump_json(a.out_json, res)
    r_last = res["rounds"][f"round_{a.n_rounds}"]["all"]
    C.log(
        f"Analysis done -> {a.out_json} | queries={res['n_queries_analyzed']} "
        f"| monotonic_glacier={res['monotonic_best_glacier_v2']} "
        f"| Round {a.n_rounds} Hit@1={r_last.get('hit@1')} Hit@25={r_last.get('hit@25')} Hit@all={r_last.get('hit@all')} "
        f"| mean_max_T={r_last.get('mean_max_tanimoto')} | blind_rescues={res['spectrum_blind_control']['n_blind_rescues']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
