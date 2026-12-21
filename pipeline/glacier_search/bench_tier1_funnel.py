"""Deliverable 1 (0.0 CU): Benchmark Tier-1 Fast Funnel (`ens4 + W13-C1 h1_bce`) on `haystack-recog`
and verify standalone `FastW13H1Scorer` (< 1e-5 bit parity + CPU ms/cand timing).

Usage:
    nice -n 10 .venv/bin/python -I pipeline/glacier_search/bench_tier1_funnel.py
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time
from typing import Any

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from pipeline.glacier_search import common as C  # noqa: E402
from pipeline.glacier_search.fast_h1 import FastW13H1Scorer, batch_fp5286_float32  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402

CUTOFFS = (50, 100, 200, 250, 500, 1000)
STRATA_ORDER = ("all", "A_t_lt_0.45", "B_0.45_0.60", "C_0.60_0.72", "D_enveda")


def _rank_of_truth(scores: np.ndarray, is_truth: np.ndarray) -> tuple[int, float]:
    """Return `(1-based rank of truth, AUROC)` with pessimistic tie handling for truth."""
    t_idx = int(np.flatnonzero(is_truth)[0])
    t_score = float(scores[t_idx])
    d_scores = scores[~is_truth]
    if not np.isfinite(t_score):
        return len(scores), 0.5
    fin_d = np.isfinite(d_scores)
    greater = int(np.sum(fin_d & (d_scores > t_score)))
    equal = int(np.sum(fin_d & (d_scores == t_score)))
    # Pessimistic rank on exact ties (matches analyze_haystack.py)
    rank = 1 + greater + equal
    n_d = len(d_scores)
    if n_d == 0:
        return rank, 1.0
    wins = float(np.sum(~fin_d | (d_scores < t_score))) + 0.5 * float(equal)
    return rank, wins / float(n_d)


def evaluate_tier1_funnel(
    scored_df: pd.DataFrame,
    *,
    cutoffs: tuple[int, ...] = CUTOFFS,
) -> dict[str, Any]:
    """Evaluate Tier-1 pre-filters (`ens4`, `w13c1_h1_bce`, `tier1_50_50`) feeding into
    `glacier_v2`, `glacier_w13` (`0.75*z(glacier_v2)+0.25*z(w13c1_h2)`), and `verifier` (`0.494`)."""
    # Realistic haystack rows (truth + non-adversarial decoys), matching `w16-haystack-recog`
    df = scored_df[~scored_df["is_adversarial_regio"].astype(bool)].copy()

    # Keep queries that have truth AND >= 1 realistic decoy
    q_groups: list[tuple[int, str, pd.DataFrame]] = []
    for qid, g in df.groupby("query_id", sort=True):
        is_t = g["is_truth"].astype(bool).to_numpy()
        if int(is_t.sum()) != 1 or len(g) < 2:
            continue
        g = g.reset_index(drop=True)
        stratum = str(g["stratum"].iloc[0])
        # Compute per-query z-scores for Tier-1 blend and Tier-2 GLACIER+W13 blend
        z_ens4 = C.zscore_1d(g["ens4"].to_numpy(dtype=np.float64))
        z_h1 = C.zscore_1d(g["w13c1_h1_bce"].to_numpy(dtype=np.float64))
        z_gl = C.zscore_1d(g["glacier_v2"].to_numpy(dtype=np.float64))
        z_h2 = C.zscore_1d(g["w13c1_h2"].to_numpy(dtype=np.float64))
        g["tier1_50_50"] = 0.5 * z_ens4 + 0.5 * z_h1
        g["tier1_85_15"] = 0.85 * z_ens4 + 0.15 * z_h1
        g["glacier_w13"] = 0.75 * z_gl + 0.25 * z_h2
        q_groups.append((int(qid), stratum, g))

    tier1_cols = ("ens4", "w13c1_h1_bce", "tier1_50_50", "tier1_85_15")
    tier1_all_modes = tier1_cols + ("tier1_union_75_25",)
    tier2_cols = ("glacier_v2", "glacier_w13", "verifier")

    # Standalone Tier-1 metrics at K=1000
    standalone: dict[str, dict[str, Any]] = {}
    for t1 in tier1_cols:
        rows = []
        for qid, stratum, g in q_groups:
            rk, auc = _rank_of_truth(g[t1].to_numpy(dtype=np.float64), g["is_truth"].astype(bool).to_numpy())
            rows.append({"query_id": qid, "stratum": stratum, "rank": rk, "auroc": auc})
        rdf = pd.DataFrame(rows)
        st_out: dict[str, Any] = {}
        for st in STRATA_ORDER:
            sub = rdf if st == "all" else rdf[rdf["stratum"] == st]
            if len(sub) == 0:
                continue
            rks = sub["rank"].to_numpy(dtype=np.float64)
            st_out[st] = {
                "n": int(len(sub)),
                "hit@1": round(float(np.mean(rks <= 1)), 4),
                "hit@5": round(float(np.mean(rks <= 5)), 4),
                "hit@25": round(float(np.mean(rks <= 25)), 4),
                "hit@50": round(float(np.mean(rks <= 50)), 4),
                "hit@100": round(float(np.mean(rks <= 100)), 4),
                "hit@200": round(float(np.mean(rks <= 200)), 4),
                "hit@250": round(float(np.mean(rks <= 250)), 4),
                "hit@500": round(float(np.mean(rks <= 500)), 4),
                "mrr": round(float(np.mean(1.0 / rks)), 4),
                "auroc": round(float(np.mean(sub["auroc"])), 4),
                "median_rank": round(float(np.median(rks)), 1),
            }
        standalone[t1] = st_out

    # Two-stage funnel: Tier-1 Top-K -> Tier-2 reranker
    funnels: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for t1 in tier1_all_modes:
        funnels[t1] = {}
        for t2 in tier2_cols:
            funnels[t1][t2] = {}
            for k in cutoffs:
                rows = []
                for qid, stratum, g in q_groups:
                    s2 = g[t2].to_numpy(dtype=np.float64)
                    is_t = g["is_truth"].astype(bool).to_numpy()
                    k_eff = min(int(k), len(g))
                    if t1 == "tier1_union_75_25":
                        s_e = g["ens4"].to_numpy(dtype=np.float64)
                        s_h = g["w13c1_h1_bce"].to_numpy(dtype=np.float64)
                        o_e = np.argsort(-np.where(np.isfinite(s_e), s_e, -np.inf), kind="mergesort")
                        o_h = np.argsort(-np.where(np.isfinite(s_h), s_h, -np.inf), kind="mergesort")
                        k_e = int(round(0.75 * k_eff))
                        keep_list = [int(i) for i in o_e[:k_e]]
                        kset = set(keep_list)
                        for idx in o_h:
                            if len(keep_list) >= k_eff:
                                break
                            ii = int(idx)
                            if ii not in kset:
                                keep_list.append(ii)
                                kset.add(ii)
                        keep = np.asarray(keep_list, dtype=np.int64)
                    else:
                        s1 = g[t1].to_numpy(dtype=np.float64)
                        order = np.argsort(-np.where(np.isfinite(s1), s1, -np.inf), kind="mergesort")
                        keep = order[:k_eff]
                    kept_t = is_t[keep]
                    survived = bool(np.any(kept_t))
                    if survived:
                        rk2, _ = _rank_of_truth(s2[keep], kept_t)
                        rr = 1.0 / float(rk2)
                    else:
                        rk2 = len(g) + 1
                        rr = 0.0
                    rows.append(
                        {
                            "query_id": qid,
                            "stratum": stratum,
                            "survived": survived,
                            "rank": rk2,
                            "rr": rr,
                        }
                    )
                rdf = pd.DataFrame(rows)
                st_out = {}
                for st in STRATA_ORDER:
                    sub = rdf if st == "all" else rdf[rdf["stratum"] == st]
                    if len(sub) == 0:
                        continue
                    rks = sub["rank"].to_numpy(dtype=np.float64)
                    surv = float(np.mean(sub["survived"]))
                    st_out[st] = {
                        "n": int(len(sub)),
                        "survival": round(surv, 4),
                        "kill_rate": round(1.0 - surv, 4),
                        "hit@1": round(float(np.mean(rks <= 1)), 4),
                        "hit@5": round(float(np.mean(rks <= 5)), 4),
                        "hit@25": round(float(np.mean(rks <= 25)), 4),
                        "mrr": round(float(np.mean(sub["rr"])), 4),
                    }
                funnels[t1][t2][str(k)] = st_out

    return {
        "n_queries": int(len(q_groups)),
        "n_rows_realistic": int(len(df)),
        "standalone_tier1": standalone,
        "two_stage_funnels": funnels,
    }


def verify_fast_h1_parity_and_speed(
    scored_df: pd.DataFrame,
    *,
    n_parity_queries: int = 3,
    n_speed_smiles: int = 10000,
    threads: int = C.MAX_CPU_WORKERS,
) -> dict[str, Any]:
    """Verify `< 1e-5` parity of standalone `FastW13H1Scorer` vs full `SubformulaRankerScorer`
    AND measure `fast_chem.batch_fp5286` + 1 matmul CPU speed (`ms/cand`)."""
    from pipeline.c3_placer.gpu_score import load_query_spectra
    from pipeline.evaluation import catalog
    import pipeline.fast_chem as fc
    from pipeline.subformula_ranker.scorer import SubformulaRankerScorer

    threads = max(1, min(int(threads), C.MAX_CPU_WORKERS))
    torch.set_num_threads(threads)
    ckpt = INPUTS / C.W13C1_CKPT_REL
    full_scorer = SubformulaRankerScorer(ckpt, device="cpu", use_amp=False, spec_batch_size=16)
    fast_h1 = FastW13H1Scorer(scorer=full_scorer, n_threads=threads)

    # Pick deterministic subset of queries (including Enveda if present)
    q_meta = (
        scored_df[["query_id", "dataset", "molecule_id", "truth_formula"]]
        .drop_duplicates("query_id")
        .sort_values("query_id")
        .reset_index(drop=True)
    )
    pick_q = q_meta.head(n_parity_queries)

    max_abs_vs_full = 0.0
    max_abs_vs_gpu_parquet = 0.0
    n_parity_rows = 0

    for row in pick_q.itertuples(index=False):
        ds = str(row.dataset)
        mid = str(row.molecule_id)
        form = str(row.truth_formula)
        spec16_path = Path(catalog.entry(ds)["dir"]) / "queries" / "up_to_16_spectra.parquet"
        specs_map = load_query_spectra(spec16_path, [mid])
        specs = specs_map.get(mid, [])
        if not specs:
            continue
        sub = scored_df[(scored_df["query_id"] == row.query_id) & (~scored_df["is_adversarial_regio"].astype(bool))]
        # Use 100 rows per query for full SubformulaRankerScorer CPU parity check (fast, ~2s)
        sub_p = sub.head(100).reset_index(drop=True)
        smis = sub_p["smiles"].astype(str).tolist()

        # 1. FastW13H1Scorer
        h1_fast = fast_h1.score_candidates_h1(f"{ds}:{mid}", specs, smis, form, infer_missing_adduct=True)

        # 2. Full SubformulaRankerScorer (per_candidate_formula=True, infer_missing_adduct=True)
        res_full = full_scorer.score_shortlist(
            mol_short=np.zeros(len(smis), dtype=np.int64),
            smiles_short=smis,
            mol_spectra={0: specs},
            n_mol=1,
            mol_formulas={0: form},
            per_candidate_formula=True,
            infer_missing_adduct=True,
        )
        h1_full = np.asarray(res_full["h1_bce"], dtype=np.float64)
        diff_full = np.abs(h1_fast - h1_full)
        max_abs_vs_full = max(max_abs_vs_full, float(np.nanmax(diff_full)))

        # 3. Also compare against the GPU-scored haystack_scored.parquet `w13c1_h1_bce`!
        h1_gpu = sub_p["w13c1_h1_bce"].to_numpy(dtype=np.float64)
        fin = np.isfinite(h1_fast) & np.isfinite(h1_gpu)
        if np.any(fin):
            max_abs_vs_gpu_parquet = max(max_abs_vs_gpu_parquet, float(np.max(np.abs(h1_fast[fin] - h1_gpu[fin]))))
        n_parity_rows += len(smis)

    # Speed benchmark on `n_speed_smiles` unique SMILES from haystack_scored.parquet
    uniq_smis = scored_df["smiles"].astype(str).drop_duplicates().head(n_speed_smiles).tolist()
    n_bench = len(uniq_smis)
    # Warm up
    _ = batch_fp5286_float32(uniq_smis[:64], n_threads=threads)

    t0 = time.perf_counter()
    fp_mat, ok_fp = batch_fp5286_float32(uniq_smis, n_threads=threads)
    t_fp = time.perf_counter() - t0

    # Dummy logits vector of length 5286 (same float64 matmul as production)
    rng = np.random.default_rng(0)
    logits = rng.standard_normal(fp_mat.shape[1]).astype(np.float64)
    fp64 = fp_mat.astype(np.float64)
    t1 = time.perf_counter()
    _ = fp64 @ logits
    t_matmul_f64 = time.perf_counter() - t1

    logits32 = logits.astype(np.float32)
    t2 = time.perf_counter()
    _ = fp_mat @ logits32
    t_matmul_f32 = time.perf_counter() - t2

    return {
        "fast_chem_native": bool(fc.is_available()),
        "threads": int(threads),
        "n_parity_queries": int(n_parity_queries),
        "n_parity_rows": int(n_parity_rows),
        "max_abs_diff_vs_full_scorer": float(max_abs_vs_full),
        "max_abs_diff_vs_gpu_parquet": float(max_abs_vs_gpu_parquet),
        "parity_pass_lt_1e5": bool(max_abs_vs_full < 1e-5),
        "speed_n_smiles": int(n_bench),
        "speed_ok_smiles": int(ok_fp.sum()),
        "fp5286_total_s": round(t_fp, 4),
        "fp5286_ms_per_cand": round(1000.0 * t_fp / max(1, n_bench), 4),
        "matmul_f64_ms_total": round(1000.0 * t_matmul_f64, 3),
        "matmul_f32_ms_total": round(1000.0 * t_matmul_f32, 3),
        "total_h1_ms_per_cand": round(1000.0 * (t_fp + t_matmul_f32) / max(1, n_bench), 4),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scored", type=Path, default=C.HAYSTACK_SCORED)
    ap.add_argument("--out-json", type=Path, default=C.RESULTS / "tier1_funnel_benchmark.json")
    ap.add_argument("--threads", type=int, default=C.MAX_CPU_WORKERS)
    ap.add_argument("--n-parity-queries", type=int, default=3)
    ap.add_argument("--n-speed-smiles", type=int, default=10000)
    a = ap.parse_args(argv)

    t0 = time.time()
    C.log(f"Loading {a.scored} ...")
    df = pd.read_parquet(a.scored)
    C.log(f"Loaded {len(df):,} rows across {df['query_id'].nunique()} queries")

    funnel = evaluate_tier1_funnel(df)
    C.log("Verifying standalone FastW13H1Scorer parity (< 1e-5) and CPU timing ...")
    parity = verify_fast_h1_parity_and_speed(
        df,
        n_parity_queries=a.n_parity_queries,
        n_speed_smiles=a.n_speed_smiles,
        threads=a.threads,
    )
    if not parity["parity_pass_lt_1e5"]:
        raise SystemExit(
            f"FastW13H1Scorer parity FAILED: max_abs_diff={parity['max_abs_diff_vs_full_scorer']:.3e} >= 1e-5"
        )

    out = {
        "schema": "w16_w1a_tier1_funnel_benchmark/v1",
        "cu_spent": 0.0,
        "source_parquet": str(a.scored),
        "funnel": funnel,
        "fast_h1_parity_and_speed": parity,
        "seconds": round(time.time() - t0, 2),
    }
    C.dump_json(a.out_json, out)

    # Print concise summary table
    for t2 in ("glacier_v2", "verifier"):
        C.log(f"=== Tier-1 -> {t2} (all, n={funnel['n_queries']}) ===")
        for t1 in ("ens4", "w13c1_h1_bce", "tier1_50_50", "tier1_85_15", "tier1_union_75_25"):
            parts = []
            for k in ("100", "200", "250"):
                m = funnel["two_stage_funnels"][t1][t2][k]["all"]
                parts.append(f"Top-{k}: surv={m['survival']:.3f} H@1={m['hit@1']:.3f} H@25={m['hit@25']:.3f} MRR={m['mrr']:.4f}")
            C.log(f"  {t1:18s} | " + " | ".join(parts))

    C.log(
        f"FastW13H1Scorer parity PASS: max_abs_vs_full={parity['max_abs_diff_vs_full_scorer']:.3e}, "
        f"max_abs_vs_gpu={parity['max_abs_diff_vs_gpu_parquet']:.3e} | "
        f"fp5286={parity['fp5286_ms_per_cand']:.4f} ms/cand, matmul_f32(10k)={parity['matmul_f32_ms_total']:.2f} ms"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
