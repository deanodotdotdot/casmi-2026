"""Post-scoring analysis for `w16-haystack-10k` (Tables 1, 2, 3, and 4).

Key scientific & audit guarantees:
  - **Exact full-cohort denominator (`Finding #7`):** loads `queries_10k.parquet` as the authoritative
    expected query set (`n = 100`). NEVER silently drops missing queries; records `missing_query_ids`
    and raises unless `--allow-partial` is passed (for 2-query CPU smoke). Reports BOTH `all_100`
    (full cohort where missing/empty counts as miss) and `nonempty_99` (exact-K=10,000 cohort).
  - **True per-K nested prefix scoring (`Finding #8`):** for `K in (50, 100, 200, 500, 1000, 2000, 5000, 10000)`,
    takes a single deterministic nested decoy prefix (`decoy_rank_order` ascending: `base_1k` first for
    `K <= 1000`, then `ext_10k` for `K > 1000`) and **freshly recomputes** `ens4`, `combiner_v2`,
    `W13-C1 (h1_frac=0.25)` variance-locked blend, `F7-AnaCross (w=0.25)` variance-locked blend, and
    `fast_funnel_score` strictly within those `K + 1` molecules (never reusing `K = 10,000` normalizations!).
  - **Full 0.494 + AnaCross blind control (`Finding #6`):** scores all 20 `blind__*` queries through
    `F7-AnaCross` and full frozen `0.494` 4-verifier, reporting real `anacross_pot` and `verifier` AUROC.
  - **Strict local parity double-check (`Finding #3`):** verifies all 6 channels + `anacross` coverage.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Sequence

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.haystack_10k import (  # noqa: E402
    FAST_FUNNEL_WEIGHTS,
    FUNNEL_M_GRID,
    FUNNEL_RECALL_KS,
    K_GRID_10K,
    RESULTS,
    W13C1_H1_FRAC,
    WORK,
)
from pipeline.haystack_10k import remote_10k as R10  # noqa: E402
from pipeline.haystack_recog import analyze_haystack as A1K  # noqa: E402
from pipeline.haystack_recog import common as C  # noqa: E402

SLICES = ("all_100", "nonempty_99", "A_t_lt_0.45", "B_0.45_0.60", "C_0.60_0.72", "D_enveda")
HIT_KS = (1, 5, 25, 100)

KAGGLE_2XT4_RATES = {
    "ens4_mols_per_s": 120_000.0,
    "w13c1_mols_per_s": 12_000.0,
    "flare_mols_per_s": 10_000.0,
    "glacier_mols_per_s": 240.0,
    "anacross_mols_per_s": 1_000.0,
}


def project_kaggle_2xt4_minutes(m_width: int, *, n_mols: int = 400, k_pool: int = 10_000) -> dict[str, Any]:
    """Hypothetical Kaggle 2x T4 wall-time projection (minutes) assuming native C++ `fast_chem`,
    ideal 2x GPU throughput, and zero AnaCross CPU context-building / I/O overhead (NOT a measured T4 bound)."""
    r = KAGGLE_2XT4_RATES
    n_p1 = n_mols * k_pool
    n_p2 = n_mols * int(m_width)
    s_p1 = n_p1 / r["ens4_mols_per_s"] + n_p1 / r["w13c1_mols_per_s"] + n_p1 / r["flare_mols_per_s"]
    s_p2 = n_p2 / r["glacier_mols_per_s"] + n_p2 / r["flare_mols_per_s"] + n_p2 / r["anacross_mols_per_s"]
    return {
        "kind": "hypothetical_native_cpp_2xt4",
        "m_width": int(m_width),
        "phase1_fast_funnel_min": round(s_p1 / 60.0, 1),
        "phase2_4verifier_min": round(s_p2 / 60.0, 1),
        "total_min": round((s_p1 + s_p2) / 60.0, 1),
        "assumptions": (
            "Hypothetical lower-bound estimate assuming native C++ fast_chem is available, "
            "fixed 2x T4 rates (ens4=120k, w13c1=12k, flare=10k, glacier=240, anacross=1k mol/s), "
            "and neglecting AnaCross CPU context-building and I/O overhead; NOT a measured T4 runtime."
        ),
    }


# Measured unresumed full-51-chunk Colab 1x L4 GLACIER v2 throughput:
# 405,555 rows scored across all 51 chunks in 9,279.1s total (43.7 rows/s).
# (In the resumed run, 37/51 chunks = 294,021 rows were cached and only 14/51 GNPS chunks = 111,534 rows
# were newly scored in 2,121.19s = 52.6 rows/s; status.json's glacier.mols_per_s=191.2 divided all
# 405,555 rows by the resumed 2,121.19s and MUST NOT be used for unresumed throughput extrapolation.)
MEASURED_L4_GLACIER_FULL51_RATE = 405_555.0 / 9_279.1
MEASURED_L4_GLACIER_RESUMED14_GNPS_RATE = 111_534.0 / 2_121.19


def project_measured_l4_minutes(
    m_width: int,
    remote_timings: dict[str, Any] | None,
    *,
    n_mols: int = 400,
    k_pool: int = 10_000,
    glacier_mols_per_s: float | None = None,
) -> dict[str, Any] | None:
    """Linear throughput extrapolation from the completed Colab 1x L4 run (Python RDKit 10-core
    spawn fallback; native C++ fast_chem unavailable on Colab Python 3.13 / rdkit 2026.09.3).

    Uses the true unresumed full-51-chunk measured GLACIER rate (43.7 rows/s = 405,555 / 9,279.1s)
    rather than the resumed status.json glacier.mols_per_s (which divided all 405,555 rows by the
    14-chunk resumed wall time 2,121.19s), and also reports the resumed 14-chunk GNPS rate (52.6 rows/s)."""
    if not remote_timings:
        return None
    p1 = remote_timings.get("phase1") or {}
    gl = remote_timings.get("glacier") or {}
    fl1 = remote_timings.get("flare_v1") or {}
    ana = remote_timings.get("anacross") or {}
    p1_s = float(p1.get("phase1_total_s") or 0.0)
    p1_rows = float((p1.get("ens4") or {}).get("rows") or 0.0)
    gl_rate_full = float(glacier_mols_per_s) if glacier_mols_per_s is not None else MEASURED_L4_GLACIER_FULL51_RATE
    gl_rate_gnps14 = MEASURED_L4_GLACIER_RESUMED14_GNPS_RATE
    fl1_rate = float(fl1.get("mols_per_s") or 0.0)
    ana_rate = float(ana.get("mols_per_s") or 0.0)
    if p1_s <= 0 or p1_rows <= 0 or gl_rate_full <= 0 or fl1_rate <= 0 or ana_rate <= 0:
        return None
    n_p1 = float(n_mols * k_pool)
    n_p2 = float(n_mols * int(m_width))
    s_p1 = n_p1 * (p1_s / p1_rows)
    s_p2 = n_p2 / gl_rate_full + n_p2 / fl1_rate + n_p2 / ana_rate
    s_p2_gnps14 = n_p2 / gl_rate_gnps14 + n_p2 / fl1_rate + n_p2 / ana_rate
    tot_min = (s_p1 + s_p2) / 60.0
    tot_min_gnps14 = (s_p1 + s_p2_gnps14) / 60.0
    return {
        "kind": "measured_1xl4_python_fallback_extrapolation",
        "m_width": int(m_width),
        "phase1_fast_funnel_min": round(s_p1 / 60.0, 1),
        "phase2_4verifier_min": round(s_p2 / 60.0, 1),
        "total_1xl4_min": round(tot_min, 1),
        "ideal_2x_scaling_min": round(tot_min / 2.0, 1),
        "phase2_using_resumed14_gnps_rate_min": round(s_p2_gnps14 / 60.0, 1),
        "total_1xl4_using_resumed14_gnps_rate_min": round(tot_min_gnps14, 1),
        "measured_rates_mols_per_s": {
            "phase1_combined": round(p1_rows / p1_s, 1),
            "glacier_v2_full51_unresumed": round(gl_rate_full, 1),
            "glacier_v2_resumed14_gnps_only": round(gl_rate_gnps14, 1),
            "flare_v1": round(fl1_rate, 1),
            "anacross_end_to_end": round(ana_rate, 1),
        },
        "glacier_rate_note": (
            "Primary total uses full 51-chunk unresumed L4 GLACIER throughput (405,555 / 9,279.1s = 43.7 rows/s); "
            "resumed 14-chunk GNPS-only throughput was 111,534 / 2,121.2s = 52.6 rows/s (status.json's "
            f"glacier.mols_per_s={gl.get('mols_per_s')} divided all 405,555 rows by the resumed 14-chunk time and is excluded)."
        ),
        "assumptions": (
            "Linear extrapolation from measured 1x Colab L4 wall-clock throughput with Python RDKit "
            "10-core spawn fallback (fast_chem_native=False), including AnaCross CPU chem + context building; "
            "does not measure T4 hardware directly."
        ),
    }


def _recompute_fast_funnel_on_subset(sub: pd.DataFrame) -> pd.DataFrame:
    """Recompute `w13c1_shipped` and `fast_funnel_score` strictly within each `query_id` of `sub`."""
    out = sub.copy()
    w13_s = np.full(len(out), np.nan, dtype=np.float64)
    ff_s = np.full(len(out), np.nan, dtype=np.float64)
    w_e = FAST_FUNNEL_WEIGHTS["ens4"]
    w_f = FAST_FUNNEL_WEIGHTS["flare_v2"]
    w_w = FAST_FUNNEL_WEIGHTS["w13c1_shipped"]

    ens4 = pd.to_numeric(out["ens4"], errors="coerce").to_numpy(dtype=np.float64)
    fl2 = pd.to_numeric(out["flare_v2"], errors="coerce").to_numpy(dtype=np.float64)
    h2 = pd.to_numeric(out["w13c1_h2"], errors="coerce").to_numpy(dtype=np.float64)
    h1 = pd.to_numeric(out["w13c1_h1_bce"], errors="coerce").to_numpy(dtype=np.float64)

    for idx in out.groupby("query_id", sort=False).indices.values():
        ix = np.asarray(idx, dtype=np.int64)
        z_e = R10._zscore_1d(ens4[ix])
        z_f = R10._zscore_1d(fl2[ix])
        ws = (1.0 - W13C1_H1_FRAC) * R10._zscore_1d(h2[ix]) + W13C1_H1_FRAC * R10._zscore_1d(h1[ix])
        w13_s[ix] = ws
        ff_s[ix] = w_e * z_e + w_f * z_f + w_w * R10._zscore_1d(ws)

    out["w13c1_shipped"] = w13_s
    out["fast_funnel_score"] = ff_s
    return out


def score_subset_fresh(sub: pd.DataFrame, *, weights: dict[str, Any] | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Freshly compute frozen 0.494 4-verifier (`ens4`, `sp`, `sp_w13`, `verifier`) AND `w13c1_shipped` +
    `fast_funnel_score` strictly within the `(K + 1)` molecules of `sub` (Finding #8)."""
    scored, info = A1K.compute_verifier_scores(sub, w=weights)
    scored = _recompute_fast_funnel_on_subset(scored)
    return scored, info


def _summarize_metrics(
    per_q: list[dict[str, Any]],
    metric_keys: Sequence[str],
    *,
    n_boot: int = C.N_BOOT,
    seed: int = C.BOOT_SEED,
) -> dict[str, Any]:
    if not per_q:
        return {"n_queries": 0}
    clusters = np.array([r["cluster_id"] for r in per_q])
    out: dict[str, Any] = {"n_queries": len(per_q)}
    for mk in metric_keys:
        vals = np.array([r[mk] for r in per_q], dtype=np.float64)
        lo, hi = C.cluster_bootstrap_ci(vals, clusters, n_boot=n_boot, seed=seed)
        out[mk] = {"mean": round(float(vals.mean()), 4), "ci95": [round(lo, 4), round(hi, 4)]}
    ranks = np.array([r["rank"] for r in per_q], dtype=np.float64)
    fin = ranks[np.isfinite(ranks)]
    out["median_rank"] = round(float(np.median(fin)), 2) if len(fin) else None
    out["p90_rank"] = round(float(np.percentile(fin, 90)), 2) if len(fin) else None
    return out


def _summarize_paired_diffs(
    per_q_new: list[dict[str, Any]],
    per_q_ref: list[dict[str, Any]],
    metric_keys: Sequence[str],
    *,
    n_boot: int = C.N_BOOT,
    seed: int = C.BOOT_SEED,
) -> dict[str, Any]:
    """Molecule-by-molecule paired difference (`new - ref`) with 95% cluster-bootstrap CI."""
    ref_by_q = {int(r["query_id"]): r for r in per_q_ref}
    paired = [(r, ref_by_q[int(r["query_id"])]) for r in per_q_new if int(r["query_id"]) in ref_by_q]
    if not paired:
        return {"n_paired": 0}
    clusters = np.array([r["cluster_id"] for r, _ in paired])
    out: dict[str, Any] = {"n_paired": len(paired)}
    for mk in metric_keys:
        diffs = np.array([float(a[mk]) - float(b[mk]) for a, b in paired], dtype=np.float64)
        lo, hi = C.cluster_bootstrap_ci(diffs, clusters, n_boot=n_boot, seed=seed)
        out[mk] = {"delta_mean": round(float(diffs.mean()), 6), "ci95": [round(lo, 6), round(hi, 6)]}
    return out


def _slice_records(per_q: list[dict[str, Any]], sname: str) -> list[dict[str, Any]]:
    if sname == "all_100":
        return per_q
    if sname == "nonempty_99":
        return [r for r in per_q if r.get("has_decoys", True)]
    return [r for r in per_q if r["stratum"] == sname and r.get("has_decoys", True)]


def compute_table1_fast_funnel(
    df_p1: pd.DataFrame,
    expected_queries: pd.DataFrame,
    *,
    n_boot: int = C.N_BOOT,
    seed: int = C.BOOT_SEED,
) -> dict[str, Any]:
    """Table 1: Fast Funnel Retention at K = 10,000 over expected cohort (reporting BOTH `all_100`
    where missing/empty counts as miss AND `nonempty_99` exact-K=10,000 cohort)."""
    scorers = ("ens4", "w13c1_shipped", "flare_v2", "fast_funnel_score")
    metric_keys = [f"recall@{k}" for k in FUNNEL_RECALL_KS] + ["mrr", "auroc"]
    out: dict[str, Any] = {"recall_ks": list(FUNNEL_RECALL_KS), "scorers": {}}

    by_q = {int(q): g for q, g in df_p1.groupby("query_id", sort=False)}
    exp_list = expected_queries.sort_values("query_id").to_dict("records")

    for col in scorers:
        per_q: list[dict[str, Any]] = []
        for qm in exp_list:
            qid = int(qm["query_id"])
            g = by_q.get(qid)
            if g is None:
                # Missing query counts as a miss in `all_100` denominator!
                per_q.append(
                    {
                        "query_id": qid,
                        "stratum": str(qm["stratum"]),
                        "cluster_id": str(qm["cluster_id"]),
                        "has_decoys": False,
                        "rank": np.inf,
                        "mrr": 0.0,
                        "auroc": 0.0,
                        **{f"recall@{rk}": 0.0 for rk in FUNNEL_RECALL_KS},
                    }
                )
                continue
            t_rows = g[g["is_truth"].astype(bool)]
            d_rows = g[~g["is_truth"].astype(bool)]
            if len(t_rows) != 1 or len(d_rows) == 0:
                per_q.append(
                    {
                        "query_id": qid,
                        "stratum": str(qm["stratum"]),
                        "cluster_id": str(qm["cluster_id"]),
                        "has_decoys": False,
                        "rank": np.inf,
                        "mrr": 0.0,
                        "auroc": 0.0,
                        **{f"recall@{rk}": 0.0 for rk in FUNNEL_RECALL_KS},
                    }
                )
                continue
            t_row = t_rows.iloc[0]
            t_sc = float(t_row[col]) if pd.notna(t_row[col]) else np.nan
            d_sc = pd.to_numeric(d_rows[col], errors="coerce").to_numpy(dtype=np.float64)
            d_keys = d_rows["key"].astype(str).to_numpy()
            r, a = A1K._rank_and_auroc(t_sc, str(t_row["key"]), d_sc, d_keys)
            per_q.append(
                {
                    "query_id": qid,
                    "stratum": str(qm["stratum"]),
                    "cluster_id": str(qm["cluster_id"]),
                    "has_decoys": True,
                    "rank": r,
                    "mrr": 1.0 / r,
                    "auroc": a,
                    **{f"recall@{rk}": float(r <= rk) for rk in FUNNEL_RECALL_KS},
                }
            )

        out["scorers"][col] = {
            sname: _summarize_metrics(_slice_records(per_q, sname), metric_keys, n_boot=n_boot, seed=seed)
            for sname in SLICES
        }
    return out


def compute_table2_unfiltered_calib(
    df_p2_raw: pd.DataFrame,
    *,
    k_grid: Sequence[int] = K_GRID_10K,
    n_boot: int = C.N_BOOT,
    seed: int = C.BOOT_SEED,
    weights: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Table 2: True per-K nested prefix K-Curve on the 25-query unfiltered calibration slice (Finding #8).

    For each K in `k_grid`:
      1. Selects the exact deterministic nested prefix: truth + first `min(K, n_decoys)` decoys
         ordered by ascending `decoy_rank_order` (`base_1k` first for K <= 1000, then `ext_10k`).
      2. **Freshly recomputes** frozen 0.494 4-verifier (`ens4`, `combiner_v2`, `W13-C1 h1_frac=0.25`,
         `F7-AnaCross w=0.25`, `stdR == 1.0`) and `fast_funnel_score` strictly on that exact `(K+1)` subset!
    Also compares two-stage fast-funnel (`Top M -> freshly recomputed 0.494 verifier`) vs unfiltered `K=10,000`.
    """
    calib_raw = df_p2_raw[df_p2_raw["full_10k_eval"].astype(bool)].copy()
    metric_keys = [f"hit@{hk}" for hk in HIT_KS] + ["mrr", "auroc"]
    score_cols = ("ens4", "w13c1_shipped", "flare_v2", "fast_funnel_score", "glacier_v2", "anacross_pot", "sp", "sp_w13", "verifier")
    out: dict[str, Any] = {
        "n_calib_queries": int(calib_raw["query_id"].nunique()),
        "k_grid": list(k_grid),
        "per_k_recomputed": True,
        "anacross_note": (
            "Offline replay: F7-AnaCross cross-candidate potentials were computed once over the K=10,000 pool "
            "(not re-inferred per subset); all z-score and variance-locked fusion (ens4, combiner_v2, W13-C1, "
            "AnaCross blend) is recomputed freshly on each exact K-subset and Top-M subset."
        ),
        "scorers": {c: {} for c in score_cols},
        "funnel_vs_unfiltered_on_calib": {},
        "paired_vs_unfiltered_on_calib": {},
    }
    if len(calib_raw) == 0:
        return out

    # Pre-sort each query's decoys by deterministic `decoy_rank_order`
    q_parts: list[tuple[int, pd.DataFrame, pd.DataFrame]] = []
    for qid, g in calib_raw.groupby("query_id", sort=True):
        t_rows = g[g["is_truth"].astype(bool)]
        d_rows = g[~g["is_truth"].astype(bool)].sort_values("decoy_rank_order").reset_index(drop=True)
        if len(t_rows) == 1 and len(d_rows) > 0:
            q_parts.append((int(qid), t_rows, d_rows))

    for K in k_grid:
        k_frames = [pd.concat([t_r, d_r.head(int(K))], ignore_index=True) for _, t_r, d_r in q_parts]
        sub_k = pd.concat(k_frames, ignore_index=True)
        scored_k, _ = score_subset_fresh(sub_k, weights=weights)

        for col in score_cols:
            if col not in scored_k.columns:
                continue
            per_q_k: list[dict[str, Any]] = []
            for qid, g in scored_k.groupby("query_id", sort=True):
                t_row = g[g["is_truth"].astype(bool)].iloc[0]
                d_rows = g[~g["is_truth"].astype(bool)]
                r, a = A1K._rank_and_auroc(
                    float(t_row[col]) if pd.notna(t_row[col]) else np.nan,
                    str(t_row["key"]),
                    pd.to_numeric(d_rows[col], errors="coerce").to_numpy(dtype=np.float64),
                    d_rows["key"].astype(str).to_numpy(),
                )
                per_q_k.append(
                    {
                        "query_id": int(qid),
                        "stratum": str(t_row["stratum"]),
                        "cluster_id": str(t_row["cluster_id"]),
                        "rank": r,
                        "mrr": 1.0 / r,
                        "auroc": a,
                        **{f"hit@{hk}": float(r <= hk) for hk in HIT_KS},
                    }
                )
            out["scorers"][col][str(K)] = _summarize_metrics(per_q_k, metric_keys, n_boot=n_boot, seed=seed)

    # Two-stage fast-funnel offline replay (`Top M -> freshly recomputed 0.494 fusion retaining K=10k AnaCross potentials`)
    full_scored, _ = score_subset_fresh(calib_raw, weights=weights)
    unfiltered_per_q: list[dict[str, Any]] = []
    for qid, g in full_scored.groupby("query_id", sort=True):
        t_rows = g[g["is_truth"].astype(bool)]
        d_rows = g[~g["is_truth"].astype(bool)]
        if len(t_rows) != 1 or len(d_rows) == 0:
            continue
        t_row = t_rows.iloc[0]
        r, a = A1K._rank_and_auroc(
            float(t_row["verifier"]) if pd.notna(t_row["verifier"]) else np.nan,
            str(t_row["key"]),
            pd.to_numeric(d_rows["verifier"], errors="coerce").to_numpy(dtype=np.float64),
            d_rows["key"].astype(str).to_numpy(),
        )
        unfiltered_per_q.append(
            {
                "query_id": int(qid),
                "stratum": str(t_row["stratum"]),
                "cluster_id": str(t_row["cluster_id"]),
                "rank": r,
                "mrr": 1.0 / r,
                "auroc": a,
                **{f"hit@{hk}": float(r <= hk) for hk in HIT_KS},
            }
        )
    for M in FUNNEL_M_GRID:
        # Select Top-M by `fast_funnel_score` (computed at K=10,000) per query, then freshly recompute verifier on Top-M!
        surv_frames = []
        retained_by_q: dict[int, tuple[bool, str, str]] = {}
        for qid, g in full_scored.groupby("query_id", sort=True):
            t_rows = g[g["is_truth"].astype(bool)]
            if len(t_rows) != 1:
                continue
            t_row = t_rows.iloc[0]
            ff = pd.to_numeric(g["fast_funnel_score"], errors="coerce").to_numpy(dtype=np.float64)
            ff_safe = np.where(np.isfinite(ff), ff, -np.inf)
            ord_m = np.lexsort((g["key"].astype(str).to_numpy(), -ff_safe))[: min(int(M), len(g))]
            top_g = g.iloc[ord_m].copy()
            ret = bool(top_g["is_truth"].astype(bool).any())
            retained_by_q[int(qid)] = (ret, str(t_row["stratum"]), str(t_row["cluster_id"]))
            if ret:
                surv_frames.append(top_g)

        ver_m = score_subset_fresh(pd.concat(surv_frames, ignore_index=True), weights=weights)[0] if surv_frames else pd.DataFrame()
        ver_by_q = {int(q): g for q, g in ver_m.groupby("query_id", sort=False)} if len(ver_m) else {}
        per_q_m: list[dict[str, Any]] = []
        for qid in sorted(retained_by_q):
            ret, st_s, cl_s = retained_by_q[qid]
            if not ret or qid not in ver_by_q:
                per_q_m.append(
                    {
                        "query_id": qid,
                        "stratum": st_s,
                        "cluster_id": cl_s,
                        "retained": 0.0,
                        "rank": np.inf,
                        "mrr": 0.0,
                        "auroc": 0.0,
                        **{f"hit@{hk}": 0.0 for hk in HIT_KS},
                    }
                )
            else:
                g = ver_by_q[qid]
                t_row = g[g["is_truth"].astype(bool)].iloc[0]
                d_rows = g[~g["is_truth"].astype(bool)]
                r, a = A1K._rank_and_auroc(
                    float(t_row["verifier"]) if pd.notna(t_row["verifier"]) else np.nan,
                    str(t_row["key"]),
                    pd.to_numeric(d_rows["verifier"], errors="coerce").to_numpy(dtype=np.float64),
                    d_rows["key"].astype(str).to_numpy(),
                )
                per_q_m.append(
                    {
                        "query_id": qid,
                        "stratum": st_s,
                        "cluster_id": cl_s,
                        "retained": 1.0,
                        "rank": r,
                        "mrr": 1.0 / r,
                        "auroc": a,
                        **{f"hit@{hk}": float(r <= hk) for hk in HIT_KS},
                    }
                )
        out["funnel_vs_unfiltered_on_calib"][str(M)] = _summarize_metrics(
            per_q_m, metric_keys + ["retained"], n_boot=n_boot, seed=seed
        )
        out["paired_vs_unfiltered_on_calib"][str(M)] = _summarize_paired_diffs(
            per_q_m, unfiltered_per_q, [f"hit@{hk}" for hk in HIT_KS] + ["mrr"], n_boot=n_boot, seed=seed
        )

    return out


def _load_saved_k1k_per_query(k1k_scored_path: Path | None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load saved K=1,000 realistic-pool (`~is_adversarial_regio`) per-query verifier metrics."""
    if k1k_scored_path is None or not k1k_scored_path.is_file():
        return [], {}
    df = pd.read_parquet(k1k_scored_path)
    if "is_adversarial_regio" in df.columns:
        df = df[~df["is_adversarial_regio"].astype(bool)].copy()
    per_q: list[dict[str, Any]] = []
    for qid, g in df.groupby("query_id", sort=True):
        t_rows = g[g["is_truth"].astype(bool)]
        d_rows = g[~g["is_truth"].astype(bool)]
        if len(t_rows) != 1 or len(d_rows) == 0:
            continue
        t_row = t_rows.iloc[0]
        r, a = A1K._rank_and_auroc(
            float(t_row["verifier"]) if pd.notna(t_row["verifier"]) else np.nan,
            str(t_row["key"]),
            pd.to_numeric(d_rows["verifier"], errors="coerce").to_numpy(dtype=np.float64),
            d_rows["key"].astype(str).to_numpy(),
        )
        per_q.append(
            {
                "query_id": int(qid),
                "dataset": str(t_row["dataset"]),
                "stratum": str(t_row["stratum"]),
                "cluster_id": str(t_row["cluster_id"]),
                "has_decoys": True,
                "rank": r,
                "mrr": 1.0 / r,
                "auroc": a,
                **{f"hit@{hk}": float(r <= hk) for hk in HIT_KS},
            }
        )
    gnps_all = [r["auroc"] for r in per_q if r["dataset"] == "gnps_timstof_stress"]
    enveda_all = [r["auroc"] for r in per_q if r["dataset"] == "enveda_natural_products"]
    meta = {
        "source_path": str(k1k_scored_path),
        "n_nonempty_queries": len(per_q),
        "gnps_real_verifier_auroc_k1k": round(float(np.mean(gnps_all)), 4) if gnps_all else None,
        "enveda_real_verifier_auroc_k1k": round(float(np.mean(enveda_all)), 4) if enveda_all else None,
        "auroc_by_qid": {int(r["query_id"]): float(r["auroc"]) for r in per_q},
    }
    return per_q, meta


def compute_table3_two_stage_all(
    df_p1: pd.DataFrame,
    df_p2_raw: pd.DataFrame,
    expected_queries: pd.DataFrame,
    *,
    m_grid: Sequence[int] = FUNNEL_M_GRID,
    n_boot: int = C.N_BOOT,
    seed: int = C.BOOT_SEED,
    weights: dict[str, Any] | None = None,
    remote_timings: dict[str, Any] | None = None,
    k1k_per_q: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Table 3: Offline Two-Stage Fast-Funnel Replay (`10,000 -> Top M -> Freshly recomputed 0.494
    fusion retaining larger-pool F7-AnaCross potentials`) over full expected cohort (`all_100` +
    `nonempty_99` + strata), plus measured 1x L4 extrapolation, hypothetical 2x T4 projection,
    and molecule-by-molecule paired differences vs saved K=1,000 per dataset."""
    metric_keys = [f"hit@{hk}" for hk in HIT_KS] + ["mrr", "retained"]
    paired_keys = [f"hit@{hk}" for hk in HIT_KS] + ["mrr"]
    by_q1 = {int(q): g for q, g in df_p1.groupby("query_id", sort=False)}
    by_q2 = {int(q): g for q, g in df_p2_raw.groupby("query_id", sort=False)}
    exp_list = expected_queries.sort_values("query_id").to_dict("records")
    out: dict[str, Any] = {
        "m_grid": list(m_grid),
        "per_m_recomputed": True,
        "offline_replay_note": (
            "Offline replay: Top-M subsets retain the larger-pool F7-AnaCross potentials computed over "
            "the Phase-2 selection (Top-2000 funnel union Top-500 ens4, or full 10,000 on calib_25); "
            "only per-subset z-scoring and variance-locked fusion are recomputed, not fresh subset AnaCross inference."
        ),
        "widths": {},
        "paired_vs_saved_k1k": {},
    }

    for M in m_grid:
        surv_frames = []
        meta_by_q: dict[int, dict[str, Any]] = {}
        for qm in exp_list:
            qid = int(qm["query_id"])
            g1 = by_q1.get(qid)
            if g1 is None:
                meta_by_q[qid] = {"stratum": str(qm["stratum"]), "cluster_id": str(qm["cluster_id"]), "has_decoys": False, "retained": False}
                continue
            t_rows = g1[g1["is_truth"].astype(bool)]
            d_rows = g1[~g1["is_truth"].astype(bool)]
            if len(t_rows) != 1 or len(d_rows) == 0:
                meta_by_q[qid] = {"stratum": str(qm["stratum"]), "cluster_id": str(qm["cluster_id"]), "has_decoys": False, "retained": False}
                continue
            ff = pd.to_numeric(g1["fast_funnel_score"], errors="coerce").to_numpy(dtype=np.float64)
            ff_safe = np.where(np.isfinite(ff), ff, -np.inf)
            ord_m = np.lexsort((g1["key"].astype(str).to_numpy(), -ff_safe))[: min(int(M), len(g1))]
            top_keys = set(g1["key"].iloc[ord_m].astype(str).tolist())
            t_key = str(t_rows.iloc[0]["key"])
            ret = t_key in top_keys
            meta_by_q[qid] = {"stratum": str(qm["stratum"]), "cluster_id": str(qm["cluster_id"]), "has_decoys": True, "retained": ret}
            if ret and qid in by_q2:
                g2 = by_q2[qid]
                sub2 = g2[g2["key"].astype(str).isin(top_keys)].copy()
                if len(sub2) and sub2["is_truth"].astype(bool).any():
                    surv_frames.append(sub2)

        ver_m = score_subset_fresh(pd.concat(surv_frames, ignore_index=True), weights=weights)[0] if surv_frames else pd.DataFrame()
        ver_by_q = {int(q): g for q, g in ver_m.groupby("query_id", sort=False)} if len(ver_m) else {}

        per_q: list[dict[str, Any]] = []
        for qm in exp_list:
            qid = int(qm["query_id"])
            m_info = meta_by_q[qid]
            if not m_info["retained"] or qid not in ver_by_q:
                per_q.append(
                    {
                        "query_id": qid,
                        "dataset": str(qm["dataset"]),
                        "stratum": m_info["stratum"],
                        "cluster_id": m_info["cluster_id"],
                        "has_decoys": m_info["has_decoys"],
                        "retained": 0.0,
                        "rank": np.inf,
                        "mrr": 0.0,
                        **{f"hit@{hk}": 0.0 for hk in HIT_KS},
                    }
                )
            else:
                g = ver_by_q[qid]
                t_row = g[g["is_truth"].astype(bool)].iloc[0]
                d_rows = g[~g["is_truth"].astype(bool)]
                r, _ = A1K._rank_and_auroc(
                    float(t_row["verifier"]) if pd.notna(t_row["verifier"]) else np.nan,
                    str(t_row["key"]),
                    pd.to_numeric(d_rows["verifier"], errors="coerce").to_numpy(dtype=np.float64),
                    d_rows["key"].astype(str).to_numpy(),
                )
                per_q.append(
                    {
                        "query_id": qid,
                        "dataset": str(qm["dataset"]),
                        "stratum": m_info["stratum"],
                        "cluster_id": m_info["cluster_id"],
                        "has_decoys": True,
                        "retained": 1.0,
                        "rank": r,
                        "mrr": 1.0 / r,
                        **{f"hit@{hk}": float(r <= hk) for hk in HIT_KS},
                    }
                )

        width_rec: dict[str, Any] = {
            "hypothetical_native_cpp_2xt4_400mol": project_kaggle_2xt4_minutes(M),
            "slices": {
                sname: _summarize_metrics(_slice_records(per_q, sname), metric_keys, n_boot=n_boot, seed=seed)
                for sname in SLICES
            },
        }
        l4_proj = project_measured_l4_minutes(M, remote_timings)
        if l4_proj is not None:
            width_rec["measured_1xl4_extrapolation_400mol"] = l4_proj
        out["widths"][str(M)] = width_rec

        if k1k_per_q:
            nonempty_10k = [r for r in per_q if r.get("has_decoys", True)]
            out["paired_vs_saved_k1k"][str(M)] = {
                "enveda_natural_products": _summarize_paired_diffs(
                    [r for r in nonempty_10k if r["dataset"] == "enveda_natural_products"],
                    [r for r in k1k_per_q if r["dataset"] == "enveda_natural_products"],
                    paired_keys,
                    n_boot=n_boot,
                    seed=seed,
                ),
                "gnps_timstof_stress": _summarize_paired_diffs(
                    [r for r in nonempty_10k if r["dataset"] == "gnps_timstof_stress"],
                    [r for r in k1k_per_q if r["dataset"] == "gnps_timstof_stress"],
                    paired_keys,
                    n_boot=n_boot,
                    seed=seed,
                ),
                "nonempty_99": _summarize_paired_diffs(
                    nonempty_10k,
                    k1k_per_q,
                    paired_keys,
                    n_boot=n_boot,
                    seed=seed,
                ),
            }
    return out


def compute_table4_blind_control(
    p1: pd.DataFrame,
    gl_df: pd.DataFrame,
    fl1_df: pd.DataFrame,
    ana_df: pd.DataFrame,
    pool: pd.DataFrame,
    blind_map_path: Path,
    *,
    weights: dict[str, Any] | None = None,
    k1k_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Table 4: 20-query GPU Spectrum-Blind Control AUROC across ALL channels including `anacross_pot`
    and full frozen `0.494` 4-verifier (`verifier`) (Finding #6)."""
    if not blind_map_path.is_file():
        return {"n_queries": 0, "channels": {}}
    bmap = json.loads(blind_map_path.read_text())
    if not bmap:
        return {"n_queries": 0, "channels": {}}

    truth_by_q = {
        int(q): str(k)
        for q, k in zip(pool.loc[pool["is_truth"].astype(bool), "query_id"], pool.loc[pool["is_truth"].astype(bool), "key"])
    }
    bmid_to_qid = {str(e["blind_mid"]): int(e["query_id"]) for e in bmap}

    blind_df = p1[p1["molecule_id"].astype(str).str.startswith("blind__")].copy()
    if len(blind_df) == 0:
        return {"n_queries": 0, "channels": {}}

    k4 = ["dataset", "molecule_id", "key", "smiles"]
    if len(gl_df):
        blind_df = blind_df.merge(gl_df[k4 + ["glacier_v2", "iceberg_bf"]].drop_duplicates(k4), on=k4, how="left")
    else:
        blind_df["glacier_v2"] = np.nan
        blind_df["iceberg_bf"] = np.nan
    if len(fl1_df):
        blind_df = blind_df.merge(fl1_df[k4 + ["flare_v1"]].drop_duplicates(k4), on=k4, how="left")
    else:
        blind_df["flare_v1"] = np.nan
    if len(ana_df):
        blind_df = blind_df.merge(
            ana_df[["dataset", "molecule_id", "key", "anacross_pot"]].drop_duplicates(["dataset", "molecule_id", "key"]),
            on=["dataset", "molecule_id", "key"],
            how="left",
        )
    else:
        blind_df["anacross_pot"] = np.nan

    blind_df["query_id"] = blind_df["molecule_id"].astype(str).map(bmid_to_qid)
    blind_df = blind_df[blind_df["query_id"].notna()].copy()
    blind_df["query_id"] = blind_df["query_id"].astype(int)

    # Compute full frozen 0.494 4-verifier scores on the blind queries!
    blind_scored, _ = A1K.compute_verifier_scores(blind_df, w=weights)

    channels = [
        c
        for c in ("ens4", "w13c1_shipped", "flare_v2", "fast_funnel_score", "glacier_v2", "flare_v1", "anacross_pot", "sp_w13", "verifier")
        if c in blind_scored.columns
    ]
    out: dict[str, Any] = {"n_queries": 0, "channels": {}}
    per_ch: dict[str, list[float]] = {c: [] for c in channels}

    for entry in bmap:
        qid = int(entry["query_id"])
        tkey = truth_by_q.get(qid)
        if not tkey:
            continue
        g = blind_scored[blind_scored["query_id"] == qid]
        t_r = g[g["key"].astype(str) == tkey]
        d_r = g[g["key"].astype(str) != tkey]
        if len(t_r) != 1 or len(d_r) == 0:
            continue
        out["n_queries"] += 1
        t_row = t_r.iloc[0]
        d_keys = d_r["key"].astype(str).to_numpy()
        for c in channels:
            t_sc = float(t_row[c]) if pd.notna(t_row[c]) else np.nan
            d_sc = pd.to_numeric(d_r[c], errors="coerce").to_numpy(dtype=np.float64)
            _, a = A1K._rank_and_auroc(t_sc, tkey, d_sc, d_keys)
            per_ch[c].append(a)

    for c, vals in per_ch.items():
        out["channels"][c] = {
            "mean_auroc": round(float(np.mean(vals)), 4) if vals else None,
            "n_queries": len(vals),
        }

    # Qualify blind cohort composition & matched real GNPS AUROC (not a matched calib_25 comparison!)
    blind_qids = [int(e["query_id"]) for e in bmap if int(e["query_id"]) in truth_by_q]
    q_meta = pool.drop_duplicates("query_id").set_index("query_id")
    ds_counts: dict[str, int] = {}
    n_calib_overlap = 0
    for qid in blind_qids:
        if qid in q_meta.index:
            ds_s = str(q_meta.loc[qid, "dataset"])
            ds_counts[ds_s] = ds_counts.get(ds_s, 0) + 1
            if "full_10k_eval" in q_meta.columns and bool(q_meta.loc[qid, "full_10k_eval"]):
                n_calib_overlap += 1
    out["blind_datasets"] = ds_counts
    out["n_overlap_calib25"] = int(n_calib_overlap)
    if k1k_meta and k1k_meta.get("auroc_by_qid"):
        by_q = k1k_meta["auroc_by_qid"]
        matched_20 = [by_q[q] for q in blind_qids if q in by_q]
        out["matched_real_reference"] = {
            "gnps_all_84_k1k_verifier_auroc": k1k_meta.get("gnps_real_verifier_auroc_k1k"),
            "blind_20_exact_qids_k1k_verifier_auroc": round(float(np.mean(matched_20)), 4) if matched_20 else None,
            "n_blind_20_matched": len(matched_20),
        }
    out["cohort_note"] = (
        "All 20 blind-control targets are GNPS timsTOF stress queries (only 1 overlaps the 25-query "
        "calibration slice, which is 15/25 Enveda); compare blind AUROC alongside matched GNPS real AUROC "
        "in addition to calib_25."
    )
    return out


def analyze_run(a: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    run = a.run_dir / "out" if (a.run_dir / "out").is_dir() else a.run_dir
    st = json.loads((run / "status.json").read_text())
    if not st.get("complete"):
        raise SystemExit(f"Remote run did not complete: {st}")
    remote_parity = st.get("parity", {})

    man = pd.read_parquet(a.pack / "manifest.parquet")
    p1 = pd.read_parquet(run / "phase1_fast_funnel.parquet")
    gl_df = pd.read_parquet(run / "glacier.parquet")
    fl1_df = pd.read_parquet(run / "flare_v1.parquet")
    ana_df = pd.read_parquet(run / "anacross.parquet")

    # Local strict 6-channel + complete main & blind anacross parity double-check
    p2_sel_all = pd.read_parquet(run / "phase2_selected.parquet")
    is_cuda = str(st.get("device", "")).startswith("cuda")
    parity = R10.strict_parity_report(man, p1, gl_df, fl1_df, ana_df, expected_anacross=p2_sel_all, is_cuda=is_cuda)
    if not parity["passed"]:
        raise SystemExit(f"Local strict parity verification failed: {json.dumps(parity)}")

    queries_all = pd.read_parquet(a.cohort).sort_values("query_id").reset_index(drop=True)
    pool = pd.read_parquet(a.pool)

    p1_nonpar = p1[(p1["parity_kind"].astype(str) == "") & (~p1["molecule_id"].astype(str).str.startswith("blind__"))]
    returned_mids = set(p1_nonpar["molecule_id"].astype(str).unique().tolist())

    # Full-cohort denominator check (Finding #7): never silently drop missing expected queries!
    if a.allow_partial:
        expected_queries = queries_all[queries_all["molecule_id"].astype(str).isin(returned_mids)].copy()
        missing_qids: list[int] = []
    else:
        expected_queries = queries_all.copy()
        missing_qids = sorted(
            int(q)
            for q, m in zip(expected_queries["query_id"], expected_queries["molecule_id"].astype(str))
            if m not in returned_mids
        )
        if missing_qids:
            raise RuntimeError(f"Expected queries missing from returned Phase-1 parquet (pass --allow-partial for smoke): {missing_qids}")

    exp_qids = set(expected_queries["query_id"].astype(int).tolist())
    pool_exp = pool[pool["query_id"].astype(int).isin(exp_qids)].copy()

    # Join Phase 1 scores onto local pool by (dataset, molecule_id, key, smiles)
    k4 = ["dataset", "molecule_id", "key", "smiles"]
    p1_cols = ["cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B", "ens4", "w13c1_h2", "w13c1_h1_bce", "w13c1_shipped", "flare_v2", "fast_funnel_score"]
    df_p1 = pool_exp.merge(p1_nonpar[k4 + p1_cols].drop_duplicates(k4), on=k4, how="inner")

    # Join Phase 2 raw scores (un-normalized!) onto Phase-2 selected rows
    p2_sel = pd.read_parquet(run / "phase2_selected.parquet")
    p2_sel = p2_sel[(p2_sel["parity_kind"].astype(str) == "") & (~p2_sel["molecule_id"].astype(str).str.startswith("blind__"))]
    df_p2_raw = df_p1.merge(p2_sel[["dataset", "molecule_id", "key"]].drop_duplicates(), on=["dataset", "molecule_id", "key"], how="inner")
    df_p2_raw = df_p2_raw.merge(gl_df[k4 + ["glacier_v2", "iceberg_bf"]].drop_duplicates(k4), on=k4, how="left")
    df_p2_raw = df_p2_raw.merge(fl1_df[k4 + ["flare_v1"]].drop_duplicates(k4), on=k4, how="left")
    if len(ana_df):
        df_p2_raw = df_p2_raw.merge(
            ana_df[["dataset", "molecule_id", "key", "anacross_pot"]].drop_duplicates(["dataset", "molecule_id", "key"]),
            on=["dataset", "molecule_id", "key"],
            how="left",
        )
    else:
        df_p2_raw["anacross_pot"] = np.nan

    k1k_path = a.k1k_scored
    if k1k_path is None:
        for cand in (
            ROOT / "build" / "w16_haystack_recog" / "haystack_scored.parquet",
            ROOT.parent / "mass-spec" / "build" / "w16_haystack_recog" / "haystack_scored.parquet",
        ):
            if cand.is_file():
                k1k_path = cand
                break
    k1k_per_q, k1k_meta = _load_saved_k1k_per_query(k1k_path)

    w_frozen = A1K.profile_weights()
    df_p2_scored, scoring_info = score_subset_fresh(df_p2_raw, weights=w_frozen)

    t1 = compute_table1_fast_funnel(df_p1, expected_queries, n_boot=a.n_boot)
    t2 = compute_table2_unfiltered_calib(df_p2_raw, n_boot=a.n_boot, weights=w_frozen)
    t3 = compute_table3_two_stage_all(
        df_p1,
        df_p2_raw,
        expected_queries,
        n_boot=a.n_boot,
        weights=w_frozen,
        remote_timings=st.get("timings"),
        k1k_per_q=k1k_per_q,
    )
    blind_map_path = a.pack.parent / f"blind_control_map{a.tag}.json"
    t4_blind = compute_table4_blind_control(p1, gl_df, fl1_df, ana_df, pool, blind_map_path, weights=w_frozen, k1k_meta=k1k_meta)

    res = {
        "schema": "w16_haystack_10k_analysis/v2",
        "n_expected_queries": int(len(expected_queries)),
        "missing_query_ids": missing_qids,
        "allow_partial": bool(a.allow_partial),
        "remote_timings": st.get("timings"),
        "remote_seconds": st.get("seconds"),
        "run_fingerprint": st.get("run_fingerprint"),
        "scoring": scoring_info,
        "table1_fast_funnel": t1,
        "table2_unfiltered_calib_25": t2,
        "table3_two_stage_all": t3,
        "table4_parity_and_blind": {
            "parity": parity,
            "remote_status_parity": remote_parity,
            "blind_control": t4_blind,
        },
        "n_p1_rows": int(len(df_p1)),
        "n_p2_rows": int(len(df_p2_raw)),
        "seconds": round(time.time() - t0, 1),
    }

    out_json = a.out_json or (RESULTS / f"haystack_10k_analysis{a.tag}.json")
    C.dump_json(out_json, res)
    if a.save_scored:
        df_p2_scored.to_parquet(WORK / f"haystack_10k_p2_scored{a.tag}.parquet", index=False)
    C.log(f"Saved 10k analysis to {out_json} (exp_q={len(expected_queries)}, P1={len(df_p1):,}, P2={len(df_p2_raw):,}, {res['seconds']}s)")
    return res


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--pack", type=Path, default=WORK / "haystack_10k_gpu_pack")
    ap.add_argument("--cohort", type=Path, default=WORK / "queries_10k.parquet")
    ap.add_argument("--pool", type=Path, default=WORK / "haystack_10k_pool.parquet")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--n-boot", type=int, default=C.N_BOOT)
    ap.add_argument("--allow-partial", action="store_true", help="allow subset of queries (for 2-query CPU smoke)")
    ap.add_argument("--save-scored", action="store_true")
    ap.add_argument("--k1k-scored", type=Path, default=None, help="optional saved K=1,000 haystack_scored.parquet for paired diffs")
    a = ap.parse_args(argv)
    analyze_run(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
