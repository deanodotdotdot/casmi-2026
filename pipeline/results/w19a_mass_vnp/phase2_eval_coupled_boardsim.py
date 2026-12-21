#!/usr/bin/env python3
"""Phase 2 Post-Neural Evaluator: Standalone Class 3A/3B Reranking + Coupled 5-Condition
`boardsim_ac dev_2_3` (`m7_probes` AND `np_matched_m7_probes`) vs `0.501` and `w18e`.

Strict Zero-Leakage & Apples-to-Apples Evaluation Design:
  1. Standalone Phase-2 neural-reranked Class 3A & strict Class 3B MRR@25 / Recall@{1,5,10,25,50}
     across overall `dev_2_3` (`n=1,175`), `enveda_natural_products` (`n=105`),
     `timsbench_plant_standards` (`n=13`), `gnps_timstof_coconut` (`n=519`),
     `gnps_timstof_np_analog` (`n=538`), and COCONUT-only hits (`any_coco & ~any_lib`).
  2. Strict nested 5-fold OOF (`folds 0..4`, `w >= 0`): for each outer held-out fold `f`,
     training-fold virtual scores (`folds != f`) used to choose policy thresholds are produced
     via inner 4-fold OOF fitted strictly on `folds != f` (ZERO fold-`f` information enters
     either Stage-2 weights or policy threshold selection!).
  3. Coupled 5-condition `boardsim_ac dev_2_3` vs BOTH `base_0501` (`w18_0500_lse_fiora_v2`)
     and `base_w18e` (`postBDN_k1_idf_w0.35`), reporting BOTH:
       (a) Canonical `boardsim_ac dev_2_3 m7_probes` (exact non-regression guard on `Class1_twins`,
           `Class2A_coconut`, `Class2B_unannot`, `Enveda`, `TIMS Bench`, `H_top1`, 95% CI).
       (b) `np_matched_m7_probes`: keeps exact canonical `Class1/Class2A/Class2B`, while evaluating
           `Class3A_1hop` (`17.85%`) and `Class3B_cluster` (`11.64%`) on ALL 637 real natural-product
           molecules (`Enveda` n=105, `TIMS Bench` n=13, `gnps_timstof_coconut` n=519) using their
           REAL `boardsim_ac` competing DB shortlists (`0` empty DB lists!), REAL `noref` `lib_max`
           (same `0.80` library gate!), and REAL shipped `0.501` / `base_w18e` (`deep_reach`!)
           baselines — strictly apples-to-apples paired deltas (no `0.0` baseline!).

Zero CASMI, zero `sealed_1_3`, zero `final_slice_t1`, zero `pickle`.
Pass `--dry-run-synthetic` for a 0-CU end-to-end verification before Colab L4 GPU scoring.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.paths import OUT  # noqa: E402
from pipeline.results.w19a_mass_vnp import placement_utils as PU  # noqa: E402

WORK_DIR = OUT / "w19a_mass_vnp"
RES_DIR = Path(__file__).resolve().parent
TOP50_PQ = WORK_DIR / "top50_candidates_dev23.parquet"
NEURAL_PQ = WORK_DIR / "top50_neural_scores_dev23.parquet"
QUERIES_PQ = WORK_DIR / "queries_dev23.parquet"

TAU_MARGIN_GRID: tuple[float, ...] = (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 1e6)
TAU_R1_GRID: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 1e6)
PS_MIN_GRID: tuple[float, ...] = (0.0, 0.15, 0.30, 0.50)
LOWCONF_CAP_GRID: tuple[float, ...] = (-1e6, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0)
NP_COHORTS: tuple[str, ...] = ("enveda_natural_products", "timsbench_plant_standards", "gnps_timstof_coconut")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _canonical_cohort(dataset: str, stratum_source: str) -> str:
    ds = str(dataset)
    src = str(stratum_source)
    if ds == "enveda_natural_products" or src == "enveda_0_4":
        return "enveda_natural_products"
    if ds == "timsbench_plant_standards" or src == "timsbench":
        return "timsbench_plant_standards"
    if src == "gnps_timstof_coconut":
        return "gnps_timstof_coconut"
    if src == "gnps_timstof_np_analog":
        return "gnps_timstof_np_analog"
    return src


# ---------------------------------------------------------------------------
# Strict Nested-OOF Non-Negative Listwise Fitting (Zero Second-Order Fold Leak!)
# ---------------------------------------------------------------------------

def _zscore_within_group(vals: np.ndarray, grp_ids: np.ndarray) -> np.ndarray:
    out = np.zeros(len(vals), dtype=np.float64)
    arr = np.asarray(vals, dtype=np.float64)
    order = np.argsort(grp_ids, kind="mergesort")
    gs = grp_ids[order]
    seg = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1]])
    ends = np.r_[seg[1:], len(order)]
    for a, b in zip(seg.tolist(), ends.tolist()):
        rr = order[a:b]
        v = arr[rr]
        fin = np.isfinite(v)
        if int(fin.sum()) >= 2:
            mu = float(np.mean(v[fin]))
            sd = float(np.std(v[fin]))
            if sd > 1e-12:
                out[rr[fin]] = (v[fin] - mu) / sd
    return out


def _pregroup_queries(
    is_ans: np.ndarray,
    q_ids: np.ndarray,
    folds: np.ndarray,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    order = np.argsort(q_ids, kind="mergesort")
    qs = q_ids[order]
    seg = np.flatnonzero(np.r_[True, qs[1:] != qs[:-1]])
    ends = np.r_[seg[1:], len(order)]
    q_groups: list[tuple[str, np.ndarray, np.ndarray]] = []
    for a, b in zip(seg.tolist(), ends.tolist()):
        rr = order[a:b]
        ans_loc = np.flatnonzero(is_ans[rr])
        if len(ans_loc) > 0 and len(ans_loc) < len(rr):
            q_groups.append((str(folds[rr[0]]), rr, ans_loc))
    return q_groups


def _fit_nonneg_weights_on_groups(
    Xc: np.ndarray,
    tr_grps: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    l2: float = 1e-2,
) -> np.ndarray:
    d = Xc.shape[1]
    if not tr_grps:
        return np.ones(d, dtype=np.float64) / max(1, d)

    def _loss_and_grad(w_vec: np.ndarray) -> tuple[float, np.ndarray]:
        tot_l = 0.0
        grad = np.zeros(d, dtype=np.float64)
        for rr, al in tr_grps:
            s = Xc[rr] @ w_vec
            mx = float(np.max(s))
            ex = np.exp(np.clip(s - mx, -50.0, 0.0))
            p = ex / float(np.sum(ex))
            p_ans = float(np.sum(p[al]))
            tot_l -= math.log(max(p_ans, 1e-12))
            pa_cond = np.zeros(len(rr), dtype=np.float64)
            pa_cond[al] = p[al] / max(p_ans, 1e-12)
            grad += Xc[rr].T @ (p - pa_cond)
        inv_m = 1.0 / len(tr_grps)
        tot_l = tot_l * inv_m + 0.5 * l2 * float(np.sum(w_vec * w_vec))
        grad = grad * inv_m + l2 * w_vec
        return tot_l, grad

    w0 = np.full(d, 0.5, dtype=np.float64)
    res = minimize(
        _loss_and_grad, w0, method="L-BFGS-B", jac=True,
        bounds=[(0.0, 10.0)] * d, options={"maxiter": 100},
    )
    return np.maximum(res.x, 0.0)


def fit_strict_nested_oof_scores(
    X: np.ndarray,
    is_ans: np.ndarray,
    q_ids: np.ndarray,
    folds: np.ndarray,
    *,
    l2: float = 1e-2,
) -> dict[str, Any]:
    """Strict nested 5-fold OOF non-negative (`w >= 0`) scorer.

    Returns:
      - `outer_oof`: `(N,)` scores where row in fold `f_out` uses weights fit strictly on `folds != f_out`.
      - `outer_weights`: `{f_out: [w_0, ...]}` fit strictly on `folds != f_out`.
      - `inner_train_scores`: `{f_out: (N,)}` where EVERY row in `folds != f_out` is scored via inner
        OOF fit strictly on `folds not in {f_out, f_in}` (ZERO fold-`f_out` leakage even at 2nd order!).
    """
    n, d = X.shape
    Xc = np.nan_to_num(X.astype(np.float64), nan=0.0)
    q_groups = _pregroup_queries(is_ans, q_ids, folds)
    uniq_folds = sorted(set(str(f) for f in folds))

    outer_oof = np.zeros(n, dtype=np.float64)
    outer_weights: dict[str, list[float]] = {}
    inner_train_scores: dict[str, np.ndarray] = {}

    for f_out in uniq_folds:
        # 1. Outer weights: strictly `folds != f_out`
        tr_out = [(rr, al) for qf, rr, al in q_groups if qf != f_out]
        w_out = _fit_nonneg_weights_on_groups(Xc, tr_out, l2=l2)
        outer_weights[f_out] = [round(float(x), 5) for x in w_out.tolist()]
        te_mask = folds == f_out
        outer_oof[te_mask] = Xc[te_mask] @ w_out

        # 2. Inner training-fold OOF scores: strictly exclude `f_out` from ALL inner fits!
        inner_arr = np.zeros(n, dtype=np.float64)
        inner_folds = [fi for fi in uniq_folds if fi != f_out]
        if len(inner_folds) >= 2:
            for f_in in inner_folds:
                tr_in = [(rr, al) for qf, rr, al in q_groups if qf != f_out and qf != f_in]
                w_in = _fit_nonneg_weights_on_groups(Xc, tr_in, l2=l2)
                in_mask = folds == f_in
                inner_arr[in_mask] = Xc[in_mask] @ w_in
        else:
            # Degenerate 2-fold unit-test case: use w_out (still 100% blind to f_out!)
            inner_arr[~te_mask] = Xc[~te_mask] @ w_out
        inner_train_scores[f_out] = inner_arr

    return {
        "outer_oof": outer_oof,
        "outer_weights": outer_weights,
        "inner_train_scores": inner_train_scores,
    }


def _fit_nested_gate_combo(
    s_raw: np.ndarray,
    ps_arr: np.ndarray,
    route_arr: np.ndarray,
    is_ans: np.ndarray,
    q_ids: np.ndarray,
    folds: np.ndarray,
    *,
    l2: float = 1e-2,
) -> dict[str, Any]:
    """Strict nested OOF anchored gate score `s_neural_virt + (w1/w0)*ps_modcos + (w2/w0)*route`."""
    n = len(s_raw)
    X_g = np.column_stack([
        np.nan_to_num(s_raw, nan=0.0),
        np.nan_to_num(ps_arr, nan=0.0),
        np.nan_to_num(route_arr, nan=0.0),
    ])
    q_groups = _pregroup_queries(is_ans, q_ids, folds)
    uniq_folds = sorted(set(str(f) for f in folds))

    def _apply_w(mask: np.ndarray, wv: np.ndarray) -> np.ndarray:
        w0 = max(float(wv[0]), 0.25)
        return s_raw[mask] + (float(wv[1]) / w0) * X_g[mask, 1] + (float(wv[2]) / w0) * X_g[mask, 2]

    outer_oof = np.zeros(n, dtype=np.float64)
    inner_train: dict[str, np.ndarray] = {}
    for f_out in uniq_folds:
        tr_out = [(rr, al) for qf, rr, al in q_groups if qf != f_out]
        w_out = _fit_nonneg_weights_on_groups(X_g, tr_out, l2=l2)
        te_m = folds == f_out
        outer_oof[te_m] = _apply_w(te_m, w_out)

        in_arr = np.zeros(n, dtype=np.float64)
        inner_folds = [fi for fi in uniq_folds if fi != f_out]
        if len(inner_folds) >= 2:
            for f_in in inner_folds:
                tr_in = [(rr, al) for qf, rr, al in q_groups if qf != f_out and qf != f_in]
                w_in = _fit_nonneg_weights_on_groups(X_g, tr_in, l2=l2)
                in_m = folds == f_in
                in_arr[in_m] = _apply_w(in_m, w_in)
        else:
            in_arr[~te_m] = _apply_w(~te_m, w_out)
        inner_train[f_out] = in_arr
    return {"outer_oof": outer_oof, "inner_train_scores": inner_train}


def _standalone_metrics(
    df_cond: pd.DataFrame,
    score_col: str,
    queries_df: pd.DataFrame,
) -> dict[str, Any]:
    s_df = df_cond.sort_values(["dataset", "molecule_id", score_col], ascending=[True, True, False], kind="mergesort")
    by_dm: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for (ds, mid), g in s_df.groupby(["dataset", "molecule_id"], sort=False):
        by_dm[(str(ds), str(mid))] = (
            g["is_answer"].to_numpy(dtype=bool),
            g["any_coco"].to_numpy(dtype=bool),
            g["any_lib"].to_numpy(dtype=bool),
        )

    cohorts: dict[str, list[tuple[str, str]]] = {
        "overall_dev_2_3": [],
        "enveda_natural_products": [],
        "timsbench_plant_standards": [],
        "gnps_timstof_coconut": [],
        "gnps_timstof_np_analog": [],
    }
    for r in queries_df.itertuples(index=False):
        dm = (str(r.dataset), str(r.molecule_id))
        cohorts["overall_dev_2_3"].append(dm)
        cname = _canonical_cohort(str(r.dataset), str(r.stratum_source))
        if cname in cohorts:
            cohorts[cname].append(dm)

    out: dict[str, Any] = {}
    for cname, dms in cohorts.items():
        n = len(dms)
        if n == 0:
            continue
        mrrs = np.zeros(n, dtype=np.float64)
        hits = {k: 0 for k in (1, 5, 10, 25, 50)}
        coco_only_r1 = coco_only_r25 = coco_only_r50 = 0
        for i, dm in enumerate(dms):
            tup = by_dm.get(dm)
            if tup is None:
                continue
            ans, ac, al = tup
            pos = np.flatnonzero(ans)
            if len(pos) == 0:
                continue
            best_r = int(pos[0]) + 1
            if best_r <= 25:
                mrrs[i] = 1.0 / float(best_r)
            for k in hits:
                if best_r <= k:
                    hits[k] += 1
            if bool(ac[pos[0]]) and (not bool(al[pos[0]])):
                if best_r == 1:
                    coco_only_r1 += 1
                if best_r <= 25:
                    coco_only_r25 += 1
                if best_r <= 50:
                    coco_only_r50 += 1
        out[cname] = {
            "n": n,
            "mrr_at_25": round(float(mrrs.mean()), 5),
            "recall_at_1": round(hits[1] / n, 5),
            "recall_at_5": round(hits[5] / n, 5),
            "recall_at_10": round(hits[10] / n, 5),
            "recall_at_25": round(hits[25] / n, 5),
            "recall_at_50": round(hits[50] / n, 5),
            "coconut_only_hits_r1": coco_only_r1,
            "coconut_only_hits_r25": coco_only_r25,
            "coconut_only_hits_r50": coco_only_r50,
        }
    return out


# ---------------------------------------------------------------------------
# Synthetic 0-CU Dry-Run Generator
# ---------------------------------------------------------------------------

def _make_synthetic_neural_scores(top50: pd.DataFrame) -> pd.DataFrame:
    uniq = top50.drop_duplicates(subset=["dataset", "molecule_id", "smiles"], keep="first")[
        ["dataset", "molecule_id", "smiles", "comp_key", "formula_key", "raw_ens4", "raw_h1", "ps_modcos", "is_answer"]
    ].reset_index(drop=True)
    rng = np.random.default_rng(20261212)
    ans = uniq["is_answer"].to_numpy(dtype=np.float64)
    r_e4 = np.nan_to_num(uniq["raw_ens4"].to_numpy(dtype=np.float64), nan=0.35)
    n = len(uniq)
    out = uniq[["dataset", "molecule_id", "smiles", "comp_key", "formula_key"]].copy()
    for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B"):
        out[k] = (r_e4 + rng.normal(0.0, 0.015, n)).astype(np.float32)
    out["rk_mean"] = np.mean([out[k].to_numpy() for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")], axis=0).astype(np.float32)
    out["rk_zmean"] = out["rk_mean"]
    out["g2_hybrid"] = np.clip(0.25 + 0.35 * ans + 0.25 * r_e4 + rng.normal(0.0, 0.08, n), 0.0, 1.0).astype(np.float32)
    out["g2_cos"] = out["g2_hybrid"]
    out["g2_ent"] = out["g2_hybrid"]
    out["fiora_hybrid"] = np.clip(0.22 + 0.32 * ans + 0.22 * r_e4 + rng.normal(0.0, 0.09, n), 0.0, 1.0).astype(np.float32)
    out["fiora_entropy"] = out["fiora_hybrid"]
    out["fiora_cosine"] = out["fiora_hybrid"]
    out["fiora_n_spec"] = np.full(n, 3, dtype=np.int32)
    out["g2_fiora_14"] = (0.86 * out["g2_hybrid"] + 0.14 * out["fiora_hybrid"]).astype(np.float32)
    out["flare_v1"] = (0.20 + 0.12 * ans + rng.normal(0.0, 0.04, n)).astype(np.float32)
    out["flare_v2"] = (0.22 + 0.14 * ans + rng.normal(0.0, 0.04, n)).astype(np.float32)
    out["w13_h2"] = (0.15 + 0.10 * ans + rng.normal(0.0, 0.04, n)).astype(np.float32)
    out["w13_h1"] = np.nan_to_num(uniq["raw_h1"].to_numpy(dtype=np.float32), nan=0.0)
    out["anacross_3a"] = (0.5 * ans + rng.normal(0.0, 0.4, n)).astype(np.float32)
    out["anacross_3b"] = (0.25 * ans + rng.normal(0.0, 0.4, n)).astype(np.float32)
    out["comb_v2_fiora"] = (
        4.654318 * (
            0.201548 * out["rk_mean"] / 0.066721
            + 0.374135 * out["g2_fiora_14"] / 0.113369
            + 0.181710 * out["flare_v1"] / 0.045764
            + 0.242607 * out["flare_v2"] / 0.039133
        )
    ).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Real NP Class 3A / 3B Records (Real DB shortlist + Real lib_max + Real deep_reach!)
# ---------------------------------------------------------------------------

def build_real_np_class3_records(
    np_bs: Mapping[str, Any],
    base_name: str,
    key_to_cv2: Mapping[tuple[str, str], Mapping[str, float]],
    db_max_cv2: Mapping[tuple[str, str], float],
) -> dict[str, list[dict[str, Any]]]:
    """Assemble exact real-NP Class 3A (`n=637`) & Class 3B (`n=637`) records from
    `capture_np_class3_baselines`:
      - Real `boardsim_ac` competing DB Top-25 + shortlist + `deep_reach` admissions (`0` empty DB lists!).
      - Real `noref` `lib_max` from `BAC._library_scores_and_cutoff` (same `0.80` library gate!).
      - Real shipped `base_0501` / `base_w18e` baseline MRR (`base_mrr`, never hardcoded `0.0`!).
    """
    obs_list = np_bs["obs"]
    arm_rows = np_bs["arms"][base_name]
    recs: dict[str, list[dict[str, Any]]] = {"np_3a": [], "np_3b": []}
    for om, ar in zip(obs_list, arm_rows):
        ds, mid = str(om["dataset"]), str(om["molecule_id"])
        dm = (ds, mid)
        t25 = list(ar["top25_keys"])
        sl = list(ar["shortlist_keys"])
        assert len(t25) > 0, f"Synthetic empty DB list detected for NP Class 3 {dm} ({om['stratum']})!"
        k2c = key_to_cv2.get(dm, {})
        d1 = float(k2c.get(t25[0], float("nan"))) if len(t25) >= 1 else float("nan")
        d2 = float(k2c.get(t25[1], float("nan"))) if len(t25) >= 2 else float("nan")
        d3 = float(k2c.get(t25[2], float("nan"))) if len(t25) >= 3 else float("nan")
        fin_sl = [float(k2c[k]) for k in sl if k in k2c and math.isfinite(k2c[k])]
        dmax = max(fin_sl) if fin_sl else float(db_max_cv2.get(dm, float("nan")))
        rec = {
            "dataset": ds,
            "molecule_id": mid,
            "cohort": str(om["cohort"]),
            "stratum": str(om["stratum"]),
            "fold": str(om["fold"]),
            "truth_keys": list(om["truth_keys"]),
            "top25_keys": t25,
            "shortlist_keys": sl,
            "lib_max": float(ar["lib_max"]),
            "base_mrr": float(ar["base_mrr"]),
            "db_top1_n": d1,
            "db_top2_n": d2,
            "db_top3_n": d3,
            "db_max_n": dmax,
        }
        key_dst = "np_3a" if str(om["stratum"]) == "Class3A_1hop" else "np_3b"
        recs[key_dst].append(rec)

    assert len(recs["np_3a"]) == 637 and len(recs["np_3b"]) == 637
    assert sum(1 for r in recs["np_3a"] if r["lib_max"] > 0.0) > 0
    assert sum(1 for r in recs["np_3b"] if r["lib_max"] > 0.0) > 0
    return recs


# ---------------------------------------------------------------------------
# Strict Nested-OOF Coupled Policy Evaluation Engine
# ---------------------------------------------------------------------------

def _place_one_obs(
    top25_keys: Sequence[str],
    shortlist_keys: Sequence[str],
    lib_max: float,
    vcands: Sequence[Mapping[str, Any]],
    prm: Mapping[str, Any],
    *,
    dedup_mode: str,
    score_key: str,
    neural_key: str,
    d1: float,
    d2: float,
    d3: float,
    dmax: float,
    lib_gate: float = 0.80,
) -> tuple[list[str], dict[str, Any]]:
    sl_set = set(shortlist_keys) if dedup_mode == "shortlist" else None
    return PU.place_virtual_candidates(
        top25_keys,
        vcands,
        lock_k=int(prm["lock_k"]),
        max_insert=int(prm["max_insert"]),
        lib_max=float(lib_max),
        lib_gate=lib_gate,
        dedup_mode=dedup_mode,
        db_shortlist_keys=sl_set,
        score_key=score_key,
        score_floor=prm.get("score_floor"),
        top_k=25,
        db_top1_neural=d1,
        db_top2_neural=d2,
        db_top3_neural=d3,
        db_max_spectral=dmax,
        neural_key=neural_key,
        rank1_margin=prm.get("rank1_margin"),
        rank1_ps_min=prm.get("rank1_ps_min"),
        rank2_margin=prm.get("rank2_margin"),
        rank3_margin=prm.get("rank3_margin"),
        require_margin_for_insert=bool(prm.get("require_margin_for_insert", False)),
        lowconf_db_cap=prm.get("lowconf_db_cap"),
        lowconf_fill_max=int(prm.get("lowconf_fill_max", 0)),
    )


def _eval_subset_obs(
    obs: Sequence[Mapping[str, Any]],
    arm_rows: Sequence[Mapping[str, Any]],
    db_scores_obs: Sequence[tuple[float, float, float, float]],
    indices: np.ndarray,
    virt_lut: Mapping[tuple[str, str, str], list[dict[str, Any]]],
    prm: Mapping[str, Any],
    *,
    dedup_mode: str,
    score_key: str,
    neural_key: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    n_sub = len(indices)
    mrrs = np.zeros(n_sub, dtype=np.float64)
    r1s = np.zeros(n_sub, dtype=bool)
    n_ins_obs = n_ins_tot = n_r1_ov = n_r2_ov = n_lib_g = 0
    for j, idx in enumerate(indices.tolist()):
        om = obs[idx]
        ar = arm_rows[idx]
        d1, d2, d3, dmax = db_scores_obs[idx]
        vcond = PU.STRATUM_TO_VIRT_COND[str(om["stratum"])]
        vcands = virt_lut.get((vcond, str(om["dataset"]), str(om["molecule_id"])), ())
        fk, info = _place_one_obs(
            ar["top25_keys"], ar["shortlist_keys"], float(ar["lib_max"]), vcands, prm,
            dedup_mode=dedup_mode, score_key=score_key, neural_key=neural_key,
            d1=d1, d2=d2, d3=d3, dmax=dmax,
        )
        tset = set(om["truth_keys"])
        mrrs[j] = PU.mrr_at_k(fk, tset, k=25)
        r1s[j] = bool(fk and fk[0] in tset)
        if info["n_inserted"] > 0:
            n_ins_obs += 1
            n_ins_tot += int(info["n_inserted"])
        if info["rank1_override"]:
            n_r1_ov += 1
        if info["rank2_override"]:
            n_r2_ov += 1
        if info["lib_gated"]:
            n_lib_g += 1
    return mrrs, r1s, {
        "n_obs_inserted": n_ins_obs,
        "n_inserted_total": n_ins_tot,
        "n_rank1_overrides": n_r1_ov,
        "n_rank2_overrides": n_r2_ov,
        "n_lib_gated": n_lib_g,
    }


def _eval_subset_np3(
    np_recs: Sequence[Mapping[str, Any]],
    indices: np.ndarray,
    vcond: str,
    virt_lut: Mapping[tuple[str, str, str], list[dict[str, Any]]],
    prm: Mapping[str, Any],
    *,
    dedup_mode: str,
    score_key: str,
    neural_key: str,
) -> tuple[np.ndarray, dict[str, int]]:
    mrrs = np.zeros(len(indices), dtype=np.float64)
    n_ins = n_r1_ov = n_lib_g = 0
    for j, idx in enumerate(indices.tolist()):
        rec = np_recs[idx]
        vcands = virt_lut.get((vcond, str(rec["dataset"]), str(rec["molecule_id"])), ())
        fk, info = _place_one_obs(
            rec["top25_keys"], rec["shortlist_keys"], float(rec["lib_max"]), vcands, prm,
            dedup_mode=dedup_mode, score_key=score_key, neural_key=neural_key,
            d1=float(rec["db_top1_n"]), d2=float(rec["db_top2_n"]),
            d3=float(rec["db_top3_n"]), dmax=float(rec["db_max_n"]),
        )
        mrrs[j] = PU.mrr_at_k(fk, set(rec["truth_keys"]), k=25)
        if info["n_inserted"] > 0:
            n_ins += 1
        if info["rank1_override"]:
            n_r1_ov += 1
        if info["lib_gated"]:
            n_lib_g += 1
    return mrrs, {"n_inserted": n_ins, "n_rank1_overrides": n_r1_ov, "n_lib_gated": n_lib_g}


def _m7_on_slice(mrr: np.ndarray, strata: np.ndarray, m7_weights: Mapping[str, float]) -> float:
    tot = 0.0
    for st, w in m7_weights.items():
        ms = strata == st
        if ms.any():
            tot += float(w) * float(mrr[ms].mean())
    return tot


def _bal_np_on_slice(mrr: np.ndarray, cohorts: np.ndarray) -> float:
    vals = [float(mrr[cohorts == c].mean()) for c in NP_COHORTS if (cohorts == c).any()]
    return float(np.mean(vals)) if vals else 0.0


def fit_nested_oof_policy_grid(
    grid: Sequence[dict[str, Any]],
    obs: Sequence[Mapping[str, Any]],
    arm_rows: Sequence[Mapping[str, Any]],
    db_scores_obs: Sequence[tuple[float, float, float, float]],
    base_mrr: np.ndarray,
    inner_train_luts: Mapping[str, Mapping[tuple[str, str, str], list[dict[str, Any]]]],
    outer_test_luts: Mapping[str, Mapping[tuple[str, str, str], list[dict[str, Any]]]],
    m7_weights: Mapping[str, float],
    np_c3: Mapping[str, list[dict[str, Any]]],
    *,
    dedup_mode: str = "shortlist",
    score_key: str = "score_p2_oof",
    neural_key: str = "s_neural_virt",
    require_nonreg_c12_ev_tb: bool = False,
    optimize_np_matched: bool = False,
) -> dict[str, Any]:
    """Strictly nested 5-fold OOF policy selection & evaluation (ZERO fold-`f` leakage!).

    For every outer held-out fold `f`:
      1. Training fold selection uses ONLY `inner_train_luts[f]` on `folds != f`!
      2. Held-out evaluation uses ONLY `outer_test_luts[f]` on `folds == f` with `picked[f]`!
    """
    folds = np.asarray([str(o["fold"]) for o in obs], dtype=object)
    strata = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    ds_arr = np.asarray([str(o["dataset"]) for o in obs], dtype=object)
    uniq_folds = sorted(set(folds.tolist()))

    np3a_recs, np3b_recs = np_c3["np_3a"], np_c3["np_3b"]
    f_3a = np.asarray([str(r["fold"]) for r in np3a_recs], dtype=object)
    f_3b = np.asarray([str(r["fold"]) for r in np3b_recs], dtype=object)
    c_3a = np.asarray([str(r["cohort"]) for r in np3a_recs], dtype=object)
    c_3b = np.asarray([str(r["cohort"]) for r in np3b_recs], dtype=object)

    cmrr_out = np.zeros(len(obs), dtype=np.float64)
    cr1_out = np.zeros(len(obs), dtype=bool)
    np3a_mrr_out = np.zeros(len(np3a_recs), dtype=np.float64)
    np3b_mrr_out = np.zeros(len(np3b_recs), dtype=np.float64)

    picked: dict[str, dict[str, Any]] = {}
    agg_diag = {"n_obs_inserted": 0, "n_inserted_total": 0, "n_rank1_overrides": 0, "n_rank2_overrides": 0, "n_lib_gated": 0}
    np3a_diag = {"n_inserted": 0, "n_rank1_overrides": 0, "n_lib_gated": 0}
    np3b_diag = {"n_inserted": 0, "n_rank1_overrides": 0, "n_lib_gated": 0}

    for f in uniq_folds:
        tr_idx = np.flatnonzero(folds != f)
        te_idx = np.flatnonzero(folds == f)
        tr_3a = np.flatnonzero(f_3a != f)
        te_3a = np.flatnonzero(f_3a == f)
        tr_3b = np.flatnonzero(f_3b != f)
        te_3b = np.flatnonzero(f_3b == f)

        if len(grid) == 1:
            best_prm = dict(grid[0])
        else:
            in_lut = inner_train_luts[f]
            tr_st = strata[tr_idx]
            tr_ds = ds_arr[tr_idx]
            tr_base = base_mrr[tr_idx]
            best_i = len(grid) - 1  # Conservative fallback (highest threshold / no-op)
            best_val = -1e9
            for gi, prm in enumerate(grid):
                v_tr, _, _ = _eval_subset_obs(
                    obs, arm_rows, db_scores_obs, tr_idx, in_lut, prm,
                    dedup_mode=dedup_mode, score_key=score_key, neural_key=neural_key,
                )
                if require_nonreg_c12_ev_tb or optimize_np_matched:
                    ev_m = tr_ds == "enveda_natural_products"
                    tb_m = tr_ds == "timsbench_plant_standards"
                    if ev_m.any() and float(v_tr[ev_m].mean() - tr_base[ev_m].mean()) < -1e-6:
                        continue
                    if tb_m.any() and float(v_tr[tb_m].mean() - tr_base[tb_m].mean()) < -1e-6:
                        continue
                    bad_st = False
                    for st_g in ("Class1_twins", "Class2A_coconut", "Class2B_unannot"):
                        ms = tr_st == st_g
                        if ms.any() and float(v_tr[ms].mean() - tr_base[ms].mean()) < -0.0005:
                            bad_st = True
                            break
                    if bad_st:
                        continue
                if optimize_np_matched:
                    v3a_tr, _ = _eval_subset_np3(
                        np3a_recs, tr_3a, "3a", in_lut, prm,
                        dedup_mode=dedup_mode, score_key=score_key, neural_key=neural_key,
                    )
                    v3b_tr, _ = _eval_subset_np3(
                        np3b_recs, tr_3b, "3b", in_lut, prm,
                        dedup_mode=dedup_mode, score_key=score_key, neural_key=neural_key,
                    )
                    c12 = sum(
                        float(m7_weights[st_g]) * float(v_tr[tr_st == st_g].mean())
                        for st_g in ("Class1_twins", "Class2A_coconut", "Class2B_unannot")
                        if (tr_st == st_g).any()
                    )
                    sc = (
                        c12
                        + float(m7_weights["Class3A_1hop"]) * _bal_np_on_slice(v3a_tr, c_3a[tr_3a])
                        + float(m7_weights["Class3B_cluster"]) * _bal_np_on_slice(v3b_tr, c_3b[tr_3b])
                    )
                else:
                    sc = _m7_on_slice(v_tr, tr_st, m7_weights)
                if sc > best_val:
                    best_val = sc
                    best_i = gi
            best_prm = dict(grid[best_i])
        picked[f] = best_prm

        # Evaluate outer held-out fold `f` strictly using `outer_test_luts[f]` & `best_prm`
        out_lut = outer_test_luts[f]
        m_te, r1_te, d_te = _eval_subset_obs(
            obs, arm_rows, db_scores_obs, te_idx, out_lut, best_prm,
            dedup_mode=dedup_mode, score_key=score_key, neural_key=neural_key,
        )
        cmrr_out[te_idx] = m_te
        cr1_out[te_idx] = r1_te
        for k in agg_diag:
            agg_diag[k] += d_te[k]

        m3a_te, d3a_te = _eval_subset_np3(
            np3a_recs, te_3a, "3a", out_lut, best_prm,
            dedup_mode=dedup_mode, score_key=score_key, neural_key=neural_key,
        )
        np3a_mrr_out[te_3a] = m3a_te
        for k in np3a_diag:
            np3a_diag[k] += d3a_te[k]

        m3b_te, d3b_te = _eval_subset_np3(
            np3b_recs, te_3b, "3b", out_lut, best_prm,
            dedup_mode=dedup_mode, score_key=score_key, neural_key=neural_key,
        )
        np3b_mrr_out[te_3b] = m3b_te
        for k in np3b_diag:
            np3b_diag[k] += d3b_te[k]

    def _summ_np3(mrr_c: np.ndarray, recs: Sequence[Mapping[str, Any]], coh: np.ndarray, d_info: Mapping[str, int]) -> dict[str, Any]:
        base_v = np.array([float(r["base_mrr"]) for r in recs], dtype=np.float64)
        by_c = {}
        for ck in NP_COHORTS:
            m = coh == ck
            bc = float(base_v[m].mean()) if m.any() else 0.0
            cc = float(mrr_c[m].mean()) if m.any() else 0.0
            by_c[ck] = {"n": int(m.sum()), "base_mrr": round(bc, 5), "cand_mrr": round(cc, 5), "delta": round(cc - bc, 5)}
        bal_b = float(np.mean([by_c[ck]["base_mrr"] for ck in NP_COHORTS]))
        bal_c = float(np.mean([by_c[ck]["cand_mrr"] for ck in NP_COHORTS]))
        return {
            "n_mols": len(recs),
            "n_empty_db_lists": int(sum(1 for r in recs if len(r["top25_keys"]) == 0)),
            "pooled_base_mrr": round(float(base_v.mean()), 5),
            "pooled_cand_mrr": round(float(mrr_c.mean()), 5),
            "pooled_delta": round(float(mrr_c.mean() - base_v.mean()), 5),
            "balanced_base_mrr": round(bal_b, 5),
            "balanced_cand_mrr": round(bal_c, 5),
            "balanced_delta": round(bal_c - bal_b, 5),
            "by_cohort": by_c,
            **d_info,
        }

    return {
        "picked": picked,
        "cmrr": cmrr_out,
        "cr1": cr1_out,
        "diag": {
            "n_obs_inserted": agg_diag["n_obs_inserted"],
            "mean_inserted_when_active": round(agg_diag["n_inserted_total"] / max(1, agg_diag["n_obs_inserted"]), 3),
            "n_rank1_overrides": agg_diag["n_rank1_overrides"],
            "n_rank2_overrides": agg_diag["n_rank2_overrides"],
            "n_lib_gated": agg_diag["n_lib_gated"],
        },
        "np3a": _summ_np3(np3a_mrr_out, np3a_recs, c_3a, np3a_diag),
        "np3b": _summ_np3(np3b_mrr_out, np3b_recs, c_3b, np3b_diag),
    }


def _compute_np_matched_m7(
    canon_summ: Mapping[str, Any],
    base_canon_by_st: Mapping[str, float],
    np3a_res: Mapping[str, Any],
    np3b_res: Mapping[str, Any],
    m7_weights: Mapping[str, float],
) -> dict[str, Any]:
    """Combine exact canonical Class 1/2A/2B with REAL shipped-baseline (`deep_reach`) vs candidate
    NP Class 3A (`17.85%`) & Class 3B (`11.64%`). Strictly apples-to-apples (no `0.0` baseline!)."""
    c_st = canon_summ["by_stratum"]
    w1 = float(m7_weights["Class1_twins"])
    w2a = float(m7_weights["Class2A_coconut"])
    w2b = float(m7_weights["Class2B_unannot"])
    w3a = float(m7_weights["Class3A_1hop"])
    w3b = float(m7_weights["Class3B_cluster"])

    base_12 = w1 * base_canon_by_st["Class1_twins"] + w2a * base_canon_by_st["Class2A_coconut"] + w2b * base_canon_by_st["Class2B_unannot"]
    cand_12 = w1 * float(c_st["Class1_twins"]["mean_cand"]) + w2a * float(c_st["Class2A_coconut"]["mean_cand"]) + w2b * float(c_st["Class2B_unannot"]["mean_cand"])

    out: dict[str, Any] = {
        "class1_2a_2b_delta": round(cand_12 - base_12, 6),
        "np_class3a": np3a_res,
        "np_class3b": np3b_res,
        "variants": {},
    }
    for label, b3a, c3a, b3b, c3b in (
        ("balanced_np", np3a_res["balanced_base_mrr"], np3a_res["balanced_cand_mrr"], np3b_res["balanced_base_mrr"], np3b_res["balanced_cand_mrr"]),
        ("pooled_np_637", np3a_res["pooled_base_mrr"], np3a_res["pooled_cand_mrr"], np3b_res["pooled_base_mrr"], np3b_res["pooled_cand_mrr"]),
        ("enveda_np", np3a_res["by_cohort"]["enveda_natural_products"]["base_mrr"], np3a_res["by_cohort"]["enveda_natural_products"]["cand_mrr"],
         np3b_res["by_cohort"]["enveda_natural_products"]["base_mrr"], np3b_res["by_cohort"]["enveda_natural_products"]["cand_mrr"]),
        ("timsbench_np", np3a_res["by_cohort"]["timsbench_plant_standards"]["base_mrr"], np3a_res["by_cohort"]["timsbench_plant_standards"]["cand_mrr"],
         np3b_res["by_cohort"]["timsbench_plant_standards"]["base_mrr"], np3b_res["by_cohort"]["timsbench_plant_standards"]["cand_mrr"]),
        ("gnps_coconut_np", np3a_res["by_cohort"]["gnps_timstof_coconut"]["base_mrr"], np3a_res["by_cohort"]["gnps_timstof_coconut"]["cand_mrr"],
         np3b_res["by_cohort"]["gnps_timstof_coconut"]["base_mrr"], np3b_res["by_cohort"]["gnps_timstof_coconut"]["cand_mrr"]),
    ):
        m7_base = base_12 + w3a * b3a + w3b * b3b
        m7_cand = cand_12 + w3a * c3a + w3b * c3b
        out["variants"][label] = {
            "m7_base_real": round(m7_base, 6),
            "m7_cand": round(m7_cand, 6),
            "delta_vs_base": round(m7_cand - m7_base, 6),
        }
    return out


# ---------------------------------------------------------------------------
# Main Phase-2 Evaluation Driver
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--neural-parquet", type=Path, default=NEURAL_PQ)
    ap.add_argument("--dry-run-synthetic", action="store_true", default=False)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.time()
    queries_df = pd.read_parquet(QUERIES_PQ)
    BAD.assert_no_casmi(queries_df["dataset"].astype(str).unique().tolist())
    assert set(queries_df["board_split"].astype(str)) == {"dev_2_3"}

    top50 = pd.read_parquet(TOP50_PQ)
    BAD.assert_no_casmi(top50["dataset"].astype(str).unique().tolist())

    if args.dry_run_synthetic:
        log("[DRY-RUN SYNTHETIC] Generating deterministic synthetic Phase-2 neural scores (0 CU)...")
        neural_df = _make_synthetic_neural_scores(top50)
        n_boot = min(200, int(args.n_boot))
        out_p = args.out_json or (RES_DIR / "phase2_coupled_boardsim_dryrun.json")
    else:
        if not args.neural_parquet.is_file():
            raise FileNotFoundError(f"Missing Phase-2 neural scores parquet: {args.neural_parquet}")
        neural_df = pd.read_parquet(args.neural_parquet)
        n_boot = int(args.n_boot)
        out_p = args.out_json or (RES_DIR / "phase2_coupled_boardsim_report.json")

    log("Building DB shortlist neural anchors (sp_cv2_fiora + exact DB scale stats)...")
    db_anc = PU.build_db_neural_anchors()
    anchors = db_anc["anchors"]
    key_to_cv2 = db_anc["key_to_cv2"]
    db_max_cv2 = db_anc["db_max_cv2"]
    cv2_cfg = db_anc["cv2_cfg"]

    aligned = np.empty(len(neural_df), dtype=np.float64)
    for i, r in enumerate(neural_df.itertuples(index=False)):
        anc = anchors.get((str(r.dataset), str(r.molecule_id)))
        if anc is not None:
            aligned[i] = PU.align_single_virtual_to_db_anchor(
                (float(r.rk_A), float(r.rk_B), float(r.rk_sim67), float(r.rk_f30B)),
                float(r.g2_hybrid), float(r.fiora_hybrid), float(r.flare_v1), float(r.flare_v2),
                anc, cv2_cfg, fiora_alpha=0.14,
            )
        else:
            aligned[i] = float(r.comb_v2_fiora)
    neural_df["s_neural_virt"] = aligned.astype(np.float32)

    join_cols = [
        "dataset", "molecule_id", "smiles", "rk_mean", "g2_hybrid", "fiora_hybrid", "g2_fiora_14",
        "flare_v1", "flare_v2", "w13_h2", "w13_h1", "anacross_3a", "anacross_3b",
        "comb_v2_fiora", "s_neural_virt",
    ]
    merged = top50.merge(neural_df[join_cols], on=["dataset", "molecule_id", "smiles"], how="left", validate="many_to_one")
    merged["anacross_cond"] = np.where(
        merged["condition"].astype(str) == "3b",
        merged["anacross_3b"].to_numpy(dtype=np.float64),
        merged["anacross_3a"].to_numpy(dtype=np.float64),
    )
    merged["log1p_npar"] = np.log1p(np.maximum(merged["n_par"].to_numpy(dtype=np.float64), 0.0))

    # ------------------------------------------------------------------
    # Part 1: Standalone Phase-2 Neural Reranking + Strict Nested OOF LUTs
    # ------------------------------------------------------------------
    uniq_folds = sorted(queries_df["fold"].astype(str).unique().tolist())
    inner_train_luts: dict[str, dict[tuple[str, str, str], list[dict[str, Any]]]] = {f: {} for f in uniq_folds}
    outer_test_luts: dict[str, dict[tuple[str, str, str], list[dict[str, Any]]]] = {f: {} for f in uniq_folds}
    standalone_report: dict[str, Any] = {}
    oof_weights_summary: dict[str, Any] = {}

    for cond in ("base", "3a", "3b"):
        sub = merged[merged["condition"] == cond].copy().reset_index(drop=True)
        q_int = sub["query_idx"].to_numpy(dtype=np.int64)
        folds_c = sub["fold"].astype(str).to_numpy()
        is_ans_c = sub["is_answer"].to_numpy(dtype=bool)

        sub["z_cv2"] = _zscore_within_group(sub["s_neural_virt"].to_numpy(np.float64), q_int)
        sub["z_w13_h2"] = _zscore_within_group(sub["w13_h2"].to_numpy(np.float64), q_int)
        sub["z_w13_h1"] = _zscore_within_group(sub["w13_h1"].to_numpy(np.float64), q_int)
        sub["z_ana"] = _zscore_within_group(sub["anacross_cond"].to_numpy(np.float64), q_int)

        X_neural = sub[["z_cv2", "z_w13_h2", "z_w13_h1", "z_ana"]].to_numpy(dtype=np.float64)
        n_fit = fit_strict_nested_oof_scores(X_neural, is_ans_c, q_int, folds_c)
        sub["score_neural_oof"] = n_fit["outer_oof"]

        X_full = sub[["z_cv2", "z_w13_h2", "z_w13_h1", "z_ana", "ps_modcos", "best_logodds", "log1p_npar"]].to_numpy(dtype=np.float64)
        f_fit = fit_strict_nested_oof_scores(X_full, is_ans_c, q_int, folds_c)
        sub["score_p2_oof"] = f_fit["outer_oof"]

        s_raw = sub["s_neural_virt"].to_numpy(dtype=np.float64)
        g_fit = _fit_nested_gate_combo(
            s_raw,
            sub["ps_modcos"].to_numpy(dtype=np.float64),
            sub["best_logodds"].to_numpy(dtype=np.float64) + 0.5 * sub["log1p_npar"].to_numpy(dtype=np.float64),
            is_ans_c, q_int, folds_c,
        )
        sub["s_virt_comb_aligned"] = g_fit["outer_oof"]

        oof_weights_summary[cond] = {
            "neural_only_cols": ["z_cv2", "z_w13_h2", "z_w13_h1", "z_ana"],
            "neural_only_weights": n_fit["outer_weights"],
            "full_p2_cols": ["z_cv2", "z_w13_h2", "z_w13_h1", "z_ana", "ps_modcos", "best_logodds", "log1p_npar"],
            "full_p2_weights": f_fit["outer_weights"],
        }

        if cond in ("3a", "3b"):
            standalone_report[cond] = {
                "stage1_oof5": _standalone_metrics(sub, "score_oof5", queries_df),
                "glacier_v2": _standalone_metrics(sub, "g2_hybrid", queries_df),
                "fiora_v2": _standalone_metrics(sub, "fiora_hybrid", queries_df),
                "comb_v2_fiora": _standalone_metrics(sub, "s_neural_virt", queries_df),
                "neural_only_oof5": _standalone_metrics(sub, "score_neural_oof", queries_df),
                "full_p2_oof5": _standalone_metrics(sub, "score_p2_oof", queries_df),
            }
            ov_s1 = standalone_report[cond]["stage1_oof5"]["overall_dev_2_3"]["mrr_at_25"]
            ov_p2 = standalone_report[cond]["full_p2_oof5"]["overall_dev_2_3"]["mrr_at_25"]
            ev_p2 = standalone_report[cond]["full_p2_oof5"]["enveda_natural_products"]["mrr_at_25"]
            tb_p2 = standalone_report[cond]["full_p2_oof5"]["timsbench_plant_standards"]["mrr_at_25"]
            log(f"[Standalone {cond}] MRR@25: Stage-1={ov_s1:.4f} -> Phase-2={ov_p2:.4f} (Enveda={ev_p2:.4f}, TIMS={tb_p2:.4f})")

        # Populate strict nested-OOF lookup tables (outer_test_luts[f] & inner_train_luts[f])!
        ds_col = sub["dataset"].astype(str).to_numpy()
        mid_col = sub["molecule_id"].astype(str).to_numpy()
        ck_col = sub["comp_key"].astype(str).to_numpy()
        sn_col = sub["s_neural_virt"].to_numpy(dtype=np.float64)
        ps_col = sub["ps_modcos"].to_numpy(dtype=np.float64)

        for f_out in uniq_folds:
            # Outer test fold `f_out`: rows where fold == f_out
            te_rows = np.flatnonzero(folds_c == f_out)
            if len(te_rows):
                df_te = pd.DataFrame({
                    "ds": ds_col[te_rows], "mid": mid_col[te_rows], "ck": ck_col[te_rows],
                    "sc": f_fit["outer_oof"][te_rows], "sn": sn_col[te_rows],
                    "scmb": g_fit["outer_oof"][te_rows], "ps": ps_col[te_rows],
                }).sort_values(["ds", "mid", "sc"], ascending=[True, True, False], kind="mergesort")
                for (ds_k, mid_k), grp in df_te.groupby(["ds", "mid"], sort=False):
                    outer_test_luts[f_out][(cond, str(ds_k), str(mid_k))] = [
                        {"comp_key": str(r.ck), "score_p2_oof": float(r.sc), "s_neural_virt": float(r.sn),
                         "s_virt_comb_aligned": float(r.scmb), "ps_modcos": float(r.ps)}
                        for r in grp.itertuples(index=False)
                    ]
            # Inner training folds `!= f_out`: strictly blind to fold `f_out`!
            tr_rows = np.flatnonzero(folds_c != f_out)
            if len(tr_rows):
                df_tr = pd.DataFrame({
                    "ds": ds_col[tr_rows], "mid": mid_col[tr_rows], "ck": ck_col[tr_rows],
                    "sc": f_fit["inner_train_scores"][f_out][tr_rows], "sn": sn_col[tr_rows],
                    "scmb": g_fit["inner_train_scores"][f_out][tr_rows], "ps": ps_col[tr_rows],
                }).sort_values(["ds", "mid", "sc"], ascending=[True, True, False], kind="mergesort")
                for (ds_k, mid_k), grp in df_tr.groupby(["ds", "mid"], sort=False):
                    inner_train_luts[f_out][(cond, str(ds_k), str(mid_k))] = [
                        {"comp_key": str(r.ck), "score_p2_oof": float(r.sc), "s_neural_virt": float(r.sn),
                         "s_virt_comb_aligned": float(r.scmb), "ps_modcos": float(r.ps)}
                        for r in grp.itertuples(index=False)
                    ]

    # ------------------------------------------------------------------
    # Part 2: Coupled 5-Condition Canonical + Real NP Class 3A/3B Evaluation
    # ------------------------------------------------------------------
    bs = PU.capture_boardsim_baselines(log=log)
    np_bs = PU.capture_np_class3_baselines(log=log)
    obs = bs["obs"]
    m7_weights = bs["m7_weights"]
    strata_arr = np.asarray([str(o["stratum"]) for o in obs], dtype=object)

    coupled_report: dict[str, Any] = {}
    for base_name in ("base_0501", "base_w18e"):
        arm_rows = bs["arms"][base_name]
        base_mrr = np.array([float(r["base_mrr"]) for r in arm_rows], dtype=np.float64)
        base_r1 = np.array(
            [bool(r["top25_keys"] and r["top25_keys"][0] in set(o["truth_keys"])) for o, r in zip(obs, arm_rows)],
            dtype=bool,
        )
        base_by_st = {st: float(base_mrr[strata_arr == st].mean()) for st in BAC.STRATA}

        db_scores_obs: list[tuple[float, float, float, float]] = []
        for om, ar in zip(obs, arm_rows):
            dm = (str(om["dataset"]), str(om["molecule_id"]))
            k2c = key_to_cv2.get(dm, {})
            t25 = ar["top25_keys"]
            d1 = float(k2c.get(t25[0], float("nan"))) if len(t25) >= 1 else float("nan")
            d2 = float(k2c.get(t25[1], float("nan"))) if len(t25) >= 2 else float("nan")
            d3 = float(k2c.get(t25[2], float("nan"))) if len(t25) >= 3 else float("nan")
            dmax = float(db_max_cv2.get(dm, float("nan")))
            db_scores_obs.append((d1, d2, d3, dmax))

        np_c3 = build_real_np_class3_records(np_bs, base_name, key_to_cv2, db_max_cv2)

        coupled_report[base_name] = {}
        log(f"\n=== Coupled Phase-2 Strict Nested-OOF Evaluation vs {base_name} ===")

        policy_specs: list[tuple[str, list[dict[str, Any]], str, bool]] = [
            ("Policy_A_fill_3_8", [{"lock_k": 2, "max_insert": 6, "require_margin_for_insert": False}], "s_neural_virt", False),
            ("P_k1_r3_k1", [{"lock_k": 2, "max_insert": 1, "rank3_margin": t, "require_margin_for_insert": True} for t in TAU_MARGIN_GRID], "s_neural_virt", False),
            ("P_k1_r3_k2", [{"lock_k": 2, "max_insert": 2, "rank3_margin": t, "require_margin_for_insert": True} for t in TAU_MARGIN_GRID], "s_neural_virt", False),
            ("P_k1_r2_k1", [{"lock_k": 1, "max_insert": 1, "rank2_margin": t, "require_margin_for_insert": True} for t in TAU_MARGIN_GRID], "s_neural_virt", False),
            ("P_k1_r2_k2", [{"lock_k": 1, "max_insert": 2, "rank2_margin": t, "require_margin_for_insert": True} for t in TAU_MARGIN_GRID], "s_neural_virt", False),
            (
                "P_k1_r2_lowconf",
                [
                    {"lock_k": 1, "max_insert": 3, "rank2_margin": t2, "require_margin_for_insert": True, "lowconf_db_cap": lc, "lowconf_fill_max": 3}
                    for t2 in (0.0, 0.5, 1.0, 2.0, 1e6)
                    for lc in LOWCONF_CAP_GRID
                ],
                "s_neural_virt",
                False,
            ),
            (
                "P_r1_cal_k1",
                [
                    {"lock_k": 0, "max_insert": 1, "rank1_margin": t1, "rank1_ps_min": pm, "rank2_margin": max(0.0, t1 - 0.5) if t1 < 1e5 else 1e6, "require_margin_for_insert": True}
                    for t1 in TAU_R1_GRID
                    for pm in PS_MIN_GRID
                ],
                "s_neural_virt",
                True,
            ),
            (
                "P_r1_cal_k2",
                [
                    {"lock_k": 0, "max_insert": 2, "rank1_margin": t1, "rank1_ps_min": pm, "rank2_margin": max(0.0, t1 - 0.5) if t1 < 1e5 else 1e6, "require_margin_for_insert": True}
                    for t1 in TAU_R1_GRID
                    for pm in PS_MIN_GRID
                ],
                "s_neural_virt",
                True,
            ),
            (
                "P_r1_cal_comb",
                [
                    {"lock_k": 0, "max_insert": 2, "rank1_margin": t1, "rank1_ps_min": pm, "rank2_margin": max(0.0, t1 - 0.5) if t1 < 1e5 else 1e6, "require_margin_for_insert": True}
                    for t1 in TAU_R1_GRID
                    for pm in PS_MIN_GRID
                ],
                "s_virt_comb_aligned",
                True,
            ),
        ]

        for dedup_mode in ("shortlist", "top25"):
            coupled_report[base_name][dedup_mode] = {}
            active_specs = policy_specs if dedup_mode == "shortlist" else [
                s for s in policy_specs if s[0] in ("Policy_A_fill_3_8", "P_k1_r3_k2", "P_k1_r2_k2", "P_r1_cal_k2")
            ]
            for pname, grid, nkey, req_nr in active_specs:
                res_c = fit_nested_oof_policy_grid(
                    grid, obs, arm_rows, db_scores_obs, base_mrr,
                    inner_train_luts, outer_test_luts, m7_weights, np_c3,
                    dedup_mode=dedup_mode, score_key="score_p2_oof", neural_key=nkey,
                    require_nonreg_c12_ev_tb=req_nr, optimize_np_matched=False,
                )
                summ = PU.summarize_coupled_vs_baseline(res_c["cmrr"], base_mrr, res_c["cr1"], base_r1, obs, m7_weights, n_boot=n_boot)
                if pname.startswith(("Policy_A", "P_k1_")):
                    assert summ["H_top1_overall"] == 0.0, f"Rank-1 lock violated on {pname}!"
                np_m7 = _compute_np_matched_m7(summ, base_by_st, res_c["np3a"], res_c["np3b"], m7_weights)
                coupled_report[base_name][dedup_mode][pname] = {
                    "neural_key": nkey,
                    "oof_objective": "canonical_m7_nested",
                    "oof_params_by_fold": res_c["picked"],
                    "diagnostics": res_c["diag"],
                    "canonical_boardsim": summ,
                    "np_matched_m7_probes": np_m7,
                }
                m7 = summ["m7_probes"]
                npm = np_m7["variants"]["balanced_np"]
                ev_d = summ["by_dataset"]["enveda_natural_products"]["m7_weighted_delta"]
                tb_d = summ["by_dataset"]["timsbench_plant_standards"]["m7_weighted_delta"]
                log(
                    f"  [{dedup_mode:9s}] {pname:16s}: canon_m7={m7['mean_cand']:.5f} ({m7['delta']:+.5f}) | "
                    f"np_m7={npm['m7_cand']:.5f} (base={npm['m7_base_real']:.5f}, delta={npm['delta_vs_base']:+.5f}, "
                    f"NP3A={res_c['np3a']['balanced_cand_mrr']:.4f}/{res_c['np3a']['balanced_base_mrr']:.4f}, "
                    f"NP3B={res_c['np3b']['balanced_cand_mrr']:.4f}/{res_c['np3b']['balanced_base_mrr']:.4f}) | "
                    f"Ev={ev_d:+.4f} TB={tb_d:+.4f} H_top1={summ['H_top1_overall']:.4f}"
                )

                if dedup_mode == "shortlist" and pname in ("P_k1_r3_k2", "P_k1_r2_k2", "P_k1_r2_lowconf", "P_r1_cal_k2", "P_r1_cal_comb"):
                    res_np = fit_nested_oof_policy_grid(
                        grid, obs, arm_rows, db_scores_obs, base_mrr,
                        inner_train_luts, outer_test_luts, m7_weights, np_c3,
                        dedup_mode=dedup_mode, score_key="score_p2_oof", neural_key=nkey,
                        require_nonreg_c12_ev_tb=True, optimize_np_matched=True,
                    )
                    summ_np = PU.summarize_coupled_vs_baseline(res_np["cmrr"], base_mrr, res_np["cr1"], base_r1, obs, m7_weights, n_boot=n_boot)
                    if pname.startswith("P_k1_"):
                        assert summ_np["H_top1_overall"] == 0.0, f"Rank-1 lock violated on {pname}__np_oof!"
                    np_m7_np = _compute_np_matched_m7(summ_np, base_by_st, res_np["np3a"], res_np["np3b"], m7_weights)
                    coupled_report[base_name][dedup_mode][f"{pname}__np_oof"] = {
                        "neural_key": nkey,
                        "oof_objective": "np_matched_m7_nested_nonreg",
                        "oof_params_by_fold": res_np["picked"],
                        "diagnostics": res_np["diag"],
                        "canonical_boardsim": summ_np,
                        "np_matched_m7_probes": np_m7_np,
                    }
                    m7_n = summ_np["m7_probes"]
                    npm_n = np_m7_np["variants"]["balanced_np"]
                    ev_dn = summ_np["by_dataset"]["enveda_natural_products"]["m7_weighted_delta"]
                    tb_dn = summ_np["by_dataset"]["timsbench_plant_standards"]["m7_weighted_delta"]
                    log(
                        f"  [{dedup_mode:9s}] {pname + '__np':16s}: canon_m7={m7_n['mean_cand']:.5f} ({m7_n['delta']:+.5f}) | "
                        f"np_m7={npm_n['m7_cand']:.5f} (base={npm_n['m7_base_real']:.5f}, delta={npm_n['delta_vs_base']:+.5f}, "
                        f"NP3A={res_np['np3a']['balanced_cand_mrr']:.4f}/{res_np['np3a']['balanced_base_mrr']:.4f}, "
                        f"NP3B={res_np['np3b']['balanced_cand_mrr']:.4f}/{res_np['np3b']['balanced_base_mrr']:.4f}) | "
                        f"Ev={ev_dn:+.4f} TB={tb_dn:+.4f} H_top1={summ_np['H_top1_overall']:.4f}"
                    )

    report = {
        "schema_version": "w19a_phase2_coupled_boardsim/v2",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dry_run_synthetic": bool(args.dry_run_synthetic),
        "strict_nested_oof": True,
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "stratum_to_virt_cond": PU.STRATUM_TO_VIRT_COND,
        "oof_weights": oof_weights_summary,
        "standalone_phase2": standalone_report,
        "coupled_boardsim": coupled_report,
        "total_seconds": round(time.time() - t0, 2),
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(f"\nSaved {out_p} in {report['total_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
