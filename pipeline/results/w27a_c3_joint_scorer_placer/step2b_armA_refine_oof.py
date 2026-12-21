#!/usr/bin/env python3
"""Wave 27A Step 2b: Focused Arm A Refinement (`centered` / `damped_z` / `indivZ` / `RRF`
on `3a_only` vs `3a + mild 3b` mixture) + Head-of-Line Blocking & H_top1=3 Diagnostic.

Zero GPU (0.0 CU), zero CASMI, zero sealed_1_3.
"""
from __future__ import annotations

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

from pipeline.results.w19a_mass_vnp import placement_utils as PU  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import phase2_eval_coupled_boardsim as W20C_E  # noqa: E402
from pipeline.results.w26c_c3_tail_placement import step1_oracle_and_diagnostics as W26C_S1  # noqa: E402
from pipeline.results.w26c_c3_tail_placement import step2_family_sweep_oof as W26C_S2  # noqa: E402
from pipeline.results.w26c_c3_tail_placement import step2b_twoptr_and_adaptive_oof as W26C_S2B  # noqa: E402
from pipeline.results.w27a_c3_joint_scorer_placer import step2_armA_scorer_oof as A2  # noqa: E402

RES_DIR = Path(__file__).resolve().parent


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_armA_weighted_cond_oof(
    name: str,
    sub_by_cond: Mapping[str, pd.DataFrame],
    feat_cols: Sequence[str],
    uniq_folds: Sequence[str],
    *,
    w_3b: float = 0.0,
    l2_grid: Sequence[float] = (1e-2, 5e-2, 2e-1, 5e-1),
    loss_type: str = "listnet",
) -> dict[str, Any]:
    """Strict nested 5-fold OOF linear ranker with arbitrary 3b training weight `w_3b >= 0`."""
    cond_weights = [("base", 1.0)] if w_3b <= 0.0 else [("3a", 1.0), ("3b", float(w_3b))]
    X_parts = []
    q_grps: list[tuple[str, np.ndarray, np.ndarray, float]] = []
    offset = 0
    for cond, cw in cond_weights:
        sub = sub_by_cond[cond]
        X_c = np.nan_to_num(sub[list(feat_cols)].to_numpy(dtype=np.float64), nan=0.0)
        X_parts.append(X_c)
        q_ids = sub["query_idx"].to_numpy(dtype=np.int64)
        folds = sub["fold"].astype(str).to_numpy()
        is_ans = sub["is_answer"].to_numpy(dtype=bool)
        order = np.argsort(q_ids, kind="mergesort")
        qs = q_ids[order]
        seg = np.flatnonzero(np.r_[True, qs[1:] != qs[:-1]])
        ends = np.r_[seg[1:], len(order)]
        for a, b in zip(seg.tolist(), ends.tolist()):
            rr = order[a:b]
            al = np.flatnonzero(is_ans[rr])
            if len(al) > 0 and len(al) < len(rr):
                q_grps.append((str(folds[rr[0]]), rr + offset, al, cw))
        offset += len(X_c)
    X_tr_all = np.vstack(X_parts)

    def _mrr_on_groups(grps, w):
        if not grps:
            return 0.0
        s_tot = 0.0
        w_tot = 0.0
        for rr, al, qw in grps:
            sc = X_tr_all[rr] @ w
            ord_l = np.argsort(-sc, kind="mergesort")
            al_set = set(al.tolist())
            for rk, loc in enumerate(ord_l.tolist(), 1):
                if loc in al_set:
                    s_tot += qw / float(rk)
                    break
            w_tot += qw
        return s_tot / max(w_tot, 1e-12)

    outer_scores = {c: np.zeros(len(sub_by_cond[c]), dtype=np.float64) for c in ("base", "3a", "3b")}
    outer_weights: dict[str, list[float]] = {}
    picked_l2: dict[str, float] = {}
    tr_m, va_m = [], []

    for f_out in uniq_folds:
        if len(l2_grid) == 1:
            best_l2 = float(l2_grid[0])
        else:
            best_l2 = float(l2_grid[0])
            best_in = -1.0
            for l2_c in l2_grid:
                ms = []
                for f_in in uniq_folds:
                    if f_in == f_out:
                        continue
                    tr_in = [(rr, al, qw) for qf, rr, al, qw in q_grps if qf != f_out and qf != f_in]
                    va_in = [(rr, al, qw) for qf, rr, al, qw in q_grps if qf == f_in]
                    w_in = A2._fit_linear_listwise(X_tr_all, tr_in, l2=l2_c, loss_type=loss_type)
                    ms.append(_mrr_on_groups(va_in, w_in))
                mm = float(np.mean(ms))
                if mm > best_in:
                    best_in = mm
                    best_l2 = float(l2_c)
        picked_l2[f_out] = best_l2
        tr_out = [(rr, al, qw) for qf, rr, al, qw in q_grps if qf != f_out]
        va_out = [(rr, al, qw) for qf, rr, al, qw in q_grps if qf == f_out]
        w_out = A2._fit_linear_listwise(X_tr_all, tr_out, l2=best_l2, loss_type=loss_type)
        outer_weights[f_out] = [round(float(x), 5) for x in w_out.tolist()]
        tr_m.append(_mrr_on_groups(tr_out, w_out))
        va_m.append(_mrr_on_groups(va_out, w_out))
        for cond in ("base", "3a", "3b"):
            sub = sub_by_cond[cond]
            te_m = sub["fold"].astype(str).to_numpy() == f_out
            if te_m.any():
                Xc = np.nan_to_num(sub.loc[te_m, list(feat_cols)].to_numpy(dtype=np.float64), nan=0.0)
                outer_scores[cond][te_m] = Xc @ w_out

    return {
        "name": name,
        "feat_cols": list(feat_cols),
        "outer_scores": outer_scores,
        "outer_weights": outer_weights,
        "picked_l2": picked_l2,
        "train_mrr_hits": round(float(np.mean(tr_m)), 5),
        "val_mrr_hits": round(float(np.mean(va_m)), 5),
        "train_val_gap": round(float(np.mean(tr_m) - np.mean(va_m)), 5),
    }


def main() -> int:
    t0 = time.time()
    ctx = W26C_S1.load_w24b_eval_context()
    obs = ctx["obs"]
    bd = ctx["bd"]
    m7_weights = ctx["m7_weights"]
    uniq_folds = ctx["uniq_folds"]
    queries_df = ctx["queries_df"]
    luts_rb = ctx["w24b_sys"]["regime_blind_oof"]

    ref_out_cache = W26C_S2._precompute_obs_cache(obs, bd, luts_rb["out_luts"], is_in_lut=False)
    ref_np3a_cache = W26C_S2._precompute_np_cache(bd["np_c3"]["np_3a"], "3a", luts_rb["out_luts"])
    ref_np3b_cache = W26C_S2._precompute_np_cache(bd["np_c3"]["np_3b"], "3b", luts_rb["out_luts"])
    all_idx = np.arange(len(obs), dtype=np.int64)
    ref_t30_mrr, _, _, _ = W26C_S2.eval_slice_fast(ref_out_cache, all_idx, W26C_S2B.place_twoptr_sufmax, A2.PRM_T30)
    ref_t20_mrr, _, _, _ = W26C_S2.eval_slice_fast(ref_out_cache, all_idx, W26C_S2B.place_twoptr_sufmax, A2.PRM_T20)
    ref_k1_mrr, _, _, _ = W26C_S2.eval_slice_fast(ref_out_cache, all_idx, W26C_S2B.place_twoptr_sufmax, A2.PRM_K1)

    def _ref_np(nc, prm):
        arr = np.zeros(len(nc), dtype=np.float64)
        for i, it in enumerate(nc):
            if not it["elig"]:
                arr[i] = it["base_mrr"]
                continue
            fk, _, _ = W26C_S2B.place_twoptr_sufmax(it, prm)
            tset = it["tset"]
            arr[i] = next((1.0 / float(rk) for rk, k in enumerate(fk, 1) if k in tset), 0.0)
        return arr

    ref_t20_np3a = _ref_np(ref_np3a_cache, A2.PRM_T20)
    ref_t20_np3b = _ref_np(ref_np3b_cache, A2.PRM_T20)

    top25_u2 = pd.read_parquet(A2.W24B_TOP25_PQ)
    w24b_neural_raw = pd.read_parquet(A2.W24B_NEURAL_PQ)
    db_anc = PU.build_db_neural_anchors()
    w24b_neural = W20C_E._attach_db_aligned_score(w24b_neural_raw, db_anc["anchors"], db_anc["cv2_cfg"])
    sub_by_cond = A2.build_armA_feature_tables(top25_u2, w24b_neural, db_anc["db_max_cv2"])

    ROUTE_CLEAN = [
        "ps_modcos", "batch_ps_modcos", "best_logodds",
        "log1p_npar_t0", "log1p_npar_t1", "log1p_npar_e1",
        "lo_2step", "log1p_npar_e3", "any_1step_f",
    ]
    CENTERED_ONLY = [
        "c_cv2", "c_rk_mean", "c_g2_ent", "c_g2_cos", "c_fi_ent", "c_fi_cos",
        "c_fl1", "c_fl2", "c_w13_h2", "c_w13_h1", "c_ana", "c_ppm",
    ] + ROUTE_CLEAN

    CENTERED_PLUS_RRF = [
        "c_cv2", "c_rk_mean", "c_g2_ent", "c_g2_cos", "c_fi_ent", "c_fi_cos",
        "c_fl1", "c_fl2", "c_w13_h2", "c_w13_h1", "c_ana", "c_ppm",
        "rrf_core4", "rrf_all6", "min_z_g2_fi", "c_log1p_npar_t01",
    ] + ROUTE_CLEAN

    CENTERED_PLUS_Z = [
        "c_cv2", "z_rk_mean", "z_g2_ent", "z_g2_cos", "z_fi_ent", "z_fi_cos",
        "z_fl1", "z_fl2", "z_w13_h2", "z_w13_h1", "z_ana", "z_ppm",
        "c_g2_ent", "c_fi_ent", "c_fl2", "c_rk_mean", "c_ana",
        "rrf_core4", "rrf_all6",
    ] + ROUTE_CLEAN

    CENTERED_NO_SPLIT = [
        "c_cv2", "c_rk_mean", "c_g2_hyb", "c_fi_hyb",
        "c_fl1", "c_fl2", "c_w13_h2", "c_w13_h1", "c_ana", "c_ppm",
        "rrf_core4_hyb", "c_log1p_npar_t01",
    ] + ROUTE_CLEAN

    exps = [
        ("C1_centered_3a_only", CENTERED_ONLY, 0.0, "listnet"),
        ("C2_centered_w3b_025", CENTERED_ONLY, 0.25, "listnet"),
        ("C3_centered_w3b_050", CENTERED_ONLY, 0.50, "listnet"),
        ("C4_centered_w3b_100", CENTERED_ONLY, 1.00, "listnet"),
        ("C5_centered_RRF_3a", CENTERED_PLUS_RRF, 0.0, "listnet"),
        ("C6_centered_RRF_w3b025", CENTERED_PLUS_RRF, 0.25, "listnet"),
        ("C7_centered_RRF_w3b050", CENTERED_PLUS_RRF, 0.50, "listnet"),
        ("C8_centered_RRF_w3b100", CENTERED_PLUS_RRF, 1.00, "listnet"),
        ("C9_centered_RRF_pair3a", CENTERED_PLUS_RRF, 0.0, "pairwise_logistic"),
        ("C10_centered_RRF_p050", CENTERED_PLUS_RRF, 0.50, "pairwise_logistic"),
        ("C11_centered_Z_3a", CENTERED_PLUS_Z, 0.0, "listnet"),
        ("C12_centered_Z_w3b030", CENTERED_PLUS_Z, 0.30, "listnet"),
        ("C13_centered_noSplit_3a", CENTERED_NO_SPLIT, 0.0, "listnet"),
        ("C14_centered_noSplit_03", CENTERED_NO_SPLIT, 0.30, "listnet"),
    ]

    log("\n=== Arm A Refinement: Scale-Preserving Centered + RRF + 3a/3b Mixture Weight ===")
    log(f"  {'Model':25s} | {'3a_MRR':7s} {'3b_MRR':7s} {'NP3a':7s} {'NP3b':7s} | {'t30_d':8s} {'t20_d':8s} {'k1_d':8s} | {'C3A':7s} {'C3B':7s} {'C2B':7s} {'Ev':7s} {'TB':7s} {'H1':2s} | {'NP3Ad':7s} {'NP3Bd':7s} | {'gap':6s}")
    res_list = []
    for name, fcols, w3b, lt in exps:
        fit = run_armA_weighted_cond_oof(name, sub_by_cond, fcols, uniq_folds, w_3b=w3b, loss_type=lt)
        ev = A2.evaluate_armA_coupled(
            fit, sub_by_cond, queries_df, obs, bd, m7_weights, uniq_folds,
            ref_t30_mrr, ref_t20_mrr, ref_k1_mrr, ref_t20_np3a, ref_t20_np3b,
        )
        w_mat = np.array([fit["outer_weights"][f] for f in uniq_folds], dtype=np.float64)
        ev["mean_weights"] = {c: round(float(v), 4) for c, v in zip(fcols, np.mean(w_mat, axis=0))}
        res_list.append(ev)
        sa3a, sa3b = ev["standalone"]["3a"], ev["standalone"]["3b"]
        c30, c20, ck1 = ev["coupled"]["t30"], ev["coupled"]["t20"], ev["coupled"]["k1"]
        log(
            f"  {name:25s} | {sa3a['all_mrr']:.5f} {sa3b['all_mrr']:.5f} {sa3a['np_mrr']:.5f} {sa3b['np_mrr']:.5f} | "
            f"{c30['d_vs_w26c']:+.5f} {c20['d_vs_w26c']:+.5f} {ck1['d_vs_w26c']:+.5f} | "
            f"{c20['C3A_vs_w26c']:+.4f} {c20['C3B_vs_w26c']:+.4f} {c20['C2B_vs_w26c']:+.4f} "
            f"{c20['Ev_vs_w26c']:+.4f} {c20['TB_vs_w26c']:+.4f} {c20['h1_cnt']:2d} | "
            f"{c20['d_NP3A_vs_t20']:+.5f} {c20['d_NP3B_vs_t20']:+.5f} | {ev['train_val_gap']:+.4f}"
        )

    out_p = RES_DIR / "step2b_armA_refine_oof.json"
    out_p.write_text(json.dumps({"results": res_list, "elapsed_s": round(time.time() - t0, 1)}, indent=2) + "\n", encoding="utf-8")
    log(f"\nSaved {out_p} in {round(time.time() - t0, 1)}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
