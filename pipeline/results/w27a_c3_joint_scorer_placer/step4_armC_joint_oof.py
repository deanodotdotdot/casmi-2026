#!/usr/bin/env python3
"""Wave 27A Step 4 (Arm C): Joint Virtual Scorer (`C1_centered_3a_only`) +
Upgraded Virtual-vs-DB Placement (`sufmax_v2`) under Strict Double-Nested 5-Fold OOF!

Zero 1st- or 2nd-order outer-fold leakage:
  - Outer fold `f_out`: Stage-2 scorer weights fit strictly on `folds != f_out` (with inner-CV L2);
    placement parameters selected strictly on `folds != f_out` using inner-OOF scorer `in_luts[f_out]`
    (where inner fold `f_in` was scored by weights fit strictly on `folds not in {f_out, f_in}`!).
  - Cleanly separates **Tier-0** (0 lines outside `mass_vnp.py`!) vs **Tier-1** (with DB `anacross`).
  - Runs explicit `tau1` cliff-safety audits on every top finalist!

Zero GPU (0.0 CU), zero CASMI, zero `sealed_1_3`, zero `final_slice_t1`.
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
from pipeline.results.w27a_c3_joint_scorer_placer import step1_parity_and_xray as W27A_S1  # noqa: E402
from pipeline.results.w27a_c3_joint_scorer_placer import step2_armA_scorer_oof as A2  # noqa: E402
from pipeline.results.w27a_c3_joint_scorer_placer import step3_armB_placer_oof as B3  # noqa: E402

RES_DIR = Path(__file__).resolve().parent

C1_FEAT_COLS: list[str] = [
    "c_cv2", "c_rk_mean", "c_g2_ent", "c_g2_cos", "c_fi_ent", "c_fi_cos",
    "c_fl1", "c_fl2", "c_w13_h2", "c_w13_h1", "c_ana", "c_ppm",
    "ps_modcos", "batch_ps_modcos", "best_logodds",
    "log1p_npar_t0", "log1p_npar_t1", "log1p_npar_e1",
    "lo_2step", "log1p_npar_e3", "any_1step_f",
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_double_nested_scorer_luts(
    sub_by_cond: Mapping[str, pd.DataFrame],
    feat_cols: Sequence[str],
    uniq_folds: Sequence[str],
    *,
    w_3b: float = 0.0,
    l2_grid: Sequence[float] = (1e-2, 5e-2, 2e-1, 5e-1),
) -> dict[str, Any]:
    """Build strictly double-nested `out_luts` and `in_luts` for a regime-blind linear scorer.

    Zero 2nd-order leak:
      - `out_luts[f_out]` scores fold `f_out` with weights fit strictly on `folds != f_out`.
      - `in_luts[f_out]` scores EVERY inner fold `f_in != f_out` with weights fit strictly
        on `folds not in {f_out, f_in}`!
    """
    t0 = time.time()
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

    outer_weights: dict[str, np.ndarray] = {}
    inner_weights: dict[tuple[str, str], np.ndarray] = {}
    picked_l2: dict[str, float] = {}

    for f_out in uniq_folds:
        # Inner-CV selection of L2 strictly inside folds != f_out
        best_l2 = float(l2_grid[0])
        if len(l2_grid) > 1:
            best_in = -1.0
            for l2_c in l2_grid:
                ms = []
                for f_in in uniq_folds:
                    if f_in == f_out:
                        continue
                    tr_in = [(rr, al, qw) for qf, rr, al, qw in q_grps if qf != f_out and qf != f_in]
                    va_in = [(rr, al, qw) for qf, rr, al, qw in q_grps if qf == f_in]
                    w_in = A2._fit_linear_listwise(X_tr_all, tr_in, l2=l2_c, loss_type="listnet")
                    ms.append(_mrr_on_groups(va_in, w_in))
                mm = float(np.mean(ms))
                if mm > best_in:
                    best_in = mm
                    best_l2 = float(l2_c)
        picked_l2[f_out] = best_l2
        tr_out = [(rr, al, qw) for qf, rr, al, qw in q_grps if qf != f_out]
        outer_weights[f_out] = A2._fit_linear_listwise(X_tr_all, tr_out, l2=best_l2, loss_type="listnet")
        for f_in in uniq_folds:
            if f_in == f_out:
                continue
            tr_in = [(rr, al, qw) for qf, rr, al, qw in q_grps if qf != f_out and qf != f_in]
            inner_weights[(f_out, f_in)] = A2._fit_linear_listwise(X_tr_all, tr_in, l2=best_l2, loss_type="listnet")

    # Also frozen mean weights across the 5 outer folds (for production deployment parity check!)
    mean_w = np.mean([outer_weights[f] for f in uniq_folds], axis=0)

    out_luts: dict[str, dict[tuple[str, str, str], list[dict[str, Any]]]] = {f: {} for f in uniq_folds}
    in_luts: dict[str, dict[tuple[str, str, str], list[dict[str, Any]]]] = {f: {} for f in uniq_folds}
    frozen_luts: dict[str, dict[tuple[str, str, str], list[dict[str, Any]]]] = {f: {} for f in uniq_folds}

    for cond in ("base", "3a", "3b"):
        sub = sub_by_cond[cond]
        X_c = np.nan_to_num(sub[list(feat_cols)].to_numpy(dtype=np.float64), nan=0.0)
        fc = sub["fold"].astype(str).to_numpy()
        ds_c = sub["dataset"].astype(str).to_numpy()
        mid_c = sub["molecule_id"].astype(str).to_numpy()
        ck_c = sub["comp_key"].astype(str).to_numpy()
        sn_c = sub["s_neural_virt"].to_numpy(dtype=np.float64)
        ps_c = sub["ps_modcos"].to_numpy(dtype=np.float64)
        bps_c = sub["batch_ps_modcos"].to_numpy(dtype=np.float64)

        sc_out = np.zeros(len(sub), dtype=np.float64)
        sc_frz = X_c @ mean_w
        for f_out in uniq_folds:
            m_te = fc == f_out
            if m_te.any():
                sc_out[m_te] = X_c[m_te] @ outer_weights[f_out]

        for f_out in uniq_folds:
            te_r = np.flatnonzero(fc == f_out)
            if len(te_r):
                df_te = pd.DataFrame({
                    "ds": ds_c[te_r], "mid": mid_c[te_r], "ck": ck_c[te_r],
                    "sc": sc_out[te_r], "sn": sn_c[te_r], "ps": ps_c[te_r], "bps": bps_c[te_r],
                }).sort_values(["ds", "mid", "sc"], ascending=[True, True, False], kind="mergesort")
                for (dk, mk), grp in df_te.groupby(["ds", "mid"], sort=False):
                    out_luts[f_out][(cond, str(dk), str(mk))] = [
                        {"comp_key": str(r.ck), "score_p2_oof": float(r.sc), "s_neural_virt": float(r.sn), "ps_modcos": float(r.ps), "batch_ps_modcos": float(r.bps)}
                        for r in grp.itertuples(index=False)
                    ]
                df_fr = pd.DataFrame({
                    "ds": ds_c[te_r], "mid": mid_c[te_r], "ck": ck_c[te_r],
                    "sc": sc_frz[te_r], "sn": sn_c[te_r], "ps": ps_c[te_r], "bps": bps_c[te_r],
                }).sort_values(["ds", "mid", "sc"], ascending=[True, True, False], kind="mergesort")
                for (dk, mk), grp in df_fr.groupby(["ds", "mid"], sort=False):
                    frozen_luts[f_out][(cond, str(dk), str(mk))] = [
                        {"comp_key": str(r.ck), "score_p2_oof": float(r.sc), "s_neural_virt": float(r.sn), "ps_modcos": float(r.ps), "batch_ps_modcos": float(r.bps)}
                        for r in grp.itertuples(index=False)
                    ]
            tr_r = np.flatnonzero(fc != f_out)
            if len(tr_r):
                sc_in = np.zeros(len(tr_r), dtype=np.float64)
                fc_tr = fc[tr_r]
                for f_in in uniq_folds:
                    if f_in == f_out:
                        continue
                    loc = np.flatnonzero(fc_tr == f_in)
                    if len(loc):
                        sc_in[loc] = X_c[tr_r[loc]] @ inner_weights[(f_out, f_in)]
                df_tr = pd.DataFrame({
                    "ds": ds_c[tr_r], "mid": mid_c[tr_r], "ck": ck_c[tr_r],
                    "sc": sc_in, "sn": sn_c[tr_r], "ps": ps_c[tr_r], "bps": bps_c[tr_r],
                }).sort_values(["ds", "mid", "sc"], ascending=[True, True, False], kind="mergesort")
                for (dk, mk), grp in df_tr.groupby(["ds", "mid"], sort=False):
                    in_luts[f_out][(cond, str(dk), str(mk))] = [
                        {"comp_key": str(r.ck), "score_p2_oof": float(r.sc), "s_neural_virt": float(r.sn), "ps_modcos": float(r.ps), "batch_ps_modcos": float(r.bps)}
                        for r in grp.itertuples(index=False)
                    ]

    log(f"Built double-nested scorer LUTs ({len(feat_cols)} feats, w_3b={w_3b}) in {time.time() - t0:.1f}s; picked_l2={picked_l2}")
    return {
        "out_luts": out_luts,
        "in_luts": in_luts,
        "frozen_luts": frozen_luts,
        "outer_weights": {f: [round(float(x), 5) for x in w.tolist()] for f, w in outer_weights.items()},
        "mean_weights": {c: round(float(v), 5) for c, v in zip(feat_cols, mean_w.tolist())},
        "picked_l2": picked_l2,
    }


def main() -> int:
    t0 = time.time()
    ctx = W26C_S1.load_w24b_eval_context()
    obs = ctx["obs"]
    bd = ctx["bd"]
    m7_weights = ctx["m7_weights"]
    uniq_folds = ctx["uniq_folds"]
    luts_w24b = ctx["w24b_sys"]["regime_blind_oof"]

    db_rich = W27A_S1.build_rich_db_channel_luts()
    db_ch = db_rich["db_ch_luts"]

    top25_u2 = pd.read_parquet(W27A_S1.W24B_TOP25_PQ)
    w24b_neural_raw = pd.read_parquet(W27A_S1.W24B_NEURAL_PQ)
    db_anc = PU.build_db_neural_anchors()
    w24b_neural = W20C_E._attach_db_aligned_score(w24b_neural_raw, db_anc["anchors"], db_anc["cv2_cfg"])
    v_rich = B3.build_virtual_rich_lookup(top25_u2, w24b_neural)
    sub_by_cond = A2.build_armA_feature_tables(top25_u2, w24b_neural, db_anc["db_max_cv2"])

    # Reference W26C arrays on W24B scorer
    w24b_out_cache = B3.build_rich_obs_cache(obs, bd, luts_w24b["out_luts"], db_ch, v_rich, is_in_lut=False)
    w24b_in_caches = {f: B3.build_rich_obs_cache(obs, bd, luts_w24b["in_luts"], db_ch, v_rich, is_in_lut=True, fold_for_in=f) for f in uniq_folds}
    w24b_np3a = B3.build_rich_np_cache(bd["np_c3"]["np_3a"], "3a", luts_w24b["out_luts"], db_ch, v_rich)
    w24b_np3b = B3.build_rich_np_cache(bd["np_c3"]["np_3b"], "3b", luts_w24b["out_luts"], db_ch, v_rich)

    all_idx = np.arange(len(obs), dtype=np.int64)
    base_mrr = bd["base_mrr"]
    base_r1 = bd["base_r1"]
    strata = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    ds_arr = np.asarray([str(o["dataset"]) for o in obs], dtype=object)

    p_t30 = {"allow_r1": True, "r1_lib_gate": 0.60, "tau1": 3.0, "delta_r2": 2.0, "delta_r3": 0.5, "delta_tail": 0.5, "k_max": 25, "mkey": "cv2"}
    p_t20 = {"allow_r1": True, "r1_lib_gate": 0.60, "tau1": 2.0, "delta_r2": 2.0, "delta_r3": 0.5, "delta_tail": 0.5, "k_max": 25, "mkey": "cv2"}
    p_k1 = {"allow_r1": False, "delta_r2": 2.0, "delta_r3": 0.5, "delta_tail": 0.5, "k_max": 25, "mkey": "cv2"}

    ref_t30_out, _, _, _ = B3.eval_cache_slice(w24b_out_cache, all_idx, B3.place_sufmax_v2, p_t30)
    ref_t20_out, _, _, _ = B3.eval_cache_slice(w24b_out_cache, all_idx, B3.place_sufmax_v2, p_t20)
    ref_t20_in_w24b = {f: B3.eval_cache_slice(w24b_in_caches[f], all_idx, B3.place_sufmax_v2, p_t20)[0] for f in uniq_folds}
    ref_t20_np3a = B3.eval_np_by_fold(w24b_np3a, B3.place_sufmax_v2, {f: p_t20 for f in uniq_folds})
    ref_t20_np3b = B3.eval_np_by_fold(w24b_np3b, B3.place_sufmax_v2, {f: p_t20 for f in uniq_folds})

    # Build double-nested Arm A winner: C1_centered_3a_only!
    c1_sys = build_double_nested_scorer_luts(sub_by_cond, C1_FEAT_COLS, uniq_folds, w_3b=0.0)
    log("Building rich caches for C1_centered_3a_only (out + 5 inner folds + NP)...")
    c1_out_cache = B3.build_rich_obs_cache(obs, bd, c1_sys["out_luts"], db_ch, v_rich, is_in_lut=False)
    c1_in_caches = {f: B3.build_rich_obs_cache(obs, bd, c1_sys["in_luts"], db_ch, v_rich, is_in_lut=True, fold_for_in=f) for f in uniq_folds}
    c1_np3a = B3.build_rich_np_cache(bd["np_c3"]["np_3a"], "3a", c1_sys["out_luts"], db_ch, v_rich)
    c1_np3b = B3.build_rich_np_cache(bd["np_c3"]["np_3b"], "3b", c1_sys["out_luts"], db_ch, v_rich)

    # Inner ref for C1 (use exact w24b_t20 inner ref so inner C2B/Ev/C1 gates guard against ANY regression vs w26c_t20!)
    def _log_row(r: Mapping[str, Any]) -> None:
        log(
            f"  {r['name']:30s} | m7={r['m7']:.5f} (d_t30={r['d_vs_t30']:+.5f} d_t20={r['d_vs_t20']:+.5f}) | "
            f"Ev={r['Ev_vs_t20']:+.5f} TB={r['TB_vs_t20']:+.5f} C1={r['C1_vs_t20']:+.5f} C2B={r['C2B_vs_t20']:+.5f} "
            f"C3A={r['C3A_vs_t20']:+.5f} C3B={r['C3B_vs_t20']:+.5f} | "
            f"NP3A={r['d_NP3A_vs_t20']:+.5f} NP3B={r['d_NP3B_vs_t20']:+.5f} | H1={r['h1_cnt']:2d} r1={r['n_r1']:3d}"
        )

    def _run_c1(name: str, grid: Sequence[dict[str, Any]]) -> dict[str, Any]:
        r = B3.run_strict_nested_oof_grid(
            name, grid, B3.place_sufmax_v2, p_t20,
            c1_out_cache, c1_in_caches, c1_np3a, c1_np3b,
            obs, ref_t20_out, ref_t20_in_w24b, ref_t30_out, ref_t20_np3a, ref_t20_np3b,
            base_mrr, base_r1, m7_weights, uniq_folds,
        )
        _log_row(r)
        return r

    results = []
    log("\n=== Arm C Strict Double-Nested 5-Fold OOF Sweep (`C1_centered_3a_only` + `sufmax_v2`) ===")

    # Baseline Arm A only on w26c_t30, w26c_t20, w26c_k1
    results.append(_run_c1("ArmA_C1_w26c_t30_fixed", [p_t30]))
    results.append(_run_c1("ArmA_C1_w26c_t20_fixed", [p_t20]))
    results.append(_run_c1("ArmA_C1_w26c_k1_fixed", [p_k1]))

    # --- TIER-0 JOINT CANDIDATES (ZERO LINES OUTSIDE `mass_vnp.py`!) ---
    # 1. C1 + gap_p2 at R1 (1 new placement param!)
    g_gap = [
        {**p_t20, "a_gap": ag, "tau1": t1}
        for ag in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8)
        for t1 in (2.0, 2.5, 3.0, 3.5, 4.0)
    ]
    results.append(_run_c1("C_T0_gap_OOF", g_gap))

    # 2. C1 + npar at R1 (1 new placement param!)
    g_np = [
        {**p_t20, "a_np": an, "tau1": t1}
        for an in (0.0, 0.5, 0.8, 1.0, 1.25, 1.5)
        for t1 in (2.0, 2.5, 3.0, 3.5, 4.0)
    ]
    results.append(_run_c1("C_T0_npar_OOF", g_np))

    # 3. C1 + gap_p2 + npar at R1 (2 new placement params!)
    g_gn = [
        {**p_t20, "a_gap": ag, "a_np": an, "tau1": t1}
        for ag in (0.0, 0.2, 0.3, 0.4, 0.5)
        for an in (0.0, 0.4, 0.8, 1.2)
        for t1 in (2.0, 2.5, 3.0, 3.5, 4.0, 4.5)
    ]
    results.append(_run_c1("C_T0_gap_npar_OOF", g_gn))

    # 4. C1 + gap_p2 + score_p2 (capped, higher tau1!)
    g_gp = [
        {**p_t20, "a_gap": ag, "a_p2": ap, "tau1": t1}
        for ag in (0.0, 0.2, 0.4)
        for ap in (0.0, 0.2, 0.4, 0.6)
        for t1 in (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)
    ]
    results.append(_run_c1("C_T0_gap_scorep2_OOF", g_gp))

    # 5. C1 + Tier-0 matched gf05 / fi10 + gap_p2!
    g_gf_gap = [
        {**p_t20, "mkey": mk, "a_gap": ag, "tau1": t1}
        for mk in ("cv2", "t0_fi05", "t0_fi10", "t0_gf05")
        for ag in (0.0, 0.2, 0.3, 0.4, 0.5)
        for t1 in (1.5, 2.0, 2.5, 3.0, 3.5)
    ]
    results.append(_run_c1("C_T0_g2fi_gap_OOF", g_gf_gap))

    # 6. C1 + Tier-0 matched gf05 + gap_p2 + npar!
    g_gf_gn = [
        {**p_t20, "mkey": mk, "a_gap": ag, "a_np": an, "tau1": t1}
        for mk in ("cv2", "t0_gf05", "t0_fi10")
        for ag in (0.2, 0.3, 0.4)
        for an in (0.0, 0.5, 1.0)
        for t1 in (2.0, 2.5, 3.0, 3.5, 4.0)
    ]
    results.append(_run_c1("C_T0_g2fi_gap_npar_OOF", g_gf_gn))

    # 7. C1 + gap_p2 + npar + multiR1 (r1_max=2)!
    g_gn_m2 = [
        {**p_t20, "a_gap": ag, "a_np": an, "tau1": t1, "r1_max": 2, "tau1_2nd": t1 + dt2}
        for ag in (0.2, 0.3, 0.4)
        for an in (0.0, 0.5, 1.0)
        for t1 in (2.0, 2.5, 3.0, 3.5)
        for dt2 in (0.0, 0.5)
    ]
    results.append(_run_c1("C_T0_gap_npar_mR1_OOF", g_gn_m2))

    # 8. C1 + gap_p2 + npar + Ranks 2..25 threshold optimization!
    g_gn_tail = [
        {**p_t20, "a_gap": ag, "a_np": an, "tau1": t1, "delta_r2": d2, "delta_r3": dt, "delta_tail": dt}
        for ag in (0.2, 0.3, 0.4)
        for an in (0.0, 0.5, 1.0)
        for t1 in (2.5, 3.0, 3.5)
        for d2 in (1.5, 2.0)
        for dt in (0.25, 0.5)
    ]
    results.append(_run_c1("C_T0_gap_npar_tail_OOF", g_gn_tail))

    # 9. Strict KEEP1 Twin (Tier-0, allow_r1=False!)
    g_k1_t0 = [
        {**p_k1, "mkey": mk, "delta_r2": d2, "delta_r3": dt, "delta_tail": dt}
        for mk in ("cv2", "t0_fi05", "t0_fi10", "t0_gf05")
        for d2 in (1.0, 1.5, 2.0, 2.5)
        for dt in (0.25, 0.5, 0.75)
    ]
    results.append(_run_c1("C_T0_KEEP1_OOF", g_k1_t0))

    # --- TIER-1 JOINT CANDIDATES (with DB AnaCross cache save in prod_scorer.py; still 0 lines in stage.py/fusion.py!) ---
    # 10. C1 + Tier-1 matched ana050_gf05 (no gap/npar)
    g_t1_agf = [
        {**p_t20, "mkey": "ana050_gf05", "tau1": t1, "delta_r2": d2, "delta_r3": dt, "delta_tail": dt}
        for t1 in (1.5, 2.0, 2.5, 3.0)
        for d2 in (1.5, 2.0, 2.5)
        for dt in (0.25, 0.5, 0.75)
    ]
    results.append(_run_c1("C_T1_ana050_gf05_OOF", g_t1_agf))

    # 11. C1 + Tier-1 matched ana050_gf05 + gap_p2!
    g_t1_gap = [
        {**p_t20, "mkey": "ana050_gf05", "a_gap": ag, "tau1": t1, "delta_r2": d2, "delta_r3": dt, "delta_tail": dt}
        for ag in (0.0, 0.2, 0.3, 0.4, 0.5)
        for t1 in (2.0, 2.5, 3.0, 3.5)
        for d2 in (2.0, 2.5)
        for dt in (0.5, 0.75)
    ]
    results.append(_run_c1("C_T1_ana050_gf05_gap_OOF", g_t1_gap))

    # 12. C1 + Tier-1 matched ana050_gf05 + gap_p2 + npar!
    g_t1_gn = [
        {**p_t20, "mkey": "ana050_gf05", "a_gap": ag, "a_np": an, "tau1": t1, "delta_r2": 2.5, "delta_r3": 0.5, "delta_tail": 0.5}
        for ag in (0.0, 0.2, 0.3, 0.4)
        for an in (0.0, 0.5, 1.0)
        for t1 in (2.0, 2.5, 3.0, 3.5, 4.0)
    ]
    results.append(_run_c1("C_T1_ana050_gf05_gn_OOF", g_t1_gn))

    # Print picked fold parameters & run explicit tau1 cliff audits for clean frozen majority candidates!
    log("\n=== Picked Fold Parameters for Top Zero-H1 Arm C Winners ===")
    safe = [r for r in results if r["h1_cnt"] == 0 and r["Ev_vs_base"] >= -0.0002 and r["TB_vs_t20"] >= -1e-9 and r["C1_vs_t20"] >= -0.0002]
    safe.sort(key=lambda x: x["d_vs_t20"], reverse=True)
    for r in safe[:10]:
        _log_row(r)
        p_summary = {f: {k: v for k, v in p.items() if k not in ("allow_r1", "r1_lib_gate", "k_max")} for f, p in r["picked"].items()}
        log(f"    picked: {p_summary}")

    # Explicit tau1 cliff audit on clean frozen operating points (using C1 outer OOF scores!)
    log("\n=== Explicit `tau1` Cliff-Safety Audit on Clean Arm C Operating Points ===")
    cliff_specs = [
        ("T0_C1_gap03", {**p_t20, "a_gap": 0.3}),
        ("T0_C1_gap04", {**p_t20, "a_gap": 0.4}),
        ("T0_C1_gap03_np05", {**p_t20, "a_gap": 0.3, "a_np": 0.5}),
        ("T0_C1_gap03_np08", {**p_t20, "a_gap": 0.3, "a_np": 0.8}),
        ("T0_C1_gf05_gap03", {**p_t20, "mkey": "t0_gf05", "a_gap": 0.3}),
        ("T0_C1_gf05_gap03_np05", {**p_t20, "mkey": "t0_gf05", "a_gap": 0.3, "a_np": 0.5}),
        ("T1_C1_ana050_gf05", {**p_t20, "mkey": "ana050_gf05", "delta_r2": 2.5, "delta_r3": 0.5, "delta_tail": 0.5}),
        ("T1_C1_ana050_gf05_gap03", {**p_t20, "mkey": "ana050_gf05", "a_gap": 0.3, "delta_r2": 2.5, "delta_r3": 0.5, "delta_tail": 0.5}),
    ]
    cliff_out: dict[str, list[dict[str, Any]]] = {}
    for cname, base_p in cliff_specs:
        log(f"\n  --- Cliff curve: {cname} ---")
        rows_c = []
        for t1 in (1.5, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 4.0, 4.5):
            prm = {**base_p, "tau1": t1}
            mrr, r1, n_ins, n_r1 = B3.eval_cache_slice(c1_out_cache, all_idx, B3.place_sufmax_v2, prm)
            met20 = W26C_S2.quick_metrics_vs_ref(mrr, ref_t20_out, base_mrr, r1, base_r1, strata, ds_arr, m7_weights)
            h1_cnt = int(np.sum(base_r1 & (~r1)))
            np3a = B3.eval_np_by_fold(c1_np3a, B3.place_sufmax_v2, {f: prm for f in uniq_folds})
            np3b = B3.eval_np_by_fold(c1_np3b, B3.place_sufmax_v2, {f: prm for f in uniq_folds})
            row = {
                "tau1": t1, "m7": round(met20["m7"], 5), "d_t20": round(met20["d_vs_ref"], 5),
                "h1_cnt": h1_cnt, "n_r1": n_r1,
                "Ev": round(met20["ev_vs_ref"], 5), "TB": round(met20["tb_vs_ref"], 5),
                "C1": round(met20["c1_vs_ref"], 5), "C2B": round(met20["c2b_vs_ref"], 5),
                "C3A": round(met20["c3a_vs_ref"], 5), "C3B": round(met20["c3b_vs_ref"], 5),
                "NP3A": round(float(np3a.mean() - ref_t20_np3a.mean()), 5),
                "NP3B": round(float(np3b.mean() - ref_t20_np3b.mean()), 5),
            }
            rows_c.append(row)
            log(
                f"    tau1={t1:4.2f} | m7={row['m7']:.5f} (d_t20={row['d_t20']:+.5f}) | H1={h1_cnt:2d} r1={n_r1:3d} | "
                f"Ev={row['Ev']:+.5f} TB={row['TB']:+.5f} C1={row['C1']:+.5f} C2B={row['C2B']:+.5f} "
                f"C3A={row['C3A']:+.5f} C3B={row['C3B']:+.5f} | NP3A={row['NP3A']:+.5f} NP3B={row['NP3B']:+.5f}"
            )
        cliff_out[cname] = rows_c

    out_p = RES_DIR / "step4_armC_joint_oof.json"
    out_p.write_text(
        json.dumps({
            "c1_mean_weights": c1_sys["mean_weights"],
            "c1_picked_l2": c1_sys["picked_l2"],
            "results": results,
            "cliff_curves": cliff_out,
            "elapsed_s": round(time.time() - t0, 1),
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    log(f"\nSaved {out_p} in {round(time.time() - t0, 1)}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
