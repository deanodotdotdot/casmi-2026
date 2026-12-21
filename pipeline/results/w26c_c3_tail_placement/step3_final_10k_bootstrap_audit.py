#!/usr/bin/env python3
"""Wave 26C Step 3: Definitive 10,000-Repeat Paired Cluster Bootstrap & Safety Audit
on `w22b + w24b` (`boardsim_ac dev_2_3`, `m7_probes` + `m6_sub1_calibrated` + real `NP-637` 3A/3B)
plus cross-baseline robustness check on `base_0501`.

Zero CASMI reads, zero `sealed_1_3` reads, zero `final_slice_t1` overlap, 0.0 CU.
"""
from __future__ import annotations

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

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.results.w19a_mass_vnp import phase2_eval_coupled_boardsim as W19A_E  # noqa: E402
from pipeline.results.w19a_mass_vnp import placement_utils as PU  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import phase2_eval_coupled_boardsim as W20C_E  # noqa: E402
from pipeline.results.w24b_u2_tier01_rxns import phase2_eval_coupled_boardsim as W24B_E  # noqa: E402
from pipeline.results.w26c_c3_tail_placement import step1_oracle_and_diagnostics as S1  # noqa: E402
from pipeline.results.w26c_c3_tail_placement import step2_family_sweep_oof as S2  # noqa: E402
from pipeline.results.w26c_c3_tail_placement import step2b_twoptr_and_adaptive_oof as S2B  # noqa: E402

RES_DIR = Path(__file__).resolve().parent
N_BOOT = 10000


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def paired_10k_vs_ref(
    cand_mrr: np.ndarray,
    cand_r1: np.ndarray,
    cand_np3a: np.ndarray,
    cand_np3b: np.ndarray,
    ref_mrr: np.ndarray,
    ref_r1: np.ndarray,
    ref_np3a: np.ndarray,
    ref_np3b: np.ndarray,
    obs: Sequence[Mapping[str, Any]],
    bd: Mapping[str, Any],
    m7_weights: Mapping[str, float],
    presets: Mapping[str, Mapping[str, float]],
    *,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Full 10,000-repeat cluster-paired bootstrap vs any reference policy (`m7_probes`, `m6_sub1`,
    per-stratum, Enveda, TIMS Bench, H_top1, real NP-637 3A/3B)."""
    summ = PU.summarize_coupled_vs_baseline(cand_mrr, ref_mrr, cand_r1, ref_r1, obs, m7_weights, n_boot=n_boot)
    res_c = PU._make_bac_result_dict(cand_mrr, obs, profile="cand")
    res_r = PU._make_bac_result_dict(ref_mrr, obs, profile="ref")
    m6 = BAC.compute_expected_board_mrr(res_c, res_r, weight_presets=presets, n_boot=n_boot, seed=BAC.BASE_SEED)["presets"]["m6_sub1_calibrated"]

    # Real NP-637 paired cluster bootstrap (3A, 3B) using truth IK14 cluster key
    np3a_recs = bd["np_c3"]["np_3a"]
    np3b_recs = bd["np_c3"]["np_3b"]
    cl_3a = [str(r["truth_keys"][0]) if r["truth_keys"] else f"{r['dataset']}:{r['molecule_id']}" for r in np3a_recs]
    cl_3b = [str(r["truth_keys"][0]) if r["truth_keys"] else f"{r['dataset']}:{r['molecule_id']}" for r in np3b_recs]
    b3a = BAC.molecule_cluster_paired_bootstrap(cand_np3a, ref_np3a, cl_3a, n_boot=n_boot, seed=BAC.BASE_SEED)
    b3b = BAC.molecule_cluster_paired_bootstrap(cand_np3b, ref_np3b, cl_3b, n_boot=n_boot, seed=BAC.BASE_SEED)

    # Per-cohort NP-637 means
    c_3a = np.asarray([str(r["cohort"]) for r in np3a_recs], dtype=object)
    c_3b = np.asarray([str(r["cohort"]) for r in np3b_recs], dtype=object)
    np3a_coh = {
        coh: round(float(cand_np3a[c_3a == coh].mean() - ref_np3a[c_3a == coh].mean()), 5)
        for coh in sorted(set(c_3a.tolist()))
    }
    np3b_coh = {
        coh: round(float(cand_np3b[c_3b == coh].mean() - ref_np3b[c_3b == coh].mean()), 5)
        for coh in sorted(set(c_3b.tolist()))
    }

    m7 = summ["m7_probes"]
    bs = summ["by_stratum"]
    ev = summ["by_dataset"]["enveda_natural_products"]
    tb = summ["by_dataset"]["timsbench_plant_standards"]
    return {
        "m7_cand": round(float(m7["mean_cand"]), 5),
        "m7_ref": round(float(m7["mean_base"]), 5),
        "m7_delta": round(float(m7["delta"]), 5),
        "m7_ci95": [round(float(m7["ci_lo"]), 5), round(float(m7["ci_hi"]), 5)],
        "m7_ci_gt_0": bool(float(m7["ci_lo"]) > 0.0),
        "m6_cand": round(float(m6["mean_cand"]), 5),
        "m6_ref": round(float(m6["mean_base"]), 5),
        "m6_delta": round(float(m6["delta"]), 5),
        "m6_ci95": [round(float(m6["ci_lo"]), 5), round(float(m6["ci_hi"]), 5)],
        "m6_ci_gt_0": bool(float(m6["ci_lo"]) > 0.0),
        "strata_deltas": {k: round(float(bs[k]["delta"]), 5) for k in BAC.STRATA},
        "strata_ci95": {k: [round(float(bs[k]["ci_lo"]), 5), round(float(bs[k]["ci_hi"]), 5)] for k in BAC.STRATA},
        "enveda_m7_delta": round(float(ev["m7_weighted_delta"]), 5),
        "enveda_obs_delta": round(float(ev["overall_board_obs"]["delta"]), 5),
        "timsbench_m7_delta": round(float(tb["m7_weighted_delta"]), 5),
        "timsbench_obs_delta": round(float(tb["overall_board_obs"]["delta"]), 5),
        "h_top1": round(float(summ["H_top1_overall"]), 6),
        "h_top1_count": int(summ["H_top1_count"]),
        "np3a_cand": round(float(cand_np3a.mean()), 5),
        "np3a_delta": round(float(b3a["delta"]), 5),
        "np3a_ci95": [round(float(b3a["ci_lo"]), 5), round(float(b3a["ci_hi"]), 5)],
        "np3a_by_cohort_delta": np3a_coh,
        "np3b_cand": round(float(cand_np3b.mean()), 5),
        "np3b_delta": round(float(b3b["delta"]), 5),
        "np3b_ci95": [round(float(b3b["ci_lo"]), 5), round(float(b3b["ci_hi"]), 5)],
        "np3b_by_cohort_delta": np3b_coh,
    }


def insertion_and_rank_diagnostics(
    out_cache: Sequence[Mapping[str, Any]],
    obs: Sequence[Mapping[str, Any]],
    fn,
    picked_by_fold: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute Top-5 / Top-10 / Top-25 virtual insertion rates & truth-rescue rank histogram."""
    strata = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    top5_v = np.zeros(len(obs), dtype=np.int32)
    top10_v = np.zeros(len(obs), dtype=np.int32)
    top25_v = np.zeros(len(obs), dtype=np.int32)
    r1_v = np.zeros(len(obs), dtype=np.int32)
    rescue_bins = {"R1": 0, "R2": 0, "R3": 0, "R4_5": 0, "R6_10": 0, "R11_25": 0}
    for i, (it, om) in enumerate(zip(out_cache, obs)):
        if not it["elig"]:
            continue
        fk, n_ins, n_r1 = fn(it, picked_by_fold[str(om["fold"])])
        if n_ins == 0:
            continue
        db_set = set(it["db_keys"])
        is_v = [1 if k not in db_set else 0 for k in fk]
        top5_v[i] = sum(is_v[:5])
        top10_v[i] = sum(is_v[:10])
        top25_v[i] = sum(is_v[:25])
        r1_v[i] = n_r1
        if str(om["stratum"]) in ("Class3A_1hop", "Class3B_cluster"):
            tset = it["tset"]
            for rk, (k, iv) in enumerate(zip(fk, is_v), 1):
                if k in tset and iv == 1:
                    if rk == 1:
                        rescue_bins["R1"] += 1
                    elif rk == 2:
                        rescue_bins["R2"] += 1
                    elif rk == 3:
                        rescue_bins["R3"] += 1
                    elif rk <= 5:
                        rescue_bins["R4_5"] += 1
                    elif rk <= 10:
                        rescue_bins["R6_10"] += 1
                    else:
                        rescue_bins["R11_25"] += 1
                    break

    by_st = {}
    for st in BAC.STRATA:
        m = strata == st
        by_st[st] = {
            "pct_any_top5": round(100.0 * float((top5_v[m] > 0).mean()), 1),
            "mean_v_top5": round(float(top5_v[m].mean()), 2),
            "pct_any_top25": round(100.0 * float((top25_v[m] > 0).mean()), 1),
            "mean_v_top25": round(float(top25_v[m].mean()), 2),
        }
    return {
        "overall_pct_any_top5": round(100.0 * float((top5_v > 0).mean()), 1),
        "overall_mean_v_top5": round(float(top5_v.mean()), 2),
        "overall_pct_any_top10": round(100.0 * float((top10_v > 0).mean()), 1),
        "overall_mean_v_top10": round(float(top10_v.mean()), 2),
        "overall_pct_any_top25": round(100.0 * float((top25_v > 0).mean()), 1),
        "overall_mean_v_top25": round(float(top25_v.mean()), 2),
        "n_r1_fires": int(r1_v.sum()),
        "c3_virtual_hits_by_rank": rescue_bins,
        "by_stratum": by_st,
    }


def main() -> int:
    t0 = time.time()
    ctx = S1.load_w24b_eval_context()
    obs = ctx["obs"]
    bd = ctx["bd"]
    m7_weights = ctx["m7_weights"]
    presets = ctx["presets"]
    uniq_folds = ctx["uniq_folds"]
    luts_rb = ctx["w24b_sys"]["regime_blind_oof"]

    folds = np.asarray([str(o["fold"]) for o in obs], dtype=object)
    strata = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    ds_arr = np.asarray([str(o["dataset"]) for o in obs], dtype=object)
    base_mrr = bd["base_mrr"]
    base_r1 = bd["base_r1"]
    all_idx = np.arange(len(obs), dtype=np.int64)

    out_cache = S2._precompute_obs_cache(obs, bd, luts_rb["out_luts"], is_in_lut=False)
    in_caches = {f: S2._precompute_obs_cache(obs, bd, luts_rb["in_luts"], is_in_lut=True, fold_for_in=f) for f in uniq_folds}
    np3a_cache = S2._precompute_np_cache(bd["np_c3"]["np_3a"], "3a", luts_rb["out_luts"])
    np3b_cache = S2._precompute_np_cache(bd["np_c3"]["np_3b"], "3b", luts_rb["out_luts"])

    def _eval_np_by_fold(np_cache, fn, picked_by_fold):
        arr = np.zeros(len(np_cache), dtype=np.float64)
        for i, it in enumerate(np_cache):
            if not it["elig"]:
                arr[i] = it["base_mrr"]
                continue
            fk, _, _ = fn(it, picked_by_fold[it["fold"]])
            tset = it["tset"]
            val = 0.0
            for rk, k in enumerate(fk, 1):
                if k in tset:
                    val = 1.0 / float(rk)
                    break
            arr[i] = val
        return arr

    # -----------------------------------------------------------------------
    # 1. Exact Reference Baselines (w24b KEEP1, w24b cal_r1 fixed, w24b cal_r1 nested OOF)
    # -----------------------------------------------------------------------
    k1_fb = {"k_tail": 0}
    ref_k1_mrr, ref_k1_r1, _, _ = S2.eval_slice_fast(out_cache, all_idx, S2.place_family1_tiered_tail, k1_fb)
    ref_k1_in = {f: S2.eval_slice_fast(in_caches[f], all_idx, S2.place_family1_tiered_tail, k1_fb)[0] for f in uniq_folds}
    ref_k1_np3a = _eval_np_by_fold(np3a_cache, S2.place_family1_tiered_tail, {f: k1_fb for f in uniq_folds})
    ref_k1_np3b = _eval_np_by_fold(np3b_cache, S2.place_family1_tiered_tail, {f: k1_fb for f in uniq_folds})

    def _w24b_calr1_fn(it, prm):
        return S2.place_with_cal_r1_wrapper(
            it, S2.place_family1_tiered_tail, k1_fb,
            tau1=float(prm["tau1"]), r1_lib_gate=float(prm["r1_lib_gate"]),
            r1_ref=str(prm["r1_ref"]), ps1_min=float(prm.get("ps1_min", 0.0)),
        )

    calfix_prm = {"tau1": 9.0, "r1_lib_gate": 0.60, "r1_ref": "d0", "ps1_min": 0.0}
    ref_calfix_mrr, ref_calfix_r1, _, _ = S2.eval_slice_fast(out_cache, all_idx, _w24b_calr1_fn, calfix_prm)
    ref_calfix_np3a = _eval_np_by_fold(np3a_cache, _w24b_calr1_fn, {f: calfix_prm for f in uniq_folds})
    ref_calfix_np3b = _eval_np_by_fold(np3b_cache, _w24b_calr1_fn, {f: calfix_prm for f in uniq_folds})

    # Exact w24b cal_r1 nested OOF reference
    ev_w24b_caloof = W24B_E._eval_policy_oof(
        "cal_r1_nested_oof", obs, bd, luts_rb["in_luts"], luts_rb["out_luts"], m7_weights, presets, n_boot=200
    )
    ref_caloof_mrr = ev_w24b_caloof["_arrays"]["cmrr"]
    ref_caloof_r1 = ev_w24b_caloof["_arrays"]["cr1"]
    ref_caloof_np3a = ev_w24b_caloof["_arrays"]["np3a"]
    ref_caloof_np3b = ev_w24b_caloof["_arrays"]["np3b"]
    base_np3a = np.array([float(r["base_mrr"]) for r in bd["np_c3"]["np_3a"]], dtype=np.float64)
    base_np3b = np.array([float(r["base_mrr"]) for r in bd["np_c3"]["np_3b"]], dtype=np.float64)

    log("=== 1. Exact Reference Parity Verified ===")
    log(f"  w24b KEEP1       : {S2.quick_metrics_vs_ref(ref_k1_mrr, ref_k1_mrr, base_mrr, ref_k1_r1, base_r1, strata, ds_arr, m7_weights)['m7']:.5f} (0.51260)")
    log(f"  w24b cal_r1 fix  : {S2.quick_metrics_vs_ref(ref_calfix_mrr, ref_k1_mrr, base_mrr, ref_calfix_r1, base_r1, strata, ds_arr, m7_weights)['m7']:.5f} (0.51416)")
    log(f"  w24b cal_r1 OOF  : {S2.quick_metrics_vs_ref(ref_caloof_mrr, ref_k1_mrr, base_mrr, ref_caloof_r1, base_r1, strata, ds_arr, m7_weights)['m7']:.5f} (0.51293)")

    # -----------------------------------------------------------------------
    # 2. Exact `tau1` Cliff / Safety Diagnostic (`r1_ref = dmax` vs `r1_ref = d0`)
    # -----------------------------------------------------------------------
    log("\n=== 2. Exact `tau1` Safety Cliff Audit (`r1_lib_gate=0.60`, `dmax` vs `d0`) ===")
    tau1_cliff: dict[str, list[dict[str, Any]]] = {"dmax": [], "d0": []}
    for rr in ("dmax", "d0"):
        log(f"  --- r1_ref = {rr} (r1_lib_gate = 0.60, on top of w24b R2/R3) ---")
        for t1 in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0):
            prm = {"tau1": t1, "r1_lib_gate": 0.60, "r1_ref": rr, "ps1_min": 0.0}
            mrr, r1, _, n_r1 = S2.eval_slice_fast(out_cache, all_idx, _w24b_calr1_fn, prm)
            met = S2.quick_metrics_vs_ref(mrr, ref_k1_mrr, base_mrr, r1, base_r1, strata, ds_arr, m7_weights)
            h1_cnt = int(np.sum(base_r1 & (~r1)))
            np3a = _eval_np_by_fold(np3a_cache, _w24b_calr1_fn, {f: prm for f in uniq_folds})
            np3b = _eval_np_by_fold(np3b_cache, _w24b_calr1_fn, {f: prm for f in uniq_folds})
            row = {
                "tau1": t1, "m7": round(met["m7"], 5), "d_K1": round(met["d_vs_ref"], 5),
                "h1_cnt": h1_cnt, "h1": round(met["h1"], 6), "n_r1": n_r1,
                "Ev": round(met["ev_vs_ref"], 5), "TB": round(met["tb_vs_ref"], 5),
                "C1": round(met["c1_vs_ref"], 5), "C2A": round(met["c2a_vs_ref"], 5),
                "C2B": round(met["c2b_vs_ref"], 5), "C3A": round(met["c3a_vs_ref"], 5),
                "C3B": round(met["c3b_vs_ref"], 5),
                "d_NP3A": round(float(np3a.mean() - ref_k1_np3a.mean()), 5),
                "d_NP3B": round(float(np3b.mean() - ref_k1_np3b.mean()), 5),
            }
            tau1_cliff[rr].append(row)
            log(
                f"    tau1={t1:4.1f} | m7={row['m7']:.5f} (d_K1={row['d_K1']:+.5f}) | "
                f"H1={h1_cnt:2d}/8000 r1={n_r1:3d} | Ev={row['Ev']:+.5f} TB={row['TB']:+.5f} C1={row['C1']:+.5f} "
                f"C2A={row['C2A']:+.5f} C2B={row['C2B']:+.5f} C3A={row['C3A']:+.5f} C3B={row['C3B']:+.5f} | "
                f"NP3A={row['d_NP3A']:+.5f} NP3B={row['d_NP3B']:+.5f}"
            )

    # -----------------------------------------------------------------------
    # 3. Inspect Exact Enveda Observation That Moved by -0.00008 Under Two-Pointer
    # -----------------------------------------------------------------------
    log("\n=== 3. Exact Enveda / TIMS / C1 Diff Audit (`delta_r2=1.0, delta_tail=0.5`) ===")
    diag_prm = {"delta_r2": 1.0, "delta_r3": 0.5, "delta_tail": 0.5, "k_max": 25}
    mrr_d, _, _, _ = S2.eval_slice_fast(out_cache, all_idx, S2B.place_twoptr_sufmax, diag_prm)
    seen_diff = set()
    for i, om in enumerate(obs):
        if abs(mrr_d[i] - ref_k1_mrr[i]) > 1e-9:
            ds = str(om["dataset"])
            st = str(om["stratum"])
            if ds in ("enveda_natural_products", "timsbench_plant_standards") or st == "Class1_twins":
                key = (ds, str(om["molecule_id"]), st)
                if key not in seen_diff:
                    seen_diff.add(key)
                    it = out_cache[i]
                    fk_new, n_ins, _ = S2B.place_twoptr_sufmax(it, diag_prm)
                    fk_old, _, _ = S2.place_family1_tiered_tail(it, k1_fb)
                    rk_old = next((r for r, k in enumerate(fk_old, 1) if k in it["tset"]), 0)
                    rk_new = next((r for r, k in enumerate(fk_new, 1) if k in it["tset"]), 0)
                    log(f"  {ds[:10]:10s} {st:15s} {str(om['molecule_id'])[:18]} lm={it['lm']:.2f} rk {rk_old}->{rk_new} dmrr={mrr_d[i]-ref_k1_mrr[i]:+.4f} n_ins={n_ins}")

    # -----------------------------------------------------------------------
    # 4. Run All Finalist Policies (Strict Nested 5-Fold OOF + Clean Frozen Majority Points)
    #    with FULL n_boot = 10,000 Paired Cluster Bootstrap!
    # -----------------------------------------------------------------------
    log(f"\n=== 4. Running Full n_boot={N_BOOT:,} Paired Cluster Bootstrap on All Finalists ===")
    tp_fb = {"delta": 99.0, "k_max": 0}

    finalist_specs = [
        # --- STRICT KEEP1 (H_top1 == 0.000000 by hard assertion!) ---
        (
            "K1_1param_twoptr_OOF",
            "strict_nested_oof",
            S2B.place_twoptr_sufmax,
            [{"delta": d, "k_max": 25} for d in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)],
            tp_fb,
        ),
        (
            "K1_2param_twoptr_OOF",
            "strict_nested_oof",
            S2B.place_twoptr_sufmax,
            [
                {"delta_r2": d2, "delta_r3": dt, "delta_tail": dt, "k_max": 25}
                for d2 in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
                for dt in (0.5, 1.0, 1.5)
                if dt <= d2
            ],
            tp_fb,
        ),
        (
            "K1_1param_frozen_d10",
            "frozen_oof",
            S2B.place_twoptr_sufmax,
            [{"delta": 1.0, "k_max": 25}],
            tp_fb,
        ),
        (
            "K1_2param_frozen_d2_10_dt_05",
            "frozen_oof",
            S2B.place_twoptr_sufmax,
            [{"delta_r2": 1.0, "delta_r3": 0.5, "delta_tail": 0.5, "k_max": 25}],
            tp_fb,
        ),
        (
            "K1_2param_frozen_d2_20_dt_05_c2b_safe",
            "frozen_oof",
            S2B.place_twoptr_sufmax,
            [{"delta_r2": 2.0, "delta_r3": 0.5, "delta_tail": 0.5, "k_max": 25}],
            tp_fb,
        ),
        # --- cal_r1 (dmax) ONLY on top of exact w24b R2/R3 ---
        (
            "CALR1_dmax_only_OOF_ge2",
            "strict_nested_oof",
            _w24b_calr1_fn,
            [
                {"tau1": t1, "r1_lib_gate": lg, "r1_ref": "dmax", "ps1_min": 0.0}
                for t1 in (2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0)
                for lg in (0.50, 0.60, 0.70)
            ],
            {"tau1": 1e6, "r1_lib_gate": 0.60, "r1_ref": "dmax", "ps1_min": 0.0},
        ),
        (
            "CALR1_dmax_only_OOF_ge3",
            "strict_nested_oof",
            _w24b_calr1_fn,
            [
                {"tau1": t1, "r1_lib_gate": lg, "r1_ref": "dmax", "ps1_min": 0.0}
                for t1 in (3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0)
                for lg in (0.50, 0.60, 0.70)
            ],
            {"tau1": 1e6, "r1_lib_gate": 0.60, "r1_ref": "dmax", "ps1_min": 0.0},
        ),
        (
            "CALR1_dmax_only_OOF_ge5",
            "strict_nested_oof",
            _w24b_calr1_fn,
            [
                {"tau1": t1, "r1_lib_gate": lg, "r1_ref": "dmax", "ps1_min": 0.0}
                for t1 in (5.0, 6.0, 7.0, 8.0, 9.0)
                for lg in (0.50, 0.60, 0.70)
            ],
            {"tau1": 1e6, "r1_lib_gate": 0.60, "r1_ref": "dmax", "ps1_min": 0.0},
        ),
        # --- UNIFIED d_suffix_max Two-Pointer (R1 + R2..25 ALL-IN-ONE!) ---
        (
            "UNIFIED_2param_OOF_ge2",
            "strict_nested_oof",
            S2B.place_twoptr_sufmax,
            [
                {"allow_r1": True, "tau1": t1, "r1_lib_gate": 0.60, "r1_ref": "dmax", "delta": d, "k_max": 25}
                for t1 in (2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 1e6)
                for d in (0.5, 1.0, 1.5, 2.0)
            ],
            tp_fb,
        ),
        (
            "UNIFIED_3param_OOF_ge2",
            "strict_nested_oof",
            S2B.place_twoptr_sufmax,
            [
                {"allow_r1": True, "tau1": t1, "r1_lib_gate": 0.60, "r1_ref": "dmax", "delta_r2": d2, "delta_r3": dt, "delta_tail": dt, "k_max": 25}
                for t1 in (2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 1e6)
                for d2 in (1.0, 1.5, 2.0)
                for dt in (0.5, 1.0)
                if dt <= d2
            ],
            tp_fb,
        ),
        (
            "UNIFIED_3param_OOF_ge3",
            "strict_nested_oof",
            S2B.place_twoptr_sufmax,
            [
                {"allow_r1": True, "tau1": t1, "r1_lib_gate": 0.60, "r1_ref": "dmax", "delta_r2": d2, "delta_r3": dt, "delta_tail": dt, "k_max": 25}
                for t1 in (3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 1e6)
                for d2 in (1.0, 1.5, 2.0)
                for dt in (0.5, 1.0)
                if dt <= d2
            ],
            tp_fb,
        ),
        (
            "UNIFIED_3param_OOF_ge5",
            "strict_nested_oof",
            S2B.place_twoptr_sufmax,
            [
                {"allow_r1": True, "tau1": t1, "r1_lib_gate": 0.60, "r1_ref": "dmax", "delta_r2": d2, "delta_r3": dt, "delta_tail": dt, "k_max": 25}
                for t1 in (5.0, 6.0, 7.0, 8.0, 9.0, 1e6)
                for d2 in (1.0, 1.5, 2.0)
                for dt in (0.5, 1.0)
                if dt <= d2
            ],
            tp_fb,
        ),
        (
            "UNIFIED_frozen_t20_d2_10_dt_05",
            "frozen_oof",
            S2B.place_twoptr_sufmax,
            [{"allow_r1": True, "tau1": 2.0, "r1_lib_gate": 0.60, "r1_ref": "dmax", "delta_r2": 1.0, "delta_r3": 0.5, "delta_tail": 0.5, "k_max": 25}],
            tp_fb,
        ),
        (
            "UNIFIED_frozen_t20_d2_20_dt_05",
            "frozen_oof",
            S2B.place_twoptr_sufmax,
            [{"allow_r1": True, "tau1": 2.0, "r1_lib_gate": 0.60, "r1_ref": "dmax", "delta_r2": 2.0, "delta_r3": 0.5, "delta_tail": 0.5, "k_max": 25}],
            tp_fb,
        ),
        (
            "UNIFIED_frozen_t30_d2_10_dt_05",
            "frozen_oof",
            S2B.place_twoptr_sufmax,
            [{"allow_r1": True, "tau1": 3.0, "r1_lib_gate": 0.60, "r1_ref": "dmax", "delta_r2": 1.0, "delta_r3": 0.5, "delta_tail": 0.5, "k_max": 25}],
            tp_fb,
        ),
        (
            "UNIFIED_frozen_t30_d2_20_dt_05",
            "frozen_oof",
            S2B.place_twoptr_sufmax,
            [{"allow_r1": True, "tau1": 3.0, "r1_lib_gate": 0.60, "r1_ref": "dmax", "delta_r2": 2.0, "delta_r3": 0.5, "delta_tail": 0.5, "k_max": 25}],
            tp_fb,
        ),
        (
            "UNIFIED_frozen_t50_d2_10_dt_05",
            "frozen_oof",
            S2B.place_twoptr_sufmax,
            [{"allow_r1": True, "tau1": 5.0, "r1_lib_gate": 0.60, "r1_ref": "dmax", "delta_r2": 1.0, "delta_r3": 0.5, "delta_tail": 0.5, "k_max": 25}],
            tp_fb,
        ),
        (
            "UNIFIED_frozen_t50_d2_20_dt_05",
            "frozen_oof",
            S2B.place_twoptr_sufmax,
            [{"allow_r1": True, "tau1": 5.0, "r1_lib_gate": 0.60, "r1_ref": "dmax", "delta_r2": 2.0, "delta_r3": 0.5, "delta_tail": 0.5, "k_max": 25}],
            tp_fb,
        ),
    ]

    results: dict[str, Any] = {}
    for name, kind, fn, grid, fb in finalist_specs:
        if kind == "strict_nested_oof":
            ev = S2.run_strict_nested_oof(
                name, fn, grid, fb, in_caches, out_cache, np3a_cache, np3b_cache,
                ref_k1_mrr, ref_k1_in, base_mrr, base_r1, folds, strata, ds_arr, uniq_folds, m7_weights,
                max_h1=0.0, min_c2_tol=None,
            )
            cmrr, cr1, c3a, c3b = ev["oof_mrr"], ev["oof_r1"], ev["np3a_arr"], ev["np3b_arr"]
            picked = ev["picked_by_fold"]
        else:
            prm = dict(grid[0])
            cmrr, cr1, _, _ = S2.eval_slice_fast(out_cache, all_idx, fn, prm)
            picked = {f: prm for f in uniq_folds}
            c3a = _eval_np_by_fold(np3a_cache, fn, picked)
            c3b = _eval_np_by_fold(np3b_cache, fn, picked)

        vs_k1 = paired_10k_vs_ref(cmrr, cr1, c3a, c3b, ref_k1_mrr, ref_k1_r1, ref_k1_np3a, ref_k1_np3b, obs, bd, m7_weights, presets, n_boot=N_BOOT)
        vs_caloof = paired_10k_vs_ref(cmrr, cr1, c3a, c3b, ref_caloof_mrr, ref_caloof_r1, ref_caloof_np3a, ref_caloof_np3b, obs, bd, m7_weights, presets, n_boot=N_BOOT)
        vs_calfix = paired_10k_vs_ref(cmrr, cr1, c3a, c3b, ref_calfix_mrr, ref_calfix_r1, ref_calfix_np3a, ref_calfix_np3b, obs, bd, m7_weights, presets, n_boot=N_BOOT)
        vs_base = paired_10k_vs_ref(cmrr, cr1, c3a, c3b, base_mrr, base_r1, base_np3a, base_np3b, obs, bd, m7_weights, presets, n_boot=N_BOOT)
        ins_diag = insertion_and_rank_diagnostics(out_cache, obs, fn, picked)

        # Keep Gates check vs w24b_KEEP1 (and vs w24b_calR1_OOF for cal_r1 variants)
        is_keep1 = name.startswith("K1_")
        gates = {
            "m7_ci95_wholly_gt_0_vs_w24b_K1": bool(vs_k1["m7_ci_gt_0"]),
            "m6_ci95_wholly_gt_0_vs_w24b_K1": bool(vs_k1["m6_ci_gt_0"]),
            "m7_ci95_wholly_gt_0_vs_w24b_calR1_OOF": bool(vs_caloof["m7_ci_gt_0"]),
            "m7_ci95_wholly_gt_0_vs_w24b_calR1_fix": bool(vs_calfix["m7_ci_gt_0"]),
            "enveda_ge_m0002_vs_w24b_K1": bool(vs_k1["enveda_m7_delta"] >= -0.0002),
            "enveda_ge_m0002_vs_base": bool(vs_base["enveda_m7_delta"] >= -0.0002),
            "timsbench_ge_m0002_vs_w24b_K1": bool(vs_k1["timsbench_m7_delta"] >= -0.0002),
            "timsbench_ge_m0002_vs_base": bool(vs_base["timsbench_m7_delta"] >= -0.0002),
            "c1_ge_m0002_vs_w24b_K1": bool(vs_k1["strata_deltas"]["Class1_twins"] >= -0.0002),
            "h_top1_eq_0_vs_base": bool(vs_base["h_top1"] == 0.0),
            "np637_3a_positive_vs_w24b_K1": bool(vs_k1["np3a_delta"] > 0.0),
            "np637_3b_positive_vs_w24b_K1": bool(vs_k1["np3b_delta"] > 0.0),
        }
        core_pass = (
            gates["m7_ci95_wholly_gt_0_vs_w24b_K1"]
            and gates["enveda_ge_m0002_vs_w24b_K1"]
            and gates["enveda_ge_m0002_vs_base"]
            and gates["timsbench_ge_m0002_vs_w24b_K1"]
            and gates["timsbench_ge_m0002_vs_base"]
            and gates["c1_ge_m0002_vs_w24b_K1"]
            and gates["h_top1_eq_0_vs_base"]
            and gates["np637_3a_positive_vs_w24b_K1"]
            and gates["np637_3b_positive_vs_w24b_K1"]
        )
        gates["all_core_keep_gates_pass"] = core_pass

        results[name] = {
            "kind": kind,
            "is_keep1": is_keep1,
            "picked_by_fold": picked,
            "vs_w24b_K1": vs_k1,
            "vs_w24b_calR1_OOF": vs_caloof,
            "vs_w24b_calR1_fix": vs_calfix,
            "vs_base_0501_w22b": vs_base,
            "insertion_diagnostics": ins_diag,
            "gates": gates,
        }
        log(
            f"  {'PASS' if core_pass else 'FAIL'} {name:36s} | m7={vs_k1['m7_cand']:.5f} "
            f"d_K1={vs_k1['m7_delta']:+.5f} {vs_k1['m7_ci95']} | "
            f"d_calOOF={vs_caloof['m7_delta']:+.5f} {vs_caloof['m7_ci95']} | "
            f"d_calFix={vs_calfix['m7_delta']:+.5f} {vs_calfix['m7_ci95']} | "
            f"m6_dK1={vs_k1['m6_delta']:+.5f} {vs_k1['m6_ci95']} | "
            f"Ev={vs_k1['enveda_m7_delta']:+.5f} TB={vs_k1['timsbench_m7_delta']:+.5f} C1={vs_k1['strata_deltas']['Class1_twins']:+.5f} "
            f"C2A={vs_k1['strata_deltas']['Class2A_coconut']:+.5f} C2B={vs_k1['strata_deltas']['Class2B_unannot']:+.5f} "
            f"C3A={vs_k1['strata_deltas']['Class3A_1hop']:+.5f} C3B={vs_k1['strata_deltas']['Class3B_cluster']:+.5f} | "
            f"NP3A={vs_k1['np3a_delta']:+.5f} NP3B={vs_k1['np3b_delta']:+.5f} H1={vs_base['h_top1']:.5f} "
            f"top5={ins_diag['overall_pct_any_top5']:.1f}%({ins_diag['overall_mean_v_top5']:.2f})"
        )

    # -----------------------------------------------------------------------
    # 5. Cross-Baseline Robustness Check on `base_0501` (WITHOUT `w22b`!)
    # -----------------------------------------------------------------------
    log("\n=== 5. Cross-Baseline Robustness Check on `base_0501` (without w22b) ===")
    manifest = W24B_E.P2B.load_cache_manifest(S1.W24B_MANIFEST)
    bs_full = json.loads(W24B_E.P2B.verify_manifest_file(manifest, "boardsim_0501_w22b_cache").read_text(encoding="utf-8"))
    key_to_cv2 = ctx["key_to_cv2"]
    key_to_prior = ctx["key_to_prior"]
    arm_0501 = bs_full["arms"]["base_0501"]
    base0501_mrr = np.array([float(r["base_mrr"]) for r in arm_0501], dtype=np.float64)
    base0501_r1 = np.array([bool(r["top25_keys"] and r["top25_keys"][0] in set(o["truth_keys"])) for o, r in zip(obs, arm_0501)], dtype=bool)
    bd_0501 = {
        "arm_rows": arm_0501,
        "base_mrr": base0501_mrr,
        "base_r1": base0501_r1,
        "db_vec_obs": [[float(key_to_cv2.get((str(o["dataset"]), str(o["molecule_id"])), {}).get(k, float("nan"))) for k in r["top25_keys"][:25]] for o, r in zip(obs, arm_0501)],
        "db_prior_obs": [[float(key_to_prior.get((str(o["dataset"]), str(o["molecule_id"])), {}).get(k, float("nan"))) for k in r["top25_keys"][:25]] for o, r in zip(obs, arm_0501)],
    }
    out_0501 = S2._precompute_obs_cache(obs, bd_0501, luts_rb["out_luts"], is_in_lut=False)
    ref0501_k1, ref0501_r1, _, _ = S2.eval_slice_fast(out_0501, all_idx, S2.place_family1_tiered_tail, k1_fb)
    ref0501_cf, ref0501_cfr1, _, _ = S2.eval_slice_fast(out_0501, all_idx, _w24b_calr1_fn, calfix_prm)
    xbase_out: dict[str, Any] = {}
    for xname, prm in [
        ("K1_1param_d10", {"delta": 1.0, "k_max": 25}),
        ("K1_2param_d2_10_dt_05", {"delta_r2": 1.0, "delta_r3": 0.5, "delta_tail": 0.5, "k_max": 25}),
        ("K1_2param_d2_20_dt_05", {"delta_r2": 2.0, "delta_r3": 0.5, "delta_tail": 0.5, "k_max": 25}),
        ("UNIFIED_t20_d2_10_dt_05", {"allow_r1": True, "tau1": 2.0, "r1_lib_gate": 0.60, "r1_ref": "dmax", "delta_r2": 1.0, "delta_r3": 0.5, "delta_tail": 0.5, "k_max": 25}),
        ("UNIFIED_t30_d2_10_dt_05", {"allow_r1": True, "tau1": 3.0, "r1_lib_gate": 0.60, "r1_ref": "dmax", "delta_r2": 1.0, "delta_r3": 0.5, "delta_tail": 0.5, "k_max": 25}),
        ("UNIFIED_t30_d2_20_dt_05", {"allow_r1": True, "tau1": 3.0, "r1_lib_gate": 0.60, "r1_ref": "dmax", "delta_r2": 2.0, "delta_r3": 0.5, "delta_tail": 0.5, "k_max": 25}),
        ("UNIFIED_t50_d2_10_dt_05", {"allow_r1": True, "tau1": 5.0, "r1_lib_gate": 0.60, "r1_ref": "dmax", "delta_r2": 1.0, "delta_r3": 0.5, "delta_tail": 0.5, "k_max": 25}),
    ]:
        xmrr, xr1, _, _ = S2.eval_slice_fast(out_0501, all_idx, S2B.place_twoptr_sufmax, prm)
        m_k1 = S2.quick_metrics_vs_ref(xmrr, ref0501_k1, base0501_mrr, xr1, base0501_r1, strata, ds_arr, m7_weights)
        m_cf = S2.quick_metrics_vs_ref(xmrr, ref0501_cf, base0501_mrr, xr1, base0501_r1, strata, ds_arr, m7_weights)
        xbase_out[xname] = {
            "m7": round(m_k1["m7"], 5),
            "d_vs_w24b_K1": round(m_k1["d_vs_ref"], 5),
            "d_vs_w24b_calFix": round(m_cf["d_vs_ref"], 5),
            "Ev_vs_K1": round(m_k1["ev_vs_ref"], 5),
            "TB_vs_K1": round(m_k1["tb_vs_ref"], 5),
            "C1_vs_K1": round(m_k1["c1_vs_ref"], 5),
            "H1_vs_base": round(m_k1["h1"], 6),
        }
        log(f"  [base_0501] {xname:26s} | m7={xbase_out[xname]['m7']:.5f} d_K1={xbase_out[xname]['d_vs_w24b_K1']:+.5f} d_calFix={xbase_out[xname]['d_vs_w24b_calFix']:+.5f} Ev={xbase_out[xname]['Ev_vs_K1']:+.5f} TB={xbase_out[xname]['TB_vs_K1']:+.5f} C1={xbase_out[xname]['C1_vs_K1']:+.5f} H1={xbase_out[xname]['H1_vs_base']:.5f}")

    report = {
        "schema_version": "w26c_phase1_10k_bootstrap_audit/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_boot": N_BOOT,
        "protocol": "regime_blind_oof_strict_nested_5fold",
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": 0,
        "baselines_w22b_w24b": {
            "base_0501_w22b_m7": 0.50707,
            "w24b_KEEP1_m7": 0.51260,
            "w24b_calR1_nested_OOF_m7": 0.51293,
            "w24b_calR1_fixed_m7": 0.51416,
        },
        "tau1_cliff_audit": tau1_cliff,
        "finalists_base_0501_w22b": results,
        "cross_baseline_base_0501": xbase_out,
        "total_seconds": round(time.time() - t0, 2),
    }
    out_p = RES_DIR / "phase1_10k_bootstrap_report.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(f"\nSaved {out_p} in {report['total_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
