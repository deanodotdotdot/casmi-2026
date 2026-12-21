#!/usr/bin/env python3
"""Wave 26C Step 2b: Focused, Fast, Strict Nested 5-Fold OOF Evaluation of
Suffix-Max Two-Pointer Merge, Tiered Tail, DB-Confidence-Adaptive Merge, and Joint `cal_r1`.

All evaluated strictly on `w22b + w24b` (`regime_blind_oof`, exact `0.00000` baseline parity,
0 CU, 0 CASMI, 0 `sealed_1_3`, 0 `final_slice_t1`).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Mapping, Sequence

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.results.w26c_c3_tail_placement import step1_oracle_and_diagnostics as S1  # noqa: E402
from pipeline.results.w26c_c3_tail_placement import step2_family_sweep_oof as S2  # noqa: E402

RES_DIR = Path(__file__).resolve().parent


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Unified Clean Two-Pointer Suffix-Max Merge Placement Primitives
# ---------------------------------------------------------------------------

def place_twoptr_sufmax(item: Mapping[str, Any], prm: Mapping[str, Any]) -> tuple[list[str], int, int]:
    """Order-preserving two-pointer merge of DB (`base_0501_w22b`) and `w24b` Top-25 virtuals
    against monotone defensive envelope `d_suffix_max[i] = max_{m >= i} db_n[m]`.

    Strictly preserves:
      - Exact relative order of DB candidates
      - Exact relative order of virtual candidates (`score_p2_oof`)
      - Zero duplicates, length <= 25
      - Strict `KEEP1` (`fk[0] == db_keys[0]`) whenever `allow_r1` is False!

    Optional clean monotone knobs (all default to disabled / pure 1-parameter `delta`):
      - `delta_r2`: margin at Rank 2 (`di == 1`), defaults to `delta`
      - `delta_r3`: margin at Rank 3 (`di == 2`), defaults to `delta_tail`
      - `delta_tail`: margin at Ranks 4..25 (`di >= 3`), defaults to `delta`
      - `slope`: optional smooth log-rank schedule `delta(di) = delta - slope * log(di)` (when `slope > 0`)
      - `beta_ps`: non-negative weight on parent-spectrum similarity `vps` (`vn + beta_ps * vps - suf[di] >= req`)
      - `k_max`: max virtual candidates considered from `elig` (default 25 = all)
      - `lib_gate`: library cosine cutoff (default 0.80)
      - `allow_r1`, `tau1`, `r1_lib_gate`, `r1_ref` (`"dmax"` or `"d0"`): optional calibrated Rank-1 gate
      - `adapt_mode`: optional DB-confidence-adaptive shift (`"none"`, `"lib"`, `"dmax"`, `"p0"`, `"v0_dmax"`)
    """
    db_keys: list[str] = item["db_keys"]
    elig: list[tuple[str, float, float, float]] = item["elig"]
    lib_gate = float(prm.get("lib_gate", 0.80))
    if not elig or not db_keys or item["lm"] >= lib_gate:
        return db_keys, 0, 0

    n_db = len(db_keys)
    suf_max: list[float] = item["suf_max"]
    lm = float(item["lm"])
    dmax = float(item["dmax"])
    d0 = float(item["d0"])
    p0 = float(item["p0"])

    # Optional DB-confidence-adaptive margin offset (strictly monotone: lower DB conf -> lower req margin)
    adapt_mode = str(prm.get("adapt_mode", "none"))
    shift = 0.0
    if adapt_mode == "lib":
        # Tighter margin when lib_max >= lib_mid
        if lm >= float(prm["lib_mid"]):
            shift = float(prm["hi_shift"])
    elif adapt_mode == "dmax":
        # Tighter margin when DB has strong match (dmax > dmax_cut)
        if math.isfinite(dmax) and dmax > float(prm["dmax_cut"]):
            shift = float(prm["hi_shift"])
    elif adapt_mode == "p0":
        # Tighter margin when DB Rank 1 is annotated (p0 > p0_cut)
        if math.isfinite(p0) and p0 > float(prm["p0_cut"]):
            shift = float(prm["hi_shift"])
    elif adapt_mode == "v0_dmax":
        # Tighter margin when top virtual is weak vs dmax
        v0_n = float(elig[0][1])
        if (not math.isfinite(v0_n)) or (not math.isfinite(dmax)) or ((v0_n - dmax) < float(prm["q_cut"])):
            shift = float(prm["hi_shift"])
    elif adapt_mode == "fallback_w24b_on_strong":
        # Only use two-pointer merge when query passes Class-3-like gate; else exact w24b KEEP1!
        gtype = str(prm["gate_type"])
        v0_n = float(elig[0][1])
        pass_g = lm < float(prm.get("gate_lg", 0.80))
        if pass_g:
            if gtype == "v0_dmax":
                pass_g = math.isfinite(v0_n) and math.isfinite(dmax) and ((v0_n - dmax) >= float(prm["q_cut"]))
            elif gtype == "dmax_low":
                pass_g = math.isfinite(dmax) and (dmax <= float(prm["dmax_cut"]))
            elif gtype == "p0_low":
                pass_g = math.isfinite(p0) and (p0 <= float(prm["p0_cut"]))
        if not pass_g:
            return S2.place_family1_tiered_tail(item, {"k_tail": 0})

    delta = float(prm.get("delta", 1.0))
    slope = float(prm.get("slope", 0.0))
    delta_r2 = float(prm.get("delta_r2", delta))
    delta_r3 = float(prm.get("delta_r3", prm.get("delta_tail", delta)))
    delta_tail = float(prm.get("delta_tail", delta))
    beta_ps = float(prm.get("beta_ps", 0.0))
    k_max = int(prm.get("k_max", 25))
    tau_dmax = float(prm.get("tau_dmax", -999.0))
    v_pool = elig[:k_max]

    # Optional calibrated Rank-1 placement
    allow_r1 = bool(prm.get("allow_r1", False))
    n_r1 = 0
    out: list[str] = []
    di = 0
    vi = 0
    n_ins = 0

    if allow_r1 and v_pool:
        v0_ck, v0_n, _, v0_ps = v_pool[0]
        r1_ref_val = dmax if str(prm.get("r1_ref", "dmax")) == "dmax" else d0
        tau1 = float(prm.get("tau1", 9.0))
        r1_lg = float(prm.get("r1_lib_gate", 0.60))
        ps1_min = float(prm.get("ps1_min", 0.0))
        if (
            lm < r1_lg
            and math.isfinite(v0_n)
            and math.isfinite(r1_ref_val)
            and ((v0_n + beta_ps * v0_ps - r1_ref_val) >= tau1)
            and (v0_ps >= ps1_min)
        ):
            out.append(v0_ck)
            vi = 1
            n_ins = 1
            n_r1 = 1
            # Put DB[0] at Rank 2 next (preserving DB[0] near top!)
            out.append(db_keys[0])
            di = 1
        else:
            out.append(db_keys[0])
            di = 1
    else:
        out.append(db_keys[0])
        di = 1

    # Strict order-preserving two-pointer merge for DB[1:] vs remaining virtuals
    while len(out) < 25 and di < n_db:
        if vi < len(v_pool):
            ck, vn, _, vps = v_pool[vi]
            sn = suf_max[di]
            ok_dmax = (tau_dmax <= -900.0) or (math.isfinite(dmax) and (vn - dmax) >= tau_dmax)
            if math.isfinite(vn) and math.isfinite(sn) and ok_dmax:
                if slope > 0.0:
                    req = delta - slope * math.log(float(di)) + shift
                elif di == 1:
                    req = delta_r2 + shift
                elif di == 2:
                    req = delta_r3 + shift
                else:
                    req = delta_tail + shift
                if (vn + beta_ps * vps - sn) >= req:
                    out.append(ck)
                    vi += 1
                    n_ins += 1
                    continue
        out.append(db_keys[di])
        di += 1

    fk = out[:25]
    if not allow_r1:
        assert fk[0] == db_keys[0], "KEEP1 violated!"
    return fk, n_ins, n_r1


def main() -> int:
    t0 = time.time()
    ctx = S1.load_w24b_eval_context()
    obs = ctx["obs"]
    bd = ctx["bd"]
    m7_weights = ctx["m7_weights"]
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

    k1_fb = {"k_tail": 0}
    ref_k1_out, ref_k1_r1, _, _ = S2.eval_slice_fast(out_cache, all_idx, S2.place_family1_tiered_tail, k1_fb)
    ref_k1_in = {f: S2.eval_slice_fast(in_caches[f], all_idx, S2.place_family1_tiered_tail, k1_fb)[0] for f in uniq_folds}

    def _eval_np_fixed(np_cache, fn, prm):
        arr = np.zeros(len(np_cache), dtype=np.float64)
        for i, it in enumerate(np_cache):
            if not it["elig"]:
                arr[i] = it["base_mrr"]
                continue
            fk, _, _ = fn(it, prm)
            tset = it["tset"]
            val = 0.0
            for rk, k in enumerate(fk, 1):
                if k in tset:
                    val = 1.0 / float(rk)
                    break
            arr[i] = val
        return arr

    ref_np3a = _eval_np_fixed(np3a_cache, S2.place_family1_tiered_tail, k1_fb)
    ref_np3b = _eval_np_fixed(np3b_cache, S2.place_family1_tiered_tail, k1_fb)

    # Also compute exact w24b fixed cal_r1 (tau1=9, lg=0.6, d0) reference for comparison!
    def _w24b_calr1_fn(it, prm):
        return S2.place_with_cal_r1_wrapper(
            it, S2.place_family1_tiered_tail, k1_fb,
            tau1=float(prm["tau1"]), r1_lib_gate=float(prm["r1_lib_gate"]), r1_ref=str(prm["r1_ref"]),
        )
    ref_calfix_out, ref_calfix_r1, _, _ = S2.eval_slice_fast(
        out_cache, all_idx, _w24b_calr1_fn, {"tau1": 9.0, "r1_lib_gate": 0.60, "r1_ref": "d0"}
    )
    m_k1 = S2.quick_metrics_vs_ref(ref_k1_out, ref_k1_out, base_mrr, ref_k1_r1, base_r1, strata, ds_arr, m7_weights)
    m_cf = S2.quick_metrics_vs_ref(ref_calfix_out, ref_k1_out, base_mrr, ref_calfix_r1, base_r1, strata, ds_arr, m7_weights)
    log(f"[REF] w24b_KEEP1={m_k1['m7']:.5f} | w24b_calR1_fix={m_cf['m7']:.5f} (d_K1={m_cf['d_vs_ref']:+.5f})")

    def _scan_fast(title: str, fn, grid: list[dict[str, Any]], top_n: int = 5):
        rows = []
        for prm in grid:
            mrr, r1, n_ins, n_r1 = S2.eval_slice_fast(out_cache, all_idx, fn, prm)
            met = S2.quick_metrics_vs_ref(mrr, ref_k1_out, base_mrr, r1, base_r1, strata, ds_arr, m7_weights)
            safe = (
                met["ev_vs_ref"] >= -0.0002 and met["ev_vs_base"] >= -0.0002
                and met["tb_vs_ref"] >= -0.0002 and met["tb_vs_base"] >= -0.0002
                and met["c1_vs_ref"] >= -0.0002 and met["h1"] <= 1e-12
            )
            rows.append((safe, met["d_vs_ref"], met, prm, n_ins, n_r1))
        rows_safe = sorted([r for r in rows if r[0]], key=lambda x: x[1], reverse=True)
        log(f"\n--- Scan: {title} ({len(grid)} configs, {len(rows_safe)} pass Ev/TB/C1/H1=0) ---")
        for safe, dref, met, prm, n_ins, n_r1 in rows_safe[:top_n]:
            p_str = " ".join(f"{k}={v}" for k, v in prm.items() if k not in ("adapt_mode", "allow_r1"))
            log(
                f"    d_K1={dref:+.5f} (m7={met['m7']:.5f}) | "
                f"Ev={met['ev_vs_ref']:+.5f} TB={met['tb_vs_ref']:+.5f} C1={met['c1_vs_ref']:+.5f} | "
                f"C2A={met['c2a_vs_ref']:+.5f} C2B={met['c2b_vs_ref']:+.5f} "
                f"C3A={met['c3a_vs_ref']:+.5f} C3B={met['c3b_vs_ref']:+.5f} | ins={n_ins:4d} r1={n_r1:3d} | {p_str}"
            )

    # 1. Quick focused landscape scans for the new high-potential 2-pointer variants!
    # 2A-pure: 1-parameter `delta` curve (EVERY point printed for monotonicity check!)
    g_2a_curve = [{"delta": d, "k_max": 25} for d in (-1.0, -0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0)]
    _scan_fast("2A-PURE 1-Parameter Two-Pointer Suffix-Max Merge (k_max=25, full delta curve)", place_twoptr_sufmax, g_2a_curve, top_n=12)

    # 2B-tiered: 2-parameter `delta_r2` (>= `delta_tail`) + optional `delta_r3`!
    g_2b_tiered = [
        {"delta_r2": d2, "delta_r3": d3, "delta_tail": dt, "k_max": km}
        for d2 in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
        for d3 in (0.0, 0.5, 1.0, 1.5, 2.0)
        if d3 <= d2
        for dt in (-0.5, 0.0, 0.5, 1.0)
        if dt <= d3
        for km in (8, 25)
    ]
    _scan_fast("2B-TIERED Two-Pointer Suffix-Max (`delta_r2 >= delta_r3 >= delta_tail`)", place_twoptr_sufmax, g_2b_tiered, top_n=8)

    # 2C-slope: 2-parameter smooth log-rank schedule `delta(di) = delta - slope * log(di)`!
    g_2c_slope = [
        {"delta": d0, "slope": sl, "k_max": 25}
        for d0 in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
        for sl in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
    ]
    _scan_fast("2C-SLOPE Smooth Log-Rank Two-Pointer (`delta - slope*log(rank-1)`)", place_twoptr_sufmax, g_2c_slope, top_n=8)

    # 2D-ps: Positive parent-spectrum evidence weight `beta_ps >= 0`!
    g_2d_ps = [
        {"delta_r2": d2, "delta_r3": d3, "delta_tail": dt, "beta_ps": bp, "k_max": 25}
        for d2 in (1.0, 1.5, 2.0, 2.5, 3.0)
        for d3 in (0.5, 1.0, 1.5, 2.0)
        if d3 <= d2
        for dt in (0.0, 0.5, 1.0, 1.5)
        if dt <= d3
        for bp in (0.0, 1.0, 2.0, 3.0, 4.0)
    ]
    _scan_fast("2D-PS Two-Pointer + Positive Parent-Spectrum Evidence (`beta_ps >= 0`)", place_twoptr_sufmax, g_2d_ps, top_n=8)

    # 3A-3D: DB-Confidence-Adaptive Two-Pointer (`lib_mid`, `dmax_cut`, `p0_cut`, `v0_dmax`)
    g_3_adapt = (
        [
            {"adapt_mode": "lib", "lib_mid": lm, "hi_shift": hs, "delta_r2": d2, "delta_r3": dt, "delta_tail": dt, "k_max": 25}
            for lm in (0.40, 0.50, 0.60)
            for hs in (0.5, 1.0, 2.0, 3.0)
            for d2 in (0.5, 1.0, 1.5, 2.0)
            for dt in (0.0, 0.5, 1.0)
            if dt <= d2
        ]
        + [
            {"adapt_mode": "dmax", "dmax_cut": dc, "hi_shift": hs, "delta_r2": d2, "delta_r3": dt, "delta_tail": dt, "k_max": 25}
            for dc in (22.0, 24.0, 26.0, 28.0)
            for hs in (0.5, 1.0, 1.5, 2.0, 3.0)
            for d2 in (0.5, 1.0, 1.5, 2.0)
            for dt in (-0.5, 0.0, 0.5, 1.0)
            if dt <= d2
        ]
        + [
            {"adapt_mode": "p0", "p0_cut": pc, "hi_shift": hs, "delta_r2": d2, "delta_r3": dt, "delta_tail": dt, "k_max": 25}
            for pc in (-5.0, -5.5, -6.0, -6.5)
            for hs in (0.5, 1.0, 2.0, 3.0)
            for d2 in (0.5, 1.0, 1.5, 2.0)
            for dt in (0.0, 0.5, 1.0)
            if dt <= d2
        ]
        + [
            {"adapt_mode": "v0_dmax", "q_cut": qc, "hi_shift": hs, "delta_r2": d2, "delta_r3": dt, "delta_tail": dt, "k_max": 25}
            for qc in (-0.5, 0.0, 0.5, 1.0)
            for hs in (0.5, 1.0, 2.0, 3.0)
            for d2 in (0.5, 1.0, 1.5, 2.0)
            for dt in (-0.5, 0.0, 0.5, 1.0)
            if dt <= d2
        ]
    )
    _scan_fast("3-ADAPT DB-Confidence-Adaptive Two-Pointer (`lib` / `dmax` / `p0` / `v0-dmax`)", place_twoptr_sufmax, g_3_adapt, top_n=10)

    # 4: Joint Calibrated Rank-1 (`dmax` vs `d0`) + Two-Pointer Suffix-Max Merge!
    g_4_r1_only = [
        {"tau1": t1, "r1_lib_gate": lg, "r1_ref": rr}
        for rr in ("d0", "dmax")
        for t1 in (3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0)
        for lg in (0.50, 0.60, 0.70, 0.80)
    ]
    _scan_fast("4A-calR1 ONLY (d0 vs dmax) on top of w24b KEEP1 (H1 == 0)", _w24b_calr1_fn, g_4_r1_only, top_n=8)

    g_4_joint = [
        {"allow_r1": True, "tau1": t1, "r1_lib_gate": lg, "r1_ref": rr, "delta_r2": d2, "delta_r3": dt, "delta_tail": dt, "beta_ps": bp, "k_max": 25}
        for rr in ("dmax", "d0")
        for t1 in (5.0, 6.0, 7.0, 8.0, 9.0)
        for lg in (0.60, 0.70)
        for d2 in (1.0, 1.5, 2.0)
        for dt in (0.5, 1.0)
        if dt <= d2
        for bp in (0.0, 2.0)
    ]
    _scan_fast("4B-JOINT cal_r1 (`dmax`/`d0`) + Two-Pointer Suffix-Max Merge (H1 == 0)", place_twoptr_sufmax, g_4_joint, top_n=10)

    # -----------------------------------------------------------------------
    # STRICT NESTED 5-FOLD OOF EVALUATION ACROSS EVERY CLEAN FAMILY!
    # -----------------------------------------------------------------------
    log("\n=====================================================================")
    log("=== STRICT NESTED 5-FOLD OOF (ALL CLEAN FAMILIES, 0 LEAK) ===")
    log("=====================================================================")

    tp_fb = {"delta": 99.0, "k_max": 0}

    oof_families = [
        # Family 1B: Suffix-max tail on top of exact w24b R2/R3 (compact monotone grid)
        (
            "F1B_sufmax_tail_OOF",
            S2.place_family1_tiered_tail,
            [
                {"ref_mode": "suf", "r_tail": 4, "r_tail_max": 20, "k_tail": kt, "tau_tail": tt, "tail_lib_gate": lg}
                for kt in (3, 5, 8)
                for tt in (0.0, 0.5, 1.0, 1.5)
                for lg in (0.60, 0.80)
            ],
            k1_fb,
            None,
        ),
        # Family 2A-PURE: LITERALLY 1 SINGLE PARAMETER `delta` (`k_max=25`, `lib_gate=0.80`)!!
        (
            "F2A_1param_twoptr_sufmax_OOF",
            place_twoptr_sufmax,
            [{"delta": d, "k_max": 25} for d in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)],
            tp_fb,
            None,
        ),
        # Family 2B: 2-parameter tiered (`delta_r2 >= delta_tail`)
        (
            "F2B_2param_tiered_twoptr_OOF",
            place_twoptr_sufmax,
            [
                {"delta_r2": d2, "delta_r3": dt, "delta_tail": dt, "k_max": 25}
                for d2 in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
                for dt in (0.0, 0.5, 1.0, 1.5)
                if dt <= d2
            ],
            tp_fb,
            None,
        ),
        # Family 2C: 2-parameter smooth log-rank (`delta - slope * log(rank-1)`)
        (
            "F2C_2param_logslope_twoptr_OOF",
            place_twoptr_sufmax,
            [
                {"delta": d0, "slope": sl, "k_max": 25}
                for d0 in (1.0, 1.5, 2.0, 2.5, 3.0)
                for sl in (0.0, 0.25, 0.5, 0.75, 1.0)
            ],
            tp_fb,
            None,
        ),
        # Family 2D: Two-pointer + positive parent-spectrum weight `beta_ps >= 0`
        (
            "F2D_twoptr_plus_betaPS_OOF",
            place_twoptr_sufmax,
            [
                {"delta_r2": d2, "delta_r3": dt, "delta_tail": dt, "beta_ps": bp, "k_max": 25}
                for d2 in (1.0, 1.5, 2.0, 2.5, 3.0)
                for dt in (0.5, 1.0, 1.5)
                if dt <= d2
                for bp in (0.0, 1.0, 2.0, 3.0)
            ],
            tp_fb,
            None,
        ),
        # Family 3B: DB-confidence (`dmax`-adaptive) two-pointer
        (
            "F3B_dmax_adaptive_twoptr_OOF",
            place_twoptr_sufmax,
            [
                {"adapt_mode": "dmax", "dmax_cut": dc, "hi_shift": hs, "delta_r2": d2, "delta_r3": dt, "delta_tail": dt, "k_max": 25}
                for dc in (24.0, 26.0, 28.0)
                for hs in (0.5, 1.0, 1.5, 2.0)
                for d2 in (1.0, 1.5, 2.0)
                for dt in (0.0, 0.5, 1.0)
                if dt <= d2
            ],
            tp_fb,
            None,
        ),
        # Family 3C: DB-prior (`p0`-unannotated adaptive) two-pointer
        (
            "F3C_p0_adaptive_twoptr_OOF",
            place_twoptr_sufmax,
            [
                {"adapt_mode": "p0", "p0_cut": pc, "hi_shift": hs, "delta_r2": d2, "delta_r3": dt, "delta_tail": dt, "k_max": 25}
                for pc in (-5.0, -5.5, -6.0)
                for hs in (0.5, 1.0, 2.0)
                for d2 in (1.0, 1.5, 2.0)
                for dt in (0.0, 0.5, 1.0)
                if dt <= d2
            ],
            tp_fb,
            None,
        ),
        # Family 4A: cal_r1 (`dmax` ref) ONLY on top of w24b KEEP1
        (
            "F4A_calR1_dmax_only_OOF",
            _w24b_calr1_fn,
            [
                {"tau1": t1, "r1_lib_gate": lg, "r1_ref": "dmax"}
                for t1 in (5.0, 6.0, 7.0, 8.0, 9.0, 10.0)
                for lg in (0.50, 0.60, 0.70)
            ],
            {"tau1": 1e6, "r1_lib_gate": 0.60, "r1_ref": "dmax"},
            None,
        ),
        # Family 4B: Joint cal_r1 (`dmax` ref) + 2-param two-pointer suffix-max (ALL-IN-ONE!)
        (
            "F4B_joint_calR1dmax_twoptr_OOF",
            place_twoptr_sufmax,
            [
                {"allow_r1": True, "tau1": t1, "r1_lib_gate": lg, "r1_ref": "dmax", "delta_r2": d2, "delta_r3": dt, "delta_tail": dt, "k_max": 25}
                for t1 in (6.0, 7.0, 8.0, 9.0, 1e6)
                for lg in (0.60, 0.70)
                for d2 in (1.0, 1.5, 2.0)
                for dt in (0.5, 1.0)
                if dt <= d2
            ],
            tp_fb,
            None,
        ),
        # Family 4C: Joint cal_r1 (`dmax` ref) + two-pointer + `beta_ps >= 0`!
        (
            "F4C_joint_calR1dmax_twoptrPS_OOF",
            place_twoptr_sufmax,
            [
                {"allow_r1": True, "tau1": t1, "r1_lib_gate": 0.60, "r1_ref": "dmax", "delta_r2": d2, "delta_r3": dt, "delta_tail": dt, "beta_ps": bp, "k_max": 25}
                for t1 in (6.0, 7.0, 8.0, 9.0, 1e6)
                for d2 in (1.5, 2.0, 2.5)
                for dt in (0.5, 1.0, 1.5)
                if dt <= d2
                for bp in (0.0, 1.0, 2.0, 3.0)
            ],
            tp_fb,
            None,
        ),
    ]

    oof_out: dict[str, Any] = {}
    for name, fn, grid, fb, c2_tol in oof_families:
        res = S2.run_strict_nested_oof(
            name, fn, grid, fb, in_caches, out_cache, np3a_cache, np3b_cache,
            ref_k1_out, ref_k1_in, base_mrr, base_r1, folds, strata, ds_arr, uniq_folds, m7_weights,
            max_h1=0.0, min_c2_tol=c2_tol,
        )
        met = res["metrics"]
        d3a_np = float(res["np3a_arr"].mean() - ref_np3a.mean())
        d3b_np = float(res["np3b_arr"].mean() - ref_np3b.mean())
        log(
            f"  [OOF] {name:32s} | m7={met['m7']:.5f} (d_K1={met['d_vs_ref']:+.5f}, d_base={met['d_vs_base']:+.5f}) | "
            f"Ev={met['ev_vs_ref']:+.5f} TB={met['tb_vs_ref']:+.5f} C1={met['c1_vs_ref']:+.5f} | "
            f"C2A={met['c2a_vs_ref']:+.5f} C2B={met['c2b_vs_ref']:+.5f} C3A={met['c3a_vs_ref']:+.5f} C3B={met['c3b_vs_ref']:+.5f} | "
            f"NP3A={d3a_np:+.5f} NP3B={d3b_np:+.5f} H1={met['h1']:.5f} ins={res['n_ins_obs']} r1={res['n_r1_tot']}"
        )
        log(f"        picked: {res['picked_by_fold']}")
        oof_out[name] = {
            "metrics": {k: round(float(v), 6) for k, v in met.items()},
            "d_np3a_vs_k1": round(d3a_np, 6),
            "d_np3b_vs_k1": round(d3b_np, 6),
            "n_ins_obs": res["n_ins_obs"],
            "n_r1_tot": res["n_r1_tot"],
            "picked_by_fold": res["picked_by_fold"],
        }

    out_p = RES_DIR / "step2b_twoptr_and_adaptive_oof.json"
    out_p.write_text(json.dumps(oof_out, indent=2) + "\n", encoding="utf-8")
    log(f"\nDone in {time.time() - t0:.1f}s -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
