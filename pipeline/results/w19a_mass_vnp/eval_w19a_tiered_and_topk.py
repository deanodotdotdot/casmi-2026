#!/usr/bin/env python3
"""Wave 19A Step A (0 CU): Tiered Slot-Wise KEEP1 Ladder & Stage-1 Top-K (25 / 35 / 50) Ablation.

Evaluates on ALREADY-COMPUTED `top50_neural_scores_dev23.parquet` + cached `boardsim_ac dev_2_3`
baselines with strict nested 5-fold OOF (ZERO fold-`f` leakage, ZERO CASMI, ZERO `sealed_1_3`):
  1. Tiered / slot-wise KEEP1 (`H_top1 == 0.0000`, `lib_max < 0.80`, `shortlist` dedup) ladders:
     - Rank 1 strictly locked (`H_top1 == 0.0000`)
     - Tier R2 (Rank 2): insert up to `k2` virtuals if `s_neural_virt - db_neural[1] >= tau2`
     - Tier R3 (Rank 3+): insert up to `k3` remaining virtuals before DB rank 3 if `s_neural_virt - db_neural[2] >= tau3`
     - Tier Tail (Rank `r_tail`+, slot-wise): insert up to `k_tail` remaining virtuals before the first DB slot
       `r >= r_tail - 1` where `s_neural_virt - db_neural[r] >= tau_tail`
     Selection rule vs `P_k1_r2_k2` (`tau2 = 3.0`): adopt tiered ladder ONLY if it beats `P_k1_r2_k2` on BOTH
     canonical `m7_probes` (strictly CI-positive) AND `np_matched_m7_probes`, while keeping
     `Enveda >= -0.0002`, `TIMS Bench >= 0.0000`, `Class1 >= -0.0002`, `Class2A >= 0.0000`,
     `Class2B >= 0.0000`, `H_top1 == 0.0000`.
  2. Stage-1 Top-K (`K in {25, 35, 50}`) cut ablation for Kaggle 2x T4 runtime budget.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.results.w19a_mass_vnp import placement_utils as PU  # noqa: E402
from pipeline.results.w19a_mass_vnp import phase2_eval_coupled_boardsim as P2E  # noqa: E402

WORK_DIR = ROOT / "build" / "w19a_mass_vnp"
RES_DIR = ROOT / "pipeline" / "results" / "w19a_mass_vnp"


def place_tiered_keep1(
    db_top25_keys: Sequence[str],
    db_top25_neural: Sequence[float],
    virtual_cands: Sequence[Mapping[str, Any]],
    *,
    lib_max: float,
    lib_gate: float = 0.80,
    db_shortlist_keys: set[str] | None = None,
    score_key: str = "score_p2_oof",
    neural_key: str = "s_neural_virt",
    top_k: int = 25,
    # Tier R2
    k2: int = 2,
    tau2: float = 3.0,
    # Tier R3
    k3: int = 0,
    tau3: float = 2.0,
    # Tier Tail (1-based rank floor, e.g. 5 or 6)
    k_tail: int = 0,
    r_tail: int = 5,
    tau_tail: float = 1.0,
) -> tuple[list[str], dict[str, Any]]:
    """Strict KEEP1 (`H_top1 == 0.0000`) 1/2/3-tier slot-wise placement.

    Preserves Rank 1 (`out[0] == db_top25_keys[0]`) unconditionally, preserves relative order
    of all DB candidates, guarantees zero duplicates, and caps output at `top_k`.
    """
    base_keys = [str(k) for k in db_top25_keys[:top_k]]
    if lib_max >= lib_gate or not virtual_cands or not base_keys:
        return base_keys, {
            "n_inserted": 0,
            "n_r2": 0,
            "n_r3": 0,
            "n_tail": 0,
            "lib_gated": bool(lib_max >= lib_gate),
        }

    excl = set(base_keys)
    if db_shortlist_keys is not None:
        excl |= set(db_shortlist_keys)

    elig: list[Mapping[str, Any]] = []
    seen_v: set[str] = set()
    for vc in sorted(virtual_cands, key=lambda c: float(c.get(score_key, -1e9)), reverse=True):
        ck = str(vc["comp_key"])
        if ck in excl or ck in seen_v:
            continue
        seen_v.add(ck)
        elig.append(vc)
    if not elig:
        return base_keys, {"n_inserted": 0, "n_r2": 0, "n_r3": 0, "n_tail": 0, "lib_gated": False}

    def _vn(vc: Mapping[str, Any]) -> float:
        return float(vc.get(neural_key, float("nan")))

    n_db = len(base_keys)
    db_n = [float(db_top25_neural[i]) if i < len(db_top25_neural) else float("nan") for i in range(n_db)]

    # Keep track of insertions BEFORE each DB anchor index `i in 1..n_db-1`
    # Rank 1 (index 0) is NEVER preceded by anything -> H_top1 == 0.0000 by construction!
    before_slot: dict[int, list[str]] = {}
    used_idx: set[int] = set()
    n_r2 = 0
    n_r3 = 0
    n_tail = 0

    # Tier R2 (before original DB index 1, i.e. Rank 2)
    if k2 > 0 and n_db >= 2 and math.isfinite(db_n[1]):
        r2_ref = db_n[1]
        for vi, vc in enumerate(elig):
            if n_r2 >= k2:
                break
            vn = _vn(vc)
            if math.isfinite(vn) and (vn - r2_ref) >= float(tau2):
                before_slot.setdefault(1, []).append(str(vc["comp_key"]))
                used_idx.add(vi)
                n_r2 += 1
            elif n_r2 == 0:
                # Match exact P_k1_r2_k2 behavior: Tier R2 checks top-ranked elig[0] first!
                break

    # Tier R3 (before original DB index 2, i.e. Rank 3+)
    if k3 > 0 and n_db >= 3 and math.isfinite(db_n[2]):
        r3_ref = db_n[2]
        for vi, vc in enumerate(elig):
            if n_r3 >= k3:
                break
            if vi in used_idx:
                continue
            vn = _vn(vc)
            if math.isfinite(vn) and (vn - r3_ref) >= float(tau3):
                before_slot.setdefault(2, []).append(str(vc["comp_key"]))
                used_idx.add(vi)
                n_r3 += 1

    # Tier Tail (slot-wise starting at 1-based rank `r_tail`, i.e. 0-based DB index `r_tail - 1`)
    if k_tail > 0 and n_db >= r_tail:
        start_idx = max(2, int(r_tail) - 1)
        for vi, vc in enumerate(elig):
            if n_tail >= k_tail:
                break
            if vi in used_idx:
                continue
            vn = _vn(vc)
            if not math.isfinite(vn):
                continue
            placed_slot = None
            for slot_idx in range(start_idx, n_db):
                sn = db_n[slot_idx]
                if math.isfinite(sn) and (vn - sn) >= float(tau_tail):
                    placed_slot = slot_idx
                    break
            if placed_slot is not None:
                before_slot.setdefault(placed_slot, []).append(str(vc["comp_key"]))
                used_idx.add(vi)
                n_tail += 1

    if not used_idx:
        return base_keys, {"n_inserted": 0, "n_r2": 0, "n_r3": 0, "n_tail": 0, "lib_gated": False}

    out: list[str] = []
    for i, db_k in enumerate(base_keys):
        if i > 0 and i in before_slot:
            out.extend(before_slot[i])
        out.append(db_k)
        if len(out) >= top_k:
            break
    final_keys = out[:top_k]

    assert len(final_keys) <= top_k
    assert len(final_keys) == len(set(final_keys))
    assert final_keys[0] == base_keys[0], "KEEP1 Rank-1 lock violated!"
    return final_keys, {
        "n_inserted": n_r2 + n_r3 + n_tail,
        "n_r2": n_r2,
        "n_r3": n_r3,
        "n_tail": n_tail,
        "lib_gated": False,
    }


def _eval_tiered_subset_obs(
    obs: Sequence[Mapping[str, Any]],
    arm_rows: Sequence[Mapping[str, Any]],
    db_vec_obs: Sequence[list[float]],
    indices: np.ndarray,
    virt_lut: Mapping[tuple[str, str, str], list[dict[str, Any]]],
    prm: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    mrrs = np.zeros(len(indices), dtype=np.float64)
    r1s = np.zeros(len(indices), dtype=bool)
    n_ins_obs = n_ins_tot = n_r2 = n_r3 = n_tail = 0
    for j, idx in enumerate(indices.tolist()):
        om = obs[idx]
        ar = arm_rows[idx]
        vcond = PU.STRATUM_TO_VIRT_COND[str(om["stratum"])]
        vcands = virt_lut.get((vcond, str(om["dataset"]), str(om["molecule_id"])), ())
        fk, info = place_tiered_keep1(
            ar["top25_keys"],
            db_vec_obs[idx],
            vcands,
            lib_max=float(ar["lib_max"]),
            lib_gate=0.80,
            db_shortlist_keys=set(ar["shortlist_keys"]),
            k2=int(prm["k2"]),
            tau2=float(prm["tau2"]),
            k3=int(prm["k3"]),
            tau3=float(prm["tau3"]),
            k_tail=int(prm["k_tail"]),
            r_tail=int(prm["r_tail"]),
            tau_tail=float(prm["tau_tail"]),
        )
        tset = set(om["truth_keys"])
        mrrs[j] = PU.mrr_at_k(fk, tset, k=25)
        r1s[j] = bool(fk and fk[0] in tset)
        if info["n_inserted"] > 0:
            n_ins_obs += 1
            n_ins_tot += int(info["n_inserted"])
            n_r2 += int(info["n_r2"])
            n_r3 += int(info["n_r3"])
            n_tail += int(info["n_tail"])
    return mrrs, r1s, {
        "n_obs_inserted": n_ins_obs,
        "n_inserted_total": n_ins_tot,
        "n_r2": n_r2,
        "n_r3": n_r3,
        "n_tail": n_tail,
    }


def _eval_tiered_subset_np3(
    np_recs: Sequence[Mapping[str, Any]],
    indices: np.ndarray,
    vcond: str,
    virt_lut: Mapping[tuple[str, str, str], list[dict[str, Any]]],
    prm: Mapping[str, Any],
) -> tuple[np.ndarray, dict[str, int]]:
    mrrs = np.zeros(len(indices), dtype=np.float64)
    n_ins = n_r2 = n_r3 = n_tail = 0
    for j, idx in enumerate(indices.tolist()):
        rec = np_recs[idx]
        vcands = virt_lut.get((vcond, str(rec["dataset"]), str(rec["molecule_id"])), ())
        fk, info = place_tiered_keep1(
            rec["top25_keys"],
            rec["db_top25_n"],
            vcands,
            lib_max=float(rec["lib_max"]),
            lib_gate=0.80,
            db_shortlist_keys=set(rec["shortlist_keys"]),
            k2=int(prm["k2"]),
            tau2=float(prm["tau2"]),
            k3=int(prm["k3"]),
            tau3=float(prm["tau3"]),
            k_tail=int(prm["k_tail"]),
            r_tail=int(prm["r_tail"]),
            tau_tail=float(prm["tau_tail"]),
        )
        mrrs[j] = PU.mrr_at_k(fk, set(rec["truth_keys"]), k=25)
        if info["n_inserted"] > 0:
            n_ins += 1
            n_r2 += int(info["n_r2"])
            n_r3 += int(info["n_r3"])
            n_tail += int(info["n_tail"])
    return mrrs, {"n_inserted": n_ins, "n_r2": n_r2, "n_r3": n_r3, "n_tail": n_tail}


def eval_tiered_nested_oof(
    grid: Sequence[dict[str, Any]],
    obs: Sequence[Mapping[str, Any]],
    arm_rows: Sequence[Mapping[str, Any]],
    db_vec_obs: Sequence[list[float]],
    base_mrr: np.ndarray,
    base_r1: np.ndarray,
    base_canon_by_st: Mapping[str, float],
    inner_train_luts: Mapping[str, Mapping[tuple[str, str, str], list[dict[str, Any]]]],
    outer_test_luts: Mapping[str, Mapping[tuple[str, str, str], list[dict[str, Any]]]],
    m7_weights: Mapping[str, float],
    np_c3: Mapping[str, list[dict[str, Any]]],
    *,
    optimize_np: bool = False,
) -> dict[str, Any]:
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
    np3a_out = np.zeros(len(np3a_recs), dtype=np.float64)
    np3b_out = np.zeros(len(np3b_recs), dtype=np.float64)
    picked: dict[str, dict[str, Any]] = {}
    agg_d = {"n_obs_inserted": 0, "n_inserted_total": 0, "n_r2": 0, "n_r3": 0, "n_tail": 0}
    d3a = {"n_inserted": 0, "n_r2": 0, "n_r3": 0, "n_tail": 0}
    d3b = {"n_inserted": 0, "n_r2": 0, "n_r3": 0, "n_tail": 0}

    for f in uniq_folds:
        tr_idx = np.flatnonzero(folds != f)
        te_idx = np.flatnonzero(folds == f)
        tr_3a, te_3a = np.flatnonzero(f_3a != f), np.flatnonzero(f_3a == f)
        tr_3b, te_3b = np.flatnonzero(f_3b != f), np.flatnonzero(f_3b == f)

        if len(grid) == 1:
            best_prm = dict(grid[0])
        else:
            in_lut = inner_train_luts[f]
            tr_st, tr_ds, tr_base = strata[tr_idx], ds_arr[tr_idx], base_mrr[tr_idx]
            best_i = 0  # index 0 is conservative reference (`P_k1_r2_k2`)
            best_val = -1e9
            for gi, prm in enumerate(grid):
                v_tr, _, _ = _eval_tiered_subset_obs(obs, arm_rows, db_vec_obs, tr_idx, in_lut, prm)
                # Strict non-regression guard on training folds
                ev_m = tr_ds == "enveda_natural_products"
                tb_m = tr_ds == "timsbench_plant_standards"
                if ev_m.any() and float(v_tr[ev_m].mean() - tr_base[ev_m].mean()) < -0.0002:
                    continue
                if tb_m.any() and float(v_tr[tb_m].mean() - tr_base[tb_m].mean()) < -1e-6:
                    continue
                bad = False
                for st_g, tol in (("Class1_twins", -0.0002), ("Class2A_coconut", -1e-6), ("Class2B_unannot", -1e-6)):
                    ms = tr_st == st_g
                    if ms.any() and float(v_tr[ms].mean() - tr_base[ms].mean()) < tol:
                        bad = True
                        break
                if bad:
                    continue
                sc = P2E._m7_on_slice(v_tr, tr_st, m7_weights)
                if optimize_np:
                    v3a, _ = _eval_tiered_subset_np3(np3a_recs, tr_3a, "3a", in_lut, prm)
                    v3b, _ = _eval_tiered_subset_np3(np3b_recs, tr_3b, "3b", in_lut, prm)
                    c12 = sum(
                        float(m7_weights[st_g]) * float(v_tr[tr_st == st_g].mean())
                        for st_g in ("Class1_twins", "Class2A_coconut", "Class2B_unannot")
                        if (tr_st == st_g).any()
                    )
                    sc_np = (
                        c12
                        + float(m7_weights["Class3A_1hop"]) * P2E._bal_np_on_slice(v3a, c_3a[tr_3a])
                        + float(m7_weights["Class3B_cluster"]) * P2E._bal_np_on_slice(v3b, c_3b[tr_3b])
                    )
                    # Joint canonical + NP objective (both must benefit)
                    sc = 0.5 * sc + 0.5 * sc_np
                if sc > best_val:
                    best_val = sc
                    best_i = gi
            best_prm = dict(grid[best_i])
        picked[f] = best_prm

        out_lut = outer_test_luts[f]
        m_te, r1_te, dt = _eval_tiered_subset_obs(obs, arm_rows, db_vec_obs, te_idx, out_lut, best_prm)
        cmrr_out[te_idx] = m_te
        cr1_out[te_idx] = r1_te
        for k in agg_d:
            agg_d[k] += dt[k]

        m3a, d3a_f = _eval_tiered_subset_np3(np3a_recs, te_3a, "3a", out_lut, best_prm)
        np3a_out[te_3a] = m3a
        for k in d3a:
            d3a[k] += d3a_f[k]

        m3b, d3b_f = _eval_tiered_subset_np3(np3b_recs, te_3b, "3b", out_lut, best_prm)
        np3b_out[te_3b] = m3b
        for k in d3b:
            d3b[k] += d3b_f[k]

    canon_summ = PU.summarize_coupled_vs_baseline(cmrr_out, base_mrr, cr1_out, base_r1, obs, m7_weights, n_boot=400)

    def _s_np3(mrr_c: np.ndarray, recs: Sequence[Mapping[str, Any]], coh: np.ndarray, di: Mapping[str, int]) -> dict[str, Any]:
        bv = np.array([float(r["base_mrr"]) for r in recs], dtype=np.float64)
        by_c = {}
        for ck in P2E.NP_COHORTS:
            m = coh == ck
            bc = float(bv[m].mean()) if m.any() else 0.0
            cc = float(mrr_c[m].mean()) if m.any() else 0.0
            by_c[ck] = {"n": int(m.sum()), "base_mrr": round(bc, 5), "cand_mrr": round(cc, 5), "delta": round(cc - bc, 5)}
        bal_b = float(np.mean([by_c[ck]["base_mrr"] for ck in P2E.NP_COHORTS]))
        bal_c = float(np.mean([by_c[ck]["cand_mrr"] for ck in P2E.NP_COHORTS]))
        return {
            "n_mols": len(recs),
            "pooled_base_mrr": round(float(bv.mean()), 5),
            "pooled_cand_mrr": round(float(mrr_c.mean()), 5),
            "pooled_delta": round(float(mrr_c.mean() - bv.mean()), 5),
            "balanced_base_mrr": round(bal_b, 5),
            "balanced_cand_mrr": round(bal_c, 5),
            "balanced_delta": round(bal_c - bal_b, 5),
            "by_cohort": by_c,
            **di,
        }

    np3a_res = _s_np3(np3a_out, np3a_recs, c_3a, d3a)
    np3b_res = _s_np3(np3b_out, np3b_recs, c_3b, d3b)
    np_matched = P2E._compute_np_matched_m7(canon_summ, base_canon_by_st, np3a_res, np3b_res, m7_weights)

    m7 = canon_summ["m7_probes"]
    bs = canon_summ["by_stratum"]
    ev_d = float(canon_summ["by_dataset"]["enveda_natural_products"]["m7_weighted_delta"])
    tb_d = float(canon_summ["by_dataset"]["timsbench_plant_standards"]["m7_weighted_delta"])
    h1 = float(canon_summ["H_top1_overall"])
    return {
        "picked_by_fold": picked,
        "canon_m7": round(float(m7["mean_cand"]), 5),
        "canon_delta": round(float(m7["delta"]), 5),
        "canon_ci95": [round(float(m7["ci_lo"]), 5), round(float(m7["ci_hi"]), 5)],
        "strata_deltas": {k: round(float(bs[k]["delta"]), 5) for k in ("Class1_twins", "Class2A_coconut", "Class2B_unannot", "Class3A_1hop", "Class3B_cluster")},
        "enveda_delta": round(ev_d, 5),
        "timsbench_delta": round(tb_d, 5),
        "h_top1": round(h1, 6),
        "np_bal_m7": np_matched["variants"]["balanced_np"]["m7_cand"],
        "np_bal_delta": np_matched["variants"]["balanced_np"]["delta_vs_base"],
        "np_pool637_delta": np_matched["variants"]["pooled_np_637"]["delta_vs_base"],
        "np_ev_delta": np_matched["variants"]["enveda_np"]["delta_vs_base"],
        "np_tb_delta": np_matched["variants"]["timsbench_np"]["delta_vs_base"],
        "np3a_bal_cand": np3a_res["balanced_cand_mrr"],
        "np3b_bal_cand": np3b_res["balanced_cand_mrr"],
        "diagnostics": agg_d,
        "np3_diag": {"3a": d3a, "3b": d3b},
    }


def _passes_strict_gate(res: Mapping[str, Any], ref: Mapping[str, Any]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if res["canon_delta"] <= ref["canon_delta"] + 1e-6:
        reasons.append(f"canon_delta {res['canon_delta']:+.5f} <= ref {ref['canon_delta']:+.5f}")
    if res["canon_ci95"][0] <= 0.0:
        reasons.append(f"canon CI lo {res['canon_ci95'][0]:+.5f} <= 0")
    if res["np_bal_delta"] <= ref["np_bal_delta"] + 1e-6:
        reasons.append(f"np_bal_delta {res['np_bal_delta']:+.5f} <= ref {ref['np_bal_delta']:+.5f}")
    if res["np_pool637_delta"] <= ref["np_pool637_delta"] + 1e-6:
        reasons.append(f"np_pool637_delta {res['np_pool637_delta']:+.5f} <= ref {ref['np_pool637_delta']:+.5f}")
    if res["enveda_delta"] < -0.0002 - 1e-9:
        reasons.append(f"Enveda {res['enveda_delta']:+.5f} < -0.0002")
    if res["timsbench_delta"] < -1e-9:
        reasons.append(f"TIMS {res['timsbench_delta']:+.5f} < 0.0")
    st = res["strata_deltas"]
    if st["Class1_twins"] < -0.0002 - 1e-9:
        reasons.append(f"C1 {st['Class1_twins']:+.5f} < -0.0002")
    if st["Class2A_coconut"] < -1e-9:
        reasons.append(f"C2A {st['Class2A_coconut']:+.5f} < 0.0")
    if st["Class2B_unannot"] < -1e-9:
        reasons.append(f"C2B {st['Class2B_unannot']:+.5f} < 0.0")
    if res["h_top1"] > 0.0:
        reasons.append(f"H_top1 {res['h_top1']} > 0")
    return (len(reasons) == 0), reasons


def run_single_weight_regime_blind_check(
    merged_full: pd.DataFrame,
    queries_df: pd.DataFrame,
    obs: list[dict[str, Any]],
    base_data: dict[str, dict[str, Any]],
    m7_weights: Mapping[str, float],
    uniq_folds: list[str],
    *,
    k_cut: int = 25,
) -> dict[str, Any]:
    """Evaluate `Fix_R2_3.0_R3_3.0_k1` at `K=k_cut` with ZERO regime knowledge:

    1. Re-ranks every condition's (`base`, `3a`, `3b`) Stage-1 Top-50 candidates using the SINGLE
       production `mass_vnp.STAGE1_WEIGHTS` and cuts strictly to Top-`k_cut`.
    2. Computes Stage-2 virtual scores under two strictly regime-blind protocols:
       - `oof_base_only_weights`: outer-fold weights fitted ONLY on `base` rows in folds `!= f_out`
         and applied identically to `base`, `3a`, AND `3b` in held-out fold `f_out`.
       - `frozen_prod_weights`: exact shipped `mass_vnp.STAGE1_WEIGHTS` + `mass_vnp.STAGE2_WEIGHTS`
         applied uniformly across ALL strata (`Class1`, `Class2A`, `Class2B`, `Class3A`, `Class3B`).
    """
    from pipeline.isomer_rank import mass_vnp as MV

    w_s1 = np.asarray(MV.STAGE1_WEIGHTS, dtype=np.float64)
    w_s2_prod = np.asarray(MV.STAGE2_WEIGHTS, dtype=np.float64)

    # Cut each condition to Stage-1 Top-k_cut using ONLY the single production Stage-1 weights
    sub_by_cond: dict[str, pd.DataFrame] = {}
    for cond in ("base", "3a", "3b"):
        sc = merged_full[merged_full["condition"] == cond].copy()
        s1_single = (
            w_s1[0] * sc["z_ens4"].to_numpy(dtype=np.float64)
            + w_s1[1] * sc["z_h1"].to_numpy(dtype=np.float64)
            + w_s1[2] * sc["ps_modcos"].to_numpy(dtype=np.float64)
            + w_s1[3] * sc["best_logodds"].to_numpy(dtype=np.float64)
            + w_s1[4] * sc["log1p_npar"].to_numpy(dtype=np.float64)
        )
        sc["_s1_single"] = s1_single
        sc = sc.sort_values(["query_idx", "_s1_single"], ascending=[True, False], kind="mergesort")
        sc = sc.groupby("query_idx", sort=False).head(k_cut).reset_index(drop=True)
        q_int = sc["query_idx"].to_numpy(dtype=np.int64)
        sc["z_cv2"] = P2E._zscore_within_group(sc["s_neural_virt"].to_numpy(np.float64), q_int)
        sc["z_w13_h2"] = P2E._zscore_within_group(sc["w13_h2"].to_numpy(np.float64), q_int)
        sc["z_w13_h1"] = P2E._zscore_within_group(sc["w13_h1"].to_numpy(np.float64), q_int)
        sc["z_ana"] = P2E._zscore_within_group(sc["anacross_cond"].to_numpy(np.float64), q_int)
        sub_by_cond[cond] = sc

    # Fit Stage-2 outer-fold weights strictly on `base` rows in folds != f_out
    base_df = sub_by_cond["base"]
    X_base = base_df[["z_cv2", "z_w13_h2", "z_w13_h1", "z_ana", "ps_modcos", "best_logodds", "log1p_npar"]].to_numpy(dtype=np.float64)
    q_base = base_df["query_idx"].to_numpy(dtype=np.int64)
    f_base = base_df["fold"].astype(str).to_numpy()
    y_base = base_df["is_answer"].to_numpy(dtype=bool)
    base_fit = P2E.fit_strict_nested_oof_scores(X_base, y_base, q_base, f_base)
    w_by_fold = {str(f): np.asarray(base_fit["outer_weights"][str(f)], dtype=np.float64) for f in uniq_folds}

    win_grid = [{"k2": 2, "tau2": 3.0, "k3": 1, "tau3": 3.0, "k_tail": 0, "r_tail": 5, "tau_tail": 99.0}]
    out: dict[str, Any] = {
        "k_cut": int(k_cut),
        "stage1_weights": [float(x) for x in w_s1],
        "stage2_prod_weights": [float(x) for x in w_s2_prod],
        "base_oof_weights_by_fold": {f: [round(float(x), 4) for x in w] for f, w in w_by_fold.items()},
        "protocols": {},
    }

    for proto in ("oof_base_only_weights", "frozen_prod_weights"):
        out_luts: dict[str, dict[tuple[str, str, str], list[dict[str, Any]]]] = {f: {} for f in uniq_folds}
        in_luts: dict[str, dict[tuple[str, str, str], list[dict[str, Any]]]] = {f: {} for f in uniq_folds}
        sa_map: dict[str, dict[str, Any]] = {}
        for cond in ("base", "3a", "3b"):
            sc = sub_by_cond[cond]
            Xc = sc[["z_cv2", "z_w13_h2", "z_w13_h1", "z_ana", "ps_modcos", "best_logodds", "log1p_npar"]].to_numpy(dtype=np.float64)
            fc = sc["fold"].astype(str).to_numpy()
            scores_c = np.zeros(len(sc), dtype=np.float64)
            if proto == "frozen_prod_weights":
                scores_c = Xc @ w_s2_prod
            else:
                for f_out in uniq_folds:
                    m_te = fc == f_out
                    if m_te.any():
                        scores_c[m_te] = Xc[m_te] @ w_by_fold[f_out]
            sc_eval = sc.copy()
            sc_eval["score_single"] = scores_c
            if cond in ("3a", "3b"):
                sa_map[cond] = P2E._standalone_metrics(sc_eval, "score_single", queries_df)
            ds_col = sc["dataset"].astype(str).to_numpy()
            mid_col = sc["molecule_id"].astype(str).to_numpy()
            ck_col = sc["comp_key"].astype(str).to_numpy()
            sn_col = sc["s_neural_virt"].to_numpy(dtype=np.float64)
            for f_out in uniq_folds:
                te_rows = np.flatnonzero(fc == f_out)
                if len(te_rows):
                    df_te = pd.DataFrame({
                        "ds": ds_col[te_rows], "mid": mid_col[te_rows], "ck": ck_col[te_rows],
                        "sc": scores_c[te_rows], "sn": sn_col[te_rows],
                    }).sort_values(["ds", "mid", "sc"], ascending=[True, True, False], kind="mergesort")
                    for (ds_k, mid_k), grp in df_te.groupby(["ds", "mid"], sort=False):
                        out_luts[f_out][(cond, str(ds_k), str(mid_k))] = [
                            {"comp_key": str(r.ck), "score_p2_oof": float(r.sc), "s_neural_virt": float(r.sn)}
                            for r in grp.itertuples(index=False)
                        ]
                tr_rows = np.flatnonzero(fc != f_out)
                if len(tr_rows):
                    df_tr = pd.DataFrame({
                        "ds": ds_col[tr_rows], "mid": mid_col[tr_rows], "ck": ck_col[tr_rows],
                        "sc": scores_c[tr_rows], "sn": sn_col[tr_rows],
                    }).sort_values(["ds", "mid", "sc"], ascending=[True, True, False], kind="mergesort")
                    for (ds_k, mid_k), grp in df_tr.groupby(["ds", "mid"], sort=False):
                        in_luts[f_out][(cond, str(ds_k), str(mid_k))] = [
                            {"comp_key": str(r.ck), "score_p2_oof": float(r.sc), "s_neural_virt": float(r.sn)}
                            for r in grp.itertuples(index=False)
                        ]

        proto_res: dict[str, Any] = {
            "standalone_3a_mrr25": sa_map["3a"]["overall_dev_2_3"]["mrr_at_25"],
            "standalone_3b_mrr25": sa_map["3b"]["overall_dev_2_3"]["mrr_at_25"],
            "baselines": {},
        }
        for bname in ("base_0501", "base_w18e"):
            bd = base_data[bname]
            rk = eval_tiered_nested_oof(
                win_grid, obs, bd["arm_rows"], bd["db_vec_obs"], bd["base_mrr"], bd["base_r1"],
                bd["base_canon_by_st"], in_luts, out_luts, m7_weights, bd["np_c3"], optimize_np=False,
            )
            proto_res["baselines"][bname] = rk
            sd = rk["strata_deltas"]
            print(
                f"  [SINGLE-WT {proto}] {bname} K={k_cut} | canon={rk['canon_m7']:.5f} ({rk['canon_delta']:+.5f}, CI={rk['canon_ci95']}) "
                f"| C1={sd['Class1_twins']:+.5f} C2A={sd['Class2A_coconut']:+.5f} C2B={sd['Class2B_unannot']:+.5f} "
                f"C3A={sd['Class3A_1hop']:+.5f} C3B={sd['Class3B_cluster']:+.5f} "
                f"| Ev={rk['enveda_delta']:+.5f} TB={rk['timsbench_delta']:+.5f} H1={rk['h_top1']:.4f} "
                f"| NPbal={rk['np_bal_delta']:+.5f} NP637={rk['np_pool637_delta']:+.5f} "
                f"| s3A={proto_res['standalone_3a_mrr25']:.4f} s3B={proto_res['standalone_3b_mrr25']:.4f}",
                flush=True,
            )
        out["protocols"][proto] = proto_res
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", type=Path, default=RES_DIR / "step_a_tiered_topk_report.json")
    ap.add_argument("--append-single-weight-check", action="store_true", help="Run ONLY the fast single-weight regime-blind check and merge into existing out-json")
    args = ap.parse_args()

    t0 = time.time()
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    queries_df = pd.read_parquet(WORK_DIR / "queries_dev23.parquet")
    BAD.assert_no_casmi(queries_df["dataset"].astype(str).unique().tolist())
    assert set(queries_df["board_split"].astype(str)) == {"dev_2_3"}

    cand_df = pd.read_parquet(WORK_DIR / "top50_candidates_dev23.parquet")
    neural_df = pd.read_parquet(WORK_DIR / "top50_neural_scores_dev23.parquet")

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
    merged_full = cand_df.merge(neural_df[join_cols], on=["dataset", "molecule_id", "smiles"], how="left", validate="many_to_one")
    merged_full["anacross_cond"] = np.where(
        merged_full["condition"].astype(str) == "3b",
        merged_full["anacross_3b"].to_numpy(dtype=np.float64),
        merged_full["anacross_3a"].to_numpy(dtype=np.float64),
    )
    merged_full["log1p_npar"] = np.log1p(np.maximum(merged_full["n_par"].to_numpy(dtype=np.float64), 0.0))

    bs = PU.capture_boardsim_baselines(log=lambda *_: None)
    np_bs = PU.capture_np_class3_baselines(log=lambda *_: None)
    obs = bs["obs"]
    m7_weights = bs["m7_weights"]
    uniq_folds = sorted(queries_df["fold"].astype(str).unique().tolist())

    def _build_nested_luts_for_k(k_cut: int):
        sub_m = merged_full[merged_full["rank"].astype(int) <= k_cut].copy().reset_index(drop=True)
        in_luts: dict[str, dict[tuple[str, str, str], list[dict[str, Any]]]] = {f: {} for f in uniq_folds}
        out_luts: dict[str, dict[tuple[str, str, str], list[dict[str, Any]]]] = {f: {} for f in uniq_folds}
        sa_map: dict[str, dict[str, Any]] = {}
        for cond in ("base", "3a", "3b"):
            sub = sub_m[sub_m["condition"] == cond].copy().reset_index(drop=True)
            q_int = sub["query_idx"].to_numpy(dtype=np.int64)
            folds_c = sub["fold"].astype(str).to_numpy()
            is_ans_c = sub["is_answer"].to_numpy(dtype=bool)
            sub["z_cv2"] = P2E._zscore_within_group(sub["s_neural_virt"].to_numpy(np.float64), q_int)
            sub["z_w13_h2"] = P2E._zscore_within_group(sub["w13_h2"].to_numpy(np.float64), q_int)
            sub["z_w13_h1"] = P2E._zscore_within_group(sub["w13_h1"].to_numpy(np.float64), q_int)
            sub["z_ana"] = P2E._zscore_within_group(sub["anacross_cond"].to_numpy(np.float64), q_int)
            X_full = sub[["z_cv2", "z_w13_h2", "z_w13_h1", "z_ana", "ps_modcos", "best_logodds", "log1p_npar"]].to_numpy(dtype=np.float64)
            f_fit = P2E.fit_strict_nested_oof_scores(X_full, is_ans_c, q_int, folds_c)
            sub["score_p2_oof"] = f_fit["outer_oof"]
            if cond in ("3a", "3b"):
                sa_map[cond] = P2E._standalone_metrics(sub, "score_p2_oof", queries_df)
            ds_col = sub["dataset"].astype(str).to_numpy()
            mid_col = sub["molecule_id"].astype(str).to_numpy()
            ck_col = sub["comp_key"].astype(str).to_numpy()
            sn_col = sub["s_neural_virt"].to_numpy(dtype=np.float64)
            for f_out in uniq_folds:
                te_rows = np.flatnonzero(folds_c == f_out)
                if len(te_rows):
                    df_te = pd.DataFrame({
                        "ds": ds_col[te_rows], "mid": mid_col[te_rows], "ck": ck_col[te_rows],
                        "sc": f_fit["outer_oof"][te_rows], "sn": sn_col[te_rows],
                    }).sort_values(["ds", "mid", "sc"], ascending=[True, True, False], kind="mergesort")
                    for (ds_k, mid_k), grp in df_te.groupby(["ds", "mid"], sort=False):
                        out_luts[f_out][(cond, str(ds_k), str(mid_k))] = [
                            {"comp_key": str(r.ck), "score_p2_oof": float(r.sc), "s_neural_virt": float(r.sn)}
                            for r in grp.itertuples(index=False)
                        ]
                tr_rows = np.flatnonzero(folds_c != f_out)
                if len(tr_rows):
                    df_tr = pd.DataFrame({
                        "ds": ds_col[tr_rows], "mid": mid_col[tr_rows], "ck": ck_col[tr_rows],
                        "sc": f_fit["inner_train_scores"][f_out][tr_rows], "sn": sn_col[tr_rows],
                    }).sort_values(["ds", "mid", "sc"], ascending=[True, True, False], kind="mergesort")
                    for (ds_k, mid_k), grp in df_tr.groupby(["ds", "mid"], sort=False):
                        in_luts[f_out][(cond, str(ds_k), str(mid_k))] = [
                            {"comp_key": str(r.ck), "score_p2_oof": float(r.sc), "s_neural_virt": float(r.sn)}
                            for r in grp.itertuples(index=False)
                        ]
        return in_luts, out_luts, sa_map, len(sub_m)

    # Build base_data early so --append-single-weight-check can run in ~15s
    def _build_base_data_map() -> dict[str, dict[str, Any]]:
        out_bd: dict[str, dict[str, Any]] = {}
        strata_arr = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
        for bname in ("base_0501", "base_w18e"):
            arm_rows = bs["arms"][bname]
            base_mrr = np.array([float(r["base_mrr"]) for r in arm_rows], dtype=np.float64)
            base_r1 = np.array(
                [bool(r["top25_keys"] and r["top25_keys"][0] in set(o["truth_keys"])) for o, r in zip(obs, arm_rows)],
                dtype=bool,
            )
            db_vec_obs: list[list[float]] = []
            for o, r in zip(obs, arm_rows):
                k2c = key_to_cv2.get((str(o["dataset"]), str(o["molecule_id"])), {})
                db_vec_obs.append([float(k2c.get(k, float("nan"))) for k in r["top25_keys"][:25]])

            np_c3 = P2E.build_real_np_class3_records(np_bs, bname, key_to_cv2, db_max_cv2)
            for st_key in ("np_3a", "np_3b"):
                for rec in np_c3[st_key]:
                    k2c = key_to_cv2.get((rec["dataset"], rec["molecule_id"]), {})
                    rec["db_top25_n"] = [float(k2c.get(k, float("nan"))) for k in rec["top25_keys"][:25]]

            base_canon_by_st = {st: float(base_mrr[strata_arr == st].mean()) for st in m7_weights}
            out_bd[bname] = {
                "arm_rows": arm_rows,
                "base_mrr": base_mrr,
                "base_r1": base_r1,
                "db_vec_obs": db_vec_obs,
                "np_c3": np_c3,
                "base_canon_by_st": base_canon_by_st,
            }
        return out_bd

    if args.append_single_weight_check:
        base_data = _build_base_data_map()
        sw_res = run_single_weight_regime_blind_check(merged_full, queries_df, obs, base_data, m7_weights, uniq_folds, k_cut=25)
        rep = json.loads(args.out_json.read_text(encoding="utf-8"))
        rep["single_weight_regime_blind_check"] = sw_res
        args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(f"Updated {args.out_json} with single_weight_regime_blind_check in {time.time() - t0:.1f}s", flush=True)
        return 0

    # Build strict nested OOF LUTs for K = 50 (full), 35, 25
    luts_by_k: dict[int, tuple[dict, dict, dict]] = {}
    for k_cut in (50, 35, 25):
        inner_luts, outer_luts, sa_map, n_rows_k = _build_nested_luts_for_k(k_cut)
        luts_by_k[k_cut] = (inner_luts, outer_luts, sa_map)
        s3a, s3b = sa_map["3a"], sa_map["3b"]
        print(
            f"[K={k_cut:2d}] rows={n_rows_k:6d} | standalone 3A={s3a['overall_dev_2_3']['mrr_at_25']:.4f} "
            f"(Ev={s3a['enveda_natural_products']['mrr_at_25']:.4f}, TB={s3a['timsbench_plant_standards']['mrr_at_25']:.4f}) "
            f"| 3B={s3b['overall_dev_2_3']['mrr_at_25']:.4f} "
            f"(Ev={s3b['enveda_natural_products']['mrr_at_25']:.4f}, TB={s3b['timsbench_plant_standards']['mrr_at_25']:.4f})",
            flush=True,
        )

    # Precompute DB top-25 neural score vectors per baseline
    base_data: dict[str, dict[str, Any]] = {}
    for bname in ("base_0501", "base_w18e"):
        arm_rows = bs["arms"][bname]
        base_mrr = np.array([float(r["base_mrr"]) for r in arm_rows], dtype=np.float64)
        base_r1 = np.array(
            [bool(r["top25_keys"] and r["top25_keys"][0] in set(o["truth_keys"])) for o, r in zip(obs, arm_rows)],
            dtype=bool,
        )
        db_vec_obs: list[list[float]] = []
        for o, r in zip(obs, arm_rows):
            k2c = key_to_cv2.get((str(o["dataset"]), str(o["molecule_id"])), {})
            db_vec_obs.append([float(k2c.get(k, float("nan"))) for k in r["top25_keys"][:25]])

        np_c3 = P2E.build_real_np_class3_records(np_bs, bname, key_to_cv2, db_max_cv2)
        for st_key in ("np_3a", "np_3b"):
            for rec in np_c3[st_key]:
                k2c = key_to_cv2.get((rec["dataset"], rec["molecule_id"]), {})
                rec["db_top25_n"] = [float(k2c.get(k, float("nan"))) for k in rec["top25_keys"][:25]]

        strata_arr = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
        base_canon_by_st = {st: float(base_mrr[strata_arr == st].mean()) for st in m7_weights}
        base_data[bname] = {
            "arm_rows": arm_rows,
            "base_mrr": base_mrr,
            "base_r1": base_r1,
            "db_vec_obs": db_vec_obs,
            "np_c3": np_c3,
            "base_canon_by_st": base_canon_by_st,
        }

    # --- Part 1: Tiered KEEP1 Ladder Ablation (at K=50, strict nested 5-fold OOF) ---
    ref_prm = {"k2": 2, "tau2": 3.0, "k3": 0, "tau3": 99.0, "k_tail": 0, "r_tail": 5, "tau_tail": 99.0}

    # Named policy grids (strictly nested 5-fold OOF where len > 1, plus clean fixed reference configs)
    policy_specs: list[tuple[str, list[dict[str, Any]], bool]] = [
        ("Ref_P_k1_r2_k2_tau3.0", [dict(ref_prm)], False),
        ("Ref_P_k1_r2_k1_tau3.0", [{**ref_prm, "k2": 1}], False),
        # 2-tier R2 + R3 (strict nested OOF over tau3 in {1.5, 2.0, 2.5, 3.0})
        ("T2_R2_R3_k3_1_oof", [dict(ref_prm)] + [{**ref_prm, "k3": 1, "tau3": t3} for t3 in (3.0, 2.5, 2.0, 1.5)], False),
        ("T2_R2_R3_k3_2_oof", [dict(ref_prm)] + [{**ref_prm, "k3": 2, "tau3": t3} for t3 in (3.0, 2.5, 2.0, 1.5)], False),
        ("T2_R2_R3_k3_1_np_oof", [dict(ref_prm)] + [{**ref_prm, "k3": 1, "tau3": t3} for t3 in (3.0, 2.5, 2.0, 1.5)], True),
        # 2-tier R2 + Tail slot-wise (r_tail=5 or 6, tau_tail in {2.0, 1.5, 1.0, 0.5})
        ("T2_R2_Tail5_k2_oof", [dict(ref_prm)] + [{**ref_prm, "k_tail": 2, "r_tail": 5, "tau_tail": tt} for tt in (2.0, 1.5, 1.0, 0.5)], False),
        ("T2_R2_Tail6_k2_oof", [dict(ref_prm)] + [{**ref_prm, "k_tail": 2, "r_tail": 6, "tau_tail": tt} for tt in (2.0, 1.5, 1.0, 0.5)], False),
        ("T2_R2_Tail5_k3_oof", [dict(ref_prm)] + [{**ref_prm, "k_tail": 3, "r_tail": 5, "tau_tail": tt} for tt in (2.0, 1.5, 1.0, 0.5)], False),
        ("T2_R2_Tail6_k3_oof", [dict(ref_prm)] + [{**ref_prm, "k_tail": 3, "r_tail": 6, "tau_tail": tt} for tt in (2.0, 1.5, 1.0, 0.5)], False),
        # 3-tier R2 + R3 + Tail (strict nested OOF)
        ("T3_R2_R3_Tail5_oof", [dict(ref_prm)] + [
            {**ref_prm, "k3": k3, "tau3": t3, "k_tail": kt, "r_tail": 5, "tau_tail": tt}
            for k3 in (1, 2) for t3 in (3.0, 2.5, 2.0) for kt in (2, 3) for tt in (2.0, 1.5, 1.0, 0.5)
        ], False),
        ("T3_R2_R3_Tail6_oof", [dict(ref_prm)] + [
            {**ref_prm, "k3": k3, "tau3": t3, "k_tail": kt, "r_tail": 6, "tau_tail": tt}
            for k3 in (1, 2) for t3 in (3.0, 2.5, 2.0) for kt in (2, 3) for tt in (2.0, 1.5, 1.0, 0.5)
        ], False),
        ("T3_R2_R3_Tail5_np_oof", [dict(ref_prm)] + [
            {**ref_prm, "k3": k3, "tau3": t3, "k_tail": kt, "r_tail": 5, "tau_tail": tt}
            for k3 in (1, 2) for t3 in (3.0, 2.5, 2.0) for kt in (2, 3) for tt in (2.0, 1.5, 1.0, 0.5)
        ], True),
        # Fixed diagnostic points (clean zero-tuning reference!)
        ("Fix_R2_3.0_R3_3.0_k1", [{**ref_prm, "k3": 1, "tau3": 3.0}], False),
        ("Fix_R2_3.0_R3_2.5_k1", [{**ref_prm, "k3": 1, "tau3": 2.5}], False),
        ("Fix_R2_3.0_R3_2.0_k1", [{**ref_prm, "k3": 1, "tau3": 2.0}], False),
        ("Fix_R2_3.0_T5_2.0_k2", [{**ref_prm, "k_tail": 2, "r_tail": 5, "tau_tail": 2.0}], False),
        ("Fix_R2_3.0_T5_1.5_k2", [{**ref_prm, "k_tail": 2, "r_tail": 5, "tau_tail": 1.5}], False),
        ("Fix_R2_3.0_T6_2.0_k2", [{**ref_prm, "k_tail": 2, "r_tail": 6, "tau_tail": 2.0}], False),
        ("Fix_R2_3.0_T6_1.5_k2", [{**ref_prm, "k_tail": 2, "r_tail": 6, "tau_tail": 1.5}], False),
        ("Fix_R2_3.0_T6_1.0_k2", [{**ref_prm, "k_tail": 2, "r_tail": 6, "tau_tail": 1.0}], False),
        ("Fix_3T_3.0_2.5_T6_1.5", [{**ref_prm, "k3": 1, "tau3": 2.5, "k_tail": 2, "r_tail": 6, "tau_tail": 1.5}], False),
        ("Fix_3T_3.0_3.0_T6_2.0", [{**ref_prm, "k3": 1, "tau3": 3.0, "k_tail": 2, "r_tail": 6, "tau_tail": 2.0}], False),
    ]

    in50, out50, _ = luts_by_k[50]
    tiered_results: dict[str, dict[str, Any]] = {"base_0501": {}, "base_w18e": {}}
    print("\n=== PART 1: TIERED KEEP1 LADDER (K=50, strict nested OOF) ===", flush=True)
    for bname in ("base_0501", "base_w18e"):
        bd = base_data[bname]
        print(f"\n--- {bname} ---", flush=True)
        ref_res = None
        for pname, grid, opt_np in policy_specs:
            res = eval_tiered_nested_oof(
                grid, obs, bd["arm_rows"], bd["db_vec_obs"], bd["base_mrr"], bd["base_r1"],
                bd["base_canon_by_st"], in50, out50, m7_weights, bd["np_c3"], optimize_np=opt_np,
            )
            if pname == "Ref_P_k1_r2_k2_tau3.0":
                ref_res = res
                passed, reasons = False, ["reference"]
            else:
                passed, reasons = _passes_strict_gate(res, ref_res)
            res["beats_ref_strict_gate"] = passed
            res["gate_reasons"] = reasons
            tiered_results[bname][pname] = res
            st = res["strata_deltas"]
            tag = "PASS_GATE" if passed else "no"
            print(
                f"  {pname:24s} | canon={res['canon_m7']:.5f} ({res['canon_delta']:+.5f} [{res['canon_ci95'][0]:+.5f}, {res['canon_ci95'][1]:+.5f}]) "
                f"| C1={st['Class1_twins']:+.4f} C2A={st['Class2A_coconut']:+.4f} C2B={st['Class2B_unannot']:+.4f} "
                f"C3A={st['Class3A_1hop']:+.4f} C3B={st['Class3B_cluster']:+.4f} "
                f"| Ev={res['enveda_delta']:+.4f} TB={res['timsbench_delta']:+.4f} H1={res['h_top1']:.4f} "
                f"| NPbal={res['np_bal_delta']:+.5f} NPp={res['np_pool637_delta']:+.5f} | {tag}",
                flush=True,
            )

    # Identify any tiered policy passing strict gate on BOTH base_0501 and base_w18e
    passing_both = [
        pname for pname, _, _ in policy_specs
        if pname != "Ref_P_k1_r2_k2_tau3.0"
        and tiered_results["base_0501"][pname]["beats_ref_strict_gate"]
        and tiered_results["base_w18e"][pname]["beats_ref_strict_gate"]
    ]
    print(f"\nPolicies beating P_k1_r2_k2 under STRICT gate on BOTH baselines: {passing_both}", flush=True)

    # Pick winning policy for Part 2 Top-K ablation
    if passing_both:
        # Prefer cleanest OOF or highest average canonical+NP gain among passing policies
        passing_both.sort(
            key=lambda p: (
                tiered_results["base_w18e"][p]["canon_delta"] + tiered_results["base_0501"][p]["canon_delta"],
                tiered_results["base_w18e"][p]["np_bal_delta"] + tiered_results["base_0501"][p]["np_bal_delta"],
            ),
            reverse=True,
        )
        winner_name = passing_both[0]
        winner_spec = next(g for n, g, _ in policy_specs if n == winner_name)
        winner_opt_np = next(o for n, _, o in policy_specs if n == winner_name)
    else:
        winner_name = "Ref_P_k1_r2_k2_tau3.0"
        winner_spec = [dict(ref_prm)]
        winner_opt_np = False

    # --- Part 2: Stage-1 Top-K (25 vs 35 vs 50) Cut Ablation ---
    print(f"\n=== PART 2: STAGE-1 TOP-K CUT ABLATION (25 vs 35 vs 50) — Ref & Winner ({winner_name}) ===", flush=True)
    topk_results: dict[str, dict[str, Any]] = {}
    eval_pols = [("Ref_P_k1_r2_k2_tau3.0", [dict(ref_prm)], False)]
    if winner_name != "Ref_P_k1_r2_k2_tau3.0":
        eval_pols.append((winner_name, winner_spec, winner_opt_np))
    # Also check best fixed tiered candidate if different from winner, for full transparency
    for pname, grid, opt_np in eval_pols:
        topk_results[pname] = {}
        for bname in ("base_0501", "base_w18e"):
            bd = base_data[bname]
            topk_results[pname][bname] = {}
            ref50_canon = None
            ref50_np = None
            for k_cut in (50, 35, 25):
                ink, outk, sa_k = luts_by_k[k_cut]
                res_k = eval_tiered_nested_oof(
                    grid, obs, bd["arm_rows"], bd["db_vec_obs"], bd["base_mrr"], bd["base_r1"],
                    bd["base_canon_by_st"], ink, outk, m7_weights, bd["np_c3"], optimize_np=opt_np,
                )
                s3a, s3b = sa_k["3a"], sa_k["3b"]
                res_k["standalone_3a_mrr25"] = s3a["overall_dev_2_3"]["mrr_at_25"]
                res_k["standalone_3b_mrr25"] = s3b["overall_dev_2_3"]["mrr_at_25"]
                if k_cut == 50:
                    ref50_canon = res_k["canon_delta"]
                    ref50_np = res_k["np_bal_delta"]
                res_k["pct_canon_vs_k50"] = round(100.0 * res_k["canon_delta"] / ref50_canon, 2) if ref50_canon else 0.0
                res_k["pct_np_bal_vs_k50"] = round(100.0 * res_k["np_bal_delta"] / ref50_np, 2) if ref50_np else 0.0
                topk_results[pname][bname][f"K{k_cut}"] = res_k
                print(
                    f"  [{pname}] {bname} K={k_cut:2d} | canon={res_k['canon_delta']:+.5f} ({res_k['pct_canon_vs_k50']:5.1f}% of K50) "
                    f"[{res_k['canon_ci95'][0]:+.5f}, {res_k['canon_ci95'][1]:+.5f}] "
                    f"| Ev={res_k['enveda_delta']:+.4f} TB={res_k['timsbench_delta']:+.4f} H1={res_k['h_top1']:.4f} "
                    f"| NPbal={res_k['np_bal_delta']:+.5f} ({res_k['pct_np_bal_vs_k50']:5.1f}%) NPp={res_k['np_pool637_delta']:+.5f} "
                    f"| s3A={res_k['standalone_3a_mrr25']:.4f} s3B={res_k['standalone_3b_mrr25']:.4f}",
                    flush=True,
                )

    sw_res = run_single_weight_regime_blind_check(merged_full, queries_df, obs, base_data, m7_weights, uniq_folds, k_cut=25)
    report = {
        "schema_version": "w19a_step_a_tiered_topk/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "strict_nested_oof": True,
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "passing_strict_gate_both_baselines": passing_both,
        "selected_winner": winner_name,
        "tiered_ablation_k50": tiered_results,
        "topk_ablation": topk_results,
        "single_weight_regime_blind_check": sw_res,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {args.out_json} in {report['elapsed_seconds']}s | WINNER = {winner_name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
