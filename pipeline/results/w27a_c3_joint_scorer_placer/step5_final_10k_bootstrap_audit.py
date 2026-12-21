#!/usr/bin/env python3
"""Wave 27A Step 5: Definitive 10,000-Repeat Cluster-Paired Bootstrap Audit,
Explicit `tau1` Cliff Audit, Frozen-Mean Production Replay, and Cross-Baseline (`base_0501`) Check!

Evaluates side-by-side (0.0 CU, 0 CASMI, 0 `sealed_1_3`, 0 `final_slice_t1`, 0 lines in `stage.py`/`fusion.py`):
  - Exact Reference Baselines: `base_0501_w22b` (0.50707), `w24b K1` (0.51260),
    `w26c_t30` (0.51623 OOF / 0.51606 prod), `w26c_t20` (0.51686 OOF / 0.51669 prod), `w26c_k1` (0.51405 OOF)
  - Arm A Alone: `ArmA_C1_t20` (`C1_centered_3a_only` + exact `w26c_t20`)
  - Arm B Alone: `ArmB_T0_gap_OOF` (`w24b` + `gap_p2` Tier-0) & `ArmB_T1_ana050_gf05_OOF` (`w24b` + Tier-1)
  - Arm C Joint (Strict Double-Nested 5-Fold OOF):
      * `ArmC_T0_OOF_unbuf`       — Tier-0 strict double-nested OOF (`0` lines outside `mass_vnp.py`!)
      * `ArmC_T0_OOF_buf050`      — Tier-0 strict double-nested OOF WITH explicit `+0.50` inner-fold cliff buffer!
      * `ArmC_T1_OOF_unbuf`       — Tier-1 (`ana050_gf05`) strict double-nested OOF (for exact Tier-0 vs Tier-1 proof!)
  - Arm C Joint (Clean Frozen Operating Points — Both Outer-Fold OOF Scorer AND Frozen-Mean Production Scorer!):
      * `ArmC_T0_Flagship_gf05_g03_t30`   (`mkey=t0_gf05, a_gap=0.3, tau1=3.0`, +1.00 full cliff buffer!)
      * `ArmC_T0_Frontier_gf05_g03_n05_t30` (`mkey=t0_gf05, a_gap=0.3, a_np=0.5, tau1=3.0`, +0.50 cliff buffer!)
      * `ArmC_T0_Frontier_gf05_g03_n05_t275` (`mkey=t0_gf05, a_gap=0.3, a_np=0.5, tau1=2.75`, +0.25 cliff buffer!)
      * `ArmC_T0_Minimal_gap04_t30`        (`mkey=cv2, a_gap=0.4, tau1=3.0`, +0.75 buffer, 1 placement knob!)
      * `ArmC_T0_Fi10_gap03_t25`           (`mkey=t0_fi10, a_gap=0.3, tau1=2.5`)
      * `ArmC_T0_KEEP1_gf05`               (strict Rank-1 locked `KEEP1` twin!)
  - Cross-Baseline Robustness on `base_0501` (WITHOUT `w22b`!) with `n_boot = 10,000`!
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
from pipeline.isomer_rank import mass_vnp as MV  # noqa: E402
from pipeline.results.w19a_mass_vnp import phase2_eval_coupled_boardsim as W19A_E  # noqa: E402
from pipeline.results.w19a_mass_vnp import placement_utils as PU  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import phase2_eval_coupled_boardsim as W20C_E  # noqa: E402
from pipeline.results.w22b_lib_promotion_guard.eval_boardsim_oof import make_c1_sensitivity_presets  # noqa: E402
from pipeline.results.w24b_u2_tier01_rxns import phase2_build_delta_pool as P2B  # noqa: E402
from pipeline.results.w24b_u2_tier01_rxns import phase2_eval_coupled_boardsim as W24B_E  # noqa: E402
from pipeline.results.w26c_c3_tail_placement import step1_oracle_and_diagnostics as W26C_S1  # noqa: E402
from pipeline.results.w26c_c3_tail_placement import step2_family_sweep_oof as W26C_S2  # noqa: E402
from pipeline.results.w26c_c3_tail_placement import step3_final_10k_bootstrap_audit as W26C_S3  # noqa: E402
from pipeline.results.w27a_c3_joint_scorer_placer import step1_parity_and_xray as W27A_S1  # noqa: E402
from pipeline.results.w27a_c3_joint_scorer_placer import step2_armA_scorer_oof as A2  # noqa: E402
from pipeline.results.w27a_c3_joint_scorer_placer import step3_armB_placer_oof as B3  # noqa: E402
from pipeline.results.w27a_c3_joint_scorer_placer import step4_armC_joint_oof as C4  # noqa: E402

RES_DIR = Path(__file__).resolve().parent
N_BOOT = 10000


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_w24b_frozen_prod_luts(
    sub_by_cond: Mapping[str, pd.DataFrame],
    uniq_folds: Sequence[str],
) -> dict[str, dict[tuple[str, str, str], list[dict[str, Any]]]]:
    """Build exact `MV.V2_U2_STAGE2_WEIGHTS` frozen-mean production lookup tables (matches `w26c` prod `0.51606`/`0.51669`)."""
    w_prod = np.asarray(MV.V2_U2_STAGE2_WEIGHTS, dtype=np.float64)
    fcols = list(W24B_E.W24B_U2_FEAT_COLS)
    luts: dict[str, dict[tuple[str, str, str], list[dict[str, Any]]]] = {f: {} for f in uniq_folds}
    for cond in ("base", "3a", "3b"):
        sub = sub_by_cond[cond]
        X = np.nan_to_num(sub[fcols].to_numpy(dtype=np.float64), nan=0.0)
        sc = X @ w_prod
        fc = sub["fold"].astype(str).to_numpy()
        df_c = pd.DataFrame({
            "fold": fc,
            "ds": sub["dataset"].astype(str).to_numpy(),
            "mid": sub["molecule_id"].astype(str).to_numpy(),
            "ck": sub["comp_key"].astype(str).to_numpy(),
            "sc": sc,
            "sn": sub["s_neural_virt"].to_numpy(dtype=np.float64),
            "ps": sub["ps_modcos"].to_numpy(dtype=np.float64),
            "bps": sub["batch_ps_modcos"].to_numpy(dtype=np.float64),
        }).sort_values(["fold", "ds", "mid", "sc"], ascending=[True, True, True, False], kind="mergesort")
        for (f_out, dk, mk), grp in df_c.groupby(["fold", "ds", "mid"], sort=False):
            luts[str(f_out)][(cond, str(dk), str(mk))] = [
                {"comp_key": str(r.ck), "score_p2_oof": float(r.sc), "s_neural_virt": float(r.sn), "ps_modcos": float(r.ps), "batch_ps_modcos": float(r.bps)}
                for r in grp.itertuples(index=False)
            ]
    return luts


def eval_nested_with_cliff_buffer(
    grid: Sequence[dict[str, Any]],
    fallback_prm: Mapping[str, Any],
    out_cache: Sequence[Mapping[str, Any]],
    in_caches: Mapping[str, Sequence[Mapping[str, Any]]],
    np3a_cache: Sequence[Mapping[str, Any]],
    np3b_cache: Sequence[Mapping[str, Any]],
    obs: Sequence[Mapping[str, Any]],
    ref_in: Mapping[str, np.ndarray],
    base_mrr: np.ndarray,
    base_r1: np.ndarray,
    m7_weights: Mapping[str, float],
    uniq_folds: Sequence[str],
    *,
    inner_cliff_buf: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, dict[str, Any]], int, int]:
    """Strict double-nested 5-fold OOF selector with optional explicit inner-fold `tau1 - inner_cliff_buf` H_top1==0 guard!"""
    folds = np.asarray([str(o["fold"]) for o in obs], dtype=object)
    strata = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    ds_arr = np.asarray([str(o["dataset"]) for o in obs], dtype=object)

    cmrr = np.zeros(len(obs), dtype=np.float64)
    cr1 = np.zeros(len(obs), dtype=bool)
    picked: dict[str, dict[str, Any]] = {}
    tot_ins = 0
    tot_r1 = 0

    for f_out in uniq_folds:
        tr_idx = np.flatnonzero(folds != f_out)
        te_idx = np.flatnonzero(folds == f_out)
        if len(grid) == 1:
            best_p = dict(grid[0])
        else:
            tr_st, tr_ds = strata[tr_idx], ds_arr[tr_idx]
            tr_ref, tr_base, tr_br1 = ref_in[f_out][tr_idx], base_mrr[tr_idx], base_r1[tr_idx]
            best_p = dict(fallback_prm)
            best_sc = -1e9
            for prm in grid:
                # If inner_cliff_buf > 0 and allow_r1: verify H_top1 == 0 even at tau1 - inner_cliff_buf!
                if inner_cliff_buf > 0.0 and bool(prm.get("allow_r1", True)):
                    prm_buf = {**prm, "tau1": float(prm["tau1"]) - float(inner_cliff_buf)}
                    _, r1_buf, _, _ = B3.eval_cache_slice(in_caches[f_out], tr_idx, B3.place_sufmax_v2, prm_buf)
                    if bool(np.any(tr_br1 & (~r1_buf))):
                        continue
                m_tr, r1_tr, _, _ = B3.eval_cache_slice(in_caches[f_out], tr_idx, B3.place_sufmax_v2, prm)
                met = W26C_S2.quick_metrics_vs_ref(m_tr, tr_ref, tr_base, r1_tr, tr_br1, tr_st, tr_ds, m7_weights)
                if met["h1"] > 1e-12:
                    continue
                if met["ev_vs_ref"] < -0.0002 or met["ev_vs_base"] < -0.0002:
                    continue
                if met["tb_vs_ref"] < -1e-9 or met["tb_vs_base"] < -1e-9:
                    continue
                if met["c1_vs_ref"] < -0.0002:
                    continue
                if met["c2b_vs_ref"] < -0.0001:
                    continue
                if met["m7"] > best_sc:
                    best_sc = met["m7"]
                    best_p = dict(prm)
        picked[f_out] = best_p
        m_te, r1_te, ni, nr1 = B3.eval_cache_slice(out_cache, te_idx, B3.place_sufmax_v2, best_p)
        cmrr[te_idx] = m_te
        cr1[te_idx] = r1_te
        tot_ins += ni
        tot_r1 += nr1

    np3a = B3.eval_np_by_fold(np3a_cache, B3.place_sufmax_v2, picked)
    np3b = B3.eval_np_by_fold(np3b_cache, B3.place_sufmax_v2, picked)
    return cmrr, cr1, np3a, np3b, picked, tot_ins, tot_r1


def cliff_audit_one(
    base_prm: Mapping[str, Any],
    cache: Sequence[Mapping[str, Any]],
    all_idx: np.ndarray,
    base_r1: np.ndarray,
) -> dict[str, Any]:
    """Find exact `tau1` cliff boundary (highest `tau1` on 0.125 grid where `H_top1 > 0`) and safety buffer."""
    op_tau = float(base_prm["tau1"])
    first_h1_tau = None
    first_h1_cnt = 0
    curve = []
    for t1 in [round(op_tau - 0.125 * k, 3) for k in range(0, 17)]:
        if t1 < 0.0:
            break
        _, r1, _, nr1 = B3.eval_cache_slice(cache, all_idx, B3.place_sufmax_v2, {**base_prm, "tau1": t1})
        hc = int(np.sum(base_r1 & (~r1)))
        curve.append({"tau1": t1, "h1_cnt": hc, "n_r1": nr1})
        if hc > 0 and first_h1_tau is None:
            first_h1_tau = t1
            first_h1_cnt = hc
            break
    buf = round(op_tau - first_h1_tau, 3) if first_h1_tau is not None else 9.99
    return {
        "op_tau1": op_tau,
        "first_h1_tau1": first_h1_tau,
        "first_h1_cnt": first_h1_cnt,
        "cliff_buffer": buf,
        "curve": curve,
    }


def load_bd_for_arm(
    arm_name: str,
    bs: Mapping[str, Any],
    np_bs: Mapping[str, Any],
    key_to_cv2: Mapping,
    db_max_cv2: Mapping,
    key_to_prior: Mapping,
) -> dict[str, Any]:
    obs = bs["obs"]
    m7_weights = bs["m7_weights"]
    strata_arr = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    arm_rows = bs["arms"][arm_name]
    base_mrr = np.array([float(r["base_mrr"]) for r in arm_rows], dtype=np.float64)
    base_r1 = np.array(
        [bool(r["top25_keys"] and r["top25_keys"][0] in set(o["truth_keys"])) for o, r in zip(obs, arm_rows)],
        dtype=bool,
    )
    db_vec_obs = [
        [float(key_to_cv2.get((str(o["dataset"]), str(o["molecule_id"])), {}).get(k, float("nan"))) for k in r["top25_keys"][:25]]
        for o, r in zip(obs, arm_rows)
    ]
    db_prior_obs = [
        [float(key_to_prior.get((str(o["dataset"]), str(o["molecule_id"])), {}).get(k, float("nan"))) for k in r["top25_keys"][:25]]
        for o, r in zip(obs, arm_rows)
    ]
    np_c3 = W19A_E.build_real_np_class3_records(np_bs, arm_name, key_to_cv2, db_max_cv2)
    for st_key in ("np_3a", "np_3b"):
        for rec in np_c3[st_key]:
            dm = (rec["dataset"], rec["molecule_id"])
            k2c = key_to_cv2.get(dm, {})
            k2p = key_to_prior.get(dm, {})
            rec["db_top25_n"] = [float(k2c.get(k, float("nan"))) for k in rec["top25_keys"][:25]]
            rec["db_top25_prior"] = [float(k2p.get(k, float("nan"))) for k in rec["top25_keys"][:25]]
            rec["shortlist_set"] = frozenset(rec["shortlist_keys"])
            rec["truth_set"] = frozenset(rec["truth_keys"])
    return {
        "arm_rows": arm_rows,
        "base_mrr": base_mrr,
        "base_r1": base_r1,
        "db_vec_obs": db_vec_obs,
        "db_prior_obs": db_prior_obs,
        "np_c3": np_c3,
        "base_canon_by_st": {st: float(base_mrr[strata_arr == st].mean()) for st in m7_weights},
    }


def main() -> int:
    t0 = time.time()
    ctx = W26C_S1.load_w24b_eval_context()
    obs = ctx["obs"]
    bd = ctx["bd"]
    m7_weights = ctx["m7_weights"]
    presets = ctx["presets"]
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

    # Build double-nested C1_centered_3a_only scorer LUTs (outer OOF, inner OOF, AND frozen-mean prod!)
    c1_sys = C4.build_double_nested_scorer_luts(sub_by_cond, C4.C1_FEAT_COLS, uniq_folds, w_3b=0.0)
    w24b_prod_luts = build_w24b_frozen_prod_luts(sub_by_cond, uniq_folds)

    log("Building rich caches (W24B OOF, W24B Prod, C1 OOF, C1 Prod, inner folds, NP-637)...")
    w24b_out = B3.build_rich_obs_cache(obs, bd, luts_w24b["out_luts"], db_ch, v_rich, is_in_lut=False)
    w24b_in = {f: B3.build_rich_obs_cache(obs, bd, luts_w24b["in_luts"], db_ch, v_rich, is_in_lut=True, fold_for_in=f) for f in uniq_folds}
    w24b_np3a = B3.build_rich_np_cache(bd["np_c3"]["np_3a"], "3a", luts_w24b["out_luts"], db_ch, v_rich)
    w24b_np3b = B3.build_rich_np_cache(bd["np_c3"]["np_3b"], "3b", luts_w24b["out_luts"], db_ch, v_rich)

    w24b_prod_out = B3.build_rich_obs_cache(obs, bd, w24b_prod_luts, db_ch, v_rich, is_in_lut=False)
    w24b_prod_np3a = B3.build_rich_np_cache(bd["np_c3"]["np_3a"], "3a", w24b_prod_luts, db_ch, v_rich)
    w24b_prod_np3b = B3.build_rich_np_cache(bd["np_c3"]["np_3b"], "3b", w24b_prod_luts, db_ch, v_rich)

    c1_out = B3.build_rich_obs_cache(obs, bd, c1_sys["out_luts"], db_ch, v_rich, is_in_lut=False)
    c1_in = {f: B3.build_rich_obs_cache(obs, bd, c1_sys["in_luts"], db_ch, v_rich, is_in_lut=True, fold_for_in=f) for f in uniq_folds}
    c1_np3a = B3.build_rich_np_cache(bd["np_c3"]["np_3a"], "3a", c1_sys["out_luts"], db_ch, v_rich)
    c1_np3b = B3.build_rich_np_cache(bd["np_c3"]["np_3b"], "3b", c1_sys["out_luts"], db_ch, v_rich)

    c1_prod_out = B3.build_rich_obs_cache(obs, bd, c1_sys["frozen_luts"], db_ch, v_rich, is_in_lut=False)
    c1_prod_np3a = B3.build_rich_np_cache(bd["np_c3"]["np_3a"], "3a", c1_sys["frozen_luts"], db_ch, v_rich)
    c1_prod_np3b = B3.build_rich_np_cache(bd["np_c3"]["np_3b"], "3b", c1_sys["frozen_luts"], db_ch, v_rich)

    all_idx = np.arange(len(obs), dtype=np.int64)
    base_mrr = bd["base_mrr"]
    base_r1 = bd["base_r1"]
    base_np3a = np.array([float(r["base_mrr"]) for r in bd["np_c3"]["np_3a"]], dtype=np.float64)
    base_np3b = np.array([float(r["base_mrr"]) for r in bd["np_c3"]["np_3b"]], dtype=np.float64)

    # 1. Exact Reference Baselines (OOF & Prod!)
    p_t30 = {"allow_r1": True, "r1_lib_gate": 0.60, "tau1": 3.0, "delta_r2": 2.0, "delta_r3": 0.5, "delta_tail": 0.5, "k_max": 25, "mkey": "cv2"}
    p_t20 = {"allow_r1": True, "r1_lib_gate": 0.60, "tau1": 2.0, "delta_r2": 2.0, "delta_r3": 0.5, "delta_tail": 0.5, "k_max": 25, "mkey": "cv2"}
    p_k1 = {"allow_r1": False, "delta_r2": 2.0, "delta_r3": 0.5, "delta_tail": 0.5, "k_max": 25, "mkey": "cv2"}

    ref_t30_mrr, ref_t30_r1, _, _ = B3.eval_cache_slice(w24b_out, all_idx, B3.place_sufmax_v2, p_t30)
    ref_t30_np3a = B3.eval_np_by_fold(w24b_np3a, B3.place_sufmax_v2, {f: p_t30 for f in uniq_folds})
    ref_t30_np3b = B3.eval_np_by_fold(w24b_np3b, B3.place_sufmax_v2, {f: p_t30 for f in uniq_folds})

    ref_t20_mrr, ref_t20_r1, _, _ = B3.eval_cache_slice(w24b_out, all_idx, B3.place_sufmax_v2, p_t20)
    ref_t20_np3a = B3.eval_np_by_fold(w24b_np3a, B3.place_sufmax_v2, {f: p_t20 for f in uniq_folds})
    ref_t20_np3b = B3.eval_np_by_fold(w24b_np3b, B3.place_sufmax_v2, {f: p_t20 for f in uniq_folds})
    ref_t20_in = {f: B3.eval_cache_slice(w24b_in[f], all_idx, B3.place_sufmax_v2, p_t20)[0] for f in uniq_folds}

    ref_k1_mrr, ref_k1_r1, _, _ = B3.eval_cache_slice(w24b_out, all_idx, B3.place_sufmax_v2, p_k1)
    ref_k1_np3a = B3.eval_np_by_fold(w24b_np3a, B3.place_sufmax_v2, {f: p_k1 for f in uniq_folds})
    ref_k1_np3b = B3.eval_np_by_fold(w24b_np3b, B3.place_sufmax_v2, {f: p_k1 for f in uniq_folds})
    ref_k1_in = {f: B3.eval_cache_slice(w24b_in[f], all_idx, B3.place_sufmax_v2, p_k1)[0] for f in uniq_folds}

    prod_t30_mrr, prod_t30_r1, _, _ = B3.eval_cache_slice(w24b_prod_out, all_idx, B3.place_sufmax_v2, p_t30)
    prod_t30_np3a = B3.eval_np_by_fold(w24b_prod_np3a, B3.place_sufmax_v2, {f: p_t30 for f in uniq_folds})
    prod_t30_np3b = B3.eval_np_by_fold(w24b_prod_np3b, B3.place_sufmax_v2, {f: p_t30 for f in uniq_folds})

    prod_t20_mrr, prod_t20_r1, _, _ = B3.eval_cache_slice(w24b_prod_out, all_idx, B3.place_sufmax_v2, p_t20)
    prod_t20_np3a = B3.eval_np_by_fold(w24b_prod_np3a, B3.place_sufmax_v2, {f: p_t20 for f in uniq_folds})
    prod_t20_np3b = B3.eval_np_by_fold(w24b_prod_np3b, B3.place_sufmax_v2, {f: p_t20 for f in uniq_folds})

    strata = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    ds_arr = np.asarray([str(o["dataset"]) for o in obs], dtype=object)
    log("\n=== 1. Exact Reference Parity Check (OOF & Frozen-Mean Prod) ===")
    for lbl, arr, exp in (
        ("w26c_t30 OOF ", ref_t30_mrr, 0.51623),
        ("w26c_t20 OOF ", ref_t20_mrr, 0.51686),
        ("w26c_k1  OOF ", ref_k1_mrr, 0.51405),
        ("w26c_t30 Prod", prod_t30_mrr, 0.51606),
        ("w26c_t20 Prod", prod_t20_mrr, 0.51669),
    ):
        v = W26C_S2.quick_metrics_vs_ref(arr, arr, base_mrr, base_r1, base_r1, strata, ds_arr, m7_weights)["m7"]
        log(f"  {lbl}: m7={v:.5f} (expected {exp:.5f})")
        assert abs(v - exp) < 1e-5, f"Parity mismatch on {lbl}: {v} vs {exp}"
    log("  [PARITY PASS] Exact 0.00000 parity across ALL 5 W26C OOF & Prod baselines!")

    # 2. Define ALL Finalist Candidates for Definitive n_boot = 10,000 Audit!
    g_armB_gap = [{**p_t20, "a_gap": ag, "tau1": t1} for ag in (0.0, 0.2, 0.4, 0.6) for t1 in (2.0, 2.5, 3.0, 3.5)]
    g_armB_t1 = [{**p_t20, "mkey": "ana050_gf05", "tau1": t1, "delta_r2": d2, "delta_r3": dt, "delta_tail": dt} for t1 in (1.5, 2.0, 2.5, 3.0) for d2 in (2.0, 2.5) for dt in (0.5, 0.75)]

    g_armC_t0 = [
        {**p_t20, "mkey": mk, "a_gap": ag, "a_np": an, "tau1": t1}
        for mk in ("cv2", "t0_gf05", "t0_fi10")
        for ag in (0.2, 0.3, 0.4)
        for an in (0.0, 0.5, 1.0)
        for t1 in (2.0, 2.5, 3.0, 3.5, 4.0)
    ]
    g_armC_t1 = [
        {**p_t20, "mkey": "ana050_gf05", "a_gap": ag, "a_np": an, "tau1": t1, "delta_r2": 2.5, "delta_r3": 0.5, "delta_tail": 0.5}
        for ag in (0.0, 0.2, 0.3, 0.4)
        for an in (0.0, 0.5, 1.0)
        for t1 in (2.0, 2.5, 3.0, 3.5, 4.0)
    ]
    g_armC_k1 = [
        {**p_k1, "mkey": mk, "delta_r2": d2, "delta_r3": dt, "delta_tail": dt}
        for mk in ("cv2", "t0_fi05", "t0_fi10", "t0_gf05")
        for d2 in (1.5, 2.0, 2.5)
        for dt in (0.25, 0.5, 0.75)
    ]

    # Clean frozen operating points (100% Tier-0!)
    fp_flag_gf05_t30 = {**p_t20, "mkey": "t0_gf05", "a_gap": 0.3, "tau1": 3.0}
    fp_front_gf05_np05_t30 = {**p_t20, "mkey": "t0_gf05", "a_gap": 0.3, "a_np": 0.5, "tau1": 3.0}
    fp_front_gf05_np05_t275 = {**p_t20, "mkey": "t0_gf05", "a_gap": 0.3, "a_np": 0.5, "tau1": 2.75}
    fp_min_gap04_t30 = {**p_t20, "mkey": "cv2", "a_gap": 0.4, "tau1": 3.0}
    fp_fi10_gap03_t25 = {**p_t20, "mkey": "t0_fi10", "a_gap": 0.3, "tau1": 2.5}
    fp_fi10_gap03_t30 = {**p_t20, "mkey": "t0_fi10", "a_gap": 0.3, "tau1": 3.0}
    fp_k1_gf05 = {**p_k1, "mkey": "t0_gf05", "delta_r2": 2.0, "delta_r3": 0.5, "delta_tail": 0.5}

    specs = [
        # (name, tier, proto, cache_out, cache_in, np3a_c, np3b_c, grid, fallback, ref_in_map, inner_buf, compare_mode)
        ("ArmA_C1_w26c_t20", "Tier-0", "OOF_scorer_fixed_placer", c1_out, c1_in, c1_np3a, c1_np3b, [p_t20], p_t20, ref_t20_in, 0.0, "oof"),
        ("ArmB_T0_gap_OOF", "Tier-0", "strict_nested_OOF", w24b_out, w24b_in, w24b_np3a, w24b_np3b, g_armB_gap, p_t20, ref_t20_in, 0.0, "oof"),
        ("ArmB_T1_ana050_gf05_OOF", "Tier-1", "strict_nested_OOF", w24b_out, w24b_in, w24b_np3a, w24b_np3b, g_armB_t1, p_t20, ref_t20_in, 0.0, "oof"),
        ("ArmC_T0_OOF_unbuf", "Tier-0", "strict_double_nested_OOF", c1_out, c1_in, c1_np3a, c1_np3b, g_armC_t0, p_t20, ref_t20_in, 0.0, "oof"),
        ("ArmC_T0_OOF_buf050", "Tier-0", "strict_double_nested_OOF_buf050", c1_out, c1_in, c1_np3a, c1_np3b, g_armC_t0, p_t20, ref_t20_in, 0.50, "oof"),
        ("ArmC_T1_OOF_unbuf", "Tier-1", "strict_double_nested_OOF", c1_out, c1_in, c1_np3a, c1_np3b, g_armC_t1, p_t20, ref_t20_in, 0.0, "oof"),
        ("ArmC_T0_KEEP1_OOF", "Tier-0", "strict_double_nested_OOF_K1", c1_out, c1_in, c1_np3a, c1_np3b, g_armC_k1, p_k1, ref_k1_in, 0.0, "k1"),
        # Clean Frozen Operating Points (OOF Scorer)
        ("ArmC_T0_Flag_gf05_g03_t30_OOF", "Tier-0", "OOF_scorer_frozen_placer", c1_out, c1_in, c1_np3a, c1_np3b, [fp_flag_gf05_t30], fp_flag_gf05_t30, ref_t20_in, 0.0, "oof"),
        ("ArmC_T0_Frnt_gf05_g03_n05_t30_OOF", "Tier-0", "OOF_scorer_frozen_placer", c1_out, c1_in, c1_np3a, c1_np3b, [fp_front_gf05_np05_t30], fp_front_gf05_np05_t30, ref_t20_in, 0.0, "oof"),
        ("ArmC_T0_Frnt_gf05_g03_n05_t275_OOF", "Tier-0", "OOF_scorer_frozen_placer", c1_out, c1_in, c1_np3a, c1_np3b, [fp_front_gf05_np05_t275], fp_front_gf05_np05_t275, ref_t20_in, 0.0, "oof"),
        ("ArmC_T0_Min_gap04_t30_OOF", "Tier-0", "OOF_scorer_frozen_placer", c1_out, c1_in, c1_np3a, c1_np3b, [fp_min_gap04_t30], fp_min_gap04_t30, ref_t20_in, 0.0, "oof"),
        ("ArmC_T0_Fi10_gap03_t25_OOF", "Tier-0", "OOF_scorer_frozen_placer", c1_out, c1_in, c1_np3a, c1_np3b, [fp_fi10_gap03_t25], fp_fi10_gap03_t25, ref_t20_in, 0.0, "oof"),
        ("ArmC_T0_Fi10_gap03_t30_OOF", "Tier-0", "OOF_scorer_frozen_placer", c1_out, c1_in, c1_np3a, c1_np3b, [fp_fi10_gap03_t30], fp_fi10_gap03_t30, ref_t20_in, 0.0, "oof"),
        ("ArmC_T0_KEEP1_gf05_OOF", "Tier-0", "OOF_scorer_frozen_placer_K1", c1_out, c1_in, c1_np3a, c1_np3b, [fp_k1_gf05], fp_k1_gf05, ref_k1_in, 0.0, "k1"),
        # Clean Frozen Operating Points (Frozen-Mean Production Scorer vs W26C Prod!)
        ("ArmC_T0_Flag_gf05_g03_t30_PROD", "Tier-0", "frozen_mean_PROD", c1_prod_out, c1_in, c1_prod_np3a, c1_prod_np3b, [fp_flag_gf05_t30], fp_flag_gf05_t30, ref_t20_in, 0.0, "prod"),
        ("ArmC_T0_Frnt_gf05_g03_n05_t30_PROD", "Tier-0", "frozen_mean_PROD", c1_prod_out, c1_in, c1_prod_np3a, c1_prod_np3b, [fp_front_gf05_np05_t30], fp_front_gf05_np05_t30, ref_t20_in, 0.0, "prod"),
        ("ArmC_T0_Frnt_gf05_g03_n05_t275_PROD", "Tier-0", "frozen_mean_PROD", c1_prod_out, c1_in, c1_prod_np3a, c1_prod_np3b, [fp_front_gf05_np05_t275], fp_front_gf05_np05_t275, ref_t20_in, 0.0, "prod"),
        ("ArmC_T0_Min_gap04_t30_PROD", "Tier-0", "frozen_mean_PROD", c1_prod_out, c1_in, c1_prod_np3a, c1_prod_np3b, [fp_min_gap04_t30], fp_min_gap04_t30, ref_t20_in, 0.0, "prod"),
    ]

    log(f"\n=== 2. Running Definitive n_boot={N_BOOT:,} Cluster-Paired Bootstrap Audit (`base_0501_w22b`) ===")
    audit_rows: dict[str, Any] = {}
    saved_arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for name, tier, proto, c_out, c_in, n3a_c, n3b_c, grid, fb, r_in, buf, cmp_mode in specs:
        cmrr, cr1, np3a, np3b, picked, n_ins, n_r1 = eval_nested_with_cliff_buffer(
            grid, fb, c_out, c_in, n3a_c, n3b_c, obs, r_in, base_mrr, base_r1, m7_weights, uniq_folds, inner_cliff_buf=buf
        )
        saved_arrays[name] = (cmrr, cr1)

        if cmp_mode == "prod":
            r30 = W26C_S3.paired_10k_vs_ref(cmrr, cr1, np3a, np3b, prod_t30_mrr, prod_t30_r1, prod_t30_np3a, prod_t30_np3b, obs, bd, m7_weights, presets, n_boot=N_BOOT)
            r20 = W26C_S3.paired_10k_vs_ref(cmrr, cr1, np3a, np3b, prod_t20_mrr, prod_t20_r1, prod_t20_np3a, prod_t20_np3b, obs, bd, m7_weights, presets, n_boot=N_BOOT)
        elif cmp_mode == "k1":
            r30 = W26C_S3.paired_10k_vs_ref(cmrr, cr1, np3a, np3b, ref_k1_mrr, ref_k1_r1, ref_k1_np3a, ref_k1_np3b, obs, bd, m7_weights, presets, n_boot=N_BOOT)
            r20 = r30
        else:
            r30 = W26C_S3.paired_10k_vs_ref(cmrr, cr1, np3a, np3b, ref_t30_mrr, ref_t30_r1, ref_t30_np3a, ref_t30_np3b, obs, bd, m7_weights, presets, n_boot=N_BOOT)
            r20 = W26C_S3.paired_10k_vs_ref(cmrr, cr1, np3a, np3b, ref_t20_mrr, ref_t20_r1, ref_t20_np3a, ref_t20_np3b, obs, bd, m7_weights, presets, n_boot=N_BOOT)

        rbase = W26C_S3.paired_10k_vs_ref(cmrr, cr1, np3a, np3b, base_mrr, base_r1, base_np3a, base_np3b, obs, bd, m7_weights, presets, n_boot=N_BOOT)
        cliff = cliff_audit_one(grid[0], c_out, all_idx, base_r1) if (len(grid) == 1 and bool(grid[0].get("allow_r1", False))) else None

        # Explicit all-gate pass check vs w26c_t20 (and w26c_t30)!
        np3a_all_pos = all(v > 0.0 for v in rbase["np3a_by_cohort_delta"].values())
        np3b_all_pos = all(v > 0.0 for v in rbase["np3b_by_cohort_delta"].values())
        gates_pass = (
            r20["m7_ci_gt_0"] and r20["m6_ci_gt_0"]
            and r30["m7_ci_gt_0"] and r30["m6_ci_gt_0"]
            and rbase["h_top1_count"] == 0
            and r20["timsbench_m7_delta"] >= -1e-9 and rbase["timsbench_m7_delta"] >= -1e-9
            and r20["enveda_m7_delta"] >= -0.0002 and rbase["enveda_m7_delta"] >= -0.0002
            and r20["strata_deltas"]["Class1_twins"] >= -0.0002
            and r20["strata_deltas"]["Class2B_unannot"] >= -1e-9
            and np3a_all_pos and np3b_all_pos
        )

        rec = {
            "tier": tier,
            "protocol": proto,
            "compare_mode": cmp_mode,
            "m7": r20["m7_cand"],
            "m6": r20["m6_cand"],
            "vs_t30": r30,
            "vs_t20": r20,
            "vs_base": rbase,
            "cliff": cliff,
            "n_obs_inserted": n_ins,
            "n_r1_fires": n_r1,
            "picked_by_fold": picked,
            "all_gates_pass": bool(gates_pass),
        }
        audit_rows[name] = rec
        buf_s = f"buf={cliff['cliff_buffer']:+.2f}" if cliff is not None else "buf=OOF  "
        log(
            f"  {name:35s} | m7={r20['m7_cand']:.5f} | "
            f"d_t30={r30['m7_delta']:+.5f} [{r30['m7_ci95'][0]:+.5f},{r30['m7_ci95'][1]:+.5f}] | "
            f"d_t20={r20['m7_delta']:+.5f} [{r20['m7_ci95'][0]:+.5f},{r20['m7_ci95'][1]:+.5f}] | "
            f"m6_d20={r20['m6_delta']:+.5f} [{r20['m6_ci95'][0]:+.5f},{r20['m6_ci95'][1]:+.5f}] | "
            f"Ev={r20['enveda_m7_delta']:+.5f} TB={r20['timsbench_m7_delta']:+.5f} C1={r20['strata_deltas']['Class1_twins']:+.5f} C2B={r20['strata_deltas']['Class2B_unannot']:+.5f} | "
            f"NP3A={r20['np3a_delta']:+.5f} NP3B={r20['np3b_delta']:+.5f} | H1={rbase['h_top1_count']:2d} {buf_s} | PASS={gates_pass}"
        )

    # 3. Cross-Baseline Robustness Audit on `base_0501` (WITHOUT `w22b`!) with n_boot = 10,000!
    log(f"\n=== 3. Cross-Baseline Robustness Audit on `base_0501` (WITHOUT w22b, n_boot={N_BOOT:,}) ===")
    manifest = P2B.load_cache_manifest(W26C_S1.W24B_MANIFEST)
    bs = json.loads(P2B.verify_manifest_file(manifest, "boardsim_0501_w22b_cache").read_text(encoding="utf-8"))
    np_bs = json.loads(P2B.verify_manifest_file(manifest, "np_class3_0501_w22b_cache").read_text(encoding="utf-8"))
    bd_0501 = load_bd_for_arm("base_0501", bs, np_bs, ctx["key_to_cv2"], db_anc["db_max_cv2"], ctx["key_to_prior"])

    w24b_0501_out = B3.build_rich_obs_cache(obs, bd_0501, luts_w24b["out_luts"], db_ch, v_rich, is_in_lut=False)
    w24b_0501_in = {f: B3.build_rich_obs_cache(obs, bd_0501, luts_w24b["in_luts"], db_ch, v_rich, is_in_lut=True, fold_for_in=f) for f in uniq_folds}
    w24b_0501_np3a = B3.build_rich_np_cache(bd_0501["np_c3"]["np_3a"], "3a", luts_w24b["out_luts"], db_ch, v_rich)
    w24b_0501_np3b = B3.build_rich_np_cache(bd_0501["np_c3"]["np_3b"], "3b", luts_w24b["out_luts"], db_ch, v_rich)

    c1_0501_out = B3.build_rich_obs_cache(obs, bd_0501, c1_sys["out_luts"], db_ch, v_rich, is_in_lut=False)
    c1_0501_in = {f: B3.build_rich_obs_cache(obs, bd_0501, c1_sys["in_luts"], db_ch, v_rich, is_in_lut=True, fold_for_in=f) for f in uniq_folds}
    c1_0501_np3a = B3.build_rich_np_cache(bd_0501["np_c3"]["np_3a"], "3a", c1_sys["out_luts"], db_ch, v_rich)
    c1_0501_np3b = B3.build_rich_np_cache(bd_0501["np_c3"]["np_3b"], "3b", c1_sys["out_luts"], db_ch, v_rich)

    b0501_mrr, b0501_r1 = bd_0501["base_mrr"], bd_0501["base_r1"]
    b0501_np3a = np.array([float(r["base_mrr"]) for r in bd_0501["np_c3"]["np_3a"]], dtype=np.float64)
    b0501_np3b = np.array([float(r["base_mrr"]) for r in bd_0501["np_c3"]["np_3b"]], dtype=np.float64)

    r30_0501_mrr, r30_0501_r1, _, _ = B3.eval_cache_slice(w24b_0501_out, all_idx, B3.place_sufmax_v2, p_t30)
    r30_0501_np3a = B3.eval_np_by_fold(w24b_0501_np3a, B3.place_sufmax_v2, {f: p_t30 for f in uniq_folds})
    r30_0501_np3b = B3.eval_np_by_fold(w24b_0501_np3b, B3.place_sufmax_v2, {f: p_t30 for f in uniq_folds})

    r20_0501_mrr, r20_0501_r1, _, _ = B3.eval_cache_slice(w24b_0501_out, all_idx, B3.place_sufmax_v2, p_t20)
    r20_0501_np3a = B3.eval_np_by_fold(w24b_0501_np3a, B3.place_sufmax_v2, {f: p_t20 for f in uniq_folds})
    r20_0501_np3b = B3.eval_np_by_fold(w24b_0501_np3b, B3.place_sufmax_v2, {f: p_t20 for f in uniq_folds})
    r20_0501_in = {f: B3.eval_cache_slice(w24b_0501_in[f], all_idx, B3.place_sufmax_v2, p_t20)[0] for f in uniq_folds}

    cross_0501: dict[str, Any] = {}
    for cname, grid, fb, buf in (
        ("ArmC_T0_OOF_unbuf", g_armC_t0, p_t20, 0.0),
        ("ArmC_T0_OOF_buf050", g_armC_t0, p_t20, 0.50),
        ("ArmC_T0_Flag_gf05_g03_t30", [fp_flag_gf05_t30], fp_flag_gf05_t30, 0.0),
        ("ArmC_T0_Frnt_gf05_g03_n05_t30", [fp_front_gf05_np05_t30], fp_front_gf05_np05_t30, 0.0),
        ("ArmC_T0_Frnt_gf05_g03_n05_t275", [fp_front_gf05_np05_t275], fp_front_gf05_np05_t275, 0.0),
        ("ArmC_T0_Min_gap04_t30", [fp_min_gap04_t30], fp_min_gap04_t30, 0.0),
    ):
        cmrr, cr1, np3a, np3b, picked, n_ins, n_r1 = eval_nested_with_cliff_buffer(
            grid, fb, c1_0501_out, c1_0501_in, c1_0501_np3a, c1_0501_np3b, obs, r20_0501_in, b0501_mrr, b0501_r1, m7_weights, uniq_folds, inner_cliff_buf=buf
        )
        r30 = W26C_S3.paired_10k_vs_ref(cmrr, cr1, np3a, np3b, r30_0501_mrr, r30_0501_r1, r30_0501_np3a, r30_0501_np3b, obs, bd_0501, m7_weights, presets, n_boot=N_BOOT)
        r20 = W26C_S3.paired_10k_vs_ref(cmrr, cr1, np3a, np3b, r20_0501_mrr, r20_0501_r1, r20_0501_np3a, r20_0501_np3b, obs, bd_0501, m7_weights, presets, n_boot=N_BOOT)
        rb = W26C_S3.paired_10k_vs_ref(cmrr, cr1, np3a, np3b, b0501_mrr, b0501_r1, b0501_np3a, b0501_np3b, obs, bd_0501, m7_weights, presets, n_boot=N_BOOT)
        cross_0501[cname] = {"m7": r20["m7_cand"], "vs_t30": r30, "vs_t20": r20, "vs_base": rb}
        log(
            f"  [base_0501] {cname:30s} | m7={r20['m7_cand']:.5f} | "
            f"d_t30={r30['m7_delta']:+.5f} [{r30['m7_ci95'][0]:+.5f},{r30['m7_ci95'][1]:+.5f}] | "
            f"d_t20={r20['m7_delta']:+.5f} [{r20['m7_ci95'][0]:+.5f},{r20['m7_ci95'][1]:+.5f}] | "
            f"m6_d20={r20['m6_delta']:+.5f} [{r20['m6_ci95'][0]:+.5f},{r20['m6_ci95'][1]:+.5f}] | "
            f"Ev={r20['enveda_m7_delta']:+.5f} TB={r20['timsbench_m7_delta']:+.5f} C1={r20['strata_deltas']['Class1_twins']:+.5f} C2B={r20['strata_deltas']['Class2B_unannot']:+.5f} | H1={rb['h_top1_count']}"
        )

    # 4. Per-Cohort NP-637 Breakdown + Non-C3 Diff Audit on Primary Finalists!
    log("\n=== 4. Real NP-637 Per-Cohort Breakdown (vs base AND vs w26c_t20) ===")
    for nm in ("ArmC_T0_OOF_unbuf", "ArmC_T0_OOF_buf050", "ArmC_T0_Flag_gf05_g03_t30_OOF", "ArmC_T0_Frnt_gf05_g03_n05_t30_OOF", "ArmC_T0_Min_gap04_t30_OOF"):
        rec = audit_rows[nm]
        log(f"  {nm}:")
        log(f"    vs base   3A={rec['vs_base']['np3a_delta']:+.5f} {rec['vs_base']['np3a_by_cohort_delta']} | 3B={rec['vs_base']['np3b_delta']:+.5f} {rec['vs_base']['np3b_by_cohort_delta']}")
        log(f"    vs t20    3A={rec['vs_t20']['np3a_delta']:+.5f} {rec['vs_t20']['np3a_by_cohort_delta']} | 3B={rec['vs_t20']['np3b_delta']:+.5f} {rec['vs_t20']['np3b_by_cohort_delta']}")

    log("\n=== 5. Exact Molecule Diff Audit on Enveda / TIMS / Class 1 (`ArmC_T0_Frnt_gf05_g03_n05_t30_OOF` vs `w26c_t20`) ===")
    cm_chk, _ = saved_arrays["ArmC_T0_Frnt_gf05_g03_n05_t30_OOF"]
    seen_d = set()
    for i, om in enumerate(obs):
        if abs(cm_chk[i] - ref_t20_mrr[i]) > 1e-9:
            ds, st = str(om["dataset"]), str(om["stratum"])
            if ds in ("enveda_natural_products", "timsbench_plant_standards") or st == "Class1_twins":
                key = (ds, str(om["molecule_id"]), st)
                if key not in seen_d:
                    seen_d.add(key)
                    log(f"  {ds[:12]:12s} {st:16s} {str(om['molecule_id'])[:20]} mrr {ref_t20_mrr[i]:.4f} -> {cm_chk[i]:.4f} (d={cm_chk[i]-ref_t20_mrr[i]:+.4f})")
    if not seen_d:
        log("  (0 Enveda / TIMS / Class 1 observations changed vs w26c_t20!)")

    payload = {
        "schema_version": "w27a_phase1_10k_bootstrap_report/v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "n_boot": N_BOOT,
        "casmi_files_read": 0,
        "sealed_1_3_read": 0,
        "gpu_cu_spent": 0.0,
        "c1_feat_cols": C4.C1_FEAT_COLS,
        "c1_outer_weights": c1_sys["outer_weights"],
        "c1_mean_weights": c1_sys["mean_weights"],
        "c1_picked_l2": c1_sys["picked_l2"],
        "base_0501_w22b_audit": audit_rows,
        "base_0501_cross_check": cross_0501,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = RES_DIR / "phase1_10k_bootstrap_report.json"
    out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    log(f"\nSaved {out_p} in {payload['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
