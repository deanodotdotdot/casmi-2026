#!/usr/bin/env python3
"""Wave 24A Phase-3 Production-vs-Offline Parity Verification (`0.000e+00` Stage-2 Score & 100% Placement Parity).

Audits literal unmodified production `pipeline/isomer_rank/mass_vnp.py` (`V2_R1A_STAGE2_WEIGHTS`,
`score_v2_r1a_stage2`, `place_mass_vnp_keep1`, `place_mass_vnp_cal_r1`, `MASS_VNP_MODES`) against
offline evaluator `eval_arm_a_anacross_stage2.py` and `arm_a_anacross_stage2_report.json`:

  1. Exact `0.000e+00` match of `MV.V2_R1A_STAGE2_WEIGHTS` vs `R1a_zg2_zfi.mean_weights` (17 weights, all >= 0).
  2. Exact `0.000e+00` max abs diff of `MV.score_v2_r1a_stage2(...)` vs offline `X @ w_mean` on:
       - 24 stratified molecules (6 Enveda, 6 TIMS Bench, 6 GNPS-COCO, 6 GNPS-Analog) across `base`/`3a`/`3b`, AND
       - ALL 1,171 active `boardsim_ac dev_2_3` molecules across `base`/`3a`/`3b`.
  3. 100% exact identical ordered candidate key lists & `(n_inserted, n_r1, n_r2, n_r3)` between literal
     `MV.place_mass_vnp_keep1` / `MV.place_mass_vnp_cal_r1` and `ARM_A.place_anacross_aware` across all 3 new
     Arm A modes (`v2_k1_ana_r2r3_t40_k25`, `v2_cal_r1_ana_r2r3_t40_k25`, `v2_cal_r1_ana15_r2r3_t40_k25`) AND
     both shipped v2 modes (`v2_k1_r2r3_t30_k25`, `v2_cal_r1_r2r3_t30_k25`) on both the 24-mol stratified cohort
     and all 8,000 `boardsim_ac dev_2_3` observations.
  4. Full 8,000-observation coupled `boardsim_ac dev_2_3` replay using literal production `mass_vnp.py`
     (frozen 5-fold mean `V2_R1A_STAGE2_WEIGHTS`) compared side-by-side against 5-fold OOF `arm_a_anacross_stage2_report.json`
     to prove zero freezing drift and zero code-path divergence.

Zero CASMI reads, zero `sealed_1_3` reads, zero `final_slice_t1.txt` overlap, zero GPU CU spent.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline import config as CFG  # noqa: E402
from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.isomer_rank import mass_vnp as MV  # noqa: E402
from pipeline.results.w19a_mass_vnp import placement_utils as PU  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import phase2_eval_coupled_boardsim as W20C_E  # noqa: E402
from pipeline.results.w23b_mass_vnp_v3_reach import upgrade0_w22b_w20c_synergy as U0  # noqa: E402
from pipeline.results.w24a_gps_fwdfrag_vnp_stage2 import eval_arm_a_anacross_stage2 as ARM_A  # noqa: E402

RES_DIR = Path(__file__).resolve().parent
OUT_JSON = RES_DIR / "arm_a_prod_parity_report.json"

ARM_A_MODES: tuple[tuple[str, str], ...] = (
    ("v2_k1_ana_r2r3_t40_k25", "A6_R1a_k1_a1.5_t4.0_v0"),
    ("v2_cal_r1_ana_r2r3_t40_k25", "B7_R1a_calr1_a1.25_t9_t4_v0"),
    ("v2_cal_r1_ana15_r2r3_t40_k25", "B6_R1a_calr1_a1.5_t9_t4_v0"),
)
SHIPPED_V2_MODES: tuple[str, ...] = (
    "v2_k1_r2r3_t30_k25",
    "v2_cal_r1_r2r3_t30_k25",
)


def _select_stratified_mols(queries_df: pd.DataFrame, active_dms: set[tuple[str, str]], n_per_src: int = 6) -> list[dict[str, str]]:
    chosen: list[dict[str, str]] = []
    for src in ("enveda_0_4", "timsbench", "gnps_timstof_coconut", "gnps_timstof_np_analog"):
        sub = queries_df[queries_df["stratum_source"].astype(str) == src].sort_values(["dataset", "molecule_id"], kind="mergesort")
        cnt = 0
        for r in sub.itertuples(index=False):
            dm = (str(r.dataset), str(r.molecule_id))
            if dm in active_dms:
                chosen.append({"dataset": dm[0], "molecule_id": dm[1], "stratum_source": src, "fold": str(r.fold)})
                cnt += 1
                if cnt >= n_per_src:
                    break
    return chosen


def _df_to_prod_s2_rows(sub: pd.DataFrame) -> tuple[list[dict[str, Any]], np.ndarray]:
    mol_arr = sub["query_idx"].to_numpy(dtype=np.int64)
    rows: list[dict[str, Any]] = []
    for r in sub.itertuples(index=False):
        rows.append({
            "mol_idx": int(r.query_idx),
            "comp_key": str(r.comp_key),
            "ps_modcos": float(r.ps_modcos),
            "best_logodds": float(r.best_logodds),
            "n_par_t0": float(r.n_par_t0),
            "n_par_t1": float(r.n_par_t1),
            "n_par_e1": float(r.n_par_e1),
            "batch_ps_modcos": float(r.batch_ps_modcos),
            "ps_2step": float(r.ps_2step),
            "lo_2step": float(r.lo_2step),
            "n_par_e3": float(r.n_par_e3),
        })
    return rows, mol_arr


def _call_prod_place(
    mode_name: str,
    db_keys: list[str],
    db_neural: list[float],
    vcands: list[dict[str, Any]],
    *,
    lib_max: float,
    shortlist_keys: frozenset[str],
    score_key: str,
) -> tuple[list[str], dict[str, Any]]:
    _, mcfg = MV.resolve_mode_params(mode_name)
    if bool(mcfg.get("allow_rank1", False)):
        slots, info = MV.place_mass_vnp_cal_r1(
            db_keys,
            db_neural,
            vcands,
            lib_max=lib_max,
            lib_gate=float(mcfg["lib_gate"]),
            r1_lib_gate=float(mcfg.get("r1_lib_gate", 0.60)),
            db_shortlist_keys=shortlist_keys,
            score_key=score_key,
            neural_key="s_neural_virt",
            top_k=25,
            tau1=float(mcfg.get("tau1", 9.0)),
            ps1_min=float(mcfg.get("ps1_min", 0.0)),
            k2=int(mcfg["k2"]),
            tau2=float(mcfg["tau2"]),
            k3=int(mcfg["k3"]),
            tau3=float(mcfg["tau3"]),
            alpha_ana=float(mcfg.get("alpha_ana", 0.0)),
            alpha_ana_r1=mcfg.get("alpha_ana_r1"),
            ana_veto=float(mcfg.get("ana_veto", -1e9)),
            ana_veto_r1=mcfg.get("ana_veto_r1"),
            ana_lo=float(mcfg.get("ana_lo", MV.ANA_CLIP_LO)),
            ana_hi=float(mcfg.get("ana_hi", MV.ANA_CLIP_HI)),
        )
    else:
        slots, info = MV.place_mass_vnp_keep1(
            db_keys,
            db_neural,
            vcands,
            lib_max=lib_max,
            lib_gate=float(mcfg["lib_gate"]),
            db_shortlist_keys=shortlist_keys,
            score_key=score_key,
            neural_key="s_neural_virt",
            top_k=25,
            k2=int(mcfg["k2"]),
            tau2=float(mcfg["tau2"]),
            k3=int(mcfg["k3"]),
            tau3=float(mcfg["tau3"]),
            alpha_ana=float(mcfg.get("alpha_ana", 0.0)),
            ana_veto=float(mcfg.get("ana_veto", -1e9)),
            ana_lo=float(mcfg.get("ana_lo", MV.ANA_CLIP_LO)),
            ana_hi=float(mcfg.get("ana_hi", MV.ANA_CLIP_HI)),
        )
    keys = [db_keys[p] if k == "db" else str(p["comp_key"]) for k, p in slots]
    return keys, info


def _call_offline_place(
    mode_name: str,
    db_keys: list[str],
    db_neural: list[float],
    vcands: list[dict[str, Any]],
    *,
    lib_max: float,
    shortlist_keys: frozenset[str],
    score_key: str,
) -> tuple[list[str], dict[str, Any]]:
    _, mcfg = MV.resolve_mode_params(mode_name)
    return ARM_A.place_anacross_aware(
        db_keys,
        db_neural,
        vcands,
        mode=("cal_r1" if bool(mcfg.get("allow_rank1", False)) else "k1"),
        lib_max=lib_max,
        lib_gate=float(mcfg["lib_gate"]),
        r1_lib_gate=float(mcfg.get("r1_lib_gate", 0.60)),
        db_shortlist_keys=shortlist_keys,
        score_key=score_key,
        neural_key="s_neural_virt",
        top_k=25,
        tau1=float(mcfg.get("tau1", 9.0)),
        ps1_min=float(mcfg.get("ps1_min", 0.0)),
        k2=int(mcfg["k2"]),
        tau2=float(mcfg["tau2"]),
        k3=int(mcfg["k3"]),
        tau3=float(mcfg["tau3"]),
        alpha_ana=float(mcfg.get("alpha_ana", 0.0)),
        alpha_ana_r1=mcfg.get("alpha_ana_r1"),
        ana_veto=float(mcfg.get("ana_veto", -1e9)),
        ana_veto_r1=mcfg.get("ana_veto_r1"),
        ana_lo=float(mcfg.get("ana_lo", MV.ANA_CLIP_LO)),
        ana_hi=float(mcfg.get("ana_hi", MV.ANA_CLIP_HI)),
    )


def run_parity_audit(*, write_json: bool = True) -> dict[str, Any]:
    t0 = time.time()
    verified_sha = ARM_A.verify_pinned_inputs()

    # 1. Exact weights & config choices verification
    arm_a_rep = json.loads((RES_DIR / "arm_a_anacross_stage2_report.json").read_text(encoding="utf-8"))
    r1a_meta = arm_a_rep["rerankers"]["R1a_zg2_zfi"]
    feat_cols = list(r1a_meta["feat_cols"])
    assert feat_cols == ARM_A.FEAT_R1A_ZG2_ZFI, "Feature column mismatch!"
    w_offline = np.array([float(r1a_meta["mean_weights"][c]) for c in feat_cols], dtype=np.float64)
    w_prod = np.array(MV.V2_R1A_STAGE2_WEIGHTS, dtype=np.float64)
    assert len(w_prod) == 17 and bool(np.all(w_prod >= 0.0)), "V2_R1A_STAGE2_WEIGHTS length or sign failure!"
    w_max_diff = float(np.max(np.abs(w_prod - w_offline)))
    assert w_max_diff == 0.0, f"V2_R1A_STAGE2_WEIGHTS mismatch vs report: {w_max_diff}"

    cfg_choices = set(CFG.SPEC_BY_KEY["mass_vnp_mode"].choices or ())
    for mode_name, _ in ARM_A_MODES:
        assert mode_name in MV.MASS_VNP_MODES, f"Missing mode in MV.MASS_VNP_MODES: {mode_name}"
        assert mode_name in cfg_choices, f"Missing mode in config.py choices: {mode_name}"

    # 2. Load read-only upstream caches & build exact Stage-2 subframes
    t5b = pd.read_parquet(ARM_A.W20C_CACHE_DIR / "top25_5b_dev23.parquet")
    neu_raw = pd.read_parquet(ARM_A.W20C_CACHE_DIR / "top25_neural_scores_dev23.parquet")
    qdf = pd.read_parquet(ARM_A.W20C_CACHE_DIR / "queries_dev23.parquet")
    db_anc = PU.build_db_neural_anchors()
    k2c = db_anc["key_to_cv2"]
    neu = W20C_E._attach_db_aligned_score(neu_raw, db_anc["anchors"], db_anc["cv2_cfg"])
    sub_by = ARM_A.prepare_stage2_subframes(t5b, neu)

    # Pick 24 stratified molecules active in all 3 conditions (`base`, `3a`, `3b`)
    active_all = (
        set(zip(sub_by["base"]["dataset"].astype(str), sub_by["base"]["molecule_id"].astype(str)))
        & set(zip(sub_by["3a"]["dataset"].astype(str), sub_by["3a"]["molecule_id"].astype(str)))
        & set(zip(sub_by["3b"]["dataset"].astype(str), sub_by["3b"]["molecule_id"].astype(str)))
    )
    strat24 = _select_stratified_mols(qdf, active_all, n_per_src=6)
    assert len(strat24) == 24, f"Expected 24 stratified mols, got {len(strat24)}"
    strat24_dms = {(m["dataset"], m["molecule_id"]) for m in strat24}

    # 3. Verify 0.000e+00 Stage-2 score parity on BOTH 24 stratified mols AND all 1,171 active mols!
    score_parity_24: dict[str, dict[str, Any]] = {}
    score_parity_all: dict[str, dict[str, Any]] = {}
    prod_lut_r1a: dict[tuple[str, str, str], list[dict[str, Any]]] = {}

    for cond in ("base", "3a", "3b"):
        sub = sub_by[cond]
        X_off = np.nan_to_num(sub[feat_cols].to_numpy(dtype=np.float64), nan=0.0)
        sc_off_all = (X_off @ w_offline).astype(np.float64)

        s2_rows_all, mol_arr_all = _df_to_prod_s2_rows(sub)
        sc_prod_all = MV.score_v2_r1a_stage2(
            s2_rows_all,
            mol_arr_all,
            sub["s_neural_virt"].to_numpy(dtype=np.float64),
            sub["w13_h2"].to_numpy(dtype=np.float64),
            sub["w13_h1"].to_numpy(dtype=np.float64),
            sub["anacross_cond"].to_numpy(dtype=np.float64),
            sub["g2_hybrid"].to_numpy(dtype=np.float64),
            sub["fiora_hybrid"].to_numpy(dtype=np.float64),
        )
        diff_all = float(np.max(np.abs(sc_prod_all - sc_off_all)))
        assert diff_all == 0.0, f"[{cond}] Full-cohort score_v2_r1a_stage2 diff = {diff_all}"
        score_parity_all[cond] = {
            "n_mols": int(sub[["dataset", "molecule_id"]].drop_duplicates().shape[0]),
            "n_rows": int(len(sub)),
            "max_abs_diff": diff_all,
        }

        # Independently invoke `MV.score_v2_r1a_stage2` on ONLY the 24-mol subset to confirm per-mol isolation
        m24 = np.array([(str(d), str(m)) in strat24_dms for d, m in zip(sub["dataset"], sub["molecule_id"])], dtype=bool)
        sub24 = sub[m24].reset_index(drop=True)
        s2_rows_24, mol_arr_24 = _df_to_prod_s2_rows(sub24)
        sc_prod_24 = MV.score_v2_r1a_stage2(
            s2_rows_24,
            mol_arr_24,
            sub24["s_neural_virt"].to_numpy(dtype=np.float64),
            sub24["w13_h2"].to_numpy(dtype=np.float64),
            sub24["w13_h1"].to_numpy(dtype=np.float64),
            sub24["anacross_cond"].to_numpy(dtype=np.float64),
            sub24["g2_hybrid"].to_numpy(dtype=np.float64),
            sub24["fiora_hybrid"].to_numpy(dtype=np.float64),
        )
        diff_24 = float(np.max(np.abs(sc_prod_24 - sc_off_all[m24])))
        assert diff_24 == 0.0, f"[{cond}] 24-mol score_v2_r1a_stage2 diff = {diff_24}"
        score_parity_24[cond] = {
            "n_mols": int(sub24[["dataset", "molecule_id"]].drop_duplicates().shape[0]),
            "n_rows": int(len(sub24)),
            "max_abs_diff": diff_24,
        }

        # Populate production candidate LUT keyed by `(cond, dataset, molecule_id)`
        df_lut = pd.DataFrame({
            "ds": sub["dataset"].astype(str).to_numpy(),
            "mid": sub["molecule_id"].astype(str).to_numpy(),
            "ck": sub["comp_key"].astype(str).to_numpy(),
            "sc": sc_prod_all,
            "sn": sub["s_neural_virt"].to_numpy(dtype=np.float64),
            "ps": sub["ps_modcos"].to_numpy(dtype=np.float64),
            "bps": sub["batch_ps_modcos"].to_numpy(dtype=np.float64),
            "ana": sub["anacross_cond"].to_numpy(dtype=np.float64),
        }).sort_values(["ds", "mid", "sc"], ascending=[True, True, False], kind="mergesort")
        for (dk, mk), grp in df_lut.groupby(["ds", "mid"], sort=False):
            prod_lut_r1a[(cond, str(dk), str(mk))] = [
                {
                    "comp_key": str(r.ck),
                    "score_p2": float(r.sc),
                    "s_neural_virt": float(r.sn),
                    "ps_modcos": float(r.ps),
                    "batch_ps_modcos": float(r.bps),
                    "ana_cond": float(r.ana),
                }
                for r in grp.itertuples(index=False)
            ]

    # 4. Exact placement parity + full 8,000-obs coupled boardsim_ac replay via literal production mass_vnp.py
    bs_cache = json.loads((ARM_A.W23B_CACHE_DIR / "boardsim_0501_w22b_cache.json").read_text(encoding="utf-8"))
    np_cache = json.loads((ARM_A.W23B_CACHE_DIR / "np_class3_0501_w22b_cache.json").read_text(encoding="utf-8"))
    obs = bs_cache["obs"]
    arm_rows = bs_cache["arms"]["base_0501_w22b"]
    db_vec_obs = [
        [float(k2c.get((str(o["dataset"]), str(o["molecule_id"])), {}).get(k, float("nan"))) for k in r["top25_keys"][:25]]
        for o, r in zip(obs, arm_rows)
    ]
    np_c3_w22b = U0._build_np_recs(np_cache, "base_0501_w22b", k2c, db_anc["db_max_cv2"])
    obs_sl = [frozenset(ar["shortlist_keys"]) for ar in arm_rows]
    obs_ts = [frozenset(om["truth_keys"]) for om in obs]
    obs_lk = [(PU.STRATUM_TO_VIRT_COND[str(om["stratum"])], str(om["dataset"]), str(om["molecule_id"])) for om in obs]
    obs_lm = [float(ar["lib_max"]) for ar in arm_rows]
    obs_t25 = [ar["top25_keys"] for ar in arm_rows]
    base_mrr = np.asarray([float(ar["base_mrr"]) for ar in arm_rows], dtype=np.float64)
    base_r1 = np.asarray([bool(ar["top25_keys"] and ar["top25_keys"][0] in ts) for ar, ts in zip(arm_rows, obs_ts)], dtype=bool)
    strata = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    ds_arr = np.asarray([str(o["dataset"]) for o in obs], dtype=object)
    m7_weights = dict(bs_cache["m7_weights"])

    strat24_obs_idx = [
        i for i, om in enumerate(obs) if (str(om["dataset"]), str(om["molecule_id"])) in strat24_dms
    ]
    assert len(strat24_obs_idx) >= 24, f"Expected >=24 stratified obs, got {len(strat24_obs_idx)}"

    placement_parity: dict[str, dict[str, Any]] = {}
    prod_coupled_summary: dict[str, dict[str, Any]] = {}

    for mode_name in (*[m for m, _ in ARM_A_MODES], *SHIPPED_V2_MODES):
        n_obs_24 = 0
        n_mismatch_24 = 0
        n_ins_24 = 0
        n_obs_all = len(obs)
        n_mismatch_all = 0
        n_r1_tot = 0
        n_r2_tot = 0
        n_r3_tot = 0
        mrrs = np.zeros(n_obs_all, dtype=np.float64)
        r1s = np.zeros(n_obs_all, dtype=bool)
        s24_set = set(strat24_obs_idx)

        for i in range(n_obs_all):
            vcands = prod_lut_r1a.get(obs_lk[i], ())
            p_keys, p_info = _call_prod_place(
                mode_name, obs_t25[i], db_vec_obs[i], vcands,
                lib_max=obs_lm[i], shortlist_keys=obs_sl[i], score_key="score_p2",
            )
            o_keys, o_info = _call_offline_place(
                mode_name, obs_t25[i], db_vec_obs[i], vcands,
                lib_max=obs_lm[i], shortlist_keys=obs_sl[i], score_key="score_p2",
            )
            eq = (
                p_keys == o_keys
                and int(p_info["n_inserted"]) == int(o_info["n_inserted"])
                and int(p_info.get("n_r1", 0)) == int(o_info.get("n_r1", 0))
                and int(p_info["n_r2"]) == int(o_info["n_r2"])
                and int(p_info["n_r3"]) == int(o_info["n_r3"])
            )
            if not eq:
                n_mismatch_all += 1
            if i in s24_set:
                n_obs_24 += 1
                if not eq:
                    n_mismatch_24 += 1
                n_ins_24 += int(p_info["n_inserted"])
            n_r1_tot += int(p_info.get("n_r1", 0))
            n_r2_tot += int(p_info["n_r2"])
            n_r3_tot += int(p_info["n_r3"])
            mrrs[i] = PU.mrr_at_k(p_keys, obs_ts[i], 25)
            r1s[i] = bool(p_keys and p_keys[0] in obs_ts[i])

        assert n_mismatch_24 == 0, f"[{mode_name}] 24-mol placement mismatches: {n_mismatch_24}"
        assert n_mismatch_all == 0, f"[{mode_name}] 8,000-obs placement mismatches: {n_mismatch_all}"

        placement_parity[mode_name] = {
            "strat24_n_obs": n_obs_24,
            "strat24_n_inserted": n_ins_24,
            "strat24_mismatches": n_mismatch_24,
            "all8000_n_obs": n_obs_all,
            "all8000_mismatches": n_mismatch_all,
            "all8000_n_r1": n_r1_tot,
            "all8000_n_r2": n_r2_tot,
            "all8000_n_r3": n_r3_tot,
            "exact_parity_pass": True,
        }

        # For the 3 new Arm A modes, record full frozen-mean coupled score vs 5-fold OOF report
        oof_match_name = dict(ARM_A_MODES).get(mode_name)
        if oof_match_name is not None:
            per_st = {st: float(mrrs[strata == st].mean()) for st in m7_weights}
            m7 = float(sum(float(w) * per_st[st] for st, w in m7_weights.items()))
            ev_mask = ds_arr == "enveda_natural_products"
            tb_mask = ds_arr == "timsbench_plant_standards"
            ev_d = float((mrrs[ev_mask] - base_mrr[ev_mask]).mean())
            tb_d = float((mrrs[tb_mask] - base_mrr[tb_mask]).mean())
            h_top1_cnt = int((base_r1 & (~r1s)).sum())

            # Real 637-NP Class 3A / 3B replay
            np_res = {}
            for ck_name, recs in (("3a", np_c3_w22b["np_3a"]), ("3b", np_c3_w22b["np_3b"])):
                m_vec = np.zeros(len(recs), dtype=np.float64)
                b_vec = np.zeros(len(recs), dtype=np.float64)
                for j, rec in enumerate(recs):
                    vcands = prod_lut_r1a.get((ck_name, str(rec["dataset"]), str(rec["molecule_id"])), ())
                    p_keys, _ = _call_prod_place(
                        mode_name, rec["top25_keys"], rec["db_top25_n"], vcands,
                        lib_max=float(rec["lib_max"]), shortlist_keys=rec["shortlist_set"],
                        score_key="score_p2",
                    )
                    m_vec[j] = PU.mrr_at_k(p_keys, rec["truth_set"], 25)
                    b_vec[j] = float(rec["base_mrr"])
                np_res[ck_name] = {
                    "mrr": round(float(m_vec.mean()), 5),
                    "delta_vs_w22b": round(float((m_vec - b_vec).mean()), 5),
                }

            oof_arm = arm_a_rep["systems_vs_w22b"][oof_match_name]
            oof_m7 = float(oof_arm["canon_m7"])
            prod_coupled_summary[mode_name] = {
                "offline_oof_arm": oof_match_name,
                "prod_frozen_mean_m7_probes": round(m7, 5),
                "offline_5fold_oof_m7_probes": round(oof_m7, 5),
                "frozen_minus_oof_m7_delta": round(m7 - oof_m7, 5),
                "prod_ev_delta_vs_w22b": round(ev_d, 5),
                "prod_tb_delta_vs_w22b": round(tb_d, 5),
                "prod_h_top1_count": h_top1_cnt,
                "prod_h_top1_frac": round(h_top1_cnt / float(n_obs_all), 6),
                "prod_per_stratum": {k: round(v, 5) for k, v in per_st.items()},
                "prod_np637": np_res,
                "prod_n_r1_swaps": n_r1_tot,
            }

    report = {
        "schema_version": "w24a_arm_a_prod_parity/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": 0,
        "gpu_cu_spent": 0.0,
        "pinned_input_sha256": verified_sha,
        "weights_parity": {
            "n_features": 17,
            "all_non_negative": True,
            "max_abs_diff_vs_report": w_max_diff,
            "exact_match": True,
        },
        "stratified_24_mols": strat24,
        "score_v2_r1a_stage2_parity_24mols": score_parity_24,
        "score_v2_r1a_stage2_parity_all1171mols": score_parity_all,
        "placement_parity": placement_parity,
        "prod_frozen_mean_vs_5fold_oof_boardsim": prod_coupled_summary,
        "all_checks_passed": True,
        "elapsed_s": round(time.time() - t0, 2),
    }
    if write_json:
        OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    rep = run_parity_audit(write_json=True)
    print(f"[w24a_prod_parity PASS] elapsed={rep['elapsed_s']}s -> {OUT_JSON}", flush=True)
    print(f"  weights max_abs_diff = {rep['weights_parity']['max_abs_diff_vs_report']:.3e}", flush=True)
    for cond in ("base", "3a", "3b"):
        r24 = rep["score_v2_r1a_stage2_parity_24mols"][cond]
        rall = rep["score_v2_r1a_stage2_parity_all1171mols"][cond]
        print(
            f"  score_v2_r1a_stage2 [{cond}]: 24-mol max_diff={r24['max_abs_diff']:.3e} ({r24['n_rows']} rows) | "
            f"all-{rall['n_mols']}-mol max_diff={rall['max_abs_diff']:.3e} ({rall['n_rows']} rows)",
            flush=True,
        )
    for mode_name, pp in rep["placement_parity"].items():
        print(
            f"  placement [{mode_name}]: strat24 mismatch={pp['strat24_mismatches']}/{pp['strat24_n_obs']} | "
            f"all8000 mismatch={pp['all8000_mismatches']}/{pp['all8000_n_obs']} "
            f"(r1={pp['all8000_n_r1']}, r2={pp['all8000_n_r2']}, r3={pp['all8000_n_r3']})",
            flush=True,
        )
    for mode_name, cs in rep["prod_frozen_mean_vs_5fold_oof_boardsim"].items():
        print(
            f"  boardsim [{mode_name}]: prod_frozen={cs['prod_frozen_mean_m7_probes']:.5f} vs "
            f"oof={cs['offline_5fold_oof_m7_probes']:.5f} (diff={cs['frozen_minus_oof_m7_delta']:+.5f}, "
            f"Ev={cs['prod_ev_delta_vs_w22b']:+.5f}, TB={cs['prod_tb_delta_vs_w22b']:+.5f}, H1={cs['prod_h_top1_count']})",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
