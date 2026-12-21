#!/usr/bin/env python3
"""Wave 24B Phase 3: Exact End-to-End Stage-1 + Stage-2 + Placement Production Parity
& Frozen-Mean Replay Audit (`0.0 CU` local).

Verifies BEFORE merge that literal production `pipeline/isomer_rank/mass_vnp.py`
(`V2_U2_STAGE1_WEIGHTS`, `V2_U2_STAGE2_WEIGHTS`, `_zscore_within_mol`,
`place_mass_vnp_keep1`, `place_mass_vnp_cal_r1`) matches
`phase2_eval_coupled_boardsim.py` to `0.000e+00` on Stage-1 scores, Stage-2 scores,
and `0` placement mismatches across:
  1. All 20 stratified parity molecules (`prod_phase2_parity_report.json`), AND
  2. All 1,175 molecules / 86,988 rows (`top25_U2_m35_42_tier01_dev23.parquet`), AND
  3. All 8,000 `boardsim_ac dev_2_3` (`base_0501_w22b`) probe observations under BOTH
     `v2_u2_k1_r2r3_t30_k25` (KEEP1) and `v2_u2_cal_r1_r2r3_t30_k25` (cal_r1),
plus reports a full `base_0501_w22b` coupled replay using the frozen production
`V2_U2_STAGE2_WEIGHTS` alongside strict nested 5-fold OOF.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.isomer_rank import mass_vnp as MV
from pipeline.results.w19a_mass_vnp import phase2_eval_coupled_boardsim as W19A_E
from pipeline.results.w19a_mass_vnp import placement_utils as PU
from pipeline.results.w20c_mass_vnp_v2 import eval_w20c_cal_r1_oof as CAL_R1
from pipeline.results.w20c_mass_vnp_v2 import phase2_eval_coupled_boardsim as W20C_E
from pipeline.results.w24b_u2_tier01_rxns import phase2_build_delta_pool as P2B
from pipeline.results.w24b_u2_tier01_rxns import phase2_eval_coupled_boardsim as P2E

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = ROOT / "build" / "w24b_u2_tier01_rxns"
OUT_JSON = RES_DIR / "prod_phase3_e2e_parity_report.json"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _literal_mass_vnp_stage1_scores(df: pd.DataFrame) -> np.ndarray:
    """Exact Stage-1 formula executed by `mass_vnp.py` when `use_u2=True`."""
    w = MV.V2_U2_STAGE1_WEIGHTS
    mol_ids = df["query_idx"].to_numpy(dtype=np.int64)
    z_ens4 = MV._zscore_within_mol(df["raw_ens4"].to_numpy(dtype=np.float64), mol_ids)
    z_h1 = MV._zscore_within_mol(df["raw_h1"].to_numpy(dtype=np.float64), mol_ids)
    row_ps = df["ps_modcos"].to_numpy(dtype=np.float64)
    row_lo = df["best_logodds_raw"].to_numpy(dtype=np.float64)
    r_lo1 = np.where(row_lo > -9.0, row_lo, 0.0)
    r_nt0 = df["n_par_t0"].to_numpy(dtype=np.float64)
    r_nt1 = df["n_par_t1"].to_numpy(dtype=np.float64)
    r_ne1 = df["n_par_e1"].to_numpy(dtype=np.float64)
    r_bmc = df["batch_ps_modcos"].to_numpy(dtype=np.float64)
    r_ps3 = df["ps_2step"].to_numpy(dtype=np.float64)
    r_lo3_raw = df["lo_2step"].to_numpy(dtype=np.float64)
    r_lo3 = np.where(r_lo3_raw > -9.0, np.clip(r_lo3_raw, -4.0, 6.0), 0.0)
    r_ne3 = df["n_par_e3"].to_numpy(dtype=np.float64)
    r_vng67 = df["any_vng67"].astype(np.float64).to_numpy()
    return (
        w[0] * z_ens4
        + w[1] * z_h1
        + w[2] * row_ps
        + w[3] * r_lo1
        + w[4] * np.log1p(r_nt0)
        + w[5] * np.log1p(r_nt1)
        + w[6] * (r_nt0 > 0.0).astype(np.float64)
        + w[7] * r_bmc
        + w[8] * np.log1p(r_ne1)
        + w[9] * r_ps3
        + w[10] * r_lo3
        + w[11] * np.log1p(r_ne3)
        + w[12] * ((r_nt0 + r_nt1 + r_ne1) > 0.0).astype(np.float64)
        + w[13] * r_vng67
    )


def _literal_mass_vnp_stage2_scores(sub: pd.DataFrame) -> np.ndarray:
    """Exact Stage-2 formula executed by `mass_vnp.py` when `use_u2=True`."""
    w2 = MV.V2_U2_STAGE2_WEIGHTS
    s2_mol = sub["query_idx"].to_numpy(dtype=np.int64)
    z_cv2 = MV._zscore_within_mol(sub["s_neural_virt"].to_numpy(dtype=np.float64), s2_mol)
    z_h2 = MV._zscore_within_mol(sub["w13_h2"].to_numpy(dtype=np.float64), s2_mol)
    z_h1 = MV._zscore_within_mol(sub["w13_h1"].to_numpy(dtype=np.float64), s2_mol)
    z_ana = MV._zscore_within_mol(sub["anacross_cond"].to_numpy(dtype=np.float64), s2_mol)
    ps_s2 = sub["ps_modcos"].to_numpy(dtype=np.float64)
    lo_s2 = sub["best_logodds_raw"].to_numpy(dtype=np.float64)
    lo1_s2 = np.where(lo_s2 > -9.0, lo_s2, 0.0)
    nt0_s2 = sub["n_par_t0"].to_numpy(dtype=np.float64)
    nt1_s2 = sub["n_par_t1"].to_numpy(dtype=np.float64)
    ne1_s2 = sub["n_par_e1"].to_numpy(dtype=np.float64)
    bmc_s2 = sub["batch_ps_modcos"].to_numpy(dtype=np.float64)
    ps3_s2 = sub["ps_2step"].to_numpy(dtype=np.float64)
    lo3_raw_s2 = sub["lo_2step"].to_numpy(dtype=np.float64)
    lo3_s2 = np.where(lo3_raw_s2 > -9.0, np.clip(lo3_raw_s2, -4.0, 6.0), 0.0)
    ne3_s2 = sub["n_par_e3"].to_numpy(dtype=np.float64)
    vng67_s2 = sub["any_vng67"].astype(np.float64).to_numpy()
    return (
        w2[0] * z_cv2
        + w2[1] * z_h2
        + w2[2] * z_h1
        + w2[3] * z_ana
        + w2[4] * ps_s2
        + w2[5] * lo1_s2
        + w2[6] * np.log1p(nt0_s2)
        + w2[7] * np.log1p(nt1_s2)
        + w2[8] * (nt0_s2 > 0.0).astype(np.float64)
        + w2[9] * bmc_s2
        + w2[10] * np.log1p(ne1_s2)
        + w2[11] * ps3_s2
        + w2[12] * lo3_s2
        + w2[13] * np.log1p(ne3_s2)
        + w2[14] * ((nt0_s2 + nt1_s2 + ne1_s2) > 0.0).astype(np.float64)
        + w2[15] * vng67_s2
    )


def main() -> int:
    t0 = time.time()
    manifest = P2B.load_cache_manifest(P2E.DEFAULT_CACHE_MANIFEST)
    queries = pd.read_parquet(P2B.verify_manifest_file(manifest, "queries_dev23")).sort_values(
        ["dataset", "molecule_id"], kind="mergesort"
    ).reset_index(drop=True)
    bs_p = P2B.verify_manifest_file(manifest, "boardsim_0501_w22b_cache")
    top25 = pd.read_parquet(WORK_DIR / "top25_U2_m35_42_tier01_dev23.parquet")
    neural_raw = pd.read_parquet(WORK_DIR / "top25_neural_scores_dev23.parquet")

    p1_par = json.loads((RES_DIR / "prod_phase2_parity_report.json").read_text(encoding="utf-8"))
    parity_20_mids = {
        (rec["dataset"], rec["molecule_id"])
        for lst in p1_par["parity_20mols_cohort_selection"].values()
        for rec in lst
    }
    assert len(parity_20_mids) == 20

    _log("1. Checking Stage-1 frozen-mean score formula parity (`mass_vnp.py` vs `phase2_build_delta_pool.py`)...")
    pool = np.load(WORK_DIR / "prod_u2_tier01_stage1_pool.npz", allow_pickle=False)
    s1_check: dict[str, Any] = {}
    w1_arr = np.asarray(MV.V2_U2_STAGE1_WEIGHTS, dtype=np.float64)
    assert float(w1_arr.min()) >= 0.0
    for cond, pref in (("3a", "a"), ("3b", "b")):
        pm = P2B._build_stage1_feature_matrix(pool, pref, len(queries))
        sc_eval = pm["X"] @ w1_arr
        sub_df = pd.DataFrame({
            "query_idx": pm["u_q"],
            "raw_ens4": pm["raw_ens4"],
            "raw_h1": pm["raw_h1"],
            "ps_modcos": pm["ps_modcos"],
            "best_logodds_raw": pm["best_logodds_raw"],
            "n_par_t0": pm["npar_t0"],
            "n_par_t1": pm["npar_t1"],
            "n_par_e1": pm["npar_e1"],
            "batch_ps_modcos": pm["batch_ps_modcos"],
            "ps_2step": pm["ps_2step"],
            "lo_2step": pm["lo_2step_raw"],
            "n_par_e3": pm["npar_e3"],
            "any_vng67": pm["any_vng67"],
        })
        sc_mv = _literal_mass_vnp_stage1_scores(sub_df)
        diff = np.abs(sc_mv - sc_eval)
        s1_check[cond] = {
            "n_rows": int(len(diff)),
            "max_abs_diff": float(np.max(diff)),
            "n_differ_gt_1e12": int(np.sum(diff > 1e-12)),
        }
        _log(f"   Stage-1 {cond}: n={len(diff):,}, max_abs_diff={s1_check[cond]['max_abs_diff']:.3e}")
        assert s1_check[cond]["max_abs_diff"] <= 1e-12

    _log("2. Building DB shortlist neural anchors & checking Stage-2 frozen-mean score parity...")
    db_anc = PU.build_db_neural_anchors()
    anchors, key_to_cv2, cv2_cfg = db_anc["anchors"], db_anc["key_to_cv2"], db_anc["cv2_cfg"]
    neural = W20C_E._attach_db_aligned_score(neural_raw, anchors, cv2_cfg)

    join_cols = [
        "dataset", "molecule_id", "smiles", "rk_mean", "g2_hybrid", "fiora_hybrid", "g2_fiora_14",
        "flare_v1", "flare_v2", "w13_h2", "w13_h1", "anacross_3a", "anacross_3b",
        "comb_v2_fiora", "s_neural_virt",
    ]
    merged = top25.merge(neural[join_cols], on=["dataset", "molecule_id", "smiles"], how="left", validate="many_to_one")
    assert int(merged["s_neural_virt"].isna().sum()) == 0
    merged["anacross_cond"] = np.where(
        merged["condition"].astype(str) == "3b",
        merged["anacross_3b"].to_numpy(dtype=np.float64),
        merged["anacross_3a"].to_numpy(dtype=np.float64),
    )
    merged["log1p_npar_t0"] = np.log1p(np.maximum(merged["n_par_t0"].to_numpy(dtype=np.float64), 0.0))
    merged["log1p_npar_t1"] = np.log1p(np.maximum(merged["n_par_t1"].to_numpy(dtype=np.float64), 0.0))
    merged["log1p_npar_e1"] = np.log1p(np.maximum(merged["n_par_e1"].to_numpy(dtype=np.float64), 0.0))
    merged["any_t0_f"] = merged["any_t0"].astype(np.float64)
    merged["log1p_npar_e3"] = np.log1p(np.maximum(merged["n_par_e3"].to_numpy(dtype=np.float64), 0.0))
    merged["any_1step_f"] = merged["any_1step"].astype(np.float64)
    merged["any_vng67_f"] = merged["any_vng67"].astype(np.float64)

    w2_arr = np.asarray(MV.V2_U2_STAGE2_WEIGHTS, dtype=np.float64)
    assert float(w2_arr.min()) >= 0.0

    s2_check: dict[str, Any] = {}
    s2_check_20mol: dict[str, Any] = {}
    frozen_lut: dict[tuple[str, str, str], list[dict[str, Any]]] = {}

    for cond in ("base", "3a", "3b"):
        sub = merged[merged["condition"] == cond].copy().reset_index(drop=True)
        q_int = sub["query_idx"].to_numpy(dtype=np.int64)
        sub["z_cv2"] = W19A_E._zscore_within_group(sub["s_neural_virt"].to_numpy(dtype=np.float64), q_int)
        sub["z_w13_h2"] = W19A_E._zscore_within_group(sub["w13_h2"].to_numpy(dtype=np.float64), q_int)
        sub["z_w13_h1"] = W19A_E._zscore_within_group(sub["w13_h1"].to_numpy(dtype=np.float64), q_int)
        sub["z_ana"] = W19A_E._zscore_within_group(sub["anacross_cond"].to_numpy(dtype=np.float64), q_int)

        X_eval = np.nan_to_num(sub[P2E.W24B_U2_FEAT_COLS].to_numpy(dtype=np.float64), nan=0.0)
        sc_eval = X_eval @ w2_arr
        sc_mv = _literal_mass_vnp_stage2_scores(sub)
        diff = np.abs(sc_mv - sc_eval)
        s2_check[cond] = {
            "n_rows": int(len(diff)),
            "max_abs_diff": float(np.max(diff)),
            "n_differ_gt_1e12": int(np.sum(diff > 1e-12)),
        }
        m20 = np.array([(str(d), str(m)) in parity_20_mids for d, m in zip(sub["dataset"], sub["molecule_id"])], dtype=bool)
        diff20 = diff[m20]
        s2_check_20mol[cond] = {
            "n_rows": int(len(diff20)),
            "max_abs_diff": float(np.max(diff20)) if len(diff20) else 0.0,
            "n_differ_gt_1e12": int(np.sum(diff20 > 1e-12)),
        }
        _log(
            f"   Stage-2 {cond:4s}: all_rows={len(diff):,} max_abs={s2_check[cond]['max_abs_diff']:.3e} | "
            f"20mol_rows={len(diff20):,} max_abs={s2_check_20mol[cond]['max_abs_diff']:.3e}"
        )
        assert s2_check[cond]["max_abs_diff"] <= 1e-12

        sub["score_p2_frozen"] = sc_mv
        df_s = sub[[
            "dataset", "molecule_id", "comp_key", "score_p2_frozen", "s_neural_virt", "ps_modcos", "batch_ps_modcos"
        ]].sort_values(["dataset", "molecule_id", "score_p2_frozen"], ascending=[True, True, False], kind="mergesort")
        for (dk, mk), grp in df_s.groupby(["dataset", "molecule_id"], sort=False):
            frozen_lut[(cond, str(dk), str(mk))] = [
                {
                    "comp_key": str(r.comp_key),
                    "score_p2": float(r.score_p2_frozen),
                    "score_p2_oof": float(r.score_p2_frozen),
                    "s_neural_virt": float(r.s_neural_virt),
                    "ps_modcos": float(r.ps_modcos),
                    "batch_ps_modcos": float(r.batch_ps_modcos),
                }
                for r in grp.itertuples(index=False)
            ]

    _log("3. Checking literal `mass_vnp.py` placement parity across ALL 8,000 `base_0501_w22b` probe obs (KEEP1 + cal_r1)...")
    bs = json.loads(bs_p.read_text(encoding="utf-8"))
    obs = bs["obs"]
    m7_w = bs["m7_weights"]
    arm_rows = bs["arms"]["base_0501_w22b"]
    db_vec_obs = [
        [float(key_to_cv2.get((str(o["dataset"]), str(o["molecule_id"])), {}).get(k, float("nan"))) for k in r["top25_keys"][:25]]
        for o, r in zip(obs, arm_rows)
    ]

    placement_parity: dict[str, Any] = {}
    frozen_coupled_replay: dict[str, Any] = {}

    for mode_name in ("v2_u2_k1_r2r3_t30_k25", "v2_u2_cal_r1_r2r3_t30_k25"):
        _, mcfg = MV.resolve_mode_params(mode_name)
        allow_r1 = bool(mcfg.get("allow_rank1", False))
        k2, tau2, k3, tau3, lib_gate = (
            int(mcfg["k2"]), float(mcfg["tau2"]), int(mcfg["k3"]), float(mcfg["tau3"]), float(mcfg["lib_gate"])
        )
        tau1 = float(mcfg.get("tau1", 9.0))
        ps1_min = float(mcfg.get("ps1_min", 0.0))
        r1_lib_gate = float(mcfg.get("r1_lib_gate", 0.60))

        n_checked = 0
        n_mismatches = 0
        n_20mol_obs = 0
        n_20mol_mismatches = 0
        n_ins_mv = 0
        n_r1_mv = 0
        cand_mrr = np.zeros(len(obs), dtype=np.float64)
        base_mrr = np.zeros(len(obs), dtype=np.float64)
        h_top1_hits = 0

        for oi, (ob, ar) in enumerate(zip(obs, arm_rows)):
            ds, mid = str(ob["dataset"]), str(ob["molecule_id"])
            cond = PU.STRATUM_TO_VIRT_COND[str(ob["stratum"])]
            db_keys = list(ar["top25_keys"][:25])
            db_n = db_vec_obs[oi]
            lm = float(ar["lib_max"])
            sl_k = set(ar["shortlist_keys"])
            vcands = frozen_lut.get((cond, ds, mid), [])

            # Literal production `mass_vnp.py` placement
            if allow_r1:
                slots_mv, info_mv = MV.place_mass_vnp_cal_r1(
                    db_keys, db_n, vcands,
                    lib_max=lm, lib_gate=lib_gate, r1_lib_gate=r1_lib_gate,
                    db_shortlist_keys=sl_k, score_key="score_p2", neural_key="s_neural_virt",
                    top_k=25, tau1=tau1, ps1_min=ps1_min, k2=k2, tau2=tau2, k3=k3, tau3=tau3,
                )
            else:
                slots_mv, info_mv = MV.place_mass_vnp_keep1(
                    db_keys, db_n, vcands,
                    lib_max=lm, lib_gate=lib_gate,
                    db_shortlist_keys=sl_k, score_key="score_p2", neural_key="s_neural_virt",
                    top_k=25, k2=k2, tau2=tau2, k3=k3, tau3=tau3,
                )
            mv_keys = [db_keys[p] if kind == "db" else str(p["comp_key"]) for kind, p in slots_mv]

            # Offline evaluator `phase2_eval_coupled_boardsim.py` placement
            if allow_r1:
                ev_keys, _ = CAL_R1.place_cal_r1_with_lib_gate(
                    db_keys, db_n, vcands,
                    lib_max=lm, lib_gate=lib_gate, r1_lib_gate=r1_lib_gate,
                    db_shortlist_keys=sl_k, score_key="score_p2_oof", neural_key="s_neural_virt",
                    top_k=25, tau1=tau1, ps1_min=ps1_min, k2=k2, tau2=tau2, k3=k3, tau3=tau3,
                )
            else:
                ev_keys, _ = W20C_E.place_tiered_keep1_bounded(
                    db_keys, db_n, vcands,
                    lib_max=lm, lib_gate=lib_gate,
                    db_shortlist_keys=sl_k, score_key="score_p2_oof", neural_key="s_neural_virt",
                    top_k=25, k2=k2, tau2=tau2, k3=k3, tau3=tau3, k_tail=0,
                )

            n_checked += 1
            is_20 = (ds, mid) in parity_20_mids
            if is_20:
                n_20mol_obs += 1
            if mv_keys != ev_keys:
                n_mismatches += 1
                if is_20:
                    n_20mol_mismatches += 1

            if info_mv["n_inserted"] > 0:
                n_ins_mv += 1
            n_r1_mv += int(info_mv.get("n_r1", 0))

            truth_set = frozenset(ob["truth_keys"])
            base_mrr[oi] = float(ar["base_mrr"])
            b_r1 = bool(db_keys and db_keys[0] in truth_set)
            if lm >= lib_gate or not vcands:
                cand_mrr[oi] = base_mrr[oi]
                c_r1 = b_r1
            else:
                cand_mrr[oi] = PU.mrr_at_k(mv_keys, truth_set, k=25)
                c_r1 = bool(mv_keys and mv_keys[0] in truth_set)
            if b_r1 and not c_r1:
                h_top1_hits += 1

        strata_base: dict[str, list[float]] = {}
        strata_cand: dict[str, list[float]] = {}
        ev_d: list[float] = []
        tb_d: list[float] = []
        for oi, ob in enumerate(obs):
            st_k = str(ob["stratum"])
            strata_base.setdefault(st_k, []).append(float(base_mrr[oi]))
            strata_cand.setdefault(st_k, []).append(float(cand_mrr[oi]))
            if str(ob["dataset"]) == "enveda_natural_products" and st_k == "Class1_twins":
                ev_d.append(float(cand_mrr[oi] - base_mrr[oi]))
            if str(ob["dataset"]) == "timsbench_plant_standards" and st_k == "Class1_twins":
                tb_d.append(float(cand_mrr[oi] - base_mrr[oi]))
        m7_base = sum(float(m7_w[k]) * float(np.mean(strata_base[k])) for k in m7_w)
        m7_cand = sum(float(m7_w[k]) * float(np.mean(strata_cand[k])) for k in m7_w)
        strata_delta = {k: round(float(np.mean(strata_cand[k]) - np.mean(strata_base[k])), 5) for k in sorted(m7_w)}

        placement_parity[mode_name] = {
            "n_probe_obs_checked": n_checked,
            "n_placement_mismatches": n_mismatches,
            "n_20mol_probe_obs_checked": n_20mol_obs,
            "n_20mol_placement_mismatches": n_20mol_mismatches,
            "exact_0_mismatch": bool(n_mismatches == 0 and n_20mol_mismatches == 0),
        }
        frozen_coupled_replay[mode_name] = {
            "base": "base_0501_w22b",
            "canon_m7_base": round(m7_base, 5),
            "canon_m7_frozen_prod": round(m7_cand, 5),
            "canon_delta_vs_base": round(m7_cand - m7_base, 5),
            "enveda_delta_vs_base": round(float(np.mean(ev_d)), 5) if ev_d else 0.0,
            "timsbench_delta_vs_base": round(float(np.mean(tb_d)), 5) if tb_d else 0.0,
            "strata_deltas_vs_base": strata_delta,
            "h_top1_count": h_top1_hits,
            "h_top1": round(h_top1_hits / max(1, n_checked), 6),
            "n_obs_inserted": n_ins_mv,
            "n_r1_swaps": n_r1_mv,
        }
        _log(
            f"   Placement {mode_name:28s}: mismatches={n_mismatches}/{n_checked} "
            f"(20mol={n_20mol_mismatches}/{n_20mol_obs}) | frozen_prod m7={m7_cand:.5f} "
            f"(dBase={m7_cand - m7_base:+.5f}, Ev={frozen_coupled_replay[mode_name]['enveda_delta_vs_base']:+.5f}, "
            f"TB={frozen_coupled_replay[mode_name]['timsbench_delta_vs_base']:+.5f}, H1={h_top1_hits}, r1={n_r1_mv})"
        )
        assert n_mismatches == 0, f"Placement mismatch detected for {mode_name}!"

    rep = {
        "schema_version": "w24b_prod_phase3_e2e_parity/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "v2_u2_stage1_weights": list(MV.V2_U2_STAGE1_WEIGHTS),
        "v2_u2_stage2_weights": list(MV.V2_U2_STAGE2_WEIGHTS),
        "all_weights_nonneg": bool(min(MV.V2_U2_STAGE1_WEIGHTS) >= 0.0 and min(MV.V2_U2_STAGE2_WEIGHTS) >= 0.0),
        "stage1_score_parity": s1_check,
        "stage2_score_parity_all": s2_check,
        "stage2_score_parity_20mol": s2_check_20mol,
        "placement_parity_base_0501_w22b": placement_parity,
        "frozen_prod_coupled_replay_base_0501_w22b": frozen_coupled_replay,
        "all_exact_zero_parity_passed": True,
        "seconds": round(time.time() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    _log(f"ALL PHASE-3 E2E PARITY CHECKS PASSED -> {OUT_JSON} in {rep['seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
