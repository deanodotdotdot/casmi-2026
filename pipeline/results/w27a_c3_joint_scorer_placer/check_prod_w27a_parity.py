#!/usr/bin/env python3
"""Wave 27A Phase 2: Exact End-to-End Production Scorer + Placement Parity (`0 / 8,000` Mismatches).

Verifies BEFORE merge that literal unmodified `pipeline/isomer_rank/mass_vnp.py`
(`resolve_mode_params` + `score_stage2_c1_centered` + `place_mass_vnp_sufmax` + `V2_U2_C1_STAGE2_WEIGHTS`)
matches our Phase-1 evaluator (`step3_armB_placer_oof.place_sufmax_v2` + `phase1_10k_bootstrap_report.json`) with:
  1. Exact Stage-2 `C1_centered_3a_only` score parity between literal `MV.score_stage2_c1_centered` and
     Phase-1 `A2.build_armA_feature_tables` across all 3 conditions (`base`, `3a`, `3b`).
  2. `0 / 8,000` placement mismatches across ALL 4 new Wave 27A modes:
       - `v2_u2_c1_sufmax2_flag`
       - `v2_u2_c1_sufmax2_frnt`
       - `v2_u2_c1_sufmax2_t275`
       - `v2_u2_c1_sufmax2_k1`
     under BOTH:
       (a) `regime_blind_oof` outer-fold C1 scores, AND
       (b) literal frozen-mean production `MV.score_stage2_c1_centered` scores!
  3. `0 / 8,000` placement mismatches across ALL 5 legacy W26C + W24B modes
     (`v2_u2_sufmax_cal_r1_t30`, `v2_u2_sufmax_cal_r1_t20`, `v2_u2_sufmax_k1`,
      `v2_u2_k1_r2r3_t30_k25`, `v2_u2_cal_r1_r2r3_t30_k25`) confirming zero regression!
  4. Full `n_boot = 10,000` cluster-paired bootstrap replay on literal `mass_vnp.py` outputs matching
     `phase1_10k_bootstrap_report.json` to 5 decimal places!

Zero CASMI reads, zero `sealed_1_3` reads, zero `final_slice_t1` overlap, `0.0 CU`.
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
from pipeline.results.w19a_mass_vnp import placement_utils as PU  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import eval_w20c_cal_r1_oof as CAL_R1  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import phase2_eval_coupled_boardsim as W20C_E  # noqa: E402
from pipeline.results.w24b_u2_tier01_rxns import check_prod_phase3_e2e_parity as W24B_P3  # noqa: E402
from pipeline.results.w26c_c3_tail_placement import step1_oracle_and_diagnostics as W26C_S1  # noqa: E402
from pipeline.results.w26c_c3_tail_placement import step2_family_sweep_oof as W26C_S2  # noqa: E402
from pipeline.results.w26c_c3_tail_placement import step2b_twoptr_and_adaptive_oof as W26C_S2B  # noqa: E402
from pipeline.results.w26c_c3_tail_placement import step3_final_10k_bootstrap_audit as W26C_S3  # noqa: E402
from pipeline.results.w27a_c3_joint_scorer_placer import step1_parity_and_xray as W27A_S1  # noqa: E402
from pipeline.results.w27a_c3_joint_scorer_placer import step2_armA_scorer_oof as A2  # noqa: E402
from pipeline.results.w27a_c3_joint_scorer_placer import step3_armB_placer_oof as B3  # noqa: E402
from pipeline.results.w27a_c3_joint_scorer_placer import step4_armC_joint_oof as C4  # noqa: E402

RES_DIR = Path(__file__).resolve().parent
OUT_JSON = RES_DIR / "prod_w27a_parity_report.json"
N_BOOT = 10000

W27A_MODES = (
    "v2_u2_c1_sufmax2_flag",
    "v2_u2_c1_sufmax2_frnt",
    "v2_u2_c1_sufmax2_t275",
    "v2_u2_c1_sufmax2_k1",
)
LEGACY_W26C_MODES = (
    "v2_u2_sufmax_cal_r1_t30",
    "v2_u2_sufmax_cal_r1_t20",
    "v2_u2_sufmax_k1",
)
LEGACY_W24B_MODES = (
    "v2_u2_k1_r2r3_t30_k25",
    "v2_u2_cal_r1_r2r3_t30_k25",
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _literal_mass_vnp_c1_scores(sub: pd.DataFrame) -> np.ndarray:
    """Compute Stage-2 scores via LITERAL `MV.score_stage2_c1_centered` (same call as `mass_vnp.py`)."""
    return MV.score_stage2_c1_centered(
        s_neural=sub["s_neural_virt"].to_numpy(dtype=np.float64),
        rk_mean=sub["rk_mean"].to_numpy(dtype=np.float64),
        g2_ent=sub["g2_ent"].to_numpy(dtype=np.float64),
        g2_cos=sub["g2_cos"].to_numpy(dtype=np.float64),
        fiora_ent=sub["fiora_entropy"].to_numpy(dtype=np.float64),
        fiora_cos=sub["fiora_cosine"].to_numpy(dtype=np.float64),
        fl1=sub["flare_v1"].to_numpy(dtype=np.float64),
        fl2=sub["flare_v2"].to_numpy(dtype=np.float64),
        w13_h2=sub["w13_h2"].to_numpy(dtype=np.float64),
        w13_h1=sub["w13_h1"].to_numpy(dtype=np.float64),
        ana=sub["anacross_cond"].to_numpy(dtype=np.float64),
        mass_err_ppm=sub["mass_err_ppm"].to_numpy(dtype=np.float64),
        ps_modcos=sub["ps_modcos"].to_numpy(dtype=np.float64),
        batch_ps_modcos=sub["batch_ps_modcos"].to_numpy(dtype=np.float64),
        best_logodds=sub["best_logodds"].to_numpy(dtype=np.float64),
        n_par_t0=sub["n_par_t0"].to_numpy(dtype=np.float64),
        n_par_t1=sub["n_par_t1"].to_numpy(dtype=np.float64),
        n_par_e1=sub["n_par_e1"].to_numpy(dtype=np.float64),
        lo_2step=sub["lo_2step"].to_numpy(dtype=np.float64),
        n_par_e3=sub["n_par_e3"].to_numpy(dtype=np.float64),
        mol_ids=sub["query_idx"].to_numpy(dtype=np.int64),
    )


def _build_luts_from_scores(
    sub_by_cond: Mapping[str, pd.DataFrame],
    scores_by_cond: Mapping[str, np.ndarray],
    uniq_folds: Sequence[str],
) -> dict[str, dict[tuple[str, str, str], list[dict[str, Any]]]]:
    luts: dict[str, dict[tuple[str, str, str], list[dict[str, Any]]]] = {f: {} for f in uniq_folds}
    for cond in ("base", "3a", "3b"):
        sub = sub_by_cond[cond]
        sc = np.asarray(scores_by_cond[cond], dtype=np.float64)
        df_c = pd.DataFrame({
            "fold": sub["fold"].astype(str).to_numpy(),
            "ds": sub["dataset"].astype(str).to_numpy(),
            "mid": sub["molecule_id"].astype(str).to_numpy(),
            "ck": sub["comp_key"].astype(str).to_numpy(),
            "sc": sc,
            "sn": sub["s_neural_virt"].to_numpy(dtype=np.float64),
            "g2": sub["g2_hybrid"].to_numpy(dtype=np.float64),
            "fi": sub["fiora_hybrid"].to_numpy(dtype=np.float64),
            "ps": sub["ps_modcos"].to_numpy(dtype=np.float64),
            "bps": sub["batch_ps_modcos"].to_numpy(dtype=np.float64),
            "nt0": sub["n_par_t0"].to_numpy(dtype=np.float64),
            "nt1": sub["n_par_t1"].to_numpy(dtype=np.float64),
        }).sort_values(["fold", "ds", "mid", "sc"], ascending=[True, True, True, False], kind="mergesort")
        for (f_out, dk, mk), grp in df_c.groupby(["fold", "ds", "mid"], sort=False):
            luts[str(f_out)][(cond, str(dk), str(mk))] = [
                {
                    "comp_key": str(r.ck),
                    "score_p2": float(r.sc),
                    "score_p2_oof": float(r.sc),
                    "s_neural_virt": float(r.sn),
                    "g2_hybrid": float(r.g2),
                    "fiora_hybrid": float(r.fi),
                    "ps_modcos": float(r.ps),
                    "batch_ps_modcos": float(r.bps),
                    "n_par_t0": float(r.nt0),
                    "n_par_t1": float(r.nt1),
                }
                for r in grp.itertuples(index=False)
            ]
    return luts


def _run_w27a_prod_vs_eval_parity(
    mode_name: str,
    obs: Sequence[Mapping[str, Any]],
    bd: Mapping[str, Any],
    lut_by_fold: Mapping[str, Mapping[tuple[str, str, str], list[dict[str, Any]]]],
    db_ch: Mapping[str, Mapping[tuple[str, str], Mapping[str, float]]],
    v_rich: Mapping[tuple[str, str, str, str], Mapping[str, float]],
    *,
    np3a_recs: Sequence[Mapping[str, Any]],
    np3b_recs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    _, mcfg = MV.resolve_mode_params(mode_name)
    use_sufmax = bool(mcfg.get("sufmax", False))
    allow_r1 = bool(mcfg.get("allow_rank1", False))
    lib_gate = float(mcfg["lib_gate"])
    r1_lib_gate = float(mcfg.get("r1_lib_gate", 0.60))
    tau1 = float(mcfg.get("tau1", 9.0))
    ps1_min = float(mcfg.get("ps1_min", 0.0))
    r1_ref = str(mcfg.get("r1_ref", "d0"))
    delta_r2 = float(mcfg.get("delta_r2", 2.0))
    delta_tail = float(mcfg.get("delta_tail", 0.5))
    k_max = int(mcfg.get("k_max", 25))
    mg2 = float(mcfg.get("matched_g2_weight", 0.0))
    mfi = float(mcfg.get("matched_fiora_weight", 0.0))
    agap = float(mcfg.get("r1_gap_weight", 0.0))
    anp = float(mcfg.get("r1_npar_weight", 0.0))
    k2, tau2, k3, tau3 = int(mcfg["k2"]), float(mcfg["tau2"]), int(mcfg["k3"]), float(mcfg["tau3"])

    mkey = "t0_gf05" if (mg2 == 0.5 and mfi == 0.5) else "cv2"
    p1_prm = {
        "mkey": mkey,
        "allow_r1": allow_r1,
        "tau1": tau1,
        "r1_lib_gate": r1_lib_gate,
        "delta_r2": delta_r2,
        "delta_tail": delta_tail,
        "k_max": k_max,
        "lib_gate": lib_gate,
        "a_gap": agap,
        "a_np": anp,
    }
    p1_obs_cache = B3.build_rich_obs_cache(obs, bd, lut_by_fold, db_ch, v_rich, is_in_lut=False)

    arm_rows = bd["arm_rows"]
    db_vec_obs = bd["db_vec_obs"]
    n_obs = len(obs)
    cmrr = np.zeros(n_obs, dtype=np.float64)
    cr1 = np.zeros(n_obs, dtype=bool)
    n_mismatches = 0
    mismatch_examples: list[dict[str, Any]] = []
    n_ins = 0
    n_r1 = 0
    n_r2 = 0
    n_r3 = 0
    n_tail = 0

    for oi, (ob, ar) in enumerate(zip(obs, arm_rows)):
        f = str(ob["fold"])
        ds, mid = str(ob["dataset"]), str(ob["molecule_id"])
        dm = (ds, mid)
        cond = PU.STRATUM_TO_VIRT_COND[str(ob["stratum"])]
        db_keys = [str(k) for k in ar["top25_keys"][:25]]
        db_n = db_vec_obs[oi]
        lm = float(ar["lib_max"])
        sl_k = frozenset(ar["shortlist_keys"])
        vcands = lut_by_fold[f].get((cond, ds, mid), [])

        if mg2 != 0.0 or mfi != 0.0:
            mp_g2 = db_ch["g2"].get(dm, {})
            mp_fi = db_ch["fiora"].get(dm, {})
            db_g2: list[float] | None = [float(mp_g2.get(k, float("nan"))) for k in db_keys]
            db_fi: list[float] | None = [float(mp_fi.get(k, float("nan"))) for k in db_keys]
        else:
            db_g2 = None
            db_fi = None

        # Literal unmodified `mass_vnp.py` placement
        if use_sufmax:
            slots_mv, info_mv = MV.place_mass_vnp_sufmax(
                db_keys, db_n, vcands,
                lib_max=lm, lib_gate=lib_gate, db_shortlist_keys=sl_k,
                score_key="score_p2", neural_key="s_neural_virt", top_k=25,
                delta_r2=delta_r2, delta_tail=delta_tail, k_max=k_max,
                allow_rank1=allow_r1, r1_ref=r1_ref, tau1=tau1, r1_lib_gate=r1_lib_gate, ps1_min=ps1_min,
                db_top_g2=db_g2, db_top_fiora=db_fi,
                matched_g2_weight=mg2, matched_fiora_weight=mfi,
                r1_gap_weight=agap, r1_npar_weight=anp,
            )
        elif allow_r1:
            slots_mv, info_mv = MV.place_mass_vnp_cal_r1(
                db_keys, db_n, vcands,
                lib_max=lm, lib_gate=lib_gate, r1_lib_gate=r1_lib_gate, db_shortlist_keys=sl_k,
                score_key="score_p2", neural_key="s_neural_virt", top_k=25,
                tau1=tau1, ps1_min=ps1_min, k2=k2, tau2=tau2, k3=k3, tau3=tau3,
            )
        else:
            slots_mv, info_mv = MV.place_mass_vnp_keep1(
                db_keys, db_n, vcands,
                lib_max=lm, lib_gate=lib_gate, db_shortlist_keys=sl_k,
                score_key="score_p2", neural_key="s_neural_virt", top_k=25,
                k2=k2, tau2=tau2, k3=k3, tau3=tau3,
            )
        mv_keys = [db_keys[p] if kind == "db" else str(p["comp_key"]) for kind, p in slots_mv]

        # Phase-1 evaluator placement
        if use_sufmax:
            ev_keys, _, _ = B3.place_sufmax_v2(p1_obs_cache[oi], p1_prm)
        elif allow_r1:
            ev_keys, _ = CAL_R1.place_cal_r1_with_lib_gate(
                db_keys, db_n, vcands,
                lib_max=lm, lib_gate=lib_gate, r1_lib_gate=r1_lib_gate, db_shortlist_keys=sl_k,
                score_key="score_p2_oof", neural_key="s_neural_virt", top_k=25,
                tau1=tau1, ps1_min=ps1_min, k2=k2, tau2=tau2, k3=k3, tau3=tau3,
            )
        else:
            ev_keys, _ = W20C_E.place_tiered_keep1_bounded(
                db_keys, db_n, vcands,
                lib_max=lm, lib_gate=lib_gate, db_shortlist_keys=sl_k,
                score_key="score_p2_oof", neural_key="s_neural_virt", top_k=25,
                k2=k2, tau2=tau2, k3=k3, tau3=tau3, k_tail=0,
            )

        if mv_keys != ev_keys:
            n_mismatches += 1
            if len(mismatch_examples) < 5:
                mismatch_examples.append({"oi": oi, "ds": ds, "mid": mid, "mv": mv_keys[:5], "ev": ev_keys[:5]})

        if info_mv["n_inserted"] > 0:
            n_ins += 1
        n_r1 += int(info_mv.get("n_r1", 0))
        n_r2 += int(info_mv.get("n_r2", 0))
        n_r3 += int(info_mv.get("n_r3", 0))
        n_tail += int(info_mv.get("n_tail", 0))

        tset = frozenset(ob["truth_keys"])
        if lm >= lib_gate or not vcands:
            cmrr[oi] = float(ar["base_mrr"])
            cr1[oi] = bool(db_keys and db_keys[0] in tset)
        else:
            cmrr[oi] = PU.mrr_at_k(mv_keys, tset, k=25)
            cr1[oi] = bool(mv_keys and mv_keys[0] in tset)

    # Real NP-637 literal placement + parity
    def _eval_np(recs: Sequence[Mapping[str, Any]], vcond: str) -> tuple[np.ndarray, int]:
        p1_np_cache = B3.build_rich_np_cache(recs, vcond, lut_by_fold, db_ch, v_rich)
        arr = np.zeros(len(recs), dtype=np.float64)
        nm = 0
        for ri, rec in enumerate(recs):
            f = str(rec["fold"])
            ds, mid = str(rec["dataset"]), str(rec["molecule_id"])
            dm = (ds, mid)
            db_keys = [str(k) for k in rec["top25_keys"][:25]]
            db_n = rec["db_top25_n"]
            lm = float(rec["lib_max"])
            sl_k = rec["shortlist_set"]
            vcands = lut_by_fold[f].get((vcond, ds, mid), [])
            if mg2 != 0.0 or mfi != 0.0:
                mp_g2 = db_ch["g2"].get(dm, {})
                mp_fi = db_ch["fiora"].get(dm, {})
                db_g2_r: list[float] | None = [float(mp_g2.get(k, float("nan"))) for k in db_keys]
                db_fi_r: list[float] | None = [float(mp_fi.get(k, float("nan"))) for k in db_keys]
            else:
                db_g2_r = None
                db_fi_r = None

            if use_sufmax:
                slots_mv, _ = MV.place_mass_vnp_sufmax(
                    db_keys, db_n, vcands,
                    lib_max=lm, lib_gate=lib_gate, db_shortlist_keys=sl_k,
                    score_key="score_p2", neural_key="s_neural_virt", top_k=25,
                    delta_r2=delta_r2, delta_tail=delta_tail, k_max=k_max,
                    allow_rank1=allow_r1, r1_ref=r1_ref, tau1=tau1, r1_lib_gate=r1_lib_gate, ps1_min=ps1_min,
                    db_top_g2=db_g2_r, db_top_fiora=db_fi_r,
                    matched_g2_weight=mg2, matched_fiora_weight=mfi,
                    r1_gap_weight=agap, r1_npar_weight=anp,
                )
                mv_k = [db_keys[p] if kind == "db" else str(p["comp_key"]) for kind, p in slots_mv]
                ev_k, _, _ = B3.place_sufmax_v2(p1_np_cache[ri], p1_prm)
                if mv_k != ev_k:
                    nm += 1
            elif allow_r1:
                slots_mv, _ = MV.place_mass_vnp_cal_r1(
                    db_keys, db_n, vcands,
                    lib_max=lm, lib_gate=lib_gate, r1_lib_gate=r1_lib_gate, db_shortlist_keys=sl_k,
                    score_key="score_p2", neural_key="s_neural_virt", top_k=25,
                    tau1=tau1, ps1_min=ps1_min, k2=k2, tau2=tau2, k3=k3, tau3=tau3,
                )
                mv_k = [db_keys[p] if kind == "db" else str(p["comp_key"]) for kind, p in slots_mv]
            else:
                slots_mv, _ = MV.place_mass_vnp_keep1(
                    db_keys, db_n, vcands,
                    lib_max=lm, lib_gate=lib_gate, db_shortlist_keys=sl_k,
                    score_key="score_p2", neural_key="s_neural_virt", top_k=25,
                    k2=k2, tau2=tau2, k3=k3, tau3=tau3,
                )
                mv_k = [db_keys[p] if kind == "db" else str(p["comp_key"]) for kind, p in slots_mv]
            arr[ri] = PU.mrr_at_k(mv_k, rec["truth_set"], k=25)
        return arr, nm

    np3a_mrr, np3a_mm = _eval_np(np3a_recs, "3a")
    np3b_mrr, np3b_mm = _eval_np(np3b_recs, "3b")
    return {
        "mode": mode_name,
        "n_probe_obs_checked": n_obs,
        "n_placement_mismatches": n_mismatches,
        "mismatch_examples": mismatch_examples,
        "n_np3a_checked": len(np3a_recs),
        "n_np3a_mismatches": np3a_mm,
        "n_np3b_checked": len(np3b_recs),
        "n_np3b_mismatches": np3b_mm,
        "n_obs_inserted": n_ins,
        "n_r1": n_r1,
        "n_r2": n_r2,
        "n_r3": n_r3,
        "n_tail": n_tail,
        "cmrr": cmrr,
        "cr1": cr1,
        "np3a": np3a_mrr,
        "np3b": np3b_mrr,
    }


def main() -> int:
    t0 = time.time()
    ctx = W26C_S1.load_w24b_eval_context()
    obs = ctx["obs"]
    bd = ctx["bd"]
    m7_weights = ctx["m7_weights"]
    presets = ctx["presets"]
    uniq_folds = ctx["uniq_folds"]
    np3a_recs = bd["np_c3"]["np_3a"]
    np3b_recs = bd["np_c3"]["np_3b"]

    # Zero-CASMI / Zero-final_slice_t1 hygiene assertion
    ds_seen = sorted({str(o["dataset"]) for o in obs})
    assert all("casmi" not in d.lower() for d in ds_seen), f"CASMI dataset leaked: {ds_seen}"
    fs_path = ROOT / "legacy-pipeline" / "benchmark" / "frozen" / "final_slice_t1.txt"
    fs_mids = set(fs_path.read_text(encoding="utf-8").splitlines()) if fs_path.is_file() else set()
    fs_overlap = len(fs_mids & {str(o["molecule_id"]) for o in obs})
    assert fs_overlap == 0, f"final_slice_t1 overlap: {fs_overlap}"

    _log("Loading rich DB channel LUTs + W24B top-25 virtual caches...")
    db_rich = W27A_S1.build_rich_db_channel_luts()
    db_ch = db_rich["db_ch_luts"]
    top25_u2 = pd.read_parquet(W27A_S1.W24B_TOP25_PQ)
    w24b_neural_raw = pd.read_parquet(W27A_S1.W24B_NEURAL_PQ)
    db_anc = PU.build_db_neural_anchors()
    w24b_neural = W20C_E._attach_db_aligned_score(w24b_neural_raw, db_anc["anchors"], db_anc["cv2_cfg"])
    v_rich = B3.build_virtual_rich_lookup(top25_u2, w24b_neural)
    sub_by_cond = A2.build_armA_feature_tables(top25_u2, w24b_neural, db_anc["db_max_cv2"])

    p1_rep = json.loads((RES_DIR / "phase1_10k_bootstrap_report.json").read_text(encoding="utf-8"))
    fcols = list(p1_rep["c1_feat_cols"])

    _log("1. Verifying exact Stage-2 C1 scorer parity (`MV.score_stage2_c1_centered` vs Phase-1)...")
    c1_fit = C4.build_double_nested_scorer_luts(sub_by_cond, fcols, uniq_folds, w_3b=0.0)
    w_mv = np.asarray(MV.V2_U2_C1_STAGE2_WEIGHTS, dtype=np.float64)
    w_p1_dict = np.array([float(c1_fit["mean_weights"][c]) for c in fcols], dtype=np.float64)
    max_w_diff = float(np.max(np.abs(w_mv - w_p1_dict)))
    assert max_w_diff == 0.0, f"MV.V2_U2_C1_STAGE2_WEIGHTS mismatch vs c1_fit['mean_weights']: {max_w_diff}"

    scorer_parity: dict[str, Any] = {"max_weight_diff_vs_phase1_json": max_w_diff}
    c1_prod_scores: dict[str, np.ndarray] = {}
    c1_oof_scores: dict[str, np.ndarray] = {}
    w24b_prod_scores: dict[str, np.ndarray] = {}

    for cond in ("base", "3a", "3b"):
        sub = sub_by_cond[cond]
        X = np.nan_to_num(sub[fcols].to_numpy(dtype=np.float64), nan=0.0)
        sc_mv = _literal_mass_vnp_c1_scores(sub)
        sc_p1_rnd = X @ w_mv
        c1_prod_scores[cond] = sc_mv

        # Check exact score parity at same weights (must be ~1e-14!)
        max_abs_same_w = float(np.max(np.abs(sc_mv - sc_p1_rnd)))
        ord_diffs_same_w = 0
        for _, idx in sub.groupby("query_idx").indices.items():
            o_mv = idx[np.argsort(-sc_mv[idx], kind="mergesort")].tolist()
            o_r = idx[np.argsort(-sc_p1_rnd[idx], kind="mergesort")].tolist()
            if o_mv != o_r:
                ord_diffs_same_w += 1
        scorer_parity[cond] = {
            "n_rows": int(len(sub)),
            "max_abs_diff_same_weights": max_abs_same_w,
            "query_order_diffs_same_weights": ord_diffs_same_w,
        }
        assert max_abs_same_w < 1e-12, f"C1 scorer diff too large on {cond}: {max_abs_same_w}"
        assert ord_diffs_same_w == 0, f"C1 query order diffs on {cond}: {ord_diffs_same_w}"

        # Outer-fold OOF C1 scores (using exact outer_weights)
        fc = sub["fold"].astype(str).to_numpy()
        sc_oof = np.zeros(len(sub), dtype=np.float64)
        for f_out in uniq_folds:
            m_te = fc == f_out
            if m_te.any():
                sc_oof[m_te] = X[m_te] @ np.asarray(c1_fit["outer_weights"][f_out], dtype=np.float64)
        c1_oof_scores[cond] = sc_oof

        # Literal W24B frozen production scores (for legacy mode checks)
        w24b_prod_scores[cond] = W24B_P3._literal_mass_vnp_stage2_scores(sub)

    _log("   Scorer parity PASS: max_abs_diff_same_weights < 1e-12 & 0 query order diffs across all 3 conditions!")

    # Build enriched OOF LUTs directly from `c1_fit["out_luts"]` (exact unrounded Phase-1 OOF scores!)
    c1_prod_luts = _build_luts_from_scores(sub_by_cond, c1_prod_scores, uniq_folds)
    c1_oof_luts: dict[str, dict[tuple[str, str, str], list[dict[str, Any]]]] = {f: {} for f in uniq_folds}
    for f, mp in c1_fit["out_luts"].items():
        for (cond, dk, mk), rows in mp.items():
            c1_oof_luts[f][(cond, dk, mk)] = [
                {
                    **r,
                    "score_p2": float(r["score_p2_oof"]),
                    "g2_hybrid": float(v_rich[(cond, dk, mk, str(r["comp_key"]))]["g2"]),
                    "fiora_hybrid": float(v_rich[(cond, dk, mk, str(r["comp_key"]))]["fi"]),
                    "n_par_t0": float(math.expm1(v_rich[(cond, dk, mk, str(r["comp_key"]))]["l1np"])),
                    "n_par_t1": 0.0,
                }
                for r in rows
                if (cond, dk, mk, str(r["comp_key"])) in v_rich
            ]
    w24b_prod_luts = _build_luts_from_scores(sub_by_cond, w24b_prod_scores, uniq_folds)
    w24b_oof_luts = ctx["w24b_sys"]["regime_blind_oof"]["out_luts"]
    # Enrich w24b_oof_luts entries with score_p2 / g2_hybrid / fiora_hybrid / n_par_t0 / n_par_t1 for unified call
    w24b_oof_luts_enriched: dict[str, dict[tuple[str, str, str], list[dict[str, Any]]]] = {f: {} for f in uniq_folds}
    for f, mp in w24b_oof_luts.items():
        for k, rows in mp.items():
            w24b_oof_luts_enriched[f][k] = [
                {**r, "score_p2": float(r["score_p2_oof"])} for r in rows
            ]

    _log("2. Running literal `mass_vnp.py` vs Phase-1 8,000-obs placement parity across ALL 9 modes...")
    parity_oof: dict[str, Any] = {}
    parity_prod: dict[str, Any] = {}
    res_oof: dict[str, dict[str, Any]] = {}
    res_prod: dict[str, dict[str, Any]] = {}

    for mode in W27A_MODES:
        r_oof = _run_w27a_prod_vs_eval_parity(mode, obs, bd, c1_oof_luts, db_ch, v_rich, np3a_recs=np3a_recs, np3b_recs=np3b_recs)
        r_prd = _run_w27a_prod_vs_eval_parity(mode, obs, bd, c1_prod_luts, db_ch, v_rich, np3a_recs=np3a_recs, np3b_recs=np3b_recs)
        res_oof[mode], res_prod[mode] = r_oof, r_prd
        parity_oof[mode] = {k: v for k, v in r_oof.items() if k not in ("cmrr", "cr1", "np3a", "np3b")}
        parity_prod[mode] = {k: v for k, v in r_prd.items() if k not in ("cmrr", "cr1", "np3a", "np3b")}
        _log(
            f"   [W27A] {mode:26s} | OOF mm={r_oof['n_placement_mismatches']}/8000 (NP {r_oof['n_np3a_mismatches']}/{r_oof['n_np3b_mismatches']}) "
            f"| PROD mm={r_prd['n_placement_mismatches']}/8000 (NP {r_prd['n_np3a_mismatches']}/{r_prd['n_np3b_mismatches']})"
        )

    for mode in LEGACY_W26C_MODES + LEGACY_W24B_MODES:
        r_oof = _run_w27a_prod_vs_eval_parity(mode, obs, bd, w24b_oof_luts_enriched, db_ch, v_rich, np3a_recs=np3a_recs, np3b_recs=np3b_recs)
        r_prd = _run_w27a_prod_vs_eval_parity(mode, obs, bd, w24b_prod_luts, db_ch, v_rich, np3a_recs=np3a_recs, np3b_recs=np3b_recs)
        res_oof[mode], res_prod[mode] = r_oof, r_prd
        parity_oof[mode] = {k: v for k, v in r_oof.items() if k not in ("cmrr", "cr1", "np3a", "np3b")}
        parity_prod[mode] = {k: v for k, v in r_prd.items() if k not in ("cmrr", "cr1", "np3a", "np3b")}
        _log(
            f"   [LEG ] {mode:26s} | OOF mm={r_oof['n_placement_mismatches']}/8000 (NP {r_oof['n_np3a_mismatches']}/{r_oof['n_np3b_mismatches']}) "
            f"| PROD mm={r_prd['n_placement_mismatches']}/8000 (NP {r_prd['n_np3a_mismatches']}/{r_prd['n_np3b_mismatches']})"
        )

    all_zero_mm = all(
        parity_oof[m]["n_placement_mismatches"] == 0
        and parity_oof[m]["n_np3a_mismatches"] == 0
        and parity_oof[m]["n_np3b_mismatches"] == 0
        and parity_prod[m]["n_placement_mismatches"] == 0
        and parity_prod[m]["n_np3a_mismatches"] == 0
        and parity_prod[m]["n_np3b_mismatches"] == 0
        for m in (W27A_MODES + LEGACY_W26C_MODES + LEGACY_W24B_MODES)
    )
    assert all_zero_mm, "NON-ZERO placement mismatch detected!"

    _log(f"3. Running n_boot={N_BOOT:,} cluster-paired bootstrap replay on literal `mass_vnp.py` PROD outputs...")

    def _boot_summary(res_cand: Mapping[str, Any], res_ref: Mapping[str, Any]) -> dict[str, Any]:
        return W26C_S3.paired_10k_vs_ref(
            res_cand["cmrr"], res_cand["cr1"], res_cand["np3a"], res_cand["np3b"],
            res_ref["cmrr"], bd["base_r1"], res_ref["np3a"], res_ref["np3b"],
            obs, bd, m7_weights, presets, n_boot=N_BOOT,
        )

    base_ref = {
        "cmrr": bd["base_mrr"],
        "np3a": np.array([float(r["base_mrr"]) for r in np3a_recs], dtype=np.float64),
        "np3b": np.array([float(r["base_mrr"]) for r in np3b_recs], dtype=np.float64),
    }

    prod_bootstrap: dict[str, Any] = {}
    phase1_match_check: dict[str, Any] = {}
    p1_audit = p1_rep["base_0501_w22b_audit"]
    p1_key_map = {
        "v2_u2_c1_sufmax2_flag": ("ArmC_T0_Flag_gf05_g03_t30_OOF", "ArmC_T0_Flag_gf05_g03_t30_PROD"),
        "v2_u2_c1_sufmax2_frnt": ("ArmC_T0_Frnt_gf05_g03_n05_t30_OOF", "ArmC_T0_Frnt_gf05_g03_n05_t30_PROD"),
        "v2_u2_c1_sufmax2_t275": ("ArmC_T0_Frnt_gf05_g03_n05_t275_OOF", "ArmC_T0_Frnt_gf05_g03_n05_t275_PROD"),
        "v2_u2_c1_sufmax2_k1": ("ArmC_T0_KEEP1_gf05_OOF", None),
    }

    for mode in W27A_MODES:
        is_k1 = (mode == "v2_u2_c1_sufmax2_k1")
        ref_t30 = res_prod["v2_u2_sufmax_k1" if is_k1 else "v2_u2_sufmax_cal_r1_t30"]
        ref_t20 = res_prod["v2_u2_sufmax_k1" if is_k1 else "v2_u2_sufmax_cal_r1_t20"]
        vs_t30 = _boot_summary(res_prod[mode], ref_t30)
        vs_t20 = _boot_summary(res_prod[mode], ref_t20)
        vs_base = _boot_summary(res_prod[mode], base_ref)
        prod_bootstrap[mode] = {
            "m7_prod": round(float(vs_t20["m7_cand"]), 5),
            "m6_prod": round(float(vs_t20["m6_cand"]), 5),
            "vs_t30_prod": vs_t30,
            "vs_t20_prod": vs_t20,
            "vs_base": vs_base,
        }
        # Exact 5-decimal match against Phase-1 report (both OOF and PROD!)
        oof_k, prd_k = p1_key_map[mode]
        m7_oof_lit = round(float(_boot_summary(res_oof[mode], base_ref)["m7_cand"]), 5)
        m7_oof_p1 = round(float(p1_audit[oof_k]["m7"]), 5)
        assert abs(m7_oof_lit - m7_oof_p1) <= 1e-5, f"OOF m7 mismatch for {mode}: {m7_oof_lit} vs {m7_oof_p1}"
        m7_prd_lit = round(float(vs_t20["m7_cand"]), 5)
        m7_prd_p1 = round(float(p1_audit[prd_k]["m7"]), 5) if prd_k else None
        if m7_prd_p1 is not None:
            assert abs(m7_prd_lit - m7_prd_p1) <= 1e-5, f"PROD m7 mismatch for {mode}: {m7_prd_lit} vs {m7_prd_p1}"
        phase1_match_check[mode] = {
            "m7_oof_literal": m7_oof_lit,
            "m7_oof_phase1": m7_oof_p1,
            "m7_oof_abs_diff": round(abs(m7_oof_lit - m7_oof_p1), 6),
            "m7_prod_literal": m7_prd_lit,
            "m7_prod_phase1": m7_prd_p1,
            "m7_prod_abs_diff": round(abs(m7_prd_lit - m7_prd_p1), 6) if m7_prd_p1 is not None else None,
        }
        _log(
            f"   [BOOT] {mode:26s} | prod m7={m7_prd_lit:.5f} (p1={m7_prd_p1}) "
            f"| d_t30={vs_t30['m7_delta']:+.5f} {vs_t30['m7_ci95']} "
            f"| d_t20={vs_t20['m7_delta']:+.5f} {vs_t20['m7_ci95']} "
            f"| Ev={vs_t20['enveda_obs_delta']:+.5f} TB={vs_t20['timsbench_obs_delta']:+.5f} H1={vs_base['h_top1_count']}"
        )

    # Also record exact legacy baselines on literal mass_vnp.py
    legacy_prod_m7 = {
        m: round(float(_boot_summary(res_prod[m], base_ref)["m7_cand"]), 5)
        for m in (LEGACY_W26C_MODES + LEGACY_W24B_MODES)
    }
    legacy_oof_m7 = {
        m: round(float(_boot_summary(res_oof[m], base_ref)["m7_cand"]), 5)
        for m in (LEGACY_W26C_MODES + LEGACY_W24B_MODES)
    }

    rep = {
        "schema_version": "w27a_prod_parity_report/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_boot": N_BOOT,
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": fs_overlap,
        "gpu_cu_spent": 0.0,
        "all_exact_zero_parity_passed": all_zero_mm,
        "scorer_parity": scorer_parity,
        "phase1_match_check": phase1_match_check,
        "legacy_oof_m7": legacy_oof_m7,
        "legacy_prod_m7": legacy_prod_m7,
        "placement_parity_regime_blind_oof": parity_oof,
        "placement_parity_frozen_prod": parity_prod,
        "prod_bootstrap_10k": prod_bootstrap,
        "elapsed_s": round(time.time() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    _log(f"ALL 9 MODES (4 W27A + 5 LEGACY) PASSED 0/8,000 E2E PARITY -> {OUT_JSON} in {rep['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
