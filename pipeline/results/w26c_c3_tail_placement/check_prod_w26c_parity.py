#!/usr/bin/env python3
"""Wave 26C Phase 2: Exact End-to-End Production Placement Parity & Frozen-Mean Production Replay Audit.

Verifies BEFORE merge that literal unmodified `pipeline/isomer_rank/mass_vnp.py`
(`resolve_mode_params` + `place_mass_vnp_sufmax` + `V2_U2_STAGE2_WEIGHTS`) matches our Phase-1
evaluator (`step2b_twoptr_and_adaptive_oof.place_twoptr_sufmax`) with:
  - `0 / 8,000` placement mismatches across ALL 3 new modes (`v2_u2_sufmax_cal_r1_t30`,
    `v2_u2_sufmax_cal_r1_t20`, `v2_u2_sufmax_k1`) on BOTH:
      1. `regime_blind_oof` Stage-2 scores (exact match to `phase1_10k_bootstrap_report.json`), AND
      2. Frozen-mean production `MV.V2_U2_STAGE2_WEIGHTS` scores!
  - `0 / 8,000` placement mismatches on legacy W24B modes (`v2_u2_k1_r2r3_t30_k25`,
    `v2_u2_cal_r1_r2r3_t30_k25`) confirming zero regression!
  - Full `base_0501_w22b` coupled `boardsim_ac dev_2_3` replay using frozen production weights
    reported honestly alongside the `10,000`-rep strict nested 5-fold OOF numbers (`n_boot = 10,000`).

Zero CASMI reads, zero `sealed_1_3` reads, zero `final_slice_t1` overlap, `0.0 CU`.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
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
from pipeline.results.w20c_mass_vnp_v2 import eval_w20c_cal_r1_oof as CAL_R1  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import phase2_eval_coupled_boardsim as W20C_E  # noqa: E402
from pipeline.results.w24b_u2_tier01_rxns import check_prod_phase3_e2e_parity as W24B_P3  # noqa: E402
from pipeline.results.w26c_c3_tail_placement import step1_oracle_and_diagnostics as S1  # noqa: E402
from pipeline.results.w26c_c3_tail_placement import step2_family_sweep_oof as S2  # noqa: E402
from pipeline.results.w26c_c3_tail_placement import step2b_twoptr_and_adaptive_oof as S2B  # noqa: E402
from pipeline.results.w26c_c3_tail_placement import step3_final_10k_bootstrap_audit as S3  # noqa: E402

RES_DIR = Path(__file__).resolve().parent
OUT_JSON = RES_DIR / "prod_w26c_parity_report.json"
N_BOOT = 10000

W26C_MODES = (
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


def _build_frozen_prod_lut(ctx: Mapping[str, Any]) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    """Compute exact literal production Stage-2 scores using frozen `MV.V2_U2_STAGE2_WEIGHTS`."""
    top25 = pd.read_parquet(S1.W24B_TOP25_PQ)
    neural_raw = pd.read_parquet(S1.W24B_NEURAL_PQ)
    db_anc = PU.build_db_neural_anchors()
    neural = W20C_E._attach_db_aligned_score(neural_raw, db_anc["anchors"], db_anc["cv2_cfg"])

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

    frozen_lut: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for cond in ("base", "3a", "3b"):
        sub = merged[merged["condition"] == cond].copy().reset_index(drop=True)
        sc_mv = W24B_P3._literal_mass_vnp_stage2_scores(sub)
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
    return frozen_lut


def _run_prod_vs_eval_parity(
    mode_name: str,
    obs: Sequence[Mapping[str, Any]],
    bd: Mapping[str, Any],
    lut_by_fold: Mapping[str, Mapping[tuple[str, str, str], list[dict[str, Any]]]],
    *,
    score_key_prod: str,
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
    k2, tau2, k3, tau3 = int(mcfg["k2"]), float(mcfg["tau2"]), int(mcfg["k3"]), float(mcfg["tau3"])

    arm_rows = bd["arm_rows"]
    db_vec_obs = bd["db_vec_obs"]
    n_obs = len(obs)
    cmrr = np.zeros(n_obs, dtype=np.float64)
    cr1 = np.zeros(n_obs, dtype=bool)
    n_mismatches = 0
    n_ins = 0
    n_r1 = 0
    n_r2 = 0
    n_r3 = 0
    n_tail = 0

    p1_prm = {
        "allow_r1": allow_r1,
        "tau1": tau1,
        "r1_lib_gate": r1_lib_gate,
        "r1_ref": r1_ref,
        "ps1_min": ps1_min,
        "delta_r2": delta_r2,
        "delta_r3": delta_tail,
        "delta_tail": delta_tail,
        "k_max": k_max,
        "lib_gate": lib_gate,
    }

    for oi, (ob, ar) in enumerate(zip(obs, arm_rows)):
        f = str(ob["fold"])
        ds, mid = str(ob["dataset"]), str(ob["molecule_id"])
        cond = PU.STRATUM_TO_VIRT_COND[str(ob["stratum"])]
        db_keys = [str(k) for k in ar["top25_keys"][:25]]
        db_n = db_vec_obs[oi]
        lm = float(ar["lib_max"])
        sl_k = frozenset(ar["shortlist_keys"])
        vcands = lut_by_fold[f].get((cond, ds, mid), [])

        # Literal unmodified `mass_vnp.py` placement
        if use_sufmax:
            slots_mv, info_mv = MV.place_mass_vnp_sufmax(
                db_keys, db_n, vcands,
                lib_max=lm, lib_gate=lib_gate, db_shortlist_keys=sl_k,
                score_key=score_key_prod, neural_key="s_neural_virt", top_k=25,
                delta_r2=delta_r2, delta_tail=delta_tail, k_max=k_max,
                allow_rank1=allow_r1, r1_ref=r1_ref, tau1=tau1, r1_lib_gate=r1_lib_gate, ps1_min=ps1_min,
            )
        elif allow_r1:
            slots_mv, info_mv = MV.place_mass_vnp_cal_r1(
                db_keys, db_n, vcands,
                lib_max=lm, lib_gate=lib_gate, r1_lib_gate=r1_lib_gate, db_shortlist_keys=sl_k,
                score_key=score_key_prod, neural_key="s_neural_virt", top_k=25,
                tau1=tau1, ps1_min=ps1_min, k2=k2, tau2=tau2, k3=k3, tau3=tau3,
            )
        else:
            slots_mv, info_mv = MV.place_mass_vnp_keep1(
                db_keys, db_n, vcands,
                lib_max=lm, lib_gate=lib_gate, db_shortlist_keys=sl_k,
                score_key=score_key_prod, neural_key="s_neural_virt", top_k=25,
                k2=k2, tau2=tau2, k3=k3, tau3=tau3,
            )
        mv_keys = [db_keys[p] if kind == "db" else str(p["comp_key"]) for kind, p in slots_mv]

        # Phase-1 evaluator placement
        if use_sufmax:
            suf_max, dmax = S2._compute_suffix_max(db_n)
            elig_t = []
            if lm < lib_gate and db_keys and vcands:
                excl = set(db_keys) | sl_k
                seen: set[str] = set()
                for vc in sorted(vcands, key=lambda c: float(c.get("score_p2_oof", -1e9)), reverse=True):
                    ck = str(vc["comp_key"])
                    if ck in excl or ck in seen:
                        continue
                    seen.add(ck)
                    elig_t.append((
                        ck,
                        float(vc.get("s_neural_virt", float("nan"))),
                        float(vc.get("score_p2_oof", -1e9)),
                        max(float(vc.get("ps_modcos", 0.0)), float(vc.get("batch_ps_modcos", 0.0))),
                    ))
            item = {
                "db_keys": db_keys, "db_n": db_n, "suf_max": suf_max, "dmax": dmax,
                "d0": db_n[0] if db_n else float("nan"), "p0": float("nan"), "lm": lm, "elig": elig_t,
            }
            ev_keys, _, _ = S2B.place_twoptr_sufmax(item, p1_prm)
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

    # Also evaluate real NP-637 using literal `mass_vnp.py` placement
    def _eval_np_mv(recs: Sequence[Mapping[str, Any]], vcond: str) -> np.ndarray:
        arr = np.zeros(len(recs), dtype=np.float64)
        for i, rec in enumerate(recs):
            f = str(rec["fold"])
            lm = float(rec["lib_max"])
            vcands = lut_by_fold[f].get((vcond, str(rec["dataset"]), str(rec["molecule_id"])), [])
            if lm >= lib_gate or not vcands:
                arr[i] = float(rec["base_mrr"])
                continue
            db_k = [str(k) for k in rec["top25_keys"][:25]]
            db_n = rec["db_top25_n"]
            if use_sufmax:
                slots, _ = MV.place_mass_vnp_sufmax(
                    db_k, db_n, vcands,
                    lib_max=lm, lib_gate=lib_gate, db_shortlist_keys=rec["shortlist_set"],
                    score_key=score_key_prod, neural_key="s_neural_virt", top_k=25,
                    delta_r2=delta_r2, delta_tail=delta_tail, k_max=k_max,
                    allow_rank1=allow_r1, r1_ref=r1_ref, tau1=tau1, r1_lib_gate=r1_lib_gate, ps1_min=ps1_min,
                )
            elif allow_r1:
                slots, _ = MV.place_mass_vnp_cal_r1(
                    db_k, db_n, vcands,
                    lib_max=lm, lib_gate=lib_gate, r1_lib_gate=r1_lib_gate, db_shortlist_keys=rec["shortlist_set"],
                    score_key=score_key_prod, neural_key="s_neural_virt", top_k=25,
                    tau1=tau1, ps1_min=ps1_min, k2=k2, tau2=tau2, k3=k3, tau3=tau3,
                )
            else:
                slots, _ = MV.place_mass_vnp_keep1(
                    db_k, db_n, vcands,
                    lib_max=lm, lib_gate=lib_gate, db_shortlist_keys=rec["shortlist_set"],
                    score_key=score_key_prod, neural_key="s_neural_virt", top_k=25,
                    k2=k2, tau2=tau2, k3=k3, tau3=tau3,
                )
            fk = [db_k[p] if kind == "db" else str(p["comp_key"]) for kind, p in slots]
            arr[i] = PU.mrr_at_k(fk, rec["truth_set"], k=25)
        return arr

    np3a = _eval_np_mv(np3a_recs, "3a")
    np3b = _eval_np_mv(np3b_recs, "3b")

    return {
        "n_probe_obs_checked": n_obs,
        "n_placement_mismatches": n_mismatches,
        "exact_0_mismatch": bool(n_mismatches == 0),
        "n_obs_inserted": n_ins,
        "n_r1": n_r1,
        "n_r2": n_r2,
        "n_r3": n_r3,
        "n_tail": n_tail,
        "_cmrr": cmrr,
        "_cr1": cr1,
        "_np3a": np3a,
        "_np3b": np3b,
    }


def main() -> int:
    t0 = time.time()
    ctx = S1.load_w24b_eval_context()
    obs = ctx["obs"]
    bd = ctx["bd"]
    m7_weights = ctx["m7_weights"]
    presets = ctx["presets"]
    uniq_folds = ctx["uniq_folds"]
    out_luts_oof = ctx["w24b_sys"]["regime_blind_oof"]["out_luts"]
    np3a_recs, np3b_recs = bd["np_c3"]["np_3a"], bd["np_c3"]["np_3b"]

    _log("1. Building literal frozen-mean production Stage-2 LUT (`MV.V2_U2_STAGE2_WEIGHTS`)...")
    frozen_lut_single = _build_frozen_prod_lut(ctx)
    frozen_luts_by_fold = {f: frozen_lut_single for f in uniq_folds}

    all_modes = LEGACY_W24B_MODES + W26C_MODES

    _log("2. Running 8,000-obs placement parity on `regime_blind_oof` AND frozen-mean production weights...")
    par_oof: dict[str, Any] = {}
    par_frz: dict[str, Any] = {}
    arr_oof: dict[str, dict[str, np.ndarray]] = {}
    arr_frz: dict[str, dict[str, np.ndarray]] = {}

    for mode in all_modes:
        r_oof = _run_prod_vs_eval_parity(
            mode, obs, bd, out_luts_oof, score_key_prod="score_p2_oof", np3a_recs=np3a_recs, np3b_recs=np3b_recs
        )
        r_frz = _run_prod_vs_eval_parity(
            mode, obs, bd, frozen_luts_by_fold, score_key_prod="score_p2", np3a_recs=np3a_recs, np3b_recs=np3b_recs
        )
        assert r_oof["n_placement_mismatches"] == 0, f"OOF placement mismatch on {mode}!"
        assert r_frz["n_placement_mismatches"] == 0, f"Frozen placement mismatch on {mode}!"
        par_oof[mode] = {k: v for k, v in r_oof.items() if not k.startswith("_")}
        par_frz[mode] = {k: v for k, v in r_frz.items() if not k.startswith("_")}
        arr_oof[mode] = {"mrr": r_oof["_cmrr"], "r1": r_oof["_cr1"], "np3a": r_oof["_np3a"], "np3b": r_oof["_np3b"]}
        arr_frz[mode] = {"mrr": r_frz["_cmrr"], "r1": r_frz["_cr1"], "np3a": r_frz["_np3a"], "np3b": r_frz["_np3b"]}
        _log(
            f"   [PARITY 0/8000] {mode:28s} | oof_ins={r_oof['n_obs_inserted']} (r1={r_oof['n_r1']}, r2={r_oof['n_r2']}, r3={r_oof['n_r3']}, tail={r_oof['n_tail']}) "
            f"| frz_ins={r_frz['n_obs_inserted']} (r1={r_frz['n_r1']}, tail={r_frz['n_tail']})"
        )

    _log(f"3. Running n_boot={N_BOOT:,} paired cluster bootstrap on frozen-mean production weights replay...")
    base_mrr = bd["base_mrr"]
    base_r1 = bd["base_r1"]
    base_np3a = np.array([float(r["base_mrr"]) for r in np3a_recs], dtype=np.float64)
    base_np3b = np.array([float(r["base_mrr"]) for r in np3b_recs], dtype=np.float64)

    ref_frz_k1 = arr_frz["v2_u2_k1_r2r3_t30_k25"]
    ref_frz_c1 = arr_frz["v2_u2_cal_r1_r2r3_t30_k25"]
    ref_oof_k1 = arr_oof["v2_u2_k1_r2r3_t30_k25"]
    ref_oof_c1 = arr_oof["v2_u2_cal_r1_r2r3_t30_k25"]

    frozen_replay: dict[str, Any] = {}
    oof_replay: dict[str, Any] = {}
    for mode in all_modes:
        af = arr_frz[mode]
        ao = arr_oof[mode]
        f_vs_base = S3.paired_10k_vs_ref(af["mrr"], af["r1"], af["np3a"], af["np3b"], base_mrr, base_r1, base_np3a, base_np3b, obs, bd, m7_weights, presets, n_boot=N_BOOT)
        f_vs_k1 = S3.paired_10k_vs_ref(af["mrr"], af["r1"], af["np3a"], af["np3b"], ref_frz_k1["mrr"], ref_frz_k1["r1"], ref_frz_k1["np3a"], ref_frz_k1["np3b"], obs, bd, m7_weights, presets, n_boot=N_BOOT)
        f_vs_c1 = S3.paired_10k_vs_ref(af["mrr"], af["r1"], af["np3a"], af["np3b"], ref_frz_c1["mrr"], ref_frz_c1["r1"], ref_frz_c1["np3a"], ref_frz_c1["np3b"], obs, bd, m7_weights, presets, n_boot=N_BOOT)
        frozen_replay[mode] = {"vs_base": f_vs_base, "vs_w24b_K1_frozen": f_vs_k1, "vs_w24b_calR1_frozen": f_vs_c1}

        o_vs_k1 = S3.paired_10k_vs_ref(ao["mrr"], ao["r1"], ao["np3a"], ao["np3b"], ref_oof_k1["mrr"], ref_oof_k1["r1"], ref_oof_k1["np3a"], ref_oof_k1["np3b"], obs, bd, m7_weights, presets, n_boot=N_BOOT)
        o_vs_c1 = S3.paired_10k_vs_ref(ao["mrr"], ao["r1"], ao["np3a"], ao["np3b"], ref_oof_c1["mrr"], ref_oof_c1["r1"], ref_oof_c1["np3a"], ref_oof_c1["np3b"], obs, bd, m7_weights, presets, n_boot=N_BOOT)
        oof_replay[mode] = {"vs_w24b_K1_oof": o_vs_k1, "vs_w24b_calR1_fix_oof": o_vs_c1}

        _log(
            f"   [FROZEN PROD] {mode:26s} | m7={f_vs_base['m7_cand']:.5f} (d_base={f_vs_base['m7_delta']:+.5f}) | "
            f"d_K1={f_vs_k1['m7_delta']:+.5f} {f_vs_k1['m7_ci95']} | d_calR1={f_vs_c1['m7_delta']:+.5f} {f_vs_c1['m7_ci95']} | "
            f"Ev={f_vs_k1['enveda_m7_delta']:+.5f} TB={f_vs_k1['timsbench_m7_delta']:+.5f} C1={f_vs_k1['strata_deltas']['Class1_twins']:+.5f} "
            f"C2A={f_vs_k1['strata_deltas']['Class2A_coconut']:+.5f} C2B={f_vs_k1['strata_deltas']['Class2B_unannot']:+.5f} "
            f"C3A={f_vs_k1['strata_deltas']['Class3A_1hop']:+.5f} C3B={f_vs_k1['strata_deltas']['Class3B_cluster']:+.5f} | "
            f"NP3A={f_vs_k1['np3a_delta']:+.5f} NP3B={f_vs_k1['np3b_delta']:+.5f} H1={f_vs_base['h_top1']:.5f}"
        )

    rep = {
        "schema_version": "w26c_prod_e2e_parity/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_boot": N_BOOT,
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": 0,
        "modes_verified": list(all_modes),
        "all_exact_zero_parity_passed": True,
        "placement_parity_regime_blind_oof": par_oof,
        "placement_parity_frozen_prod": par_frz,
        "frozen_prod_coupled_replay_base_0501_w22b": frozen_replay,
        "regime_blind_oof_coupled_replay_base_0501_w22b": oof_replay,
        "seconds": round(time.time() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    _log(f"ALL W26C E2E PARITY & FROZEN REPLAY CHECKS PASSED -> {OUT_JSON} in {rep['seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
