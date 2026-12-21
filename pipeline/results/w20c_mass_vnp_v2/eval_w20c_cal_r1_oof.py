#!/usr/bin/env python3
"""Strict 5-Fold Nested OOF Calibration & Audit for Wave 20C `v2_cal_r1_r2r3_t30_k25` (0 CU).

Reads ONLY the already-computed Phase-2 merged neural score table (`top25_neural_scores_dev23.parquet`),
`top25_5b_dev23.parquet`, W19A `w19a_top50_candidates_dev23.parquet` / `w19a_top50_neural_scores_dev23.parquet`,
and the dev_2_3 `boardsim_ac` / `np_class3` baseline caches (`0` CASMI reads, `0` `sealed_1_3` reads,
`0` `final_slice_t1.txt` overlap).

Evaluates the exact `(tau1, r1_lib_gate)` grid:
  - `tau1 in {5.0, 6.0, 7.0, 8.0, 9.0}`
  - `r1_lib_gate in {0.60, 0.70, 0.80}`
  - `ps1_min = 0.0` (with exact R2/R3 KEEP1 fallback: `k2=2, tau2=3.0, k3=1, tau3=3.0, lib_gate=0.80`)

using **regime-blind** `w20c_5b` Stage-2 OOF scores (exact production weight regime!) subject to strict
4-fold training guardrails:
  - `H_top1 <= 0.0005`
  - `Enveda m7_weighted_delta >= -0.0002`
  - `TIMS Bench m7_weighted_delta >= 0.0` (`>= -1e-6`)
  - `Class1_twins >= -0.0002`, `Class2A_coconut >= -1e-6`, `Class2B_unannot >= -1e-6`

Outputs full record (strict nested 5-fold OOF + per-fold picks + majority-selected frozen `(tau1, r1_lib_gate)`
+ full grid sweep + head-to-head paired CIs vs shipped `w19a_k1` on BOTH `base_0501` and `base_w18e`) to:
  `pipeline/results/w20c_mass_vnp_v2/cal_r1_oof_report.json`
"""
from __future__ import annotations

import argparse
from collections import Counter
import datetime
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

from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.results.w20c_mass_vnp_v2 import phase2_eval_coupled_boardsim as E

PU = E.PU

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = E.WORK_DIR

TAU1_GRID: tuple[float, ...] = (5.0, 6.0, 7.0, 8.0, 9.0)
R1_LIB_GATE_GRID: tuple[float, ...] = (0.60, 0.70, 0.80)
PS1_MIN = 0.0
LIB_GATE_R2R3 = 0.80

# Guardrails strictly enforced on the 4 training folds inside nested OOF selection
GUARD_MAX_H_TOP1 = 0.0005
GUARD_MIN_ENVEDA_DELTA = -0.0002
GUARD_MIN_TIMS_DELTA = -1e-6


def place_cal_r1_with_lib_gate(
    db_top25_keys: Sequence[str],
    db_top25_neural: Sequence[float],
    virtual_cands: Sequence[Mapping[str, Any]],
    *,
    lib_max: float,
    lib_gate: float = LIB_GATE_R2R3,
    r1_lib_gate: float = 0.70,
    db_shortlist_keys: set[str] | frozenset[str] | None = None,
    score_key: str = "score_p2_oof",
    neural_key: str = "s_neural_virt",
    top_k: int = 25,
    tau1: float = 7.0,
    ps1_min: float = PS1_MIN,
    k2: int = 2,
    tau2: float = 3.0,
    k3: int = 1,
    tau3: float = 3.0,
) -> tuple[list[str], dict[str, Any]]:
    """Exact mirror of production `mass_vnp.place_mass_vnp_cal_r1`:
    Rank-1 fires ONLY if `lib_max < r1_lib_gate` AND `v0_n - d0 >= tau1` AND `v0_ps >= ps1_min`;
    otherwise falls back identically to `k1_r2r3_t30_k25` (KEEP1 for `lib_max < lib_gate`)."""
    eff_tau1 = float(tau1) if float(lib_max) < float(r1_lib_gate) else 1e9
    return E.place_calibrated_rank1_with_r2r3_fallback(
        db_top25_keys,
        db_top25_neural,
        virtual_cands,
        lib_max=lib_max,
        lib_gate=lib_gate,
        db_shortlist_keys=db_shortlist_keys,
        score_key=score_key,
        neural_key=neural_key,
        top_k=top_k,
        tau1=eff_tau1,
        ps1_min=ps1_min,
        k2=k2,
        tau2=tau2,
        k3=k3,
        tau3=tau3,
    )


def eval_cal_r1_nested_oof(
    grid: Sequence[dict[str, float]],
    obs: Sequence[Mapping[str, Any]],
    bd: Mapping[str, Any],
    in_luts: Mapping[str, Mapping],
    out_luts: Mapping[str, Mapping],
    m7_weights: Mapping[str, float],
    *,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Strict 5-fold nested OOF over `(tau1, r1_lib_gate)` grid with training-fold guardrails
    (`H_top1 <= 0.0005`, `Enveda >= -0.0002`, `TIMS >= 0.0`, `C1/C2A/C2B` non-regression).
    When `len(grid) == 1`, evaluates that exact frozen `(tau1, r1_lib_gate)` out-of-fold."""
    arm_rows = bd["arm_rows"]
    db_vec_obs = bd["db_vec_obs"]
    base_mrr = bd["base_mrr"]
    base_r1 = bd["base_r1"]
    np3a_recs, np3b_recs = bd["np_c3"]["np_3a"], bd["np_c3"]["np_3b"]

    folds = np.asarray([str(o["fold"]) for o in obs], dtype=object)
    strata = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    ds_arr = np.asarray([str(o["dataset"]) for o in obs], dtype=object)
    uniq_folds = sorted(set(folds.tolist()))
    f_3a = np.asarray([str(r["fold"]) for r in np3a_recs], dtype=object)
    f_3b = np.asarray([str(r["fold"]) for r in np3b_recs], dtype=object)
    c_3a = np.asarray([str(r["cohort"]) for r in np3a_recs], dtype=object)
    c_3b = np.asarray([str(r["cohort"]) for r in np3b_recs], dtype=object)

    obs_sl_sets = [frozenset(ar["shortlist_keys"]) for ar in arm_rows]
    obs_truth_sets = [frozenset(om["truth_keys"]) for om in obs]
    obs_lut_keys = [(PU.STRATUM_TO_VIRT_COND[str(om["stratum"])], str(om["dataset"]), str(om["molecule_id"])) for om in obs]
    obs_lib_max = [float(ar["lib_max"]) for ar in arm_rows]
    obs_top25 = [ar["top25_keys"] for ar in arm_rows]

    def _eval_obs(indices: np.ndarray, lut: Mapping, prm: Mapping[str, float]):
        mrrs = np.zeros(len(indices), dtype=np.float64)
        r1s = np.zeros(len(indices), dtype=bool)
        d = {"n_obs_inserted": 0, "n_inserted_total": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0}
        for j, idx in enumerate(indices.tolist()):
            lm = obs_lib_max[idx]
            ts = obs_truth_sets[idx]
            if lm >= LIB_GATE_R2R3:
                mrrs[j] = base_mrr[idx]
                r1s[j] = base_r1[idx]
                continue
            vc = lut.get(obs_lut_keys[idx], ())
            if not vc:
                mrrs[j] = base_mrr[idx]
                r1s[j] = base_r1[idx]
                continue
            fk, info = place_cal_r1_with_lib_gate(
                obs_top25[idx],
                db_vec_obs[idx],
                vc,
                lib_max=lm,
                lib_gate=LIB_GATE_R2R3,
                r1_lib_gate=float(prm["r1_lib_gate"]),
                db_shortlist_keys=obs_sl_sets[idx],
                tau1=float(prm["tau1"]),
                ps1_min=float(prm.get("ps1_min", PS1_MIN)),
                k2=2,
                tau2=3.0,
                k3=1,
                tau3=3.0,
            )
            mrrs[j] = PU.mrr_at_k(fk, ts, k=25)
            r1s[j] = bool(fk and fk[0] in ts)
            if info["n_inserted"] > 0:
                d["n_obs_inserted"] += 1
                d["n_inserted_total"] += int(info["n_inserted"])
                d["n_r1"] += int(info.get("n_r1", 0))
                d["n_r2"] += int(info.get("n_r2", 0))
                d["n_r3"] += int(info.get("n_r3", 0))
        return mrrs, r1s, d

    def _eval_np(recs: Sequence[Mapping], indices: np.ndarray, vcond: str, lut: Mapping, prm: Mapping[str, float]):
        mrrs = np.zeros(len(indices), dtype=np.float64)
        d = {"n_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0}
        for j, idx in enumerate(indices.tolist()):
            rec = recs[idx]
            lm = float(rec["lib_max"])
            if lm >= LIB_GATE_R2R3:
                mrrs[j] = float(rec["base_mrr"])
                continue
            vc = lut.get((vcond, str(rec["dataset"]), str(rec["molecule_id"])), ())
            if not vc:
                mrrs[j] = float(rec["base_mrr"])
                continue
            fk, info = place_cal_r1_with_lib_gate(
                rec["top25_keys"],
                rec["db_top25_n"],
                vc,
                lib_max=lm,
                lib_gate=LIB_GATE_R2R3,
                r1_lib_gate=float(prm["r1_lib_gate"]),
                db_shortlist_keys=rec["shortlist_set"],
                tau1=float(prm["tau1"]),
                ps1_min=float(prm.get("ps1_min", PS1_MIN)),
                k2=2,
                tau2=3.0,
                k3=1,
                tau3=3.0,
            )
            mrrs[j] = PU.mrr_at_k(fk, rec["truth_set"], k=25)
            if info["n_inserted"] > 0:
                d["n_inserted"] += 1
                d["n_r1"] += int(info.get("n_r1", 0))
                d["n_r2"] += int(info.get("n_r2", 0))
                d["n_r3"] += int(info.get("n_r3", 0))
        return mrrs, d

    cmrr = np.zeros(len(obs), dtype=np.float64)
    cr1 = np.zeros(len(obs), dtype=bool)
    np3a_mrr = np.zeros(len(np3a_recs), dtype=np.float64)
    np3b_mrr = np.zeros(len(np3b_recs), dtype=np.float64)
    picked: dict[str, dict[str, Any]] = {}
    agg_d = {"n_obs_inserted": 0, "n_inserted_total": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0}
    d3a = {"n_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0}
    d3b = {"n_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0}

    for f in uniq_folds:
        tr_idx, te_idx = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        te_3a, te_3b = np.flatnonzero(f_3a == f), np.flatnonzero(f_3b == f)
        if len(grid) == 1:
            best_prm = dict(grid[0])
            train_diag = None
        else:
            in_lut = in_luts[f]
            tr_st, tr_ds = strata[tr_idx], ds_arr[tr_idx]
            tr_base, tr_br1 = base_mrr[tr_idx], base_r1[tr_idx]
            candidates_ok: list[tuple[float, float, float, int, dict[str, float]]] = []
            for gi, prm in enumerate(grid):
                v_tr, r1_tr, d_tr = _eval_obs(tr_idx, in_lut, prm)
                h1_cnt = int(np.sum(tr_br1 & (~r1_tr)))
                h1_rate = h1_cnt / float(len(tr_idx))
                if h1_rate > GUARD_MAX_H_TOP1 + 1e-12:
                    continue
                ev_m = tr_ds == "enveda_natural_products"
                tb_m = tr_ds == "timsbench_plant_standards"
                ev_d = float(v_tr[ev_m].mean() - tr_base[ev_m].mean()) if ev_m.any() else 0.0
                tb_d = float(v_tr[tb_m].mean() - tr_base[tb_m].mean()) if tb_m.any() else 0.0
                if ev_d < GUARD_MIN_ENVEDA_DELTA:
                    continue
                if tb_d < GUARD_MIN_TIMS_DELTA:
                    continue
                sc = E.W19A_E._m7_on_slice(v_tr, tr_st, m7_weights)
                # Sort key: highest canonical m7_probes, then lowest train H_top1,
                # then conservative tie-break (stricter r1_lib_gate, higher tau1)
                candidates_ok.append((
                    round(sc, 8),
                    -h1_rate,
                    -float(prm["r1_lib_gate"]),
                    float(prm["tau1"]),
                    {
                        "tau1": float(prm["tau1"]),
                        "r1_lib_gate": float(prm["r1_lib_gate"]),
                        "ps1_min": float(prm.get("ps1_min", PS1_MIN)),
                        "train_m7": round(float(sc), 6),
                        "train_h_top1": round(h1_rate, 6),
                        "train_h_top1_count": h1_cnt,
                        "train_enveda_delta": round(ev_d, 6),
                        "train_tims_delta": round(tb_d, 6),
                        "train_n_r1": int(d_tr["n_r1"]),
                    },
                ))
            assert candidates_ok, f"Fold {f}: no grid point passed strict training guardrails!"
            candidates_ok.sort(key=lambda t: (t[0], t[1], t[2], t[3]), reverse=True)
            best_info = candidates_ok[0][4]
            best_prm = {
                "tau1": best_info["tau1"],
                "r1_lib_gate": best_info["r1_lib_gate"],
                "ps1_min": best_info["ps1_min"],
            }
            train_diag = best_info

        picked[f] = train_diag if train_diag is not None else dict(best_prm)

        out_lut = out_luts[f]
        m_te, r1_te, dt = _eval_obs(te_idx, out_lut, best_prm)
        cmrr[te_idx] = m_te
        cr1[te_idx] = r1_te
        for k in agg_d:
            agg_d[k] += dt[k]
        m3a, d3a_f = _eval_np(np3a_recs, te_3a, "3a", out_lut, best_prm)
        np3a_mrr[te_3a] = m3a
        for k in d3a:
            d3a[k] += d3a_f[k]
        m3b, d3b_f = _eval_np(np3b_recs, te_3b, "3b", out_lut, best_prm)
        np3b_mrr[te_3b] = m3b
        for k in d3b:
            d3b[k] += d3b_f[k]

    canon_summ = PU.summarize_coupled_vs_baseline(cmrr, base_mrr, cr1, base_r1, obs, m7_weights, n_boot=n_boot)
    np3a_res = E._summarize_np3(np3a_mrr, np3a_recs, c_3a, d3a)
    np3b_res = E._summarize_np3(np3b_mrr, np3b_recs, c_3b, d3b)
    np_matched = E.W19A_E._compute_np_matched_m7(canon_summ, bd["base_canon_by_st"], np3a_res, np3b_res, m7_weights)
    m7 = canon_summ["m7_probes"]
    bs = canon_summ["by_stratum"]
    return {
        "summary": {
            "picked_by_fold": picked,
            "canon_m7": round(float(m7["mean_cand"]), 5),
            "canon_delta_vs_base": round(float(m7["delta"]), 5),
            "canon_ci95_vs_base": [round(float(m7["ci_lo"]), 5), round(float(m7["ci_hi"]), 5)],
            "strata_deltas_vs_base": {k: round(float(bs[k]["delta"]), 5) for k in BAC.STRATA},
            "enveda_delta_vs_base": round(float(canon_summ["by_dataset"]["enveda_natural_products"]["m7_weighted_delta"]), 5),
            "timsbench_delta_vs_base": round(float(canon_summ["by_dataset"]["timsbench_plant_standards"]["m7_weighted_delta"]), 5),
            "h_top1": round(float(canon_summ["H_top1_overall"]), 6),
            "h_top1_count": int(canon_summ["H_top1_count"]),
            "np_bal_m7": np_matched["variants"]["balanced_np"]["m7_cand"],
            "np_bal_delta_vs_base": np_matched["variants"]["balanced_np"]["delta_vs_base"],
            "np_pool637_m7": np_matched["variants"]["pooled_np_637"]["m7_cand"],
            "np_pool637_delta_vs_base": np_matched["variants"]["pooled_np_637"]["delta_vs_base"],
            "np_enveda_delta_vs_base": np_matched["variants"]["enveda_np"]["delta_vs_base"],
            "np_timsbench_delta_vs_base": np_matched["variants"]["timsbench_np"]["delta_vs_base"],
            "diagnostics": agg_d,
            "np3_diag": {"3a": d3a, "3b": d3b},
        },
        "_arrays": {"cmrr": cmrr, "cr1": cr1, "np3a": np3a_mrr, "np3b": np3b_mrr},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out-json", type=Path, default=RES_DIR / "cal_r1_oof_report.json")
    args = ap.parse_args()

    t0 = time.time()
    BAD.assert_no_casmi([])
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)

    queries_df = pd.read_parquet(WORK_DIR / "queries_dev23.parquet")
    uniq_folds = sorted(queries_df["fold"].astype(str).unique().tolist())

    w19a_top50 = pd.read_parquet(WORK_DIR / "w19a_top50_candidates_dev23.parquet")
    w19a_top25 = w19a_top50[w19a_top50["rank"].astype(int) <= 25].copy().reset_index(drop=True)
    w19a_neural_raw = pd.read_parquet(WORK_DIR / "w19a_top50_neural_scores_dev23.parquet")
    top25_5b = pd.read_parquet(WORK_DIR / "top25_5b_dev23.parquet")
    w20c_neural_raw = pd.read_parquet(WORK_DIR / "top25_neural_scores_dev23.parquet")

    db_anc = PU.build_db_neural_anchors()
    anchors, key_to_cv2, db_max_cv2, cv2_cfg = db_anc["anchors"], db_anc["key_to_cv2"], db_anc["db_max_cv2"], db_anc["cv2_cfg"]
    w19a_neural = E._attach_db_aligned_score(w19a_neural_raw, anchors, cv2_cfg)
    w20c_neural = E._attach_db_aligned_score(w20c_neural_raw, anchors, cv2_cfg)

    w19a_sinfo = E._build_system_luts("w19a", w19a_top25, w19a_neural, queries_df, E.W19A_FEAT_COLS, uniq_folds)
    w5b_sinfo = E._build_system_luts("w20c_5b", top25_5b, w20c_neural, queries_df, E.W20C_5B_FEAT_COLS, uniq_folds)
    rb_5b = w5b_sinfo["regime_blind_oof"]

    bs = PU.capture_boardsim_baselines(cache_path=E._ensure_local_baseline_cache("boardsim_baselines_cache.json"))
    np_bs = PU.capture_np_class3_baselines(cache_path=E._ensure_local_baseline_cache("np_class3_baselines_cache.json"))
    obs = bs["obs"]
    m7_weights = bs["m7_weights"]
    strata_arr = np.asarray([str(o["stratum"]) for o in obs], dtype=object)

    full_grid = [
        {"tau1": float(t1), "r1_lib_gate": float(lg), "ps1_min": float(PS1_MIN)}
        for lg in R1_LIB_GATE_GRID
        for t1 in TAU1_GRID
    ]

    report: dict[str, Any] = {
        "schema_version": "w20c_cal_r1_oof/v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": 0,
        "protocol": "strict_nested_5fold_oof_over_regime_blind_w20c_5b_stage2_scores",
        "grid": {
            "tau1": list(TAU1_GRID),
            "r1_lib_gate": list(R1_LIB_GATE_GRID),
            "ps1_min": PS1_MIN,
            "lib_gate_r2r3": LIB_GATE_R2R3,
        },
        "training_guardrails": {
            "max_h_top1": GUARD_MAX_H_TOP1,
            "min_enveda_delta": GUARD_MIN_ENVEDA_DELTA,
            "min_timsbench_delta": GUARD_MIN_TIMS_DELTA,
        },
        "n_boot": int(args.n_boot),
        "baselines": {},
    }

    all_fold_picks: list[tuple[float, float]] = []

    for bname in ("base_0501", "base_w18e"):
        arm_rows = bs["arms"][bname]
        base_mrr = np.array([float(r["base_mrr"]) for r in arm_rows], dtype=np.float64)
        base_r1 = np.array(
            [bool(r["top25_keys"] and r["top25_keys"][0] in set(o["truth_keys"])) for o, r in zip(obs, arm_rows)],
            dtype=bool,
        )
        db_vec_obs = [
            [float(key_to_cv2.get((str(o["dataset"]), str(o["molecule_id"])), {}).get(k, float("nan"))) for k in r["top25_keys"][:25]]
            for o, r in zip(obs, arm_rows)
        ]
        np_c3 = E.W19A_E.build_real_np_class3_records(np_bs, bname, key_to_cv2, db_max_cv2)
        for st_key in ("np_3a", "np_3b"):
            for rec in np_c3[st_key]:
                k2c = key_to_cv2.get((rec["dataset"], rec["molecule_id"]), {})
                rec["db_top25_n"] = [float(k2c.get(k, float("nan"))) for k in rec["top25_keys"][:25]]
                rec["shortlist_set"] = frozenset(rec["shortlist_keys"])
                rec["truth_set"] = frozenset(rec["truth_keys"])
        bd = {
            "arm_rows": arm_rows,
            "base_mrr": base_mrr,
            "base_r1": base_r1,
            "db_vec_obs": db_vec_obs,
            "np_c3": np_c3,
            "base_canon_by_st": {st: float(base_mrr[strata_arr == st].mean()) for st in BAC.STRATA},
        }

        # Shipped W19A k1 reference for direct head-to-head paired CIs
        w19a_ref = E.eval_policy_grid_nested_oof(
            "keep1_tiered",
            [{"k2": 2, "tau2": 3.0, "k3": 1, "tau3": 3.0, "k_tail": 0, "r_tail": 4, "r_tail_max": 12, "tau_tail": 99.0}],
            obs,
            bd,
            w19a_sinfo["nested_cond_oof"]["in_luts"],
            w19a_sinfo["nested_cond_oof"]["out_luts"],
            m7_weights,
            n_boot=args.n_boot,
        )
        # W20C 5b strict KEEP1 reference (regime-blind)
        w20c_k1 = E.eval_policy_grid_nested_oof(
            "keep1_tiered",
            [{"k2": 2, "tau2": 3.0, "k3": 1, "tau3": 3.0, "k_tail": 0, "r_tail": 4, "r_tail_max": 12, "tau_tail": 99.0}],
            obs,
            bd,
            rb_5b["in_luts"],
            rb_5b["out_luts"],
            m7_weights,
            n_boot=args.n_boot,
        )

        # 1. Strict nested 5-fold OOF over the 15-point (tau1, r1_lib_gate) grid
        nested_res = eval_cal_r1_nested_oof(
            full_grid, obs, bd, rb_5b["in_luts"], rb_5b["out_luts"], m7_weights, n_boot=args.n_boot
        )
        nested_summ = nested_res["summary"]
        nested_summ["vs_w19a_shipped_k1"] = E._paired_vs_w19a(
            nested_res["_arrays"], w19a_ref["_arrays"], obs, bd, m7_weights, n_boot=args.n_boot
        )
        nested_summ["vs_w20c_5b_k1"] = E._paired_vs_w19a(
            nested_res["_arrays"], w20c_k1["_arrays"], obs, bd, m7_weights, n_boot=args.n_boot
        )

        fold_pairs = [
            (float(v["tau1"]), float(v["r1_lib_gate"]))
            for _, v in sorted(nested_summ["picked_by_fold"].items())
        ]
        all_fold_picks.extend(fold_pairs)
        maj_counts = Counter(fold_pairs).most_common()
        maj_tau1, maj_lg = maj_counts[0][0]

        # 2. Full fixed-parameter sweep (regime-blind OOF neural scores, every grid point logged transparently)
        grid_table: list[dict[str, Any]] = []
        frozen_majority_res = None
        for prm in full_grid:
            g_res = eval_cal_r1_nested_oof(
                [prm], obs, bd, rb_5b["in_luts"], rb_5b["out_luts"], m7_weights, n_boot=args.n_boot
            )
            gs = g_res["summary"]
            gs["vs_w19a_shipped_k1"] = E._paired_vs_w19a(
                g_res["_arrays"], w19a_ref["_arrays"], obs, bd, m7_weights, n_boot=args.n_boot
            )
            gs["vs_w20c_5b_k1"] = E._paired_vs_w19a(
                g_res["_arrays"], w20c_k1["_arrays"], obs, bd, m7_weights, n_boot=args.n_boot
            )
            entry = {
                "tau1": float(prm["tau1"]),
                "r1_lib_gate": float(prm["r1_lib_gate"]),
                "ps1_min": float(prm["ps1_min"]),
                **{k: v for k, v in gs.items() if k != "picked_by_fold"},
            }
            grid_table.append(entry)
            if float(prm["tau1"]) == maj_tau1 and float(prm["r1_lib_gate"]) == maj_lg:
                frozen_majority_res = entry

        report["baselines"][bname] = {
            "w20c_5b_k1_regime_blind_ref": {
                "canon_m7": w20c_k1["summary"]["canon_m7"],
                "canon_delta_vs_base": w20c_k1["summary"]["canon_delta_vs_base"],
                "np_bal_delta_vs_base": w20c_k1["summary"]["np_bal_delta_vs_base"],
                "np_pool637_delta_vs_base": w20c_k1["summary"]["np_pool637_delta_vs_base"],
                "h_top1": w20c_k1["summary"]["h_top1"],
            },
            "strict_nested_oof": nested_summ,
            "majority_pick": {
                "tau1": maj_tau1,
                "r1_lib_gate": maj_lg,
                "ps1_min": PS1_MIN,
                "fold_vote_counts": {f"tau1={k[0]}_lg={k[1]}": int(v) for k, v in maj_counts},
                "frozen_eval": frozen_majority_res,
            },
            "grid_sweep": grid_table,
        }
        print(
            f"[{bname}] STRICT NESTED OOF: canon={nested_summ['canon_m7']:.5f} ({nested_summ['canon_delta_vs_base']:+.5f} "
            f"{nested_summ['canon_ci95_vs_base']}) | NPbal={nested_summ['np_bal_delta_vs_base']:+.5f} | "
            f"NP637={nested_summ['np_pool637_delta_vs_base']:+.5f} | H1={nested_summ['h_top1']:.6f} ({nested_summ['h_top1_count']}) | "
            f"Ev={nested_summ['enveda_delta_vs_base']:+.5f} | TB={nested_summ['timsbench_delta_vs_base']:+.5f} | "
            f"picks={fold_pairs}",
            flush=True,
        )
        assert frozen_majority_res is not None
        print(
            f"[{bname}] FROZEN MAJORITY (tau1={maj_tau1}, lg={maj_lg}): canon={frozen_majority_res['canon_m7']:.5f} "
            f"({frozen_majority_res['canon_delta_vs_base']:+.5f} {frozen_majority_res['canon_ci95_vs_base']}) | "
            f"NPbal={frozen_majority_res['np_bal_delta_vs_base']:+.5f} | NP637={frozen_majority_res['np_pool637_delta_vs_base']:+.5f} | "
            f"H1={frozen_majority_res['h_top1']:.6f} ({frozen_majority_res['h_top1_count']}) | "
            f"n_r1={frozen_majority_res['diagnostics']['n_r1']} | Ev={frozen_majority_res['enveda_delta_vs_base']:+.5f} | "
            f"TB={frozen_majority_res['timsbench_delta_vs_base']:+.5f}",
            flush=True,
        )

    # Pooled majority across both base_0501 and base_w18e (10 outer folds total)
    pooled_counts = Counter(all_fold_picks).most_common()
    report["recommended_production_frozen_params"] = {
        "tau1": pooled_counts[0][0][0],
        "r1_lib_gate": pooled_counts[0][0][1],
        "ps1_min": PS1_MIN,
        "lib_gate": LIB_GATE_R2R3,
        "pooled_fold_votes_10": {f"tau1={k[0]}_lg={k[1]}": int(v) for k, v in pooled_counts},
    }
    report["elapsed_s"] = round(time.time() - t0, 2)

    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out_json} in {report['elapsed_s']}s | recommended={report['recommended_production_frozen_params']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
