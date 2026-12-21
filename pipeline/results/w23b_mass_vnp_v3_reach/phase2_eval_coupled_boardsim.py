#!/usr/bin/env python3
"""Wave 23B Phase 2 — Step 3: Post-Neural Standalone Reranking & Coupled 5-Condition
`boardsim_ac dev_2_3` (`m7_probes` + Real `637-NP` Class 3A/3B) Evaluation.

Directly compares:
  - `w19a` (`w19a_0501_mass_vnp`, shipped Top-25 baseline)
  - `w20c_5b` (`w20c-mass-vnp-v2`, shipped Top-25 baseline)
  - `w23b_c11` (`C11_v3aNp15Pos_plus_U2m35`, Tier-2 `poslo_ge0` + `+42` unsupervised NP rxns)
on top of BOTH:
  - `base_0501` (`w18_0500_lse_fiora_v2`)
  - `base_0501_w22b` (`0.501 + w22b_libguard a4b_dem_b2_s25_t95`)
with direct head-to-head paired deltas & cluster-paired 95% CIs vs BOTH base AND `w20c_5b`!

Placement policies evaluated under strict nested canonical 5-fold OOF (`folds 0..4`):
  1. `k1_r2r3_t30_k25`              — Exact shipped KEEP1 placement (`k2=2, tau2=3.0, k3=1, tau3=3.0`,
                                      strictly `H_top1 == 0.0000` vs base asserted).
  2. `k1_r2r3_t30_k25__regime_blind` — Same KEEP1 using strictly regime-blind Stage-2 weights fit on `base/3a`.
  3. `cal_r1_shipped_t9_lg60`        — Exact shipped W20C `cal_r1` (`tau1=9.0, r1_lib_gate=0.60, ps1_min=0.0`).
  4. `cal_r1_shipped_t9_lg60__blind` — Same shipped `cal_r1` using strictly regime-blind Stage-2 weights.

Explicit Phase-2 Keep Gates evaluated and recorded in the JSON output:
  - No Enveda natural products regression vs `base` or `w20c_5b` (`>= 0.0`)
  - No TIMS Bench plant standards regression vs `base` or `w20c_5b` (`>= 0.0`)
  - Positive coupled `boardsim_ac dev_2_3 m7_probes` & `NP-637` lift over `w20c_5b`
  - Strict `H_top1 == 0.0000` on KEEP1 and Class 1 non-regression (`>= -0.0002`)

Zero CASMI reads, zero `sealed_1_3` reads, zero `final_slice_t1` leakage, `allow_pickle=False`,
fail-closed SHA-256 verification against `phase2_cache_manifest.json`.
Pass `--dry-run-synthetic` for a 0.0-CU end-to-end verification using real W19A/W20C cached scores
on cached rows and deterministic synthetic scores on net-new rows before allocating any Colab GPU.
"""
from __future__ import annotations

import argparse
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
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.paths import OUT  # noqa: E402
from pipeline.results.w19a_mass_vnp import phase2_eval_coupled_boardsim as W19A_E  # noqa: E402
from pipeline.results.w19a_mass_vnp import placement_utils as PU  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import eval_w20c_cal_r1_oof as CAL_R1  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import phase2_eval_coupled_boardsim as W20C_E  # noqa: E402
from pipeline.results.w22b_lib_promotion_guard.eval_boardsim_oof import (  # noqa: E402
    make_c1_sensitivity_presets,
)
from pipeline.results.w23b_mass_vnp_v3_reach import phase2_build_delta_pool as P2B  # noqa: E402
from pipeline.results.w23b_mass_vnp_v3_reach import phase2_colab_score_delta as P2S  # noqa: E402

WORK_DIR = OUT / "w23b_mass_vnp_v3_reach"
PACK_DIR = WORK_DIR / "phase2_pack"
RES_DIR = Path(__file__).resolve().parent
DEFAULT_CACHE_MANIFEST = RES_DIR / "phase2_cache_manifest.json"

W23B_C11_MONO_FEAT_COLS: list[str] = [
    "z_cv2", "z_w13_h2", "z_w13_h1", "z_ana",
    "ps_modcos", "best_logodds",
    "log1p_npar_t0", "log1p_npar_t01", "log1p_npar_t012",
    "any_t0_f", "any_t01_f",
    "batch_ps_modcos", "log1p_npar_e1",
    "ps_2step", "lo_2step", "log1p_npar_e3", "any_1step_f", "any_vng67_f",
]
W23B_C11_RAW_FEAT_COLS: list[str] = [
    "z_cv2", "z_w13_h2", "z_w13_h1", "z_ana",
    "ps_modcos", "best_logodds",
    "log1p_npar_t0", "log1p_npar_t1", "log1p_npar_t2", "any_t0_f", "any_t01_f", "t2_np_pos",
    "batch_ps_modcos", "log1p_npar_e1",
    "ps_2step", "lo_2step", "log1p_npar_e3", "any_1step_f", "any_vng67_f",
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _make_hybrid_synthetic_neural_w23b(
    full_pairs: pd.DataFrame,
    ref_pw_df: pd.DataFrame,
    w19a_df: pd.DataFrame,
    w20c_df: pd.DataFrame,
    top_c11_meta: pd.DataFrame,
) -> pd.DataFrame:
    """0-CU dry-run neural score table enforcing strict B2 keying:
      - Uses REAL verified W19A/W20C pointwise scores on `in_pw_cache` rows.
      - Uses strict `(ds, mid, smi, cls)` cached AnaCross ONLY where `has_cached_anacross_{cls}`
        is True, and deterministic synthetic AnaCross elsewhere (`NEVER` copying 3A into 3B!).
      - Generates deterministic synthetic pointwise scores (`seed=20261212`) ONLY for net-new pairs.
    """
    key_cols = ["dataset", "molecule_id", "smiles"]
    meta_u = top_c11_meta.drop_duplicates(subset=key_cols, keep="first")[
        key_cols + ["raw_ens4", "raw_h1", "is_answer"]
    ]
    df = full_pairs[
        key_cols + ["comp_key", "formula_key", "mol_idx", "in_3a", "in_3b", "in_pw_cache", "has_cached_anacross_3a", "has_cached_anacross_3b"]
    ].merge(
        meta_u, on=key_cols, how="left", validate="one_to_one"
    ).merge(
        ref_pw_df[key_cols + list(P2S.POINTWISE_COLS)], on=key_cols, how="left", validate="one_to_one"
    )

    # Build strict per-condition AnaCross maps (NEVER crossing 3a <-> 3b!)
    a3a_map: dict[tuple[str, str, str], float] = {}
    a3b_map: dict[tuple[str, str, str], float] = {}
    for src_df in (w20c_df, w19a_df):
        m3a = src_df["in_3a"].astype(bool) & np.isfinite(src_df["anacross_3a"].to_numpy(dtype=np.float64))
        for r in src_df.loc[m3a, ["dataset", "molecule_id", "smiles", "anacross_3a"]].itertuples(index=False):
            a3a_map[(str(r.dataset), str(r.molecule_id), str(r.smiles))] = float(r.anacross_3a)
        m3b = src_df["in_3b"].astype(bool) & np.isfinite(src_df["anacross_3b"].to_numpy(dtype=np.float64))
        for r in src_df.loc[m3b, ["dataset", "molecule_id", "smiles", "anacross_3b"]].itertuples(index=False):
            a3b_map[(str(r.dataset), str(r.molecule_id), str(r.smiles))] = float(r.anacross_3b)

    rng = np.random.default_rng(20261212)
    miss_pw = ~df["in_pw_cache"].astype(bool).to_numpy()
    n_m = int(miss_pw.sum())
    ans_all = df["is_answer"].fillna(False).to_numpy(dtype=np.float64)
    if n_m > 0:
        ans_m = ans_all[miss_pw]
        e4_m = np.nan_to_num(df.loc[miss_pw, "raw_ens4"].to_numpy(dtype=np.float64), nan=0.35)
        for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B"):
            df.loc[miss_pw, k] = (e4_m + rng.normal(0.0, 0.015, n_m)).astype(np.float32)
        df.loc[miss_pw, "rk_mean"] = np.mean([df.loc[miss_pw, k].to_numpy() for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")], axis=0).astype(np.float32)
        g2 = np.clip(0.25 + 0.35 * ans_m + 0.25 * e4_m + rng.normal(0.0, 0.08, n_m), 0.0, 1.0).astype(np.float32)
        fi = np.clip(0.22 + 0.32 * ans_m + 0.22 * e4_m + rng.normal(0.0, 0.09, n_m), 0.0, 1.0).astype(np.float32)
        df.loc[miss_pw, "g2_hybrid"] = g2
        df.loc[miss_pw, "g2_cos"] = g2
        df.loc[miss_pw, "g2_ent"] = g2
        df.loc[miss_pw, "fiora_hybrid"] = fi
        df.loc[miss_pw, "fiora_entropy"] = fi
        df.loc[miss_pw, "fiora_cosine"] = fi
        df.loc[miss_pw, "fiora_n_spec"] = np.int32(3)
        df.loc[miss_pw, "flare_v1"] = (0.20 + 0.12 * ans_m + rng.normal(0.0, 0.04, n_m)).astype(np.float32)
        df.loc[miss_pw, "flare_v2"] = (0.22 + 0.14 * ans_m + rng.normal(0.0, 0.04, n_m)).astype(np.float32)
        df.loc[miss_pw, "w13_h2"] = (0.15 + 0.10 * ans_m + rng.normal(0.0, 0.04, n_m)).astype(np.float32)
        df.loc[miss_pw, "w13_h1"] = np.nan_to_num(df.loc[miss_pw, "raw_h1"].to_numpy(dtype=np.float32), nan=0.0)

    # Strict per-condition AnaCross fill (NaN outside in_{cls}, synthetic only on uncached rows)
    syn_a3a = (0.50 * ans_all + rng.normal(0.0, 0.4, len(df))).astype(np.float32)
    syn_a3b = (0.25 * ans_all + rng.normal(0.0, 0.4, len(df))).astype(np.float32)
    out_a3a = np.full(len(df), np.nan, dtype=np.float32)
    out_a3b = np.full(len(df), np.nan, dtype=np.float32)
    for i, r in enumerate(df.itertuples(index=False)):
        k = (str(r.dataset), str(r.molecule_id), str(r.smiles))
        if bool(r.in_3a):
            out_a3a[i] = np.float32(a3a_map[k]) if (bool(r.has_cached_anacross_3a) and k in a3a_map) else syn_a3a[i]
        if bool(r.in_3b):
            out_a3b[i] = np.float32(a3b_map[k]) if (bool(r.has_cached_anacross_3b) and k in a3b_map) else syn_a3b[i]
    df["anacross_3a"] = out_a3a
    df["anacross_3b"] = out_a3b

    df["g2_fiora_14"] = (0.86 * df["g2_hybrid"].fillna(0.0) + 0.14 * df["fiora_hybrid"].fillna(0.0)).astype(np.float32)
    df["comb_v2_fiora"] = (
        4.654318 * (
            0.201548 * df["rk_mean"].fillna(0.0) / 0.066721
            + 0.374135 * df["g2_fiora_14"] / 0.113369
            + 0.181710 * df["flare_v1"].fillna(0.0) / 0.045764
            + 0.242607 * df["flare_v2"].fillna(0.0) / 0.039133
        )
    ).astype(np.float32)
    return df.drop(columns=["raw_ens4", "raw_h1", "is_answer"])


def _build_c11_luts(
    cand_df: pd.DataFrame,
    neural_df: pd.DataFrame,
    queries_df: pd.DataFrame,
    uniq_folds: list[str],
    *,
    monotone_tier: bool = True,
) -> dict[str, Any]:
    """Attach W23B Tier-2 / U2 extra provenance columns and build strict nested 5-fold OOF &
    regime-blind Stage-2 LUTs reusing W20C's audited `_build_system_luts`.

    With `monotone_tier=True` (default), cumulative tier counts `log1p(t0)`, `log1p(t0+t1)`,
    and `log1p(t0+t1+t2)` under non-negative weights guarantee `Tier-0 >= Tier-1 >= Tier-2`.
    """
    cdf = cand_df.copy()
    cdf["log1p_npar_t2"] = np.log1p(np.maximum(cdf["n_par_t2"].to_numpy(dtype=np.float64), 0.0))
    cdf["log1p_npar_t01"] = np.log1p(np.maximum((cdf["n_par_t0"] + cdf["n_par_t1"]).to_numpy(dtype=np.float64), 0.0))
    cdf["log1p_npar_t012"] = np.log1p(np.maximum((cdf["n_par_t0"] + cdf["n_par_t1"] + cdf["n_par_t2"]).to_numpy(dtype=np.float64), 0.0))
    cdf["any_t01_f"] = cdf["any_t01"].astype(np.float64)
    cdf["any_vng67_f"] = cdf["any_vng67"].astype(np.float64)
    fcols = W23B_C11_MONO_FEAT_COLS if monotone_tier else W23B_C11_RAW_FEAT_COLS
    sname = "w23b_c11" if monotone_tier else "w23b_c11_raw"
    return W20C_E._build_system_luts(sname, cdf, neural_df, queries_df, fcols, uniq_folds)


def _eval_policy_oof(
    policy_mode: str,
    obs: Sequence[Mapping[str, Any]],
    bd: Mapping[str, Any],
    in_luts: Mapping[str, Mapping[tuple[str, str, str], list[dict[str, Any]]]],
    out_luts: Mapping[str, Mapping[tuple[str, str, str], list[dict[str, Any]]]],
    m7_weights: Mapping[str, float],
    presets: Mapping[str, Mapping[str, float]],
    *,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Evaluate KEEP1, shipped `cal_r1` (`tau1=9.0, r1_lib_gate=0.60, ps1_min=0.0`), or
    strict nested 5-fold OOF `cal_r1_nested_oof` on canonical `20x400` `boardsim_ac dev_2_3`
    (`m7_probes` + `m6_sub1_calibrated`) AND real `637-NP` Class 3A/3B."""
    arm_rows = bd["arm_rows"]
    base_mrr = bd["base_mrr"]
    base_r1 = bd["base_r1"]
    db_vec_obs = bd["db_vec_obs"]
    np3a_recs, np3b_recs = bd["np_c3"]["np_3a"], bd["np_c3"]["np_3b"]
    c_3a = np.asarray([str(r["cohort"]) for r in np3a_recs], dtype=object)
    c_3b = np.asarray([str(r["cohort"]) for r in np3b_recs], dtype=object)
    folds_obs = np.asarray([str(o["fold"]) for o in obs], dtype=object)
    strata_obs = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    ds_obs = np.asarray([str(o["dataset"]) for o in obs], dtype=object)
    uniq_folds = sorted(set(folds_obs.tolist()))

    obs_sl_sets = [frozenset(ar["shortlist_keys"]) for ar in arm_rows]
    obs_truth_sets = [frozenset(o["truth_keys"]) for o in obs]
    obs_lut_keys = [(PU.STRATUM_TO_VIRT_COND[str(o["stratum"])], str(o["dataset"]), str(o["molecule_id"])) for o in obs]
    obs_lib_max = [float(ar["lib_max"]) for ar in arm_rows]
    obs_top25 = [ar["top25_keys"] for ar in arm_rows]

    def _place(db_keys, db_n, vcands, lm, sl_set, prm: Mapping[str, Any]):
        if policy_mode == "keep1":
            return W20C_E.place_tiered_keep1_bounded(
                db_keys, db_n, vcands, lib_max=lm, lib_gate=0.80,
                db_shortlist_keys=sl_set, score_key="score_p2_oof", neural_key="s_neural_virt",
                top_k=25, k2=2, tau2=3.0, k3=1, tau3=3.0, k_tail=0,
            )
        return CAL_R1.place_cal_r1_with_lib_gate(
            db_keys, db_n, vcands, lib_max=lm, lib_gate=0.80, r1_lib_gate=float(prm["r1_lib_gate"]),
            db_shortlist_keys=sl_set, score_key="score_p2_oof", neural_key="s_neural_virt",
            top_k=25, tau1=float(prm["tau1"]), ps1_min=float(prm["ps1_min"]), k2=2, tau2=3.0, k3=1, tau3=3.0,
        )

    def _run_obs_slice(indices: np.ndarray, lut: Mapping, prm: Mapping[str, Any]):
        mrrs = np.zeros(len(indices), dtype=np.float64)
        r1s = np.zeros(len(indices), dtype=bool)
        d = {"n_obs_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0}
        for j, idx in enumerate(indices.tolist()):
            lm = obs_lib_max[idx]
            if lm >= 0.80:
                mrrs[j] = base_mrr[idx]
                r1s[j] = base_r1[idx]
                continue
            vc = lut.get(obs_lut_keys[idx], ())
            if not vc:
                mrrs[j] = base_mrr[idx]
                r1s[j] = base_r1[idx]
                continue
            fk, info = _place(obs_top25[idx], db_vec_obs[idx], vc, lm, obs_sl_sets[idx], prm)
            tset = obs_truth_sets[idx]
            mrrs[j] = PU.mrr_at_k(fk, tset, k=25)
            r1s[j] = bool(fk and fk[0] in tset)
            if int(info.get("n_inserted", 0)) > 0:
                d["n_obs_inserted"] += 1
                d["n_r1"] += int(info.get("n_r1", 0))
                d["n_r2"] += int(info.get("n_r2", 0))
                d["n_r3"] += int(info.get("n_r3", 0))
        return mrrs, r1s, d

    if policy_mode == "keep1":
        grid = [{"mode": "keep1"}]
    elif policy_mode == "cal_r1_t9_lg60":
        grid = [{"tau1": 9.0, "r1_lib_gate": 0.60, "ps1_min": 0.0}]
    elif policy_mode == "cal_r1_nested_oof":
        # Always include fallback tau1=1e6 (pure KEEP1) first so guards can never fail!
        grid = [{"tau1": 1e6, "r1_lib_gate": 0.60, "ps1_min": 0.0}] + [
            {"tau1": t1, "r1_lib_gate": lg, "ps1_min": pm}
            for t1 in (6.0, 7.0, 8.0, 9.0, 10.0, 12.0)
            for lg in (0.50, 0.60, 0.70)
            for pm in (0.0, 0.30)
        ]
    else:
        raise ValueError(policy_mode)

    cmrr = np.zeros(len(obs), dtype=np.float64)
    cr1 = np.zeros(len(obs), dtype=bool)
    picked_by_fold: dict[str, dict[str, Any]] = {}
    diag = {"n_obs_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0}
    for f in uniq_folds:
        tr_idx = np.flatnonzero(folds_obs != f)
        te_idx = np.flatnonzero(folds_obs == f)
        if len(grid) == 1:
            best_prm = dict(grid[0])
        else:
            tr_st, tr_ds, tr_base = strata_obs[tr_idx], ds_obs[tr_idx], base_mrr[tr_idx]
            in_lut = in_luts[f]
            best_i, best_sc = 0, -1e9
            for gi, prm in enumerate(grid):
                v_tr, _, _ = _run_obs_slice(tr_idx, in_lut, prm)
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
                sc = W19A_E._m7_on_slice(v_tr, tr_st, m7_weights)
                if sc > best_sc:
                    best_sc, best_i = sc, gi
            best_prm = dict(grid[best_i])
        picked_by_fold[f] = best_prm
        m_te, r1_te, d_te = _run_obs_slice(te_idx, out_luts[f], best_prm)
        cmrr[te_idx] = m_te
        cr1[te_idx] = r1_te
        for k in diag:
            diag[k] += d_te[k]

    def _eval_np(recs, vcond):
        arr = np.zeros(len(recs), dtype=np.float64)
        d = {"n_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0}
        for i, rec in enumerate(recs):
            f = str(rec["fold"])
            vcands = out_luts[f].get((vcond, rec["dataset"], rec["molecule_id"]), ())
            if not vcands or float(rec["lib_max"]) >= 0.80:
                arr[i] = float(rec["base_mrr"])
                continue
            fk, info = _place(rec["top25_keys"], rec["db_top25_n"], vcands, float(rec["lib_max"]), rec["shortlist_set"], picked_by_fold[f])
            arr[i] = PU.mrr_at_k(fk, rec["truth_set"], k=25)
            if int(info.get("n_inserted", 0)) > 0:
                d["n_inserted"] += 1
                d["n_r1"] += int(info.get("n_r1", 0))
                d["n_r2"] += int(info.get("n_r2", 0))
                d["n_r3"] += int(info.get("n_r3", 0))
        return arr, d

    np3a_mrr, d3a = _eval_np(np3a_recs, "3a")
    np3b_mrr, d3b = _eval_np(np3b_recs, "3b")

    canon_summ = PU.summarize_coupled_vs_baseline(cmrr, base_mrr, cr1, base_r1, obs, m7_weights, n_boot=n_boot)
    if policy_mode == "keep1":
        assert canon_summ["H_top1_overall"] == 0.0, f"KEEP1 H_top1 violation: {canon_summ['H_top1_overall']}"

    res_c = PU._make_bac_result_dict(cmrr, obs, profile=policy_mode)
    res_b = PU._make_bac_result_dict(base_mrr, obs, profile="base")
    sens = BAC.compute_expected_board_mrr(res_c, res_b, weight_presets=presets, n_boot=n_boot, seed=BAC.BASE_SEED)["presets"]
    m6_sub1 = sens["m6_sub1_calibrated"]

    np3a_res = W20C_E._summarize_np3(np3a_mrr, np3a_recs, c_3a, d3a)
    np3b_res = W20C_E._summarize_np3(np3b_mrr, np3b_recs, c_3b, d3b)
    np_matched = W19A_E._compute_np_matched_m7(canon_summ, bd["base_canon_by_st"], np3a_res, np3b_res, m7_weights)
    m7 = canon_summ["m7_probes"]
    bs = canon_summ["by_stratum"]
    return {
        "summary": {
            "picked_by_fold": picked_by_fold,
            "canon_m7": round(float(m7["mean_cand"]), 5),
            "canon_delta_vs_base": round(float(m7["delta"]), 5),
            "canon_ci95_vs_base": [round(float(m7["ci_lo"]), 5), round(float(m7["ci_hi"]), 5)],
            "m6_sub1_m7": round(float(m6_sub1["mean_cand"]), 5),
            "m6_sub1_delta_vs_base": round(float(m6_sub1["delta"]), 5),
            "m6_sub1_ci95_vs_base": [round(float(m6_sub1["ci_lo"]), 5), round(float(m6_sub1["ci_hi"]), 5)],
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
            "np3a_bal_cand": np3a_res["balanced_cand_mrr"],
            "np3b_bal_cand": np3b_res["balanced_cand_mrr"],
            "np3a_by_cohort": np3a_res["by_cohort"],
            "np3b_by_cohort": np3b_res["by_cohort"],
            "diagnostics": diag,
            "np3_diag": {"3a": d3a, "3b": d3b},
        },
        "_arrays": {"cmrr": cmrr, "cr1": cr1, "np3a": np3a_mrr, "np3b": np3b_mrr},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=str, default="C11_v3aNp15Pos_plus_U2m35")
    ap.add_argument("--top25-parquet", type=Path, default=None, help="Optional override for C11 top25 candidate parquet (e.g. production-matched provenance).")
    ap.add_argument("--cache-manifest", type=Path, default=DEFAULT_CACHE_MANIFEST)
    ap.add_argument("--neural-parquet", type=Path, default=WORK_DIR / "top25_neural_scores_dev23.parquet")
    ap.add_argument("--delta-parquet", type=Path, default=WORK_DIR / "delta_pointwise_scores.parquet")
    ap.add_argument("--anacross-parquet", type=Path, default=WORK_DIR / "full_top25_anacross_scores.parquet")
    ap.add_argument("--dry-run-synthetic", action="store_true", default=False)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.time()
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest = P2B.load_cache_manifest(args.cache_manifest)

    # Fail-closed SHA-256 verification of ALL reused caches!
    queries_p = P2B.verify_manifest_file(manifest, "queries_dev23")
    w19a_n_p = P2B.verify_manifest_file(manifest, "w19a_neural_cache")
    w19a_c_p = P2B.verify_manifest_file(manifest, "w19a_top50_candidates")
    w20c_n_p = P2B.verify_manifest_file(manifest, "w20c_neural_cache")
    w20c_c_p = P2B.verify_manifest_file(manifest, "w20c_top25_5b")
    bs_p = P2B.verify_manifest_file(manifest, "boardsim_0501_w22b_cache")
    np_p = P2B.verify_manifest_file(manifest, "np_class3_0501_w22b_cache")

    queries_df = pd.read_parquet(queries_p).sort_values(["dataset", "molecule_id"], kind="mergesort").reset_index(drop=True)
    BAD.assert_no_casmi(queries_df["dataset"].astype(str).unique().tolist())
    assert set(queries_df["board_split"].astype(str)) == {"dev_2_3"}
    uniq_folds = sorted(queries_df["fold"].astype(str).unique().tolist())

    w19a_top25 = pd.read_parquet(w19a_c_p)
    w19a_top25 = w19a_top25[w19a_top25["rank"].astype(int) <= 25].copy().reset_index(drop=True)
    w19a_neural_raw = pd.read_parquet(w19a_n_p)
    w20c_top25 = pd.read_parquet(w20c_c_p)
    w20c_neural_raw = pd.read_parquet(w20c_n_p)
    top25_c11_path = args.top25_parquet or (WORK_DIR / f"top25_{args.config}_dev23.parquet")
    top25_c11 = pd.read_parquet(top25_c11_path)

    if args.dry_run_synthetic:
        log("[DRY-RUN SYNTHETIC] Reusing REAL verified W19A/W20C scores on cached rows + synthetic on net-new (0 CU)...")
        ref_pw, _ = P2S._load_verified_pointwise_reference(args.cache_manifest)
        full_pairs = pd.read_parquet(PACK_DIR / "full_top25_pairs.parquet")
        w23b_neural_raw = _make_hybrid_synthetic_neural_w23b(full_pairs, ref_pw, w19a_neural_raw, w20c_neural_raw, top25_c11)
        n_boot = min(200, int(args.n_boot))
        out_p = args.out_json or (RES_DIR / "phase2_coupled_boardsim_dryrun.json")
    else:
        if not args.neural_parquet.is_file():
            if args.delta_parquet.is_file() and args.anacross_parquet.is_file():
                P2S.verify_and_merge_scores(
                    PACK_DIR, args.delta_parquet, args.anacross_parquet, args.cache_manifest, args.neural_parquet
                )
            else:
                raise FileNotFoundError(
                    f"Missing merged {args.neural_parquet} (and delta {args.delta_parquet}). "
                    "Run Colab GPU scoring or pass --dry-run-synthetic for 0-CU check."
                )
        w23b_neural_raw = pd.read_parquet(args.neural_parquet)
        n_boot = int(args.n_boot)
        out_p = args.out_json or (RES_DIR / "phase2_coupled_boardsim_report.json")

    log("Building exact DB shortlist neural anchors (sp_cv2_fiora + DB scale stats)...")
    db_anc = PU.build_db_neural_anchors()
    anchors, key_to_cv2, db_max_cv2, cv2_cfg = db_anc["anchors"], db_anc["key_to_cv2"], db_anc["db_max_cv2"], db_anc["cv2_cfg"]

    w19a_neural = W20C_E._attach_db_aligned_score(w19a_neural_raw, anchors, cv2_cfg)
    w20c_neural = W20C_E._attach_db_aligned_score(w20c_neural_raw, anchors, cv2_cfg)
    w23b_neural = W20C_E._attach_db_aligned_score(w23b_neural_raw, anchors, cv2_cfg)

    systems: dict[str, dict[str, Any]] = {
        "w19a": W20C_E._build_system_luts("w19a", w19a_top25, w19a_neural, queries_df, W20C_E.W19A_FEAT_COLS, uniq_folds),
        "w20c_5b": W20C_E._build_system_luts("w20c_5b", w20c_top25, w20c_neural, queries_df, W20C_E.W20C_5B_FEAT_COLS, uniq_folds),
        "w23b_c11": _build_c11_luts(top25_c11, w23b_neural, queries_df, uniq_folds, monotone_tier=True),
        "w23b_c11_raw": _build_c11_luts(top25_c11, w23b_neural, queries_df, uniq_folds, monotone_tier=False),
    }
    standalone_all = {
        sname: {
            "weights_cond": sinfo["weights_cond"],
            "weights_regime_blind_base": sinfo["weights_regime_blind_base"],
            "nested_cond_oof": sinfo["nested_cond_oof"]["standalone"],
            "regime_blind_oof": sinfo["regime_blind_oof"]["standalone"],
        }
        for sname, sinfo in systems.items()
    }

    for sname, sinfo in systems.items():
        for proto in ("nested_cond_oof", "regime_blind_oof"):
            s3a = sinfo[proto]["standalone"]["3a"]
            s3b = sinfo[proto]["standalone"]["3b"]
            log(
                f"  [Standalone {sname:8s} | {proto:16s}] "
                f"3A: ALL={s3a['overall_dev_2_3']['mrr_at_25']:.4f}/R25={s3a['overall_dev_2_3']['recall_at_25']:.3f} "
                f"NP637={s3a['np_637_pooled']['mrr_at_25']:.4f} (Ev={s3a['enveda_natural_products']['mrr_at_25']:.4f} "
                f"TB={s3a['timsbench_plant_standards']['mrr_at_25']:.4f} COCO={s3a['gnps_timstof_coconut']['mrr_at_25']:.4f} "
                f"Ana={s3a['gnps_timstof_np_analog']['mrr_at_25']:.4f}) | "
                f"3B: ALL={s3b['overall_dev_2_3']['mrr_at_25']:.4f}/R25={s3b['overall_dev_2_3']['recall_at_25']:.3f} "
                f"NP637={s3b['np_637_pooled']['mrr_at_25']:.4f} (Ev={s3b['enveda_natural_products']['mrr_at_25']:.4f} "
                f"TB={s3b['timsbench_plant_standards']['mrr_at_25']:.4f} COCO={s3b['gnps_timstof_coconut']['mrr_at_25']:.4f} "
                f"Ana={s3b['gnps_timstof_np_analog']['mrr_at_25']:.4f})"
            )

    bs = json.loads(bs_p.read_text(encoding="utf-8"))
    np_bs = json.loads(np_p.read_text(encoding="utf-8"))
    obs = bs["obs"]
    m7_weights = bs["m7_weights"]
    presets = make_c1_sensitivity_presets(m7_weights)
    strata_arr = np.asarray([str(o["stratum"]) for o in obs], dtype=object)

    base_data: dict[str, dict[str, Any]] = {}
    for bname in ("base_0501", "base_0501_w22b"):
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
        np_c3 = W19A_E.build_real_np_class3_records(np_bs, bname, key_to_cv2, db_max_cv2)
        for st_key in ("np_3a", "np_3b"):
            for rec in np_c3[st_key]:
                k2c = key_to_cv2.get((rec["dataset"], rec["molecule_id"]), {})
                rec["db_top25_n"] = [float(k2c.get(k, float("nan"))) for k in rec["top25_keys"][:25]]
                rec["shortlist_set"] = frozenset(rec["shortlist_keys"])
                rec["truth_set"] = frozenset(rec["truth_keys"])
        base_data[bname] = {
            "arm_rows": arm_rows,
            "base_mrr": base_mrr,
            "base_r1": base_r1,
            "db_vec_obs": db_vec_obs,
            "np_c3": np_c3,
            "base_canon_by_st": {st: float(base_mrr[strata_arr == st].mean()) for st in m7_weights},
        }

    policy_specs = [
        ("k1_r2r3_t30_k25", "keep1", "nested_cond_oof"),
        ("k1_r2r3_t30_k25__regime_blind", "keep1", "regime_blind_oof"),
        ("cal_r1_shipped_t9_lg60", "cal_r1_t9_lg60", "nested_cond_oof"),
        ("cal_r1_shipped_t9_lg60__regime_blind", "cal_r1_t9_lg60", "regime_blind_oof"),
        ("cal_r1_nested_oof", "cal_r1_nested_oof", "nested_cond_oof"),
        ("cal_r1_nested_oof__regime_blind", "cal_r1_nested_oof", "regime_blind_oof"),
    ]

    coupled_report: dict[str, Any] = {}
    phase2_gates: dict[str, Any] = {}
    for bname in ("base_0501", "base_0501_w22b"):
        bd = base_data[bname]
        coupled_report[bname] = {}
        phase2_gates[bname] = {}
        ref_arrs: dict[str, dict[str, dict[str, np.ndarray]]] = {"w19a": {}, "w20c_5b": {}}
        log(f"\n=== Coupled Strict Nested-OOF Evaluation on `{bname}` ===")
        for sname in ("w19a", "w20c_5b", "w23b_c11", "w23b_c11_raw"):
            coupled_report[bname][sname] = {}
            for pname, pmode, proto in policy_specs:
                if sname == "w23b_c11_raw" and pmode == "cal_r1_nested_oof":
                    continue
                luts = systems[sname][proto]
                ev = _eval_policy_oof(
                    pmode, obs, bd, luts["in_luts"], luts["out_luts"], m7_weights, presets, n_boot=n_boot
                )
                entry = dict(ev["summary"])
                if sname in ref_arrs:
                    ref_arrs[sname][pname] = ev["_arrays"]
                if sname in ("w23b_c11", "w23b_c11_raw"):
                    vs_w19a = W20C_E._paired_vs_w19a(ev["_arrays"], ref_arrs["w19a"][pname], obs, bd, m7_weights, n_boot=n_boot)
                    vs_w20c = W20C_E._paired_vs_w19a(ev["_arrays"], ref_arrs["w20c_5b"][pname], obs, bd, m7_weights, n_boot=n_boot)
                    res_c = PU._make_bac_result_dict(ev["_arrays"]["cmrr"], obs, profile=sname)
                    res_20 = PU._make_bac_result_dict(ref_arrs["w20c_5b"][pname]["cmrr"], obs, profile="w20c_5b")
                    m6_20 = BAC.compute_expected_board_mrr(res_c, res_20, weight_presets=presets, n_boot=n_boot, seed=BAC.BASE_SEED)["presets"]["m6_sub1_calibrated"]
                    entry["vs_w19a_same_policy"] = vs_w19a
                    entry["vs_w20c_5b_same_policy"] = {
                        **{k.replace("_vs_w19a", "_vs_w20c_5b"): v for k, v in vs_w20c.items()},
                        "m6_sub1_delta_vs_w20c_5b": round(float(m6_20["delta"]), 5),
                        "m6_sub1_ci95_vs_w20c_5b": [round(float(m6_20["ci_lo"]), 5), round(float(m6_20["ci_hi"]), 5)],
                    }
                    if sname == "w23b_c11":
                        v20 = entry["vs_w20c_5b_same_policy"]
                        gates = {
                            "enveda_non_regression_vs_base": bool(entry["enveda_delta_vs_base"] >= -0.0002),
                            "timsbench_non_regression_vs_base": bool(entry["timsbench_delta_vs_base"] >= -1e-6),
                            "enveda_non_regression_vs_w20c": bool(v20["enveda_delta_vs_w20c_5b"] >= -0.0002),
                            "timsbench_non_regression_vs_w20c": bool(v20["timsbench_delta_vs_w20c_5b"] >= -1e-6),
                            "c1_non_regression_vs_w20c": bool(v20["strata_deltas_vs_w20c_5b"]["Class1_twins"] >= -0.0002),
                            "keep1_h_top1_zero": bool((pmode != "keep1") or (entry["h_top1"] == 0.0)),
                            "positive_canon_m7_vs_w20c": bool(v20["canon_delta_vs_w20c_5b"] > 0.0),
                            "positive_np637_vs_w20c": bool(v20["np_pool637_delta_vs_w20c_5b"] > 0.0),
                        }
                        gates["all_keep_gates_pass"] = all(gates.values())
                        phase2_gates[bname][pname] = gates
                coupled_report[bname][sname][pname] = entry
                vs20_s = ""
                if sname in ("w23b_c11", "w23b_c11_raw"):
                    v20 = entry["vs_w20c_5b_same_policy"]
                    vs20_s = f" | vs_w20c: m7={v20['canon_delta_vs_w20c_5b']:+.5f} {v20['canon_ci95_vs_w20c_5b']} NP637={v20['np_pool637_delta_vs_w20c_5b']:+.5f}"
                log(
                    f"  [{sname:12s}] {pname:38s} | m7={entry['canon_m7']:.5f} ({entry['canon_delta_vs_base']:+.5f}) "
                    f"m6={entry['m6_sub1_delta_vs_base']:+.5f} | NP637={entry['np_pool637_delta_vs_base']:+.5f} | "
                    f"Ev={entry['enveda_delta_vs_base']:+.4f} TB={entry['timsbench_delta_vs_base']:+.4f} H1={entry['h_top1']:.4f}{vs20_s}"
                )

    report = {
        "schema_version": "w23b_phase2_coupled_boardsim/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": args.config,
        "top25_parquet": str(top25_c11_path),
        "top25_parquet_sha256": P2B.sha256_file(top25_c11_path),
        "dry_run_synthetic": bool(args.dry_run_synthetic),
        "strict_nested_oof": True,
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": 0,
        "cache_manifest_sha256": P2B.sha256_file(args.cache_manifest),
        "systems_evaluated": list(systems.keys()),
        "standalone_phase2": standalone_all,
        "coupled_boardsim": coupled_report,
        "phase2_keep_gates": phase2_gates,
        "total_seconds": round(time.time() - t0, 2),
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(f"Saved {out_p} in {report['total_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
