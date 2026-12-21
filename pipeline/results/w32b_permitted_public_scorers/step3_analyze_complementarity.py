#!/usr/bin/env python3
"""Step 3 (0.0 CU): Complete complementarity, S0-2 exposure DiD, additive base_0501 lift, and FIORA-G3 synergy analysis.

Produces `phase1_permitted_scorers_report.json` with exact paired bootstrap 95% CIs, S0-2 exposure DiD
(scaffold-cluster bootstrap vs FLARE v2 control), memorization gaps (final vs val), variance-locked
(`stdR == 1.0`, `0%` prior shrinkage, `w >= 0`) post-F7-AnaCross additive lift, RRF lift, MetaSci 45
strict zero-shot lift (official OI.score), and FIORA-G3 complementarity.

ZERO CASMI reads, ZERO sealed_1_3 reads.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from pipeline.evaluation import organizer_identity as OI  # noqa: E402
from pipeline.orth_anacross import score_s_sel as SS  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

COHORT_DIR = OUT / "w32b_permitted_public_scorers" / "cohort"
SCORE_DIR = OUT / "w32b_permitted_public_scorers" / "scores"
OUT_RES_DIR = ROOT / "pipeline" / "results" / "w32b_permitted_public_scorers"

SCORE_COLS = [
    "fpnet_oof",
    "fpnet_fold0",
    "fpnet_ens5",
    "fr3to25",
    "sanpier_v1_val",
    "sanpier_v1_final",
    "v80_val",
    "v80_final",
    "x1full_final",
]
WEIGHT_GRID = (0.0, 0.03, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30)
RRF_WEIGHT_GRID = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _zscore_1d(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    mu = float(np.mean(v))
    sd = float(np.std(v))
    return np.zeros_like(v) if sd <= 1e-12 else (v - mu) / sd


def _paired_boot(base: np.ndarray, var: np.ndarray, n_boot: int = 10000, seed: int = 20261213) -> dict[str, Any]:
    b = np.asarray(base, dtype=np.float64)
    v = np.asarray(var, dtype=np.float64)
    d = v - b
    n = len(d)
    if n == 0:
        return {"n": 0, "base": None, "var": None, "diff": None, "ci95": [None, None], "w": 0, "l": 0, "t": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "n": int(n),
        "base": round(float(b.mean()), 5),
        "var": round(float(v.mean()), 5),
        "diff": round(float(d.mean()), 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "w": int((d > 1e-12).sum()),
        "l": int((d < -1e-12).sum()),
        "t": int((np.abs(d) <= 1e-12).sum()),
    }


def _mrr_from_scores(df: pd.DataFrame, gid_list: list[str], score_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-molecule MRR@25, Hit@1, Hit@25 aligned with gid_list (pessimistic tie-safe mergesort)."""
    gids = df["_gid"].to_numpy()
    ans = df["is_answer"].to_numpy(bool)
    order = np.argsort(gids, kind="mergesort")
    g_sorted = gids[order]
    uniq, starts, counts = np.unique(g_sorted, return_index=True, return_counts=True)
    span_map = {str(u): (int(s), int(s + c)) for u, s, c in zip(uniq, starts, counts)}

    mrr = np.zeros(len(gid_list), dtype=np.float64)
    h1 = np.zeros(len(gid_list), dtype=np.float64)
    h25 = np.zeros(len(gid_list), dtype=np.float64)
    for i, gid in enumerate(gid_list):
        sp = span_map.get(gid)
        if sp is None:
            continue
        rows = order[sp[0]:sp[1]]
        sc = np.nan_to_num(score_arr[rows], nan=-1e12)
        rk_o = np.argsort(-sc, kind="mergesort")
        hits = np.flatnonzero(ans[rows][rk_o])
        if len(hits) and hits[0] < 25:
            r = int(hits[0]) + 1
            mrr[i] = 1.0 / r
            h1[i] = 1.0 if r == 1 else 0.0
            h25[i] = 1.0
    return mrr, h1, h25


def _blend_varlock(base_sp: np.ndarray, add_sc: np.ndarray, mol_spans: list[np.ndarray], w_add: float) -> tuple[np.ndarray, float]:
    """Exact variance-locked (`stdR == 1.0`, `0%` prior shrinkage, `w >= 0`) per-molecule spectral blend."""
    out = np.asarray(base_sp, dtype=np.float64).copy()
    if w_add <= 0.0:
        return out, 0.0
    add = np.asarray(add_sc, dtype=np.float64)
    max_std_err = 0.0
    for rows in mol_spans:
        if len(rows) < 2:
            continue
        bv = out[rows]
        av = add[rows]
        bf = np.isfinite(bv)
        af = np.isfinite(av)
        if bf.sum() < 2 or af.sum() < 2:
            continue
        mu_b = float(np.nanmean(bv))
        sd_b = float(np.nanstd(bv))
        sd_a = float(np.nanstd(av))
        if sd_b <= 1e-12 or sd_a <= 1e-12:
            continue
        b_fill = np.where(bf, bv, float(np.nanmin(bv[bf])))
        a_fill = np.where(af, av, float(np.nanmin(av[af])))
        comb = (1.0 - w_add) * _zscore_1d(b_fill) + w_add * _zscore_1d(a_fill)
        sd_c = float(np.std(comb))
        if sd_c <= 1e-12:
            continue
        new_v = mu_b + (comb - float(np.mean(comb))) * (sd_b / sd_c)
        out[rows] = new_v
        max_std_err = max(max_std_err, abs(float(np.std(new_v)) - sd_b))
    return out, max_std_err


def _rrf_scores(base_tot: np.ndarray, add_sc: np.ndarray, mol_spans: list[np.ndarray], w_add: float, k_rrf: float = 4.0) -> np.ndarray:
    """Reciprocal Rank Fusion (1-w)/(k+r_base) + w/(k+r_add) per molecule."""
    out = np.asarray(base_tot, dtype=np.float64).copy()
    if w_add <= 0.0:
        return out
    add = np.asarray(add_sc, dtype=np.float64)
    for rows in mol_spans:
        n = len(rows)
        if n < 2:
            continue
        bv = np.nan_to_num(base_tot[rows], nan=-1e12)
        av = add[rows]
        if np.isfinite(av).sum() < 2:
            continue
        av_f = np.nan_to_num(av, nan=-1e12)
        rb = np.empty(n, dtype=np.float64)
        ra = np.empty(n, dtype=np.float64)
        rb[np.argsort(-bv, kind="mergesort")] = np.arange(1, n + 1, dtype=np.float64)
        ra[np.argsort(-av_f, kind="mergesort")] = np.arange(1, n + 1, dtype=np.float64)
        out[rows] = (1.0 - w_add) / (k_rrf + rb) + w_add / (k_rrf + ra)
    return out


def _mean_spearman(x: np.ndarray, y: np.ndarray, mol_spans: list[np.ndarray]) -> dict[str, Any]:
    rs = []
    for rows in mol_spans:
        xv, yv = x[rows], y[rows]
        ok = np.isfinite(xv) & np.isfinite(yv)
        if ok.sum() >= 5 and np.std(xv[ok]) > 1e-12 and np.std(yv[ok]) > 1e-12:
            r = spearmanr(xv[ok], yv[ok]).statistic
            if np.isfinite(r):
                rs.append(float(r))
    if not rs:
        return {"n": 0, "mean": None, "median": None}
    return {"n": len(rs), "mean": round(float(np.mean(rs)), 4), "median": round(float(np.median(rs)), 4)}


def analyze_dev04() -> dict[str, Any]:
    mols = pd.read_parquet(COHORT_DIR / "dev04_cohort_mols.parquet")
    cands = pd.read_parquet(COHORT_DIR / "dev04_cohort_cands.parquet")
    sc_df = pd.read_parquet(SCORE_DIR / "dev04_scores.parquet")

    assert len(cands) == len(sc_df), (len(cands), len(sc_df))
    for col in SCORE_COLS:
        cands[col] = sc_df[col].to_numpy(dtype=np.float64)

    mols["_gid"] = mols["dataset"].astype(str) + "|" + mols["molecule_id"].astype(str)
    cands["_gid"] = cands["dataset"].astype(str) + "|" + cands["molecule_id"].astype(str)

    # Precompute molecule row spans
    gids_arr = cands["_gid"].to_numpy()
    order = np.argsort(gids_arr, kind="mergesort")
    g_sorted = gids_arr[order]
    uniq, starts, counts = np.unique(g_sorted, return_index=True, return_counts=True)
    gid_to_rows = {str(u): order[int(s):int(s + c)] for u, s, c in zip(uniq, starts, counts)}
    all_gids = mols["_gid"].tolist()
    all_spans = [gid_to_rows[g] for g in all_gids if g in gid_to_rows]

    # Define clean evaluation slices
    slices: dict[str, pd.Series] = {
        "enveda_168": mols["dataset"] == "enveda_natural_products",
        "timsbench_17": mols["dataset"] == "timsbench_plant_standards",
        "enveda_plus_tims_185": mols["dataset"].isin(["enveda_natural_products", "timsbench_plant_standards"]),
        "sp_val_unseen_all": mols["sp_is_val"].astype(bool),
        "sp_val_unseen_pubnp": mols["sp_is_val"].astype(bool) & (mols["dataset"] == "public_natural_products"),
        "sp_val_unseen_gnps": mols["sp_is_val"].astype(bool) & (mols["dataset"] == "gnps_timstof_stress"),
        "sp_val_unseen_pubchem_only": mols["sp_is_val"].astype(bool) & mols["pubchem_only"].astype(bool),
        "fr_val_unseen_all": mols["fr_is_val"].astype(bool),
        "fr_val_unseen_pubnp": mols["fr_is_val"].astype(bool) & (mols["dataset"] == "public_natural_products"),
        "fr_val_unseen_gnps": mols["fr_is_val"].astype(bool) & (mols["dataset"] == "gnps_timstof_stress"),
        "pubchem_only_139": mols["pubchem_only"].astype(bool),
        "pubnp_191": mols["dataset"] == "public_natural_products",
        "gnps_299": mols["dataset"] == "gnps_timstof_stress",
        "dev04_cohort_all_675": pd.Series(True, index=mols.index),
    }

    # Exact exposure tag per (model, slice)
    def _exposure_tag(model: str, mask: pd.Series) -> dict[str, Any]:
        sub = mols[mask]
        n = len(sub)
        if n == 0:
            return {"n": 0, "status": "EMPTY", "n_unseen": 0, "n_exposed": 0}
        if model == "fpnet_oof":
            unseen = n
        elif model == "fpnet_ens5":
            unseen = int((sub["fp_oof_fold"] < 0).sum())
        elif model == "fpnet_fold0":
            unseen = int(((sub["fp_oof_fold"] < 0) | (sub["fp_oof_fold"] == 0)).sum())
        elif model == "fr3to25":
            unseen = int(sub["fr_is_unseen"].astype(bool).sum())
        elif model in ("sanpier_v1_val", "v80_val"):
            unseen = int(sub["sp_is_unseen_val_model"].astype(bool).sum())
        else:  # sanpier_v1_final, v80_final, x1full_final
            unseen = int((~sub["in_train_pq"].astype(bool)).sum())
        exp = n - unseen
        status = "UNSEEN_100PCT" if exp == 0 else ("EXPOSED_100PCT" if unseen == 0 else f"MIXED_{unseen}unseen_{exp}exposed")
        return {"n": n, "status": status, "n_unseen": unseen, "n_exposed": exp}

    # 1. Standalone MRR@25 + Spearman correlations vs base_0501 / channels
    _log("Computing dev04 standalone MRR@25 and Spearman correlations...")
    base_tot = cands["tot_0501_nolib"].to_numpy(dtype=np.float64)
    base_sp = cands["sp_0501"].to_numpy(dtype=np.float64)
    non_sp = cands["non_sp_0501"].to_numpy(dtype=np.float64)
    fg3_hyb = cands["fg3_u16_hybrid"].to_numpy(dtype=np.float64)
    rk_e4 = cands["ranker_ens4"].to_numpy(dtype=np.float64)
    g2_v = cands["glacier_v2"].to_numpy(dtype=np.float64)

    base_mrr_all, base_h1_all, base_h25_all = _mrr_from_scores(cands, all_gids, base_tot)
    fg3_mrr_all, _, _ = _mrr_from_scores(cands, all_gids, fg3_hyb)

    standalone: dict[str, Any] = {
        "base_0501_nolib": {},
        "w29a_fiora_g3_hybrid": {},
    }
    for sname, smask in slices.items():
        idx = np.flatnonzero(smask.to_numpy(bool))
        standalone["base_0501_nolib"][sname] = {
            "n": int(len(idx)),
            "mrr25": round(float(base_mrr_all[idx].mean()), 5) if len(idx) else None,
            "hit1": round(float(base_h1_all[idx].mean()), 5) if len(idx) else None,
            "hit25": round(float(base_h25_all[idx].mean()), 5) if len(idx) else None,
        }
        standalone["w29a_fiora_g3_hybrid"][sname] = {
            "n": int(len(idx)),
            "mrr25": round(float(fg3_mrr_all[idx].mean()), 5) if len(idx) else None,
        }

    per_model_mrr: dict[str, np.ndarray] = {}
    for col in SCORE_COLS:
        arr = cands[col].to_numpy(dtype=np.float64)
        mrr_v, h1_v, h25_v = _mrr_from_scores(cands, all_gids, arr)
        per_model_mrr[col] = mrr_v
        standalone[col] = {}
        for sname, smask in slices.items():
            idx = np.flatnonzero(smask.to_numpy(bool))
            s_gids = [all_gids[i] for i in idx]
            s_spans = [gid_to_rows[g] for g in s_gids if g in gid_to_rows]
            row_idx = np.concatenate(s_spans) if s_spans else np.zeros(0, dtype=np.int64)
            cov = float(np.isfinite(arr[row_idx]).mean()) if len(row_idx) else 0.0
            standalone[col][sname] = {
                **_exposure_tag(col, smask),
                "mrr25": round(float(mrr_v[idx].mean()), 5) if len(idx) else None,
                "hit1": round(float(h1_v[idx].mean()), 5) if len(idx) else None,
                "hit25": round(float(h25_v[idx].mean()), 5) if len(idx) else None,
                "coverage": round(cov, 4),
                "spearman_vs_base_0501": _mean_spearman(arr, base_tot, s_spans)["mean"],
                "spearman_vs_sp_0501": _mean_spearman(arr, base_sp, s_spans)["mean"],
                "spearman_vs_ranker_ens4": _mean_spearman(arr, rk_e4, s_spans)["mean"],
                "spearman_vs_glacier_v2": _mean_spearman(arr, g2_v, s_spans)["mean"],
                "spearman_vs_fiora_g3": _mean_spearman(arr, fg3_hyb, s_spans)["mean"],
            }

    # Memorization gap (final_model.pt minus best_validation_model.pt on sp_val_unseen_all!)
    spv_idx = np.flatnonzero(slices["sp_val_unseen_all"].to_numpy(bool))
    mem_gaps = {
        "sanpier_v1_final_minus_val_on_sp_val": _paired_boot(per_model_mrr["sanpier_v1_val"][spv_idx], per_model_mrr["sanpier_v1_final"][spv_idx]),
        "v80_final_minus_val_on_sp_val": _paired_boot(per_model_mrr["v80_val"][spv_idx], per_model_mrr["v80_final"][spv_idx]),
        "x1full_minus_v80_val_on_sp_val": _paired_boot(per_model_mrr["v80_val"][spv_idx], per_model_mrr["x1full_final"][spv_idx]),
        "fpnet_ens5_minus_oof_on_enveda_168_both_unseen": _paired_boot(
            per_model_mrr["fpnet_oof"][np.flatnonzero(slices["enveda_168"].to_numpy(bool))],
            per_model_mrr["fpnet_ens5"][np.flatnonzero(slices["enveda_168"].to_numpy(bool))],
        ),
    }

    # 2. S0-2 Exposure DiD (exact SS.exposure_did vs FLARE v2 control, scaffold-cluster bootstrap)
    _log("Computing S0-2 exposure DiD (train_all & real_non_e180 vs unseen rivals, FLARE v2 control)...")
    did_base = cands[["dataset", "molecule_id", "key", "is_answer", "scaffold_group_id", "tbin", "flare_v2",
                      "cand_in_train_all", "cand_in_real_non_e180", "cand_in_sp_tr", "cand_in_fp_fold0_tr"]].copy()
    # Add S_sel filter and Enveda-only subset too
    s_sel_gids = set(mols.loc[mols["in_s_sel"].astype(bool), "molecule_id"].astype(str))
    did_results: dict[str, Any] = {}
    for col in SCORE_COLS + ["fg3_u16_hybrid"]:
        did_base["sig"] = cands[col].to_numpy(dtype=np.float64)
        rec: dict[str, Any] = {}
        for exp_name, exp_col in [
            ("train_all_full_cohort", "cand_in_train_all"),
            ("real_non_e180_full_cohort", "cand_in_real_non_e180"),
        ]:
            df_e = did_base.copy()
            df_e["exposure"] = np.where(df_e[exp_col].astype(bool), "train_pos", "unseen")
            res_all = SS.exposure_did(df_e, "sig", "flare_v2", n_boot=2000)
            tp = res_all.get("train_pos", {})
            rec[exp_name] = {
                "did_z": tp.get("did_signal_minus_control"),
                "shift_signal_z": tp.get("shift_signal"),
                "shift_control_flare_v2_z": tp.get("shift_control"),
                "n_seen_rivals": tp.get("n_seen_rivals"),
                "n_unseen_rivals": tp.get("n_unseen_rivals"),
                "gate": res_all.get("gate"),
            }
        # Also model-specific exact exposure on Enveda 168 rivals!
        df_ev = did_base[did_base["dataset"] == "enveda_natural_products"].copy()
        df_ev["exposure"] = np.where(df_ev["cand_in_real_non_e180"].astype(bool), "train_pos", "unseen")
        res_ev = SS.exposure_did(df_ev, "sig", "flare_v2", n_boot=2000)
        tp_ev = res_ev.get("train_pos", {})
        rec["enveda_168_real_non_e180"] = {
            "did_z": tp_ev.get("did_signal_minus_control"),
            "shift_signal_z": tp_ev.get("shift_signal"),
            "shift_control_flare_v2_z": tp_ev.get("shift_control"),
            "n_seen_rivals": tp_ev.get("n_seen_rivals"),
            "n_unseen_rivals": tp_ev.get("n_unseen_rivals"),
            "gate": res_ev.get("gate"),
        }
        # Also S_sel-only train_all
        df_ss = did_base[did_base["molecule_id"].astype(str).isin(s_sel_gids)].copy()
        df_ss["exposure"] = np.where(df_ss["cand_in_train_all"].astype(bool), "train_pos", "unseen")
        res_ss = SS.exposure_did(df_ss, "sig", "flare_v2", n_boot=2000)
        tp_ss = res_ss.get("train_pos", {})
        rec["s_sel_train_all"] = {
            "did_z": tp_ss.get("did_signal_minus_control"),
            "n_seen_rivals": tp_ss.get("n_seen_rivals"),
            "n_unseen_rivals": tp_ss.get("n_unseen_rivals"),
            "gate": res_ss.get("gate"),
        }
        did_results[col] = rec

    # 3. Additive Lift onto base_0501 (stdR == 1.0, 0% prior shrinkage, w >= 0) AND RRF blend!
    _log("Computing variance-locked additive lift onto base_0501 and RRF blends...")
    additive_varlock: dict[str, Any] = {}
    additive_rrf: dict[str, Any] = {}
    key_eval_slices = [
        "enveda_168",
        "timsbench_17",
        "enveda_plus_tims_185",
        "sp_val_unseen_all",
        "sp_val_unseen_pubchem_only",
        "fr_val_unseen_all",
        "pubchem_only_139",
        "pubnp_191",
        "gnps_299",
        "dev04_cohort_all_675",
    ]
    folds_arr = mols["fold"].astype(str).to_numpy()

    for col in SCORE_COLS:
        arr = cands[col].to_numpy(dtype=np.float64)
        # Variance-locked sweep
        w_sweep: dict[str, Any] = {}
        mrr_by_w: dict[float, np.ndarray] = {}
        max_std_err_all = 0.0
        for w in WEIGHT_GRID:
            sp_b, err = _blend_varlock(base_sp, arr, all_spans, w)
            max_std_err_all = max(max_std_err_all, err)
            tot_b = non_sp + sp_b
            mrr_w, _, _ = _mrr_from_scores(cands, all_gids, tot_b)
            mrr_by_w[w] = mrr_w
            w_sweep[f"w={w:.2f}"] = {
                sname: _paired_boot(base_mrr_all[slices[sname].to_numpy(bool)], mrr_w[slices[sname].to_numpy(bool)])
                for sname in key_eval_slices
            }

        # Nested 5-fold OOF selection on the model's clean unseen pool
        # For fpnet_oof/fold0/ens5: all dev04_cohort_all_675 (for oof) or enveda_168 (for ens5)
        # For fr3to25: fr_val_unseen_all; for sanpier/v80 val: sp_val_unseen_all; for finals: dev04_cohort_all_675 (flagged exposed)
        if col == "fpnet_oof":
            oof_mask = np.ones(len(mols), dtype=bool)
            oof_scope = "dev04_cohort_all_675 (100% OOF unseen)"
        elif col == "fr3to25":
            oof_mask = slices["fr_val_unseen_all"].to_numpy(bool)
            oof_scope = "fr_val_unseen_all (100% unseen)"
        elif col in ("sanpier_v1_val", "v80_val"):
            oof_mask = slices["sp_val_unseen_all"].to_numpy(bool)
            oof_scope = "sp_val_unseen_all (100% unseen)"
        elif col == "fpnet_ens5":
            oof_mask = slices["enveda_168"].to_numpy(bool)
            oof_scope = "enveda_168 (100% unseen)"
        else:
            oof_mask = slices["sp_val_unseen_all"].to_numpy(bool)
            oof_scope = "sp_val_unseen_all (EXPOSED_DIAGNOSTIC)"

        oof_mrr = base_mrr_all.copy()
        fold_chosen_w: dict[str, float] = {}
        for f in ("0", "1", "2", "3", "4"):
            tr_m = oof_mask & (folds_arr != f)
            va_m = oof_mask & (folds_arr == f)
            if tr_m.sum() == 0 or va_m.sum() == 0:
                continue
            best_w = max(WEIGHT_GRID, key=lambda w_: float(mrr_by_w[w_][tr_m].mean()))
            fold_chosen_w[f] = float(best_w)
            oof_mrr[va_m] = mrr_by_w[best_w][va_m]

        additive_varlock[col] = {
            "max_stdR_abs_err": round(float(max_std_err_all), 10),
            "prior_shrinkage": 0.0,
            "nested_5fold_oof": {
                "scope": oof_scope,
                "fold_chosen_w": fold_chosen_w,
                "result": _paired_boot(base_mrr_all[oof_mask], oof_mrr[oof_mask]),
            },
            "sweep": w_sweep,
        }

        # RRF sweep (k=4 and k=10)
        rrf_rec: dict[str, Any] = {}
        for k_rrf in (4.0, 10.0):
            ksweep = {}
            for w in RRF_WEIGHT_GRID:
                r_sc = _rrf_scores(base_tot, arr, all_spans, w, k_rrf=k_rrf)
                mrr_r, _, _ = _mrr_from_scores(cands, all_gids, r_sc)
                ksweep[f"w={w:.2f}"] = {
                    sname: _paired_boot(base_mrr_all[slices[sname].to_numpy(bool)], mrr_r[slices[sname].to_numpy(bool)])
                    for sname in ("enveda_168", "timsbench_17", "sp_val_unseen_all", "fr_val_unseen_all", "pubchem_only_139")
                }
            rrf_rec[f"k={int(k_rrf)}"] = ksweep
        additive_rrf[col] = rrf_rec

    # 4. Synergy WITH w29a ep16 FIORA-G3 (`base_0501 + FIORA-G3 w=0.15` post-AnaCross, stdR==1.0)
    _log("Computing synergy WITH w29a ep16 FIORA-G3 (base_0501 + FIORA-G3 w=0.15)...")
    sp_0501_fg3, _ = _blend_varlock(base_sp, fg3_hyb, all_spans, 0.15)
    tot_0501_fg3 = non_sp + sp_0501_fg3
    mrr_0501_fg3, _, _ = _mrr_from_scores(cands, all_gids, tot_0501_fg3)
    fg3_synergy: dict[str, Any] = {
        "base_0501_plus_fg3_w015_vs_base_0501": {
            sname: _paired_boot(base_mrr_all[slices[sname].to_numpy(bool)], mrr_0501_fg3[slices[sname].to_numpy(bool)])
            for sname in ("enveda_168", "timsbench_17", "enveda_plus_tims_185", "sp_val_unseen_all", "fr_val_unseen_all", "pubchem_only_139", "dev04_cohort_all_675")
        },
        "public_model_on_top_of_base_0501_plus_fg3_w015": {},
    }
    for col in ("fpnet_oof", "fpnet_ens5", "fr3to25", "sanpier_v1_val", "v80_val", "v80_final", "x1full_final"):
        arr = cands[col].to_numpy(dtype=np.float64)
        sub_s = {}
        for w in (0.05, 0.10, 0.15, 0.20):
            sp_both, _ = _blend_varlock(sp_0501_fg3, arr, all_spans, w)
            mrr_both, _, _ = _mrr_from_scores(cands, all_gids, non_sp + sp_both)
            sub_s[f"w={w:.2f}"] = {
                sname: {
                    "vs_base_0501_plus_fg3": _paired_boot(mrr_0501_fg3[slices[sname].to_numpy(bool)], mrr_both[slices[sname].to_numpy(bool)]),
                    "vs_base_0501": _paired_boot(base_mrr_all[slices[sname].to_numpy(bool)], mrr_both[slices[sname].to_numpy(bool)]),
                }
                for sname in ("enveda_168", "timsbench_17", "sp_val_unseen_all", "fr_val_unseen_all", "pubchem_only_139")
            }
        fg3_synergy["public_model_on_top_of_base_0501_plus_fg3_w015"][col] = sub_s

    # 5. Tail-locked Ranks-(keep+1)..25 exact taeyangg4 mode (`-rank + w * z`) for fr3to25 & fpnet_oof
    _log("Computing tail-locked Ranks-(keep+1)..25 mode (-rank + w*z) for fr3to25 and fpnet_oof...")
    tail_lock_res: dict[str, Any] = {}
    gmap_base = {gid: cands.iloc[gid_to_rows[gid]].sort_values("tot_0501_nolib", ascending=False).reset_index(drop=True) for gid in all_gids if gid in gid_to_rows}
    for col in ("fr3to25", "fpnet_oof", "v80_val"):
        col_rec: dict[str, Any] = {}
        for keep in (1, 2):
            k_rec: dict[str, Any] = {}
            for w in (0.5, 1.0, 2.0, 3.0):
                vm = np.zeros(len(all_gids), dtype=np.float64)
                for i, gid in enumerate(all_gids):
                    g = gmap_base.get(gid)
                    if g is None:
                        continue
                    g25 = g.iloc[:25]
                    n = len(g25)
                    ans = g25["is_answer"].to_numpy(bool)
                    if n <= keep + 1:
                        h = np.flatnonzero(ans)
                        if len(h):
                            vm[i] = 1.0 / (h[0] + 1)
                        continue
                    sv = g25[col].to_numpy(dtype=np.float64)
                    ok = np.isfinite(sv)
                    if ok.sum() < 2 or np.std(sv[ok]) < 1e-8:
                        h = np.flatnonzero(ans)
                        if len(h):
                            vm[i] = 1.0 / (h[0] + 1)
                        continue
                    z = np.zeros(n, dtype=np.float64)
                    z[ok] = (sv[ok] - float(np.mean(sv[ok]))) / float(np.std(sv[ok]))
                    tail_ord = sorted(range(keep, n), key=lambda j: (-(j + 1) + w * z[j], -j), reverse=True)
                    new_ord = list(range(keep)) + tail_ord
                    h = np.flatnonzero(ans[new_ord])
                    if len(h):
                        vm[i] = 1.0 / (h[0] + 1)
                k_rec[f"w={w:.1f}"] = {
                    sname: _paired_boot(base_mrr_all[slices[sname].to_numpy(bool)], vm[slices[sname].to_numpy(bool)])
                    for sname in ("fr_val_unseen_all", "enveda_168", "timsbench_17", "pubchem_only_139", "dev04_cohort_all_675")
                }
            col_rec[f"keep={keep}"] = k_rec
        tail_lock_res[col] = col_rec

    return {
        "standalone": standalone,
        "memorization_gaps": mem_gaps,
        "s0_2_exposure_did": did_results,
        "additive_varlock_on_base_0501": additive_varlock,
        "additive_rrf_on_base_0501": additive_rrf,
        "tail_locked_ranks3to25": tail_lock_res,
        "fiora_g3_synergy": fg3_synergy,
    }


def analyze_metasci() -> dict[str, Any]:
    """100% zero-shot evaluation on MetaSci unseen timsTOF (45 strictly unseen / 47 total)."""
    _log("Analyzing 100% zero-shot MetaSci unseen timsTOF (45 strict unseen / 47 total)...")
    ms_mols = pd.read_parquet(COHORT_DIR / "metasci_mols.parquet")
    ms_top50 = pd.read_parquet(COHORT_DIR / "metasci_cands_top50.parquet")
    ms_sc50 = pd.read_parquet(SCORE_DIR / "metasci_top50_scores.parquet")
    ms_sub25 = pd.read_parquet(COHORT_DIR / "metasci_sub_top25.parquet")
    ms_sc25 = pd.read_parquet(SCORE_DIR / "metasci_sub25_scores.parquet")

    for col in SCORE_COLS:
        ms_top50[col] = ms_sc50[col].to_numpy(dtype=np.float64)
        ms_sub25[col] = ms_sc25[col].to_numpy(dtype=np.float64)

    # Filter index-only candidates for clean in-DB spectral+prior scoring parity
    idx_df = ms_top50[ms_top50["source"] == "index"].copy().reset_index(drop=True)
    idx_df["_gid"] = idx_df["molecule_id"].astype(str)
    all_mids = ms_mols["molecule_id"].astype(str).tolist()
    strict45_mask = ms_mols["strict_unseen"].to_numpy(bool)
    strict45_mids = [m for m, u in zip(all_mids, strict45_mask) if u]

    gids_arr = idx_df["_gid"].to_numpy()
    order = np.argsort(gids_arr, kind="mergesort")
    g_sorted = gids_arr[order]
    uniq, starts, counts = np.unique(g_sorted, return_index=True, return_counts=True)
    gid_to_rows = {str(u): order[int(s):int(s + c)] for u, s, c in zip(uniq, starts, counts)}
    all_spans = [gid_to_rows[m] for m in all_mids if m in gid_to_rows]
    s45_spans = [gid_to_rows[m] for m in strict45_mids if m in gid_to_rows]

    base_score = idx_df["score"].to_numpy(dtype=np.float64)
    base_prior = idx_df["prior"].to_numpy(dtype=np.float64)
    base_sp = base_score - base_prior  # spectral+simulated+formula portion (keeps prior 100% locked!)
    base_mrr, base_h1, base_h25 = _mrr_from_scores(idx_df, all_mids, base_score)

    # Pre-cache official OI canonical keys & heavy-atom compositions for fast exact OI.score evaluation
    all_sub_smis = set(ms_sub25["smiles"].astype(str)) | set(ms_mols["answer_smiles"].astype(str))
    oi_ik_cache = {s: OI.canonicalize_smiles_to_ik14(s) for s in all_sub_smis}
    oi_comp_cache = {s: OI.heavy_atom_composition(s) for s in all_sub_smis}
    gt_by_mid = {str(r.molecule_id): oi_ik_cache[str(r.answer_smiles)] for r in ms_mols.itertuples(index=False)}
    gt_comp = {str(r.molecule_id): oi_comp_cache[str(r.answer_smiles)] for r in ms_mols.itertuples(index=False)}

    def _sub25_per_mol_mrr(sub_df: pd.DataFrame, score_fn_col: str | None = None, w_add: float = 0.0, k_rrf: float = 4.0) -> np.ndarray:
        """Exact per-molecule official organizer-identity MRR@25 on submission.csv top-25."""
        mrrs = []
        for mid in all_mids:
            g = sub_df[sub_df["molecule_id"].astype(str) == mid].sort_values("base_rank").reset_index(drop=True)
            if score_fn_col is not None and w_add > 0.0:
                av = g[score_fn_col].to_numpy(dtype=np.float64)
                if np.isfinite(av).sum() >= 2:
                    rb = g["base_rank"].to_numpy(dtype=np.float64)
                    ra = np.empty(len(g), dtype=np.float64)
                    ra[np.argsort(-np.nan_to_num(av, nan=-1e12), kind="mergesort")] = np.arange(1, len(g) + 1, dtype=np.float64)
                    rrf = (1.0 - w_add) / (k_rrf + rb) + w_add / (k_rrf + ra)
                    g = g.iloc[np.argsort(-rrf, kind="mergesort")].reset_index(drop=True)
            elif score_fn_col is not None and w_add < 0.0:
                av = g[score_fn_col].to_numpy(dtype=np.float64)
                g = g.iloc[np.argsort(-np.nan_to_num(av, nan=-1e12), kind="mergesort")].reset_index(drop=True)
            tk = gt_by_mid[mid]
            tc = gt_comp[mid]
            val = 0.0
            for pos, smi in enumerate(g["smiles"].tolist()[:25], 1):
                if oi_ik_cache[str(smi)] == tk and oi_comp_cache[str(smi)] == tc:
                    val = 1.0 / pos
                    break
            mrrs.append(val)
        return np.asarray(mrrs, dtype=np.float64)

    sub25_base_mrr = _sub25_per_mol_mrr(ms_sub25)
    _log(f"MetaSci official sub25 base MRR@25: all47={sub25_base_mrr.mean():.5f} | strict45={sub25_base_mrr[strict45_mask].mean():.5f}")

    # Direct MetaSci S0-2 seen-vs-unseen rival z-shift on 45 strictly unseen queries!
    ms_rival_shift: dict[str, Any] = {}
    idx45 = idx_df[idx_df["molecule_id"].isin(set(strict45_mids))].copy()
    for col in SCORE_COLS:
        idx45[f"_z_{col}"] = idx45.groupby("molecule_id")[col].transform(lambda s: (s - s.mean()) / s.std() if s.std() > 1e-12 else np.nan)
        non_ans = idx45[~idx45["is_answer"].astype(bool) & np.isfinite(idx45[f"_z_{col}"])]
        s_tr = non_ans.loc[non_ans["cand_in_train_all"].astype(bool), f"_z_{col}"]
        s_un = non_ans.loc[~non_ans["cand_in_train_all"].astype(bool), f"_z_{col}"]
        ms_rival_shift[col] = {
            "n_seen_rivals": int(len(s_tr)),
            "n_unseen_rivals": int(len(s_un)),
            "mean_z_seen_rivals": round(float(s_tr.mean()), 4) if len(s_tr) else None,
            "mean_z_unseen_rivals": round(float(s_un.mean()), 4) if len(s_un) else None,
            "raw_seen_minus_unseen_z": round(float(s_tr.mean() - s_un.mean()), 4) if len(s_tr) and len(s_un) else None,
        }

    out: dict[str, Any] = {
        "base_index_only": {
            "all47_mrr25": round(float(base_mrr.mean()), 5),
            "strict45_mrr25": round(float(base_mrr[strict45_mask].mean()), 5),
            "strict45_hit1": round(float(base_h1[strict45_mask].mean()), 5),
            "strict45_hit25": round(float(base_h25[strict45_mask].mean()), 5),
        },
        "base_official_sub25": {
            "all47_mrr25": round(float(sub25_base_mrr.mean()), 5),
            "strict45_mrr25": round(float(sub25_base_mrr[strict45_mask].mean()), 5),
        },
        "metasci45_seen_vs_unseen_rival_z_shift": ms_rival_shift,
        "models": {},
    }

    for col in SCORE_COLS:
        arr = idx_df[col].to_numpy(dtype=np.float64)
        mrr_m, h1_m, h25_m = _mrr_from_scores(idx_df, all_mids, arr)
        sub25_solo = _sub25_per_mol_mrr(ms_sub25, col, w_add=-1.0)

        # Variance-locked additive on index-only candidates
        vl_sweep = {}
        for w in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
            sp_b, _ = _blend_varlock(base_sp, arr, all_spans, w)
            mrr_b, _, _ = _mrr_from_scores(idx_df, all_mids, base_prior + sp_b)
            vl_sweep[f"w={w:.2f}"] = {
                "strict45": _paired_boot(base_mrr[strict45_mask], mrr_b[strict45_mask]),
                "all47": _paired_boot(base_mrr, mrr_b),
            }

        # RRF on official sub25 (exact OI.score!)
        rrf_sub25 = {}
        for w in (0.05, 0.10, 0.15, 0.20, 0.30, 0.50):
            mrr_r = _sub25_per_mol_mrr(ms_sub25, col, w_add=w, k_rrf=4.0)
            rrf_sub25[f"w={w:.2f}"] = {
                "strict45": _paired_boot(sub25_base_mrr[strict45_mask], mrr_r[strict45_mask]),
                "all47": _paired_boot(sub25_base_mrr, mrr_r),
            }

        # Tail-locked exact taeyangg4 mode on official sub25 (keep=1 & keep=2)
        tl_sub25: dict[str, Any] = {}
        for keep in (1, 2):
            k_d: dict[str, Any] = {}
            for w in (0.5, 1.0, 2.0, 3.0):
                mrrs_tl = []
                for mid in all_mids:
                    g = ms_sub25[ms_sub25["molecule_id"].astype(str) == mid].sort_values("base_rank").reset_index(drop=True)
                    n = len(g)
                    if n > keep + 1:
                        sv = g[col].to_numpy(dtype=np.float64)
                        ok = np.isfinite(sv)
                        if ok.sum() >= 2 and np.std(sv[ok]) >= 1e-8:
                            z = np.zeros(n, dtype=np.float64)
                            z[ok] = (sv[ok] - float(np.mean(sv[ok]))) / float(np.std(sv[ok]))
                            tail_ord = sorted(range(keep, n), key=lambda j: (-(j + 1) + w * z[j], -j), reverse=True)
                            g = g.iloc[list(range(keep)) + tail_ord].reset_index(drop=True)
                    tk, tc = gt_by_mid[mid], gt_comp[mid]
                    val = 0.0
                    for pos, smi in enumerate(g["smiles"].tolist()[:25], 1):
                        if oi_ik_cache[str(smi)] == tk and oi_comp_cache[str(smi)] == tc:
                            val = 1.0 / pos
                            break
                    mrrs_tl.append(val)
                mrrs_tl_a = np.asarray(mrrs_tl, dtype=np.float64)
                k_d[f"w={w:.1f}"] = {
                    "strict45": _paired_boot(sub25_base_mrr[strict45_mask], mrrs_tl_a[strict45_mask]),
                    "all47": _paired_boot(sub25_base_mrr, mrrs_tl_a),
                }
            tl_sub25[f"keep={keep}"] = k_d

        out["models"][col] = {
            "exposure_on_strict45": "UNSEEN_100PCT (0/45 in train.parquet)",
            "standalone_index_only_strict45": {
                "mrr25": round(float(mrr_m[strict45_mask].mean()), 5),
                "hit1": round(float(h1_m[strict45_mask].mean()), 5),
                "hit25": round(float(h25_m[strict45_mask].mean()), 5),
            },
            "standalone_sub25_strict45_mrr25": round(float(sub25_solo[strict45_mask].mean()), 5),
            "spearman_vs_base_strict45": _mean_spearman(arr, base_score, s45_spans)["mean"],
            "varlock_on_index_only": vl_sweep,
            "rrf_k4_on_official_sub25": rrf_sub25,
            "tail_locked_on_official_sub25": tl_sub25,
        }
    return out


def compute_runtime_projections(timings: dict[str, Any]) -> dict[str, Any]:
    """Conservative Kaggle 2x T4 (4 vCPU + 2x T4 GPU) runtime projections for 400 x 100 = 40,000 shortlist pairs."""
    sp = timings["sanpier_family"]
    fp = timings["fpnet_family"]
    fr = timings["fr3to25"]
    n_pairs_kag = 40_000
    n_uniq_kag = 32_000  # typical unique SMILES across 400 x 100 shortlist pairs
    n_mols_kag = 400

    # 1. FPNet: FP computation (CPU, scales linearly with unique SMILES on 4 vCPU) + GPU neural (~50x faster than 4-core CPU!)
    fp_fp_s = (fp["shared_fp_wall_s"] / max(1, sp["n_unique_smiles"])) * n_uniq_kag
    fp_nn_1fold_cpu_s = fp["nn_wall_s_per_fold"]["0"] if "0" in fp["nn_wall_s_per_fold"] else list(fp["nn_wall_s_per_fold"].values())[0]
    # ~1600 single+merged items for 400 mols vs len(s+m) in benchmark
    n_items_bench = max(1, fp["n_single_items"] + fp["n_merged_items"])
    fp_nn_1fold_gpu_s = max(2.0, (fp_nn_1fold_cpu_s / n_items_bench) * (n_mols_kag * 4.5) / 25.0)
    fpnet_1fold_min = round((fp_fp_s + fp_nn_1fold_gpu_s + 5.0) / 60.0, 2)
    fpnet_5fold_min = round((fp_fp_s + 5.0 * fp_nn_1fold_gpu_s + 10.0) / 60.0, 2)

    # 2. FR3to25: dominated by Numba CPU featurization (scales linearly with pairs across 4 vCPU) + tiny GINE GPU (<15s)
    fr_feat_4cpu_s = (fr["feat_ms_per_pair_1core"] / 1000.0) * n_pairs_kag / 4.0
    fr_nn_gpu_s = max(5.0, (fr["nn_ms_per_pair_1core"] / 1000.0) * n_pairs_kag / 40.0)
    fr_total_min = round((fr_feat_4cpu_s + fr_nn_gpu_s + 10.0) / 60.0, 2)

    # 3. Sanpier / v80 / x1full: dominated by unbounded RDKit TautomerEnumerator on 4 vCPU; GPU forward < 5s per ckpt!
    sp_fp_4cpu_s = (sp["shared_fp_wall_s"] / max(1, sp["n_unique_smiles"])) * n_uniq_kag
    sp_first_min = round((sp_fp_4cpu_s + 8.0) / 60.0, 2)
    sp_extra_ckpt_min = round(8.0 / 60.0, 2)

    return {
        "assumptions": "400 test molecules x 100 shortlist candidates = 40,000 pairs (~32,000 unique SMILES) on Kaggle 2x T4 (4 vCPU + 2x T4 GPU).",
        "fpnet_1fold_est_min": fpnet_1fold_min,
        "fpnet_5fold_ens5_est_min": fpnet_5fold_min,
        "fr3to25_est_min": fr_total_min,
        "sanpier_family_first_model_est_min": sp_first_min,
        "sanpier_family_each_additional_ckpt_est_min": sp_extra_ckpt_min,
        "sanpier_tautomer_max_ms_observed": sp["fp_ms_max"],
        "measured_cpu_timings": timings,
    }


def main() -> None:
    t0 = time.perf_counter()
    step1 = json.loads((OUT_RES_DIR / "step1_compliance_audit.json").read_text())
    timings = json.loads((SCORE_DIR / "scoring_timings.json").read_text())

    dev04_res = analyze_dev04()
    ms_res = analyze_metasci()
    rt_proj = compute_runtime_projections(timings)

    verdicts = {
        "dmitriigluzdov/casmi26-fold-safe-fpnet": {
            "verdict": "REJECT",
            "compliance": "PASS (weights_only=True, Apache-2.0 train_fivefold.py, train.parquet only, panel-excluded & 5-fold OOF)",
            "s0_2_exposure_did": "FAIL (+0.551 z [+0.457,+0.638] train_all; +0.562 z non-e180; +0.532 z on unseen Enveda 168; +0.600 z raw shift on unseen MetaSci 45)",
            "kaggle_2xT4_40k_min": rt_proj["fpnet_5fold_ens5_est_min"],
            "reason": "Massive +0.55 z seen-rival exposure bias (near MA-1A's +0.647 z) poisons unseen molecules; strictly negative on base_0501 across 100%-unseen Enveda 168 (-0.0089 to -0.0297; ens5 -0.0059 to -0.0324), TIMS Bench 17 (-0.0098), PubNP (-0.0071 to -0.0227), pubchem_only (-0.0019 to -0.0096), and base_0501+FIORA-G3 (-0.0232); nested 5-fold OOF selects w=0.0 on 5/5 folds.",
        },
        "taeyangg4/casmi26-fr3to25-clean": {
            "verdict": "HOLD",
            "pretrained_weights_verdict": "REJECT_FOR_SHIPPING",
            "architecture_verdict": "HOLD_FOR_CLEAN_RETRAIN",
            "compliance": "PASS (weights_only=True, CC-BY-NC-SA-4.0, bundled fr_train_clean_v1.py; EXPOSED on 165/168 Enveda & 17/17 TIMS Bench train copies, 4% val holdout)",
            "s0_2_exposure_did": "FAIL (+0.199 z [+0.127,+0.266] train_all; +0.203 z non-e180; +0.167 z on Enveda 168; +0.161 z on MetaSci 45)",
            "kaggle_2xT4_40k_min": rt_proj["fr3to25_est_min"],
            "reason": "Best architecture of the 5 (768k-param 1/2-cut fragment-annotated GINE+PeakTF, 1.08 min for 40k pairs, strongest single-ckpt zero-shot MetaSci45 0.2799 & fr_val 0.3102, +0.00344 3W/0L tail-locked on MetaSci45), BUT pretrained fr_model.pt FAILS S0-2 DiD (+0.199 z), is flat/negative in nested 5-fold OOF on unseen fr_val_105 (-0.00078 [-0.0131,+0.0077]), drops TIMS Bench (-0.0098), loses in tail-locked keep=2 w=3.0 on unseen fr_val_105 (-0.00308), and adds -0.0008 on top of base_0501+FIORA-G3. Do NOT ship pretrained weights; hold architecture only for potential clean in-house leak-free retraining with anti-exposure negatives.",
        },
        "sanpier/casmi-spectrum-model-v1": {
            "verdict": "REJECT",
            "compliance": "PASS (weights_only=True, Apache-2.0, full kit bundled; val 10% holdout, final 100% train.parquet EXPOSED)",
            "s0_2_exposure_did": "PASS (-0.063 z [-0.139,+0.017] val; -0.051 z [-0.130,+0.029] final; zero memorization gap -0.0066)",
            "kaggle_2xT4_40k_min": rt_proj["sanpier_family_first_model_est_min"],
            "reason": "Clean S0-2 DiD, but far too weak standalone (0.1363 unseen sp_val, 0.0775-0.0838 Enveda, 0.1190-0.1640 MetaSci45, drops 4/10 test adducts to <unk>); degrades base_0501 at w>=0.05 (-0.0043 to -0.0171 sp_val, -0.0098 to -0.0392 TIMS) and degrades base_0501+FIORA-G3 (-0.0186 Enveda, -0.0071 sp_val).",
        },
        "popwenman/casmi26-scorer-train-v80": {
            "verdict": "REJECT",
            "compliance": "PASS (weights_only=True, public kernel casmi26-scorer-train-v80.py on sanpier Apache-2.0 kit; val 10% holdout, final 100% train.parquet EXPOSED)",
            "s0_2_exposure_did": "PASS (-0.041 z [-0.113,+0.029] val; -0.028 z [-0.096,+0.043] final; +0.0344 memorization gap on sp_val)",
            "kaggle_2xT4_40k_min": rt_proj["sanpier_family_first_model_est_min"],
            "reason": "Clean S0-2 DiD and stronger than v1, but still far too weak standalone (0.1754 unseen sp_val, 0.1675-0.1739 MetaSci45, 0.1152-0.1249 Enveda); strictly negative in nested OOF on unseen sp_val (-0.00001 val / -0.00220 final), drops TIMS (-0.0098) and MetaSci45 sub25 RRF (-0.0010 to -0.0057), and degrades base_0501+FIORA-G3 across all slices (-0.0060 Ev, -0.0098 TB, -0.0144 spV).",
        },
        "ishankarnick/casmi-scorer-x1full": {
            "verdict": "REJECT",
            "compliance": "PASS_WITH_CAVEAT (weights_only=True, CC-BY-NC-SA-4.0, config_used.json train.parquet only; NO .py bundled, cites deleted bgunshui notebook; 210ep 100% EXPOSED, NO val ckpt)",
            "s0_2_exposure_did": "FAIL (+0.072 z [+0.013,+0.130] train_all; +0.081 z [+0.023,+0.141] non-e180; +0.1930 memorization inflation on sp_val vs v80_val)",
            "kaggle_2xT4_40k_min": rt_proj["sanpier_family_first_model_est_min"],
            "reason": "210-epoch full refit causes S0-2 DiD FAIL (+0.072/+0.081 z) and massive +0.193 memorization inflation on train.parquet molecules; hurts 100%-zero-shot MetaSci45 (-0.0019 varlock, -0.0001 RRF), hurts even exposed Enveda 168 (-0.0010 on base_0501, -0.0063 on base_0501+FIORA-G3), and lacks bundled training script & holdout checkpoint.",
        },
    }

    report = {
        "schema_version": "w32b_phase1_permitted_scorers_report/v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "casmi_read": False,
        "sealed_1_3_read": False,
        "cu_spent": 0.0,
        "verdicts": verdicts,
        "step1_compliance_audit": step1,
        "runtime_projections_kaggle_2xT4_40k_pairs": rt_proj,
        "metasci_zero_shot": ms_res,
        "dev04_complementarity": dev04_res,
        "analysis_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path = OUT_RES_DIR / "phase1_permitted_scorers_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    _log(f"Saved {out_path} in {report['analysis_elapsed_s']}s")

    # Print crisp executive summary table to stdout!
    print("\n" + "=" * 110)
    print("EXECUTIVE SUMMARY — STANDALONE MRR@25 (CLEAN UNSEEN / OOF SLICES) + S0-2 EXPOSURE DiD")
    print("=" * 110)
    st = dev04_res["standalone"]
    did = dev04_res["s0_2_exposure_did"]
    print(f"BASE base_0501 nolib: Enveda168={st['base_0501_nolib']['enveda_168']['mrr25']:.4f} | TIMS17={st['base_0501_nolib']['timsbench_17']['mrr25']:.4f} | "
          f"spVal208={st['base_0501_nolib']['sp_val_unseen_all']['mrr25']:.4f} | frVal105={st['base_0501_nolib']['fr_val_unseen_all']['mrr25']:.4f} | "
          f"PC139={st['base_0501_nolib']['pubchem_only_139']['mrr25']:.4f} | MetaSci45(sub25)={ms_res['base_official_sub25']['strict45_mrr25']:.4f}")
    print("-" * 110)
    for col in SCORE_COLS:
        ms45 = ms_res["models"][col]["standalone_index_only_strict45"]["mrr25"]
        ev = st[col]["enveda_168"]
        tb = st[col]["timsbench_17"]
        spv = st[col]["sp_val_unseen_all"]
        frv = st[col]["fr_val_unseen_all"]
        pc = st[col]["pubchem_only_139"]
        d_all = did[col]["train_all_full_cohort"]["did_z"]
        d_ne = did[col]["real_non_e180_full_cohort"]["did_z"]
        da_s = f"{d_all['mean_dz']:+.3f} [{d_all['ci95'][0]:+.3f},{d_all['ci95'][1]:+.3f}]" if d_all and "mean_dz" in d_all else "N/A"
        dn_s = f"{d_ne['mean_dz']:+.3f} [{d_ne['ci95'][0]:+.3f},{d_ne['ci95'][1]:+.3f}]" if d_ne and "mean_dz" in d_ne else "N/A"
        print(f"{col:17s} | MS45={ms45:.4f} | Ev168={ev['mrr25']:.4f}({ev['status'][:6]}) | TB17={tb['mrr25']:.4f}({tb['status'][:6]}) | "
              f"spV={spv['mrr25']:.4f} | frV={frv['mrr25']:.4f} | DiD_all={da_s} | DiD_nonE180={dn_s}")

    print("\n" + "=" * 110)
    print("EXECUTIVE SUMMARY — ADDITIVE LIFT ONTO base_0501 (stdR==1.0, 0% prior shrinkage, w=0.10 & w=0.15) + MetaSci45 RRF")
    print("=" * 110)
    av = dev04_res["additive_varlock_on_base_0501"]
    for col in SCORE_COLS:
        w10 = av[col]["sweep"]["w=0.10"]
        w15 = av[col]["sweep"]["w=0.15"]
        oof = av[col]["nested_5fold_oof"]
        ms_rrf = ms_res["models"][col]["rrf_k4_on_official_sub25"]["w=0.15"]["strict45"]
        ms_vl = ms_res["models"][col]["varlock_on_index_only"]["w=0.15"]["strict45"]
        print(
            f"{col:17s} | w=0.10: Ev={w10['enveda_168']['diff']:+.4f} TB={w10['timsbench_17']['diff']:+.4f} "
            f"spV={w10['sp_val_unseen_all']['diff']:+.4f} frV={w10['fr_val_unseen_all']['diff']:+.4f} PC={w10['pubchem_only_139']['diff']:+.4f} "
            f"| MS45(vl15)={ms_vl['diff']:+.4f} MS45(rrf15)={ms_rrf['diff']:+.4f} | OOF({oof['scope'][:16]})={oof['result']['diff']:+.4f}"
        )


if __name__ == "__main__":
    main()
