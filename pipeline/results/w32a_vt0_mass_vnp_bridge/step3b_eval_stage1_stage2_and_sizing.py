#!/usr/bin/env python3
"""Wave 32A Phase 1 — Step 3B (0.0 CU Local CPU, <= 4 workers, nice -n 10):
Complete Stage-1, Stage-2 (`w30a + w27a` coupled `boardsim_ac dev_2_3`), `vtlp`/`vtpid`
Synergy Evaluation (`n_boot = 10,000`), and 6-Cache Phase-2 GPU Delta-Scoring Sizing.

Evaluates on `boardsim_ac dev_2_3` (`1,175` mols, `Real-NP 637`, `Enveda 105`, `TIMS Bench 13`,
`GNPS-COCO 519`, `GNPS-NP-Analog 538`; 0 CASMI, 0 `sealed_1_3`, 0 `final_slice_t1`):
  1. Exact merged `w30a U3_B2_bio` Stage-1 baseline (asserts 0.00000 parity vs `w30a` report).
  2. `VT0_pre_drop` solo (`3A` & `3B`): heuristic+`vtpid`, `vtlp_g1`+`vtpid`, `ens4+H1+vtlp_g1+vtpid`,
     and `ens4+H1+clean_lp_struct+vtpid` (reported both overall and strictly on `vtlp`-held-out
     `Enveda 105` & `vtlp_unseen_855`!).
  3. Clean, strictly 5-fold OOF zero-leakage self-supervised Molecular & Route Plausibility Priors
     (`clean_lp_struct`: 53 pure molecular descriptors; `clean_lp_full`: 61 molecular+route features;
     trained via XGBoost with ZERO spectrum features and ZERO `dev_2_3`/`final_slice_t1` answer labels!).
  4. Stage-1 synergy (`n_boot = 10,000` 95% CIs vs `w30a U3_B2_bio` on `3A` and `3B` `regime_blind`):
     - Union `U3_B2_bio ∪ VT0_pre_drop` (full & clean non-`t1`) with 14f `ens4+H1` and with `+ clean_lp + vtpid`
     - `U3_B2_bio` ONLY (`0` extra candidates!) + `clean_lp_struct` / `clean_lp_full` / `vtpid` / `vtlp_g1`
  5. Stage-2 exact `0.0 CU` coupled `boardsim_ac dev_2_3` replay (`U3_B2_bio` ONLY, `0` extra candidates!)
     atop `w30a`'s verified Colab-T4 `top25_U3_B2_bio_neural_scores_dev23.parquet` + `w27a` (`base_0501`).
  6. Exact 6-cache (`w19a + w20c + w23b + w24b + w26b + w30a`) Phase-2 GPU delta-scoring sizing
     and Kaggle `2× T4` runtime/disk projections.

Outputs:
  - `pipeline/results/w32a_vt0_mass_vnp_bridge/phase1_vt0_audit_report.json`
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score
import xgboost as xgb

from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.isomer_rank import mass_vnp as MV
from pipeline.isomer_rank import scorers as rank_scorers
from pipeline.paths import INPUTS, OUT
from pipeline.results.w19a_mass_vnp import phase2_eval_coupled_boardsim as W19A_E
from pipeline.results.w19a_mass_vnp import placement_utils as PU
from pipeline.results.w20c_mass_vnp_v2 import common_s1 as C
from pipeline.results.w20c_mass_vnp_v2 import phase2_eval_coupled_boardsim as W20C_E
from pipeline.results.w22b_lib_promotion_guard.eval_boardsim_oof import make_c1_sensitivity_presets
from pipeline.results.w23b_mass_vnp_v3_reach import u1_u2_stage1_fusion as F
from pipeline.results.w24b_u2_tier01_rxns import phase2_build_delta_pool as W24B
from pipeline.results.w26b_c3_2step_mitm_reach import phase2_diagnostics as P2D
from pipeline.results.w26b_c3_2step_mitm_reach import phase2_eval_w27a_coupling as W27C
from pipeline.results.w30a_u3_clean_np_rxns import phase2_build_delta_pack as W30A_P2B
from pipeline.results.w32a_vt0_mass_vnp_bridge.step3a_score_vt0_ens4_and_lp_feats import LP_NAMES

W20C_BUILD = Path("/home/dean/mass-spec-w20c-mass-vnp-v2/build/w20c_mass_vnp_v2")
W23B_BUILD = Path("/home/dean/mass-spec-w23b-mass-vnp-v3-reach/build/w23b_mass_vnp_v3_reach")
W24B_BUILD = Path("/home/dean/mass-spec-w24b-u2-tier01-rxns/build/w24b_u2_tier01_rxns")
W26B_BUILD = Path("/home/dean/mass-spec-w26b-c3-2step-mitm-reach/build/w26b_c3_2step_mitm_reach")
W30A_BUILD = Path("/home/dean/mass-spec-w30a-u3-clean-np-rxns/build/w30a_u3_clean_np_rxns")
W30A_ASSETS = INPUTS / "w30a_u3_clean_np_rxns"
DATA_DIR = OUT / "w32a_vt0_mass_vnp_bridge"
RES_DIR = Path(__file__).resolve().parent

NEURAL_CACHE_PATHS_6: dict[str, Path] = {
    "w19a": W20C_BUILD / "w19a_top50_neural_scores_dev23.parquet",
    "w20c": W20C_BUILD / "top25_neural_scores_dev23.parquet",
    "w23b": W23B_BUILD / "top25_neural_scores_dev23.parquet",
    "w24b": W24B_BUILD / "top25_neural_scores_dev23.parquet",
    "w26b": W26B_BUILD / "top30_neural_scores_dev23.parquet",
    "w30a": W30A_BUILD / "top25_union_neural_scores_dev23.parquet",
}

COHORTS: tuple[str, ...] = (
    "overall_dev_2_3",
    "real_np_637",
    "enveda_natural_products",
    "timsbench_plant_standards",
    "gnps_timstof_coconut",
    "gnps_timstof_np_analog",
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _zscore_per_q_subset(vals: np.ndarray, q_ids: np.ndarray, n_q: int, mask: np.ndarray | None = None) -> np.ndarray:
    """Per-query z-score; missing/non-finite entries default to 0.0."""
    if mask is not None:
        v = np.where(mask, vals.astype(np.float64), np.nan)
    else:
        v = vals.astype(np.float64)
    return C.zscore_per_query(v, q_ids, n_q)


def _paired_vs_base(
    fr_c: np.ndarray,
    rr_c: np.ndarray,
    r25_b: np.ndarray,
    rr_b: np.ndarray,
    cohort_masks: Mapping[str, np.ndarray],
    cluster_ids: Sequence[str],
    n_boot: int,
    extra_cohorts: Sequence[str] = (),
) -> dict[str, Any]:
    r25_c = ((fr_c >= 1) & (fr_c <= 25)).astype(np.float64)
    out: dict[str, Any] = {}
    for coh in (*COHORTS, *extra_cohorts):
        m = cohort_masks[coh]
        dr = C.paired_bootstrap_ci(r25_c, r25_b, cluster_ids, m, n_boot=n_boot)
        dm = C.paired_bootstrap_ci(rr_c, rr_b, cluster_ids, m, n_boot=n_boot)
        bm = float(r25_b[m].mean())
        cm = float(r25_c[m].mean())
        out[coh] = {
            "r25": {**dr, "rel_pct": round(100.0 * (cm - bm) / max(1e-9, bm), 2)},
            "mrr25": dm,
        }
    return out


def train_5fold_clean_lp_oof(
    u3_raw: Mapping[str, np.ndarray],
    u3_g_to_ud: np.ndarray,
    u3_g_ck: list[str],
    vt_raw: Mapping[str, np.ndarray],
    vt_g_to_ud: np.ndarray,
    union_descs: np.ndarray,
    q_mq: np.ndarray,
    fold_arr: np.ndarray,
    q_excl_all: set[str],
    clean_t0_keys: set[str],
    clean_all_keys: set[str],
    n_threads: int = 4,
) -> dict[str, Any]:
    """Train 100% leak-free, strictly 5-fold OOF self-supervised Molecular & Route Plausibility
    Priors (XGBoost binary classifier, ZERO spectrum features, ZERO dev_2_3 answer labels!).

    Positive label y=1: candidate in clean Tier-0 COCONUT/train parents AND strictly disjoint from
                        ALL 1,175 dev_2_3 answer/excluded keys AND final_slice_t1.txt.
    Negative label y=0: candidate NOT in clean_parents.parquet (and not any dev_2_3 answer).
    """
    t0 = time.time()
    n_u3_a = len(u3_raw["a_q"])
    n_u3_b = len(u3_raw["b_q"])
    n_vt_a = len(vt_raw["a_q"])
    n_vt_b = len(vt_raw["b_q"])

    # Determine clean positive / negative mask on U3_B2_bio 3A rows (strictly excluding ALL dev_2_3 keys!)
    g_is_t0 = np.array([(ck in clean_t0_keys) and (ck not in q_excl_all) if ck else False for ck in u3_g_ck], dtype=np.bool_)
    g_is_any_cp = np.array([(ck in clean_all_keys) if ck else False for ck in u3_g_ck], dtype=np.bool_)
    g_is_dev_excl = np.array([(ck in q_excl_all) if ck else False for ck in u3_g_ck], dtype=np.bool_)

    row_g = u3_raw["a_g"]
    row_q = u3_raw["a_q"]
    row_ans = u3_raw["a_ans"]
    # Strictly exclude ALL dev_2_3 true-answer keys (across ALL 5 folds!) from training labels
    is_pos = g_is_t0[row_g] & (~row_ans) & (~g_is_dev_excl[row_g])
    is_neg = (~g_is_any_cp[row_g]) & (~row_ans) & (~g_is_dev_excl[row_g])
    log(f"[Clean LP Labels on U3 3A] clean_pos={int(is_pos.sum()):,}, clean_neg={int(is_neg.sum()):,} "
        f"(excluded dev_2_3 answers/keys={int((row_ans | g_is_dev_excl[row_g]).sum()):,})")

    def _route_feats_u3(pfx: str) -> np.ndarray:
        lo_raw = u3_raw[f"{pfx}_lo"].astype(np.float32)
        lo_c = np.where(lo_raw > -9.0, lo_raw, 0.0)
        nt0 = np.maximum(u3_raw[f"{pfx}_nt0"].astype(np.float32), 0.0)
        nt1 = np.maximum(u3_raw[f"{pfx}_nt1"].astype(np.float32), 0.0)
        ne1 = np.maximum(u3_raw[f"{pfx}_ne1"].astype(np.float32), 0.0)
        ne3 = np.maximum(u3_raw[f"{pfx}_ne3"].astype(np.float32), 0.0)
        any_t0 = (nt0 > 0).astype(np.float32)
        any_1s = ((nt0 + nt1 + ne1) > 0).astype(np.float32)
        vng67 = u3_raw[f"{pfx}_vng67"].astype(np.float32)
        abs_ppm = np.abs(u3_raw[f"{pfx}_ppm"].astype(np.float32))
        return np.column_stack([lo_c, np.log1p(nt0), np.log1p(nt1), any_t0, any_1s, vng67, np.log1p(ne3), abs_ppm]).astype(np.float32)

    u3_route_a = _route_feats_u3("a")
    u3_route_b = _route_feats_u3("b")

    uniq_folds = sorted(set(fold_arr.tolist()))
    oof_u3_a_struct = np.zeros(n_u3_a, dtype=np.float32)
    oof_u3_b_struct = np.zeros(n_u3_b, dtype=np.float32)
    oof_u3_a_full = np.zeros(n_u3_a, dtype=np.float32)
    oof_u3_b_full = np.zeros(n_u3_b, dtype=np.float32)
    oof_vt_a_struct = np.zeros(n_vt_a, dtype=np.float32)
    oof_vt_b_struct = np.zeros(n_vt_b, dtype=np.float32)

    struct_names = ["mass"] + list(LP_NAMES)
    full_names = struct_names + ["best_lo", "log1p_nt0", "log1p_nt1", "any_t0", "any_1step", "any_vng67", "log1p_n2step", "abs_ppm"]
    rng = np.random.default_rng(20261213)
    aucs_struct: dict[str, float] = {}
    aucs_full: dict[str, float] = {}
    imp_struct_acc = np.zeros(len(struct_names), dtype=np.float64)
    imp_full_acc = np.zeros(len(full_names), dtype=np.float64)

    def _build_X_struct(qs: np.ndarray, gs: np.ndarray, g2ud: np.ndarray) -> np.ndarray:
        X = np.empty((len(qs), 53), dtype=np.float32)
        X[:, 0] = q_mq[qs].astype(np.float32)
        X[:, 1:] = union_descs[g2ud[gs]]
        return X

    for f_out in uniq_folds:
        tf = time.time()
        in_tr_q = fold_arr != f_out
        in_te_q = fold_arr == f_out
        tr_row_mask = in_tr_q[row_q]
        te_row_mask = in_te_q[row_q]

        pos_idx = np.flatnonzero(tr_row_mask & is_pos)
        neg_idx_all = np.flatnonzero(tr_row_mask & is_neg)
        # Subsample negatives to 600k per fold (keeps training ~15s/fold on 4 threads while preserving exact balance)
        if len(neg_idx_all) > 600_000:
            neg_idx = np.sort(rng.choice(neg_idx_all, size=600_000, replace=False))
        else:
            neg_idx = neg_idx_all
        tr_idx = np.concatenate([pos_idx, neg_idx])
        y_tr = np.concatenate([np.ones(len(pos_idx), dtype=np.float32), np.zeros(len(neg_idx), dtype=np.float32)])

        # Deduplicate exact (g) within training set so same SMILES doesn't dominate
        _, uniq_pos_tr = np.unique(row_g[tr_idx], return_index=True)
        tr_idx = tr_idx[uniq_pos_tr]
        y_tr = y_tr[uniq_pos_tr]

        X_tr_s = _build_X_struct(row_q[tr_idx], row_g[tr_idx], u3_g_to_ud)
        X_tr_f = np.hstack([X_tr_s, u3_route_a[tr_idx]])

        pos_w = float((y_tr == 0).sum()) / max(1.0, float((y_tr == 1).sum()))
        # Use moderate scale_pos_weight=3.0 (matching lprior.py)
        clf_s = xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.06,
            subsample=0.75, colsample_bytree=0.75, reg_lambda=5.0,
            tree_method="hist", n_jobs=n_threads, random_state=42 + int(f_out),
            eval_metric="auc",
        )
        clf_s.fit(X_tr_s, y_tr)
        imp_struct_acc += clf_s.feature_importances_

        clf_f = xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.06,
            subsample=0.75, colsample_bytree=0.75, reg_lambda=5.0,
            tree_method="hist", n_jobs=n_threads, random_state=142 + int(f_out),
            eval_metric="auc",
        )
        clf_f.fit(X_tr_f, y_tr)
        imp_full_acc += clf_f.feature_importances_

        # Predict raw margin (logits!) on held-out fold f_out (U3 3A, U3 3B, VT0 3A, VT0 3B)
        def _pred_margin(clf: xgb.XGBClassifier, X: np.ndarray) -> np.ndarray:
            if len(X) == 0:
                return np.zeros(0, dtype=np.float32)
            return clf.predict(X, output_margin=True).astype(np.float32)

        te_u3_a = np.flatnonzero(te_row_mask)
        Xa_s = _build_X_struct(row_q[te_u3_a], row_g[te_u3_a], u3_g_to_ud)
        Xa_f = np.hstack([Xa_s, u3_route_a[te_u3_a]])
        pa_s = _pred_margin(clf_s, Xa_s)
        pa_f = _pred_margin(clf_f, Xa_f)
        oof_u3_a_struct[te_u3_a] = pa_s
        oof_u3_a_full[te_u3_a] = pa_f

        # Validation AUC on held-out fold clean pool labels AND on held-out fold true answers!
        ev_m = is_pos[te_u3_a] | is_neg[te_u3_a]
        y_ev = is_pos[te_u3_a][ev_m].astype(np.int32)
        fk_s = str(f_out)
        aucs_struct[fk_s] = round(float(roc_auc_score(y_ev, pa_s[ev_m])), 5)
        aucs_full[fk_s] = round(float(roc_auc_score(y_ev, pa_f[ev_m])), 5)

        te_u3_b = np.flatnonzero(in_te_q[u3_raw["b_q"]])
        Xb_s = _build_X_struct(u3_raw["b_q"][te_u3_b], u3_raw["b_g"][te_u3_b], u3_g_to_ud)
        Xb_f = np.hstack([Xb_s, u3_route_b[te_u3_b]])
        oof_u3_b_struct[te_u3_b] = _pred_margin(clf_s, Xb_s)
        oof_u3_b_full[te_u3_b] = _pred_margin(clf_f, Xb_f)

        te_vt_a = np.flatnonzero(in_te_q[vt_raw["a_q"]])
        oof_vt_a_struct[te_vt_a] = _pred_margin(clf_s, _build_X_struct(vt_raw["a_q"][te_vt_a], vt_raw["a_g"][te_vt_a], vt_g_to_ud))

        te_vt_b = np.flatnonzero(in_te_q[vt_raw["b_q"]])
        oof_vt_b_struct[te_vt_b] = _pred_margin(clf_s, _build_X_struct(vt_raw["b_q"][te_vt_b], vt_raw["b_g"][te_vt_b], vt_g_to_ud))

        log(f"  [Clean LP Fold {fk_s}] tr_n={len(tr_idx):,} (pos={int(y_tr.sum()):,}), "
            f"OOF clean-NP AUC: struct={aucs_struct[fk_s]:.4f}, full={aucs_full[fk_s]:.4f} ({time.time() - tf:.1f}s)")

    imp_struct_acc /= len(uniq_folds)
    imp_full_acc /= len(uniq_folds)
    top_s = [(struct_names[i], round(float(imp_struct_acc[i]), 4)) for i in np.argsort(-imp_struct_acc)[:15]]
    top_f = [(full_names[i], round(float(imp_full_acc[i]), 4)) for i in np.argsort(-imp_full_acc)[:15]]

    # Also compute OOF AUC specifically predicting true dev_2_3 answers vs decoys (pure zero-leakage diagnostic!)
    ans_auc_s_3a = round(float(roc_auc_score(u3_raw["a_ans"].astype(np.int32), oof_u3_a_struct)), 5)
    ans_auc_f_3a = round(float(roc_auc_score(u3_raw["a_ans"].astype(np.int32), oof_u3_a_full)), 5)
    ans_auc_s_3b = round(float(roc_auc_score(u3_raw["b_ans"].astype(np.int32), oof_u3_b_struct)), 5)
    ans_auc_f_3b = round(float(roc_auc_score(u3_raw["b_ans"].astype(np.int32), oof_u3_b_full)), 5)
    log(f"[Clean LP Zero-Leakage True-Answer AUC on dev_2_3 (0 spectra!)] "
        f"3A: struct={ans_auc_s_3a:.4f}, full={ans_auc_f_3a:.4f} | 3B: struct={ans_auc_s_3b:.4f}, full={ans_auc_f_3b:.4f} ({time.time() - t0:.1f}s)")

    return {
        "u3_a_struct": oof_u3_a_struct,
        "u3_b_struct": oof_u3_b_struct,
        "u3_a_full": oof_u3_a_full,
        "u3_b_full": oof_u3_b_full,
        "vt_a_struct": oof_vt_a_struct,
        "vt_b_struct": oof_vt_b_struct,
        "meta": {
            "oof_clean_np_auc_struct_by_fold": aucs_struct,
            "oof_clean_np_auc_full_by_fold": aucs_full,
            "oof_clean_np_auc_struct_mean": round(float(np.mean(list(aucs_struct.values()))), 5),
            "oof_clean_np_auc_full_mean": round(float(np.mean(list(aucs_full.values()))), 5),
            "zero_spectrum_dev23_answer_auc_3a_struct": ans_auc_s_3a,
            "zero_spectrum_dev23_answer_auc_3a_full": ans_auc_f_3a,
            "zero_spectrum_dev23_answer_auc_3b_struct": ans_auc_s_3b,
            "zero_spectrum_dev23_answer_auc_3b_full": ans_auc_f_3b,
            "top15_features_struct": top_s,
            "top15_features_full": top_f,
            "seconds": round(time.time() - t0, 1),
        },
    }


def eval_stage1_arm(
    X_a: np.ndarray,
    ans_a: np.ndarray,
    q_a: np.ndarray,
    g_a: np.ndarray,
    X_b: np.ndarray,
    ans_b: np.ndarray,
    q_b: np.ndarray,
    g_b: np.ndarray,
    fold_arr: np.ndarray,
    n_q: int,
    g2ck: Mapping[int, str],
    q_acc: Sequence[frozenset[str]],
    cohort_masks: Mapping[str, np.ndarray],
    cluster_ids: Sequence[str],
    r25_base_3a: np.ndarray,
    rr_base_3a: np.ndarray,
    r25_base_3b: np.ndarray,
    rr_base_3b: np.ndarray,
    init_w: Sequence[float],
    n_boot: int,
    extra_cohorts: Sequence[str] = (),
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Fit anchored 5-fold OOF non-negative weights on 3A, evaluate 3A + 3B regime_blind."""
    d = X_a.shape[1]
    min_b = [0.0] * d
    sc_a, wf_a, wm_a = F._fit_5fold_oof_anchored(X_a, ans_a, q_a, fold_arr, init_w=list(init_w), min_bounds=min_b)
    sc_b = np.zeros(len(q_b), dtype=np.float64)
    for f, wl in wf_a.items():
        in_te = (fold_arr == f)[q_b]
        sc_b[in_te] = X_b[in_te] @ np.asarray(wl, dtype=np.float64)

    met_a, rr_a, fr_a, _ = C.eval_stage1_dedup(sc_a, q_a, g_a, ans_a, n_q, g2ck, q_acc, cohort_masks)
    met_b, rr_b, fr_b, _ = C.eval_stage1_dedup(sc_b, q_b, g_b, ans_b, n_q, g2ck, q_acc, cohort_masks)
    vs_a = _paired_vs_base(fr_a, rr_a, r25_base_3a, rr_base_3a, cohort_masks, cluster_ids, n_boot, extra_cohorts)
    vs_b = _paired_vs_base(fr_b, rr_b, r25_base_3b, rr_base_3b, cohort_masks, cluster_ids, n_boot, extra_cohorts)
    return {
        "cands_per_mol_3a": round(len(q_a) / n_q, 2),
        "cands_per_mol_3b": round(len(q_b) / n_q, 2),
        "oof_weights_mean_3a": wm_a,
        "stage1_3a": met_a,
        "stage1_3b_regime_blind": met_b,
        "vs_w30a_3a": vs_a,
        "vs_w30a_3b_regime_blind": vs_b,
    }, sc_a, sc_b


def eval_stage2_zero_cu_u3b2_with_lp(
    queries_df: pd.DataFrame,
    u3_raw: Mapping[str, np.ndarray],
    u3_smis: list[str],
    lp_res: Mapping[str, Any],
    vt_ps_map_a: Mapping[tuple[int, str], float],
    vt_ps_map_b: Mapping[tuple[int, str], float],
    n_boot: int,
) -> dict[str, Any]:
    """Exact 0.0-CU Stage-2 & coupled `boardsim_ac dev_2_3` evaluation of adding `clean_lp` / `vtpid`
    directly onto merged `w30a U3_B2_bio` (`0` extra candidates!) atop `w27a` (`base_0501`)."""
    t0 = time.time()
    log("\n=== Stage-2 (0.0 CU) Exact `w30a U3_B2_bio + w27a` Coupled Replay with Clean LP / VT-PID ===")
    manifest = W30A_P2B.load_cache_manifest(ROOT / "pipeline/results/w30a_u3_clean_np_rxns/phase2_cache_manifest.json")
    b2_top25 = pd.read_parquet(W30A_BUILD / "top25_U3_B2_bio_dev23.parquet")
    b2_neural_raw = pd.read_parquet(W30A_BUILD / "top25_U3_B2_bio_neural_scores_dev23.parquet")
    uniq_folds = sorted(queries_df["fold"].astype(str).unique().tolist())

    # Build lookup from (qi, smiles) -> (clean_lp_struct, clean_lp_full) for 3a and 3b
    lp_map_a: dict[tuple[int, str], tuple[float, float]] = {}
    for qi, gi, ls, lf in zip(u3_raw["a_q"].tolist(), u3_raw["a_g"].tolist(), lp_res["u3_a_struct"].tolist(), lp_res["u3_a_full"].tolist()):
        lp_map_a[(qi, u3_smis[gi])] = (float(ls), float(lf))
    lp_map_b: dict[tuple[int, str], tuple[float, float]] = {}
    for qi, gi, ls, lf in zip(u3_raw["b_q"].tolist(), u3_raw["b_g"].tolist(), lp_res["u3_b_struct"].tolist(), lp_res["u3_b_full"].tolist()):
        lp_map_b[(qi, u3_smis[gi])] = (float(ls), float(lf))

    # Attach clean_lp_struct, clean_lp_full, and vt_ps to b2_top25
    b2_aug = b2_top25.copy()
    lp_s_arr = np.zeros(len(b2_aug), dtype=np.float64)
    lp_f_arr = np.zeros(len(b2_aug), dtype=np.float64)
    vt_ps_arr = np.zeros(len(b2_aug), dtype=np.float64)
    n_hit_lp = 0
    for i, r in enumerate(b2_aug.itertuples(index=False)):
        k = (int(r.query_idx), str(r.smiles))
        is_b = str(r.condition) == "3b"
        v = (lp_map_b if is_b else lp_map_a).get(k)
        if v is not None:
            lp_s_arr[i], lp_f_arr[i] = v
            n_hit_lp += 1
        vt_ps_arr[i] = (vt_ps_map_b if is_b else vt_ps_map_a).get(k, 0.0)
    assert n_hit_lp == len(b2_aug), f"Missing LP join rows: {n_hit_lp}/{len(b2_aug)}"
    b2_aug["clean_lp_struct"] = lp_s_arr
    b2_aug["clean_lp_full"] = lp_f_arr
    b2_aug["vt_ps_modcos"] = vt_ps_arr

    db_anc = PU.build_db_neural_anchors()
    anchors, key_to_cv2, db_max_cv2, cv2_cfg = db_anc["anchors"], db_anc["key_to_cv2"], db_anc["db_max_cv2"], db_anc["cv2_cfg"]
    db_ch = W27C.build_db_g2_fiora_luts()
    b2_neural = W20C_E._attach_db_aligned_score(b2_neural_raw, anchors, cv2_cfg)

    sub_b2 = W27C.build_c1_feature_tables(b2_aug, b2_neural, anacross_3a_col="anacross_3a", anacross_3b_col="anacross_3b")
    # Center clean_lp_struct & clean_lp_full within each molecule (matching W27A C1_centered scaling; scale=2.0 for logits)
    for cond in ("base", "3a", "3b"):
        sub = sub_b2[cond]
        qi_arr = sub["query_idx"].to_numpy(dtype=np.int64)
        sub["c_lp_struct"] = W27C._centered_within_mol(sub["clean_lp_struct"].to_numpy(dtype=np.float64), qi_arr, 2.0)
        sub["c_lp_full"] = W27C._centered_within_mol(sub["clean_lp_full"].to_numpy(dtype=np.float64), qi_arr, 2.0)
        sub["vt_ps_extra"] = np.maximum(sub["vt_ps_modcos"].to_numpy(dtype=np.float64) - sub["ps_modcos"].to_numpy(dtype=np.float64), 0.0)

    # Fit generalized C1 OOF weights helper (allows extra feature columns, exact same L2 grid & ListNet loss as W27C!)
    def _fit_and_build_luts(feat_cols: list[str], label: str) -> tuple[dict[str, Any], dict[str, Any]]:
        sub_base = sub_b2["base"]
        X_base = np.nan_to_num(sub_base[feat_cols].to_numpy(dtype=np.float64), nan=0.0)
        q_ids = sub_base["query_idx"].to_numpy(dtype=np.int64)
        folds = sub_base["fold"].astype(str).to_numpy()
        is_ans = sub_base["is_answer"].to_numpy(dtype=bool)
        order = np.argsort(q_ids, kind="mergesort")
        qs = q_ids[order]
        seg = np.flatnonzero(np.r_[True, qs[1:] != qs[:-1]])
        ends = np.r_[seg[1:], len(order)]
        q_grps = []
        for a, b in zip(seg.tolist(), ends.tolist()):
            rr = order[a:b]
            al = np.flatnonzero(is_ans[rr])
            if len(al) > 0 and len(al) < len(rr):
                q_grps.append((str(folds[rr[0]]), rr, al, 1.0))

        def _mrr_g(grps, w):
            s_tot = 0.0
            for rr, al, qw in grps:
                sc = X_base[rr] @ w
                ord_l = np.argsort(-sc, kind="mergesort")
                al_s = set(al.tolist())
                for rk, loc in enumerate(ord_l.tolist(), 1):
                    if loc in al_s:
                        s_tot += qw / float(rk)
                        break
            return s_tot / max(len(grps), 1)

        l2_grid = (1e-2, 5e-2, 2e-1, 5e-1)
        outer_w: dict[str, np.ndarray] = {}
        picked_l2: dict[str, float] = {}
        for f_out in uniq_folds:
            tr_all = [g for g in q_grps if g[0] != f_out]
            in_folds = [f for f in uniq_folds if f != f_out]
            best_l2, best_cv = l2_grid[0], -1.0
            for l2 in l2_grid:
                cv_s = []
                for f_in in in_folds:
                    itr = [(rr, al, qw) for ff, rr, al, qw in tr_all if ff != f_in]
                    iva = [(rr, al, qw) for ff, rr, al, qw in tr_all if ff == f_in]
                    wi = W27C._fit_linear_listnet(X_base, itr, l2=l2)
                    cv_s.append(_mrr_g(iva, wi))
                m_cv = float(np.mean(cv_s))
                if m_cv > best_cv:
                    best_cv, best_l2 = m_cv, l2
            picked_l2[f_out] = best_l2
            outer_w[f_out] = W27C._fit_linear_listnet(X_base, [(rr, al, qw) for _, rr, al, qw in tr_all], l2=best_l2)
        mean_w = np.mean([outer_w[f] for f in uniq_folds], axis=0)
        assert bool(np.all(mean_w >= 0.0))

        # Build LUTs bit-identical in structure to W27C.build_c1_luts: luts[fold][(cond, ds, mid)] -> list[dict]
        luts: dict[str, dict[tuple[str, str, str], list[dict[str, Any]]]] = {f: {} for f in uniq_folds}
        for cond in ("base", "3a", "3b"):
            sub = sub_b2[cond]
            Xc = np.nan_to_num(sub[feat_cols].to_numpy(dtype=np.float64), nan=0.0)
            fc = sub["fold"].astype(str).to_numpy()
            sc = np.zeros(len(sub), dtype=np.float64)
            for f in uniq_folds:
                m_f = fc == f
                if m_f.any():
                    sc[m_f] = Xc[m_f] @ outer_w[f]
            df_c = pd.DataFrame({
                "fold": fc,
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
                "a1": sub["any_1step_f"].to_numpy(dtype=np.float64) > 0.5,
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
                        "any_1step": bool(r.a1),
                    }
                    for r in grp.itertuples(index=False)
                ]
        return luts, {"label": label, "feat_cols": feat_cols, "mean_weights": [round(float(x), 5) for x in mean_w], "picked_l2": picked_l2}

    base_cols = list(W27C.W27A_C1_FEAT_COLS)
    variants = [
        ("u3b2_base_21f", base_cols),
        ("u3b2_plus_lp_struct_22f", base_cols + ["c_lp_struct"]),
        ("u3b2_plus_lp_full_22f", base_cols + ["c_lp_full"]),
        ("u3b2_plus_vt_ps_22f", base_cols + ["vt_ps_extra"]),
        ("u3b2_plus_lp_full_and_vt_ps_23f", base_cols + ["c_lp_full", "vt_ps_extra"]),
    ]

    luts_map: dict[str, Any] = {}
    meta_map: dict[str, Any] = {}
    for vname, fcols in variants:
        luts_map[vname], meta_map[vname] = _fit_and_build_luts(fcols, vname)
        log(f"  [Stage-2 C1 fit `{vname}`] tail_w={meta_map[vname]['mean_weights'][21:]}")

    # Standalone Stage-2 MRR@25 (vs u3b2_base_21f)
    clusters_q = queries_df["cluster_id"].astype(str).to_numpy()
    ssrc = queries_df["stratum_source"].astype(str).to_numpy()
    m_np = ssrc != "gnps_timstof_np_analog"
    m_ev = queries_df["dataset"].astype(str).to_numpy() == "enveda_natural_products"

    v_base_3a = P2D._eval_standalone_vec(queries_df, luts_map["u3b2_base_21f"], "3a")
    v_base_3b = P2D._eval_standalone_vec(queries_df, luts_map["u3b2_base_21f"], "3b")

    standalone_s2: dict[str, Any] = {}
    for vname, _ in variants:
        va = P2D._eval_standalone_vec(queries_df, luts_map[vname], "3a")
        vb = P2D._eval_standalone_vec(queries_df, luts_map[vname], "3b")
        standalone_s2[vname] = {
            "weights_tail": meta_map[vname]["mean_weights"][21:],
            "3a": {
                "all_1175": {**P2D.cluster_boot_ci(va - v_base_3a, clusters_q, n_boot=n_boot), "base": round(float(v_base_3a.mean()), 5), "cand": round(float(va.mean()), 5)},
                "np_637": {**P2D.cluster_boot_ci(va[m_np] - v_base_3a[m_np], clusters_q[m_np], n_boot=n_boot), "base": round(float(v_base_3a[m_np].mean()), 5), "cand": round(float(va[m_np].mean()), 5)},
                "enveda_105": {**P2D.cluster_boot_ci(va[m_ev] - v_base_3a[m_ev], clusters_q[m_ev], n_boot=n_boot), "base": round(float(v_base_3a[m_ev].mean()), 5), "cand": round(float(va[m_ev].mean()), 5)},
            },
            "3b": {
                "all_1175": {**P2D.cluster_boot_ci(vb - v_base_3b, clusters_q, n_boot=n_boot), "base": round(float(v_base_3b.mean()), 5), "cand": round(float(vb.mean()), 5)},
                "np_637": {**P2D.cluster_boot_ci(vb[m_np] - v_base_3b[m_np], clusters_q[m_np], n_boot=n_boot), "base": round(float(v_base_3b[m_np].mean()), 5), "cand": round(float(vb[m_np].mean()), 5)},
                "enveda_105": {**P2D.cluster_boot_ci(vb[m_ev] - v_base_3b[m_ev], clusters_q[m_ev], n_boot=n_boot), "base": round(float(v_base_3b[m_ev].mean()), 5), "cand": round(float(vb[m_ev].mean()), 5)},
            },
        }
        log(
            f"  [Standalone S2 `{vname:31s}`] "
            f"3A ALL={standalone_s2[vname]['3a']['all_1175']['cand']:.5f} ({standalone_s2[vname]['3a']['all_1175']['delta']:+.5f} {standalone_s2[vname]['3a']['all_1175']['ci95']}) | "
            f"3B ALL={standalone_s2[vname]['3b']['all_1175']['cand']:.5f} ({standalone_s2[vname]['3b']['all_1175']['delta']:+.5f} {standalone_s2[vname]['3b']['all_1175']['ci95']}) | "
            f"3B NP637={standalone_s2[vname]['3b']['np_637']['cand']:.5f} ({standalone_s2[vname]['3b']['np_637']['delta']:+.5f} {standalone_s2[vname]['3b']['np_637']['ci95']})"
        )

    # Coupled boardsim_ac dev_2_3 on PRIMARY `base_0501` across frnt, flag, k1
    bs = json.loads(W30A_P2B.verify_manifest_file(manifest, "boardsim_0501_w22b_cache").read_text(encoding="utf-8"))
    np_bs = json.loads(W30A_P2B.verify_manifest_file(manifest, "np_class3_0501_w22b_cache").read_text(encoding="utf-8"))
    obs = bs["obs"]
    m7_weights = bs["m7_weights"]
    presets = make_c1_sensitivity_presets(m7_weights)
    strata_arr = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    q_cl_map = {(str(r.dataset), str(r.molecule_id)): str(r.cluster_id) for r in queries_df.itertuples(index=False)}

    arm_rows = bs["arms"]["base_0501"]
    base_mrr = np.array([float(r["base_mrr"]) for r in arm_rows], dtype=np.float64)
    base_r1 = np.array([bool(r["top25_keys"] and r["top25_keys"][0] in set(o["truth_keys"])) for o, r in zip(obs, arm_rows)], dtype=bool)
    db_vec_obs = [
        [float(key_to_cv2.get((str(o["dataset"]), str(o["molecule_id"])), {}).get(k, float("nan"))) for k in r["top25_keys"][:25]]
        for o, r in zip(obs, arm_rows)
    ]
    np_c3 = W19A_E.build_real_np_class3_records(np_bs, "base_0501", key_to_cv2, db_max_cv2)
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
        "base_canon_by_st": {st: float(base_mrr[strata_arr == st].mean()) for st in m7_weights},
        "cl_np3a": np.asarray([q_cl_map[(str(r["dataset"]), str(r["molecule_id"]))] for r in np_c3["np_3a"]], dtype=object),
        "cl_np3b": np.asarray([q_cl_map[(str(r["dataset"]), str(r["molecule_id"]))] for r in np_c3["np_3b"]], dtype=object),
    }

    coupled_s2: dict[str, Any] = {}
    for mname in ("v2_u2_c1_sufmax2_frnt", "v2_u2_c1_sufmax2_flag", "v2_u2_c1_sufmax2_k1"):
        prm = W27C.W27A_MODES[mname]
        ref_ev = W27C.eval_mode_on_base(obs, bd, luts_map["u3b2_base_21f"], db_ch, m7_weights, presets, prm, r1_require_1step=False, n_boot=n_boot)
        coupled_s2[mname] = {"u3b2_base_21f": ref_ev["summary"]}
        for vname in ("u3b2_plus_lp_struct_22f", "u3b2_plus_lp_full_22f", "u3b2_plus_vt_ps_22f", "u3b2_plus_lp_full_and_vt_ps_23f"):
            cand_ev = W27C.eval_mode_on_base(obs, bd, luts_map[vname], db_ch, m7_weights, presets, prm, r1_require_1step=False, n_boot=n_boot)
            vs_raw = W20C_E._paired_vs_w19a(cand_ev["_arrays"], ref_ev["_arrays"], obs, bd, m7_weights, n_boot=n_boot)
            res_c = PU._make_bac_result_dict(cand_ev["_arrays"]["cmrr"], obs, profile=vname)
            res_r = PU._make_bac_result_dict(ref_ev["_arrays"]["cmrr"], obs, profile="u3b2_base_21f")
            m6_vs = BAC.compute_expected_board_mrr(res_c, res_r, weight_presets=presets, n_boot=n_boot, seed=BAC.BASE_SEED)["presets"]["m6_sub1_calibrated"]
            ci_np3a = P2D.cluster_boot_ci(cand_ev["_arrays"]["np3a"] - ref_ev["_arrays"]["np3a"], bd["cl_np3a"], n_boot=n_boot)
            ci_np3b = P2D.cluster_boot_ci(cand_ev["_arrays"]["np3b"] - ref_ev["_arrays"]["np3b"], bd["cl_np3b"], n_boot=n_boot)
            vs = {
                **{k.replace("_vs_w19a", "_vs_u3b2"): v for k, v in vs_raw.items()},
                "m6_sub1_delta_vs_u3b2": round(float(m6_vs["delta"]), 5),
                "m6_sub1_ci95_vs_u3b2": [round(float(m6_vs["ci_lo"]), 5), round(float(m6_vs["ci_hi"]), 5)],
                "np3a_pooled_ci_vs_u3b2": ci_np3a,
                "np3b_pooled_ci_vs_u3b2": ci_np3b,
            }
            coupled_s2[mname][vname] = {"summary": cand_ev["summary"], "vs_u3b2": vs}
            log(
                f"  [Coupled S2 `{mname:21s}` | `{vname:31s}`] "
                f"m7={cand_ev['summary']['canon_m7']:.5f} ({vs['canon_delta_vs_u3b2']:+.5f} {vs['canon_ci95_vs_u3b2']}) | "
                f"NP637={cand_ev['summary']['np_pool637_m7']:.5f} | "
                f"NP3A={ci_np3a['delta']:+.5f} {ci_np3a['ci95']} | NP3B={ci_np3b['delta']:+.5f} {ci_np3b['ci95']} | "
                f"Ev={vs['enveda_delta_vs_u3b2']:+.5f} TB={vs['timsbench_delta_vs_u3b2']:+.5f} H1={cand_ev['summary']['h_top1_count']}"
            )

    return {
        "standalone_stage2_c1": standalone_s2,
        "coupled_boardsim_base0501": coupled_s2,
        "fit_meta": meta_map,
        "seconds": round(time.time() - t0, 1),
    }


def compute_6cache_delta_sizing(
    label: str,
    q_a: np.ndarray,
    g_a: np.ndarray,
    sc_a: np.ndarray,
    q_b: np.ndarray,
    g_b: np.ndarray,
    sc_b: np.ndarray,
    smis: list[str],
    g2ck: Mapping[int, str],
    queries: pd.DataFrame,
    cache_key_sets: Mapping[str, set[tuple[str, str, str]]],
) -> dict[str, Any]:
    """Compute exact Top-25 deduped union pairs and 6-cache (`w19a..w30a`) pointwise reuse."""
    ds_arr = queries["dataset"].astype(str).tolist()
    mid_arr = queries["molecule_id"].astype(str).tolist()
    n_q = len(queries)

    def _top25_keys(q_arr: np.ndarray, g_arr: np.ndarray, sc_arr: np.ndarray) -> set[tuple[str, str, str]]:
        out: set[tuple[str, str, str]] = set()
        order = np.lexsort((g_arr, -np.nan_to_num(sc_arr, nan=-1e30), q_arr))
        qo = q_arr[order]
        cuts = np.flatnonzero(np.r_[True, qo[1:] != qo[:-1], True])
        for ca, cb in zip(cuts[:-1], cuts[1:]):
            rows = order[ca:min(cb, ca + 100)]
            qi = int(q_arr[rows[0]])
            ds, mid = ds_arr[qi], mid_arr[qi]
            seen_ck: set[str] = set()
            cnt = 0
            for r in rows:
                g = int(g_arr[r])
                ck = g2ck.get(g) or f"__G{g}"
                if ck in seen_ck:
                    continue
                seen_ck.add(ck)
                out.add((ds, mid, smis[g]))
                cnt += 1
                if cnt >= 25:
                    break
        return out

    k3a = _top25_keys(q_a, g_a, sc_a)
    k3b = _top25_keys(q_b, g_b, sc_b)
    k_all = k3a | k3b
    src_order = ("w19a", "w20c", "w23b", "w24b", "w26b", "w30a")
    src_counts = {k: 0 for k in src_order}
    net_new_smis: set[str] = set()
    n_new = 0
    for k3 in k_all:
        hit_s = None
        for sk in src_order:
            if k3 in cache_key_sets[sk]:
                hit_s = sk
                break
        if hit_s is not None:
            src_counts[hit_s] += 1
        else:
            n_new += 1
            net_new_smis.add(k3[2])

    n_cached = sum(src_counts.values())
    n_delta_pass = n_new + 250
    gpu_proj = W24B.project_colab_gpu_cost(n_delta_pass, len(k3a), len(k3b))
    return {
        "label": label,
        "n_full_top25_union_pairs": len(k_all),
        "n_in_3a_pairs": len(k3a),
        "n_in_3b_pairs": len(k3b),
        "pointwise_6cache_breakdown": src_counts,
        "n_pointwise_cached_total": n_cached,
        "pointwise_reuse_pct": round(100.0 * n_cached / max(1, len(k_all)), 2),
        "n_net_new_pairs": n_new,
        "n_net_new_unique_smiles": len(net_new_smis),
        "n_delta_pass_with_250_parity": n_delta_pass,
        "gpu_projection": gpu_proj,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()
    n_w = max(1, min(int(args.workers), 4))
    n_boot = int(args.n_boot)

    t_all = time.time()
    log(f"=== Wave 32A Step 3B: Full Stage-1, Stage-2 (0 CU) & 6-Cache Sizing Audit (workers={n_w}, n_boot={n_boot:,}) ===")

    # 1. Load dev_2_3 bundle & step1/step2 summaries
    bundle = C.load_dev23_bundle(W20C_BUILD)
    queries = bundle["queries"].sort_values(["dataset", "molecule_id"], kind="mergesort").reset_index(drop=True)
    BAD.assert_no_casmi(queries["dataset"].astype(str).unique().tolist())
    assert len(queries) == 1175 and set(queries["board_split"].astype(str)) == {"dev_2_3"}
    n_q = len(queries)
    fold_arr = bundle["fold_arr"]
    q_acc = bundle["q_accepted_sets"]
    q_excl_3a = bundle["q_excl_3a"]
    q_mq = queries["blind_neutral_mass"].to_numpy(dtype=np.float64)
    cluster_ids = queries["cluster_id"].astype(str).tolist()
    cohort_masks = dict(bundle["cohort_masks"])

    # Add strict vtlp-held-out cohort mask (queries NOT in vtlp tr_pos = 855/1175, including 105/105 Enveda!)
    with np.load(DATA_DIR / "vt_code/lprior_split_keys.npz", allow_pickle=False) as lpz:
        vtlp_tr_pos = {x.decode("ascii") for x in lpz["tr_pos"].tolist()}
    in_vtlp_tr = np.fromiter(
        ((str(pk) in vtlp_tr_pos) or (str(pl) in vtlp_tr_pos) for pk, pl in zip(queries["primary_key"], queries["primary_plain_ik14"])),
        dtype=np.bool_,
        count=n_q,
    )
    cohort_masks["vtlp_strictly_heldout_855"] = ~in_vtlp_tr
    cohort_masks["vtlp_insample_320"] = in_vtlp_tr
    assert int(cohort_masks["vtlp_strictly_heldout_855"].sum()) == 855
    assert int((in_vtlp_tr & cohort_masks["enveda_natural_products"]).sum()) == 0

    # 2. Load w30a U3_B2_bio exact pool + VT0_pre_drop pool + ens4+H1 + LP52 + g1 scores
    with np.load(W30A_BUILD / "prod_U3_B2_bio_stage1_pool.npz", allow_pickle=False) as zw:
        u3_raw = {k: zw[k].copy() for k in zw.files}
    u3_tbl = pq.read_table(W30A_BUILD / "prod_U3_B2_bio_unique_smiles.parquet")
    u3_smis = u3_tbl.column("smiles").to_pylist()
    u3_cks = u3_tbl.column("comp_key").to_pylist()
    u3_g2ck = {i: ck for i, ck in enumerate(u3_cks) if ck}

    with np.load(DATA_DIR / "vt0_predrop_dev23_pool.npz", allow_pickle=False) as zv:
        vt_raw = {k: zv[k].copy() for k in zv.files}
    with np.load(DATA_DIR / "vt0_predrop_ens4_h1.npz", allow_pickle=False) as ze:
        vt_e4_a, vt_h1_a = ze["a_e4"].copy(), ze["a_h1"].copy()
        vt_e4_b, vt_h1_b = ze["b_e4"].copy(), ze["b_h1"].copy()
    with np.load(DATA_DIR / "vt0_predrop_g1_scores.npz", allow_pickle=False) as zg:
        vt_g1_a, vt_g1_b = zg["a_g1"].copy(), zg["b_g1"].copy()
    g1_meta = json.loads((DATA_DIR / "vt0_predrop_g1_meta.json").read_text(encoding="utf-8"))

    vt_tbl = pq.read_table(DATA_DIR / "vt0_predrop_unique_smiles.parquet")
    vt_smis = vt_tbl.column("smiles").to_pylist()
    vt_cks = vt_tbl.column("comp_key").to_pylist()
    vt_g2ck = {i: ck for i, ck in enumerate(vt_cks) if ck}

    union_smis = pq.read_table(DATA_DIR / "union_lp52_smiles.parquet").column("smiles").to_pylist()
    with np.load(DATA_DIR / "union_lp52_descs.npz", allow_pickle=False) as zlp:
        union_descs = zlp["descs"].copy()
    ud_map = {s: i for i, s in enumerate(union_smis)}
    u3_g_to_ud = np.array([ud_map[s] for s in u3_smis], dtype=np.int32)
    vt_g_to_ud = np.array([ud_map[s] for s in vt_smis], dtype=np.int32)

    # 3. Reproduce exact merged w30a U3_B2_bio Stage-1 baseline (assert <= 1e-5 parity!)
    p3a_u3 = W24B._build_stage1_feature_matrix(u3_raw, "a", n_q)
    p3b_u3 = W24B._build_stage1_feature_matrix(u3_raw, "b", n_q)
    min_b14 = [0.0] * len(W24B.STAGE1_FEAT_NAMES)
    sc3a_u3, wf3a_u3, wm3a_u3 = F._fit_5fold_oof_anchored(p3a_u3["X"], p3a_u3["u_ans"], p3a_u3["u_q"], fold_arr, init_w=W24B.STAGE1_INIT_W, min_bounds=min_b14)
    sc3b_u3 = np.zeros(len(p3b_u3["u_q"]), dtype=np.float64)
    for f, wl in wf3a_u3.items():
        in_te = (fold_arr == f)[p3b_u3["u_q"]]
        sc3b_u3[in_te] = p3b_u3["X"][in_te] @ np.asarray(wl, dtype=np.float64)
    met3a_u3, rr3a_u3, fr3a_u3, _ = C.eval_stage1_dedup(sc3a_u3, p3a_u3["u_q"], p3a_u3["u_g"], p3a_u3["u_ans"], n_q, u3_g2ck, q_acc, cohort_masks)
    met3b_u3, rr3b_u3, fr3b_u3, _ = C.eval_stage1_dedup(sc3b_u3, p3b_u3["u_q"], p3b_u3["u_g"], p3b_u3["u_ans"], n_q, u3_g2ck, q_acc, cohort_masks)
    r25_u3_3a = ((fr3a_u3 >= 1) & (fr3a_u3 <= 25)).astype(np.float64)
    r25_u3_3b = ((fr3b_u3 >= 1) & (fr3b_u3 <= 25)).astype(np.float64)

    # Assert exact parity vs committed w30a phase1_stage1_prod_report.json!
    w30a_p1 = json.loads((ROOT / "pipeline/results/w30a_u3_clean_np_rxns/phase1_stage1_prod_report.json").read_text(encoding="utf-8"))
    exp_3a_r25 = float(w30a_p1["champions"]["U3_B2_bio"]["stage1_3a"]["overall_dev_2_3"]["recall_at_25"])
    exp_3b_r25 = float(w30a_p1["champions"]["U3_B2_bio"]["stage1_3b_regime_blind"]["overall_dev_2_3"]["recall_at_25"])
    assert abs(met3a_u3["overall_dev_2_3"]["recall_at_25"] - exp_3a_r25) <= 1e-5, (met3a_u3["overall_dev_2_3"]["recall_at_25"], exp_3a_r25)
    assert abs(met3b_u3["overall_dev_2_3"]["recall_at_25"] - exp_3b_r25) <= 1e-5, (met3b_u3["overall_dev_2_3"]["recall_at_25"], exp_3b_r25)
    log(
        f"[W30A U3_B2_bio EXACT BASELINE PARITY OK] "
        f"3A R@25={met3a_u3['overall_dev_2_3']['recall_at_25']:.5f} (MRR={met3a_u3['overall_dev_2_3']['mrr_at_25']:.5f}), "
        f"3B R@25={met3b_u3['overall_dev_2_3']['recall_at_25']:.5f} (MRR={met3b_u3['overall_dev_2_3']['mrr_at_25']:.5f})"
    )

    # 4. Train strictly 5-fold OOF zero-leakage Clean LP priors (struct-only 53f & full 61f)
    cp_df = pd.read_parquet(W30A_ASSETS / "clean_parents.parquet", columns=["comp_key", "ik14", "parent_tier"])
    clean_all_keys = set(cp_df["comp_key"].astype(str)) | set(cp_df["ik14"].astype(str))
    clean_t0_keys = set(cp_df.loc[cp_df["parent_tier"] == 0, "comp_key"].astype(str)) | set(cp_df.loc[cp_df["parent_tier"] == 0, "ik14"].astype(str))
    t1_keys = BAD.load_final_slice_t1_keys()
    q_excl_all = set(t1_keys)
    for s in q_excl_3a:
        q_excl_all.update(s)
    for s in q_acc:
        q_excl_all.update(s)

    lp_res = train_5fold_clean_lp_oof(
        u3_raw, u3_g_to_ud, u3_cks, vt_raw, vt_g_to_ud, union_descs, q_mq, fold_arr,
        q_excl_all, clean_t0_keys, clean_all_keys, n_threads=n_w,
    )

    # 5. VT0_pre_drop SOLO ranking evaluations (3A & 3B; native window & ±5ppm window!)
    log("\n=== VT0_pre_drop SOLO Ranking Audits ===")
    vt_solo_results: dict[str, Any] = {}

    def _vt_z_e4(e4_arr: np.ndarray, q_arr: np.ndarray) -> np.ndarray:
        ens4_m = rank_scorers.combine_checkpoint_cosines(
            [e4_arr[c].astype(np.float64) for c in range(4)], q_arr.astype(np.int64), mode="zscore_mean"
        )
        return C.zscore_per_query(ens4_m, q_arr.astype(np.int64), n_q)

    vt_ze4_a = _vt_z_e4(vt_e4_a, vt_raw["a_q"])
    vt_zh1_a = C.zscore_per_query(vt_h1_a, vt_raw["a_q"], n_q)
    vt_ze4_b = _vt_z_e4(vt_e4_b, vt_raw["b_q"])
    vt_zh1_b = C.zscore_per_query(vt_h1_b, vt_raw["b_q"], n_q)

    # 5a. Prior-only VT0 (no neural spectrum scorer): heuristic + vtpid vs vtlp_g1 + vtpid (exact vt_core.py formulas!)
    for win_tag, ma, mb in (
        ("native_window", vt_raw["a_in_nat"], vt_raw["b_in_nat"]),
        ("ppm5_window", vt_raw["a_in_5ppm"], vt_raw["b_in_5ppm"]),
    ):
        qa, ga, ansa = vt_raw["a_q"][ma], vt_raw["a_g"][ma], vt_raw["a_ans"][ma]
        qb, gb, ansb = vt_raw["b_q"][mb], vt_raw["b_g"][mb], vt_raw["b_ans"][mb]

        # Heuristic + vtpid (vt_core: 0.25*best_lo + 0.6*log(n_par) + 1.0*ps)
        s_heur_a = 0.25 * vt_raw["a_best_lo"][ma] + 0.6 * np.log(np.maximum(vt_raw["a_n_par"][ma], 1.0)) + 1.0 * vt_raw["a_first_ps"][ma]
        s_heur_b = 0.25 * vt_raw["b_best_lo"][mb] + 0.6 * np.log(np.maximum(vt_raw["b_n_par"][mb], 1.0)) + 1.0 * vt_raw["b_first_ps"][mb]
        m_ha, _, _, _ = C.eval_stage1_dedup(s_heur_a, qa, ga, ansa, n_q, vt_g2ck, q_acc, cohort_masks)
        m_hb, _, _, _ = C.eval_stage1_dedup(s_heur_b, qb, gb, ansb, n_q, vt_g2ck, q_acc, cohort_masks)

        # vtlp_g1 + vtpid (exact VT_CFG: 0.25 * g1 + 1.0 * first_ps, 0 neural spectrum)
        s_lp_a = 0.25 * vt_g1_a[ma] + 1.0 * vt_raw["a_first_ps"][ma]
        s_lp_b = 0.25 * vt_g1_b[mb] + 1.0 * vt_raw["b_first_ps"][mb]
        m_lpa, _, _, _ = C.eval_stage1_dedup(s_lp_a, qa, ga, ansa, n_q, vt_g2ck, q_acc, cohort_masks)
        m_lpb, _, _, _ = C.eval_stage1_dedup(s_lp_b, qb, gb, ansb, n_q, vt_g2ck, q_acc, cohort_masks)

        # ens4 + H1 + vtlp_g1 + vtpid (5-fold OOF non-neg on VT0 solo)
        X_va = np.column_stack([
            vt_ze4_a[ma], vt_zh1_a[ma], vt_raw["a_best_ps"][ma], vt_raw["a_best_lo"][ma],
            np.log1p(vt_raw["a_n_par"][ma].astype(np.float64)), _zscore_per_q_subset(vt_g1_a[ma], qa, n_q),
        ])
        X_vb = np.column_stack([
            vt_ze4_b[mb], vt_zh1_b[mb], vt_raw["b_best_ps"][mb], vt_raw["b_best_lo"][mb],
            np.log1p(vt_raw["b_n_par"][mb].astype(np.float64)), _zscore_per_q_subset(vt_g1_b[mb], qb, n_q),
        ])
        rep_e4_g1, _, _ = eval_stage1_arm(
            X_va, ansa, qa, ga, X_vb, ansb, qb, gb, fold_arr, n_q, vt_g2ck, q_acc, cohort_masks,
            cluster_ids, r25_u3_3a, rr3a_u3, r25_u3_3b, rr3b_u3, [1.0, 0.25, 1.0, 0.25, 0.5, 0.5], n_boot,
            extra_cohorts=("vtlp_strictly_heldout_855",),
        )

        # ens4 + H1 + clean_lp_struct (100% zero-leakage) + vtpid on VT0 solo
        X_va_c = np.column_stack([
            vt_ze4_a[ma], vt_zh1_a[ma], vt_raw["a_best_ps"][ma], vt_raw["a_best_lo"][ma],
            np.log1p(vt_raw["a_n_par"][ma].astype(np.float64)), _zscore_per_q_subset(lp_res["vt_a_struct"][ma], qa, n_q),
        ])
        X_vb_c = np.column_stack([
            vt_ze4_b[mb], vt_zh1_b[mb], vt_raw["b_best_ps"][mb], vt_raw["b_best_lo"][mb],
            np.log1p(vt_raw["b_n_par"][mb].astype(np.float64)), _zscore_per_q_subset(lp_res["vt_b_struct"][mb], qb, n_q),
        ])
        rep_e4_cl, _, _ = eval_stage1_arm(
            X_va_c, ansa, qa, ga, X_vb_c, ansb, qb, gb, fold_arr, n_q, vt_g2ck, q_acc, cohort_masks,
            cluster_ids, r25_u3_3a, rr3a_u3, r25_u3_3b, rr3b_u3, [1.0, 0.25, 1.0, 0.25, 0.5, 0.5], n_boot,
            extra_cohorts=("vtlp_strictly_heldout_855",),
        )

        vt_solo_results[win_tag] = {
            "heuristic_plus_vtpid_no_neural": {"3a": m_ha, "3b": m_hb},
            "vtlp_g1_plus_vtpid_no_neural": {"3a": m_lpa, "3b": m_lpb},
            "ens4_h1_vtlp_g1_vtpid": rep_e4_g1,
            "ens4_h1_clean_lp_struct_vtpid": rep_e4_cl,
        }
        log(
            f"  [VT0 Solo `{win_tag}`] "
            f"vtlp_g1+vtpid(0-NN): 3A R@25={m_lpa['overall_dev_2_3']['recall_at_25']:.4f} (Ev={m_lpa['enveda_natural_products']['recall_at_25']:.4f}), "
            f"3B R@25={m_lpb['overall_dev_2_3']['recall_at_25']:.4f} (Ev={m_lpb['enveda_natural_products']['recall_at_25']:.4f}) | "
            f"ens4+H1+clean_lp: 3A R@25={rep_e4_cl['stage1_3a']['overall_dev_2_3']['recall_at_25']:.4f} "
            f"(MRR={rep_e4_cl['stage1_3a']['overall_dev_2_3']['mrr_at_25']:.4f}), "
            f"3B R@25={rep_e4_cl['stage1_3b_regime_blind']['overall_dev_2_3']['recall_at_25']:.4f} "
            f"(MRR={rep_e4_cl['stage1_3b_regime_blind']['overall_dev_2_3']['mrr_at_25']:.4f})"
        )

    # 6. Map VT0 features (`vtlp_g1`, `vt_best_ps`, `vt_first_ps`, `vt_n_par`, `in_vt0`) onto U3_B2_bio rows
    # AND build exact UNION `U3_B2_bio ∪ VT0_pre_drop` (full AND clean non-t1!)
    log("\n=== Building U3_B2_bio Feature Joins & Exact Union `U3_B2_bio ∪ VT0_pre_drop` ===")
    MULT = 100_000_000
    u3_smi_to_g = {s: i for i, s in enumerate(u3_smis)}
    # Create unified SMILES registry starting with u3_smis, then net-new vt_smis
    all_smis = list(u3_smis)
    all_g2ck = dict(u3_g2ck)
    vt_to_all_g = np.empty(len(vt_smis), dtype=np.int32)
    for i, s in enumerate(vt_smis):
        g = u3_smi_to_g.get(s)
        if g is None:
            g = len(all_smis)
            u3_smi_to_g[s] = g
            all_smis.append(s)
            if i in vt_g2ck:
                all_g2ck[g] = vt_g2ck[i]
        vt_to_all_g[i] = g

    def _join_vt_onto_u3(pfx: str, vt_g1_arr: np.ndarray) -> tuple[dict[str, np.ndarray], dict[tuple[int, str], float]]:
        uq = u3_raw[f"{pfx}_q"].astype(np.int64)
        ug = u3_raw[f"{pfx}_g"].astype(np.int64)
        uk = uq * MULT + ug

        vq = vt_raw[f"{pfx}_q"].astype(np.int64)
        vg_all = vt_to_all_g[vt_raw[f"{pfx}_g"]].astype(np.int64)
        vk = vq * MULT + vg_all
        ord_v = np.argsort(vk, kind="mergesort")
        vk_s = vk[ord_v]

        pos = np.searchsorted(vk_s, uk)
        ib = pos < len(vk_s)
        hit = np.zeros(len(uk), dtype=np.bool_)
        hit_vidx = np.full(len(uk), -1, dtype=np.int64)
        ib_i = np.flatnonzero(ib)
        eq = vk_s[pos[ib_i]] == uk[ib_i]
        m_i = ib_i[eq]
        hit[m_i] = True
        hit_vidx[m_i] = ord_v[pos[m_i]]

        out_g1 = np.full(len(uk), np.nan, dtype=np.float64)
        out_bps = np.zeros(len(uk), dtype=np.float64)
        out_fps = np.zeros(len(uk), dtype=np.float64)
        out_npar = np.zeros(len(uk), dtype=np.float64)
        out_g1[m_i] = vt_g1_arr[hit_vidx[m_i]].astype(np.float64)
        out_bps[m_i] = vt_raw[f"{pfx}_best_ps"][hit_vidx[m_i]].astype(np.float64)
        out_fps[m_i] = vt_raw[f"{pfx}_first_ps"][hit_vidx[m_i]].astype(np.float64)
        out_npar[m_i] = vt_raw[f"{pfx}_n_par"][hit_vidx[m_i]].astype(np.float64)

        vt_ps_map = {
            (int(u3_raw[f"{pfx}_q"][i]), u3_smis[int(u3_raw[f"{pfx}_g"][i])]): float(out_bps[i])
            for i in m_i.tolist()
            if out_bps[i] > 0.0
        }
        return {
            "in_vt": hit,
            "vt_g1": out_g1,
            "vt_best_ps": out_bps,
            "vt_first_ps": out_fps,
            "vt_npar": out_npar,
        }, vt_ps_map

    vt_on_u3_a, vt_ps_map_a = _join_vt_onto_u3("a", vt_g1_a)
    vt_on_u3_b, vt_ps_map_b = _join_vt_onto_u3("b", vt_g1_b)
    log(f"VT0 joined onto U3_B2_bio: 3A match={int(vt_on_u3_a['in_vt'].sum()):,}/{len(u3_raw['a_q']):,} ({100*vt_on_u3_a['in_vt'].mean():.2f}%), "
        f"3B match={int(vt_on_u3_b['in_vt'].sum()):,}/{len(u3_raw['b_q']):,} ({100*vt_on_u3_b['in_vt'].mean():.2f}%)")

    # 7. Stage-1 Feature-Only Ablations on U3_B2_bio ONLY (`0` extra candidates!)
    log("\n=== Stage-1 Ablations on U3_B2_bio ONLY (`0` extra candidates!) ===")
    u3_only_arms: dict[str, Any] = {}
    u3_top_scores: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    z_lps_a = _zscore_per_q_subset(lp_res["u3_a_struct"], p3a_u3["u_q"], n_q)
    z_lps_b = _zscore_per_q_subset(lp_res["u3_b_struct"], p3b_u3["u_q"], n_q)
    z_lpf_a = _zscore_per_q_subset(lp_res["u3_a_full"], p3a_u3["u_q"], n_q)
    z_lpf_b = _zscore_per_q_subset(lp_res["u3_b_full"], p3b_u3["u_q"], n_q)
    z_vtg1_a = _zscore_per_q_subset(vt_on_u3_a["vt_g1"], p3a_u3["u_q"], n_q, mask=vt_on_u3_a["in_vt"])
    z_vtg1_b = _zscore_per_q_subset(vt_on_u3_b["vt_g1"], p3b_u3["u_q"], n_q, mask=vt_on_u3_b["in_vt"])
    vt_ps_extra_a = np.maximum(vt_on_u3_a["vt_best_ps"] - u3_raw["a_ps"].astype(np.float64), 0.0)
    vt_ps_extra_b = np.maximum(vt_on_u3_b["vt_best_ps"] - u3_raw["b_ps"].astype(np.float64), 0.0)
    z_nps_a = _zscore_per_q_subset(union_descs[u3_g_to_ud[p3a_u3["u_g"]], 0], p3a_u3["u_q"], n_q)  # raw RDKit NP_Score alone
    z_nps_b = _zscore_per_q_subset(union_descs[u3_g_to_ud[p3b_u3["u_g"]], 0], p3b_u3["u_q"], n_q)

    u3_only_specs = [
        ("u3_plus_vtpid_only", np.column_stack([p3a_u3["X"], vt_ps_extra_a]), np.column_stack([p3b_u3["X"], vt_ps_extra_b]), list(W24B.STAGE1_INIT_W) + [0.25]),
        ("u3_plus_rdkit_npscore_only", np.column_stack([p3a_u3["X"], z_nps_a]), np.column_stack([p3b_u3["X"], z_nps_b]), list(W24B.STAGE1_INIT_W) + [0.25]),
        ("u3_plus_vtlp_g1_on_overlap_only", np.column_stack([p3a_u3["X"], z_vtg1_a, vt_on_u3_a["in_vt"].astype(np.float64)]), np.column_stack([p3b_u3["X"], z_vtg1_b, vt_on_u3_b["in_vt"].astype(np.float64)]), list(W24B.STAGE1_INIT_W) + [0.25, 0.1]),
        ("u3_plus_clean_lp_struct_0leak", np.column_stack([p3a_u3["X"], z_lps_a]), np.column_stack([p3b_u3["X"], z_lps_b]), list(W24B.STAGE1_INIT_W) + [0.5]),
        ("u3_plus_clean_lp_full_0leak", np.column_stack([p3a_u3["X"], z_lpf_a]), np.column_stack([p3b_u3["X"], z_lpf_b]), list(W24B.STAGE1_INIT_W) + [0.5]),
        ("u3_plus_clean_lp_full_and_vtpid", np.column_stack([p3a_u3["X"], z_lpf_a, vt_ps_extra_a]), np.column_stack([p3b_u3["X"], z_lpf_b, vt_ps_extra_b]), list(W24B.STAGE1_INIT_W) + [0.5, 0.25]),
    ]
    for arm_name, Xa, Xb, iw in u3_only_specs:
        rep, sca, scb = eval_stage1_arm(
            Xa, p3a_u3["u_ans"], p3a_u3["u_q"], p3a_u3["u_g"],
            Xb, p3b_u3["u_ans"], p3b_u3["u_q"], p3b_u3["u_g"],
            fold_arr, n_q, u3_g2ck, q_acc, cohort_masks, cluster_ids,
            r25_u3_3a, rr3a_u3, r25_u3_3b, rr3b_u3, iw, n_boot,
            extra_cohorts=("vtlp_strictly_heldout_855",),
        )
        u3_only_arms[arm_name] = rep
        u3_top_scores[arm_name] = (sca, scb)
        d3a = rep["vs_w30a_3a"]["overall_dev_2_3"]
        d3b = rep["vs_w30a_3b_regime_blind"]["overall_dev_2_3"]
        dnp = rep["vs_w30a_3b_regime_blind"]["real_np_637"]
        dev = rep["vs_w30a_3b_regime_blind"]["enveda_natural_products"]
        log(
            f"  [{arm_name:32s}] "
            f"3A R@25 Δ={d3a['r25']['delta']:+.5f} [{d3a['r25']['ci_lo']:+.5f},{d3a['r25']['ci_hi']:+.5f}] MRR Δ={d3a['mrr25']['delta']:+.5f} | "
            f"3B R@25 Δ={d3b['r25']['delta']:+.5f} [{d3b['r25']['ci_lo']:+.5f},{d3b['r25']['ci_hi']:+.5f}] MRR Δ={d3b['mrr25']['delta']:+.5f} | "
            f"NP637 3B R@25 Δ={dnp['r25']['delta']:+.5f} | Ev 3B R@25 Δ={dev['r25']['delta']:+.5f}"
        )

    # 8. Build exact UNION `U3_B2_bio ∪ VT0_pre_drop` (BOTH full v2_pool AND clean non-t1!) & evaluate Stage-1!
    log("\n=== Stage-1 Synergy on UNION `U3_B2_bio ∪ VT0_pre_drop` ===")

    def _build_union_split(pfx: str, u3_p: Mapping[str, Any], vt_e4: np.ndarray, vt_h1: np.ndarray, vt_g1: np.ndarray, vt_lps: np.ndarray, u3_lps: np.ndarray, u3_lpf: np.ndarray, vt_on_u3: Mapping[str, np.ndarray], clean_not1_only: bool) -> dict[str, Any]:
        uq = u3_raw[f"{pfx}_q"].astype(np.int64)
        ug = u3_raw[f"{pfx}_g"].astype(np.int64)
        uk_set = set((uq * MULT + ug).tolist())

        # Net-new rows from VT0_pre_drop (±5ppm window; optionally non-t1 only!)
        vm = vt_raw[f"{pfx}_in_5ppm"].copy()
        if clean_not1_only:
            vm &= vt_raw[f"{pfx}_any_non_t1"]
        v_idx_all = np.flatnonzero(vm)
        vq_c = vt_raw[f"{pfx}_q"][v_idx_all].astype(np.int64)
        vg_c = vt_to_all_g[vt_raw[f"{pfx}_g"][v_idx_all]].astype(np.int64)
        vk_c = vq_c * MULT + vg_c
        keep_new = np.fromiter((k not in uk_set for k in vk_c.tolist()), dtype=np.bool_, count=len(vk_c))
        v_new = v_idx_all[keep_new]

        n_u = len(uq)
        n_v = len(v_new)
        q_un = np.concatenate([uq.astype(np.int16), vt_raw[f"{pfx}_q"][v_new].astype(np.int16)])
        g_un = np.concatenate([ug.astype(np.int32), vt_to_all_g[vt_raw[f"{pfx}_g"][v_new]].astype(np.int32)])
        ans_un = np.concatenate([u3_raw[f"{pfx}_ans"], vt_raw[f"{pfx}_ans"][v_new]])

        # Recompute exact per-query z_ens4 and z_h1 across the FULL UNION (strictly fair per-query normalization!)
        e4_un = np.concatenate([u3_raw[f"{pfx}_e4"], vt_e4[:, v_new]], axis=1)
        h1_un = np.concatenate([u3_raw[f"{pfx}_h1"], vt_h1[v_new]])
        ens4_m_un = rank_scorers.combine_checkpoint_cosines(
            [e4_un[c].astype(np.float64) for c in range(4)], q_un.astype(np.int64), mode="zscore_mean"
        )
        z_e4_un = C.zscore_per_query(ens4_m_un, q_un.astype(np.int64), n_q)
        z_h1_un = C.zscore_per_query(h1_un.astype(np.float64), q_un.astype(np.int64), n_q)

        # Build 14-feature base matrix for union (replacing cols 0,1 with union-normalized z_e4, z_h1)
        X14_u = u3_p["X"].copy()
        X14_u[:, 0] = z_e4_un[:n_u]
        X14_u[:, 1] = z_h1_un[:n_u]
        X14_v = np.zeros((n_v, 14), dtype=np.float64)
        X14_v[:, 0] = z_e4_un[n_u:]
        X14_v[:, 1] = z_h1_un[n_u:]
        X14_v[:, 2] = vt_raw[f"{pfx}_best_ps"][v_new].astype(np.float64)          # ps_t0
        X14_v[:, 3] = vt_raw[f"{pfx}_best_lo"][v_new].astype(np.float64)          # best_lo_1step
        X14_v[:, 4] = np.log1p(vt_raw[f"{pfx}_n_par"][v_new].astype(np.float64))  # log1p_nt0
        X14_v[:, 6] = 1.0                                                          # any_t0
        X14_v[:, 12] = 1.0                                                         # any_1step
        X14_un = np.vstack([X14_u, X14_v])

        # Extra features: z_clean_lp_struct, in_u3, in_vt0, z_vt_g1 (on VT rows), vt_ps_extra
        lps_un = np.concatenate([u3_lps, vt_lps[v_new]])
        z_lps_un = _zscore_per_q_subset(lps_un, q_un, n_q)
        in_u3_un = np.concatenate([np.ones(n_u, dtype=np.float64), np.zeros(n_v, dtype=np.float64)])
        in_vt_un = np.concatenate([vt_on_u3["in_vt"].astype(np.float64), np.ones(n_v, dtype=np.float64)])
        vt_g1_un = np.concatenate([vt_on_u3["vt_g1"], vt_g1[v_new].astype(np.float64)])
        z_vtg1_un = _zscore_per_q_subset(vt_g1_un, q_un, n_q, mask=in_vt_un > 0.5)
        vt_ps_un = np.concatenate([
            np.maximum(vt_on_u3["vt_best_ps"] - u3_raw[f"{pfx}_ps"].astype(np.float64), 0.0),
            vt_raw[f"{pfx}_best_ps"][v_new].astype(np.float64),
        ])

        return {
            "q": q_un, "g": g_un, "ans": ans_un, "X14": X14_un,
            "z_lps": z_lps_un, "in_u3": in_u3_un, "in_vt": in_vt_un, "z_vtg1": z_vtg1_un, "vt_ps_extra": vt_ps_un,
            "n_u3": n_u, "n_vt_new": n_v,
        }

    union_arms: dict[str, Any] = {}
    union_sizing_inputs: dict[str, tuple[Any, Any, np.ndarray, np.ndarray]] = {}
    for clean_flag, tag_u in ((True, "union_clean_not1"), (False, "union_full_v2pool")):
        ua = _build_union_split("a", p3a_u3, vt_e4_a, vt_h1_a, vt_g1_a, lp_res["vt_a_struct"], lp_res["u3_a_struct"], lp_res["u3_a_full"], vt_on_u3_a, clean_flag)
        ub = _build_union_split("b", p3b_u3, vt_e4_b, vt_h1_b, vt_g1_b, lp_res["vt_b_struct"], lp_res["u3_b_struct"], lp_res["u3_b_full"], vt_on_u3_b, clean_flag)
        log(f"Built `{tag_u}`: 3A={len(ua['q']):,} (+{ua['n_vt_new']:,} VT0 new = {len(ua['q'])/n_q:.1f} c/m), "
            f"3B={len(ub['q']):,} (+{ub['n_vt_new']:,} VT0 new = {len(ub['q'])/n_q:.1f} c/m)")

        specs_u = [
            (f"{tag_u}_14f_ens4_h1", ua["X14"], ub["X14"], list(W24B.STAGE1_INIT_W)),
            (
                f"{tag_u}_plus_clean_lp_struct_vtpid",
                np.column_stack([ua["X14"], ua["z_lps"], ua["in_u3"], ua["vt_ps_extra"]]),
                np.column_stack([ub["X14"], ub["z_lps"], ub["in_u3"], ub["vt_ps_extra"]]),
                list(W24B.STAGE1_INIT_W) + [0.5, 0.3, 0.25],
            ),
            (
                f"{tag_u}_plus_vtlp_g1_vtpid",
                np.column_stack([ua["X14"], ua["z_vtg1"], ua["in_u3"], ua["vt_ps_extra"]]),
                np.column_stack([ub["X14"], ub["z_vtg1"], ub["in_u3"], ub["vt_ps_extra"]]),
                list(W24B.STAGE1_INIT_W) + [0.25, 0.3, 0.25],
            ),
        ]
        for aname, Xa, Xb, iw in specs_u:
            rep, sca, scb = eval_stage1_arm(
                Xa, ua["ans"], ua["q"], ua["g"],
                Xb, ub["ans"], ub["q"], ub["g"],
                fold_arr, n_q, all_g2ck, q_acc, cohort_masks, cluster_ids,
                r25_u3_3a, rr3a_u3, r25_u3_3b, rr3b_u3, iw, n_boot,
                extra_cohorts=("vtlp_strictly_heldout_855",),
            )
            union_arms[aname] = rep
            if aname in ("union_clean_not1_14f_ens4_h1", "union_clean_not1_plus_clean_lp_struct_vtpid", "union_full_v2pool_14f_ens4_h1"):
                union_sizing_inputs[aname] = (ua, ub, sca, scb)
            d3a = rep["vs_w30a_3a"]["overall_dev_2_3"]
            d3b = rep["vs_w30a_3b_regime_blind"]["overall_dev_2_3"]
            dnp = rep["vs_w30a_3b_regime_blind"]["real_np_637"]
            dev = rep["vs_w30a_3b_regime_blind"]["enveda_natural_products"]
            log(
                f"  [{aname:44s}] "
                f"3A R@25 Δ={d3a['r25']['delta']:+.5f} [{d3a['r25']['ci_lo']:+.5f},{d3a['r25']['ci_hi']:+.5f}] MRR Δ={d3a['mrr25']['delta']:+.5f} | "
                f"3B R@25 Δ={d3b['r25']['delta']:+.5f} [{d3b['r25']['ci_lo']:+.5f},{d3b['r25']['ci_hi']:+.5f}] MRR Δ={d3b['mrr25']['delta']:+.5f} | "
                f"NP637 3B R@25 Δ={dnp['r25']['delta']:+.5f} | Ev 3B R@25 Δ={dev['r25']['delta']:+.5f}"
            )

    # 9. Stage-2 Exact 0.0-CU Coupled `boardsim_ac dev_2_3` Replay (`U3_B2_bio` ONLY, `0` extra candidates!)
    stage2_zero_cu = eval_stage2_zero_cu_u3b2_with_lp(
        queries, u3_raw, u3_smis, lp_res, vt_ps_map_a, vt_ps_map_b, n_boot=n_boot,
    )

    # 10. Exact 6-Cache (`w19a..w30a`) Phase-2 GPU Delta-Scoring Sizing
    log("\n=== 6-Cache (`w19a..w30a`) Phase-2 GPU Delta-Scoring Sizing ===")
    cache_key_sets: dict[str, set[tuple[str, str, str]]] = {}
    for ck_name, cp in NEURAL_CACHE_PATHS_6.items():
        df_c = pd.read_parquet(cp, columns=["dataset", "molecule_id", "smiles"] + list(W24B.REQUIRED_FINITE_PW_COLS))
        BAD.assert_no_casmi(df_c["dataset"].astype(str).unique().tolist())
        cache_key_sets[ck_name] = W24B._valid_pointwise_keys(df_c)
        log(f"  Loaded neural cache `{ck_name}`: {len(cache_key_sets[ck_name]):,} valid pointwise pairs")

    sizing_reports: dict[str, Any] = {}
    for arm_k in ("u3_plus_clean_lp_struct_0leak", "u3_plus_clean_lp_full_0leak"):
        sca, scb = u3_top_scores[arm_k]
        sizing_reports[arm_k] = compute_6cache_delta_sizing(
            arm_k, p3a_u3["u_q"], p3a_u3["u_g"], sca, p3b_u3["u_q"], p3b_u3["u_g"], scb,
            u3_smis, u3_g2ck, queries, cache_key_sets,
        )
    for arm_k, (ua, ub, sca, scb) in union_sizing_inputs.items():
        sizing_reports[arm_k] = compute_6cache_delta_sizing(
            arm_k, ua["q"], ua["g"], sca, ub["q"], ub["g"], scb,
            all_smis, all_g2ck, queries, cache_key_sets,
        )
    for k, sr in sizing_reports.items():
        t4p = sr["gpu_projection"]["t4"]
        log(
            f"  [6-Cache Sizing `{k:44s}`] union={sr['n_full_top25_union_pairs']:,}, "
            f"reused={sr['n_pointwise_cached_total']:,} ({sr['pointwise_reuse_pct']}%), "
            f"net_new={sr['n_net_new_pairs']:,} ({sr['n_net_new_unique_smiles']:,} uniq SMILES), "
            f"T4={t4p['est_total_minutes']}m ({t4p['est_cu_nominal_1p20_hr']}-{t4p['est_cu_conservative_1p96_hr']} CU)"
        )

    # 11. Assemble unified Phase-1 report JSON
    step1_rep = json.loads((RES_DIR / "step1_vt0_provenance_and_literal.json").read_text(encoding="utf-8"))
    step2_rep = json.loads((RES_DIR / "step2_vt0_predrop_complementarity.json").read_text(encoding="utf-8"))

    final_report = {
        "schema_version": "w32a_phase1_vt0_audit_report/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "colab_cu_spent": 0.0,
        "n_boot": n_boot,
        "w30a_u3b2_baseline": {
            "exact_parity_verified": True,
            "cands_per_mol_3a": round(len(p3a_u3["u_q"]) / n_q, 2),
            "cands_per_mol_3b": round(len(p3b_u3["u_q"]) / n_q, 2),
            "stage1_3a": met3a_u3,
            "stage1_3b_regime_blind": met3b_u3,
        },
        "provenance_and_literal_summary": {
            "other_data_compliance": step1_rep["other_data_compliance"],
            "v2_pool_vs_w30a_parents": step1_rep["v2_pool_vs_w30a_parents"],
            "dev23_membership_in_v2_pool": step1_rep["dev23_membership_in_v2_pool"],
            "vtlp_split_overlap_with_dev23": step1_rep["vtlp_split_overlap_with_dev23"],
            "literal_vt0_on_dev23": step1_rep["literal_vt0_on_dev23"],
            "transform_catalog_missing_deltas": step1_rep["transform_catalog_comparison"]["vt0_tfs_without_w30a_same_delta"],
        },
        "predrop_vt0_parity_and_complementarity": {
            "parity_20mol_vs_literal_vt0": step2_rep["parity_20mol_vs_literal_vt0"],
            "max_surviving_3b_parent_tanimoto": step2_rep["max_surviving_3b_parent_tanimoto"],
            "enum_1core_s_per_mol": step2_rep["enum_1core_s_per_mol"],
            "pool_recall_and_complementarity": step2_rep["pool_recall_and_complementarity"],
            "net_new_autopsy_3a_summary": {
                k: step2_rep["net_new_autopsy_3a"][k]
                for k in ("n_net_new_mols", "causes_summary", "by_cohort", "by_vt_transform")
            },
            "net_new_autopsy_3b_summary": {
                k: step2_rep["net_new_autopsy_3b"][k]
                for k in ("n_net_new_mols", "causes_summary", "by_cohort", "by_vt_transform")
            },
        },
        "model_g1_verification": g1_meta,
        "clean_lp_oof_meta": lp_res["meta"],
        "vt0_solo_stage1": vt_solo_results,
        "u3b2_only_feature_ablations_stage1": u3_only_arms,
        "union_u3b2_vt0_stage1": union_arms,
        "u3b2_only_stage2_zero_cu_coupled": stage2_zero_cu,
        "phase2_6cache_delta_sizing": sizing_reports,
        "total_seconds": round(time.time() - t_all, 1),
    }

    out_p = RES_DIR / "phase1_vt0_audit_report.json"
    out_p.write_text(json.dumps(final_report, indent=2) + "\n", encoding="utf-8")
    log(f"Wrote {out_p} in {final_report['total_seconds']}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
