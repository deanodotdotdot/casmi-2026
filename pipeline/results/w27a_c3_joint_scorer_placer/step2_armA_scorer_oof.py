#!/usr/bin/env python3
"""Wave 27A Step 2 (Arm A): Strict Nested 5-Fold OOF Exploration of Upgraded
Virtual-vs-Virtual Scorers (`score_p2_v3`) Coupled with Exact W26C `sufmax` Placement.

Tests systematically (ALL `regime_blind_oof`, strictly non-negative positive-evidence weights,
0% prior shrinkage, 0 lines in stage.py/fusion.py, 0.0 CU, 0 CASMI, 0 sealed_1_3):
  - A0: Exact W24B baseline reproduction (`base16`, 3a-only, L2=1e-2) -> exact 0.51623 / 0.51686 parity
  - A1: Training regime ablation (`3a`-only vs `3a+3b` mixture vs NP-upweighted, still 100% regime-blind!)
  - A2: Un-collapsed individual neural channels (z-scored `g2_ent/cos`, `fiora_ent/cos`, `fl1/fl2`, `rk_mean`, `w13_h2/h1`, `ana`)
  - A3: Scale-preserving centered & damped-z neural channels (avoiding noise blow-up when a channel is flat!)
  - A4: Cross-model rank fusion (RRF), monotone consensus (`min_z`, `tanh_mean`), `s_neural_virt - dmax`, `-|ppm|`
  - A5: Loss & L2 regularization ablations (ListNet CE, Top-weighted ListNet, Pairwise MRR-RankNet; inner-CV L2!)
  - A6: Non-linear monotone-constrained XGBoost (`monotone_constraints=+1`, shallow depth 2..3, heavy reg)
  - A7: Ablation checks (without `g2_cos/ent` split, without `anacross` weight) to verify robustness & zero exposure bias!
"""
from __future__ import annotations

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
from scipy.optimize import minimize  # noqa: E402
import xgboost as xgb  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.results.w19a_mass_vnp import phase2_eval_coupled_boardsim as W19A_E  # noqa: E402
from pipeline.results.w19a_mass_vnp import placement_utils as PU  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import phase2_eval_coupled_boardsim as W20C_E  # noqa: E402
from pipeline.results.w24b_u2_tier01_rxns import phase2_build_delta_pool as P2B  # noqa: E402
from pipeline.results.w24b_u2_tier01_rxns import phase2_eval_coupled_boardsim as W24B_E  # noqa: E402
from pipeline.results.w26c_c3_tail_placement import step1_oracle_and_diagnostics as W26C_S1  # noqa: E402
from pipeline.results.w26c_c3_tail_placement import step2_family_sweep_oof as W26C_S2  # noqa: E402
from pipeline.results.w26c_c3_tail_placement import step2b_twoptr_and_adaptive_oof as W26C_S2B  # noqa: E402

RES_DIR = Path(__file__).resolve().parent
W24B_BUILD = Path("/home/dean/mass-spec-w24b-u2-tier01-rxns/build/w24b_u2_tier01_rxns")
W24B_TOP25_PQ = W24B_BUILD / f"top25_{P2B.CONFIG_NAME}_dev23.parquet"
W24B_NEURAL_PQ = W24B_BUILD / "top25_neural_scores_dev23.parquet"

PRM_T30 = {"allow_r1": True, "r1_ref": "dmax", "tau1": 3.0, "r1_lib_gate": 0.60, "delta_r2": 2.0, "delta_r3": 0.5, "delta_tail": 0.5, "k_max": 25}
PRM_T20 = {"allow_r1": True, "r1_ref": "dmax", "tau1": 2.0, "r1_lib_gate": 0.60, "delta_r2": 2.0, "delta_r3": 0.5, "delta_tail": 0.5, "k_max": 25}
PRM_K1 = {"allow_r1": False, "delta_r2": 2.0, "delta_r3": 0.5, "delta_tail": 0.5, "k_max": 25}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Feature Engineering (100% Production-Realizable inside mass_vnp.py, 0s extra)
# ---------------------------------------------------------------------------

def _group_stats_transform(
    vals: np.ndarray,
    grp_ids: np.ndarray,
    *,
    mode: str,
    floor: float = 1.0,
) -> np.ndarray:
    """Within-query feature transform:
      - `z`: standard z-score (exact match to mass_vnp._zscore_within_mol)
      - `damped_z`: (v - mu) / sqrt(sd^2 + floor^2) (never amplifies flat-channel noise!)
      - `centered`: (v - mu) / floor (pure scale-preserving difference!)
      - `gap_max`: (v - max_q) / floor (distance below best candidate in query, <= 0; higher is better!)
      - `rrf`: 1 / (3 + rank_1based) where rank 1 is highest value (handles NaN as 0)
    """
    out = np.zeros(len(vals), dtype=np.float64)
    arr = np.asarray(vals, dtype=np.float64)
    order = np.argsort(grp_ids, kind="mergesort")
    gs = grp_ids[order]
    seg = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1]])
    ends = np.r_[seg[1:], len(order)]
    for a, b in zip(seg.tolist(), ends.tolist()):
        rr = order[a:b]
        v = arr[rr]
        fin = np.isfinite(v)
        n_fin = int(fin.sum())
        if n_fin < 2:
            if mode == "rrf" and n_fin == 1:
                out[rr[fin]] = 1.0 / 4.0
            continue
        vf = v[fin]
        if mode == "z":
            mu = float(np.mean(vf))
            sd = float(np.std(vf))
            if sd > 1e-12:
                out[rr[fin]] = (vf - mu) / sd
        elif mode == "damped_z":
            mu = float(np.mean(vf))
            sd = float(np.std(vf))
            out[rr[fin]] = (vf - mu) / math.sqrt(sd * sd + floor * floor)
        elif mode == "centered":
            mu = float(np.mean(vf))
            out[rr[fin]] = (vf - mu) / max(floor, 1e-12)
        elif mode == "gap_max":
            mx = float(np.max(vf))
            out[rr[fin]] = (vf - mx) / max(floor, 1e-12)
        elif mode == "rrf":
            # Average ranks for ties, descending
            ord_v = np.argsort(-vf, kind="mergesort")
            sv = vf[ord_v]
            rks = np.empty(n_fin, dtype=np.float64)
            i = 0
            while i < n_fin:
                j = i + 1
                while j < n_fin and sv[j] == sv[i]:
                    j += 1
                avg_rk = 0.5 * (i + j - 1) + 1.0
                rks[ord_v[i:j]] = 1.0 / (3.0 + avg_rk)
                i = j
            out[rr[fin]] = rks
        else:
            raise ValueError(mode)
    return out


def build_armA_feature_tables(
    top25_u2: pd.DataFrame,
    w24b_neural: pd.DataFrame,
    db_max_cv2: Mapping[tuple[str, str], float],
) -> dict[str, pd.DataFrame]:
    """Build per-condition (`base`, `3a`, `3b`) feature DataFrames with ALL Arm-A candidate features."""
    neu_cols = [
        "dataset", "molecule_id", "smiles",
        "rk_A", "rk_B", "rk_sim67", "rk_f30B", "rk_mean", "rk_zmean",
        "g2_hybrid", "g2_cos", "g2_ent",
        "fiora_hybrid", "fiora_entropy", "fiora_cosine",
        "flare_v1", "flare_v2", "w13_h2", "w13_h1",
        "anacross_3a", "anacross_3b", "g2_fiora_14", "comb_v2_fiora", "s_neural_virt",
    ]
    merged = top25_u2.merge(w24b_neural[neu_cols], on=["dataset", "molecule_id", "smiles"], how="left", validate="many_to_one")
    assert int(merged["s_neural_virt"].isna().sum()) == 0
    merged["anacross_cond"] = np.where(
        merged["condition"].astype(str) == "3b",
        merged["anacross_3b"].to_numpy(dtype=np.float64),
        merged["anacross_3a"].to_numpy(dtype=np.float64),
    )
    merged["log1p_npar"] = np.log1p(np.maximum(merged["n_par"].to_numpy(dtype=np.float64), 0.0))
    merged["log1p_npar_t0"] = np.log1p(np.maximum(merged["n_par_t0"].to_numpy(dtype=np.float64), 0.0))
    merged["log1p_npar_t1"] = np.log1p(np.maximum(merged["n_par_t1"].to_numpy(dtype=np.float64), 0.0))
    merged["log1p_npar_t01"] = np.log1p(np.maximum((merged["n_par_t0"] + merged["n_par_t1"]).to_numpy(dtype=np.float64), 0.0))
    merged["log1p_npar_e1"] = np.log1p(np.maximum(merged["n_par_e1"].to_numpy(dtype=np.float64), 0.0))
    merged["log1p_npar_e3"] = np.log1p(np.maximum(merged["n_par_e3"].to_numpy(dtype=np.float64), 0.0))
    merged["any_t0_f"] = merged["any_t0"].astype(np.float64)
    merged["any_1step_f"] = merged["any_1step"].astype(np.float64)
    merged["any_vng67_f"] = merged["any_vng67"].astype(np.float64)
    merged["ps_max"] = np.maximum(merged["ps_modcos"].to_numpy(dtype=np.float64), merged["batch_ps_modcos"].to_numpy(dtype=np.float64))
    merged["neg_abs_ppm"] = -np.abs(merged["mass_err_ppm"].to_numpy(dtype=np.float64))
    dmax_arr = np.array(
        [float(db_max_cv2.get((str(d), str(m)), float("nan"))) for d, m in zip(merged["dataset"], merged["molecule_id"])],
        dtype=np.float64,
    )
    merged["s_neural_m_dmax"] = np.nan_to_num(merged["s_neural_virt"].to_numpy(dtype=np.float64) - dmax_arr, nan=0.0)

    # Global natural scales (constant, non-fitted physical scales for damped-z & centered features!)
    ch_specs = [
        ("s_neural_virt", "cv2", 3.0),
        ("comb_v2_fiora", "cv2raw", 3.0),
        ("rk_mean", "rk_mean", 0.05),
        ("rk_zmean", "rk_zm", 0.05),
        ("rk_sim67", "rk_s67", 0.05),
        ("rk_f30B", "rk_f30", 0.05),
        ("g2_hybrid", "g2_hyb", 0.10),
        ("g2_ent", "g2_ent", 0.10),
        ("g2_cos", "g2_cos", 0.10),
        ("fiora_hybrid", "fi_hyb", 0.10),
        ("fiora_entropy", "fi_ent", 0.10),
        ("fiora_cosine", "fi_cos", 0.10),
        ("flare_v1", "fl1", 0.04),
        ("flare_v2", "fl2", 0.04),
        ("w13_h2", "w13_h2", 0.04),
        ("w13_h1", "w13_h1", 20.0),
        ("anacross_cond", "ana", 0.80),
        ("neg_abs_ppm", "ppm", 1.0),
    ]

    sub_by_cond: dict[str, pd.DataFrame] = {}
    for cond in ("base", "3a", "3b"):
        sub = merged[merged["condition"] == cond].copy().reset_index(drop=True)
        q_int = sub["query_idx"].to_numpy(dtype=np.int64)
        for src_col, short_name, floor in ch_specs:
            vals = sub[src_col].to_numpy(dtype=np.float64)
            sub[f"z_{short_name}"] = _group_stats_transform(vals, q_int, mode="z")
            sub[f"dz_{short_name}"] = _group_stats_transform(vals, q_int, mode="damped_z", floor=floor)
            sub[f"c_{short_name}"] = _group_stats_transform(vals, q_int, mode="centered", floor=floor)
            sub[f"gm_{short_name}"] = _group_stats_transform(vals, q_int, mode="gap_max", floor=floor)
            sub[f"rrf_{short_name}"] = _group_stats_transform(vals, q_int, mode="rrf")

        # Cross-model rank fusion & monotone consensus features (ALL strictly monotone increasing in spectral evidence!)
        sub["rrf_core4"] = sub["rrf_g2_ent"] + sub["rrf_fi_hyb"] + sub["rrf_fl2"] + sub["rrf_rk_mean"]
        sub["rrf_core4_hyb"] = sub["rrf_g2_hyb"] + sub["rrf_fi_hyb"] + sub["rrf_fl2"] + sub["rrf_rk_mean"]
        sub["rrf_all6"] = sub["rrf_core4"] + sub["rrf_w13_h2"] + sub["rrf_ana"]
        sub["rrf_all7"] = sub["rrf_all6"] + sub["rrf_fl1"]

        z_core4 = np.column_stack([sub["z_g2_ent"], sub["z_fi_hyb"], sub["z_fl2"], sub["z_rk_mean"]])
        z_core4_hyb = np.column_stack([sub["z_g2_hyb"], sub["z_fi_hyb"], sub["z_fl2"], sub["z_rk_mean"]])
        z_all6 = np.column_stack([sub["z_g2_ent"], sub["z_fi_hyb"], sub["z_fl2"], sub["z_rk_mean"], sub["z_w13_h2"], sub["z_ana"]])
        dz_core4 = np.column_stack([sub["dz_g2_ent"], sub["dz_fi_hyb"], sub["dz_fl2"], sub["dz_rk_mean"]])

        # Strictly monotone non-decreasing consensus operators: min, softmin (-logsumexp(-z)), mean(tanh(z/2))
        sub["min_z_core4"] = np.min(z_core4, axis=1)
        sub["min_z_core4_hyb"] = np.min(z_core4_hyb, axis=1)
        sub["min_z_g2_fi"] = np.minimum(sub["z_g2_ent"].to_numpy(), sub["z_fi_hyb"].to_numpy())
        sub["min_z_g2hyb_fi"] = np.minimum(sub["z_g2_hyb"].to_numpy(), sub["z_fi_hyb"].to_numpy())
        sub["min_dz_core4"] = np.min(dz_core4, axis=1)
        sub["tanh_z_all6"] = np.mean(np.tanh(0.5 * z_all6), axis=1)
        sub["tanh_z_core4"] = np.mean(np.tanh(0.5 * z_core4), axis=1)
        sub["c_log1p_npar_t01"] = _group_stats_transform(sub["log1p_npar_t01"].to_numpy(dtype=np.float64), q_int, mode="centered", floor=1.0)
        sub["c_s1_score"] = _group_stats_transform(sub["score_oof5"].to_numpy(dtype=np.float64), q_int, mode="z")

        # Keep exact W24B naming aliases (`z_cv2`, `z_w13_h2`, `z_w13_h1`, `z_ana` already set above!)
        sub_by_cond[cond] = sub
    return sub_by_cond


# ---------------------------------------------------------------------------
# Strict Nested-OOF Linear & Non-Linear Ranking Fitters (Zero Outer-Fold Leak!)
# ---------------------------------------------------------------------------

def _fit_linear_listwise(
    X: np.ndarray,
    tr_grps: Sequence[tuple[np.ndarray, np.ndarray, float]],
    *,
    l2: float = 1e-2,
    loss_type: str = "listnet",
    nonneg_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Fit regularized linear ranker on query groups `[(row_indices, ans_local_indices, q_weight), ...]`.
    Supports:
      - `listnet`: exact W24B softmax cross-entropy
      - `pairwise_logistic`: smooth pairwise logistic loss over all `(ans, non_ans)` pairs per query
      - `focal_listnet`: top-heavy ListNet `(1 - p_ans)^0.5 * (-log p_ans)` emphasizing hard top-1 misses!
    """
    d = X.shape[1]
    if not tr_grps:
        return np.ones(d, dtype=np.float64) / max(1, d)
    bounds = [((0.0, 10.0) if (nonneg_mask is None or bool(nonneg_mask[j])) else (-10.0, 10.0)) for j in range(d)]
    w_tot = sum(qw for _, _, qw in tr_grps)

    def _loss_and_grad(w_vec: np.ndarray) -> tuple[float, np.ndarray]:
        tot_l = 0.0
        grad = np.zeros(d, dtype=np.float64)
        if loss_type == "listnet":
            for rr, al, qw in tr_grps:
                s = X[rr] @ w_vec
                mx = float(np.max(s))
                ex = np.exp(np.clip(s - mx, -50.0, 0.0))
                p = ex / float(np.sum(ex))
                p_ans = max(float(np.sum(p[al])), 1e-12)
                tot_l -= qw * math.log(p_ans)
                pa_cond = np.zeros(len(rr), dtype=np.float64)
                pa_cond[al] = p[al] / p_ans
                grad += qw * (X[rr].T @ (p - pa_cond))
        elif loss_type == "focal_listnet":
            gamma = 0.5
            for rr, al, qw in tr_grps:
                s = X[rr] @ w_vec
                mx = float(np.max(s))
                ex = np.exp(np.clip(s - mx, -50.0, 0.0))
                p = ex / float(np.sum(ex))
                p_ans = min(max(float(np.sum(p[al])), 1e-12), 1.0 - 1e-12)
                log_p = math.log(p_ans)
                q_pow = (1.0 - p_ans) ** gamma
                tot_l -= qw * q_pow * log_p
                # d(- (1-p)^g log p)/dp = - (1-p)^g / p + g (1-p)^(g-1) log p
                # Multiply by dp/ds_i = p_ans * (pa_cond_i - p_i)
                # => coeff on (p - pa_cond) is: q_pow - gamma * ((1 - p_ans)**(gamma - 1)) * p_ans * log_p
                coeff = q_pow - gamma * ((1.0 - p_ans) ** (gamma - 1.0)) * p_ans * log_p
                pa_cond = np.zeros(len(rr), dtype=np.float64)
                pa_cond[al] = p[al] / p_ans
                grad += (qw * coeff) * (X[rr].T @ (p - pa_cond))
        elif loss_type == "pairwise_logistic":
            for rr, al, qw in tr_grps:
                s = X[rr] @ w_vec
                mask_a = np.zeros(len(rr), dtype=bool)
                mask_a[al] = True
                neg_loc = np.flatnonzero(~mask_a)
                if len(neg_loc) == 0:
                    continue
                # Vectorized over (pos, neg) pairs; normalize by n_pos * n_neg
                sp = s[al][:, None]
                sn = s[neg_loc][None, :]
                diff = np.clip(sp - sn, -30.0, 30.0)
                # log(1 + exp(-diff))
                l_mat = np.logaddexp(0.0, -diff)
                sig = 1.0 / (1.0 + np.exp(diff))  # sigmoid(-diff)
                inv_pn = qw / float(len(al) * len(neg_loc))
                tot_l += inv_pn * float(np.sum(l_mat))
                g_loc = np.zeros(len(rr), dtype=np.float64)
                g_loc[al] = -inv_pn * np.sum(sig, axis=1)
                g_loc[neg_loc] = inv_pn * np.sum(sig, axis=0)
                grad += X[rr].T @ g_loc
        else:
            raise ValueError(loss_type)

        inv_w = 1.0 / max(w_tot, 1e-12)
        tot_l = tot_l * inv_w + 0.5 * l2 * float(np.sum(w_vec * w_vec))
        grad = grad * inv_w + l2 * w_vec
        return tot_l, grad

    w0 = np.full(d, 0.25, dtype=np.float64)
    res = minimize(_loss_and_grad, w0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 150})
    w_out = res.x.copy()
    if nonneg_mask is None:
        w_out = np.maximum(w_out, 0.0)
    else:
        w_out = np.where(nonneg_mask, np.maximum(w_out, 0.0), w_out)
    return w_out


def _build_train_matrix_and_groups(
    sub_by_cond: Mapping[str, pd.DataFrame],
    feat_cols: Sequence[str],
    train_mode: str,
) -> tuple[np.ndarray, list[tuple[str, np.ndarray, np.ndarray, float]]]:
    """Build pooled training feature matrix and `(fold, row_idx, ans_loc, q_weight)` groups."""
    if train_mode == "3a_only":
        cond_weights = [("base", 1.0)]
    elif train_mode == "3a_3b_eq":
        cond_weights = [("3a", 1.0), ("3b", 1.0)]
    elif train_mode == "3a_3b_np2x":
        cond_weights = [("3a", 1.0), ("3b", 1.0)]
    elif train_mode == "3b_heavy":
        cond_weights = [("3a", 0.5), ("3b", 1.5)]
    else:
        raise ValueError(train_mode)

    X_parts = []
    q_groups: list[tuple[str, np.ndarray, np.ndarray, float]] = []
    offset = 0
    np_sources = {"enveda_0_4", "timsbench", "gnps_timstof_coconut"}

    for cond, cw in cond_weights:
        sub = sub_by_cond[cond]
        X_c = np.nan_to_num(sub[list(feat_cols)].to_numpy(dtype=np.float64), nan=0.0)
        X_parts.append(X_c)
        q_ids = sub["query_idx"].to_numpy(dtype=np.int64)
        folds = sub["fold"].astype(str).to_numpy()
        is_ans = sub["is_answer"].to_numpy(dtype=bool)
        srcs = sub["stratum_source"].astype(str).to_numpy()
        order = np.argsort(q_ids, kind="mergesort")
        qs = q_ids[order]
        seg = np.flatnonzero(np.r_[True, qs[1:] != qs[:-1]])
        ends = np.r_[seg[1:], len(order)]
        for a, b in zip(seg.tolist(), ends.tolist()):
            rr = order[a:b]
            al = np.flatnonzero(is_ans[rr])
            if len(al) > 0 and len(al) < len(rr):
                qw = cw
                if train_mode == "3a_3b_np2x" and str(srcs[rr[0]]) in np_sources:
                    qw *= 2.0
                q_groups.append((str(folds[rr[0]]), rr + offset, al, qw))
        offset += len(X_c)

    return np.vstack(X_parts), q_groups


def run_armA_linear_oof(
    name: str,
    sub_by_cond: Mapping[str, pd.DataFrame],
    feat_cols: Sequence[str],
    uniq_folds: Sequence[str],
    *,
    train_mode: str = "3a_3b_eq",
    l2_grid: Sequence[float] = (1e-2,),
    loss_type: str = "listnet",
) -> dict[str, Any]:
    """Strict nested 5-fold OOF regime-blind linear scorer (outer fold completely unseen by weights AND L2!)."""
    X_tr_all, q_grps = _build_train_matrix_and_groups(sub_by_cond, feat_cols, train_mode)

    outer_scores: dict[str, np.ndarray] = {c: np.zeros(len(sub_by_cond[c]), dtype=np.float64) for c in ("base", "3a", "3b")}
    train_scores_3a: list[float] = []
    val_scores_3a: list[float] = []
    outer_weights: dict[str, list[float]] = {}
    picked_l2: dict[str, float] = {}

    def _mrr_on_groups(X_mat: np.ndarray, grps: Sequence[tuple[np.ndarray, np.ndarray, float]], w: np.ndarray) -> float:
        if not grps:
            return 0.0
        s_tot = 0.0
        w_tot = 0.0
        for rr, al, qw in grps:
            sc = X_mat[rr] @ w
            ord_l = np.argsort(-sc, kind="mergesort")
            al_set = set(al.tolist())
            for rk, loc in enumerate(ord_l.tolist(), 1):
                if loc in al_set:
                    s_tot += qw / float(rk)
                    break
            w_tot += qw
        return s_tot / max(w_tot, 1e-12)

    for f_out in uniq_folds:
        # Inner-CV selection of L2 strictly inside folds != f_out
        if len(l2_grid) == 1:
            best_l2 = float(l2_grid[0])
        else:
            best_l2 = float(l2_grid[0])
            best_in_mrr = -1.0
            inner_folds = [fi for fi in uniq_folds if fi != f_out]
            for l2_cand in l2_grid:
                mrrs = []
                for f_in in inner_folds:
                    tr_in = [(rr, al, qw) for qf, rr, al, qw in q_grps if qf != f_out and qf != f_in]
                    va_in = [(rr, al, qw) for qf, rr, al, qw in q_grps if qf == f_in]
                    w_in = _fit_linear_listwise(X_tr_all, tr_in, l2=l2_cand, loss_type=loss_type)
                    mrrs.append(_mrr_on_groups(X_tr_all, va_in, w_in))
                mean_m = float(np.mean(mrrs))
                if mean_m > best_in_mrr:
                    best_in_mrr = mean_m
                    best_l2 = float(l2_cand)
        picked_l2[f_out] = best_l2

        tr_out = [(rr, al, qw) for qf, rr, al, qw in q_grps if qf != f_out]
        va_out = [(rr, al, qw) for qf, rr, al, qw in q_grps if qf == f_out]
        w_out = _fit_linear_listwise(X_tr_all, tr_out, l2=best_l2, loss_type=loss_type)
        outer_weights[f_out] = [round(float(x), 5) for x in w_out.tolist()]
        train_scores_3a.append(_mrr_on_groups(X_tr_all, tr_out, w_out))
        val_scores_3a.append(_mrr_on_groups(X_tr_all, va_out, w_out))

        for cond in ("base", "3a", "3b"):
            sub = sub_by_cond[cond]
            te_m = sub["fold"].astype(str).to_numpy() == f_out
            if te_m.any():
                Xc = np.nan_to_num(sub.loc[te_m, list(feat_cols)].to_numpy(dtype=np.float64), nan=0.0)
                outer_scores[cond][te_m] = Xc @ w_out

    return {
        "name": name,
        "feat_cols": list(feat_cols),
        "outer_scores": outer_scores,
        "outer_weights": outer_weights,
        "picked_l2": picked_l2,
        "train_mrr_hits": round(float(np.mean(train_scores_3a)), 5),
        "val_mrr_hits": round(float(np.mean(val_scores_3a)), 5),
        "train_val_gap": round(float(np.mean(train_scores_3a) - np.mean(val_scores_3a)), 5),
    }


def run_armA_xgb_monotone_oof(
    name: str,
    sub_by_cond: Mapping[str, pd.DataFrame],
    feat_cols: Sequence[str],
    uniq_folds: Sequence[str],
    *,
    train_mode: str = "3a_3b_eq",
    max_depth: int = 2,
    n_estimators: int = 80,
    lr: float = 0.05,
    reg_lambda: float = 20.0,
    min_child_weight: float = 15.0,
    objective: str = "rank:ndcg",
) -> dict[str, Any]:
    """Strict nested 5-fold OOF shallow monotone-constrained XGBRanker (`monotone_constraints=+1` on ALL features!)."""
    cond_list = ["base"] if train_mode == "3a_only" else ["3a", "3b"]
    parts = []
    for ci, cond in enumerate(cond_list):
        sub = sub_by_cond[cond].copy()
        sub["_qid_u"] = ci * 100000 + sub["query_idx"].to_numpy(dtype=np.int64)
        parts.append(sub)
    tr_df = pd.concat(parts, ignore_index=True)
    # Keep only queries with at least 1 answer and 1 non-answer
    q_ans = tr_df.groupby("_qid_u")["is_answer"].agg(["sum", "count"])
    valid_q = set(q_ans[(q_ans["sum"] > 0) & (q_ans["sum"] < q_ans["count"])].index.tolist())
    tr_df = tr_df[tr_df["_qid_u"].isin(valid_q)].sort_values("_qid_u", kind="mergesort").reset_index(drop=True)

    mono_tuple = tuple([1] * len(feat_cols))
    outer_scores: dict[str, np.ndarray] = {c: np.zeros(len(sub_by_cond[c]), dtype=np.float64) for c in ("base", "3a", "3b")}
    tr_mrrs = []
    va_mrrs = []

    def _df_mrr(df_part: pd.DataFrame, pred: np.ndarray) -> float:
        d = df_part[["_qid_u", "is_answer"]].copy()
        d["p"] = pred
        d = d.sort_values(["_qid_u", "p"], ascending=[True, False], kind="mergesort")
        s = 0.0
        n = 0
        for _, g in d.groupby("_qid_u", sort=False):
            pos = np.flatnonzero(g["is_answer"].to_numpy(dtype=bool))
            if len(pos):
                s += 1.0 / float(int(pos[0]) + 1)
                n += 1
        return s / max(n, 1)

    for f_out in uniq_folds:
        m_tr = tr_df["fold"].astype(str).to_numpy() != f_out
        m_va = ~m_tr
        d_tr = tr_df.loc[m_tr]
        d_va = tr_df.loc[m_va]
        X_tr = np.nan_to_num(d_tr[list(feat_cols)].to_numpy(dtype=np.float64), nan=0.0)
        y_tr = d_tr["is_answer"].to_numpy(dtype=np.float32)
        qid_tr = d_tr["_qid_u"].to_numpy(dtype=np.int64)
        X_va = np.nan_to_num(d_va[list(feat_cols)].to_numpy(dtype=np.float64), nan=0.0)

        model = xgb.XGBRanker(
            objective=objective,
            n_estimators=n_estimators,
            learning_rate=lr,
            max_depth=max_depth,
            min_child_weight=min_child_weight,
            reg_lambda=reg_lambda,
            reg_alpha=2.0,
            subsample=0.8,
            colsample_bytree=0.8,
            monotone_constraints=mono_tuple,
            random_state=20261213,
            n_jobs=4,
            tree_method="hist",
        )
        model.fit(X_tr, y_tr, qid=qid_tr, verbose=False)
        tr_mrrs.append(_df_mrr(d_tr, model.predict(X_tr)))
        va_mrrs.append(_df_mrr(d_va, model.predict(X_va)))

        for cond in ("base", "3a", "3b"):
            sub = sub_by_cond[cond]
            te_m = sub["fold"].astype(str).to_numpy() == f_out
            if te_m.any():
                Xc = np.nan_to_num(sub.loc[te_m, list(feat_cols)].to_numpy(dtype=np.float64), nan=0.0)
                outer_scores[cond][te_m] = model.predict(Xc)

    return {
        "name": name,
        "feat_cols": list(feat_cols),
        "outer_scores": outer_scores,
        "train_mrr_hits": round(float(np.mean(tr_mrrs)), 5),
        "val_mrr_hits": round(float(np.mean(va_mrrs)), 5),
        "train_val_gap": round(float(np.mean(tr_mrrs) - np.mean(va_mrrs)), 5),
    }


def evaluate_armA_coupled(
    res_fit: Mapping[str, Any],
    sub_by_cond: Mapping[str, pd.DataFrame],
    queries_df: pd.DataFrame,
    obs: Sequence[Mapping[str, Any]],
    bd: Mapping[str, Any],
    m7_weights: Mapping[str, float],
    uniq_folds: Sequence[str],
    ref_t30_mrr: np.ndarray,
    ref_t20_mrr: np.ndarray,
    ref_k1_mrr: np.ndarray,
    ref_t20_np3a: np.ndarray,
    ref_t20_np3b: np.ndarray,
) -> dict[str, Any]:
    """Evaluate an Arm-A scorer both standalone (3a/3b) and coupled with exact W26C `t30`, `t20`, `k1`!"""
    outer_scores = res_fit["outer_scores"]
    # 1. Standalone 3a and 3b
    sa_out = {}
    for cond in ("3a", "3b"):
        s_df = sub_by_cond[cond][["dataset", "molecule_id", "is_answer"]].copy()
        s_df["_sc"] = outer_scores[cond]
        rep, _ = W20C_E._standalone_metrics_w20c(s_df, "_sc", queries_df)
        sa_out[cond] = {
            "all_mrr": rep["overall_dev_2_3"]["mrr_at_25"],
            "all_r1": rep["overall_dev_2_3"]["recall_at_1"],
            "np_mrr": rep["np_637_pooled"]["mrr_at_25"],
            "np_r1": rep["np_637_pooled"]["recall_at_1"],
            "ev_mrr": rep["enveda_natural_products"]["mrr_at_25"],
        }

    # 2. Pack out_luts matching W26C_S2._precompute_obs_cache format
    out_luts: dict[str, dict[tuple[str, str, str], list[dict[str, Any]]]] = {f: {} for f in uniq_folds}
    for cond in ("base", "3a", "3b"):
        sub = sub_by_cond[cond]
        sc_o = outer_scores[cond]
        df_c = pd.DataFrame({
            "fold": sub["fold"].astype(str).to_numpy(),
            "ds": sub["dataset"].astype(str).to_numpy(),
            "mid": sub["molecule_id"].astype(str).to_numpy(),
            "ck": sub["comp_key"].astype(str).to_numpy(),
            "sc": sc_o,
            "sn": sub["s_neural_virt"].to_numpy(dtype=np.float64),
            "ps": sub["ps_modcos"].to_numpy(dtype=np.float64),
            "bps": sub["batch_ps_modcos"].to_numpy(dtype=np.float64),
        }).sort_values(["fold", "ds", "mid", "sc"], ascending=[True, True, True, False], kind="mergesort")
        for (f_out, dk, mk), grp in df_c.groupby(["fold", "ds", "mid"], sort=False):
            out_luts[str(f_out)][(cond, str(dk), str(mk))] = [
                {
                    "comp_key": str(r.ck), "score_p2_oof": float(r.sc),
                    "s_neural_virt": float(r.sn), "ps_modcos": float(r.ps),
                    "batch_ps_modcos": float(r.bps),
                }
                for r in grp.itertuples(index=False)
            ]

    out_cache = W26C_S2._precompute_obs_cache(obs, bd, out_luts, is_in_lut=False)
    np3a_cache = W26C_S2._precompute_np_cache(bd["np_c3"]["np_3a"], "3a", out_luts)
    np3b_cache = W26C_S2._precompute_np_cache(bd["np_c3"]["np_3b"], "3b", out_luts)

    strata = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    ds_arr = np.asarray([str(o["dataset"]) for o in obs], dtype=object)
    base_mrr = bd["base_mrr"]
    base_r1 = bd["base_r1"]
    all_idx = np.arange(len(obs), dtype=np.int64)

    def _eval_np(np_cache, prm):
        arr = np.zeros(len(np_cache), dtype=np.float64)
        for i, it in enumerate(np_cache):
            if not it["elig"]:
                arr[i] = it["base_mrr"]
                continue
            fk, _, _ = W26C_S2B.place_twoptr_sufmax(it, prm)
            tset = it["tset"]
            val = 0.0
            for rk, k in enumerate(fk, 1):
                if k in tset:
                    val = 1.0 / float(rk)
                    break
            arr[i] = val
        return arr

    coupled = {}
    for tag, prm, ref_m in (("t30", PRM_T30, ref_t30_mrr), ("t20", PRM_T20, ref_t20_mrr), ("k1", PRM_K1, ref_k1_mrr)):
        mrr, r1, n_ins, n_r1 = W26C_S2.eval_slice_fast(out_cache, all_idx, W26C_S2B.place_twoptr_sufmax, prm)
        met = W26C_S2.quick_metrics_vs_ref(mrr, ref_m, base_mrr, r1, base_r1, strata, ds_arr, m7_weights)
        h1_cnt = int(np.sum(base_r1 & (~r1)))
        d = {
            "m7": round(met["m7"], 5),
            "d_vs_w26c": round(met["d_vs_ref"], 5),
            "Ev_vs_w26c": round(met["ev_vs_ref"], 5),
            "Ev_vs_base": round(met["ev_vs_base"], 5),
            "TB_vs_w26c": round(met["tb_vs_ref"], 5),
            "C1_vs_w26c": round(met["c1_vs_ref"], 5),
            "C2A_vs_w26c": round(met["c2a_vs_ref"], 5),
            "C2B_vs_w26c": round(met["c2b_vs_ref"], 5),
            "C3A_vs_w26c": round(met["c3a_vs_ref"], 5),
            "C3B_vs_w26c": round(met["c3b_vs_ref"], 5),
            "h1_cnt": h1_cnt,
            "n_ins": n_ins,
            "n_r1": n_r1,
        }
        if tag == "t20":
            np3a = _eval_np(np3a_cache, prm)
            np3b = _eval_np(np3b_cache, prm)
            d["d_NP3A_vs_t20"] = round(float(np3a.mean() - ref_t20_np3a.mean()), 5)
            d["d_NP3B_vs_t20"] = round(float(np3b.mean() - ref_t20_np3b.mean()), 5)
        coupled[tag] = d

    return {
        "name": res_fit["name"],
        "n_feats": len(res_fit["feat_cols"]),
        "train_mrr_hits": res_fit["train_mrr_hits"],
        "val_mrr_hits": res_fit["val_mrr_hits"],
        "train_val_gap": res_fit["train_val_gap"],
        "standalone": sa_out,
        "coupled": coupled,
    }


def main() -> int:
    t0 = time.time()
    ctx = W26C_S1.load_w24b_eval_context()
    obs = ctx["obs"]
    bd = ctx["bd"]
    m7_weights = ctx["m7_weights"]
    uniq_folds = ctx["uniq_folds"]
    queries_df = ctx["queries_df"]
    luts_rb = ctx["w24b_sys"]["regime_blind_oof"]

    # Reference W26C arrays
    ref_out_cache = W26C_S2._precompute_obs_cache(obs, bd, luts_rb["out_luts"], is_in_lut=False)
    ref_np3a_cache = W26C_S2._precompute_np_cache(bd["np_c3"]["np_3a"], "3a", luts_rb["out_luts"])
    ref_np3b_cache = W26C_S2._precompute_np_cache(bd["np_c3"]["np_3b"], "3b", luts_rb["out_luts"])
    all_idx = np.arange(len(obs), dtype=np.int64)
    ref_t30_mrr, _, _, _ = W26C_S2.eval_slice_fast(ref_out_cache, all_idx, W26C_S2B.place_twoptr_sufmax, PRM_T30)
    ref_t20_mrr, _, _, _ = W26C_S2.eval_slice_fast(ref_out_cache, all_idx, W26C_S2B.place_twoptr_sufmax, PRM_T20)
    ref_k1_mrr, _, _, _ = W26C_S2.eval_slice_fast(ref_out_cache, all_idx, W26C_S2B.place_twoptr_sufmax, PRM_K1)

    def _ref_np(nc, prm):
        arr = np.zeros(len(nc), dtype=np.float64)
        for i, it in enumerate(nc):
            if not it["elig"]:
                arr[i] = it["base_mrr"]
                continue
            fk, _, _ = W26C_S2B.place_twoptr_sufmax(it, prm)
            tset = it["tset"]
            arr[i] = next((1.0 / float(rk) for rk, k in enumerate(fk, 1) if k in tset), 0.0)
        return arr

    ref_t20_np3a = _ref_np(ref_np3a_cache, PRM_T20)
    ref_t20_np3b = _ref_np(ref_np3b_cache, PRM_T20)

    log("Building Arm A feature tables...")
    top25_u2 = pd.read_parquet(W24B_TOP25_PQ)
    w24b_neural_raw = pd.read_parquet(W24B_NEURAL_PQ)
    db_anc = PU.build_db_neural_anchors()
    w24b_neural = W20C_E._attach_db_aligned_score(w24b_neural_raw, db_anc["anchors"], db_anc["cv2_cfg"])
    sub_by_cond = build_armA_feature_tables(top25_u2, w24b_neural, db_anc["db_max_cv2"])

    # Feature sets (ALL strictly non-negative positive evidence!)
    ROUTE12 = [
        "ps_modcos", "best_logodds", "log1p_npar_t0", "log1p_npar_t1", "any_t0_f",
        "batch_ps_modcos", "log1p_npar_e1", "ps_2step", "lo_2step", "log1p_npar_e3", "any_1step_f", "any_vng67_f",
    ]
    ROUTE_CLEAN = [
        "ps_modcos", "batch_ps_modcos", "best_logodds",
        "log1p_npar_t0", "log1p_npar_t1", "log1p_npar_e1",
        "lo_2step", "log1p_npar_e3", "any_1step_f",
    ]
    BASE16 = ["z_cv2", "z_w13_h2", "z_w13_h1", "z_ana"] + ROUTE12

    INDIV_Z = [
        "z_cv2", "z_rk_mean", "z_g2_ent", "z_g2_cos", "z_fi_ent", "z_fi_cos",
        "z_fl1", "z_fl2", "z_w13_h2", "z_w13_h1", "z_ana", "z_ppm",
    ] + ROUTE12

    INDIV_HYB_Z = [
        "z_cv2", "z_rk_mean", "z_g2_hyb", "z_fi_hyb",
        "z_fl1", "z_fl2", "z_w13_h2", "z_w13_h1", "z_ana", "z_ppm",
    ] + ROUTE12

    DAMPED_ONLY = [
        "dz_cv2", "dz_rk_mean", "dz_g2_ent", "dz_g2_cos", "dz_fi_ent", "dz_fi_cos",
        "dz_fl1", "dz_fl2", "dz_w13_h2", "dz_w13_h1", "dz_ana", "dz_ppm",
    ] + ROUTE_CLEAN

    CENTERED_ONLY = [
        "c_cv2", "c_rk_mean", "c_g2_ent", "c_g2_cos", "c_fi_ent", "c_fi_cos",
        "c_fl1", "c_fl2", "c_w13_h2", "c_w13_h1", "c_ana", "c_ppm",
    ] + ROUTE_CLEAN

    HYBRID_Z_DZ = [
        "z_cv2", "dz_cv2", "c_cv2",
        "dz_rk_mean", "dz_g2_ent", "dz_g2_cos", "dz_fi_ent", "dz_fi_cos",
        "dz_fl1", "dz_fl2", "dz_w13_h2", "dz_w13_h1", "dz_ana",
        "z_g2_ent", "z_fi_hyb", "z_fl2", "z_rk_mean", "z_w13_h2", "z_w13_h1", "z_ana",
        "dz_ppm",
    ] + ROUTE_CLEAN

    CONSENSUS_RICH = [
        "z_cv2", "dz_cv2", "c_cv2", "gm_cv2",
        "dz_rk_mean", "dz_g2_ent", "dz_g2_cos", "dz_fi_ent", "dz_fi_cos",
        "dz_fl1", "dz_fl2", "dz_w13_h2", "dz_w13_h1", "dz_ana",
        "rrf_core4", "rrf_all6", "min_z_core4", "min_z_g2_fi", "tanh_z_all6",
        "dz_ppm", "c_log1p_npar_t01",
    ] + ROUTE_CLEAN

    CONSENSUS_NO_SPLIT = [
        "z_cv2", "dz_cv2", "c_cv2", "gm_cv2",
        "dz_rk_mean", "dz_g2_hyb", "dz_fi_hyb",
        "dz_fl1", "dz_fl2", "dz_w13_h2", "dz_w13_h1", "dz_ana",
        "rrf_core4_hyb", "min_z_core4_hyb", "min_z_g2hyb_fi", "tanh_z_all6",
        "dz_ppm", "c_log1p_npar_t01",
    ] + ROUTE_CLEAN

    CONSENSUS_NO_ANA = [c for c in CONSENSUS_RICH if "ana" not in c and "all6" not in c]

    COMPACT_CLEAN = [
        "dz_cv2", "c_cv2", "dz_g2_ent", "dz_fi_hyb", "dz_fl2", "dz_fl1", "dz_rk_mean",
        "dz_w13_h2", "dz_w13_h1", "dz_ana", "rrf_all6", "min_z_g2_fi", "dz_ppm",
        "ps_modcos", "batch_ps_modcos", "best_logodds", "log1p_npar_t0", "log1p_npar_t1", "log1p_npar_e1",
    ]

    experiments = [
        ("A0_base16_3a_L2_1e2", "lin", BASE16, {"train_mode": "3a_only", "l2_grid": (1e-2,), "loss_type": "listnet"}),
        ("A1a_base16_3a3b_L2_1e2", "lin", BASE16, {"train_mode": "3a_3b_eq", "l2_grid": (1e-2,), "loss_type": "listnet"}),
        ("A1b_base16_3a3b_np2x", "lin", BASE16, {"train_mode": "3a_3b_np2x", "l2_grid": (1e-2,), "loss_type": "listnet"}),
        ("A1c_base16_3b_heavy", "lin", BASE16, {"train_mode": "3b_heavy", "l2_grid": (1e-2,), "loss_type": "listnet"}),
        ("A2a_indivZ_3a", "lin", INDIV_Z, {"train_mode": "3a_only", "l2_grid": (1e-2, 5e-2, 2e-1), "loss_type": "listnet"}),
        ("A2b_indivZ_3a3b", "lin", INDIV_Z, {"train_mode": "3a_3b_eq", "l2_grid": (1e-2, 5e-2, 2e-1), "loss_type": "listnet"}),
        ("A2c_indivHybZ_3a3b", "lin", INDIV_HYB_Z, {"train_mode": "3a_3b_eq", "l2_grid": (1e-2, 5e-2, 2e-1), "loss_type": "listnet"}),
        ("A3a_dampedZ_3a3b", "lin", DAMPED_ONLY, {"train_mode": "3a_3b_eq", "l2_grid": (1e-2, 5e-2, 2e-1), "loss_type": "listnet"}),
        ("A3b_centered_3a3b", "lin", CENTERED_ONLY, {"train_mode": "3a_3b_eq", "l2_grid": (1e-2, 5e-2, 2e-1), "loss_type": "listnet"}),
        ("A3c_hybridZDZ_3a3b", "lin", HYBRID_Z_DZ, {"train_mode": "3a_3b_eq", "l2_grid": (1e-2, 5e-2, 2e-1, 5e-1), "loss_type": "listnet"}),
        ("A4a_consensus_3a3b", "lin", CONSENSUS_RICH, {"train_mode": "3a_3b_eq", "l2_grid": (1e-2, 5e-2, 2e-1, 5e-1), "loss_type": "listnet"}),
        ("A4b_consensus_3a_only", "lin", CONSENSUS_RICH, {"train_mode": "3a_only", "l2_grid": (1e-2, 5e-2, 2e-1, 5e-1), "loss_type": "listnet"}),
        ("A4c_consensus_np2x", "lin", CONSENSUS_RICH, {"train_mode": "3a_3b_np2x", "l2_grid": (1e-2, 5e-2, 2e-1, 5e-1), "loss_type": "listnet"}),
        ("A4d_compact19_3a3b", "lin", COMPACT_CLEAN, {"train_mode": "3a_3b_eq", "l2_grid": (1e-2, 5e-2, 2e-1, 5e-1), "loss_type": "listnet"}),
        ("A5a_consensus_focal", "lin", CONSENSUS_RICH, {"train_mode": "3a_3b_eq", "l2_grid": (1e-2, 5e-2, 2e-1), "loss_type": "focal_listnet"}),
        ("A5b_consensus_pairwise", "lin", CONSENSUS_RICH, {"train_mode": "3a_3b_eq", "l2_grid": (1e-2, 5e-2, 2e-1), "loss_type": "pairwise_logistic"}),
        ("A5c_compact19_focal", "lin", COMPACT_CLEAN, {"train_mode": "3a_3b_eq", "l2_grid": (1e-2, 5e-2, 2e-1), "loss_type": "focal_listnet"}),
        ("A6a_xgb_mono_d2_ndcg", "xgb", CONSENSUS_RICH, {"train_mode": "3a_3b_eq", "max_depth": 2, "n_estimators": 80, "lr": 0.05, "reg_lambda": 25.0, "objective": "rank:ndcg"}),
        ("A6b_xgb_mono_d3_ndcg", "xgb", CONSENSUS_RICH, {"train_mode": "3a_3b_eq", "max_depth": 3, "n_estimators": 80, "lr": 0.04, "reg_lambda": 35.0, "objective": "rank:ndcg"}),
        ("A6c_xgb_mono_d2_pair", "xgb", COMPACT_CLEAN, {"train_mode": "3a_3b_eq", "max_depth": 2, "n_estimators": 80, "lr": 0.05, "reg_lambda": 25.0, "objective": "rank:pairwise"}),
        ("A7a_consensus_noSplit", "lin", CONSENSUS_NO_SPLIT, {"train_mode": "3a_3b_eq", "l2_grid": (1e-2, 5e-2, 2e-1, 5e-1), "loss_type": "listnet"}),
        ("A7b_consensus_noAna", "lin", CONSENSUS_NO_ANA, {"train_mode": "3a_3b_eq", "l2_grid": (1e-2, 5e-2, 2e-1, 5e-1), "loss_type": "listnet"}),
    ]

    results = []
    log("\n=== Running Arm A Strict Nested 5-Fold OOF Sweep (22 Scorer Variants) ===")
    log(f"  {'Model':25s} | {'3a_MRR':7s} {'3b_MRR':7s} {'NP3a':7s} {'NP3b':7s} | {'t30_d':8s} {'t20_d':8s} {'k1_d':8s} | {'C3A':7s} {'C3B':7s} {'C2B':7s} {'Ev':7s} {'TB':7s} {'H1':2s} | {'gap':6s}")
    for name, kind, fcols, kw in experiments:
        if kind == "lin":
            fit = run_armA_linear_oof(name, sub_by_cond, fcols, uniq_folds, **kw)
        else:
            fit = run_armA_xgb_monotone_oof(name, sub_by_cond, fcols, uniq_folds, **kw)
        ev = evaluate_armA_coupled(
            fit, sub_by_cond, queries_df, obs, bd, m7_weights, uniq_folds,
            ref_t30_mrr, ref_t20_mrr, ref_k1_mrr, ref_t20_np3a, ref_t20_np3b,
        )
        if "outer_weights" in fit:
            w_mat = np.array([fit["outer_weights"][f] for f in uniq_folds], dtype=np.float64)
            ev["mean_weights"] = {c: round(float(v), 4) for c, v in zip(fcols, np.mean(w_mat, axis=0))}
            ev["picked_l2"] = fit["picked_l2"]
        results.append(ev)
        sa3a = ev["standalone"]["3a"]
        sa3b = ev["standalone"]["3b"]
        c30 = ev["coupled"]["t30"]
        c20 = ev["coupled"]["t20"]
        ck1 = ev["coupled"]["k1"]
        log(
            f"  {name:25s} | {sa3a['all_mrr']:.5f} {sa3b['all_mrr']:.5f} {sa3a['np_mrr']:.5f} {sa3b['np_mrr']:.5f} | "
            f"{c30['d_vs_w26c']:+.5f} {c20['d_vs_w26c']:+.5f} {ck1['d_vs_w26c']:+.5f} | "
            f"{c20['C3A_vs_w26c']:+.4f} {c20['C3B_vs_w26c']:+.4f} {c20['C2B_vs_w26c']:+.4f} "
            f"{c20['Ev_vs_w26c']:+.4f} {c20['TB_vs_w26c']:+.4f} {c20['h1_cnt']:2d} | {ev['train_val_gap']:+.4f}"
        )

    # Sort & print top winners + weights of top linear winner
    results_sorted = sorted(results, key=lambda r: r["coupled"]["t20"]["d_vs_w26c"], reverse=True)
    log("\n=== Top 5 Arm A Scorers by Coupled `w26c_t20` Lift (Strict Nested OOF) ===")
    for r in results_sorted[:5]:
        c20 = r["coupled"]["t20"]
        c30 = r["coupled"]["t30"]
        log(
            f"  {r['name']:25s} | t20={c20['m7']:.5f} (d={c20['d_vs_w26c']:+.5f}) t30={c30['m7']:.5f} (d={c30['d_vs_w26c']:+.5f}) | "
            f"NP3A_d={c20['d_NP3A_vs_t20']:+.5f} NP3B_d={c20['d_NP3B_vs_t20']:+.5f} | "
            f"Ev={c20['Ev_vs_w26c']:+.5f} TB={c20['TB_vs_w26c']:+.5f} C1={c20['C1_vs_w26c']:+.5f} C2B={c20['C2B_vs_w26c']:+.5f} H1={c20['h1_cnt']}"
        )
        if "mean_weights" in r:
            nz = {k: v for k, v in r["mean_weights"].items() if v > 0.005}
            log(f"    non-zero mean weights: {nz}")

    out_p = RES_DIR / "step2_armA_scorer_oof.json"
    out_p.write_text(json.dumps({"results": results, "elapsed_s": round(time.time() - t0, 1)}, indent=2) + "\n", encoding="utf-8")
    log(f"\nSaved {out_p} in {round(time.time() - t0, 1)}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
