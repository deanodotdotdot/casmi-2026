#!/usr/bin/env python3
"""Wave 26B Phase 2 — Fast 0-CU Coupling Check directly atop merged Wave 27A (`main@2c178ee3`).

Couples BOTH `w26b_mitm_k25q4` (`K=25, Q=4`) and `w26b_mitm_k30q5` (`K=30, Q=5`) with Wave 27A's
exact `C1_centered_3a_only` 21-weight Stage-2 scorer + `sufmax_v2` (`t0_gf05` + `gap_p2` + `a_np`)
placement across ALL 4 Wave 27A modes:
  - `v2_u2_c1_sufmax2_flag` (`tau1=3.0, a_gap=0.3, a_np=0.0, t0_gf05`)
  - `v2_u2_c1_sufmax2_frnt` (`tau1=3.0, a_gap=0.3, a_np=0.5, t0_gf05`)
  - `v2_u2_c1_sufmax2_t275` (`tau1=2.75, a_gap=0.3, a_np=0.5, t0_gf05`)
  - `v2_u2_c1_sufmax2_k1`   (`allow_r1=False, t0_gf05`)
on BOTH `base_0501` (new public all-time best 0.508 without `w22b`) AND `base_0501_w22b`, under:
  (a) Wave 27A's exact frozen `V2_U2_C1_STAGE2_WEIGHTS` (unedited & with `r1_require_1step=True`),
      compared apples-to-apples vs `w24b + w27a` frozen PROD;
  (b) 5-fold OOF refit of the exact 21 `C1_centered_3a_only` weights on `w26b`'s pool (unedited &
      with `r1_require_1step=True`), compared apples-to-apples vs `w24b + w27a` 5-fold OOF.

First hard-asserts exact 5-decimal-place parity on `w24b_u2` against merged `w27a` (`main@2c178ee3`).
Zero GPU compute (0.0 CU), zero CASMI reads, zero `sealed_1_3` reads, zero `final_slice_t1` overlap.
"""
from __future__ import annotations

import argparse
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
import pyarrow.parquet as pq  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.evaluation.orthogonal_scorecard import DEV_DATASET_HASHES, DEV_FOLDS, KEY_COLS  # noqa: E402
from pipeline.fiora_timstof.prod_scorer import blend_fiora_into_glacier_slot  # noqa: E402
from pipeline.isomer_rank import combiner as rank_combiner  # noqa: E402
from pipeline.isomer_rank import scorers as rank_scorers  # noqa: E402
from pipeline.isomer_rank import spectral_combiner_v2 as scv2  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402
from pipeline.results.w18_c2a_full16_w13c1.eval_up16_pooling import (  # noqa: E402
    PoolPolicy,
    pool_per_scan_scores,
)
from pipeline.results.w19a_mass_vnp import phase2_eval_coupled_boardsim as W19A_E  # noqa: E402
from pipeline.results.w19a_mass_vnp import placement_utils as PU  # noqa: E402
from pipeline.results.w20c_mass_vnp_v2 import phase2_eval_coupled_boardsim as W20C_E  # noqa: E402
from pipeline.results.w22b_lib_promotion_guard.eval_boardsim_oof import (  # noqa: E402
    make_c1_sensitivity_presets,
)
from pipeline.results.w26b_c3_2step_mitm_reach import phase2_build_delta_pool as P2B  # noqa: E402
from pipeline.results.w26b_c3_2step_mitm_reach import phase2_diagnostics as P2D  # noqa: E402
from pipeline.results.w26b_c3_2step_mitm_reach import phase2_eval_coupled_boardsim as P2E  # noqa: E402

# Exact Wave 27A frozen constants from merged `main@2c178ee3:pipeline/isomer_rank/mass_vnp.py`
W27A_C1_SCALES: tuple[float, ...] = (
    3.0, 0.05, 0.10, 0.10, 0.10, 0.10, 0.04, 0.04, 0.04, 20.0, 0.80, 1.0,
)
W27A_C1_WEIGHTS: tuple[float, ...] = (
    0.38892, 0.43422, 0.67624, 0.25370, 0.34328, 0.06054,
    0.29537, 0.38712, 0.35022, 0.12139, 0.44956, 0.12250,
    0.41946, 0.13431, 0.40238, 1.82534, 1.22038, 0.69116,
    0.01408, 0.11090, 0.22202,
)
W27A_C1_FEAT_COLS: list[str] = [
    "c_cv2", "c_rk_mean", "c_g2_ent", "c_g2_cos", "c_fi_ent", "c_fi_cos",
    "c_fl1", "c_fl2", "c_w13_h2", "c_w13_h1", "c_ana", "c_ppm",
    "ps_modcos", "batch_ps_modcos", "best_logodds",
    "log1p_npar_t0", "log1p_npar_t1", "log1p_npar_e1",
    "lo_2step", "log1p_npar_e3", "any_1step_f",
]
W27A_MODES: dict[str, dict[str, Any]] = {
    "v2_u2_c1_sufmax2_flag": {
        "allow_r1": True, "tau1": 3.0, "r1_lib_gate": 0.60, "r1_ref": "dmax",
        "delta_r2": 2.0, "delta_tail": 0.5, "k_max": 25,
        "mg2": 0.5, "mfi": 0.5, "a_gap": 0.3, "a_np": 0.0,
    },
    "v2_u2_c1_sufmax2_frnt": {
        "allow_r1": True, "tau1": 3.0, "r1_lib_gate": 0.60, "r1_ref": "dmax",
        "delta_r2": 2.0, "delta_tail": 0.5, "k_max": 25,
        "mg2": 0.5, "mfi": 0.5, "a_gap": 0.3, "a_np": 0.5,
    },
    "v2_u2_c1_sufmax2_t275": {
        "allow_r1": True, "tau1": 2.75, "r1_lib_gate": 0.60, "r1_ref": "dmax",
        "delta_r2": 2.0, "delta_tail": 0.5, "k_max": 25,
        "mg2": 0.5, "mfi": 0.5, "a_gap": 0.3, "a_np": 0.5,
    },
    "v2_u2_c1_sufmax2_k1": {
        "allow_r1": False, "tau1": 99.0, "r1_lib_gate": 0.60, "r1_ref": "dmax",
        "delta_r2": 2.0, "delta_tail": 0.5, "k_max": 25,
        "mg2": 0.5, "mfi": 0.5, "a_gap": 0.0, "a_np": 0.0,
    },
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_db_g2_fiora_luts() -> dict[str, dict[tuple[str, str], dict[str, float]]]:
    """Build exact Wave 27A Tier-0 DB `g2_hybrid` and `fiora_hybrid` LUTs (bit-identical to
    `w27a/step1_parity_and_xray.py:build_rich_db_channel_luts`)."""
    t0 = time.time()
    dev_ds = sorted(DEV_DATASET_HASHES.keys())
    BAD.assert_no_casmi(dev_ds)
    ds_filt = [("dataset", "in", dev_ds)]

    mols = pq.read_table(
        INPUTS / "dev04_cube" / "molecules.parquet",
        filters=[("is_dev04", "==", True), ("fold", "in", list(DEV_FOLDS)), ("dataset", "in", dev_ds)],
    ).to_pandas().reset_index(drop=True)
    mols["mol_idx"] = np.arange(len(mols), dtype=np.int32)
    n_mol = len(mols)

    sl_df = pd.read_parquet(PU.UP16_PACK_DIR / "up16_shortlist.parquet")
    scans_df = pd.read_parquet(PU.UP16_PACK_DIR / "up16_scans_meta.parquet").sort_values("scan_global_id").reset_index(drop=True)
    ps_e4 = pd.read_parquet(PU.UP16_SCORED_DIR / "per_scan_ens4.parquet")
    ps_fl = pd.read_parquet(PU.UP16_SCORED_DIR / "per_scan_flare.parquet")
    ps_g2 = pd.read_parquet(PU.UP16_SCORED_DIR / "per_scan_glacier_v2.parquet")

    sl_by_mol = {int(mi): g["cand_row_idx"].to_numpy(np.int32) for mi, g in sl_df.sort_values(["mol_idx", "cand_row_idx"]).groupby("mol_idx", sort=True)}
    sc_by_mol = {int(mi): g["scan_global_id"].to_numpy(np.int32) for mi, g in scans_df.sort_values(["mol_idx", "scan_idx"]).groupby("mol_idx", sort=True)}
    mol_slices, cur = [], 0
    for mi in sorted(set(sl_by_mol) & set(sc_by_mol)):
        c_rows, sgids = sl_by_mol[mi], sc_by_mol[mi]
        mol_slices.append((mi, cur, len(c_rows), c_rows, sgids))
        cur += len(sgids) * len(c_rows)
    n_cands = len(sl_df)

    fiora_df = pq.read_table(PU.FIORA_SCORES_PQ, columns=["dataset", "molecule_id", "key", "orig_row", "fiora_u16_hybrid"]).to_pandas()
    sl_fiora = sl_df[["dataset", "molecule_id", "key", "orig_row"]].merge(
        fiora_df, on=["dataset", "molecule_id", "key", "orig_row"], how="left", validate="one_to_one"
    )
    fiora_hyb = sl_fiora["fiora_u16_hybrid"].to_numpy(np.float64)

    ch_ic = pq.read_table(INPUTS / "dev04_cube" / "channels" / "iceberg_backfill.parquet", filters=ds_filt).to_pandas()
    sl_ic = sl_df.merge(ch_ic[[*KEY_COLS, "iceberg_hybrid"]], on=list(KEY_COLS), how="left", validate="one_to_one")
    s_mol = sl_ic["mol_idx"].to_numpy(dtype=np.int64)
    ic_sl = sl_ic["iceberg_hybrid"].to_numpy(dtype=np.float64)

    p_u = PoolPolicy("u", adduct_tier="uniform")
    p_l10 = PoolPolicy("l10", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.10)
    p_l15 = PoolPolicy("l15", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.15)
    rk_parts = [pool_per_scan_scores(ps_e4[k].to_numpy(np.float64), scans_df, mol_slices, n_cands, p_l10) for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")]
    rk_v = rank_scorers.combine_checkpoint_cosines(rk_parts, s_mol, mode="zscore_mean")
    g2_v = pool_per_scan_scores(ps_g2["g2_hybrid"].to_numpy(np.float64), scans_df, mol_slices, n_cands, p_u)
    f1_v = pool_per_scan_scores(ps_fl["flare_v1"].to_numpy(np.float64), scans_df, mol_slices, n_cands, p_l15)
    f2_v = pool_per_scan_scores(ps_fl["flare_v2"].to_numpy(np.float64), scans_df, mol_slices, n_cands, p_l10)

    cv2_ship, _ = scv2.load_config(ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json")
    w_ship = rank_combiner.resolve(J.ENS4_WEIGHT_SET)
    b_w, c_w = float(w_ship["b"]), float(w_ship["c"])
    regimes = mols["regime"].astype(str).tolist()
    g2_fiora, _ = blend_fiora_into_glacier_slot(
        g2_v, fiora_hyb, s_mol, np.arange(n_cands, dtype=np.int64), n_mol, 0.14, fill_na_k=True
    )
    base_anchor = b_w * np.nan_to_num(rk_v, nan=0.0) + np.where(np.isfinite(g2_fiora), c_w * g2_fiora, 0.0)
    sp_cv2_fiora, _ = scv2.apply_combiner(
        cv2_ship, s_mol, np.arange(n_cands, dtype=np.int64), n_mol,
        {"ranker": rk_v, "glacier": g2_fiora, "flare_v1": f1_v, "flare_v2": f2_v, "iceberg": ic_sl},
        base_anchor, regimes,
    )

    order = np.argsort(s_mol, kind="mergesort")
    m_sorted = s_mol[order]
    starts = np.searchsorted(m_sorted, np.arange(n_mol))
    ends = np.r_[starts[1:], len(m_sorted)]
    mol_ds = mols["dataset"].astype(str).tolist()
    mol_id = mols["molecule_id"].astype(str).tolist()
    keys_sl = sl_ic["key"].astype(str).to_numpy()

    db_g2: dict[tuple[str, str], dict[str, float]] = {}
    db_fi: dict[tuple[str, str], dict[str, float]] = {}
    for mi in range(n_mol):
        a, b = int(starts[mi]), int(ends[mi])
        if b <= a:
            continue
        rows = order[a:b]
        dm = (mol_ds[mi], mol_id[mi])
        best_r: dict[str, int] = {}
        for r in rows.tolist():
            k = str(keys_sl[r])
            sv = float(sp_cv2_fiora[r])
            if k not in best_r or (math.isfinite(sv) and sv > float(sp_cv2_fiora[best_r[k]])):
                best_r[k] = r
        db_g2[dm] = {k: float(g2_v[r]) for k, r in best_r.items()}
        db_fi[dm] = {k: float(fiora_hyb[r]) for k, r in best_r.items()}

    log(f"Built exact Tier-0 DB g2/fiora LUTs for {len(db_g2):,} mols in {time.time() - t0:.1f}s")
    return {"g2": db_g2, "fiora": db_fi}


def _centered_within_mol(vals: np.ndarray, mol_ids: np.ndarray, scale: float) -> np.ndarray:
    n = len(vals)
    out = np.zeros(n, dtype=np.float64)
    if n == 0:
        return out
    arr = np.asarray(vals, dtype=np.float64)
    mi = np.asarray(mol_ids, dtype=np.int64)
    inv_scale = 1.0 / max(float(scale), 1e-12)
    order = np.argsort(mi, kind="mergesort")
    ms = mi[order]
    cuts = np.flatnonzero(np.r_[True, ms[1:] != ms[:-1], True])
    for a, b in zip(cuts[:-1], cuts[1:]):
        idx = order[a:b]
        v = arr[idx]
        fin = np.isfinite(v)
        if int(fin.sum()) >= 2:
            vf = v[fin]
            out[idx[fin]] = (vf - float(np.mean(vf))) * inv_scale
    return out


def build_c1_feature_tables(
    cand_df: pd.DataFrame,
    neural_df: pd.DataFrame,
    *,
    anacross_3a_col: str = "anacross_3a",
    anacross_3b_col: str = "anacross_3b",
) -> dict[str, pd.DataFrame]:
    """Exact bit-for-bit Wave 27A `C1_centered_3a_only` 21-feature table builder."""
    ndf = neural_df[[
        "dataset", "molecule_id", "smiles",
        "rk_mean", "g2_hybrid", "g2_ent", "g2_cos",
        "fiora_hybrid", "fiora_entropy", "fiora_cosine",
        "flare_v1", "flare_v2", "w13_h2", "w13_h1",
        anacross_3a_col, anacross_3b_col, "s_neural_virt",
    ]].copy()
    ndf = ndf.rename(columns={anacross_3a_col: "_ana_3a", anacross_3b_col: "_ana_3b"})
    merged = cand_df.merge(ndf, on=["dataset", "molecule_id", "smiles"], how="left", validate="many_to_one")
    assert int(merged["s_neural_virt"].isna().sum()) == 0
    merged["anacross_cond"] = np.where(
        merged["condition"].astype(str) == "3b",
        merged["_ana_3b"].to_numpy(dtype=np.float64),
        merged["_ana_3a"].to_numpy(dtype=np.float64),
    )

    # Exact route/parent features matching `mass_vnp.score_stage2_c1_centered`
    lo1_raw = np.nan_to_num(merged["best_logodds"].to_numpy(dtype=np.float64), nan=-10.0, posinf=0.0, neginf=-10.0)
    merged["best_logodds"] = np.where(lo1_raw > -9.0, lo1_raw, 0.0)
    nt0 = np.maximum(np.nan_to_num(merged["n_par_t0"].to_numpy(dtype=np.float64), nan=0.0), 0.0)
    nt1 = np.maximum(np.nan_to_num(merged["n_par_t1"].to_numpy(dtype=np.float64), nan=0.0), 0.0)
    ne1 = np.maximum(np.nan_to_num(merged["n_par_e1"].to_numpy(dtype=np.float64), nan=0.0), 0.0)
    lo3_raw = np.nan_to_num(merged["lo_2step"].to_numpy(dtype=np.float64), nan=-10.0, posinf=0.0, neginf=-10.0)
    merged["lo_2step"] = np.where(lo3_raw > -9.0, np.clip(lo3_raw, -4.0, 6.0), 0.0)
    ne3 = np.maximum(np.nan_to_num(merged["n_par_e3"].to_numpy(dtype=np.float64), nan=0.0), 0.0)

    merged["ps_modcos"] = np.nan_to_num(merged["ps_modcos"].to_numpy(dtype=np.float64), nan=0.0)
    merged["batch_ps_modcos"] = np.nan_to_num(merged["batch_ps_modcos"].to_numpy(dtype=np.float64), nan=0.0)
    merged["log1p_npar_t0"] = np.log1p(nt0)
    merged["log1p_npar_t1"] = np.log1p(nt1)
    merged["log1p_npar_e1"] = np.log1p(ne1)
    merged["log1p_npar_e3"] = np.log1p(ne3)
    merged["any_1step_f"] = ((nt0 + nt1 + ne1) > 0.0).astype(np.float64)

    ppm_arr = merged["mass_err_ppm"].to_numpy(dtype=np.float64)
    merged["neg_abs_ppm"] = np.where(np.isfinite(ppm_arr), -np.abs(ppm_arr), np.nan)

    ch_specs = [
        ("s_neural_virt", "c_cv2", 3.0),
        ("rk_mean", "c_rk_mean", 0.05),
        ("g2_ent", "c_g2_ent", 0.10),
        ("g2_cos", "c_g2_cos", 0.10),
        ("fiora_entropy", "c_fi_ent", 0.10),
        ("fiora_cosine", "c_fi_cos", 0.10),
        ("flare_v1", "c_fl1", 0.04),
        ("flare_v2", "c_fl2", 0.04),
        ("w13_h2", "c_w13_h2", 0.04),
        ("w13_h1", "c_w13_h1", 20.0),
        ("anacross_cond", "c_ana", 0.80),
        ("neg_abs_ppm", "c_ppm", 1.0),
    ]
    sub_by_cond: dict[str, pd.DataFrame] = {}
    for cond in ("base", "3a", "3b"):
        sub = merged[merged["condition"] == cond].copy().reset_index(drop=True)
        q_int = sub["query_idx"].to_numpy(dtype=np.int64)
        for src_col, dst_col, sc in ch_specs:
            sub[dst_col] = _centered_within_mol(sub[src_col].to_numpy(dtype=np.float64), q_int, sc)
        sub_by_cond[cond] = sub
    return sub_by_cond


def _fit_linear_listnet(X: np.ndarray, tr_grps: Sequence[tuple[np.ndarray, np.ndarray, float]], *, l2: float) -> np.ndarray:
    d = X.shape[1]
    if not tr_grps:
        return np.ones(d, dtype=np.float64) / max(1, d)
    bounds = [(0.0, 10.0) for _ in range(d)]
    w_tot = sum(qw for _, _, qw in tr_grps)

    def _loss_and_grad(w_vec: np.ndarray) -> tuple[float, np.ndarray]:
        tot_l = 0.0
        grad = np.zeros(d, dtype=np.float64)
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
        inv_w = 1.0 / max(w_tot, 1e-12)
        return tot_l * inv_w + 0.5 * l2 * float(np.sum(w_vec * w_vec)), grad * inv_w + l2 * w_vec

    w0 = np.full(d, 0.25, dtype=np.float64)
    res = minimize(_loss_and_grad, w0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 150})
    return np.maximum(res.x.copy(), 0.0)


def fit_c1_oof_weights(
    sub_by_cond: Mapping[str, pd.DataFrame],
    uniq_folds: Sequence[str],
    *,
    l2_grid: Sequence[float] = (1e-2, 5e-2, 2e-1, 5e-1),
) -> dict[str, Any]:
    """Exact Wave 27A 5-fold outer OOF + inner-CV L2 fit on `base` (`3a`-only) condition."""
    sub = sub_by_cond["base"]
    X = np.nan_to_num(sub[W27A_C1_FEAT_COLS].to_numpy(dtype=np.float64), nan=0.0)
    q_ids = sub["query_idx"].to_numpy(dtype=np.int64)
    folds = sub["fold"].astype(str).to_numpy()
    is_ans = sub["is_answer"].to_numpy(dtype=bool)
    order = np.argsort(q_ids, kind="mergesort")
    qs = q_ids[order]
    seg = np.flatnonzero(np.r_[True, qs[1:] != qs[:-1]])
    ends = np.r_[seg[1:], len(order)]
    q_grps: list[tuple[str, np.ndarray, np.ndarray, float]] = []
    for a, b in zip(seg.tolist(), ends.tolist()):
        rr = order[a:b]
        al = np.flatnonzero(is_ans[rr])
        if len(al) > 0 and len(al) < len(rr):
            q_grps.append((str(folds[rr[0]]), rr, al, 1.0))

    def _mrr(grps, w):
        s_tot = 0.0
        for rr, al, qw in grps:
            sc = X[rr] @ w
            ord_l = np.argsort(-sc, kind="mergesort")
            al_set = set(al.tolist())
            for rk, loc in enumerate(ord_l.tolist(), 1):
                if loc in al_set:
                    s_tot += qw / float(rk)
                    break
        return s_tot / max(len(grps), 1)

    outer_weights: dict[str, np.ndarray] = {}
    picked_l2: dict[str, float] = {}
    for f_out in uniq_folds:
        best_l2, best_in = float(l2_grid[0]), -1.0
        for l2_c in l2_grid:
            ms = []
            for f_in in uniq_folds:
                if f_in == f_out:
                    continue
                tr_in = [(rr, al, qw) for qf, rr, al, qw in q_grps if qf != f_out and qf != f_in]
                va_in = [(rr, al, qw) for qf, rr, al, qw in q_grps if qf == f_in]
                ms.append(_mrr(va_in, _fit_linear_listnet(X, tr_in, l2=l2_c)))
            mm = float(np.mean(ms))
            if mm > best_in:
                best_in, best_l2 = mm, float(l2_c)
        picked_l2[f_out] = best_l2
        tr_out = [(rr, al, qw) for qf, rr, al, qw in q_grps if qf != f_out]
        outer_weights[f_out] = _fit_linear_listnet(X, tr_out, l2=best_l2)
    mean_w = np.mean([outer_weights[f] for f in uniq_folds], axis=0)
    return {
        "outer_weights": outer_weights,
        "mean_weights": mean_w,
        "picked_l2": picked_l2,
    }


def build_c1_luts(
    sub_by_cond: Mapping[str, pd.DataFrame],
    uniq_folds: Sequence[str],
    *,
    weights_by_fold: Mapping[str, np.ndarray] | None = None,
    frozen_weights: Sequence[float] | None = None,
) -> dict[str, dict[tuple[str, str, str], list[dict[str, Any]]]]:
    luts: dict[str, dict[tuple[str, str, str], list[dict[str, Any]]]] = {f: {} for f in uniq_folds}
    w_frz = np.asarray(frozen_weights, dtype=np.float64) if frozen_weights is not None else None
    for cond in ("base", "3a", "3b"):
        sub = sub_by_cond[cond]
        X = np.nan_to_num(sub[W27A_C1_FEAT_COLS].to_numpy(dtype=np.float64), nan=0.0)
        fc = sub["fold"].astype(str).to_numpy()
        sc = np.zeros(len(sub), dtype=np.float64)
        if w_frz is not None:
            sc = X @ w_frz
        else:
            assert weights_by_fold is not None
            for f_out in uniq_folds:
                m = fc == f_out
                if m.any():
                    sc[m] = X[m] @ np.asarray(weights_by_fold[f_out], dtype=np.float64)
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
    return luts


def _combine_matched_neural(base_val: float, g2_val: float, fiora_val: float, mg2: float, mfi: float) -> float:
    v = float(base_val)
    if not math.isfinite(v):
        return float("nan")
    if mg2 != 0.0 and math.isfinite(float(g2_val)):
        v += mg2 * (float(g2_val) / 0.10)
    if mfi != 0.0 and math.isfinite(float(fiora_val)):
        v += mfi * (float(fiora_val) / 0.10)
    return v


def place_sufmax_v2(
    db_keys: Sequence[str],
    db_n_raw: Sequence[float],
    db_g2: Sequence[float],
    db_fi: Sequence[float],
    vcands: Sequence[Mapping[str, Any]],
    lib_max: float,
    sl_keys: frozenset[str],
    prm: Mapping[str, Any],
    *,
    r1_require_1step: bool = False,
) -> tuple[list[str], int, int, int, int]:
    """Exact bit-for-bit Wave 27A `place_mass_vnp_sufmax` (+ optional `r1_require_1step` guard)."""
    base_keys = [str(k) for k in db_keys[:25]]
    n_db = len(base_keys)
    if lib_max >= 0.80 or not vcands or n_db == 0:
        return base_keys, 0, 0, 0, 0
    excl = set(base_keys) | sl_keys
    elig: list[Mapping[str, Any]] = []
    seen: set[str] = set()
    for vc in sorted(vcands, key=lambda c: float(c.get("score_p2", -1e9)), reverse=True):
        ck = str(vc["comp_key"])
        if ck in excl or ck in seen:
            continue
        seen.add(ck)
        elig.append(vc)
    if not elig:
        return base_keys, 0, 0, 0, 0
    k_max = int(prm["k_max"])
    v_pool = elig[:k_max]
    if not v_pool:
        return base_keys, 0, 0, 0, 0

    mg2, mfi = float(prm["mg2"]), float(prm["mfi"])
    db_n = [_combine_matched_neural(db_n_raw[i], db_g2[i], db_fi[i], mg2, mfi) for i in range(n_db)]
    v_n = [_combine_matched_neural(vc["s_neural_virt"], vc["g2_hybrid"], vc["fiora_hybrid"], mg2, mfi) for vc in v_pool]
    suf_max, dmax = P2E._compute_suffix_max_guarded(db_n)

    gap_sc = (float(elig[0]["score_p2"]) - float(elig[1]["score_p2"])) if len(elig) >= 2 else 0.0
    if not math.isfinite(gap_sc):
        gap_sc = 0.0

    allow_r1 = bool(prm["allow_r1"])
    out: list[str] = []
    vi = di = 0
    n_r1 = n_r2 = n_r3 = n_tail = 0

    if allow_r1 and v_pool:
        v0 = v_pool[0]
        v0_ok_1step = (not r1_require_1step) or bool(v0.get("any_1step", True))
        v0_n = v_n[0]
        r1_ref = dmax if str(prm["r1_ref"]) == "dmax" else db_n[0]
        r1_bonus = 0.0
        if float(prm["a_gap"]) > 0.0 and gap_sc > 0.0:
            r1_bonus += float(prm["a_gap"]) * min(gap_sc, 8.0)
        if float(prm["a_np"]) > 0.0:
            nt01 = max(0.0, float(v0.get("n_par_t0", 0.0)) + float(v0.get("n_par_t1", 0.0)))
            r1_bonus += float(prm["a_np"]) * math.log1p(nt01)
        if (
            v0_ok_1step
            and (lib_max < float(prm["r1_lib_gate"]))
            and math.isfinite(v0_n)
            and math.isfinite(r1_ref)
            and (((v0_n - r1_ref) + r1_bonus) >= float(prm["tau1"]))
        ):
            out.append(str(v0["comp_key"]))
            vi = 1
            n_r1 = 1
            if len(out) < 25:
                out.append(base_keys[0])
            di = 1
        else:
            out.append(base_keys[0])
            di = 1
    else:
        out.append(base_keys[0])
        di = 1

    d2, dt = float(prm["delta_r2"]), float(prm["delta_tail"])
    while len(out) < 25 and di < n_db:
        if vi < len(v_pool):
            vn, sn = v_n[vi], suf_max[di]
            if math.isfinite(vn) and math.isfinite(sn):
                req = d2 if di == 1 else dt
                if (vn - sn) >= req:
                    out.append(str(v_pool[vi]["comp_key"]))
                    if di == 1:
                        n_r2 += 1
                    elif di == 2:
                        n_r3 += 1
                    else:
                        n_tail += 1
                    vi += 1
                    continue
        out.append(base_keys[di])
        di += 1

    out = out[:25]
    if not allow_r1:
        assert out[0] == base_keys[0]
    return out, n_r1 + n_r2 + n_r3 + n_tail, n_r1, n_r2, n_r3


def eval_mode_on_base(
    obs: Sequence[Mapping[str, Any]],
    bd: Mapping[str, Any],
    luts: Mapping[str, Mapping[tuple[str, str, str], list[dict[str, Any]]]],
    db_ch: Mapping[str, Mapping[tuple[str, str], Mapping[str, float]]],
    m7_weights: Mapping[str, float],
    presets: Mapping[str, Mapping[str, float]],
    prm: Mapping[str, Any],
    *,
    r1_require_1step: bool = False,
    n_boot: int = 10000,
) -> dict[str, Any]:
    arm_rows = bd["arm_rows"]
    db_vec_obs = bd["db_vec_obs"]
    base_mrr = bd["base_mrr"]
    base_r1 = bd["base_r1"]
    n_obs = len(obs)
    cmrr = np.zeros(n_obs, dtype=np.float64)
    cr1 = np.zeros(n_obs, dtype=bool)
    diag = {"n_obs_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0}
    for i, (om, ar) in enumerate(zip(obs, arm_rows)):
        f = str(om["fold"])
        ds, mid = str(om["dataset"]), str(om["molecule_id"])
        dm = (ds, mid)
        vcond = PU.STRATUM_TO_VIRT_COND[str(om["stratum"])]
        db_keys = [str(k) for k in ar["top25_keys"][:25]]
        vcands = luts[f].get((vcond, ds, mid), ())
        if float(ar["lib_max"]) >= 0.80 or not vcands or not db_keys:
            cmrr[i] = float(base_mrr[i])
            cr1[i] = bool(base_r1[i])
            continue
        mp_g2, mp_fi = db_ch["g2"].get(dm, {}), db_ch["fiora"].get(dm, {})
        db_g2 = [float(mp_g2.get(k, float("nan"))) for k in db_keys]
        db_fi = [float(mp_fi.get(k, float("nan"))) for k in db_keys]
        fk, ni, nr1, nr2, nr3 = place_sufmax_v2(
            db_keys, db_vec_obs[i], db_g2, db_fi, vcands,
            float(ar["lib_max"]), frozenset(ar["shortlist_keys"]), prm,
            r1_require_1step=r1_require_1step,
        )
        tset = frozenset(om["truth_keys"])
        cmrr[i] = next((1.0 / float(rk) for rk, k in enumerate(fk, 1) if k in tset), 0.0)
        cr1[i] = bool(fk and fk[0] in tset)
        if ni > 0:
            diag["n_obs_inserted"] += 1
            diag["n_r1"] += nr1
            diag["n_r2"] += nr2
            diag["n_r3"] += nr3

    def _eval_np(recs, vcond):
        arr = np.zeros(len(recs), dtype=np.float64)
        d = {"n_inserted": 0, "n_r1": 0, "n_r2": 0, "n_r3": 0}
        for i, rec in enumerate(recs):
            f = str(rec["fold"])
            ds, mid = str(rec["dataset"]), str(rec["molecule_id"])
            dm = (ds, mid)
            db_keys = [str(k) for k in rec["top25_keys"][:25]]
            vcands = luts[f].get((vcond, ds, mid), ())
            if float(rec["lib_max"]) >= 0.80 or not vcands or not db_keys:
                arr[i] = float(rec["base_mrr"])
                continue
            mp_g2, mp_fi = db_ch["g2"].get(dm, {}), db_ch["fiora"].get(dm, {})
            db_g2 = [float(mp_g2.get(k, float("nan"))) for k in db_keys]
            db_fi = [float(mp_fi.get(k, float("nan"))) for k in db_keys]
            fk, ni, nr1, nr2, nr3 = place_sufmax_v2(
                db_keys, rec["db_top25_n"], db_g2, db_fi, vcands,
                float(rec["lib_max"]), rec["shortlist_set"], prm,
                r1_require_1step=r1_require_1step,
            )
            ts = rec["truth_set"]
            arr[i] = next((1.0 / float(rk) for rk, k in enumerate(fk, 1) if k in ts), 0.0)
            if ni > 0:
                d["n_inserted"] += 1
                d["n_r1"] += nr1
                d["n_r2"] += nr2
                d["n_r3"] += nr3
        return arr, d

    np3a_recs, np3b_recs = bd["np_c3"]["np_3a"], bd["np_c3"]["np_3b"]
    np3a_mrr, d3a = _eval_np(np3a_recs, "3a")
    np3b_mrr, d3b = _eval_np(np3b_recs, "3b")
    c_3a = np.asarray([str(r["cohort"]) for r in np3a_recs], dtype=object)
    c_3b = np.asarray([str(r["cohort"]) for r in np3b_recs], dtype=object)

    canon_summ = PU.summarize_coupled_vs_baseline(cmrr, base_mrr, cr1, base_r1, obs, m7_weights, n_boot=n_boot)
    res_c = PU._make_bac_result_dict(cmrr, obs, profile="cand")
    res_b = PU._make_bac_result_dict(base_mrr, obs, profile="base")
    m6_sub1 = BAC.compute_expected_board_mrr(res_c, res_b, weight_presets=presets, n_boot=n_boot, seed=BAC.BASE_SEED)["presets"]["m6_sub1_calibrated"]
    np3a_res = W20C_E._summarize_np3(np3a_mrr, np3a_recs, c_3a, d3a)
    np3b_res = W20C_E._summarize_np3(np3b_mrr, np3b_recs, c_3b, d3b)
    np_matched = W19A_E._compute_np_matched_m7(canon_summ, bd["base_canon_by_st"], np3a_res, np3b_res, m7_weights)
    m7 = canon_summ["m7_probes"]
    bs = canon_summ["by_stratum"]
    return {
        "summary": {
            "canon_m7": round(float(m7["mean_cand"]), 5),
            "canon_delta_vs_base": round(float(m7["delta"]), 5),
            "m6_sub1_m7": round(float(m6_sub1["mean_cand"]), 5),
            "m6_sub1_delta_vs_base": round(float(m6_sub1["delta"]), 5),
            "strata_deltas_vs_base": {k: round(float(bs[k]["delta"]), 5) for k in BAC.STRATA},
            "enveda_delta_vs_base": round(float(canon_summ["by_dataset"]["enveda_natural_products"]["m7_weighted_delta"]), 5),
            "timsbench_delta_vs_base": round(float(canon_summ["by_dataset"]["timsbench_plant_standards"]["m7_weighted_delta"]), 5),
            "h_top1": round(float(canon_summ["H_top1_overall"]), 6),
            "h_top1_count": int(canon_summ["H_top1_count"]),
            "np_pool637_m7": np_matched["variants"]["pooled_np_637"]["m7_cand"],
            "np_bal_m7": np_matched["variants"]["balanced_np"]["m7_cand"],
            "np3a_pooled_mrr": round(float(np3a_mrr.mean()), 5),
            "np3b_pooled_mrr": round(float(np3b_mrr.mean()), 5),
            "np3a_by_cohort": np3a_res["by_cohort"],
            "np3b_by_cohort": np3b_res["by_cohort"],
            "diagnostics": diag,
        },
        "_arrays": {"cmrr": cmrr, "cr1": cr1, "np3a": np3a_mrr, "np3b": np3b_mrr},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out-json", type=Path, default=P2E.RES_DIR / "phase2_w27a_coupling_report.json")
    args = ap.parse_args()

    t0 = time.time()
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest = P2B.load_cache_manifest(P2E.DEFAULT_CACHE_MANIFEST)
    queries_df = pd.read_parquet(P2B.verify_manifest_file(manifest, "queries_dev23")).sort_values(
        ["dataset", "molecule_id"], kind="mergesort"
    ).reset_index(drop=True)
    BAD.assert_no_casmi(queries_df["dataset"].astype(str).unique().tolist())
    uniq_folds = sorted(queries_df["fold"].astype(str).unique().tolist())

    w24b_top25 = pd.read_parquet(P2B.verify_manifest_file(manifest, "w24b_top25_u2"))
    w24b_neural_raw = pd.read_parquet(P2B.verify_manifest_file(manifest, "w24b_neural_cache"))
    top25_q4 = pd.read_parquet(P2E.WORK_DIR / f"top25_q4_{P2B.CONFIG_NAME}_dev23.parquet")
    top30_q5 = pd.read_parquet(P2E.WORK_DIR / f"top30_q5_{P2B.CONFIG_NAME}_dev23.parquet")
    w26b_neural_raw = pd.read_parquet(P2E.WORK_DIR / "top30_neural_scores_dev23.parquet")

    log("Building DB anchors + exact W27A Tier-0 DB g2/fiora LUTs...")
    db_anc = PU.build_db_neural_anchors()
    anchors, key_to_cv2, db_max_cv2, cv2_cfg = db_anc["anchors"], db_anc["key_to_cv2"], db_anc["db_max_cv2"], db_anc["cv2_cfg"]
    db_ch = build_db_g2_fiora_luts()

    w24b_neural = W20C_E._attach_db_aligned_score(w24b_neural_raw, anchors, cv2_cfg)
    w26b_neural = W20C_E._attach_db_aligned_score(w26b_neural_raw, anchors, cv2_cfg)

    log("Building C1_centered_3a_only 21-feature tables + 5-fold OOF refits (w24b, k25q4, k30q5)...")
    sub_w24 = build_c1_feature_tables(w24b_top25, w24b_neural, anacross_3a_col="anacross_3a", anacross_3b_col="anacross_3b")
    sub_k25 = build_c1_feature_tables(top25_q4, w26b_neural, anacross_3a_col="anacross_k25_3a", anacross_3b_col="anacross_k25_3b")
    sub_k30 = build_c1_feature_tables(top30_q5, w26b_neural, anacross_3a_col="anacross_3a", anacross_3b_col="anacross_3b")

    fit_w24 = fit_c1_oof_weights(sub_w24, uniq_folds)
    fit_k25 = fit_c1_oof_weights(sub_k25, uniq_folds)
    fit_k30 = fit_c1_oof_weights(sub_k30, uniq_folds)
    max_w27a_diff = float(np.max(np.abs(np.round(fit_w24["mean_weights"], 5) - np.asarray(W27A_C1_WEIGHTS))))
    log(f"  W24B refit mean_weights max_abs_diff vs shipped W27A_C1_WEIGHTS = {max_w27a_diff:.6f} (picked_l2={fit_w24['picked_l2']})")
    log(f"  K25Q4 refit picked_l2={fit_k25['picked_l2']} | K30Q5 refit picked_l2={fit_k30['picked_l2']}")

    luts_all = {
        "w24b_frozen": build_c1_luts(sub_w24, uniq_folds, frozen_weights=W27A_C1_WEIGHTS),
        "w24b_oof": build_c1_luts(sub_w24, uniq_folds, weights_by_fold=fit_w24["outer_weights"]),
        "k25q4_frozen": build_c1_luts(sub_k25, uniq_folds, frozen_weights=W27A_C1_WEIGHTS),
        "k25q4_oof": build_c1_luts(sub_k25, uniq_folds, weights_by_fold=fit_k25["outer_weights"]),
        "k30q5_frozen": build_c1_luts(sub_k30, uniq_folds, frozen_weights=W27A_C1_WEIGHTS),
        "k30q5_oof": build_c1_luts(sub_k30, uniq_folds, weights_by_fold=fit_k30["outer_weights"]),
    }

    # Standalone Stage-2 C1 OOF MRR@25 (w26b vs w24b)
    clusters_q = queries_df["cluster_id"].astype(str).to_numpy()
    ssrc = queries_df["stratum_source"].astype(str).to_numpy()
    standalone_c1: dict[str, Any] = {}
    for variant, ref_key, k25_key, k30_key in [
        ("frozen_w27a_weights", "w24b_frozen", "k25q4_frozen", "k30q5_frozen"),
        ("oof_refit_c1_weights", "w24b_oof", "k25q4_oof", "k30q5_oof"),
    ]:
        standalone_c1[variant] = {}
        for cond in ("3a", "3b"):
            v24 = P2D._eval_standalone_vec(queries_df, luts_all[ref_key], cond)
            standalone_c1[variant][cond] = {}
            for cname, lkey in [("w26b_k25q4", k25_key), ("w26b_k30q5", k30_key)]:
                vc = P2D._eval_standalone_vec(queries_df, luts_all[lkey], cond)
                c_all = P2D.cluster_boot_ci(vc - v24, clusters_q, n_boot=args.n_boot)
                m_np = ssrc != "gnps_timstof_np_analog"
                c_np = P2D.cluster_boot_ci(vc[m_np] - v24[m_np], clusters_q[m_np], n_boot=args.n_boot)
                c_all["w24b_mrr25"], c_all["cand_mrr25"] = round(float(v24.mean()), 5), round(float(vc.mean()), 5)
                c_np["w24b_mrr25"], c_np["cand_mrr25"] = round(float(v24[m_np].mean()), 5), round(float(vc[m_np].mean()), 5)
                standalone_c1[variant][cond][cname] = {"all_1175": c_all, "np_637": c_np}
                log(f"  [Standalone C1 | {variant:20s} | {cond} | {cname}] ALL: {c_all['w24b_mrr25']:.5f}->{c_all['cand_mrr25']:.5f} ({c_all['delta']:+.5f} {c_all['ci95']}) | NP637: {c_np['w24b_mrr25']:.5f}->{c_np['cand_mrr25']:.5f} ({c_np['delta']:+.5f} {c_np['ci95']})")

    # Load boardsim_ac + NP-637 for BOTH `base_0501` AND `base_0501_w22b`
    bs = json.loads(P2B.verify_manifest_file(manifest, "boardsim_0501_w22b_cache").read_text(encoding="utf-8"))
    np_bs = json.loads(P2B.verify_manifest_file(manifest, "np_class3_0501_w22b_cache").read_text(encoding="utf-8"))
    obs = bs["obs"]
    m7_weights = bs["m7_weights"]
    presets = make_c1_sensitivity_presets(m7_weights)
    strata_arr = np.asarray([str(o["stratum"]) for o in obs], dtype=object)
    q_cl_map = {(str(r.dataset), str(r.molecule_id)): str(r.cluster_id) for r in queries_df.itertuples(index=False)}

    base_data: dict[str, dict[str, Any]] = {}
    for bname in ("base_0501", "base_0501_w22b"):
        arm_rows = bs["arms"][bname]
        base_mrr = np.array([float(r["base_mrr"]) for r in arm_rows], dtype=np.float64)
        base_r1 = np.array([bool(r["top25_keys"] and r["top25_keys"][0] in set(o["truth_keys"])) for o, r in zip(obs, arm_rows)], dtype=bool)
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
            "cl_np3a": np.asarray([q_cl_map[(str(r["dataset"]), str(r["molecule_id"]))] for r in np_c3["np_3a"]], dtype=object),
            "cl_np3b": np.asarray([q_cl_map[(str(r["dataset"]), str(r["molecule_id"]))] for r in np_c3["np_3b"]], dtype=object),
        }

    # Exact Wave 27A baseline parity check on `base_0501_w22b` before evaluating `w26b`
    expected_w27a_prod = {
        "v2_u2_c1_sufmax2_flag": 0.51930,
        "v2_u2_c1_sufmax2_frnt": 0.51930,
        "v2_u2_c1_sufmax2_t275": 0.51973,
        "v2_u2_c1_sufmax2_k1": 0.51478,
    }
    expected_w27a_oof = {
        "v2_u2_c1_sufmax2_flag": 0.51936,
        "v2_u2_c1_sufmax2_frnt": 0.51965,
        "v2_u2_c1_sufmax2_t275": 0.51980,
        "v2_u2_c1_sufmax2_k1": 0.51485,
    }

    results: dict[str, Any] = {}
    parity_checks: dict[str, Any] = {}
    for bname in ("base_0501", "base_0501_w22b"):
        bd = base_data[bname]
        results[bname] = {}
        log(f"\n================ Coupled W27A Check on `{bname}` (n_boot={args.n_boot:,}) ================")
        for mname, prm in W27A_MODES.items():
            results[bname][mname] = {}
            ref_prod = eval_mode_on_base(obs, bd, luts_all["w24b_frozen"], db_ch, m7_weights, presets, prm, r1_require_1step=False, n_boot=args.n_boot)
            ref_oof = eval_mode_on_base(obs, bd, luts_all["w24b_oof"], db_ch, m7_weights, presets, prm, r1_require_1step=False, n_boot=args.n_boot)
            if bname == "base_0501_w22b":
                p_got, p_exp = ref_prod["summary"]["canon_m7"], expected_w27a_prod[mname]
                o_got, o_exp = ref_oof["summary"]["canon_m7"], expected_w27a_oof[mname]
                parity_checks[mname] = {"prod_got": p_got, "prod_exp": p_exp, "oof_got": o_got, "oof_exp": o_exp}
                assert abs(p_got - p_exp) <= 1e-5, f"W27A PROD parity mismatch on {mname}: {p_got} vs {p_exp}"
                assert abs(o_got - o_exp) <= 1e-5, f"W27A OOF parity mismatch on {mname}: {o_got} vs {o_exp}"
                log(f"  [W27A PARITY OK] {mname}: w24b PROD={p_got:.5f} (exp {p_exp:.5f}), OOF={o_got:.5f} (exp {o_exp:.5f}), H1={ref_prod['summary']['h_top1_count']}/{ref_oof['summary']['h_top1_count']}")
            else:
                log(f"  [W27A BASELINE ] {mname}: w24b PROD={ref_prod['summary']['canon_m7']:.5f}, OOF={ref_oof['summary']['canon_m7']:.5f}, H1={ref_prod['summary']['h_top1_count']}/{ref_oof['summary']['h_top1_count']}")

            results[bname][mname]["w24b_w27a_frozen"] = ref_prod["summary"]
            results[bname][mname]["w24b_w27a_oof"] = ref_oof["summary"]

            eval_grid = [
                ("k25q4_frozen_unedited", "k25q4_frozen", False, ref_prod),
                ("k25q4_frozen_r1_1step", "k25q4_frozen", True, ref_prod),
                ("k30q5_frozen_unedited", "k30q5_frozen", False, ref_prod),
                ("k30q5_frozen_r1_1step", "k30q5_frozen", True, ref_prod),
                ("k25q4_oof_unedited", "k25q4_oof", False, ref_oof),
                ("k25q4_oof_r1_1step", "k25q4_oof", True, ref_oof),
                ("k30q5_oof_unedited", "k30q5_oof", False, ref_oof),
                ("k30q5_oof_r1_1step", "k30q5_oof", True, ref_oof),
            ]
            for label, lkey, req1, ref_obj in eval_grid:
                if not prm["allow_r1"] and req1:
                    continue
                ev = eval_mode_on_base(obs, bd, luts_all[lkey], db_ch, m7_weights, presets, prm, r1_require_1step=req1, n_boot=args.n_boot)
                vs24 = W20C_E._paired_vs_w19a(ev["_arrays"], ref_obj["_arrays"], obs, bd, m7_weights, n_boot=args.n_boot)
                res_c = PU._make_bac_result_dict(ev["_arrays"]["cmrr"], obs, profile=label)
                res_r = PU._make_bac_result_dict(ref_obj["_arrays"]["cmrr"], obs, profile="w24b_w27a")
                m6_vs = BAC.compute_expected_board_mrr(res_c, res_r, weight_presets=presets, n_boot=args.n_boot, seed=BAC.BASE_SEED)["presets"]["m6_sub1_calibrated"]
                ci_np3a = P2D.cluster_boot_ci(ev["_arrays"]["np3a"] - ref_obj["_arrays"]["np3a"], bd["cl_np3a"], n_boot=args.n_boot)
                ci_np3b = P2D.cluster_boot_ci(ev["_arrays"]["np3b"] - ref_obj["_arrays"]["np3b"], bd["cl_np3b"], n_boot=args.n_boot)
                vs_clean = {
                    **{k.replace("_vs_w19a", "_vs_w24b_w27a"): v for k, v in vs24.items()},
                    "m6_sub1_delta_vs_w24b_w27a": round(float(m6_vs["delta"]), 5),
                    "m6_sub1_ci95_vs_w24b_w27a": [round(float(m6_vs["ci_lo"]), 5), round(float(m6_vs["ci_hi"]), 5)],
                    "np3a_pooled_ci_vs_w24b_w27a": ci_np3a,
                    "np3b_pooled_ci_vs_w24b_w27a": ci_np3b,
                }
                entry = dict(ev["summary"])
                entry["vs_w24b_w27a"] = vs_clean
                results[bname][mname][label] = entry
                st = vs_clean["strata_deltas_vs_w24b_w27a"]
                log(
                    f"    {mname:21s} | {label:21s} | m7={entry['canon_m7']:.5f} ({vs_clean['canon_delta_vs_w24b_w27a']:+.5f} {vs_clean['canon_ci95_vs_w24b_w27a']}) "
                    f"m6={vs_clean['m6_sub1_delta_vs_w24b_w27a']:+.5f} H1={entry['h_top1_count']:2d} | "
                    f"Ev={vs_clean['enveda_delta_vs_w24b_w27a']:+.5f} TB={vs_clean['timsbench_delta_vs_w24b_w27a']:+.5f} "
                    f"C1={st['Class1_twins']:+.5f} C2A={st['Class2A_coconut']:+.5f} C2B={st['Class2B_unannot']:+.5f} "
                    f"C3A={st['Class3A_1hop']:+.5f} C3B={st['Class3B_cluster']:+.5f} | "
                    f"NP3A={ci_np3a['delta']:+.5f} {ci_np3a['ci95']} NP3B={ci_np3b['delta']:+.5f} {ci_np3b['ci95']}"
                )

    report = {
        "schema_version": "w26b_phase2_w27a_coupling/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "w27a_main_commit": "2c178ee3",
        "n_boot": int(args.n_boot),
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": 0,
        "w27a_parity_checks_base_0501_w22b": parity_checks,
        "c1_refit_mean_weights": {
            "w24b_u2": {c: round(float(v), 5) for c, v in zip(W27A_C1_FEAT_COLS, fit_w24["mean_weights"].tolist())},
            "w26b_mitm_k25q4": {c: round(float(v), 5) for c, v in zip(W27A_C1_FEAT_COLS, fit_k25["mean_weights"].tolist())},
            "w26b_mitm_k30q5": {c: round(float(v), 5) for c, v in zip(W27A_C1_FEAT_COLS, fit_k30["mean_weights"].tolist())},
        },
        "c1_refit_picked_l2": {
            "w24b_u2": fit_w24["picked_l2"],
            "w26b_mitm_k25q4": fit_k25["picked_l2"],
            "w26b_mitm_k30q5": fit_k30["picked_l2"],
        },
        "standalone_c1_oof": standalone_c1,
        "coupled_w27a": results,
        "total_seconds": round(time.time() - t0, 2),
    }
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(f"Saved {args.out_json} in {report['total_seconds']:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
