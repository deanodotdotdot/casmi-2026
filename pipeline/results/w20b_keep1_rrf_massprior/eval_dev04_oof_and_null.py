#!/usr/bin/env python3
"""Formal 0-CU `dev04_cube` Strict Nested 5-Fold OOF + 5-Seed Shuffled-Spectrum Null Control
for Wave 20B (`w20b-keep1-rrf-massprior`): Arms A, B, C, and A+B on top of BOTH `0.501` and `w18e`.

Zero CASMI / sealed_1_3 / final_slice_t1 reads. Zero GPU compute.
Writes: `pipeline/results/w20b_keep1_rrf_massprior/dev04_oof_and_null.json`
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

from data_loader import load_dev04_bundle, paired_ci
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.isomer_rank import idf_modcos_ana as IMA
from pipeline.orth_anacross import prod_scorer as PS

OUT_DIR = Path(__file__).resolve().parent


def _zloc(x: np.ndarray) -> np.ndarray:
    fin = np.isfinite(x)
    if fin.sum() < 2:
        return np.zeros(len(x), dtype=np.float64)
    v = x[fin]
    sd = float(v.std())
    if sd < 1e-12:
        return np.zeros(len(x), dtype=np.float64)
    out = np.zeros(len(x), dtype=np.float64)
    out[fin] = (v - float(v.mean())) / sd
    return out


def _rrfloc(x: np.ndarray, k_rrf: float = 10.0) -> np.ndarray:
    out = np.zeros(len(x), dtype=np.float64)
    fin = np.flatnonzero(np.isfinite(x))
    if len(fin) < 2:
        return out
    o = fin[np.argsort(-x[fin], kind="mergesort")]
    out[o] = 1.0 / (float(k_rrf) + np.arange(1, len(o) + 1, dtype=np.float64))
    return out


def _eval_modes_tot(
    B: dict[str, Any],
    tot_by_mode_ds: dict[str, dict[str, np.ndarray]],
    tot_base_key: str,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float]]]:
    """Evaluate MRR + exact H_top1, G_top1, rank1_flips across noref/twins/nolib."""
    n_mol = B["n_mol"]
    ds_tables = B["ds_tables"]
    rr_out = {m: np.zeros(n_mol, dtype=np.float64) for m in ("noref", "twins", "nolib")}
    top1_stats = {}
    for mode in ("noref", "twins", "nolib"):
        flips = 0
        h_cnt = 0
        g_cnt = 0
        for ds in DC.DEV_DATASETS:
            d = ds_tables[ds]
            md = d["modes"][mode]
            tot_b = md[tot_base_key]
            tot_c = tot_by_mode_ds[mode][ds]
            _, rr_b = J._eval_mrr_fast(d["mol_arr"], d["n_mol"], tot_b, d["frank"], d["is_ans"], lib_arr=md["lib_m"], cutoff=md["cut_m"])
            _, rr_c = J._eval_mrr_fast(d["mol_arr"], d["n_mol"], tot_c, d["frank"], d["is_ans"], lib_arr=md["lib_m"], cutoff=md["cut_m"])
            rr_b = np.nan_to_num(rr_b, nan=0.0)
            rr_c = np.nan_to_num(rr_c, nan=0.0)
            rr_out[mode][d["gidx"]] = rr_c
            b1 = rr_b >= 0.999999
            c1 = rr_c >= 0.999999
            h_cnt += int((b1 & (~c1)).sum())
            g_cnt += int(((~b1) & c1).sum())
            # Exact Rank-1 identity flips on shortlist
            short_ds = d["short"]
            frank = d["frank"]
            for a, b in zip(d["cuts_s"][:-1], d["cuts_s"][1:]):
                loc = d["ord_s"][a:b]
                if len(loc) < 2:
                    continue
                g_rows = short_ds[loc]
                i0_b = int(np.lexsort((g_rows, frank[g_rows], -np.nan_to_num(tot_b[g_rows], nan=-1e9)))[0])
                i0_c = int(np.lexsort((g_rows, frank[g_rows], -np.nan_to_num(tot_c[g_rows], nan=-1e9)))[0])
                if i0_b != i0_c:
                    flips += 1
        top1_stats[mode] = {
            "rank1_flips": int(flips),
            "H_top1": float(h_cnt / n_mol),
            "G_top1": float(g_cnt / n_mol),
            "H_top1_count": int(h_cnt),
            "G_top1_count": int(g_cnt),
        }
    return rr_out, top1_stats


def _nested_oof_select(
    B: dict[str, Any],
    grid_rr: dict[str, dict[str, np.ndarray]],
    rr_base: dict[str, np.ndarray],
    cfg_keys: list[str],
    *,
    require_env_nonneg: bool = True,
) -> dict[str, Any]:
    """Strict 5-fold cluster-disjoint nested OOF (TIMS Bench 100% zero-shot)."""
    mols = B["mols"]
    masks = B["masks"]
    pubchem_mask = mols["pubchem_only"].to_numpy(dtype=bool)
    all_masks = {**masks, "dev_pubchem_only": pubchem_mask}
    folds = mols["fold"].astype(str).to_numpy()
    is_tb = masks["timsbench"]
    is_env = masks["enveda_0_4"]
    is_fit = ~is_tb

    def _pick(mask: np.ndarray) -> str:
        env_m = mask & is_env
        best_k = "__BASE__"
        best_sc = 0.0
        for ck in cfg_keys:
            if require_env_nonneg:
                d_env = float((grid_rr[ck]["noref"][env_m] - rr_base["noref"][env_m]).mean())
                if d_env < -1e-12:
                    continue
            sc = float((grid_rr[ck]["noref"][mask] - rr_base["noref"][mask]).mean())
            if sc > best_sc + 1e-12:
                best_sc = sc
                best_k = ck
        return best_k

    oof_rr = {md: rr_base[md].copy() for md in ("noref", "twins", "nolib")}
    chosen = {}
    for fid in ("0", "1", "2", "3", "4"):
        tr_m = is_fit & (folds != fid)
        va_m = is_fit & (folds == fid)
        ck = _pick(tr_m)
        chosen[fid] = ck
        if ck != "__BASE__":
            for md in ("noref", "twins", "nolib"):
                oof_rr[md][va_m] = grid_rr[ck][md][va_m]
    tb_ck = _pick(is_fit)
    if tb_ck != "__BASE__":
        for md in ("noref", "twins", "nolib"):
            oof_rr[md][is_tb] = grid_rr[tb_ck][md][is_tb]

    return {
        "chosen_by_fold": chosen,
        "timsbench_zeroshot_cfg": tb_ck,
        "paired": {
            md: {sl: paired_ci(oof_rr[md], rr_base[md], msk) for sl, msk in all_masks.items()}
            for md in ("noref", "twins", "nolib")
        },
        "oof_rr": oof_rr,
    }


# ---------------------------------------------------------------------------
# ARM A: Post-BDN KEEP1 Multi-Scorer z-score + RRF Fusion (0% prior shrinkage)
# ---------------------------------------------------------------------------

def apply_arm_a(
    B: dict[str, Any],
    tot_base_key: str,
    *,
    group_name: str,
    w_rrf: float,
    w_blend: float,
    scope: str = "all_sl",
    gate_lib80: bool = True,
    k_rrf: float = 10.0,
    null_seed: int | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    signals = B["signals_sl"]
    ds_tables = B["ds_tables"]
    ana_gstd = float(np.nanstd(signals["anacross"][np.isfinite(signals["anacross"])]))
    raw_ana_gstd = float(np.nanstd(signals["raw_ana"][np.isfinite(signals["raw_ana"])]))

    rng = np.random.default_rng(int(null_seed)) if null_seed is not None else None
    out: dict[str, dict[str, np.ndarray]] = {}

    for mode in ("noref", "twins", "nolib"):
        out[mode] = {}
        idf_col = "idf_twins" if mode == "twins" else ("idf_noref" if mode == "noref" else None)

        if group_name == "S_all9":
            cols = ["glacier_v2", "fiora_hyb", "flare_v1", "flare_v2", "w13_comb", "ens4", "frag_loss"]
            if mode != "nolib":
                cols += ["anacross", idf_col]
        elif group_name == "S_noidf8":
            cols = ["glacier_v2", "fiora_hyb", "flare_v1", "flare_v2", "w13_comb", "ens4", "frag_loss"]
            if mode != "nolib":
                cols += ["anacross"]
        elif group_name == "S_neural6":
            cols = ["glacier_v2", "fiora_hyb", "flare_v2", "w13_comb", "ens4"]
            if mode != "nolib":
                cols += ["anacross"]
        elif group_name == "S_fam5":
            cols = ["__FAM5__"]
        elif group_name == "S_orth":
            cols = ["w13_comb"] if mode == "nolib" else ["w13_comb", "anacross", "raw_ana", idf_col]
        else:
            raise ValueError(group_name)

        for ds in DC.DEV_DATASETS:
            d = ds_tables[ds]
            md = d["modes"][mode]
            tot0 = md[tot_base_key]
            if w_blend <= 0.0:
                out[mode][ds] = tot0.copy()
                continue
            tot_e = tot0.copy()
            short_ds = d["short"]
            sl_pos = d["sl_pos"]
            frank = d["frank"]
            fkey = d["fkey"]
            prior_sl = np.nan_to_num(d["prior"][short_ds], nan=0.0)
            sp_base = np.nan_to_num(tot0[short_ds], nan=0.0) - prior_sl

            pot_ds = np.zeros(len(short_ds), dtype=np.float64)
            cov_ds = np.zeros(len(short_ds), dtype=bool)

            if group_name == "S_fam5":
                arrs = {k: signals[k][sl_pos] for k in ("glacier_v2", "fiora_hyb", "flare_v1", "flare_v2", "w13_comb", "ens4", "frag_loss", "anacross", "raw_ana")}
                if idf_col is not None:
                    arrs["idf"] = signals[idf_col][sl_pos]
            else:
                raw_cols = [(c, signals[c][sl_pos]) for c in cols]

            for a, b in zip(d["cuts_s"][:-1], d["cuts_s"][1:]):
                loc = d["ord_s"][a:b]
                n_loc = len(loc)
                if n_loc < 2:
                    continue
                if group_name == "S_fam5":
                    # 5 equal-weight orthogonal families (raw-amplitude for sparse analogues)
                    f_fwd_z = np.mean([_zloc(arrs[k][loc]) for k in ("glacier_v2", "fiora_hyb", "flare_v1", "flare_v2")], axis=0)
                    f_w13_z = _zloc(arrs["w13_comb"][loc])
                    f_ens_z = _zloc(arrs["ens4"][loc])
                    f_fl_z = _zloc(arrs["frag_loss"][loc])
                    fams_z = [f_fwd_z, f_w13_z, f_ens_z, f_fl_z]
                    if mode != "nolib":
                        av = arrs["anacross"][loc]
                        iv = arrs["idf"][loc]
                        rv = arrs["raw_ana"][loc]
                        fa = np.mean([
                            np.where(np.isfinite(av), av / ana_gstd, 0.0),
                            np.where(np.isfinite(iv), iv, 0.0),
                            np.where(np.isfinite(rv), rv / raw_ana_gstd, 0.0),
                        ], axis=0)
                        fams_z.append(fa)
                    zm = np.mean(fams_z, axis=0)
                    if w_rrf > 0.0:
                        f_fwd_r = np.mean([_zloc(_rrfloc(arrs[k][loc], k_rrf)) for k in ("glacier_v2", "fiora_hyb", "flare_v1", "flare_v2")], axis=0)
                        fams_r = [f_fwd_r, _zloc(_rrfloc(arrs["w13_comb"][loc], k_rrf)), _zloc(_rrfloc(arrs["ens4"][loc], k_rrf)), _zloc(_rrfloc(arrs["frag_loss"][loc], k_rrf))]
                        if mode != "nolib":
                            fams_r.append(np.mean([_zloc(_rrfloc(arrs[k][loc], k_rrf)) for k in ("anacross", "idf", "raw_ana")], axis=0))
                        rm = np.mean(fams_r, axis=0)
                        p_vec = (1.0 - w_rrf) * zm + w_rrf * rm
                    else:
                        p_vec = zm
                    if rng is not None:
                        p_vec = p_vec[rng.permutation(n_loc)]
                    pot_ds[loc] = p_vec
                    cov_ds[loc] = True
                else:
                    z_acc = np.zeros(n_loc, dtype=np.float64)
                    r_acc = np.zeros(n_loc, dtype=np.float64)
                    cnt = np.zeros(n_loc, dtype=np.float64)
                    for cname, rc in raw_cols:
                        v = rc[loc]
                        fin = np.isfinite(v)
                        if fin.sum() < 2:
                            continue
                        # Preserve raw amplitude for sparse analogue scorers; per-mol z-score for dense scorers
                        if cname == "anacross":
                            zv = np.where(fin, v / ana_gstd, 0.0)
                        elif cname in ("idf_noref", "idf_twins"):
                            zv = np.where(fin, v, 0.0)
                        elif cname == "raw_ana":
                            zv = np.where(fin, v / raw_ana_gstd, 0.0)
                        else:
                            zv = _zloc(v)
                        z_acc[fin] += zv[fin]
                        if w_rrf > 0.0:
                            r_acc[fin] += _zloc(_rrfloc(v, k_rrf))[fin]
                        cnt[fin] += 1.0
                    has_any = cnt > 0
                    if has_any.any():
                        zm = np.where(has_any, z_acc / np.maximum(cnt, 1.0), 0.0)
                        if w_rrf > 0.0:
                            rm = np.where(has_any, r_acc / np.maximum(cnt, 1.0), 0.0)
                            p_vec = (1.0 - w_rrf) * zm + w_rrf * rm
                        else:
                            p_vec = zm
                        if rng is not None:
                            perm = rng.permutation(n_loc)
                            p_vec = p_vec[perm]
                            has_any = has_any[perm]
                        pot_ds[loc] = p_vec
                        cov_ds[loc] = has_any

            sp_new, _ = PS.blend(sp_base, np.where(cov_ds, pot_ds, 0.0), d["mol_arr"][short_ds], w_blend, mode="raw", covered=cov_ds)
            tot_cand = tot0.copy()
            tot_cand[short_ds] = tot0[short_ds] + (sp_new - sp_base)

            for a, b in zip(d["cuts_s"][:-1], d["cuts_s"][1:]):
                loc = d["ord_s"][a:b]
                if len(loc) < 2 or not cov_ds[loc].any():
                    continue
                mi_local = int(d["mol_arr"][short_ds[loc[0]]])
                if md["mol_promoted"][mi_local]:
                    continue
                if gate_lib80 and md["mol_lib_max"][mi_local] >= 0.80:
                    continue
                g_rows = short_ds[loc]
                if scope == "all_sl":
                    proj, _ = IMA.apply_keep1_projection(tot0[g_rows], tot_cand[g_rows], frank[g_rows], row_order=g_rows)
                    tot_e[g_rows] = proj
                else:
                    perm = np.lexsort((g_rows, frank[g_rows], -np.nan_to_num(tot0[g_rows], nan=-1e9)))
                    if len(perm) < 3:
                        continue
                    r1_fk = int(fkey[g_rows[perm[0]]])
                    r2_25 = perm[1:min(25, len(perm))]
                    if scope == "sameF_r2_25":
                        r2_25 = np.array([p for p in r2_25 if int(fkey[g_rows[p]]) == r1_fk], dtype=np.int64)
                    if len(r2_25) < 2:
                        continue
                    sel_rows = g_rows[r2_25]
                    base_vals_sorted = tot0[sel_rows].copy()
                    ord_new = np.lexsort((sel_rows, frank[sel_rows], -np.nan_to_num(tot_cand[sel_rows], nan=-1e9)))
                    tot_e[sel_rows[ord_new]] = base_vals_sorted
            out[mode][ds] = tot_e
    return out


# ---------------------------------------------------------------------------
# ARM B: Calibrated Precursor Mass-Error (ppm) Residual Term (Cross-Formula)
# ---------------------------------------------------------------------------

def build_arm_b_penalty(ppm_d: dict[str, np.ndarray], form: str, drift_ppm: float = 0.0) -> np.ndarray:
    """Compute monotone negative-|ppm| penalty per shortlist candidate.

    Optional `drift_ppm` simulates systematic calibration shift on timsTOF for robustness testing.
    """
    is_tt = ppm_d["ppm_is_timstof"]
    if drift_ppm != 0.0:
        # Approximate drift effect on |ppm_cal| conservatively via shifting raw error magnitude
        # (Exact drift check is computed separately from raw scans below!)
        raise ValueError("Use compute_drifted_ppm for exact drift robustness")
    e_cal = ppm_d["ppm_abs_cal"]
    e_145 = ppm_d["ppm_abs_off145"]
    e_raw = ppm_d["ppm_abs_raw"]

    if form == "L1_cal_c8_tt":
        return np.where(is_tt, -np.minimum(e_cal, 8.0), 0.0)
    if form == "L1_cal_c10_tt":
        return np.where(is_tt, -np.minimum(e_cal, 10.0), 0.0)
    if form == "L1_cal_c8_all":
        return -np.minimum(e_cal, 8.0)
    if form == "L1_off145_c8_tt":
        return np.where(is_tt, -np.minimum(e_145, 8.0), 0.0)
    if form == "L1_raw_c8_tt":
        return np.where(is_tt, -np.minimum(e_raw, 8.0), 0.0)
    if form == "StudentT_s2_tt":
        return np.where(is_tt, -np.log1p((e_cal / 2.0) ** 2), 0.0)
    if form == "StudentT_s2_all":
        return -np.log1p((e_cal / 2.0) ** 2)
    if form == "Gauss_s275_tt":
        return np.where(is_tt, ppm_d["ppm_ll_s275"], 0.0)
    if form == "Huber_d3_tt":
        return np.where(is_tt, -np.where(e_cal <= 3.0, 0.5 * (e_cal ** 2) / 3.0, np.minimum(e_cal, 10.0) - 1.5), 0.0)
    raise ValueError(form)


def apply_arm_b(
    B: dict[str, Any],
    tot_base_key: str,
    pen_sl: np.ndarray,
    *,
    w_ppm: float,
    keep1: bool,
    null_seed: int | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    ds_tables = B["ds_tables"]
    rng = np.random.default_rng(int(null_seed)) if null_seed is not None else None
    out: dict[str, dict[str, np.ndarray]] = {}
    for mode in ("noref", "twins", "nolib"):
        out[mode] = {}
        for ds in DC.DEV_DATASETS:
            d = ds_tables[ds]
            md = d["modes"][mode]
            tot0 = md[tot_base_key]
            if w_ppm <= 0.0:
                out[mode][ds] = tot0.copy()
                continue
            tot_e = tot0.copy()
            short_ds = d["short"]
            sl_pos = d["sl_pos"]
            frank = d["frank"]
            fkey = d["fkey"]
            pds = pen_sl[sl_pos]
            for a, b in zip(d["cuts_s"][:-1], d["cuts_s"][1:]):
                loc = d["ord_s"][a:b]
                if len(loc) < 2:
                    continue
                mi_local = int(d["mol_arr"][short_ds[loc[0]]])
                if md["mol_promoted"][mi_local]:
                    continue
                g_rows = short_ds[loc]
                pv = pds[loc]
                if rng is not None:
                    # Null control: permute ppm penalty across UNIQUE formulas within this molecule
                    # (preserves exact formula-level tie structure & marginal distribution, breaks MS1 mass truth!)
                    fks = fkey[g_rows]
                    u_fk, u_first, u_inv = np.unique(fks, return_index=True, return_inverse=True)
                    if len(u_fk) > 1:
                        u_pen = pv[u_first]
                        pv = u_pen[rng.permutation(len(u_fk))][u_inv]
                tc = tot0[g_rows] + w_ppm * pv
                if keep1:
                    proj, _ = IMA.apply_keep1_projection(tot0[g_rows], tc, frank[g_rows], row_order=g_rows)
                    tot_e[g_rows] = proj
                else:
                    tot_e[g_rows] = tc
            out[mode][ds] = tot_e
    return out


# ---------------------------------------------------------------------------
# ARM C: Same-Formula, Same-Annotation-Tier Unanimous Multi-Family Rank-1 Swap
# ---------------------------------------------------------------------------

def apply_arm_c(
    B: dict[str, Any],
    tot_base_key: str,
    *,
    fam_name: str,
    tau: float,
    max_pgap: float,
    subset: str = "all",
    null_seed: int | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    mols = B["mols"]
    signals = B["signals_sl"]
    sl_ann = B["sl_is_annotated"]
    ds_tables = B["ds_tables"]
    has_neg = mols["has_neg"].to_numpy(dtype=bool)
    has_pos = mols["has_pos"].to_numpy(dtype=bool)
    has_non_mh = mols["has_non_mh"].to_numpy(dtype=bool)
    mw = mols["neutral_mass"].to_numpy(dtype=np.float64)
    is_sanpier = (has_neg & (~has_pos)) | has_non_mh | (np.isfinite(mw) & (mw >= 450.0))

    fam_map = {
        "7fam_all_idf": ("glacier_v2", "fiora_hyb", "flare_v2", "w13_comb", "anacross", "ens4", "IDF"),
        "6fam_all": ("glacier_v2", "fiora_hyb", "flare_v2", "w13_comb", "anacross", "ens4"),
        "5fam_no_ana": ("glacier_v2", "fiora_hyb", "flare_v2", "w13_comb", "ens4"),
        "4fam_fwd_only": ("glacier_v2", "fiora_hyb", "flare_v1", "flare_v2"),
    }
    rng = np.random.default_rng(int(null_seed)) if null_seed is not None else None
    out: dict[str, dict[str, np.ndarray]] = {}

    for mode in ("noref", "twins", "nolib"):
        out[mode] = {}
        fcols = []
        for c in fam_map[fam_name]:
            if c == "IDF":
                if mode == "nolib":
                    continue
                fcols.append("idf_twins" if mode == "twins" else "idf_noref")
            elif c == "anacross" and mode == "nolib":
                continue
            else:
                fcols.append(c)

        for ds in DC.DEV_DATASETS:
            d = ds_tables[ds]
            md = d["modes"][mode]
            tot0 = md[tot_base_key]
            tot_e = tot0.copy()
            short_ds = d["short"]
            sl_pos = d["sl_pos"]
            frank = d["frank"]
            fkey = d["fkey"]
            prior = d["prior"]

            for a, b in zip(d["cuts_s"][:-1], d["cuts_s"][1:]):
                loc = d["ord_s"][a:b]
                if len(loc) < 2:
                    continue
                mi_local = int(d["mol_arr"][short_ds[loc[0]]])
                if md["mol_promoted"][mi_local] or md["mol_lib_max"][mi_local] >= 0.80:
                    continue
                gi = int(d["gidx"][mi_local])
                if subset == "sanpier" and not is_sanpier[gi]:
                    continue
                g_rows = short_ds[loc]
                s_idx = sl_pos[loc]
                perm = np.lexsort((g_rows, frank[g_rows], -np.nan_to_num(tot0[g_rows], nan=-1e9)))
                top = perm[:min(10, len(perm))]
                r1_loc = int(top[0])
                r1_row = int(g_rows[r1_loc])
                r1_fk = int(fkey[r1_row])
                r1_ann = bool(sl_ann[s_idx[r1_loc]])

                if rng is not None:
                    p_shuf = rng.permutation(len(s_idx))
                    rawfams = [signals[c][s_idx][p_shuf] for c in fcols]
                else:
                    rawfams = [signals[c][s_idx] for c in fcols]
                zfams = [_zloc(rf) for rf in rawfams]

                best_c_loc = None
                best_mm = -1e9
                for rnk_idx in range(1, len(top)):
                    c_loc = int(top[rnk_idx])
                    c_row = int(g_rows[c_loc])
                    if int(fkey[c_row]) != r1_fk:
                        continue
                    if bool(sl_ann[s_idx[c_loc]]) != r1_ann:
                        continue
                    if float(prior[r1_row] - prior[c_row]) > max_pgap:
                        continue
                    ok = True
                    mm = 1e9
                    for rf, zf in zip(rawfams, zfams):
                        if not (np.isfinite(rf[c_loc]) and np.isfinite(rf[r1_loc])):
                            ok = False
                            break
                        m = float(zf[c_loc] - zf[r1_loc])
                        if m < tau:
                            ok = False
                            break
                        if m < mm:
                            mm = m
                    if ok and mm > best_mm:
                        best_mm = mm
                        best_c_loc = c_loc
                if best_c_loc is not None:
                    c_row = int(g_rows[best_c_loc])
                    # Clean rank-1 promotion just above r1
                    tot_e[c_row] = float(tot0[r1_row]) + max(1e-3, 1e-5 * abs(float(tot0[r1_row])))
            out[mode][ds] = tot_e
    return out


def _fmt_oof(label: str, oof_res: dict[str, Any], top1_info: dict[str, Any] | None = None) -> str:
    nr = oof_res["paired"]["noref"]
    e = nr["enveda_0_4"]
    t = nr["timsbench"]
    p = nr["public_np_0_4"]
    g = nr["gnps_0_4"]
    d = nr["dev_0_4"]
    pc = nr["dev_pubchem_only"]
    nl = oof_res["paired"]["nolib"]["dev_0_4"]
    extra = ""
    if top1_info is not None:
        ti = top1_info["noref"]
        extra = f" | flips={ti['rank1_flips']} H1={ti['H_top1']:.4f} G1={ti['G_top1']:.4f}"
    return (
        f"  {label:38s} | Env={e['delta']:+.5f}({e['wins']}/{e['losses']}) TIMS={t['delta']:+.5f} "
        f"PubNP={p['delta']:+.5f} GNPS={g['delta']:+.5f} PubCh={pc['delta']:+.5f} | "
        f"dev04={d['delta']:+.5f}[{d['ci_lo']:+.5f},{d['ci_hi']:+.5f}] nolib={nl['delta']:+.5f}{extra}"
    )


def main() -> int:
    t0 = time.monotonic()
    B = load_dev04_bundle(verify_ref=True)
    mols = B["mols"]
    masks = B["masks"]
    pubchem_mask = mols["pubchem_only"].to_numpy(dtype=bool)
    all_masks = {**masks, "dev_pubchem_only": pubchem_mask}
    ppm_u16 = B["ppm_u16"]

    report: dict[str, Any] = {
        "schema_version": "w20b_dev04_oof_and_null/v1",
        "baselines": {},
        "arm_a": {},
        "arm_b": {},
        "arm_c": {},
        "combo_ab": {},
        "null_controls_5seed": {},
        "arm_b_drift_robustness": {},
    }

    for base_name, tot_key, rr_base in [("0.501", "tot_0501", B["rr_0501"]), ("w18e", "tot_w18e", B["rr_w18e"])]:
        print(f"\n========================================================================", flush=True)
        print(f"BASE: {base_name}", flush=True)
        print(f"========================================================================", flush=True)

        # ---- ARM A: Strict Nested 5-Fold OOF ----
        a_grid_specs = []
        for gname in ("S_all9", "S_fam5", "S_neural6", "S_noidf8"):
            for w_rrf in (0.0, 0.25, 0.50):
                for w_blend in (0.15, 0.30, 0.45):
                    for scope in ("all_sl", "r2_25", "sameF_r2_25"):
                        if scope != "all_sl" and (gname != "S_all9" or w_rrf != 0.0 or w_blend != 0.30):
                            continue
                        if gname in ("S_neural6", "S_noidf8") and w_rrf == 0.25:
                            continue
                        key = f"{gname}_rrf{w_rrf:.2f}_w{w_blend:.2f}_{scope}"
                        a_grid_specs.append((key, gname, w_rrf, w_blend, scope))

        a_rr: dict[str, dict[str, np.ndarray]] = {}
        a_top1: dict[str, dict[str, Any]] = {}
        for key, gname, w_rrf, w_blend, scope in a_grid_specs:
            tot_m = apply_arm_a(B, tot_key, group_name=gname, w_rrf=w_rrf, w_blend=w_blend, scope=scope, gate_lib80=True)
            rr_m, t1_m = _eval_modes_tot(B, tot_m, tot_key)
            a_rr[key] = rr_m
            a_top1[key] = t1_m
            assert t1_m["noref"]["rank1_flips"] == 0, f"Arm A flipped Rank 1 on {key}!"

        oof_a = _nested_oof_select(B, a_rr, rr_base, [x[0] for x in a_grid_specs], require_env_nonneg=True)
        # Also evaluate top fixed Arm A configs (including scope comparison all_sl vs r2_25 vs sameF_r2_25)
        best_a_key = oof_a["timsbench_zeroshot_cfg"]
        print(f"[Arm A on {base_name}] OOF chosen={oof_a['chosen_by_fold']} | zero-shot={best_a_key}", flush=True)
        print(_fmt_oof(f"ArmA OOF ({base_name})", oof_a), flush=True)
        for ck in [best_a_key, "S_all9_rrf0.00_w0.30_all_sl", "S_all9_rrf0.00_w0.30_r2_25", "S_all9_rrf0.00_w0.30_sameF_r2_25", "S_fam5_rrf0.00_w0.30_all_sl"]:
            if ck in a_rr:
                f_res = {"paired": {md: {sl: paired_ci(a_rr[ck][md], rr_base[md], msk) for sl, msk in all_masks.items()} for md in ("noref", "twins", "nolib")}}
                print(_fmt_oof(f"  fixed:{ck}", f_res, a_top1[ck]), flush=True)

        report["arm_a"][base_name] = {
            "chosen_by_fold": oof_a["chosen_by_fold"],
            "timsbench_zeroshot_cfg": best_a_key,
            "nested_oof": oof_a["paired"],
            "scope_comparison": {
                ck: {
                    "top1": a_top1[ck],
                    "paired_noref": {sl: paired_ci(a_rr[ck]["noref"], rr_base["noref"], msk) for sl, msk in all_masks.items()},
                }
                for ck in ["S_all9_rrf0.00_w0.30_all_sl", "S_all9_rrf0.00_w0.30_r2_25", "S_all9_rrf0.00_w0.30_sameF_r2_25", best_a_key]
                if ck in a_rr
            },
        }

        # ---- ARM B: Strict Nested 5-Fold OOF (BOTH KEEP1 and FULL!) ----
        b_forms = [
            ("L1_cal_c8_tt", (0.5, 1.0, 1.5, 2.0)),
            ("L1_cal_c10_tt", (0.5, 1.0, 1.5, 2.0)),
            ("L1_cal_c8_all", (0.5, 1.0, 1.5, 2.0)),
            ("L1_off145_c8_tt", (0.5, 1.0, 1.5, 2.0)),
            ("L1_raw_c8_tt", (0.5, 1.0, 1.5, 2.0)),
            ("StudentT_s2_tt", (1.0, 2.0, 3.0, 4.0)),
            ("Gauss_s275_tt", (0.5, 1.0, 2.0, 3.0)),
            ("Huber_d3_tt", (0.5, 1.0, 1.5, 2.0)),
        ]
        b_pens = {f: build_arm_b_penalty(ppm_u16, f) for f, _ in b_forms}
        report["arm_b"][base_name] = {}

        best_b_cfgs = {}
        for k1_flag, k1_tag in [(True, "KEEP1"), (False, "FULL")]:
            b_rr: dict[str, dict[str, np.ndarray]] = {}
            b_top1: dict[str, dict[str, Any]] = {}
            b_keys = []
            for form, ws in b_forms:
                for w in ws:
                    ck = f"{form}_w{w:.2f}_{k1_tag}"
                    b_keys.append(ck)
                    tot_m = apply_arm_b(B, tot_key, b_pens[form], w_ppm=w, keep1=k1_flag)
                    rr_m, t1_m = _eval_modes_tot(B, tot_m, tot_key)
                    b_rr[ck] = rr_m
                    b_top1[ck] = t1_m
                    if k1_flag:
                        assert t1_m["noref"]["rank1_flips"] == 0, f"Arm B KEEP1 flipped Rank 1 on {ck}!"
            oof_b = _nested_oof_select(B, b_rr, rr_base, b_keys, require_env_nonneg=True)
            best_b = oof_b["timsbench_zeroshot_cfg"]
            best_b_cfgs[k1_tag] = best_b
            print(f"\n[Arm B {k1_tag} on {base_name}] OOF chosen={oof_b['chosen_by_fold']} | zero-shot={best_b}", flush=True)
            print(_fmt_oof(f"ArmB {k1_tag} OOF ({base_name})", oof_b), flush=True)
            # Also print per-form fixed best for scientific comparison (L1_cal vs L1_off145 vs L1_raw vs StudentT vs Gauss)
            show_keys = [best_b, f"L1_cal_c8_tt_w1.50_{k1_tag}", f"L1_off145_c8_tt_w1.50_{k1_tag}", f"L1_raw_c8_tt_w1.50_{k1_tag}", f"StudentT_s2_tt_w3.00_{k1_tag}", f"Gauss_s275_tt_w2.00_{k1_tag}"]
            seen = set()
            fixed_cmp = {}
            for ck in show_keys:
                if ck in b_rr and ck not in seen:
                    seen.add(ck)
                    f_res = {"paired": {md: {sl: paired_ci(b_rr[ck][md], rr_base[md], msk) for sl, msk in all_masks.items()} for md in ("noref", "twins", "nolib")}}
                    print(_fmt_oof(f"  fixed:{ck}", f_res, b_top1[ck]), flush=True)
                    fixed_cmp[ck] = {"top1": b_top1[ck], "paired": f_res["paired"]}
            report["arm_b"][base_name][k1_tag] = {
                "chosen_by_fold": oof_b["chosen_by_fold"],
                "timsbench_zeroshot_cfg": best_b,
                "nested_oof": oof_b["paired"],
                "fixed_highlights": fixed_cmp,
            }

        # ---- ARM C: Strict Nested 5-Fold OOF ----
        c_specs = []
        for fname in ("7fam_all_idf", "6fam_all", "5fam_no_ana", "4fam_fwd_only"):
            for tau in (0.0, 0.15, 0.30):
                for pgap in (999.0, 1.0, 0.01):
                    for sub in ("all", "sanpier"):
                        if fname == "7fam_all_idf" and pgap < 999.0:
                            continue
                        if fname in ("6fam_all", "5fam_no_ana") and pgap == 0.01:
                            continue
                        ck = f"{fname}_t{tau:.2f}_pg{pgap:g}_{sub}"
                        c_specs.append((ck, fname, tau, pgap, sub))
        c_rr: dict[str, dict[str, np.ndarray]] = {}
        c_top1: dict[str, dict[str, Any]] = {}
        for ck, fname, tau, pgap, sub in c_specs:
            tot_m = apply_arm_c(B, tot_key, fam_name=fname, tau=tau, max_pgap=pgap, subset=sub)
            rr_m, t1_m = _eval_modes_tot(B, tot_m, tot_key)
            c_rr[ck] = rr_m
            c_top1[ck] = t1_m
        oof_c_all = _nested_oof_select(B, c_rr, rr_base, [x[0] for x in c_specs if x[4] == "all"], require_env_nonneg=True)
        oof_c_sp = _nested_oof_select(B, c_rr, rr_base, [x[0] for x in c_specs if x[4] == "sanpier"], require_env_nonneg=True)
        print(f"\n[Arm C on {base_name}] C1(all) chosen={oof_c_all['chosen_by_fold']} | C2(sanpier) chosen={oof_c_sp['chosen_by_fold']}", flush=True)
        print(_fmt_oof(f"ArmC C1(all) OOF ({base_name})", oof_c_all), flush=True)
        print(_fmt_oof(f"ArmC C2(sanpier) OOF ({base_name})", oof_c_sp), flush=True)
        report["arm_c"][base_name] = {
            "C1_all": {"chosen_by_fold": oof_c_all["chosen_by_fold"], "timsbench_zeroshot_cfg": oof_c_all["timsbench_zeroshot_cfg"], "nested_oof": oof_c_all["paired"]},
            "C2_sanpier": {"chosen_by_fold": oof_c_sp["chosen_by_fold"], "timsbench_zeroshot_cfg": oof_c_sp["timsbench_zeroshot_cfg"], "nested_oof": oof_c_sp["paired"]},
        }

        # ---- COMBO A + B (apply Arm B then Arm A KEEP1 on top of base) ----
        # Parse winning Arm A and Arm B configs
        if base_name == "w18e":
            combo_cfgs = [
                ("A(S_all9_w0.30)+B(L1_c8_tt_w1.5_FULL)", "S_all9", 0.0, 0.30, "L1_cal_c8_tt", 1.5, False),
                ("A(S_all9_w0.30)+B(L1_c8_tt_w2.0_K1)", "S_all9", 0.0, 0.30, "L1_cal_c8_tt", 2.0, True),
                ("A(S_all9_w0.30)+B(StuT_s2_tt_w3.0_FULL)", "S_all9", 0.0, 0.30, "StudentT_s2_tt", 3.0, False),
            ]
        else:
            combo_cfgs = [
                ("A(S_all9_w0.45)+B(L1_c8_tt_w1.5_FULL)", "S_all9", 0.0, 0.45, "L1_cal_c8_tt", 1.5, False),
                ("A(S_all9_w0.45)+B(L1_c8_tt_w2.0_K1)", "S_all9", 0.0, 0.45, "L1_cal_c8_tt", 2.0, True),
            ]
        report["combo_ab"][base_name] = {}
        print(f"\n[Combo A+B on {base_name}]", flush=True)
        for cname, ag, arrf, aw, bf, bw, bk1 in combo_cfgs:
            # First apply Arm B, temporarily store under a temp key, then apply Arm A KEEP1!
            tot_b_m = apply_arm_b(B, tot_key, b_pens[bf], w_ppm=bw, keep1=bk1)
            for md in ("noref", "twins", "nolib"):
                for ds in DC.DEV_DATASETS:
                    B["ds_tables"][ds]["modes"][md]["_tmp_combo"] = tot_b_m[md][ds]
            tot_ab = apply_arm_a(B, "_tmp_combo", group_name=ag, w_rrf=arrf, w_blend=aw, scope="all_sl", gate_lib80=True)
            rr_ab, t1_ab = _eval_modes_tot(B, tot_ab, tot_key)
            f_res = {"paired": {md: {sl: paired_ci(rr_ab[md], rr_base[md], msk) for sl, msk in all_masks.items()} for md in ("noref", "twins", "nolib")}}
            print(_fmt_oof(f"  {cname}", f_res, t1_ab), flush=True)
            report["combo_ab"][base_name][cname] = {"top1": t1_ab, "paired": f_res["paired"]}

    # ========================================================================
    # 5-SEED SHUFFLED-SPECTRUM NULL CONTROL (on w18e, noref)
    # ========================================================================
    print("\n========================================================================", flush=True)
    print("5-SEED SHUFFLED-SPECTRUM NULL CONTROL (base=w18e, noref)", flush=True)
    print("========================================================================", flush=True)
    rr_w18e = B["rr_w18e"]["noref"]
    seeds = (101, 202, 303, 404, 505)
    null_configs = [
        ("ArmA_S_all9_w0.30_K1", lambda s: apply_arm_a(B, "tot_w18e", group_name="S_all9", w_rrf=0.0, w_blend=0.30, scope="all_sl", gate_lib80=True, null_seed=s)),
        ("ArmA_S_all9_w0.30_r2_25", lambda s: apply_arm_a(B, "tot_w18e", group_name="S_all9", w_rrf=0.0, w_blend=0.30, scope="r2_25", gate_lib80=True, null_seed=s)),
        ("ArmB_L1_cal_c8_tt_w1.5_FULL", lambda s: apply_arm_b(B, "tot_w18e", build_arm_b_penalty(ppm_u16, "L1_cal_c8_tt"), w_ppm=1.5, keep1=False, null_seed=s)),
        ("ArmB_L1_cal_c8_tt_w2.0_K1", lambda s: apply_arm_b(B, "tot_w18e", build_arm_b_penalty(ppm_u16, "L1_cal_c8_tt"), w_ppm=2.0, keep1=True, null_seed=s)),
        ("ArmB_StudentT_s2_tt_w3.0_FULL", lambda s: apply_arm_b(B, "tot_w18e", build_arm_b_penalty(ppm_u16, "StudentT_s2_tt"), w_ppm=3.0, keep1=False, null_seed=s)),
        ("ArmC_7fam_t0.30_all", lambda s: apply_arm_c(B, "tot_w18e", fam_name="7fam_all_idf", tau=0.30, max_pgap=999.0, subset="all", null_seed=s)),
        ("ArmC_4fam_t0.00_pg0.01_all", lambda s: apply_arm_c(B, "tot_w18e", fam_name="4fam_fwd_only", tau=0.00, max_pgap=0.01, subset="all", null_seed=s)),
    ]
    for nname, fn in null_configs:
        seed_deltas = []
        seed_env = []
        seed_gnps = []
        for s in seeds:
            tot_n = fn(s)
            rr_n, _ = _eval_modes_tot(B, tot_n, "tot_w18e")
            seed_deltas.append(float((rr_n["noref"] - rr_w18e).mean()))
            seed_env.append(float((rr_n["noref"][masks["enveda_0_4"]] - rr_w18e[masks["enveda_0_4"]]).mean()))
            seed_gnps.append(float((rr_n["noref"][masks["gnps_0_4"]] - rr_w18e[masks["gnps_0_4"]]).mean()))
        mean_d = float(np.mean(seed_deltas))
        std_d = float(np.std(seed_deltas))
        print(
            f"  NULL {nname:32s} | dev04 mean={mean_d:+.5f} (sd={std_d:.5f}) | seeds={[round(x, 5) for x in seed_deltas]} | "
            f"Env={float(np.mean(seed_env)):+.5f} GNPS={float(np.mean(seed_gnps)):+.5f} | pass(<=+0.0002)={mean_d <= 0.0002}",
            flush=True,
        )
        report["null_controls_5seed"][nname] = {
            "seeds": list(seeds),
            "dev04_deltas": seed_deltas,
            "dev04_mean": mean_d,
            "dev04_std": std_d,
            "enveda_mean": float(np.mean(seed_env)),
            "gnps_mean": float(np.mean(seed_gnps)),
            "pass_le_0p0002": bool(mean_d <= 0.0002),
            "pass_abs_le_0p0002": bool(abs(mean_d) <= 0.0002),
        }

    # ========================================================================
    # ARM B CALIBRATION DRIFT ROBUSTNESS (-1.5 to +1.5 ppm shift on timsTOF!)
    # ========================================================================
    print("\n========================================================================", flush=True)
    print("ARM B CALIBRATION DRIFT ROBUSTNESS (simulated timsTOF systematic shift on w18e, noref)", flush=True)
    print("========================================================================", flush=True)
    from data_loader import compute_ppm_features_from_scans
    scans_df = B["scans_df"]
    sl_full = B["sl_full"]
    s_mol = sl_full["mol_idx"].to_numpy(np.int64)
    sl_fk = sl_full["formula_key"].to_numpy(np.uint64)
    is_tt_scan = scans_df["instrument_type"].astype(str).str.lower().str.contains("timstof").to_numpy()
    for drift in (-1.5, -1.0, -0.5, 0.0, +0.5, +1.0, +1.5):
        sdf_d = scans_df.copy()
        sdf_d.loc[is_tt_scan, "precursor_mz"] = sdf_d.loc[is_tt_scan, "precursor_mz"] * (1.0 + drift * 1e-6)
        ppm_d = compute_ppm_features_from_scans(sdf_d, s_mol, sl_fk, use_up_to_3_only=False)
        row_out = {}
        for tag, form, w, k1 in [
            ("L1_cal_c8_w1.5_FULL", "L1_cal_c8_tt", 1.5, False),
            ("L1_cal_c8_w2.0_K1", "L1_cal_c8_tt", 2.0, True),
            ("L1_off145_c8_w1.5_FULL", "L1_off145_c8_tt", 1.5, False),
            ("StuT_s2_w3.0_FULL", "StudentT_s2_tt", 3.0, False),
        ]:
            tot_m = apply_arm_b(B, "tot_w18e", build_arm_b_penalty(ppm_d, form), w_ppm=w, keep1=k1)
            rr_m, t1_m = _eval_modes_tot(B, tot_m, "tot_w18e")
            d_dev = float((rr_m["noref"] - rr_w18e).mean())
            d_env = float((rr_m["noref"][masks["enveda_0_4"]] - rr_w18e[masks["enveda_0_4"]]).mean())
            d_tb = float((rr_m["noref"][masks["timsbench"]] - rr_w18e[masks["timsbench"]]).mean())
            row_out[tag] = {"dev04": d_dev, "env": d_env, "tims": d_tb, "H_top1": t1_m["noref"]["H_top1"]}
        report["arm_b_drift_robustness"][f"{drift:+.1f}ppm"] = row_out
        print(
            f"  drift={drift:+.1f}ppm | L1_cal_FULL={row_out['L1_cal_c8_w1.5_FULL']['dev04']:+.5f}(E={row_out['L1_cal_c8_w1.5_FULL']['env']:+.5f}) "
            f"L1_cal_K1={row_out['L1_cal_c8_w2.0_K1']['dev04']:+.5f} "
            f"L1_off145_FULL={row_out['L1_off145_c8_w1.5_FULL']['dev04']:+.5f} "
            f"StuT_FULL={row_out['StuT_s2_w3.0_FULL']['dev04']:+.5f}",
            flush=True,
        )

    out_p = OUT_DIR / "dev04_oof_and_null.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n[{time.monotonic()-t0:.1f}s] Saved {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
