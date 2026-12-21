#!/usr/bin/env python3
"""Phase 0B Targeted Diagnostic for Wave 20B (`w20b-keep1-rrf-massprior`):
  - Arm A: Prior-preserving (`stdR==1.0`) & Rank 2..25-scoped `zscore + RRF` KEEP1 sweeps (full vs same-formula vs within-formula) on `0.501` AND `w18e`.
  - Arm B: Precursor `ppm` residual sweep (KEEP1 & full Ranks 1..25) on `dev04_cube` (including `dev_pubchem_only` & `GNPS` & `Enveda` & `TIMS Bench`) + quick check of `boardsim_ac` `Class2B` diff-formula errors!
  - Arm C: Same-formula, same-tier unanimous swap broken down by `prior_gap = prior(R1) - prior(c)` and `both_pubchem_only` vs `both_annotated`, plus `IDF-ModCos` & `all-7` families!
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

from data_loader import load_dev04_bundle
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.isomer_rank import idf_modcos_ana as IMA
from pipeline.orth_anacross import prod_scorer as PS


def _zscore_local(x: np.ndarray) -> np.ndarray:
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


def _rrf_local(x: np.ndarray, k_rrf: float = 10.0) -> np.ndarray:
    """Descending rank -> 1 / (k_rrf + rank_1based); NaNs get 0.0."""
    n = len(x)
    out = np.zeros(n, dtype=np.float64)
    fin = np.flatnonzero(np.isfinite(x))
    if len(fin) < 2:
        return out
    ord_f = fin[np.argsort(-x[fin], kind="mergesort")]
    ranks = np.arange(1, len(ord_f) + 1, dtype=np.float64)
    out[ord_f] = 1.0 / (float(k_rrf) + ranks)
    return out


def _eval_dev04(ds_tables, n_mol, masks, rr_ref, tot_by_ds_mode, mode="noref", pubchem_mask=None):
    rr = np.zeros(n_mol, dtype=np.float64)
    for ds in DC.DEV_DATASETS:
        d = ds_tables[ds]
        md = d["modes"][mode]
        _, rr_ds = J._eval_mrr_fast(d["mol_arr"], d["n_mol"], tot_by_ds_mode[ds], d["frank"], d["is_ans"], lib_arr=md["lib_m"], cutoff=md["cut_m"])
        rr[d["gidx"]] = np.nan_to_num(rr_ds, nan=0.0)
    out = {}
    for k, msk in masks.items():
        d_m = rr[msk] - rr_ref[msk]
        out[k] = (float(d_m.mean()), int((d_m > 1e-12).sum()), int((d_m < -1e-12).sum()))
    if pubchem_mask is not None:
        d_p = rr[pubchem_mask] - rr_ref[pubchem_mask]
        out["pubchem_only"] = (float(d_p.mean()), int((d_p > 1e-12).sum()), int((d_p < -1e-12).sum()))
    return rr, out


def _fmt_res(label: str, res: dict):
    e = res["enveda_0_4"]
    t = res["timsbench"]
    p = res["public_np_0_4"]
    g = res["gnps_0_4"]
    d = res["dev_0_4"]
    pc = res.get("pubchem_only", (0.0, 0, 0))
    return (
        f"  {label:46s} | Env={e[0]:+.5f}({e[1]}/{e[2]}) TIMS={t[0]:+.5f}({t[1]}/{t[2]}) "
        f"PubNP={p[0]:+.5f} GNPS={g[0]:+.5f} PubCh={pc[0]:+.5f} | dev04={d[0]:+.5f}({d[1]}W/{d[2]}L)"
    )


def main() -> int:
    t0 = time.monotonic()
    B = load_dev04_bundle(verify_ref=True)
    mols = B["mols"]
    n_mol = B["n_mol"]
    masks = B["masks"]
    pubchem_mask = mols["pubchem_only"].to_numpy(dtype=bool)
    signals = B["signals_sl"]
    sl_ann = B["sl_is_annotated"]
    ppm_u16 = B["ppm_u16"]
    ppm_u3 = B["ppm_u3"]
    ds_tables = B["ds_tables"]

    # ==================================================================
    # ARM A: Variance-Locked (0% prior shrinkage) & Rank 2..25 KEEP1 Fusion
    # ==================================================================
    print("\n================ ARM A1: VARIANCE-LOCKED (stdR==1.0, 0% prior shrinkage) SINGLE SIGNALS + MULTI-SCORER K1 ================", flush=True)
    # Build per-molecule potential P_multi on shortlist, then PS.blend(sp_base_post, P_multi, w) + apply_keep1_projection!
    for base_name, tot_key, rr_base_dict in [("0.501", "tot_0501", B["rr_0501"]), ("w18e", "tot_w18e", B["rr_w18e"])]:
        print(f"\n--- Base: {base_name} (noref) ---", flush=True)
        # First check each single signal with exact stdR==1.0 variance lock!
        if base_name == "0.501":
            single_list = ["glacier_v2", "fiora_hyb", "fiora_ent", "flare_v1", "flare_v2", "w13_comb", "anacross", "idf_noref", "ens4", "frag_loss", "raw_ana", "iceberg"]
            for sname in single_list:
                arr_sig = signals[sname]
                tot_map = {}
                for ds in DC.DEV_DATASETS:
                    d = ds_tables[ds]
                    md = d["modes"]["noref"]
                    tot0 = md[tot_key]
                    tot_e = tot0.copy()
                    short_ds = d["short"]
                    sl_pos = d["sl_pos"]
                    frank = d["frank"]
                    sig_ds = arr_sig[sl_pos]
                    cov_ds = np.isfinite(sig_ds)
                    prior_sl = np.nan_to_num(d["prior"][short_ds], nan=0.0)
                    sp_base = np.nan_to_num(tot0[short_ds], nan=0.0) - prior_sl
                    # Per-mol zscore of sig_ds
                    z_ds = np.zeros(len(short_ds), dtype=np.float64)
                    for a, b in zip(d["cuts_s"][:-1], d["cuts_s"][1:]):
                        loc = d["ord_s"][a:b]
                        z_ds[loc] = _zscore_local(sig_ds[loc])
                    sp_new, _ = PS.blend(sp_base, np.where(cov_ds, z_ds, 0.0), d["mol_arr"][short_ds], 0.15, mode="raw", covered=cov_ds)
                    tot_cand = tot0.copy()
                    tot_cand[short_ds] = tot0[short_ds] + (sp_new - sp_base)
                    for a, b in zip(d["cuts_s"][:-1], d["cuts_s"][1:]):
                        loc = d["ord_s"][a:b]
                        if len(loc) < 2 or not cov_ds[loc].any():
                            continue
                        mi_local = int(d["mol_arr"][short_ds[loc[0]]])
                        if md["mol_promoted"][mi_local] or md["mol_lib_max"][mi_local] >= 0.80:
                            continue
                        g_rows = short_ds[loc]
                        proj, _ = IMA.apply_keep1_projection(tot0[g_rows], tot_cand[g_rows], frank[g_rows], row_order=g_rows)
                        tot_e[g_rows] = proj
                    tot_map[ds] = tot_e
                _, res = _eval_dev04(ds_tables, n_mol, masks, rr_base_dict["noref"], tot_map, "noref", pubchem_mask)
                print(_fmt_res(f"VL(w=0.15) single:{sname}", res), flush=True)

        # Now test multi-scorer (1 - w_rrf)*zscore_blend + w_rrf*rrf_blend (stdR==1.0 variance-locked)
        # Try several orthogonal signal subsets:
        #   S_all: glacier_v2, fiora_hyb, flare_v1, flare_v2, w13_comb, anacross, idf_noref, ens4, frag_loss
        #   S_orth (signals under-represented or post-combiner): w13_comb, anacross, idf_noref, raw_ana, fiora_hyb, glacier_v2
        #   S_noidf (non-IDF orthogonal when base=w18e): glacier_v2, fiora_hyb, flare_v1, flare_v2, w13_comb, anacross, ens4, frag_loss
        #   S_ana_w13: w13_comb, anacross, idf_noref, raw_ana
        #   S_neural6: glacier_v2, fiora_hyb, flare_v2, w13_comb, anacross, ens4
        sig_groups = {
            "S_all9": ("glacier_v2", "fiora_hyb", "flare_v1", "flare_v2", "w13_comb", "anacross", "idf_noref", "ens4", "frag_loss"),
            "S_noidf8": ("glacier_v2", "fiora_hyb", "flare_v1", "flare_v2", "w13_comb", "anacross", "ens4", "frag_loss"),
            "S_neural6": ("glacier_v2", "fiora_hyb", "flare_v2", "w13_comb", "anacross", "ens4"),
            "S_orth4": ("w13_comb", "anacross", "idf_noref", "raw_ana"),
            "S_orth3_noidf": ("w13_comb", "anacross", "raw_ana"),
        }
        for gname, gcols in sig_groups.items():
            for w_rrf in (0.0, 0.5, 1.0):
                for w_blend in (0.10, 0.25, 0.45):
                    for scope in ("all_sl", "r2_25_only", "sameF_r2_25"):
                        if scope != "all_sl" and (w_blend != 0.25 or gname not in ("S_all9", "S_noidf8", "S_orth4")):
                            continue
                        tot_map = {}
                        for ds in DC.DEV_DATASETS:
                            d = ds_tables[ds]
                            md = d["modes"]["noref"]
                            tot0 = md[tot_key]
                            tot_e = tot0.copy()
                            short_ds = d["short"]
                            sl_pos = d["sl_pos"]
                            frank = d["frank"]
                            fkey = d["fkey"]
                            prior_sl = np.nan_to_num(d["prior"][short_ds], nan=0.0)
                            sp_base = np.nan_to_num(tot0[short_ds], nan=0.0) - prior_sl
                            # Compute per-mol multi-scorer potential
                            pot_ds = np.zeros(len(short_ds), dtype=np.float64)
                            cov_ds = np.zeros(len(short_ds), dtype=bool)
                            raw_cols = [signals[c][sl_pos] for c in gcols]
                            for a, b in zip(d["cuts_s"][:-1], d["cuts_s"][1:]):
                                loc = d["ord_s"][a:b]
                                if len(loc) < 2:
                                    continue
                                z_acc = np.zeros(len(loc), dtype=np.float64)
                                z_cnt = np.zeros(len(loc), dtype=np.float64)
                                r_acc = np.zeros(len(loc), dtype=np.float64)
                                r_cnt = np.zeros(len(loc), dtype=np.float64)
                                for rc in raw_cols:
                                    v = rc[loc]
                                    fin = np.isfinite(v)
                                    if fin.sum() < 2:
                                        continue
                                    zv = _zscore_local(v)
                                    rv = _zscore_local(_rrf_local(v, k_rrf=10.0))
                                    z_acc[fin] += zv[fin]
                                    z_cnt[fin] += 1.0
                                    r_acc[fin] += rv[fin]
                                    r_cnt[fin] += 1.0
                                has_any = z_cnt > 0
                                if has_any.any():
                                    zm = np.where(has_any, z_acc / np.maximum(z_cnt, 1.0), 0.0)
                                    rm = np.where(has_any, r_acc / np.maximum(r_cnt, 1.0), 0.0)
                                    pot_ds[loc] = (1.0 - w_rrf) * zm + w_rrf * rm
                                    cov_ds[loc] = has_any
                            sp_new, _ = PS.blend(sp_base, np.where(cov_ds, pot_ds, 0.0), d["mol_arr"][short_ds], w_blend, mode="raw", covered=cov_ds)
                            tot_cand = tot0.copy()
                            tot_cand[short_ds] = tot0[short_ds] + (sp_new - sp_base)
                            for a, b in zip(d["cuts_s"][:-1], d["cuts_s"][1:]):
                                loc = d["ord_s"][a:b]
                                if len(loc) < 2 or not cov_ds[loc].any():
                                    continue
                                mi_local = int(d["mol_arr"][short_ds[loc[0]]])
                                if md["mol_promoted"][mi_local] or md["mol_lib_max"][mi_local] >= 0.80:
                                    continue
                                g_rows = short_ds[loc]
                                if scope == "all_sl":
                                    proj, _ = IMA.apply_keep1_projection(tot0[g_rows], tot_cand[g_rows], frank[g_rows], row_order=g_rows)
                                    tot_e[g_rows] = proj
                                else:
                                    # Restrict strictly to current Ranks 2..25 (or same-formula subset of Ranks 2..25)
                                    perm = np.lexsort((g_rows, frank[g_rows], -np.nan_to_num(tot0[g_rows], nan=-1e9)))
                                    if len(perm) < 3:
                                        continue
                                    r1_fk = int(fkey[g_rows[perm[0]]])
                                    r2_25 = perm[1:min(25, len(perm))]
                                    if scope == "sameF_r2_25":
                                        r2_25 = np.array([p for p in r2_25 if int(fkey[g_rows[p]]) == r1_fk], dtype=np.int64)
                                    if len(r2_25) < 2:
                                        continue
                                    # Reorder ONLY the selected slots using tot_cand, preserving the exact base score values of those slots!
                                    sel_rows = g_rows[r2_25]
                                    base_vals_sorted = tot0[sel_rows].copy()  # already in descending order!
                                    ord_new = np.lexsort((sel_rows, frank[sel_rows], -np.nan_to_num(tot_cand[sel_rows], nan=-1e9)))
                                    tot_e[sel_rows[ord_new]] = base_vals_sorted
                            tot_map[ds] = tot_e
                        _, res = _eval_dev04(ds_tables, n_mol, masks, rr_base_dict["noref"], tot_map, "noref", pubchem_mask)
                        if w_blend == 0.25 or res["dev_0_4"][0] > 0.0010:
                            print(_fmt_res(f"VL {gname} rrf={w_rrf:.1f} w={w_blend:.2f} {scope}", res), flush=True)

    # ==================================================================
    # ARM A2: Pure Rank 2..25 RRF + Z-Score Direct Blend (0.532 recipe, NO variance-lock on sp_base, mixing base score/rank directly)
    # ==================================================================
    print("\n================ ARM A2: DIRECT RANK 2..25 BASE+MULTI RRF/ZSCORE (0.532 style, on w18e) ================", flush=True)
    for gname, gcols in [
        ("S_all9", ("glacier_v2", "fiora_hyb", "flare_v1", "flare_v2", "w13_comb", "anacross", "idf_noref", "ens4", "frag_loss")),
        ("S_noidf8", ("glacier_v2", "fiora_hyb", "flare_v1", "flare_v2", "w13_comb", "anacross", "ens4", "frag_loss")),
        ("S_orth4", ("w13_comb", "anacross", "idf_noref", "raw_ana")),
    ]:
        for scope in ("r2_25", "sameF_r2_25"):
            for w_mix in (0.05, 0.15, 0.30):
                for w_rrf in (0.0, 0.5, 1.0):
                    tot_map = {}
                    for ds in DC.DEV_DATASETS:
                        d = ds_tables[ds]
                        md = d["modes"]["noref"]
                        tot0 = md["tot_w18e"]
                        tot_e = tot0.copy()
                        short_ds = d["short"]
                        sl_pos = d["sl_pos"]
                        frank = d["frank"]
                        fkey = d["fkey"]
                        raw_cols = [signals[c][sl_pos] for c in gcols]
                        for a, b in zip(d["cuts_s"][:-1], d["cuts_s"][1:]):
                            loc = d["ord_s"][a:b]
                            if len(loc) < 3:
                                continue
                            mi_local = int(d["mol_arr"][short_ds[loc[0]]])
                            if md["mol_promoted"][mi_local] or md["mol_lib_max"][mi_local] >= 0.80:
                                continue
                            g_rows = short_ds[loc]
                            perm = np.lexsort((g_rows, frank[g_rows], -np.nan_to_num(tot0[g_rows], nan=-1e9)))
                            r1_fk = int(fkey[g_rows[perm[0]]])
                            sub_p = perm[1:min(25, len(perm))]
                            if scope == "sameF_r2_25":
                                sub_p = np.array([p for p in sub_p if int(fkey[g_rows[p]]) == r1_fk], dtype=np.int64)
                            if len(sub_p) < 2:
                                continue
                            sub_loc = loc[sub_p]
                            sel_rows = g_rows[sub_p]
                            # Z-score and RRF computed strictly over the selected Rank 2..25 pool
                            zb = _zscore_local(tot0[sel_rows])
                            rb = _zscore_local(_rrf_local(tot0[sel_rows], k_rrf=10.0))
                            base_comb = (1.0 - w_rrf) * zb + w_rrf * rb
                            z_acc = np.zeros(len(sub_loc), dtype=np.float64)
                            z_cnt = np.zeros(len(sub_loc), dtype=np.float64)
                            r_acc = np.zeros(len(sub_loc), dtype=np.float64)
                            for rc in raw_cols:
                                v = rc[sub_loc]
                                fin = np.isfinite(v)
                                if fin.sum() < 2:
                                    continue
                                z_acc[fin] += _zscore_local(v)[fin]
                                r_acc[fin] += _zscore_local(_rrf_local(v, k_rrf=10.0))[fin]
                                z_cnt[fin] += 1.0
                            if not (z_cnt > 0).any():
                                continue
                            zm = np.where(z_cnt > 0, z_acc / np.maximum(z_cnt, 1.0), 0.0)
                            rm = np.where(z_cnt > 0, r_acc / np.maximum(z_cnt, 1.0), 0.0)
                            multi_comb = (1.0 - w_rrf) * zm + w_rrf * rm
                            new_sc = (1.0 - w_mix) * base_comb + w_mix * multi_comb
                            base_vals_sorted = tot0[sel_rows].copy()
                            ord_new = np.lexsort((sel_rows, frank[sel_rows], -new_sc))
                            tot_e[sel_rows[ord_new]] = base_vals_sorted
                        tot_map[ds] = tot_e
                    _, res = _eval_dev04(ds_tables, n_mol, masks, B["rr_w18e"]["noref"], tot_map, "noref", pubchem_mask)
                    print(_fmt_res(f"A2 {gname} {scope:11s} mix={w_mix:.2f} rrf={w_rrf:.1f}", res), flush=True)

    # ==================================================================
    # ARM B: Calibrated Precursor PPM Residual Penalty (KEEP1 & Full 1..25)
    # ==================================================================
    print("\n================ ARM B: CALIBRATED PRECURSOR PPM RESIDUAL (noref, on 0.501 & w18e) ================", flush=True)
    for base_name, tot_key, rr_base_dict in [("0.501", "tot_0501", B["rr_0501"]), ("w18e", "tot_w18e", B["rr_w18e"])]:
        print(f"\n--- Arm B Base: {base_name} ---", flush=True)
        for ppm_src_name, ppm_d in [("u16", ppm_u16), ("u3", ppm_u3)]:
            for feat_name, pen_fn in [
                ("ll_s275", lambda d: d["ppm_ll_s275"]),
                ("ll_s200", lambda d: d["ppm_ll_s200"]),
                ("abs_cal_p1_c10", lambda d: -np.minimum(d["ppm_abs_cal"], 10.0)),
                ("abs_cal_p2_c10", lambda d: -(np.minimum(d["ppm_abs_cal"], 10.0) ** 2) / 10.0),
                ("med_cal_p2_c10", lambda d: -(np.minimum(d["ppm_signed_cal_med"], 10.0) ** 2) / 10.0),
                ("abs_off145_p2", lambda d: -(np.minimum(d["ppm_abs_off145"], 10.0) ** 2) / 10.0),
            ]:
                if ppm_src_name == "u3" and feat_name not in ("ll_s275", "abs_cal_p2_c10"):
                    continue
                if base_name == "w18e" and ppm_src_name == "u3":
                    continue
                pen_sl = pen_fn(ppm_d)
                for keep1 in (True, False):
                    for w_ppm in (0.10, 0.25, 0.50, 1.00, 2.00):
                        if feat_name in ("abs_cal_p1_c10", "med_cal_p2_c10", "abs_off145_p2") and w_ppm not in (0.25, 0.50, 1.00):
                            continue
                        tot_map = {}
                        for ds in DC.DEV_DATASETS:
                            d = ds_tables[ds]
                            md = d["modes"]["noref"]
                            tot0 = md[tot_key]
                            tot_e = tot0.copy()
                            short_ds = d["short"]
                            sl_pos = d["sl_pos"]
                            frank = d["frank"]
                            pen_ds = pen_sl[sl_pos]
                            for a, b in zip(d["cuts_s"][:-1], d["cuts_s"][1:]):
                                loc = d["ord_s"][a:b]
                                if len(loc) < 2:
                                    continue
                                mi_local = int(d["mol_arr"][short_ds[loc[0]]])
                                if md["mol_promoted"][mi_local]:
                                    continue
                                g_rows = short_ds[loc]
                                tc = tot0[g_rows] + w_ppm * pen_ds[loc]
                                if keep1:
                                    proj, _ = IMA.apply_keep1_projection(tot0[g_rows], tc, frank[g_rows], row_order=g_rows)
                                    tot_e[g_rows] = proj
                                else:
                                    tot_e[g_rows] = tc
                            tot_map[ds] = tot_e
                        _, res = _eval_dev04(ds_tables, n_mol, masks, rr_base_dict["noref"], tot_map, "noref", pubchem_mask)
                        tag = "K1" if keep1 else "FULL"
                        if res["dev_0_4"][0] > 0.0001 or (feat_name == "ll_s275" and w_ppm in (0.25, 0.50, 1.00)):
                            print(_fmt_res(f"B {ppm_src_name} {feat_name:14s} {tag:4s} w={w_ppm:.2f}", res), flush=True)

    # ==================================================================
    # ARM C: Same-Formula, Same-Tier + Prior-Gap & Margin-Gated Unanimous Swap
    # ==================================================================
    print("\n================ ARM C: SAME-FORMULA, SAME-TIER + PRIOR-GAP BOUNDED UNANIMOUS SWAP (noref, 0.501) ================", flush=True)
    fam_sets = {
        "7fam_all_idf": ("glacier_v2", "fiora_hyb", "flare_v2", "w13_comb", "anacross", "ens4", "idf_noref"),
        "6fam_all": ("glacier_v2", "fiora_hyb", "flare_v2", "w13_comb", "anacross", "ens4"),
        "5fam_no_ana": ("glacier_v2", "fiora_hyb", "flare_v2", "w13_comb", "ens4"),
        "4fam_fwd_only": ("glacier_v2", "fiora_hyb", "flare_v1", "flare_v2"),
    }
    for fname, fcols in fam_sets.items():
        for max_pgap in (999.0, 1.0, 0.25, 0.01):
            for tier_filt in ("both_same", "both_pubchem"):
                if tier_filt == "both_pubchem" and max_pgap not in (999.0, 0.25):
                    continue
                for tau in (0.0, 0.15, 0.30):
                    tp, fp, neut = 0, 0, 0
                    dm_all, dm_env, dm_tb, dm_pc = 0.0, 0.0, 0.0, 0.0
                    for ds in DC.DEV_DATASETS:
                        d = ds_tables[ds]
                        md = d["modes"]["noref"]
                        tot0 = md["tot_0501"]
                        frank = d["frank"]
                        fkey = d["fkey"]
                        prior = d["prior"]
                        is_ans = d["is_ans"]
                        short_ds = d["short"]
                        sl_pos = d["sl_pos"]
                        for a, b in zip(d["cuts_s"][:-1], d["cuts_s"][1:]):
                            loc = d["ord_s"][a:b]
                            if len(loc) < 2:
                                continue
                            mi_local = int(d["mol_arr"][short_ds[loc[0]]])
                            if md["mol_promoted"][mi_local] or md["mol_lib_max"][mi_local] >= 0.80:
                                continue
                            gi = int(d["gidx"][mi_local])
                            g_rows = short_ds[loc]
                            s_idx = sl_pos[loc]
                            perm = np.lexsort((g_rows, frank[g_rows], -np.nan_to_num(tot0[g_rows], nan=-1e9)))
                            top = perm[:min(10, len(perm))]
                            r1_loc = int(top[0])
                            r1_row = int(g_rows[r1_loc])
                            r1_fk = int(fkey[r1_row])
                            r1_ann = bool(sl_ann[s_idx[r1_loc]])
                            if tier_filt == "both_pubchem" and r1_ann:
                                continue
                            zfams = [_zscore_local(signals[c][s_idx]) for c in fcols]
                            rawfams = [signals[c][s_idx] for c in fcols]
                            best_c = None
                            best_mm = -1e9
                            for rnk_idx in range(1, len(top)):
                                c_loc = int(top[rnk_idx])
                                c_row = int(g_rows[c_loc])
                                if int(fkey[c_row]) != r1_fk:
                                    continue
                                if bool(sl_ann[s_idx[c_loc]]) != r1_ann:
                                    continue
                                # Prior gap: prior(R1) - prior(c)
                                pgap = float(prior[r1_row] - prior[c_row])
                                if pgap > max_pgap:
                                    continue
                                margins = []
                                ok = True
                                for rf, zf in zip(rawfams, zfams):
                                    if not (np.isfinite(rf[c_loc]) and np.isfinite(rf[r1_loc])):
                                        ok = False
                                        break
                                    m = float(zf[c_loc] - zf[r1_loc])
                                    if m < tau:
                                        ok = False
                                        break
                                    margins.append(m)
                                if ok:
                                    mm = min(margins)
                                    if mm > best_mm:
                                        best_mm = mm
                                        best_c = (rnk_idx + 1, c_row)
                            if best_c is not None:
                                c_old_rank, c_row = best_c
                                r1_is_ans = bool(is_ans[r1_row])
                                c_is_ans = bool(is_ans[c_row])
                                if c_is_ans and not r1_is_ans:
                                    tp += 1
                                    dm = 1.0 - (1.0 / c_old_rank)
                                elif r1_is_ans and not c_is_ans:
                                    fp += 1
                                    dm = -0.5
                                else:
                                    neut += 1
                                    dm = 0.0
                                dm_all += dm
                                if masks["enveda_0_4"][gi]:
                                    dm_env += dm
                                if masks["timsbench"][gi]:
                                    dm_tb += dm
                                if pubchem_mask[gi]:
                                    dm_pc += dm
                    if tp + fp + neut >= 2:
                        print(
                            f"  {fname:13s} pgap<={max_pgap:5.2f} {tier_filt:12s} tau={tau:.2f} | trig={tp+fp+neut:3d} TP={tp:2d} FP={fp:2d} | "
                            f"dEnv={dm_env/masks['enveda_0_4'].sum():+.5f} dTIMS={dm_tb/masks['timsbench'].sum():+.5f} "
                            f"dPubCh={dm_pc/pubchem_mask.sum():+.5f} dDev04={dm_all/n_mol:+.5f}",
                            flush=True,
                        )

    print(f"\n[{time.monotonic()-t0:.1f}s] Phase 0B diagnostic complete.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
