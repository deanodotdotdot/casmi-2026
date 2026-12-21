#!/usr/bin/env python3
"""Phase 0 Diagnostic for Wave 20B (`w20b-keep1-rrf-massprior`):
  - Verifies exact 1e-12 match of `0.501` and `w18e` baselines on `dev04_cube`.
  - Measures Hit@1, Ranks 2..25 MRR, error anatomy (same-formula vs diff-formula, same-tier vs cross-tier).
  - Arm A: individual signal Rank 2..25 KEEP1 MRR lift & correlation matrix on !promoted (lib_max < 0.80).
  - Arm B: precursor ppm error separation between true formula vs wrong-formula Rank 1 & Rank 2..25 candidates.
  - Arm C: same-formula, same-annotation-tier multi-family unanimous swap true-win vs false-harm counts (overall & regimes).
"""
from __future__ import annotations

import json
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


def _zscore_vec(x: np.ndarray) -> np.ndarray:
    fin = np.isfinite(x)
    if fin.sum() < 2:
        return np.zeros_like(x, dtype=np.float64)
    vals = x[fin]
    mu = float(vals.mean())
    sd = float(vals.std())
    if sd < 1e-12:
        return np.zeros_like(x, dtype=np.float64)
    out = np.zeros_like(x, dtype=np.float64)
    out[fin] = (vals - mu) / sd
    return out


def main() -> int:
    t0 = time.monotonic()
    B = load_dev04_bundle(verify_ref=True)
    mols = B["mols"]
    n_mol = B["n_mol"]
    masks = B["masks"]
    signals = B["signals_sl"]
    sl_ann = B["sl_is_annotated"]
    ppm_u16 = B["ppm_u16"]
    ppm_u3 = B["ppm_u3"]
    ds_tables = B["ds_tables"]

    # Precompute molecule-level regime flags
    adducts_csv = mols["adducts_csv"].astype(str).tolist()
    has_neg = mols["has_neg"].to_numpy(dtype=bool)
    has_pos = mols["has_pos"].to_numpy(dtype=bool)
    has_non_mh = mols["has_non_mh"].to_numpy(dtype=bool)
    mw = mols["neutral_mass"].to_numpy(dtype=np.float64)
    is_neg_only = has_neg & (~has_pos)
    is_heavy450 = np.isfinite(mw) & (mw >= 450.0)
    is_sanpier_regime = is_neg_only | has_non_mh | is_heavy450

    # ------------------------------------------------------------------
    # 1. Baseline Anatomy (noref) on 0.501 and w18e
    # ------------------------------------------------------------------
    print("\n================ 1. BASELINE ANATOMY (noref) ================", flush=True)
    for bname, tot_key, rr_dict in [("0.501", "tot_0501", B["rr_0501"]), ("w18e", "tot_w18e", B["rr_w18e"])]:
        rr = rr_dict["noref"]
        h1 = (rr >= 0.999999).astype(np.float64)
        r2_25 = np.where((rr > 0.0) & (rr < 0.999999), rr, 0.0)
        print(f"--- Baseline: {bname} ---", flush=True)
        for sname, msk in masks.items():
            print(f"  {sname:14s} (n={int(msk.sum()):4d}) | MRR={rr[msk].mean():.5f} | Hit@1={h1[msk].mean():.5f} | R2..25={r2_25[msk].mean():.5f}", flush=True)

    # Detailed error decomposition on 0.501 noref (!promoted, lib_max < 0.80)
    rows_diag = []
    for ds in DC.DEV_DATASETS:
        d = ds_tables[ds]
        md = d["modes"]["noref"]
        tot = md["tot_0501"]
        frank = d["frank"]
        fkey = d["fkey"]
        is_ans = d["is_ans"]
        lib_m = md["lib_m"]
        cut_m = md["cut_m"]
        sl_pos = d["sl_pos"]
        short_ds = d["short"]
        # Map global ds row -> sl_pos (-1 if not in shortlist)
        row_to_sl = np.full(len(tot), -1, dtype=np.int64)
        row_to_sl[short_ds] = sl_pos
        mol_lib_max = md["mol_lib_max"]
        mol_prom = md["mol_promoted"]

        for mi_local, (a, b) in enumerate(zip(d["cuts_all"][:-1], d["cuts_all"][1:])):
            rows = d["ord_all"][a:b]
            gi = int(d["gidx"][mi_local])
            prom = bool(mol_prom[mi_local])
            lmax = float(mol_lib_max[mi_local])
            # Exact order matching rank_score.order
            if lib_m is not None:
                lv = lib_m[rows]
                cv = cut_m[rows] if np.ndim(cut_m) > 0 else float(cut_m)
                is_p = np.isfinite(lv) & (lv >= cv)
                lv_s = np.where(is_p, lv, -1.0)
                perm = np.lexsort((rows, frank[rows], -np.nan_to_num(tot[rows], nan=-1e9), -lv_s, ~is_p))
            else:
                perm = np.lexsort((rows, frank[rows], -np.nan_to_num(tot[rows], nan=-1e9)))
            ord_rows = rows[perm]
            ans_pos = np.flatnonzero(is_ans[ord_rows])
            ans_rank = int(ans_pos[0] + 1) if len(ans_pos) > 0 else 999999
            r1_row = int(ord_rows[0])
            r1_sl = int(row_to_sl[r1_row])
            r1_fk = int(fkey[r1_row])
            r1_ann = bool(sl_ann[r1_sl]) if r1_sl >= 0 else False
            r1_ppm = float(ppm_u16["ppm_abs_cal"][r1_sl]) if r1_sl >= 0 else np.nan
            r1_ppm3 = float(ppm_u3["ppm_abs_cal"][r1_sl]) if r1_sl >= 0 else np.nan
            if len(ans_pos) > 0:
                a_row = int(ord_rows[ans_pos[0]])
                a_sl = int(row_to_sl[a_row])
                a_fk = int(fkey[a_row])
                a_ann = bool(sl_ann[a_sl]) if a_sl >= 0 else False
                a_ppm = float(ppm_u16["ppm_abs_cal"][a_sl]) if a_sl >= 0 else np.nan
                a_ppm3 = float(ppm_u3["ppm_abs_cal"][a_sl]) if a_sl >= 0 else np.nan
                same_fk = (a_fk == r1_fk)
                same_tier = (a_ann == r1_ann)
            else:
                a_sl, a_fk, a_ann, a_ppm, a_ppm3, same_fk, same_tier = -1, -1, False, np.nan, np.nan, False, False
            rows_diag.append({
                "ds": ds, "gi": gi, "prom": prom, "lmax": lmax, "ans_rank": ans_rank,
                "in_sl": a_sl >= 0, "same_fk": same_fk, "same_tier": same_tier,
                "r1_ann": r1_ann, "a_ann": a_ann, "r1_ppm": r1_ppm, "a_ppm": a_ppm,
                "r1_ppm3": r1_ppm3, "a_ppm3": a_ppm3,
                "neg_only": bool(is_neg_only[gi]), "non_mh": bool(has_non_mh[gi]),
                "heavy450": bool(is_heavy450[gi]), "sanpier_reg": bool(is_sanpier_regime[gi]),
            })
    ddf = pd.DataFrame(rows_diag)

    print("\n================ 2. ERROR ANATOMY (!promoted, noref, 0.501) ================", flush=True)
    for ds_label, sub in [("ALL dev_0_4", ddf)] + [(ds, ddf[ddf["ds"] == ds]) for ds in DC.DEV_DATASETS]:
        np_sub = sub[~sub["prom"]]
        r2_25 = np_sub[(np_sub["ans_rank"] >= 2) & (np_sub["ans_rank"] <= 25)]
        r2_10 = np_sub[(np_sub["ans_rank"] >= 2) & (np_sub["ans_rank"] <= 10)]
        r_gt25_sl = np_sub[(np_sub["ans_rank"] > 25) & (np_sub["in_sl"])]
        sf_2_25 = r2_25[r2_25["same_fk"]]
        df_2_25 = r2_25[~r2_25["same_fk"]]
        sf_st_2_10 = r2_10[r2_10["same_fk"] & r2_10["same_tier"]]
        sf_ct_2_10 = r2_10[r2_10["same_fk"] & (~r2_10["same_tier"])]
        # KEEP1 oracle ceiling: if all R2..25 (or all R2..SL) moved to Rank 2 (RR=0.5)
        cur_rr_2_25 = (1.0 / r2_25["ans_rank"]).sum()
        oracle_k1_25 = (0.5 * len(r2_25) - cur_rr_2_25) / len(sub)
        oracle_k1_sl = (0.5 * (len(r2_25) + len(r_gt25_sl)) - cur_rr_2_25) / len(sub)
        print(
            f"  {ds_label:26s} n={len(sub):4d} !prom={len(np_sub):4d} | R2..25={len(r2_25):3d} "
            f"(sameF={len(sf_2_25):3d}, diffF={len(df_2_25):3d}) | R>25_inSL={len(r_gt25_sl):3d} | "
            f"R2..10 sameF: sameTier={len(sf_st_2_10):3d}, crossTier={len(sf_ct_2_10):3d} | "
            f"K1_oracle(2..25)={oracle_k1_25:+.4f}, (2..SL)={oracle_k1_sl:+.4f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 3. Arm B Diagnostic: Precursor ppm separation on diff-formula errors
    # ------------------------------------------------------------------
    print("\n================ 3. ARM B: PRECURSOR PPM ON DIFF-FORMULA ERRORS (!promoted, noref) ================", flush=True)
    for ds_label, sub in [("ALL dev_0_4", ddf)] + [(ds, ddf[ddf["ds"] == ds]) for ds in DC.DEV_DATASETS]:
        df_err = sub[(~sub["prom"]) & (sub["ans_rank"] >= 2) & (sub["in_sl"]) & (~sub["same_fk"])]
        if len(df_err) == 0:
            print(f"  {ds_label:26s} diffF_err=0", flush=True)
            continue
        better_u16 = (df_err["a_ppm"] < df_err["r1_ppm"]).mean()
        better_u3 = (df_err["a_ppm3"] < df_err["r1_ppm3"]).mean()
        gap_med = (df_err["r1_ppm"] - df_err["a_ppm"]).median()
        gap_mean = (df_err["r1_ppm"] - df_err["a_ppm"]).mean()
        print(
            f"  {ds_label:26s} diffF_err={len(df_err):3d} | med|ppm_cal|(R1)={df_err['r1_ppm'].median():.2f} "
            f"vs med|ppm_cal|(Ans)={df_err['a_ppm'].median():.2f} | Ans_closer_u16={better_u16:.3f} u3={better_u3:.3f} | "
            f"mean(R1-Ans)={gap_mean:+.2f}ppm med={gap_med:+.2f}ppm",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 4. Arm A Diagnostic: Single-Signal KEEP1 Rank 2..25 Pure Rerank & Blend
    # ------------------------------------------------------------------
    print("\n================ 4. ARM A: SINGLE-SIGNAL KEEP1 RANK 2..SL DIAGNOSTIC (noref, vs 0.501) ================", flush=True)
    sig_names = [
        "glacier_v2", "fiora_hyb", "fiora_ent", "flare_v1", "flare_v2",
        "w13_comb", "w13_h2", "w13_h1", "anacross", "idf_noref",
        "ens4", "frag_loss", "raw_ana", "iceberg",
    ]
    # Test gentle +0.25*zscore(sig) on top of 0.501 post-BDN with KEEP1 projection (lib_max < 0.80, !promoted)
    rr_base = B["rr_0501"]["noref"]
    for sname in sig_names:
        arr_sig = signals[sname]
        rr_s = np.zeros(n_mol, dtype=np.float64)
        for ds in DC.DEV_DATASETS:
            d = ds_tables[ds]
            md = d["modes"]["noref"]
            tot0 = md["tot_0501"]
            tot_e = tot0.copy()
            frank = d["frank"]
            short_ds = d["short"]
            sl_pos = d["sl_pos"]
            sig_ds = arr_sig[sl_pos]
            for a, b in zip(d["cuts_s"][:-1], d["cuts_s"][1:]):
                loc = d["ord_s"][a:b]
                if len(loc) < 2:
                    continue
                mi_local = int(d["mol_arr"][short_ds[loc[0]]])
                if md["mol_promoted"][mi_local] or md["mol_lib_max"][mi_local] >= 0.80:
                    continue
                g_rows = short_ds[loc]
                sv = sig_ds[loc]
                if not np.isfinite(sv).any():
                    continue
                z_sv = _zscore_vec(sv)
                z_base = _zscore_vec(tot0[g_rows])
                cand_sc = z_base + 0.25 * z_sv
                proj, _ = IMA.apply_keep1_projection(tot0[g_rows], cand_sc, frank[g_rows], row_order=g_rows)
                tot_e[g_rows] = proj
            _, rr_ds = J._eval_mrr_fast(d["mol_arr"], d["n_mol"], tot_e, frank, d["is_ans"], lib_arr=md["lib_m"], cutoff=md["cut_m"])
            rr_s[d["gidx"]] = np.nan_to_num(rr_ds, nan=0.0)
        d_env = float((rr_s[masks["enveda_0_4"]] - rr_base[masks["enveda_0_4"]]).mean())
        d_tb = float((rr_s[masks["timsbench"]] - rr_base[masks["timsbench"]]).mean())
        d_pub = float((rr_s[masks["public_np_0_4"]] - rr_base[masks["public_np_0_4"]]).mean())
        d_gnps = float((rr_s[masks["gnps_0_4"]] - rr_base[masks["gnps_0_4"]]).mean())
        d_dev = float((rr_s[masks["dev_0_4"]] - rr_base[masks["dev_0_4"]]).mean())
        w_cnt = int(((rr_s - rr_base) > 1e-12).sum())
        l_cnt = int(((rr_s - rr_base) < -1e-12).sum())
        print(
            f"  {sname:12s} (+0.25z K1) | Env={d_env:+.5f} TIMS={d_tb:+.5f} PubNP={d_pub:+.5f} GNPS={d_gnps:+.5f} dev04={d_dev:+.5f} ({w_cnt}W/{l_cnt}L)",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 5. Arm C Diagnostic: Same-Formula, Same-Tier Unanimous Spectral Agreement vs Rank 1
    # ------------------------------------------------------------------
    print("\n================ 5. ARM C: SAME-FORMULA, SAME-TIER UNANIMOUS SPECTRAL AGREEMENT (!prom, lib_max<0.80, R2..10) ================", flush=True)
    # 6 independent spectral families: glacier_v2, fiora_hyb, flare_v12, w13_comb, anacross, ens4
    # (also check forward-physics subset: glacier_v2, fiora_hyb, flare_v1, flare_v2)
    f12 = 0.5 * _zscore_vec(signals["flare_v1"]) + 0.5 * _zscore_vec(signals["flare_v2"])  # per-mol computed inside loop
    fam_sets = {
        "6fam_all": ("glacier_v2", "fiora_hyb", "flare_v2", "w13_comb", "anacross", "ens4"),
        "5fam_no_ana": ("glacier_v2", "fiora_hyb", "flare_v2", "w13_comb", "ens4"),
        "4fam_fwd_ens": ("glacier_v2", "fiora_hyb", "flare_v2", "ens4"),
        "4fam_fwd_only": ("glacier_v2", "fiora_hyb", "flare_v1", "flare_v2"),
        "3fam_g_fi_fl2": ("glacier_v2", "fiora_hyb", "flare_v2"),
    }
    for fname, fcols in fam_sets.items():
        for tau in (0.0, 0.10, 0.25, 0.50):
            for subset_name in ("all", "sanpier_reg", "neg_or_non_mh", "heavy450"):
                tp, fp, neut = 0, 0, 0
                d_mrr_all = 0.0
                d_mrr_env = 0.0
                d_mrr_tb = 0.0
                for ds in DC.DEV_DATASETS:
                    d = ds_tables[ds]
                    md = d["modes"]["noref"]
                    tot0 = md["tot_0501"]
                    frank = d["frank"]
                    fkey = d["fkey"]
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
                        if subset_name == "sanpier_reg" and not is_sanpier_regime[gi]:
                            continue
                        if subset_name == "neg_or_non_mh" and not (is_neg_only[gi] or has_non_mh[gi]):
                            continue
                        if subset_name == "heavy450" and not is_heavy450[gi]:
                            continue
                        g_rows = short_ds[loc]
                        s_idx = sl_pos[loc]
                        perm = np.lexsort((g_rows, frank[g_rows], -np.nan_to_num(tot0[g_rows], nan=-1e9)))
                        top = perm[: min(10, len(perm))]
                        if len(top) < 2:
                            continue
                        r1_loc = int(top[0])
                        r1_row = int(g_rows[r1_loc])
                        r1_fk = int(fkey[r1_row])
                        r1_ann = bool(sl_ann[s_idx[r1_loc]])

                        # Per-molecule z-scored family signals over shortlist
                        zfams = [_zscore_vec(signals[c][s_idx]) for c in fcols]
                        rawfams = [signals[c][s_idx] for c in fcols]

                        # Find best same-formula same-tier challenger in Ranks 2..10 that unanimously beats Rank 1 by >= tau
                        best_c = None
                        best_min_margin = -1e9
                        for rnk_idx in range(1, len(top)):
                            c_loc = int(top[rnk_idx])
                            c_row = int(g_rows[c_loc])
                            if int(fkey[c_row]) != r1_fk:
                                continue
                            if bool(sl_ann[s_idx[c_loc]]) != r1_ann:
                                continue
                            # Check finite & margin across ALL families in fcols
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
                                if mm > best_min_margin:
                                    best_min_margin = mm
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
                                dm = (1.0 / 2.0) - 1.0  # swap moves old R1 to R2
                            else:
                                neut += 1
                                dm = 0.0
                            d_mrr_all += dm
                            if masks["enveda_0_4"][gi]:
                                d_mrr_env += dm
                            if masks["timsbench"][gi]:
                                d_mrr_tb += dm
                if subset_name in ("all", "sanpier_reg") and (tp + fp + neut) > 0:
                    print(
                        f"  {fname:14s} tau={tau:.2f} {subset_name:12s} | trig={tp+fp+neut:3d} TP={tp:2d} FP={fp:2d} neut={neut:3d} | "
                        f"dEnv={d_mrr_env/masks['enveda_0_4'].sum():+.5f} dTIMS={d_mrr_tb/masks['timsbench'].sum():+.5f} "
                        f"dDev04={d_mrr_all/n_mol:+.5f}",
                        flush=True,
                    )

    print(f"\n[{time.monotonic()-t0:.1f}s] Phase 0 diagnostic complete.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
