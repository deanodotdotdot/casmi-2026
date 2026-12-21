"""Fix 3 Combined Dev Folds 0-4 Ablation:
Part A: Candidate count & Gate-3 check across ALL 3,219 scored dev folds 0-4 molecules for
        candidate formula_rank fixes (hyb5_q50_ppm, hyb5_q70_ppm, w5_p0.12_pure, w5_p0.12_ppm)
        paired with top_high_mw=250 (MW >= 500 Da).
Part B: Live end-to-end formula + formula_rank + formula_to_isomer test on Enveda (168 folds 0-4),
        TIMS Bench (17), and 160 stratified GNPS folds 0-4 molecules (ALL 74 Gate-2 rescued + 86 regular)
        testing ppm=10 vs ppm=15 and timstof_ppm_offset=0 vs 1.45 paired with Fix 3c!
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from clean.adducts import ADDUCTS, norm_adduct
from pipeline.formula import decompose, rules as frules, stage as fstage
from pipeline.formula_rank import score as fscore, spectra as fspectra
from pipeline.formula_to_isomer import lookup as flookup, posterior as fpost, stage as f2i_stage

DEV_DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
EVAL_RUNS = Path("/home/dean/mass-spec/build/evaluation_runs")
AUDIT_PATH = Path("/tmp/mass-spec-gap-audit/dev_unseen_enriched.parquet")
OUT_DIR = ROOT / "pipeline" / "results" / "high_roi_fixes"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _score_worker_b(task):
    mid, specs, fk_arr, cons_corr = task
    tg = fspectra.Targets(fspectra.spectra_of_specs(specs))
    n_f = len(fk_arr)
    out = np.full((n_f, 5), np.nan, dtype=np.float64)  # llr_d, llr_w5, llr_q50, log_i, abs_ppm_corr
    if tg.n_spectra == 0 or n_f == 0:
        return mid, out
    cnts = frules.unpack_keys(fk_arr).astype(np.int64)
    masses = frules.mass_of(cnts)
    abs_ppm = np.abs((masses - cons_corr) / cons_corr * 1e6) if np.isfinite(cons_corr) and cons_corr > 0 else np.zeros(n_f)
    scan5 = fscore.Scan(tg, window=5.0)
    for j in range(n_f):
        m5 = scan5.match(cnts[j])
        if m5 is None:
            continue
        best, n_band, n_win5, ions, _ = m5
        li = float(np.log(max(ions, 1)))
        hit_d, q_d, rel_d = fscore._terms(best, n_band, None, tg, None)
        _, q_5, _ = fscore._terms(best, n_band, n_win5, tg, 5.0)
        q_50 = np.sqrt(q_d * q_5)
        out[j, 0] = fscore._scores(hit_d, q_d, rel_d, li, 0.0, tg, fscore.PI, 0.0)[2]
        out[j, 1] = fscore._scores(hit_d, q_5, rel_d, li, 0.0, tg, fscore.PI, 0.0)[2]
        out[j, 2] = fscore._scores(hit_d, q_50, rel_d, li, 0.0, tg, fscore.PI, 0.0)[2]
        out[j, 3] = li
        out[j, 4] = abs_ppm[j]
    return mid, out


def apply_cut_with_hmw(code, n_idx, llr, mass, base_top=100, hmw_top=250, hmw_thr=500.0):
    ok = np.isfinite(llr)
    # Sort by (code, -llr, fk_order)
    perm = np.lexsort((-np.where(ok, llr, -np.inf), code))
    c_s = code[perm]
    n_s = n_idx[perm]
    l_s = llr[perm]
    m_s = mass[perm]
    p = fpost.posterior(c_s, l_s, n_s, fpost.A)
    sh = fpost.share(p, n_s)
    # Per-molecule top cap based on median mass of molecule's formulas
    n_mol = int(code.max()) + 1 if len(code) else 0
    k = (n_s > 0).astype(np.int64)
    cum = np.cumsum(k)
    first = np.r_[True, c_s[1:] != c_s[:-1]]
    base = np.maximum.accumulate(np.where(first, cum - k, 0))
    before = cum - k - base
    rank = before + k
    mol_mass = np.zeros(n_mol, dtype=np.float64)
    mol_mass[c_s[first]] = m_s[first]
    top_cap = np.where(mol_mass >= hmw_thr, hmw_top, base_top)
    visited = before < top_cap[c_s]
    taken = visited & (k == 1)
    fail = (taken & (sh < fpost.MIN_SHARE) & (rank > 1)).astype(np.int64)
    cf = np.cumsum(fail)
    bf = np.maximum.accumulate(np.where(first, cf - fail, 0))
    stopped = (cf - bf) > 0
    taken = taken & ~stopped
    # Map back to original order
    taken_orig = np.zeros(len(code), dtype=bool)
    taken_orig[perm] = taken
    rank_orig = np.zeros(len(code), dtype=np.int64)
    rank_orig[perm] = rank
    return taken_orig, rank_orig


def main() -> None:
    t0 = time.time()
    audit = pq.read_table(AUDIT_PATH).to_pandas()
    assert not any("casmi" in str(d).lower() for d in audit["dataset"].unique())
    idx = flookup.Index()
    idx_keys = np.load(idx.path / "formula_keys.npy", allow_pickle=False)
    lim = decompose.limits_for(fstage.ELEMENT_SET)

    # =================================================================================
    # PART A: Candidate counts & Gate-3 on ALL 3,219 scored dev folds 0-4 molecules
    # =================================================================================
    log("=== PART A: Candidate counts & Gate-3 for Fix 3a + Fix 3c on all dev folds 0-4 ===")
    tasks_a = []
    meta_rows_a = []
    for ds in DEV_DATASETS:
        sub = audit[(audit["dataset"] == ds) & (audit["fold"] != "external_check") & audit["g3_in_scored"]].copy()
        mids = sorted(sub["molecule_id"].tolist())
        fr_p = EVAL_RUNS / ds / "up_to_3_spectra" / "formula_rank" / "scores.parquet"
        sp_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        sc_df = pq.read_table(fr_p, columns=["molecule_id", "formula_key", "llr"], filters=[("molecule_id", "in", mids)]).to_pandas()
        sc_df = sc_df[sc_df["llr"].notna()].reset_index(drop=True)
        specs = f2i_stage.scoring.read_spectra(sp_p, mids)
        sp_df = pq.read_table(sp_p, columns=["molecule_id", "adduct", "precursor_mz", "instrument_type"], filters=[("molecule_id", "in", mids)]).to_pandas()
        cons_corr = {}
        for mid, g in sp_df.groupby("molecule_id", sort=False):
            nms = []
            for a, p_mz, ins in zip(g["adduct"].tolist(), g["precursor_mz"].to_numpy(float), g["instrument_type"].tolist()):
                na = norm_adduct(a)
                if na in ADDUCTS and np.isfinite(p_mz) and p_mz > 0:
                    is_ts = "timstof" in str(ins or "").lower()
                    mz_c = p_mz / (1.0 + 1.45e-6) if is_ts else p_mz
                    nms.append(fstage.neutral_mass(mz_c, na))
            if nms:
                cons_corr[mid] = float(np.median(nms))
        fk = sc_df["formula_key"].to_numpy(np.uint64)
        cnts = frules.unpack_keys(fk)
        sc_df["dataset"] = ds
        sc_df["mass"] = frules.mass_of(cnts)
        spans = idx.spans(fk)
        sc_df["n_idx"] = spans[:, 1] - spans[:, 0]
        true_fk_map = dict(zip(sub["molecule_id"], sub["true_fk"].astype(np.uint64)))
        sc_df["is_ans"] = fk == sc_df["molecule_id"].map(true_fk_map).to_numpy(np.uint64)
        for mid, g in sc_df.groupby("molecule_id", sort=False):
            tasks_a.append((mid, specs[mid], g["formula_key"].to_numpy(np.uint64), cons_corr.get(mid, np.nan)))
        meta_rows_a.append(sc_df)

    res_a = {}
    with mp.get_context("spawn").Pool(24) as pool:
        for mid, arr in pool.imap_unordered(_score_worker_b, tasks_a, chunksize=8):
            res_a[mid] = arr

    df_a = pd.concat(meta_rows_a, ignore_index=True)
    n_tot = len(df_a)
    llr_d = np.full(n_tot, np.nan)
    llr_w5 = np.full(n_tot, np.nan)
    llr_q50 = np.full(n_tot, np.nan)
    log_i = np.full(n_tot, np.nan)
    abs_ppm = np.full(n_tot, np.nan)
    for mid, g in df_a.groupby("molecule_id", sort=False):
        arr = res_a[mid]
        ix = g.index.to_numpy(np.int64)
        llr_d[ix], llr_w5[ix], llr_q50[ix], log_i[ix], abs_ppm[ix] = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4]

    _, mcodes = np.unique((df_a["dataset"] + "|" + df_a["molecule_id"]).to_numpy(object), return_inverse=True)
    n_idx_a = df_a["n_idx"].to_numpy(np.int64)
    mass_a = df_a["mass"].to_numpy(np.float64)
    is_ans_a = df_a["is_ans"].to_numpy(bool)
    is_np_row = (df_a["dataset"].values != "gnps_timstof_stress")
    is_env_row = (df_a["dataset"].values == "enveda_natural_products")

    def ppm_pen(free, slope, cap):
        ex = np.maximum(0.0, abs_ppm - free)
        return np.minimum(cap, slope * ex * ex)

    part_a_specs = [
        ("B0_Dalton_top100", llr_d, 100),
        ("B0_Dalton_hmw250", llr_d, 250),
        ("hyb5_q50_pure_hmw250", llr_q50, 250),
        ("hyb5_q50_ppm_f3_s03_c05_hmw250", llr_q50 - ppm_pen(3.0, 0.03, 0.50), 250),
        ("hyb5_q50_ppm_f3_s03_c06_hmw250", llr_q50 - ppm_pen(3.0, 0.03, 0.60), 250),
        ("w5_p0.12_pure_hmw250", llr_w5 - 0.12 * log_i, 250),
        ("w5_p0.12_ppm_f3_s03_c06_hmw250", llr_w5 - 0.12 * log_i - ppm_pen(3.0, 0.03, 0.60), 250),
        ("w5_p0.14_ppm_f3_s03_c06_hmw250", llr_w5 - 0.14 * log_i - ppm_pen(3.0, 0.03, 0.60), 250),
        ("w5_p0.12_ppm_f3_s03_c05_hmw250", llr_w5 - 0.12 * log_i - ppm_pen(3.0, 0.03, 0.50), 250),
    ]
    part_a_res = []
    b0_np_cands = None
    b0_all_cands = None
    print(f"{'Variant':32s} | {'NP_g3':7s} {'Env_g3':7s} {'GN_g3':7s} | {'NP_taken':8s} {'NP_cands':10s} {'NP_x':5s} | {'All_cands':10s} {'All_x':5s}")
    for name, sc, hmw in part_a_specs:
        tk, _ = apply_cut_with_hmw(mcodes, n_idx_a, sc, mass_a, 100, hmw, 500.0)
        np_g3 = float((tk & is_ans_a & is_np_row).sum() / (is_ans_a & is_np_row).sum())
        env_g3 = float((tk & is_ans_a & is_env_row).sum() / (is_ans_a & is_env_row).sum())
        gn_g3 = float((tk & is_ans_a & (~is_np_row)).sum() / (is_ans_a & (~is_np_row)).sum())
        np_c = int(n_idx_a[tk & is_np_row].sum())
        all_c = int(n_idx_a[tk].sum())
        np_tk = int((tk & is_np_row).sum())
        if b0_np_cands is None:
            b0_np_cands, b0_all_cands = np_c, all_c
        print(f"{name:32s} | {np_g3*100:6.2f}% {env_g3*100:6.2f}% {gn_g3*100:6.2f}% | {np_tk:8d} {np_c:10,d} {np_c/b0_np_cands:5.2f} | {all_c:10,d} {all_c/b0_all_cands:5.2f}")
        part_a_res.append({
            "name": name, "np_g3": round(np_g3, 5), "env_g3": round(env_g3, 5), "gn_g3": round(gn_g3, 5),
            "np_taken": np_tk, "np_cands": np_c, "np_cand_mult": round(np_c / b0_np_cands, 3),
            "all_cands": all_c, "all_cand_mult": round(all_c / b0_all_cands, 3),
        })

    # =================================================================================
    # PART B: Live end-to-end ppm=10 vs ppm=15 + timstof_ppm_offset=1.45 WITH Fix 3c!
    # =================================================================================
    log("\n=== PART B: Live formula + formula_rank + formula_to_isomer for ppm=10 vs 15 & offset=0 vs 1.45 ===")
    # Pick ALL 168 Enveda folds 0-4 + ALL 17 TIMS Bench + ALL GNPS Gate-2 misses (119) + 100 regular GNPS folds 0-4!
    env_sub = audit[(audit["dataset"] == "enveda_natural_products") & (audit["fold"] != "external_check")].copy()
    tb_sub = audit[(audit["dataset"] == "timsbench_plant_standards") & (audit["fold"] != "external_check")].copy()
    gn_f04 = audit[(audit["dataset"] == "gnps_timstof_stress") & (audit["fold"] != "external_check") & audit["g1_in_index"]].copy()
    gn_g2_miss = gn_f04[~gn_f04["g2_in_enum"]].copy()
    gn_g2_hit = gn_f04[gn_f04["g2_in_enum"]].sort_values("molecule_id").head(100).copy()
    part_b_groups = [
        ("Enveda_04", "enveda_natural_products", env_sub),
        ("TB_04", "timsbench_plant_standards", tb_sub),
        ("GNPS_g2miss", "gnps_timstof_stress", gn_g2_miss),
        ("GNPS_reg100", "gnps_timstof_stress", gn_g2_hit),
    ]

    part_b_configs = [
        ("B0_ppm10_off0_Dalton", 10.0, 0.0, "dalton"),
        ("ppm10_off1.45_Dalton", 10.0, 1.45, "dalton"),
        ("ppm10_off1.45_hyb5_q50_ppm", 10.0, 1.45, "hyb5_q50_ppm"),
        ("ppm10_off1.45_w5_p0.12_ppm", 10.0, 1.45, "w5_p0.12_ppm"),
        ("ppm15_off1.45_Dalton", 15.0, 1.45, "dalton"),
        ("ppm15_off1.45_hyb5_q50_ppm", 15.0, 1.45, "hyb5_q50_ppm"),
        ("ppm15_off1.45_w5_p0.12_ppm", 15.0, 1.45, "w5_p0.12_ppm"),
    ]

    # Pre-enumerate formulas for each (ppm, offset) on each group (only 3 distinct (ppm, off) pairs!)
    enum_cache = {}
    for gname, ds, gdf in part_b_groups:
        mids = sorted(gdf["molecule_id"].tolist())
        sp_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        sp_df = pq.read_table(sp_p, columns=["molecule_id", "adduct", "precursor_mz", "instrument_type"], filters=[("molecule_id", "in", mids)]).to_pandas()
        specs = f2i_stage.scoring.read_spectra(sp_p, mids)
        true_fk_map = dict(zip(gdf["molecule_id"], gdf["true_fk"].astype(np.uint64)))
        for ppm_v, off_v in ((10.0, 0.0), (10.0, 1.45), (15.0, 1.45)):
            t_e = time.time()
            tasks = []
            mol_fks = {}
            mol_cons = {}
            for mid, g in sp_df.groupby("molecule_id", sort=False):
                raw_mzs = []
                pairs = []
                for a, p_mz, ins in zip(g["adduct"].tolist(), g["precursor_mz"].to_numpy(float), g["instrument_type"].tolist()):
                    na = norm_adduct(a)
                    if na in ADDUCTS and np.isfinite(p_mz) and p_mz > 0:
                        raw_mzs.append(float(p_mz))
                        is_ts = "timstof" in str(ins or "").lower()
                        mz_c = float(p_mz) / (1.0 + off_v * 1e-6) if (is_ts and off_v != 0.0) else float(p_mz)
                        if fstage.in_range(mz_c, na, ppm_v, True):
                            pairs.append((na, mz_c))
                # Compute decimals on RAW mzs!
                dec = fstage.molecule_decimals(raw_mzs) if raw_mzs else None
                w = fstage.windows_of(pairs, ppm_v, True, dec)
                cnts, _ = fstage.enumerate_windows(list(zip(w.starts, w.ends)), lim)
                fks = frules.pack_keys(cnts) if len(cnts) else np.zeros(0, np.uint64)
                if len(fks):
                    fks = fks[f2i_stage.scoring.member(idx_keys, fks)]
                mol_fks[mid] = fks
                mol_cons[mid] = w.consensus
                if len(fks):
                    tasks.append((mid, specs[mid], fks, w.consensus))
            res = {}
            with mp.get_context("spawn").Pool(24) as pool:
                for mid, arr in pool.imap_unordered(_score_worker_b, tasks, chunksize=4):
                    res[mid] = arr
            enum_cache[(gname, ppm_v, off_v)] = (mids, mol_fks, res, true_fk_map)
            log(f"  Enumerated+scored {gname} (ppm={ppm_v}, off={off_v}): {sum(len(v) for v in mol_fks.values()):,} known formulas in {time.time()-t_e:.1f}s")

    part_b_res = {}
    for cname, ppm_v, off_v, fmode in part_b_configs:
        part_b_res[cname] = {}
        line = [f"{cname:28s}"]
        for gname, _, gdf in part_b_groups:
            mids, mol_fks, res, true_fk_map = enum_cache[(gname, ppm_v, off_v)]
            g2_hit = g3_hit = t1_hit = 0
            tot_cands = 0
            for mid in mids:
                fks = mol_fks[mid]
                tfk = true_fk_map[mid]
                if len(fks) == 0:
                    continue
                if np.any(fks == tfk):
                    g2_hit += 1
                arr = res[mid]
                llr_d_m, llr_w5_m, llr_q50_m, li_m, ap_m = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4]
                if fmode == "dalton":
                    sc_m = llr_d_m
                elif fmode == "hyb5_q50_ppm":
                    ex = np.maximum(0.0, ap_m - 3.0)
                    sc_m = llr_q50_m - np.minimum(0.50, 0.03 * ex * ex)
                elif fmode == "w5_p0.12_ppm":
                    ex = np.maximum(0.0, ap_m - 3.0)
                    sc_m = llr_w5_m - 0.12 * li_m - np.minimum(0.60, 0.03 * ex * ex)
                else:
                    raise ValueError(fmode)
                ok = np.isfinite(sc_m)
                if not ok.any():
                    continue
                fks_ok = fks[ok]
                sc_ok = sc_m[ok]
                spans = idx.spans(fks_ok)
                n_ok = spans[:, 1] - spans[:, 0]
                m_ok = frules.mass_of(frules.unpack_keys(fks_ok))
                tk, rk = apply_cut_with_hmw(np.zeros(len(fks_ok), np.int64), n_ok, sc_ok, m_ok, 100, 250, 500.0)
                tot_cands += int(n_ok[tk].sum())
                ans_pos = np.flatnonzero(fks_ok == tfk)
                if len(ans_pos):
                    ai = int(ans_pos[0])
                    if tk[ai]:
                        g3_hit += 1
                    if rk[ai] == 1:
                        t1_hit += 1
            n_m = len(mids)
            part_b_res[cname][gname] = {
                "n": n_m, "g2": g2_hit, "g3": g3_hit, "t1": t1_hit,
                "g3_pct": round(100.0 * g3_hit / n_m, 2), "t1_pct": round(100.0 * t1_hit / n_m, 2),
                "cands": tot_cands,
            }
            line.append(f"{gname}:t1={t1_hit:3d}/{n_m} g3={g3_hit:3d}/{n_m} c={tot_cands/1e3:6.1f}k")
        print(" | ".join(line))

    out_p = OUT_DIR / "fix3_combined_dev.json"
    out_p.write_text(json.dumps({
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "part_a_cands_g3": part_a_res,
        "part_b_ppm_combined": part_b_res,
    }, indent=1) + "\n")
    log(f"Saved {out_p} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
