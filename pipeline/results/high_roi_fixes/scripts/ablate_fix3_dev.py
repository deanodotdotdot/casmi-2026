"""Fix 3 Dev Folds 0-4 Diagnostics & Ablation:
  3a. High-MW formula cap (top_high_mw for MW >= 500 Da) on formula_to_isomer.
  3b. timsTOF precursor calibration (--timstof-ppm-offset) + ppm window (--ppm).
  3c. Deep root-cause diagnosis & ablation of P/S/Hal formula_rank collapse!

Strictly CPU-only, strictly dev folds 0-4 unseen (ZERO CASMI access).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from clean.adducts import ADDUCTS, norm_adduct
from pipeline.formula import rules as frules, stage as fstage
from pipeline.formula_rank import score as fscore, spectra as fspectra
from pipeline.formula_to_isomer import lookup as flookup, posterior as fpost, stage as f2i_stage

DEV_DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
NP_DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
)
EVAL_RUNS = Path("/home/dean/mass-spec/build/evaluation_runs")
AUDIT_PATH = Path("/tmp/mass-spec-gap-audit/dev_unseen_enriched.parquet")
OUT_DIR = ROOT / "pipeline" / "results" / "high_roi_fixes"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_fix3a_high_mw(audit: pd.DataFrame, idx: flookup.Index) -> dict:
    log("=== FIX 3a: High-MW Formula Cap Ablation (top_high_mw on formula_to_isomer) ===")
    audit04 = audit[audit["fold"].astype(str) != "external_check"].copy()
    configs = [
        ("B0_top100", 100, 500.0, 100),
        ("top_hmw_150_ge500", 100, 500.0, 150),
        ("top_hmw_200_ge500", 100, 500.0, 200),
        ("top_hmw_250_ge500", 100, 500.0, 250),
        ("top_hmw_300_ge500", 100, 500.0, 300),
        ("top_hmw_250_ge450", 100, 450.0, 250),
    ]
    rows_all = []
    for ds in DEV_DATASETS:
        sub = audit[audit["dataset"] == ds].copy()
        mids = sorted(sub["molecule_id"].tolist())
        fr_p = EVAL_RUNS / ds / "up_to_3_spectra" / "formula_rank" / "scores.parquet"
        sc_df = pq.read_table(fr_p, columns=["molecule_id", "formula_key", "llr"], filters=[("molecule_id", "in", mids)]).to_pandas()
        sc_df = sc_df[sc_df["llr"].notna()].reset_index(drop=True)
        fk = sc_df["formula_key"].to_numpy(np.uint64)
        llr = sc_df["llr"].to_numpy(np.float64)
        spans = idx.spans(fk)
        n_ent = spans[:, 1] - spans[:, 0]
        names, code = np.unique(sc_df["molecule_id"].to_numpy(object), return_inverse=True)
        code = code.ravel()
        pos_map = {m: i for i, m in enumerate(names.tolist())}
        # Per-molecule approximate neutral mass from first scored formula
        first_idx = np.flatnonzero(np.r_[True, code[1:] != code[:-1]])
        mol_mass = frules.mass_of(frules.unpack_keys(fk[first_idx]))  # aligned to names
        p = fpost.posterior(code, llr, n_ent, fpost.A)
        sh = fpost.share(p, n_ent)

        # Precompute rank among known formulas once
        _, _, rank_all = f2i_stage.walk(code, n_ent > 0, top=10**9)
        fail_sh = ((n_ent > 0) & (sh < fpost.MIN_SHARE) & (rank_all > 1)).astype(np.int64)
        cum_f = np.cumsum(fail_sh)
        first_r = np.r_[True, code[1:] != code[:-1]]
        base_f = np.maximum.accumulate(np.where(first_r, cum_f - fail_sh, 0))
        stopped_sh = (cum_f - base_f) > 0
        # Taken under share cut with top_per_mol[code]
        true_fk_map = dict(zip(sub["molecule_id"], sub["true_fk"].astype(np.int64)))

        cfg_data = {}
        for cname, base_top, thr_mw, hmw_top in configs:
            mol_top = np.where(mol_mass >= thr_mw, hmw_top, base_top)
            taken = (n_ent > 0) & (rank_all <= mol_top[code]) & (~stopped_sh)
            n_cand_m = np.bincount(code, weights=np.where(taken, n_ent, 0), minlength=len(names))
            n_tak_m = np.bincount(code, weights=taken, minlength=len(names))
            taken_set = set(zip(sc_df["molecule_id"].to_numpy(object)[taken], fk[taken].tolist()))
            cfg_data[cname] = (n_cand_m, n_tak_m, taken_set)

        for r in sub.itertuples(index=False):
            i = pos_map.get(r.molecule_id)
            rec = {
                "dataset": ds,
                "molecule_id": r.molecule_id,
                "fold": str(r.fold),
                "exact_mass": float(r.exact_mass),
                "ge500": float(r.exact_mass) >= 500.0,
                "g2_in_enum": bool(r.g2_in_enum),
                "g3_b0_audit": bool(r.g3_in_cands),
            }
            for cname, _, _, _ in configs:
                n_cand_m, n_tak_m, taken_set = cfg_data[cname]
                rec[f"hit_{cname}"] = bool((r.molecule_id, int(r.true_fk)) in taken_set) if r.g1_in_index else False
                rec[f"ncand_{cname}"] = int(n_cand_m[i]) if i is not None else 0
                rec[f"ntak_{cname}"] = int(n_tak_m[i]) if i is not None else 0
            rows_all.append(rec)

    df = pd.DataFrame(rows_all)
    df04 = df[df["fold"] != "external_check"]
    print(f"{'Config':22s} | {'PubNP_G3':>8s} {'PubNP>=500':>10s} {'NP04_G3':>8s} {'NP>=500':>8s} {'Dev04_G3':>8s} | {'NP_totCand':>11s} {'NP_med':>7s} {'NP_p90':>7s} {'GE500_med':>9s}")
    summary = []
    for cname, base_top, thr_mw, hmw_top in configs:
        hc = f"hit_{cname}"
        nc = f"ncand_{cname}"
        pnp = df04[df04["dataset"] == "public_natural_products"]
        pnp5 = pnp[pnp["ge500"]]
        np04 = df04[df04["dataset"].isin(NP_DATASETS)]
        np5 = np04[np04["ge500"]]
        print(
            f"{cname:22s} | {100*pnp[hc].mean():7.2f}% {100*pnp5[hc].mean():9.2f}% {100*np04[hc].mean():7.2f}% "
            f"{100*np5[hc].mean():7.2f}% {100*df04[hc].mean():7.2f}% | "
            f"{int(np04[nc].sum()):11,d} {np04[nc].median():7.0f} {np.percentile(np04[nc], 90):7.0f} {np5[nc].median():9.0f}"
        )
        summary.append({
            "config": cname, "base_top": base_top, "thr_mw": thr_mw, "hmw_top": hmw_top,
            "pubnp04_g3": round(float(pnp[hc].mean()), 5),
            "pubnp04_ge500_g3": round(float(pnp5[hc].mean()), 5),
            "np04_g3": round(float(np04[hc].mean()), 5),
            "np04_ge500_g3": round(float(np5[hc].mean()), 5),
            "dev04_g3": round(float(df04[hc].mean()), 5),
            "np04_rescued": int((np04[hc] & ~np04["hit_B0_top100"]).sum()),
            "dev04_rescued": int((df04[hc] & ~df04["hit_B0_top100"]).sum()),
            "np_all_rescued": int((df[df["dataset"].isin(NP_DATASETS)][hc] & ~df[df["dataset"].isin(NP_DATASETS)]["hit_B0_top100"]).sum()),
            "dev_all_rescued": int((df[hc] & ~df["hit_B0_top100"]).sum()),
            "np04_total_cands": int(np04[nc].sum()),
            "np04_cand_mult": round(float(np04[nc].sum() / max(np04["ncand_B0_top100"].sum(), 1)), 4),
        })
    return {"configs": summary}


def run_fix3b_ppm(audit: pd.DataFrame) -> dict:
    log("\n=== FIX 3b: timsTOF Precursor Calibration Sign & Window Ablation ===")
    # Check exact sign and Gate-2 recall across datasets!
    spec_by_ds = {}
    for ds in DEV_DATASETS:
        sp_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        sp = pq.read_table(sp_p, columns=["molecule_id", "adduct", "precursor_mz", "instrument_type"]).to_pandas()
        want = set(audit.loc[audit["dataset"] == ds, "molecule_id"].tolist())
        sp = sp[sp["molecule_id"].isin(want)].copy()
        spec_by_ds[ds] = {m: g for m, g in sp.groupby("molecule_id", sort=False)}

    # 1. Verify exact sign of corrected_mz = mz / (1.0 + offset * 1e-6) on timsTOF spectra
    print("Signed ppm error median (measured - true) / true * 1e6 after applying timsTOF offset:")
    sign_check = {}
    for off in (0.0, 1.0, 1.35, 1.45, 1.50):
        sign_check[str(off)] = {}
        line = f"  offset={off:+.2f} ppm:"
        for ds in DEV_DATASETS:
            sub = audit[(audit["dataset"] == ds) & (audit["fold"].astype(str) != "external_check") & audit["g1_in_index"]]
            errs = []
            for r in sub.itertuples(index=False):
                g = spec_by_ds[ds].get(r.molecule_id)
                if g is None:
                    continue
                tm = float(r.exact_mass)
                for sr in g.itertuples(index=False):
                    ad = norm_adduct(sr.adduct)
                    if ad not in ADDUCTS or not np.isfinite(sr.precursor_mz):
                        continue
                    is_ts = "timstof" in str(sr.instrument_type or "").lower()
                    mz = float(sr.precursor_mz)
                    if is_ts and off != 0.0:
                        mz = mz / (1.0 + off * 1e-6)
                    nm = fstage.neutral_mass(mz, ad)
                    errs.append((nm - tm) / tm * 1e6)
            med = float(np.median(errs))
            med_abs = float(np.median(np.abs(errs)))
            sign_check[str(off)][ds] = {"median_signed_ppm": round(med, 3), "median_abs_ppm": round(med_abs, 3)}
            line += f"  {ds[:6]}={med:+.2f}(|{med_abs:.2f}|)"
        print(line)

    # 2. Gate-2 recall sweep over (ppm, timstof_offset)
    print("\nGate-2 Enumeration Recall (strict folds 0-4, among Gate-1 indexed molecules):")
    g2_rows = []
    for ppm_w in (10.0, 12.0, 15.0, 20.0):
        for off in (0.0, 1.45, 1.50):
            row = {"ppm": ppm_w, "timstof_offset": off}
            for ds in DEV_DATASETS:
                sub = audit[(audit["dataset"] == ds) & (audit["fold"].astype(str) != "external_check") & audit["g1_in_index"]]
                hits = 0
                est_rows_sum = 0.0
                for r in sub.itertuples(index=False):
                    g = spec_by_ds[ds].get(r.molecule_id)
                    if g is None:
                        continue
                    cnts = frules.unpack_keys(np.array([int(r.true_fk)], np.uint64))[0]
                    fk_mass = float(frules.mass_of(cnts[None, :])[0])
                    raw_pairs = []
                    corr_pairs = []
                    for sr in g.itertuples(index=False):
                        ad = norm_adduct(sr.adduct)
                        if ad not in ADDUCTS or not np.isfinite(sr.precursor_mz):
                            continue
                        mz_raw = float(sr.precursor_mz)
                        is_ts = "timstof" in str(sr.instrument_type or "").lower()
                        mz_c = mz_raw / (1.0 + off * 1e-6) if (is_ts and off != 0.0) else mz_raw
                        raw_pairs.append((ad, mz_raw))
                        corr_pairs.append((ad, mz_c))
                    if not raw_pairs:
                        continue
                    # Preserve original molecule_decimals from raw_pairs!
                    k_dec = fstage.molecule_decimals([mz for _, mz in raw_pairs])
                    w = fstage.windows_of(corr_pairs, ppm=ppm_w, precision=True, decimals=k_dec)
                    if any(float(lo) <= fk_mass < float(hi) for lo, hi in zip(w.starts, w.ends)):
                        hits += 1
                    est_rows_sum += fstage.estimate_rows(w.starts, w.ends)
                row[f"{ds}_g2"] = round(hits / max(len(sub), 1), 5)
                row[f"{ds}_hits"] = int(hits)
                row[f"{ds}_n"] = int(len(sub))
                row[f"{ds}_est_rows"] = round(est_rows_sum, 1)
            g2_rows.append(row)
            print(
                f"  ppm={ppm_w:4.1f}, off={off:+.2f} | "
                f"Env={row['enveda_natural_products_hits']}/{row['enveda_natural_products_n']} "
                f"TB={row['timsbench_plant_standards_hits']}/{row['timsbench_plant_standards_n']} "
                f"PubNP={row['public_natural_products_hits']}/{row['public_natural_products_n']} ({100*row['public_natural_products_g2']:.2f}%) "
                f"GNPS={row['gnps_timstof_stress_hits']}/{row['gnps_timstof_stress_n']} ({100*row['gnps_timstof_stress_g2']:.2f}%) | "
                f"est_rows_Env={row['enveda_natural_products_est_rows']/1e6:.2f}M"
            )
    return {"sign_check": sign_check, "gate2_sweep": g2_rows}


def run_fix3c_formula_rank_diagnosis(audit: pd.DataFrame, idx: flookup.Index) -> dict:
    log("\n=== FIX 3c: Deep Formula Rank P/S/Hal Diagnosis & Candidate Fixes (Dev Folds 0-4) ===")
    audit04 = audit[(audit["fold"].astype(str) != "external_check") & audit["g3_in_scored"]].copy()

    # Load ALL scored formulas for unseen dev folds 0-4 across the 4 datasets, plus MS1 consensus ppm (with +1.5 timsTOF correction)
    # AND test window=5 vs Dalton on a stratified sample (including ALL P, ALL S, ALL Hal, ALL Enveda, and 300 CHO/CHNO)!
    all_fr_rows = []
    for ds in DEV_DATASETS:
        sub = audit04[audit04["dataset"] == ds].copy()
        mids = sub["molecule_id"].tolist()
        fr_p = EVAL_RUNS / ds / "up_to_3_spectra" / "formula_rank" / "scores.parquet"
        sp_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        sc_df = pq.read_table(fr_p, filters=[("molecule_id", "in", mids)]).to_pandas()
        sc_df = sc_df[sc_df["llr"].notna()].copy()
        sp_df = pq.read_table(sp_p, columns=["molecule_id", "adduct", "precursor_mz", "instrument_type"], filters=[("molecule_id", "in", mids)]).to_pandas()

        cons_corr_map = {}
        is_ts_map = {}
        for mid, g in sp_df.groupby("molecule_id", sort=False):
            nms = []
            ts_any = False
            for a, p_mz, ins in zip(g["adduct"].tolist(), g["precursor_mz"].to_numpy(float), g["instrument_type"].tolist()):
                na = norm_adduct(a)
                if na in ADDUCTS and np.isfinite(p_mz) and p_mz > 0:
                    is_ts = "timstof" in str(ins or "").lower()
                    ts_any = ts_any or is_ts
                    mz_c = p_mz / (1.0 + 1.5e-6) if is_ts else p_mz
                    nms.append(fstage.neutral_mass(mz_c, na))
            if nms:
                cons_corr_map[mid] = float(np.median(nms))
                is_ts_map[mid] = ts_any

        fk = sc_df["formula_key"].to_numpy(np.uint64)
        cnts = frules.unpack_keys(fk)
        masses = frules.mass_of(cnts)
        spans = idx.spans(fk)
        n_idx = spans[:, 1] - spans[:, 0]
        sc_df["dataset"] = ds
        sc_df["mass"] = masses
        sc_df["n_idx"] = n_idx
        sc_df["cons_corr"] = sc_df["molecule_id"].map(cons_corr_map)
        sc_df["ppm_corr"] = (sc_df["mass"] - sc_df["cons_corr"]) / sc_df["cons_corr"] * 1e6
        # Element features of candidate formula
        # ELEMENTS = ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I")
        sc_df["n_N"] = cnts[:, 2]
        sc_df["n_O"] = cnts[:, 3]
        sc_df["n_P"] = cnts[:, 4]
        sc_df["n_S"] = cnts[:, 5]
        sc_df["n_F"] = cnts[:, 6]
        sc_df["n_Cl"] = cnts[:, 7]
        sc_df["n_Br"] = cnts[:, 8]
        sc_df["n_I"] = cnts[:, 9]
        sc_df["n_het_types"] = (cnts[:, 2:] > 0).sum(axis=1)
        sc_df["n_rare_types"] = (cnts[:, 4:] > 0).sum(axis=1)
        # Combinatorial hetero factor from rare elements (P, S, F, Cl, Br, I): prod(1 + count_rare)
        rare_mult = np.ones(len(cnts), dtype=np.float64)
        for j in range(4, 10):
            rare_mult *= (1.0 + cnts[:, j])
        sc_df["log_rare_mult"] = np.log(rare_mult)
        # All hetero product: prod(1 + count_het)
        het_mult = np.ones(len(cnts), dtype=np.float64)
        for j in range(2, 10):
            het_mult *= (1.0 + cnts[:, j])
        sc_df["log_het_mult"] = np.log(het_mult)

        true_fk_map = dict(zip(sub["molecule_id"], sub["true_fk"].astype(np.uint64)))
        sc_df["is_ans"] = sc_df["formula_key"].to_numpy(np.uint64) == sc_df["molecule_id"].map(true_fk_map).to_numpy(np.uint64)
        all_fr_rows.append(sc_df)

    fr_all = pd.concat(all_fr_rows, ignore_index=True)
    log(f"Loaded {len(fr_all):,} scored formulas across {fr_all['molecule_id'].nunique():,} dev folds 0-4 molecules")

    # Map molecule metadata
    mol_meta = audit04.set_index("molecule_id")[["dataset", "elem_class", "exact_mass", "g3_in_cands"]].copy()

    def eval_formula_scorer(name: str, score_vec: np.ndarray, top_hmw: int = 100) -> dict:
        tmp = fr_all[["molecule_id", "formula_key", "n_idx", "is_ans", "mass"]].copy()
        tmp["sc"] = score_vec
        # Sort by molecule_id asc, sc desc, formula_key asc
        tmp = tmp.sort_values(["molecule_id", "sc", "formula_key"], ascending=[True, False, True], kind="mergesort")
        tmp["rk"] = tmp.groupby("molecule_id", sort=False).cumcount() + 1
        # Posterior cut-by-share
        names, code = np.unique(tmp["molecule_id"].to_numpy(object), return_inverse=True)
        code = code.ravel()
        n_ent = tmp["n_idx"].to_numpy(np.int64)
        sc_s = tmp["sc"].to_numpy(np.float64)
        p = fpost.posterior(code, sc_s, n_ent, fpost.A)
        sh = fpost.share(p, n_ent)
        first_idx = np.flatnonzero(np.r_[True, code[1:] != code[:-1]])
        mol_mass = tmp["mass"].to_numpy(np.float64)[first_idx]
        mol_top = np.where(mol_mass >= 500.0, top_hmw, 100)
        _, _, rk_k = f2i_stage.walk(code, n_ent > 0, top=10**9)
        fail_sh = ((n_ent > 0) & (sh < fpost.MIN_SHARE) & (rk_k > 1)).astype(np.int64)
        cum_f = np.cumsum(fail_sh)
        first_r = np.r_[True, code[1:] != code[:-1]]
        base_f = np.maximum.accumulate(np.where(first_r, cum_f - fail_sh, 0))
        taken = (n_ent > 0) & (rk_k <= mol_top[code]) & ((cum_f - base_f) == 0)
        tmp["taken"] = taken

        ans_rows = tmp[tmp["is_ans"]].set_index("molecule_id").join(mol_meta, how="inner")
        # Total candidates per dataset
        ncand_by_mol = pd.Series(np.bincount(code, weights=np.where(taken, n_ent, 0), minlength=len(names)), index=names)
        np_mids = mol_meta.index[mol_meta["dataset"].isin(NP_DATASETS)]
        out = {"name": name, "np_cands": int(ncand_by_mol.reindex(np_mids).fillna(0).sum())}
        for sl_name, mask in [
            ("Env", ans_rows["dataset"] == "enveda_natural_products"),
            ("PubNP", ans_rows["dataset"] == "public_natural_products"),
            ("NP", ans_rows["dataset"].isin(NP_DATASETS)),
            ("GNPS", ans_rows["dataset"] == "gnps_timstof_stress"),
            ("Dev", pd.Series(True, index=ans_rows.index)),
            ("CHO", ans_rows["elem_class"] == "CHO_only"),
            ("CHNO", ans_rows["elem_class"] == "CHNO_only"),
            ("P", ans_rows["elem_class"] == "P_containing"),
            ("S", ans_rows["elem_class"] == "S_containing"),
            ("Hal", ans_rows["elem_class"] == "Halogenated"),
            ("GE500", ans_rows["exact_mass"] >= 500.0),
        ]:
            s = ans_rows[mask]
            out[f"{sl_name}_t1"] = round(100.0 * float((s["rk"] == 1).mean()), 1) if len(s) else 0.0
            out[f"{sl_name}_t5"] = round(100.0 * float((s["rk"] <= 5).mean()), 1) if len(s) else 0.0
            out[f"{sl_name}_t10"] = round(100.0 * float((s["rk"] <= 10).mean()), 1) if len(s) else 0.0
            out[f"{sl_name}_g3"] = round(100.0 * float(s["taken"].mean()), 2) if len(s) else 0.0
        return out

    # Test 1: Pure rescoring of existing Dalton llr with:
    # (a) baseline llr
    # (b) flat-top MS1 ppm penalty (FREE=2.5 or 3.0 ppm so theoretical 0.05 ppm Public NP gets ZERO unfair boost over measured 1.5 ppm!)
    # (c) heteroatom Dalton-density debiasing: remember Dalton density over-taxes rare-element formulas by ~log(1+n_rare)
    #     ONLY on explained peaks (or weighted by explained)! Wait: if we add +alpha * explained * log_rare_mult?
    #     Wait: if you add +alpha * log_rare_mult to ALL rare-element formulas, crazy false F8BrCl formulas get boosted too!
    #     What if you check BOTH:
    #       - log_rare_mult (blind) vs
    #       - capping/debiasing the chance model INSIDE score.py (actual physical peak-level fix!)?
    # Let's test BOTH right now! First the fast table tests on all 3,219 scored dev folds 0-4 molecules,
    # AND second the REAL physical score.py variants on ALL Enveda + ALL P/S/Hal + 200 CHO/CHNO molecules!

    base_llr = fr_all["llr"].to_numpy(np.float64)
    expl = fr_all["explained"].to_numpy(np.float64)
    abs_ppm = np.abs(fr_all["ppm_corr"].to_numpy(np.float64))
    log_rare = fr_all["log_rare_mult"].to_numpy(np.float64)
    log_ions = fr_all["log_ions"].to_numpy(np.float64)
    n_idx = fr_all["n_idx"].to_numpy(np.float64)

    table_results = []
    table_results.append(eval_formula_scorer("B0_llr_raw", base_llr))
    # Flat-top MS1 ppm penalty: 0 inside free_ppm, quadratic/linear beyond
    for free_p, scale_p in [(2.5, 0.015), (3.0, 0.020), (3.0, 0.030), (3.0, 0.050)]:
        exc = np.maximum(0.0, abs_ppm - free_p)
        pen = scale_p * (exc ** 2)
        table_results.append(eval_formula_scorer(f"ppm_flat{free_p}_q{scale_p}", base_llr - pen))
    # Log-count index prior (note: posterior ALREADY multiplies by n_idx! Adding a tiny log(n_idx) to llr biases toward common formulas, watch out for rare true formulas!)
    for beta_idx in (0.05, 0.10):
        table_results.append(eval_formula_scorer(f"idx_prior_{beta_idx}", base_llr + beta_idx * np.log1p(n_idx)))
    # Check explained-weighted rare-element debiasing (compensates ONLY the Dalton density over-tax on matched peaks)
    for alpha in (0.20, 0.35, 0.50):
        # Cap log_rare at log(4) so crazy F8Cl4Br2 doesn't get unbounded bonus!
        deb = alpha * expl * np.minimum(log_rare, np.log(4.0))
        table_results.append(eval_formula_scorer(f"rare_deb_cap4_a{alpha}", base_llr + deb))

    print("\n--- Part 3c-1: Fast Post-Score Ablation on ALL Dev Folds 0-4 (Top-1% / Gate-3%) ---")
    tdf = pd.DataFrame(table_results)
    cols_s = ["name", "Env_t1", "Env_g3", "PubNP_t1", "PubNP_g3", "GNPS_t1", "GNPS_g3", "CHO_t1", "CHNO_t1", "P_t1", "S_t1", "Hal_t1", "P_t10", "S_t10", "Hal_t10", "GE500_t1", "np_cands"]
    print(tdf[cols_s].to_string(index=False))

    # --- Part 3c-2: REAL Peak-Level Physics Diagnosis inside score.py! ---
    # Take ALL Enveda (168) + ALL P (42) + ALL S (200) + ALL Hal (252) + 250 random CHO + 250 random CHNO from dev folds 0-4!
    log("\nRunning REAL peak-level physics comparison in formula_rank/score.py (Dalton vs Window vs Sub-Dalton Mass-Defect Band)...")
    rng = np.random.default_rng(7)
    sel_mids = set(audit04.loc[audit04["dataset"] == "enveda_natural_products", "molecule_id"])
    sel_mids |= set(audit04.loc[audit04["elem_class"].isin(["P_containing", "S_containing", "Halogenated"]), "molecule_id"])
    for ec in ("CHO_only", "CHNO_only"):
        pool = audit04.loc[(audit04["elem_class"] == ec) & (~audit04["molecule_id"].isin(sel_mids)), "molecule_id"].tolist()
        sel_mids |= set(rng.choice(pool, size=min(250, len(pool)), replace=False).tolist())
    sel_mids = sorted(sel_mids)
    log(f"Selected {len(sel_mids)} stratified dev folds 0-4 molecules for peak-level score.py test")

    # Rescore these molecules with:
    #   1. Dalton (window=None, prior=0.0) [exact baseline]
    #   2. Window w=5, prior=0.0
    #   3. Window w=5, prior=0.10, 0.15, 0.20 (on log_ions)
    #   4. Window w=10, prior=0.0, 0.10, 0.15
    #   5. Hybrid q = sqrt(q_dalton * q_w5) OR lam = sqrt(lam_dalton * lam_w5) (local defect density + mild global parsimony!)
    #   6. Sub-Dalton mass-defect band (e.g., 0.10 Da = ±50 mDa, which separates P/S/Cl/Br/I mass defects from CHNO!)
    # Let's compute both `match(window=5)` (gives best, n_band, n_win5!) AND `match(window=10)` (gives n_win10!)
    # WAIT: look at score.Scan(tg, window=5.0).match(counts) — ONE call returns BOTH n_band (Dalton!) AND n_win (w=5)!
    # That means we get Dalton, w=5, AND hybrid(Dalton, w=5) in ONE SINGLE PASS!!

    phys_rows = []
    for ds in DEV_DATASETS:
        ds_mids = [m for m in sel_mids if m in set(audit04.loc[audit04["dataset"] == ds, "molecule_id"])]
        if not ds_mids:
            continue
        sp_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        specs = f2i_stage.scoring.read_spectra(sp_p, ds_mids)
        sub_fr = fr_all[(fr_all["dataset"] == ds) & fr_all["molecule_id"].isin(ds_mids)]
        for mid, g in sub_fr.groupby("molecule_id", sort=False):
            tg = fspectra.Targets(fspectra.spectra_of_specs(specs[mid]))
            if tg.n_spectra == 0:
                continue
            fk_m = g["formula_key"].to_numpy(np.uint64)
            cnts_m = frules.unpack_keys(fk_m).astype(np.int64)
            scan5 = fscore.Scan(tg, window=5.0)
            scan10 = fscore.Scan(tg, window=10.0)
            # Also compute sub-Dalton (window=10 = ±50 mDa at 5mDa tol, which separates Cl -31mDa, S -28mDa, P -26mDa? Wait: 50 mDa > 31 mDa!
            # window=5 = ±25 mDa at 5mDa tol — THAT is < 26.2 mDa (P), < 27.9 mDa (S), < 31.1 mDa (Cl), < 81.7 mDa (Br), < 95.5 mDa (I)!!
            # window=3 = ±15 mDa is even tighter! Let's test window=5 and window=10!)
            n_f = len(cnts_m)
            llr_d = np.full(n_f, np.nan)
            llr_w5 = np.full(n_f, np.nan)
            llr_w10 = np.full(n_f, np.nan)
            llr_hyb5 = np.full(n_f, np.nan)
            llr_hyb10 = np.full(n_f, np.nan)
            log_i = np.full(n_f, np.nan)
            for j in range(n_f):
                m5 = scan5.match(cnts_m[j])
                if m5 is None:
                    continue
                best, n_band, n_win5, ions, _ = m5
                m10 = scan10.match(cnts_m[j])
                n_win10 = m10[2] if m10 is not None else n_win5
                li = float(np.log(max(ions, 1)))
                log_i[j] = li
                hit_d, q_d, rel_d = fscore._terms(best, n_band, None, tg, None)
                hit_5, q_5, rel_5 = fscore._terms(best, n_band, n_win5, tg, 5.0)
                hit_10, q_10, rel_10 = fscore._terms(best, n_band, n_win10, tg, 10.0)
                llr_d[j] = fscore._scores(hit_d, q_d, rel_d, li, 0.0, tg, fscore.PI, 0.0)[2]
                llr_w5[j] = fscore._scores(hit_5, q_5, rel_5, li, 0.0, tg, fscore.PI, 0.0)[2]
                llr_w10[j] = fscore._scores(hit_10, q_10, rel_10, li, 0.0, tg, fscore.PI, 0.0)[2]
                # Geometric mean of Dalton q and local window q: q_hyb = sqrt(q_d * q_w)!
                # Wait: when q_d is inflated 2x by off-defect Cl/S/P ions, q_w5 is NOT inflated,
                # while for a crazy dense formula BOTH q_d and q_w5 are inflated!
                # Even better: what about q_min = min(q_d, q_w5)? No, q_w5 is usually larger at low mass!
                # Wait: let's check both geometric mean (q_d^0.5 * q_5^0.5) and (q_d^0.25 * q_5^0.75) and harmonic/linear blends!
                q_h5 = np.sqrt(q_d * q_5)
                q_h10 = np.sqrt(q_d * q_10)
                llr_hyb5[j] = fscore._scores(hit_d, q_h5, rel_d, li, 0.0, tg, fscore.PI, 0.0)[2]
                llr_hyb10[j] = fscore._scores(hit_d, q_h10, rel_d, li, 0.0, tg, fscore.PI, 0.0)[2]
            part = g[["molecule_id", "dataset", "formula_key", "n_idx", "is_ans", "mass", "ppm_corr", "explained", "llr"]].copy()
            part["llr_d"] = llr_d
            part["llr_w5"] = llr_w5
            part["llr_w10"] = llr_w10
            part["llr_hyb5"] = llr_hyb5
            part["llr_hyb10"] = llr_hyb10
            part["log_i"] = log_i
            phys_rows.append(part)

    pdf = pd.concat(phys_rows, ignore_index=True)
    # Check bit-exact parity of llr_d vs cached llr
    max_d_diff = float(np.nanmax(np.abs(pdf["llr_d"] - pdf["llr"])))
    log(f"Peak-level rescoring done on {len(pdf):,} formulas of {pdf['molecule_id'].nunique()} mols (Dalton parity max_diff={max_d_diff:.2e})")

    # Evaluate peak-level variants on the stratified set!
    abs_ppm_p = np.abs(pdf["ppm_corr"].to_numpy(np.float64))
    ppm_pen_flat3 = 0.03 * (np.maximum(0.0, abs_ppm_p - 3.0) ** 2)
    ppm_pen_flat25 = 0.02 * (np.maximum(0.0, abs_ppm_p - 2.5) ** 2)

    phys_variants = [
        ("Dalton_B0", pdf["llr_d"].to_numpy()),
        ("Dalton+ppm_f3_q03", pdf["llr_d"].to_numpy() - ppm_pen_flat3),
        ("w5_prior0.00", pdf["llr_w5"].to_numpy()),
        ("w5_prior0.10", pdf["llr_w5"].to_numpy() - 0.10 * pdf["log_i"].to_numpy()),
        ("w5_prior0.15", pdf["llr_w5"].to_numpy() - 0.15 * pdf["log_i"].to_numpy()),
        ("w5_prior0.20", pdf["llr_w5"].to_numpy() - 0.20 * pdf["log_i"].to_numpy()),
        ("w5_p0.10+ppm_f3", pdf["llr_w5"].to_numpy() - 0.10 * pdf["log_i"].to_numpy() - ppm_pen_flat3),
        ("w5_p0.15+ppm_f3", pdf["llr_w5"].to_numpy() - 0.15 * pdf["log_i"].to_numpy() - ppm_pen_flat3),
        ("w10_prior0.00", pdf["llr_w10"].to_numpy()),
        ("w10_prior0.10", pdf["llr_w10"].to_numpy() - 0.10 * pdf["log_i"].to_numpy()),
        ("w10_p0.10+ppm_f3", pdf["llr_w10"].to_numpy() - 0.10 * pdf["log_i"].to_numpy() - ppm_pen_flat3),
        ("hyb5_sqrt_q", pdf["llr_hyb5"].to_numpy()),
        ("hyb5_sqrt_q+ppm_f3", pdf["llr_hyb5"].to_numpy() - ppm_pen_flat3),
        ("hyb5_sqrt_q+ppm_f25", pdf["llr_hyb5"].to_numpy() - ppm_pen_flat25),
        ("hyb10_sqrt_q", pdf["llr_hyb10"].to_numpy()),
        ("hyb10_sqrt_q+ppm_f3", pdf["llr_hyb10"].to_numpy() - ppm_pen_flat3),
        ("blend_50D_50w5", 0.5 * pdf["llr_d"].to_numpy() + 0.5 * pdf["llr_w5"].to_numpy()),
        ("blend_50D_50w5+ppm3", 0.5 * pdf["llr_d"].to_numpy() + 0.5 * pdf["llr_w5"].to_numpy() - ppm_pen_flat3),
        ("blend_30D_70w5+ppm3", 0.3 * pdf["llr_d"].to_numpy() + 0.7 * pdf["llr_w5"].to_numpy() - ppm_pen_flat3),
    ]

    print("\n--- Part 3c-2: REAL Peak-Level Physics Ablation (Stratified Dev Folds 0-4, n=" + str(pdf['molecule_id'].nunique()) + ") ---")
    phys_res = []
    for vname, sc_v in phys_variants:
        tmp = pdf[["molecule_id", "formula_key", "n_idx", "is_ans", "mass"]].copy()
        tmp["sc"] = sc_v
        tmp = tmp.sort_values(["molecule_id", "sc", "formula_key"], ascending=[True, False, True], kind="mergesort")
        tmp["rk"] = tmp.groupby("molecule_id", sort=False).cumcount() + 1
        names, code = np.unique(tmp["molecule_id"].to_numpy(object), return_inverse=True)
        code = code.ravel()
        n_ent = tmp["n_idx"].to_numpy(np.int64)
        p = fpost.posterior(code, tmp["sc"].to_numpy(np.float64), n_ent, fpost.A)
        sh = fpost.share(p, n_ent)
        _, _, rk_k = f2i_stage.walk(code, n_ent > 0, top=10**9)
        fail_sh = ((n_ent > 0) & (sh < fpost.MIN_SHARE) & (rk_k > 1)).astype(np.int64)
        cum_f = np.cumsum(fail_sh)
        first_r = np.r_[True, code[1:] != code[:-1]]
        base_f = np.maximum.accumulate(np.where(first_r, cum_f - fail_sh, 0))
        taken = (n_ent > 0) & (rk_k <= 100) & ((cum_f - base_f) == 0)
        tmp["taken"] = taken
        ar = tmp[tmp["is_ans"]].set_index("molecule_id").join(mol_meta, how="inner")
        row = {"name": vname}
        for sl_n, msk in [
            ("Env", ar["dataset"] == "enveda_natural_products"),
            ("CHO", ar["elem_class"] == "CHO_only"),
            ("CHNO", ar["elem_class"] == "CHNO_only"),
            ("P", ar["elem_class"] == "P_containing"),
            ("S", ar["elem_class"] == "S_containing"),
            ("Hal", ar["elem_class"] == "Halogenated"),
            ("GE500", ar["exact_mass"] >= 500.0),
            ("All", pd.Series(True, index=ar.index)),
        ]:
            s = ar[msk]
            row[f"{sl_n}_t1"] = round(100.0 * float((s["rk"] == 1).mean()), 1) if len(s) else 0.0
            row[f"{sl_n}_t10"] = round(100.0 * float((s["rk"] <= 10).mean()), 1) if len(s) else 0.0
            row[f"{sl_n}_g3"] = round(100.0 * float(s["taken"].mean()), 1) if len(s) else 0.0
        phys_res.append(row)
    pr_df = pd.DataFrame(phys_res)
    print(pr_df[["name", "Env_t1", "Env_g3", "CHO_t1", "CHNO_t1", "P_t1", "S_t1", "Hal_t1", "P_t10", "S_t10", "Hal_t10", "GE500_t1", "All_t1", "All_g3"]].to_string(index=False))

    return {"post_score": table_results, "peak_level": phys_res}


def main() -> None:
    t0 = time.time()
    audit = pq.read_table(AUDIT_PATH).to_pandas()
    assert not any("casmi" in str(d).lower() for d in audit["dataset"].unique())
    idx = flookup.Index()
    r3a = run_fix3a_high_mw(audit, idx)
    r3b = run_fix3b_ppm(audit)
    r3c = run_fix3c_formula_rank_diagnosis(audit, idx)
    out_p = OUT_DIR / "fix3_dev_ablation.json"
    out_p.write_text(json.dumps({"written": time.strftime("%Y-%m-%d %H:%M:%S"), "fix3a_high_mw": r3a, "fix3b_ppm": r3b, "fix3c_formula_rank": r3c}, indent=1) + "\n")
    log(f"Saved {out_p} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
