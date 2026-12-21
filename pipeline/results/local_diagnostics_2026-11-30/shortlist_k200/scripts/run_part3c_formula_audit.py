"""Experiment 3 — Part 3C: Live Fix 3 (`wave_d_s4`) Formula Stage Run & Cause 2 Miss Audit (Dev Folds 0–4, Unseen).

STRICT RULES:
  - Evaluates ONLY dev folds 0–4 unseen molecules (`enveda_natural_products`, `timsbench_plant_standards`,
    `public_natural_products`, `gnps_timstof_stress`). ZERO CASMI access.
  - Writes ONLY under `/home/dean/mass-spec-exp-cause3-s4-k200/build/cause3_s4_k200/`.
  - Runs REAL production `pipeline.formula.stage`, `pipeline.formula_rank.stage`, `pipeline.formula_to_isomer.stage`
    with exact `wave_d_s4` Fix 3 settings (`ppm=15.0, timstof_ppm_offset=1.45, window5_prior_ppm, top_high_mw=250,
    high_mw_threshold=500.0`).
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path("/home/dean/mass-spec-exp-cause3-s4-k200")
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from clean.adducts import ADDUCTS, norm_adduct
from pipeline.evaluation import catalog
from pipeline.formula import decompose, rules as frules, stage as f_stage
from pipeline.formula_rank import stage as fr_stage
from pipeline.formula_to_isomer import lookup as flookup, posterior as fpost, stage as f2i_stage
from pipeline.paths import INPUTS

DEV_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
NP_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
)
SETRANK_DEV_CACHE = Path("/home/dean/mass-spec-exp-setrank-structure/build/setrank/dev_cache")
EVAL_RUNS = INPUTS / "evaluation_runs"
INDEX_DIR = INPUTS / "formula_to_isomer" / "index"
AUDIT_PATH = Path("/tmp/mass-spec-gap-audit/dev_unseen_enriched.parquet")

OUT_ROOT = ROOT / "build" / "cause3_s4_k200"
LIVE_ROOT = OUT_ROOT / "fix3_live"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def assert_no_casmi(names) -> None:
    bad = [x for x in names if "casmi" in str(x).lower()]
    if bad:
        raise SystemExit(f"STRICT CASMI LOCK violated: {bad}")


def parse_formula_elements(formula_str: str) -> dict[str, int]:
    import re
    out: dict[str, int] = {}
    if not formula_str or not isinstance(formula_str, str):
        return out
    for el, cnt in re.findall(r"([A-Z][a-z]?)(\d*)", formula_str):
        out[el] = out.get(el, 0) + (int(cnt) if cnt else 1)
    return out


def run_live_fix3_for_dataset(ds: str, mids: list[str], processes: int = 12) -> Path:
    ds_dir = LIVE_ROOT / ds
    f_dir = ds_dir / "formula"
    fr_dir = ds_dir / "formula_rank"
    f2i_dir = ds_dir / "formula_to_isomer"
    if (f2i_dir / "record.json").is_file() and (fr_dir / "record.json").is_file():
        log(f"  [Fix3 live] {ds}: already complete at {ds_dir}")
        return ds_dir

    ds_dir.mkdir(parents=True, exist_ok=True)
    mols_file = ds_dir / "unseen_04_molecules.txt"
    mols_file.write_text("\n".join(sorted(mids)) + "\n")
    spec_dir = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra"

    t0 = time.time()
    log(f"  [Fix3 live] {ds}: enumerating {len(mids):,} unseen 0-4 molecules (ppm=15.0, timstof_ppm_offset=1.45)...")
    f_stage.run(
        spec_dir, f_dir, ppm=15.0, timstof_ppm_offset=1.45,
        molecules=mols_file, processes=processes, log=lambda *a: None,
    )
    t1 = time.time()
    log(f"  [Fix3 live] {ds}: formula done in {t1 - t0:.1f}s; scoring formula_rank (window5_prior_ppm)...")
    fr_stage.run(
        f_dir, spec_dir, fr_dir, restrict_to=INDEX_DIR / "formula_keys.npy",
        formula_rank_mode="window5_prior_ppm", processes=processes, log=lambda *a: None,
    )
    # Remove raw formula parts immediately to save disk space (keep molecules.parquet + record.json)
    f_parts = f_dir / "formulas"
    if f_parts.is_dir():
        shutil.rmtree(f_parts)
    t2 = time.time()
    log(f"  [Fix3 live] {ds}: formula_rank done in {t2 - t1:.1f}s; running formula_to_isomer (top_high_mw=250)...")
    f2i_stage.run(
        fr_dir, f2i_dir, index=INDEX_DIR, top_high_mw=250, high_mw_threshold=500.0,
        log=lambda *a: None,
    )
    t3 = time.time()
    log(f"  [Fix3 live] {ds}: formula_to_isomer done in {t3 - t2:.1f}s (total {t3 - t0:.1f}s)")
    return ds_dir


def main() -> None:
    t_start = time.time()
    assert_no_casmi(DEV_DATASETS)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    LIVE_ROOT.mkdir(parents=True, exist_ok=True)

    meta = pq.read_table(SETRANK_DEV_CACHE / "meta.parquet").to_pandas()
    assert_no_casmi(meta["dataset"].unique().tolist())
    meta04 = meta[meta["fold"].astype(str) != "external_check"].copy()

    audit = pq.read_table(AUDIT_PATH).to_pandas()
    audit04 = audit[audit["fold"].astype(str) != "external_check"].copy()

    idx = flookup.Index(INDEX_DIR)
    lim = decompose.limits_for(f_stage.ELEMENT_SET)
    ten_elements = set(frules.ELEMENTS)

    per_mol_records: list[dict[str, Any]] = []
    ds_summaries: dict[str, Any] = {}
    miss_details: list[dict[str, Any]] = []

    # Also test cheap 0-CU Cause 2 patch counterfactuals on all Gate-2 & Gate-3 misses!
    patch_stats: dict[str, Any] = {
        "m_radical_cation_adduct": {"rescued_g2": 0, "np_rescued": 0, "gnps_rescued": 0, "mols": []},
        "ppm_20": {"rescued_g2": 0, "np_rescued": 0, "gnps_rescued": 0},
        "ppm_25": {"rescued_g2": 0, "np_rescued": 0, "gnps_rescued": 0},
        "ppm_30": {"rescued_g2": 0, "np_rescued": 0, "gnps_rescued": 0},
        "ms1_fallback_no_usable_spectrum": {"rescued_g3": 0, "np_rescued": 0, "gnps_rescued": 0, "mols": []},
        "min_share_5e6": {"rescued_g3": 0, "np_rescued": 0, "gnps_rescued": 0, "extra_cands_np": 0, "extra_cands_gnps": 0},
        "min_share_1e6": {"rescued_g3": 0, "np_rescued": 0, "gnps_rescued": 0, "extra_cands_np": 0, "extra_cands_gnps": 0},
        "top_150_all_mw": {"rescued_g3": 0, "np_rescued": 0, "gnps_rescued": 0},
        "top_high_mw_400": {"rescued_g3": 0, "np_rescued": 0, "gnps_rescued": 0},
    }

    for ds in DEV_DATASETS:
        m_ds = meta04[meta04["dataset"] == ds].copy()
        mids = sorted(m_ds["molecule_id"].tolist())
        ds_dir = run_live_fix3_for_dataset(ds, mids, processes=12)

        pop = catalog.population(ds).set_index("case_id")
        ans_df = catalog.answers(ds)
        acc_keys = ans_df.groupby("case_id")["metric_key"].agg(set).to_dict()
        a_ds = audit04[audit04["dataset"] == ds].set_index("molecule_id")

        # Read live Fix 3 stage outputs
        f_mols = pq.read_table(ds_dir / "formula" / "molecules.parquet").to_pandas().set_index("molecule_id")
        fr_mols = pq.read_table(ds_dir / "formula_rank" / "molecules.parquet").to_pandas().set_index("molecule_id")
        f2i_mols = pq.read_table(ds_dir / "formula_to_isomer" / "molecules.parquet").to_pandas().set_index("molecule_id")
        scores_df = pq.read_table(ds_dir / "formula_rank" / "scores.parquet", columns=["molecule_id", "formula_key", "llr", "explained"]).to_pandas()
        forms_df = pq.read_table(ds_dir / "formula_to_isomer" / "formulas.parquet").to_pandas()

        # Read raw spectra for mids
        sp_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        sp_df = pq.read_table(
            sp_p,
            columns=["molecule_id", "adduct", "precursor_mz", "instrument_type", "ms2_mzs", "ms2_normalized_intensities"],
            filters=[("molecule_id", "in", mids)],
        ).to_pandas()
        sp_by_mol = {m: g for m, g in sp_df.groupby("molecule_id", sort=False)}

        # Group scores and taken formulas by molecule
        sc_by_mol = {m: g for m, g in scores_df.groupby("molecule_id", sort=False)}
        tk_by_mol = {m: g for m, g in forms_df.groupby("molecule_id", sort=False)}

        # Check candidate key presence for molecules where true_fk was taken
        # (fast: check true key directly in index under true_fk!)
        # Also evaluate min_share counterfactuals over scores_df
        sc_valid = scores_df[scores_df["llr"].notna()].reset_index(drop=True)
        sc_names, sc_code = np.unique(sc_valid["molecule_id"].to_numpy(object), return_inverse=True)
        sc_code = sc_code.ravel()
        sc_fk = sc_valid["formula_key"].to_numpy(np.uint64)
        sc_llr = sc_valid["llr"].to_numpy(np.float64)
        sc_spans = idx.spans(sc_fk)
        sc_n = sc_spans[:, 1] - sc_spans[:, 0]
        sc_post = fpost.posterior(sc_code, sc_llr, sc_n, fpost.A)
        sc_share = fpost.share(sc_post, sc_n)
        first_r = np.flatnonzero(np.r_[True, sc_code[1:] != sc_code[:-1]])
        mol_mass_sc = np.zeros(len(sc_names), dtype=np.float64)
        mol_mass_sc[sc_code[first_r]] = frules.mass_of(frules.unpack_keys(sc_fk[first_r]))
        top_base_arr = np.where(mol_mass_sc >= 500.0, 250, 100).astype(np.int64)[sc_code]
        top_150_arr = np.where(mol_mass_sc >= 500.0, 250, 150).astype(np.int64)[sc_code]
        top_hmw400_arr = np.where(mol_mass_sc >= 500.0, 400, 100).astype(np.int64)[sc_code]

        tk_base, _, rk_base = f2i_stage.walk_share(sc_code, sc_n > 0, sc_share, top_base_arr, fpost.MIN_SHARE)
        tk_s5e6, _, _ = f2i_stage.walk_share(sc_code, sc_n > 0, sc_share, top_base_arr, 5e-6)
        tk_s1e6, _, _ = f2i_stage.walk_share(sc_code, sc_n > 0, sc_share, top_base_arr, 1e-6)
        tk_t150, _, _ = f2i_stage.walk_share(sc_code, sc_n > 0, sc_share, top_150_arr, fpost.MIN_SHARE)
        tk_hmw400, _, _ = f2i_stage.walk_share(sc_code, sc_n > 0, sc_share, top_hmw400_arr, fpost.MIN_SHARE)

        extra_5e6 = int(sc_n[tk_s5e6].sum() - sc_n[tk_base].sum())
        extra_1e6 = int(sc_n[tk_s1e6].sum() - sc_n[tk_base].sum())
        if ds in NP_DATASETS:
            patch_stats["min_share_5e6"]["extra_cands_np"] += extra_5e6
            patch_stats["min_share_1e6"]["extra_cands_np"] += extra_1e6
        else:
            patch_stats["min_share_5e6"]["extra_cands_gnps"] += extra_5e6
            patch_stats["min_share_1e6"]["extra_cands_gnps"] += extra_1e6

        cf_sets = {
            "min_share_5e6": set(zip(sc_valid["molecule_id"].to_numpy(object)[tk_s5e6], sc_fk[tk_s5e6].tolist())),
            "min_share_1e6": set(zip(sc_valid["molecule_id"].to_numpy(object)[tk_s1e6], sc_fk[tk_s1e6].tolist())),
            "top_150_all_mw": set(zip(sc_valid["molecule_id"].to_numpy(object)[tk_t150], sc_fk[tk_t150].tolist())),
            "top_high_mw_400": set(zip(sc_valid["molecule_id"].to_numpy(object)[tk_hmw400], sc_fk[tk_hmw400].tolist())),
        }

        # Map (mol, fk) -> (rank_among_known, share, llr, top1_llr, n_entries)
        sc_pos_by_mol: dict[str, dict[int, tuple[int, float, float, float, int]]] = {}
        cuts_sc = np.flatnonzero(np.r_[True, sc_code[1:] != sc_code[:-1], True])
        for ci in range(len(cuts_sc) - 1):
            a_i, b_i = int(cuts_sc[ci]), int(cuts_sc[ci + 1])
            m_name = str(sc_names[sc_code[a_i]])
            top1_llr = float(sc_llr[a_i])
            d_m = {}
            for j in range(a_i, b_i):
                d_m[int(sc_fk[j])] = (int(rk_base[j]), float(sc_share[j]), float(sc_llr[j]), top1_llr, int(sc_n[j]))
            sc_pos_by_mol[m_name] = d_m

        g1_cnt = g2_cnt = g3_cnt = top1_cnt = 0
        leg_g2_cnt = leg_g3_cnt = 0
        g2_rescued_vs_leg = g3_rescued_vs_leg = g3_lost_vs_leg = 0
        ds_cats = Counter()
        total_cands = 0

        for mid in mids:
            ar = a_ds.loc[mid]
            pr = pop.loc[mid]
            ans_smiles = str(pr.get("primary_answer_smiles", ar.get("answer_smiles", "")) or "")
            formula_str = str(pr.get("formula", ar.get("formula", "")) or "")
            exact_mass = float(pr.get("exact_mass", ar.get("exact_mass", np.nan)))
            formal_charge = int(pr.get("formal_charge", 0)) if pd.notna(pr.get("formal_charge")) else 0
            pub_only = bool(pr.get("pubchem_only", ar.get("pubchem_only", False)))
            g1 = bool(ar["g1_in_index"])
            true_fk = int(ar["true_fk"]) if pd.notna(ar["true_fk"]) and int(ar["true_fk"]) >= 0 else -1
            leg_g2 = bool(ar["g2_in_enum"])
            leg_g3 = bool(ar["g3_in_cands"])
            leg_g2_cnt += int(leg_g2)
            leg_g3_cnt += int(leg_g3)

            n_cands_m = int(f2i_mols.loc[mid, "n_candidates"]) if mid in f2i_mols.index else 0
            f2i_status = str(f2i_mols.loc[mid, "status"]) if mid in f2i_mols.index else "missing"
            n_taken_m = int(f2i_mols.loc[mid, "n_taken"]) if mid in f2i_mols.index else 0
            n_spec_usable = int(fr_mols.loc[mid, "n_spectra_usable"]) if mid in fr_mols.index else 0
            n_enum_m = int(f_mols.loc[mid, "n_formulas"]) if mid in f_mols.index else 0
            total_cands += n_cands_m

            sc_g = sc_by_mol.get(mid)
            tk_g = tk_by_mol.get(mid)
            g2 = bool(g1 and true_fk >= 0 and sc_g is not None and bool((sc_g["formula_key"].to_numpy(np.uint64) == np.uint64(true_fk)).any()))
            g3 = bool(g2 and tk_g is not None and bool((tk_g["formula_key"].to_numpy(np.uint64) == np.uint64(true_fk)).any()))
            is_top1 = False
            ans_f_rank = None
            if g3 and tk_g is not None:
                hit_r = tk_g[tk_g["formula_key"].to_numpy(np.uint64) == np.uint64(true_fk)]
                if len(hit_r):
                    ans_f_rank = int(hit_r["formula_rank"].iloc[0])
                    is_top1 = (ans_f_rank == 1)

            g1_cnt += int(g1)
            g2_cnt += int(g2)
            g3_cnt += int(g3)
            top1_cnt += int(is_top1)
            if g2 and not leg_g2:
                g2_rescued_vs_leg += 1
            if g3 and not leg_g3:
                g3_rescued_vs_leg += 1
            if leg_g3 and not g3:
                g3_lost_vs_leg += 1

            miss_cat = "hit"
            detail: dict[str, Any] = {}

            if not g1:
                els = parse_formula_elements(formula_str)
                extra_els = sorted(set(els) - ten_elements)
                if "." in ans_smiles:
                    miss_cat = "g1_multi_component_salt"
                elif extra_els:
                    miss_cat = "g1_non_10_element_formula"
                elif formal_charge != 0:
                    miss_cat = "g1_permanently_charged_not_in_index"
                else:
                    miss_cat = "g1_structure_missing_from_index"
                detail = {
                    "formula": formula_str, "exact_mass": round(exact_mass, 4), "formal_charge": formal_charge,
                    "extra_elements": extra_els, "smiles": ans_smiles[:120],
                    "structure_availability": str(pr.get("structure_availability", "")),
                }
            elif not g2:
                # Diagnose Gate-2 miss under Fix 3 (ppm=15, timstof_ppm_offset=1.45)
                sg = sp_by_mol.get(mid)
                raw_adducts = sg["adduct"].tolist() if sg is not None else []
                norm_ads = [norm_adduct(a) for a in raw_adducts]
                valid_rows = []
                unsupported_ads = []
                out_of_range = []
                min_abs_ppm_corr = np.inf
                best_signed_ppm_corr = np.nan
                best_delta_da = np.nan
                best_adduct = None
                m_rad_hit = False
                if sg is not None:
                    for sr in sg.itertuples(index=False):
                        raw_a = str(sr.adduct)
                        na = norm_adduct(raw_a)
                        mz = float(sr.precursor_mz) if pd.notna(sr.precursor_mz) else np.nan
                        is_ts = "timstof" in str(sr.instrument_type or "").lower()
                        mz_c = mz / (1.0 + 1.45e-6) if (is_ts and np.isfinite(mz)) else mz
                        if na not in ADDUCTS:
                            unsupported_ads.append(raw_a)
                            # Check if [M]+ (radical cation: neutral_mass = mz + e_mass ≈ mz + 0.00054858) would match within 15 ppm!
                            if raw_a.strip() in ("[M]+", "M+", "[M].+") and np.isfinite(mz_c) and np.isfinite(exact_mass) and exact_mass > 0:
                                nm_rad = mz_c + 0.0005485799
                                ppm_rad = abs((nm_rad - exact_mass) / exact_mass * 1e6)
                                if ppm_rad <= 15.0:
                                    m_rad_hit = True
                            continue
                        if not (np.isfinite(mz_c) and mz_c > 0):
                            continue
                        if not f_stage.in_range(mz_c, na, 15.0, True):
                            out_of_range.append((na, f_stage.neutral_mass(mz_c, na)))
                            continue
                        nm = f_stage.neutral_mass(mz_c, na)
                        valid_rows.append((na, mz, mz_c, nm, str(sr.instrument_type or "")))
                        if np.isfinite(exact_mass) and exact_mass > 0:
                            sppm = (nm - exact_mass) / exact_mass * 1e6
                            if abs(sppm) < min_abs_ppm_corr:
                                min_abs_ppm_corr = abs(sppm)
                                best_signed_ppm_corr = sppm
                                best_delta_da = nm - exact_mass
                                best_adduct = na

                # Check if formula elements / limits failed
                els = parse_formula_elements(formula_str)
                extra_els = sorted(set(els) - ten_elements)
                cnts = frules.unpack_keys(np.array([true_fk], np.uint64))[0] if true_fk >= 0 else None
                fk_mass = float(frules.mass_of(cnts[None, :])[0]) if cnts is not None else exact_mass
                # Recompute ppm against fk_mass (true formula exact mass)
                if valid_rows and np.isfinite(fk_mass) and fk_mass > 0:
                    min_abs_ppm_fk = min(abs((nm - fk_mass) / fk_mass * 1e6) for _, _, _, nm, _ in valid_rows)
                else:
                    min_abs_ppm_fk = min_abs_ppm_corr

                if len(valid_rows) == 0 and len(unsupported_ads) > 0 and len(out_of_range) == 0:
                    if any(a.strip() in ("[M]+", "M+", "[M].+") for a in unsupported_ads):
                        miss_cat = "g2_unsupported_adduct_M_plus"
                    else:
                        miss_cat = "g2_unsupported_adduct_other"
                    if m_rad_hit:
                        patch_stats["m_radical_cation_adduct"]["rescued_g2"] += 1
                        patch_stats["m_radical_cation_adduct"]["np_rescued" if ds in NP_DATASETS else "gnps_rescued"] += 1
                        patch_stats["m_radical_cation_adduct"]["mols"].append({"dataset": ds, "molecule_id": mid, "adducts": unsupported_ads})
                elif len(valid_rows) == 0 and len(out_of_range) > 0:
                    miss_cat = "g2_out_of_mass_range"
                elif len(valid_rows) == 0:
                    miss_cat = "g2_no_valid_precursor"
                elif extra_els:
                    miss_cat = "g2_non_10_element_formula"
                elif "." in ans_smiles:
                    miss_cat = "g2_multi_component_salt"
                elif min_abs_ppm_fk > 15.0:
                    # Distinguish moderate ppm (15-50) vs severe mass/adduct mismatch (>50 ppm)
                    if min_abs_ppm_fk <= 30.0:
                        miss_cat = "g2_abs_ppm_15_to_30"
                    elif min_abs_ppm_fk <= 100.0:
                        miss_cat = "g2_abs_ppm_30_to_100"
                    else:
                        # Check if ~1 Da (M+1 isotope) or ~22 Da (Na/H swap) or other huge error
                        miss_cat = "g2_abs_ppm_gt_100_precursor_or_adduct_err"
                    for p_thr, pk in ((20.0, "ppm_20"), (25.0, "ppm_25"), (30.0, "ppm_30")):
                        if min_abs_ppm_fk <= p_thr:
                            patch_stats[pk]["rescued_g2"] += 1
                            patch_stats[pk]["np_rescued" if ds in NP_DATASETS else "gnps_rescued"] += 1
                else:
                    # Within 15 ppm, 10 elements — check why decompose/rules rejected it (e.g. RDBE, element max count, precision/window edge)
                    miss_cat = "g2_rules_or_element_cap_filtered"
                detail = {
                    "formula": formula_str, "exact_mass": round(exact_mass, 4), "raw_adducts": raw_adducts,
                    "unsupported_adducts": unsupported_ads, "out_of_range": [(a, round(m, 2)) for a, m in out_of_range],
                    "min_abs_ppm_corr": round(float(min_abs_ppm_fk), 2) if np.isfinite(min_abs_ppm_fk) else None,
                    "signed_ppm_corr": round(float(best_signed_ppm_corr), 2) if np.isfinite(best_signed_ppm_corr) else None,
                    "delta_da": round(float(best_delta_da), 4) if np.isfinite(best_delta_da) else None,
                    "m_rad_hit": m_rad_hit, "n_enum": n_enum_m, "pubchem_only": pub_only,
                }
            elif not g3:
                # Gate-2 passed (true_fk in scores.parquet), Gate-3 failed (true_fk not in formulas.parquet)
                pos_info = sc_pos_by_mol.get(mid, {}).get(true_fk)
                if f2i_status == "no_usable_spectrum" or n_spec_usable == 0:
                    miss_cat = "g3_no_usable_spectrum_or_empty"
                    patch_stats["ms1_fallback_no_usable_spectrum"]["rescued_g3"] += 1
                    patch_stats["ms1_fallback_no_usable_spectrum"]["np_rescued" if ds in NP_DATASETS else "gnps_rescued"] += 1
                    patch_stats["ms1_fallback_no_usable_spectrum"]["mols"].append({
                        "dataset": ds, "molecule_id": mid, "n_enum": n_enum_m,
                        "n_scored_rows": len(sc_g) if sc_g is not None else 0, "exact_mass": round(exact_mass, 2),
                    })
                elif pos_info is None:
                    miss_cat = "g3_unscored_max_pairs_or_nan_llr"
                elif f2i_status == "below_share":
                    miss_cat = "g3_rank_below_share_cut"
                elif f2i_status == "full":
                    if exact_mass >= 500.0:
                        miss_cat = "g3_exceeded_top_high_mw_250"
                    else:
                        miss_cat = "g3_exceeded_top_100_lt500"
                else:
                    miss_cat = f"g3_other_{f2i_status}"

                for pk in ("min_share_5e6", "min_share_1e6", "top_150_all_mw", "top_high_mw_400"):
                    if (mid, true_fk) in cf_sets[pk]:
                        patch_stats[pk]["rescued_g3"] += 1
                        patch_stats[pk]["np_rescued" if ds in NP_DATASETS else "gnps_rescued"] += 1

                detail = {
                    "formula": formula_str, "exact_mass": round(exact_mass, 4), "f2i_status": f2i_status,
                    "n_taken": n_taken_m, "n_cands": n_cands_m, "n_spec_usable": n_spec_usable, "pubchem_only": pub_only,
                    "true_f_rank": pos_info[0] if pos_info else None,
                    "true_f_share": pos_info[1] if pos_info else None,
                    "true_f_llr": round(pos_info[2], 3) if pos_info else None,
                    "top1_f_llr": round(pos_info[3], 3) if pos_info else None,
                    "true_f_n_entries": pos_info[4] if pos_info else None,
                    "elem_class": str(ar.get("elem_class", "")),
                }

            ds_cats[miss_cat] += 1
            if miss_cat != "hit":
                miss_details.append({"dataset": ds, "molecule_id": mid, "miss_category": miss_cat, **detail})
            per_mol_records.append({
                "dataset": ds, "molecule_id": mid, "fold": str(m_ds.loc[m_ds["molecule_id"] == mid, "fold"].iloc[0]),
                "pubchem_only": pub_only, "exact_mass": exact_mass,
                "g1_in_index": g1, "g2_fix3": g2, "g3_fix3": g3, "top1_f_fix3": is_top1,
                "ans_f_rank_fix3": ans_f_rank if ans_f_rank is not None else -1,
                "leg_g2": leg_g2, "leg_g3": leg_g3, "f2i_status": f2i_status,
                "n_taken_fix3": n_taken_m, "n_cands_fix3": n_cands_m, "miss_category": miss_cat,
            })

        n_m = len(mids)
        ds_summaries[ds] = {
            "n_mol": n_m,
            "g1_in_index": g1_cnt, "g1_pct": round(100.0 * g1_cnt / n_m, 2),
            "leg_g2": leg_g2_cnt, "fix3_g2": g2_cnt, "fix3_g2_pct": round(100.0 * g2_cnt / n_m, 2),
            "g2_rescued_vs_legacy": g2_rescued_vs_leg,
            "leg_g3": leg_g3_cnt, "fix3_g3": g3_cnt, "fix3_g3_pct": round(100.0 * g3_cnt / n_m, 2),
            "g3_rescued_vs_legacy": g3_rescued_vs_leg, "g3_lost_vs_legacy": g3_lost_vs_leg,
            "fix3_top1_formula": top1_cnt, "fix3_top1_pct": round(100.0 * top1_cnt / n_m, 2),
            "mean_cands_fix3": round(total_cands / max(n_m, 1), 1),
            "miss_categories": dict(sorted(ds_cats.items())),
        }
        log(f"  [Audit {ds:26s}] G1={g1_cnt}/{n_m} | G2: {leg_g2_cnt}->{g2_cnt} ({100*g2_cnt/n_m:.2f}%) | "
            f"G3: {leg_g3_cnt}->{g3_cnt} ({100*g3_cnt/n_m:.2f}%, +{g3_rescued_vs_leg}/-{g3_lost_vs_leg}) | "
            f"Top1-F={top1_cnt}/{n_m} ({100*top1_cnt/n_m:.2f}%) | misses={ {k:v for k,v in ds_cats.items() if k!='hit'} }")

    df_pm = pd.DataFrame(per_mol_records)
    df_pm.to_parquet(OUT_ROOT / "part3c_fix3_formula_per_mol.parquet", index=False)

    # Aggregate NP04 and Dev04 category totals
    agg_cats_np = Counter(df_pm.loc[df_pm["dataset"].isin(NP_DATASETS) & (df_pm["miss_category"] != "hit"), "miss_category"])
    agg_cats_gnps = Counter(df_pm.loc[(df_pm["dataset"] == "gnps_timstof_stress") & (df_pm["miss_category"] != "hit"), "miss_category"])
    agg_cats_dev = Counter(df_pm.loc[df_pm["miss_category"] != "hit", "miss_category"])

    # Breakdown of g2_abs_ppm_gt_100 delta_da patterns (isotope ~+1 Da, Na/H ~+22 Da, etc.)
    big_ppm_mols = [d for d in miss_details if d["miss_category"] == "g2_abs_ppm_gt_100_precursor_or_adduct_err"]
    big_ppm_sub = Counter()
    for d in big_ppm_mols:
        dda = d.get("delta_da")
        if dda is None:
            big_ppm_sub["unknown"] += 1
        elif abs(abs(dda) - 1.00335) < 0.05:
            big_ppm_sub["m_plus_1_isotope_approx_1Da"] += 1
        elif abs(abs(dda) - 2.0067) < 0.08:
            big_ppm_sub["m_plus_2_isotope_approx_2Da"] += 1
        elif abs(abs(dda) - 21.9819) < 0.08:
            big_ppm_sub["na_vs_h_adduct_swap_22Da"] += 1
        elif abs(abs(dda) - 18.0106) < 0.08:
            big_ppm_sub["h2o_loss_or_gain_18Da"] += 1
        elif abs(abs(dda) - 17.0265) < 0.08:
            big_ppm_sub["nh3_adduct_or_loss_17Da"] += 1
        elif abs(dda) < 0.5:
            big_ppm_sub["sub_0.5Da_mass_calibration_err"] += 1
        else:
            big_ppm_sub["other_large_mass_err_gt_0.5Da"] += 1

    # Breakdown of g2_rules_or_element_cap_filtered if any
    rules_mols = [d for d in miss_details if d["miss_category"] == "g2_rules_or_element_cap_filtered"]

    out_json = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "strict_casmi_lock": True,
        "fix3_config": {"ppm": 15.0, "timstof_ppm_offset": 1.45, "formula_rank_mode": "window5_prior_ppm", "top_high_mw": 250, "high_mw_threshold": 500.0},
        "by_dataset": ds_summaries,
        "np04_totals": {
            "n_mol": int(df_pm["dataset"].isin(NP_DATASETS).sum()),
            "g1": int(df_pm.loc[df_pm["dataset"].isin(NP_DATASETS), "g1_in_index"].sum()),
            "leg_g2": int(df_pm.loc[df_pm["dataset"].isin(NP_DATASETS), "leg_g2"].sum()),
            "fix3_g2": int(df_pm.loc[df_pm["dataset"].isin(NP_DATASETS), "g2_fix3"].sum()),
            "leg_g3": int(df_pm.loc[df_pm["dataset"].isin(NP_DATASETS), "leg_g3"].sum()),
            "fix3_g3": int(df_pm.loc[df_pm["dataset"].isin(NP_DATASETS), "g3_fix3"].sum()),
            "fix3_top1_formula": int(df_pm.loc[df_pm["dataset"].isin(NP_DATASETS), "top1_f_fix3"].sum()),
            "miss_categories": dict(sorted(agg_cats_np.items())),
        },
        "dev04_totals": {
            "n_mol": int(len(df_pm)),
            "g1": int(df_pm["g1_in_index"].sum()),
            "leg_g2": int(df_pm["leg_g2"].sum()),
            "fix3_g2": int(df_pm["g2_fix3"].sum()),
            "leg_g3": int(df_pm["leg_g3"].sum()),
            "fix3_g3": int(df_pm["g3_fix3"].sum()),
            "fix3_top1_formula": int(df_pm["top1_f_fix3"].sum()),
            "miss_categories": dict(sorted(agg_cats_dev.items())),
            "gnps_miss_categories": dict(sorted(agg_cats_gnps.items())),
        },
        "big_ppm_gt100_subtypes": dict(sorted(big_ppm_sub.items())),
        "rules_or_cap_filtered_examples": rules_mols[:20],
        "patch_counterfactuals": patch_stats,
        "np_miss_details": [d for d in miss_details if d["dataset"] in NP_DATASETS],
        "gnps_miss_details_count": sum(1 for d in miss_details if d["dataset"] == "gnps_timstof_stress"),
        "gnps_g3_miss_details": [d for d in miss_details if d["dataset"] == "gnps_timstof_stress" and d["miss_category"].startswith("g3_")],
        "seconds": round(time.time() - t_start, 1),
    }
    out_p = OUT_ROOT / "part3c_results.json"
    out_p.write_text(json.dumps(out_json, indent=2) + "\n")
    log(f"Saved {out_p} in {time.time() - t_start:.1f}s")

    print("\n=== PART 3C SUMMARY: REMAINING CAUSE 2 MISSES UNDER wave_d_s4 (Fix 3) ===")
    print(f"NP04  (n={out_json['np04_totals']['n_mol']}): G1={out_json['np04_totals']['g1']}, G2={out_json['np04_totals']['leg_g2']}->{out_json['np04_totals']['fix3_g2']}, G3={out_json['np04_totals']['leg_g3']}->{out_json['np04_totals']['fix3_g3']}, Top1={out_json['np04_totals']['fix3_top1_formula']}")
    print("  NP04 misses:", out_json["np04_totals"]["miss_categories"])
    print(f"Dev04 (n={out_json['dev04_totals']['n_mol']}): G1={out_json['dev04_totals']['g1']}, G2={out_json['dev04_totals']['leg_g2']}->{out_json['dev04_totals']['fix3_g2']}, G3={out_json['dev04_totals']['leg_g3']}->{out_json['dev04_totals']['fix3_g3']}, Top1={out_json['dev04_totals']['fix3_top1_formula']}")
    print("  Dev04 misses:", out_json["dev04_totals"]["miss_categories"])
    print("  Big ppm (>100) subtypes:", out_json["big_ppm_gt100_subtypes"])
    print("  Patch counterfactuals:")
    for pk, pv in patch_stats.items():
        pv_short = {k: v for k, v in pv.items() if k != "mols"}
        print(f"    {pk:34s}: {pv_short}")


if __name__ == "__main__":
    main()
