"""Idea #52: [M]+ closed-shell cation parity diagnostic in formula & structures.py (0 CU, CPU-only).

Measures exact [M]+ / permanent-cation ([N+], [O+] flavylium, quaternary alkaloids, betaines)
recall loss across:
  - tier1 (build/benchmark/, excluding legacy-pipeline/benchmark/frozen/final_slice_t1.txt)
  - tier2 (build/benchmark/)
  - dev04 (enveda_natural_products, timsbench_plant_standards, public_natural_products,
           gnps_timstof_stress in build/evaluation/, folds 0-4 — NEVER CASMI!)

Tests a standalone [M]+-specific closed-shell cation parity rule (for canonical adduct '[M]+',
also enumerating the closed-shell cation neutral-filed mass mz - PROTON, mathematically identical
to enumerating odd-parity closed-shell cations F_cat around mz + m_e and filing/looking up F_cat - H
in index.arrow) and measures exact recovered molecules, added formula/candidate bloat, and dev04
regression check.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
if str(WT) not in sys.path:
    sys.path.insert(0, str(WT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

from clean.adducts import ADDUCTS, PROTON, norm_adduct
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import frozen_baselines as FB
from pipeline.formula import decompose, rules, stage as fstage
from pipeline.formula_rank import score as fscore, spectra as fspec, stage as frstage
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.paths import INPUTS

BENCH_DIR = INPUTS / "benchmark"
EVAL_INDEX = INPUTS / "evaluation" / "index.json"
FINAL_SLICE = WT / "legacy-pipeline/benchmark/frozen/final_slice_t1.txt"
DEV_DATASETS = tuple(DC.DEV_DATASETS)
_CHARGE_SUFFIX = re.compile(r"[+-]\d*$")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _classify_smiles(smiles: str) -> dict[str, Any]:
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None:
        return {"valid": False, "q": 0, "is_zwitterion": False, "cation_class": "invalid", "raw_parity_ok": False, "filed_fk": 0, "filed_drop": "unparsable"}
    q = int(Chem.GetFormalCharge(mol))
    pos_atoms = [a.GetSymbol() for a in mol.GetAtoms() if a.GetFormalCharge() > 0]
    neg_atoms = [a.GetSymbol() for a in mol.GetAtoms() if a.GetFormalCharge() < 0]
    is_zwitterion = (q == 0 and len(pos_atoms) > 0 and len(neg_atoms) > 0)
    if q > 0:
        if "O" in pos_atoms:
            cclass = "oxonium_flavylium_[O+]"
        elif "N" in pos_atoms:
            cclass = "quaternary_iminium_[N+]"
        elif "S" in pos_atoms:
            cclass = "sulfonium_[S+]"
        elif "P" in pos_atoms:
            cclass = "phosphonium_[P+]"
        else:
            cclass = f"other_cation_q{q}"
    elif q < 0:
        cclass = f"anion_q{q}"
    elif is_zwitterion:
        cclass = "zwitterion_betaine"
    else:
        cclass = "neutral"

    raw_formula = _CHARGE_SUFFIX.sub("", rdMolDescriptors.CalcMolFormula(mol))
    raw_counts = rules.parse_formula(raw_formula)
    raw_parity_ok = bool(rules.parity(raw_counts)[0]) if raw_counts is not None else False
    raw_fail = rules.failing_rule(raw_counts)[0] if raw_counts is not None else "element_outside_the_ten"
    filed = structures.neutral_form(smiles)
    return {
        "valid": True,
        "q": q,
        "is_zwitterion": is_zwitterion,
        "cation_class": cclass,
        "raw_formula": raw_formula,
        "raw_parity_ok": raw_parity_ok,
        "raw_failing_rule": raw_fail,
        "filed_fk": int(filed.formula_key),
        "filed_drop": filed.drop,
        "filed_rule": filed.rule,
        "ckey": structures.competition_key(smiles) or "",
    }


def _enumerate_fkeys_in_windows(
    pairs: list[tuple[str, float]],
    *,
    ppm: float,
    limits: np.ndarray,
    index_fkeys: np.ndarray,
    add_m_plus_cation: bool = False,
    precision_decimals: int | None = None,
) -> set[int]:
    """Enumerate valid formula keys inside the union of windows, intersected with index_fkeys."""
    eff_pairs = list(pairs)
    if add_m_plus_cation:
        # For any [M]+ spectrum, also test the closed-shell permanent cation window:
        # F_cat+ has mz = M_cat - m_e; structures.py files it under F_filed = F_cat - H
        # whose exact neutral mass is M_cat - m_H = mz - PROTON, identical to [M+H]+!
        for a, mz in pairs:
            if a == "[M]+":
                eff_pairs.append(("[M+H]+", mz))
    if not eff_pairs:
        return set()
    dec = precision_decimals if precision_decimals is not None else fstage.molecule_decimals([mz for _, mz in eff_pairs])
    wins = []
    for a, mz in eff_pairs:
        if a not in ADDUCTS:
            continue
        m0 = fstage.neutral_mass(mz, a)
        hw = fstage.half_width(mz, a, ppm=ppm, precision=True, decimals=dec)
        lo = max(0.0, m0 - hw)
        hi = min(decompose.TABLE_MAX, m0 + hw)
        if hi > lo and hi > 0.0 and lo < decompose.TABLE_MAX:
            wins.append((lo, hi))
    if not wins:
        return set()
    lo_arr = np.array([w[0] for w in wins], dtype=np.float64)
    hi_arr = np.array([w[1] for w in wins], dtype=np.float64)
    mlo, mhi = fstage.merge_windows(lo_arr, hi_arr)
    found: set[int] = set()
    for lo, hi in zip(mlo.tolist(), mhi.tolist()):
        c, _ = decompose.enumerate_window_masses(lo, hi, limits)
        if len(c) == 0:
            continue
        ks = rules.pack_keys(c)
        in_idx = frstage.member(index_fkeys, ks)
        for k in ks[in_idx]:
            found.add(int(k))
    return found


def analyze_dataset(
    name: str,
    spec_df: pd.DataFrame,
    ans_df: pd.DataFrame,
    *,
    mol_col: str,
    smiles_col: str,
    ppm: float,
    index_fkeys: np.ndarray,
    idx: Index,
    limits: np.ndarray,
    base_ranked_df: pd.DataFrame | None = None,
    precision_decimals: int | None = None,
) -> dict[str, Any]:
    _log(f"--- Analyzing {name} (N={len(ans_df)}, ppm={ppm}) ---")
    # Group spectra by molecule
    spec_by_mol: dict[str, list[tuple[str, float]]] = {}
    raw_adducts_by_mol: dict[str, list[str]] = {}
    for mid, raw_a, mz in zip(spec_df["molecule_id"].astype(str), spec_df["adduct"], spec_df["precursor_mz"]):
        na = norm_adduct(raw_a)
        raw_adducts_by_mol.setdefault(mid, []).append(str(na or raw_a))
        if na is not None and np.isfinite(mz):
            spec_by_mol.setdefault(mid, []).append((na, float(mz)))

    # Map baseline rank if provided
    base_rank_by_mol: dict[str, int | None] = {}
    base_top1_fk_by_mol: dict[str, int | None] = {}
    if base_ranked_df is not None:
        for mid, grp in base_ranked_df.groupby("molecule_id", sort=False):
            g = grp.sort_values("rank", kind="mergesort")
            base_top1_fk_by_mol[str(mid)] = int(g["formula_key"].iloc[0]) if len(g) else None
            base_rank_by_mol[str(mid)] = None  # filled with truth ckey below

    n_total = len(ans_df)
    n_has_m_plus = 0
    n_only_m_plus = 0
    n_perm_cation = 0
    n_zwitterion = 0
    n_perm_cation_with_m_plus = 0
    n_perm_cation_only_m_plus = 0
    n_perm_cation_raw_parity_fail = 0
    n_perm_cation_in_index = 0
    cation_classes: dict[str, int] = {}

    m_plus_base_formula_hits = 0
    m_plus_fix_formula_hits = 0
    m_plus_base_index_key_hits = 0
    m_plus_fix_index_key_hits = 0
    m_plus_recovered_details: list[dict[str, Any]] = []
    m_plus_still_missed_details: list[dict[str, Any]] = []
    bloat_extra_formulas: list[int] = []
    bloat_extra_isomers: list[int] = []
    bloat_base_formulas: list[int] = []
    bloat_base_isomers: list[int] = []

    # Pre-index ranked keys for fast lookup if base_ranked_df provided
    ranked_keys_by_mol: dict[str, dict[str, int]] = {}
    if base_ranked_df is not None:
        for mid, k, rnk in zip(base_ranked_df["molecule_id"].astype(str), base_ranked_df["key"].astype(str), base_ranked_df["rank"].astype(int)):
            d = ranked_keys_by_mol.setdefault(mid, {})
            if k not in d or rnk < d[k]:
                d[k] = rnk

    for _, row in ans_df.iterrows():
        mid = str(row[mol_col])
        smi = str(row[smiles_col])
        info = _classify_smiles(smi)
        cclass = info["cation_class"]
        cation_classes[cclass] = cation_classes.get(cclass, 0) + 1

        pairs = spec_by_mol.get(mid, [])
        adducts = [a for a, _ in pairs]
        has_m_plus = "[M]+" in adducts
        only_m_plus = bool(adducts) and all(a == "[M]+" for a in adducts)

        if has_m_plus:
            n_has_m_plus += 1
        if only_m_plus:
            n_only_m_plus += 1
        if info["q"] > 0:
            n_perm_cation += 1
            if not info["raw_parity_ok"]:
                n_perm_cation_raw_parity_fail += 1
            if has_m_plus:
                n_perm_cation_with_m_plus += 1
            if only_m_plus:
                n_perm_cation_only_m_plus += 1
            if info["filed_fk"] != 0 and frstage.member(index_fkeys, np.array([info["filed_fk"]], dtype=np.uint64))[0]:
                # Also verify competition_key is in index under filed_fk
                a_i, b_i = idx.span(info["filed_fk"])
                if b_i > a_i and info["ckey"] and info["ckey"] in set(idx.table.slice(a_i, b_i - a_i).column("key").to_pylist()):
                    n_perm_cation_in_index += 1
        if info["is_zwitterion"]:
            n_zwitterion += 1

        if not has_m_plus:
            continue

        # Evaluate formula recall and bloat for [M]+ molecules
        fk_base = _enumerate_fkeys_in_windows(
            pairs, ppm=ppm, limits=limits, index_fkeys=index_fkeys, add_m_plus_cation=False, precision_decimals=precision_decimals,
        )
        fk_fix = _enumerate_fkeys_in_windows(
            pairs, ppm=ppm, limits=limits, index_fkeys=index_fkeys, add_m_plus_cation=True, precision_decimals=precision_decimals,
        )
        extra_fks = fk_fix - fk_base
        bloat_base_formulas.append(len(fk_base))
        bloat_extra_formulas.append(len(extra_fks))

        def _count_isomers(fks: set[int]) -> int:
            tot = 0
            for fk in fks:
                a, b = idx.span(fk)
                tot += (b - a)
            return tot

        n_iso_base = _count_isomers(fk_base)
        n_iso_extra = _count_isomers(extra_fks)
        bloat_base_isomers.append(n_iso_base)
        bloat_extra_isomers.append(n_iso_extra)

        filed_fk = info["filed_fk"]
        ckey = info["ckey"]
        in_base_f = filed_fk != 0 and filed_fk in fk_base
        in_fix_f = filed_fk != 0 and filed_fk in fk_fix
        in_idx_key = False
        if filed_fk != 0 and ckey:
            a_i, b_i = idx.span(filed_fk)
            in_idx_key = b_i > a_i and ckey in set(idx.table.slice(a_i, b_i - a_i).column("key").to_pylist())

        if in_base_f:
            m_plus_base_formula_hits += 1
            if in_idx_key:
                m_plus_base_index_key_hits += 1
        if in_fix_f:
            m_plus_fix_formula_hits += 1
            if in_idx_key:
                m_plus_fix_index_key_hits += 1

        if in_fix_f and not in_base_f:
            m_plus_recovered_details.append({
                "molecule_id": mid,
                "adducts": sorted(set(adducts)),
                "only_m_plus": only_m_plus,
                "smiles": smi,
                "q": info["q"],
                "cation_class": cclass,
                "raw_formula": info["raw_formula"],
                "filed_formula": rules.formula_strings(rules.unpack_keys([filed_fk]))[0],
                "in_index_exact_key": in_idx_key,
                "base_ranked_rank": ranked_keys_by_mol.get(mid, {}).get(ckey) if base_ranked_df is not None else None,
                "extra_formulas": len(extra_fks),
                "extra_isomers": n_iso_extra,
            })
        elif not in_fix_f and info["q"] > 0:
            m_plus_still_missed_details.append({
                "molecule_id": mid,
                "adducts": sorted(set(adducts)),
                "q": info["q"],
                "cation_class": cclass,
                "raw_formula": info["raw_formula"],
                "filed_drop": info["filed_drop"],
                "in_index_exact_key": in_idx_key,
            })

    res = {
        "dataset": name,
        "n_molecules": n_total,
        "ppm": ppm,
        "n_has_m_plus": n_has_m_plus,
        "n_only_m_plus": n_only_m_plus,
        "n_perm_cation": n_perm_cation,
        "n_zwitterion": n_zwitterion,
        "n_perm_cation_raw_parity_fail": n_perm_cation_raw_parity_fail,
        "n_perm_cation_with_m_plus": n_perm_cation_with_m_plus,
        "n_perm_cation_only_m_plus": n_perm_cation_only_m_plus,
        "n_perm_cation_in_index": n_perm_cation_in_index,
        "cation_classes": cation_classes,
        "m_plus_subset": {
            "n_mols": n_has_m_plus,
            "base_formula_hits": m_plus_base_formula_hits,
            "fix_formula_hits": m_plus_fix_formula_hits,
            "recovered_formula_hits": m_plus_fix_formula_hits - m_plus_base_formula_hits,
            "base_index_key_hits": m_plus_base_index_key_hits,
            "fix_index_key_hits": m_plus_fix_index_key_hits,
            "recovered_index_key_hits": m_plus_fix_index_key_hits - m_plus_base_index_key_hits,
            "mean_base_formulas": round(float(np.mean(bloat_base_formulas)), 2) if bloat_base_formulas else 0.0,
            "mean_extra_formulas": round(float(np.mean(bloat_extra_formulas)), 2) if bloat_extra_formulas else 0.0,
            "median_extra_formulas": round(float(np.median(bloat_extra_formulas)), 2) if bloat_extra_formulas else 0.0,
            "mean_base_isomers": round(float(np.mean(bloat_base_isomers)), 1) if bloat_base_isomers else 0.0,
            "mean_extra_isomers": round(float(np.mean(bloat_extra_isomers)), 1) if bloat_extra_isomers else 0.0,
            "recovered_details": m_plus_recovered_details,
            "still_missed_perm_cations": m_plus_still_missed_details,
        },
    }
    _log(
        f"  {name}: N={n_total}, [M]+={n_has_m_plus} (only[M]+={n_only_m_plus}), perm_cat={n_perm_cation} "
        f"(with [M]+={n_perm_cation_with_m_plus}, parity_fail={n_perm_cation_raw_parity_fail}), "
        f"zwit={n_zwitterion} | recovered: formula=+{res['m_plus_subset']['recovered_formula_hits']}, "
        f"exact_key=+{res['m_plus_subset']['recovered_index_key_hits']} | "
        f"mean_extra_f={res['m_plus_subset']['mean_extra_formulas']}, mean_extra_iso={res['m_plus_subset']['mean_extra_isomers']}"
    )
    return res


def check_dev04_regression(
    dev_results: dict[str, Any],
    idx: Index,
    index_fkeys: np.ndarray,
    limits: np.ndarray,
) -> dict[str, Any]:
    """Check whether adding [M]+ closed-shell cation formulas regresses ANY currently-solved [M]+ molecule on dev04.

    Uses formula_rank (window5_prior_ppm) to compare the LLR of newly added F_cat - H formulas against
    the true formula's LLR for every currently-solved [M]+ molecule in dev04.
    """
    _log("--- Checking dev04 [M]+ regression via formula_rank (window5_prior_ppm) ---")
    eval_idx = json.loads(EVAL_INDEX.read_text(encoding="utf-8"))["datasets"]
    cdir = DC.resolve_cube_dir()
    _, molecules, _, _ = DC.load_cube(cdir, channels=[])
    fold_ok = set(molecules.loc[molecules["fold"].astype(str).isin({"0", "1", "2", "3", "4"}), "molecule_id"].astype(str))
    fr_cfg = frstage.MODE_PRESETS["window5_prior_ppm"]

    n_checked = 0
    n_extra_beats_true = 0
    details: list[dict[str, Any]] = []

    for ds in DEV_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)
        spec_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        ans_p = Path(eval_idx[ds]["answers"])
        spec_df = pq.read_table(spec_p).to_pandas()
        ans_df = pq.read_table(ans_p).to_pandas()
        ans_df = ans_df[ans_df["case_id"].astype(str).isin(fold_ok)].copy()

        spec_by_mol: dict[str, pd.DataFrame] = {str(m): g for m, g in spec_df.groupby("molecule_id", sort=False)}
        for _, row in ans_df.iterrows():
            mid = str(row["case_id"])
            g = spec_by_mol.get(mid)
            if g is None or g.empty:
                continue
            pairs = [(norm_adduct(a), float(mz)) for a, mz in zip(g["adduct"], g["precursor_mz"]) if norm_adduct(a) is not None and np.isfinite(mz)]
            if not any(a == "[M]+" for a, _ in pairs):
                continue
            info = _classify_smiles(str(row["answer_smiles"]))
            filed_fk = info["filed_fk"]
            fk_base = _enumerate_fkeys_in_windows(pairs, ppm=15.0, limits=limits, index_fkeys=index_fkeys, add_m_plus_cation=False)
            fk_fix = _enumerate_fkeys_in_windows(pairs, ppm=15.0, limits=limits, index_fkeys=index_fkeys, add_m_plus_cation=True)
            extra_fks = fk_fix - fk_base
            if not (filed_fk in fk_base and extra_fks):
                continue
            n_checked += 1
            # Score true formula + all extra formulas with formula_rank window5_prior_ppm
            all_fks = np.array([filed_fk] + sorted(extra_fks), dtype=np.uint64)
            counts = rules.unpack_keys(all_fks)
            usable = fspec.spectra_of_specs(
                zip(
                    g["ms2_mzs"].tolist(),
                    g["ms2_normalized_intensities"].tolist(),
                    g["precursor_mz"].to_numpy(dtype=np.float64).tolist(),
                    g["adduct"].tolist(),
                )
            )
            if not usable:
                continue
            sc = fscore.formula_scores(
                counts, usable,
                window=fr_cfg["chance_window"],
                prior=fr_cfg["density_prior"],
            )
            llrs = np.asarray(sc[:, fscore.SCORES.index("llr")], dtype=np.float64)
            true_llr = float(llrs[0]) if np.isfinite(llrs[0]) else -1e9
            best_extra_llr = float(np.nanmax(llrs[1:])) if np.any(np.isfinite(llrs[1:])) else -1e9
            beats = bool(best_extra_llr > true_llr)
            if beats:
                n_extra_beats_true += 1
            details.append({
                "dataset": ds,
                "molecule_id": mid,
                "true_llr": round(true_llr, 4),
                "best_extra_llr": round(best_extra_llr, 4),
                "extra_beats_true": beats,
                "n_extra_formulas": len(extra_fks),
            })

    _log(f"  dev04 [M]+ regression check: checked={n_checked}, extra_beats_true_llr={n_extra_beats_true}")
    return {
        "n_currently_solved_m_plus_checked": n_checked,
        "n_extra_beats_true_llr": n_extra_beats_true,
        "details": details,
    }


def main() -> int:
    t0 = time.time()
    idx = Index(INPUTS / "formula_to_isomer/index")
    index_fkeys = frstage.read_keys(INPUTS / "formula_to_isomer/index/formula_keys.npy")
    limits = decompose.limits_for(fstage.ELEMENT_SET)
    excl_t1 = {line.strip() for line in FINAL_SLICE.read_text(encoding="utf-8").splitlines() if line.strip()}

    results: dict[str, Any] = {"schema_version": "w9e_52/v1", "benchmarks": {}, "dev04": {}}

    # 1. Tier 1 (excluding final_slice_t1.txt)
    t1_q = pq.read_table(BENCH_DIR / "tier1_queries.parquet", columns=["molecule_id", "adduct", "precursor_mz"]).to_pandas()
    t1_a = pq.read_table(BENCH_DIR / "tier1_answers.parquet", columns=["molecule_id", "smiles", "molecular_formula"]).to_pandas()
    t1_a = t1_a[~t1_a["molecule_id"].astype(str).isin(excl_t1)].copy()
    t1_q = t1_q[t1_q["molecule_id"].astype(str).isin(set(t1_a["molecule_id"].astype(str)))].copy()
    results["benchmarks"]["tier1_dev"] = analyze_dataset(
        "tier1_dev", t1_q, t1_a, mol_col="molecule_id", smiles_col="smiles",
        ppm=15.0, index_fkeys=index_fkeys, idx=idx, limits=limits,
    )

    # 2. Tier 2
    t2_q = pq.read_table(BENCH_DIR / "tier2_queries.parquet", columns=["molecule_id", "adduct", "precursor_mz"]).to_pandas()
    t2_a = pq.read_table(BENCH_DIR / "tier2_answers.parquet", columns=["molecule_id", "smiles", "molecular_formula"]).to_pandas()
    results["benchmarks"]["tier2"] = analyze_dataset(
        "tier2", t2_q, t2_a, mol_col="molecule_id", smiles_col="smiles",
        ppm=15.0, index_fkeys=index_fkeys, idx=idx, limits=limits,
    )

    # 3. dev04 datasets (folds 0-4, NEVER CASMI)
    eval_idx = json.loads(EVAL_INDEX.read_text(encoding="utf-8"))["datasets"]
    cdir = DC.resolve_cube_dir()
    _, molecules, _, _ = DC.load_cube(cdir, channels=[])
    fold_ok = set(molecules.loc[molecules["fold"].astype(str).isin({"0", "1", "2", "3", "4"}), "molecule_id"].astype(str))
    base_dirs = FB.resolve_baseline_dirs("wave_d_s4_t1a", list(DEV_DATASETS), ["noref"])

    tot_dev = {"n_molecules": 0, "n_has_m_plus": 0, "n_perm_cation": 0, "n_perm_cation_with_m_plus": 0, "recovered_formula": 0, "recovered_key": 0}
    for ds in DEV_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)
        spec_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        ans_p = Path(eval_idx[ds]["answers"])
        spec_df = pq.read_table(spec_p, columns=["molecule_id", "adduct", "precursor_mz"]).to_pandas()
        ans_df = pq.read_table(ans_p, columns=["case_id", "answer_smiles", "formula", "formal_charge"]).to_pandas()
        ans_df = ans_df[ans_df["case_id"].astype(str).isin(fold_ok)].copy()
        spec_df = spec_df[spec_df["molecule_id"].astype(str).isin(set(ans_df["case_id"].astype(str)))].copy()
        rk_df = pq.read_table(base_dirs[(ds, "noref")] / "ranked.parquet", columns=["molecule_id", "key", "formula_key", "rank"]).to_pandas()
        r = analyze_dataset(
            ds, spec_df, ans_df, mol_col="case_id", smiles_col="answer_smiles",
            ppm=15.0, index_fkeys=index_fkeys, idx=idx, limits=limits, base_ranked_df=rk_df,
        )
        results["dev04"][ds] = r
        tot_dev["n_molecules"] += r["n_molecules"]
        tot_dev["n_has_m_plus"] += r["n_has_m_plus"]
        tot_dev["n_perm_cation"] += r["n_perm_cation"]
        tot_dev["n_perm_cation_with_m_plus"] += r["n_perm_cation_with_m_plus"]
        tot_dev["recovered_formula"] += r["m_plus_subset"]["recovered_formula_hits"]
        tot_dev["recovered_key"] += r["m_plus_subset"]["recovered_index_key_hits"]

    results["dev04_totals"] = tot_dev
    results["dev04_regression_check"] = check_dev04_regression(results["dev04"], idx, index_fkeys, limits)
    results["elapsed_seconds"] = round(time.time() - t0, 1)

    out_p = HERE / "52_cation_parity_report.json"
    DC._atomic_write_json(out_p, results)
    _log(f"Wrote {out_p} in {results['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
