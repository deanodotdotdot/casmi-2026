"""Task 2A: W9-E #51b Follow-up Audit (0-CU CPU, zero CASMI reads).

1. Audits Condition A unmasked trigger rate (`n_triggers_A`) on ALL 3,370 dev04 molecules
   (enveda, timsbench, public_np, gnps; noref & twins) for:
   - shipped baseline: `min_mass=400.0, min_modcos=0.65`
   - extension grid: `min_mass=350.0, min_modcos in [0.65, 0.68, 0.70, 0.72, 0.75]`
   - strictly requires `n_triggers_A == 0` across all 3,370 unmasked dev04 molecules.
2. Audits Condition A and Condition B `wrong_formula` cases on `enveda_0_4` (2 Cond A / 9 Cond B)
   and all `np_0_4` (1,029 mols), explaining whether `#51b` rescues any of them and why.
3. Measures Condition C (strict Leave-Formula-Out) exact-formula Top-1/Top-2 and Stage-1 IK14
   recall (`vnp1` + `glyco_recomb`) on `np_0_4` in `350..400 Da`, `> 400 Da`, and `> 350 Da`
   across `min_modcos in [0.65, 0.68, 0.70, 0.72, 0.75]` and piecewise (`>400@0.65 + 350..400@0.72`).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from clean.adducts import ADDUCTS, norm_adduct
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.formula import rules, stage as fstage
from pipeline.formula_rank import score as fscore, spectra as fspec, stage as frstage
from pipeline.formula_to_isomer import glyco_recomb as GR
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import deep_reach_stage as DRS
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS

OUT_DIR = Path(__file__).resolve().parent
E180_PATH = INPUTS / "isomer_rank/e180_only_keys.npy"
ALL_DEV_DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress")
NP_DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
MODES = ("noref", "twins")
MODCOS_GRID = (0.65, 0.68, 0.70, 0.72, 0.75)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _load_e180() -> set[str]:
    arr = np.load(E180_PATH, allow_pickle=False)
    return {k.decode("ascii") if isinstance(k, (bytes, np.bytes_)) else str(k) for k in arr}


def _compute_windows_and_specs(
    spectra_path: Path,
    mids: list[str],
    *,
    ppm: float = 15.0,
    timstof_offset: float = 1.45,
) -> tuple[dict[str, float], dict[str, list[tuple[float, float]]], dict[str, list[Any]]]:
    mol_set = set(mids)
    schema_names = set(pq.read_schema(spectra_path).names)
    read_cols = ["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    has_inst = "instrument_type" in schema_names
    if has_inst:
        read_cols.append("instrument_type")
    spec_df = pq.read_table(spectra_path, columns=read_cols).to_pandas()
    spec_df = spec_df[spec_df["molecule_id"].astype(str).isin(mol_set)]

    consensus_by_mol: dict[str, float] = {}
    windows_by_mol: dict[str, list[tuple[float, float]]] = {}
    usable_by_mol: dict[str, list[Any]] = {}

    for mid, g in spec_df.groupby("molecule_id", sort=False):
        mid_s = str(mid)
        pairs: list[tuple[str, float, float]] = []
        norm_specs = []
        insts = g["instrument_type"].tolist() if has_inst else [""] * len(g)
        for raw_a, mz, inst, mzs_r, its_r in zip(
            g["adduct"].tolist(),
            g["precursor_mz"].to_numpy(dtype=np.float64).tolist(),
            insts,
            g["ms2_mzs"].tolist(),
            g["ms2_normalized_intensities"].tolist(),
        ):
            na = norm_adduct(raw_a)
            if na is not None:
                norm_specs.append((mzs_r, its_r, mz, na))
                if na in ADDUCTS and mz is not None and math.isfinite(float(mz)):
                    mz_raw = float(mz)
                    is_tims = "timstof" in str(inst or "").lower()
                    mz_eff = mz_raw / (1.0 + timstof_offset * 1e-6) if (is_tims and timstof_offset != 0.0) else mz_raw
                    pairs.append((na, mz_eff, mz_raw))
        usable_by_mol[mid_s] = fspec.spectra_of_specs(norm_specs)
        if not pairs:
            continue
        masses = [fstage.neutral_mass(mz_eff, a) for a, mz_eff, _ in pairs]
        consensus = float(np.median(masses))
        consensus_by_mol[mid_s] = consensus
        dec = fstage.molecule_decimals([mz_raw for _, _, mz_raw in pairs])
        wins: list[tuple[float, float]] = []
        for a, mz_eff, _ in pairs:
            m0 = fstage.neutral_mass(mz_eff, a)
            hw = fstage.half_width(mz_eff, a, ppm=ppm, precision=True, decimals=dec)
            lo, hi = max(0.0, m0 - hw), m0 + hw
            if hi > lo:
                wins.append((lo, hi))
        if wins:
            lo_arr = np.array([w[0] for w in wins], dtype=np.float64)
            hi_arr = np.array([w[1] for w in wins], dtype=np.float64)
            mlo, mhi = fstage.merge_windows(lo_arr, hi_arr)
            windows_by_mol[mid_s] = list(zip(mlo.tolist(), mhi.tolist()))
    return consensus_by_mol, windows_by_mol, usable_by_mol


def _score_fks_llr(
    fks: list[int],
    usable: list[Any],
    consensus: float,
    sc_cfg: dict[str, Any],
) -> np.ndarray:
    if not fks or not usable:
        return np.full(len(fks), np.nan, dtype=np.float64)
    llr_idx = fscore.SCORES.index("llr")
    counts = rules.unpack_keys(np.array(fks, dtype=np.uint64))
    sc = fscore.formula_scores(
        counts, usable, window=sc_cfg["chance_window"], prior=sc_cfg["density_prior"],
    )
    llrs = np.asarray(sc[:, llr_idx], dtype=np.float64)
    if float(sc_cfg["ppm_penalty_slope"]) > 0.0 and float(sc_cfg["ppm_penalty_cap"]) > 0.0:
        ppm_dev = (rules.mass_of(counts) - consensus) / consensus * 1e6
        pen = frstage.ppm_penalty(
            ppm_dev, sc_cfg["ppm_penalty_free"], sc_cfg["ppm_penalty_slope"], sc_cfg["ppm_penalty_cap"],
        )
        llrs = llrs - pen
    return llrs


def main() -> None:
    t0 = time.time()
    cdir = DC.resolve_cube_dir()
    _, molecules, base, _ = DC.load_cube(cdir, channels=[])
    dev_mols_df = molecules[molecules["fold"].astype(str).isin({"0", "1", "2", "3", "4"})].copy()
    truth = J._load_truth_keys(list(ALL_DEV_DATASETS), base=base)

    idx = Index(INPUTS / "formula_to_isomer/index")
    ref = Reference(INPUTS / "isomer_rank/reference")
    e180 = _load_e180()
    pidx = VNG.RefParentIndex(idx, ref, np_only=False, exclude_keys=e180)
    _log(f"Loaded dev04 ({len(dev_mols_df)} mols), RefParentIndex (e180-excl): {pidx.n_parents} parents")

    glyco_deltas = tuple(sorted({r.delta for r in GR.CONJUGATE_REACTIONS}))
    all_deltas = list(dict.fromkeys(list(VNG.UNIQUE_DELTAS) + list(glyco_deltas)))
    sc_cfg = frstage.resolve_scorer_options("window5_prior_ppm", None, None, None, None, None)
    idx_fkeys_set = set(int(k) for k in idx.keys.tolist())

    # Load ground-truth formula keys from answers.parquet
    ans_fk_by_mol: dict[str, int] = {}
    ans_mass_by_mol: dict[str, float] = {}
    ans_formula_by_mol: dict[str, str] = {}
    for ds in ALL_DEV_DATASETS:
        ans_path = sorted((INPUTS / "evaluation" / ds).glob("*/answers.parquet"))[-1]
        adf = pq.read_table(ans_path, columns=["case_id", "answer_smiles", "formula", "exact_mass"]).to_pandas()
        for r in adf.itertuples(index=False):
            mid = str(r.case_id)
            ans_mass_by_mol[mid] = float(r.exact_mass)
            ans_formula_by_mol[mid] = str(r.formula)
            from rdkit import Chem
            m = Chem.MolFromSmiles(str(r.answer_smiles))
            if m is not None:
                c = VNG._mol_neutral_counts(m)
                if c is not None and rules.valid(c.reshape(1, -1))[0]:
                    ans_fk_by_mol[mid] = int(rules.pack_keys(c.reshape(1, -1))[0])

    # Load known candidate formulas & formula_llr_fix3 from base_candidates.parquet
    cand_df = pq.read_table(
        cdir / "base_candidates.parquet",
        columns=["molecule_id", "key", "formula_key", "formula_rank", "formula_llr_fix3", "is_answer"],
    ).to_pandas()
    cand_df["molecule_id"] = cand_df["molecule_id"].astype(str)
    known_fks_by_mol: dict[str, list[int]] = {}
    best_known_llr_cube: dict[str, float] = {}
    top2_condA_cube: dict[str, list[int]] = {}
    top2_condB_cube: dict[str, list[int]] = {}
    for mid, g in cand_df.groupby("molecule_id", sort=False):
        mid_s = str(mid)
        fks_u = [int(x) for x in np.unique(g["formula_key"].to_numpy(dtype=np.uint64)).tolist()]
        known_fks_by_mol[mid_s] = fks_u
        f_per = g.groupby("formula_key", sort=False)["formula_llr_fix3"].first()
        best_known_llr_cube[mid_s] = float(f_per.max()) if len(f_per) else -1e9
        g_rank = g.groupby("formula_key", sort=False)["formula_rank"].min().sort_values()
        top2_condA_cube[mid_s] = [int(x) for x in g_rank.index[:2]]
        g_b = g[~g["is_answer"].astype(bool)]
        if not g_b.empty:
            gb_rank = g_b.groupby("formula_key", sort=False)["formula_rank"].min().sort_values()
            top2_condB_cube[mid_s] = [int(x) for x in gb_rank.index[:2]]
        else:
            top2_condB_cube[mid_s] = []

    # -----------------------------------------------------------------------
    # Part 1: Condition A unmasked trigger audit on ALL 3,370 dev04 molecules
    # -----------------------------------------------------------------------
    _log("=== Part 1: Condition A unmasked trigger audit (all 3,370 dev04 mols) ===")
    condA_triggers: dict[str, dict[str, Any]] = {}
    for mode in MODES:
        condA_triggers[mode] = {
            "base_400_mc65": {"n_triggered": 0, "n_proposed_any": 0, "by_ds": {}, "triggered_mols": []},
        }
        for mc in MODCOS_GRID:
            condA_triggers[mode][f"ext_350_mc{int(round(mc*100))}"] = {
                "n_triggered": 0, "n_proposed_any": 0, "by_ds": {}, "triggered_mols": [],
            }
            condA_triggers[mode][f"band_350_400_mc{int(round(mc*100))}"] = {
                "n_triggered": 0, "n_proposed_any": 0, "by_ds": {}, "triggered_mols": [],
            }

    wrong_formula_audit: dict[str, Any] = {}
    condC_rows: list[dict[str, Any]] = []

    for ds in ALL_DEV_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)
        mids = sorted(dev_mols_df.loc[dev_mols_df["dataset"].astype(str) == ds, "molecule_id"].astype(str).tolist())
        er = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        spec_path = er / "spectra/spectra.parquet"
        flat_spec = VNS.load_flat_spectra(spec_path, mids)
        cons_map, win_map, usable_map = _compute_windows_and_specs(spec_path, mids)
        del_map = {m: set(truth.get(m, set())) for m in mids}

        # Compute exact apples-to-apples best_known_llr under window5_prior_ppm for all molecules > 350 Da
        best_known_llr_w5: dict[str, float] = {}
        top2_w5_condA: dict[str, list[int]] = {}
        top2_w5_condB: dict[str, list[int]] = {}
        for mid in mids:
            cons = cons_map.get(mid, 0.0)
            kfks = known_fks_by_mol.get(mid, [])
            usable = usable_map.get(mid, [])
            if kfks and usable and cons > 0.0:
                llrs = _score_fks_llr(kfks, usable, cons, sc_cfg)
                fin = llrs[np.isfinite(llrs)]
                best_known_llr_w5[mid] = float(fin.max()) if len(fin) else -1e9
                order = np.argsort(-np.where(np.isfinite(llrs), llrs, -1e9))
                top2_w5_condA[mid] = [kfks[int(i)] for i in order[:2]]
            else:
                best_known_llr_w5[mid] = best_known_llr_cube.get(mid, -1e9)
                top2_w5_condA[mid] = top2_condA_cube.get(mid, [])
            top2_w5_condB[mid] = top2_condB_cube.get(mid, [])

        # Windows for all > 350 Da molecules
        win_gt350 = {m: win_map[m] for m in mids if m in win_map and cons_map.get(m, 0.0) > 350.0}

        for mode in MODES:
            hidden, _ = read_hide(er / f"hide_{mode}.parquet", mids, ref)
            # Run propose_novel_formulas ONCE at min_modcos=0.65 (superset for 0.65..0.75!)
            prop65 = VNG.propose_novel_formulas(
                mids,
                win_gt350,
                flat_spec,
                ref,
                pidx,
                known_formula_keys=idx.keys,
                hidden=hidden,
                excluded_parent_keys_by_mol=None,  # Condition A: unmasked (only hide_noref/hide_twins)
                deltas=all_deltas,
                min_modcos=0.65,
                min_matched_peaks=2,
            )
            # Score all proposed formulas once
            prop_llrs: dict[str, dict[int, tuple[float, float]]] = {}  # mid -> fk -> (llr, max_modcos)
            for mid, pdict in prop65.items():
                if not pdict:
                    continue
                fks = sorted(pdict.keys())
                llrs = _score_fks_llr(fks, usable_map.get(mid, []), cons_map[mid], sc_cfg)
                prop_llrs[mid] = {
                    fk: (float(lv), float(pdict[fk]["max_modcos"]))
                    for fk, lv in zip(fks, llrs.tolist())
                    if math.isfinite(lv)
                }

            # Evaluate each config on Cond A
            def _record_cfg(cfg_name: str, min_m: float, max_m: float, min_mc: float) -> None:
                n_trig = 0
                n_prop = 0
                trigs = []
                for mid in mids:
                    cons = cons_map.get(mid, 0.0)
                    if not (min_m < cons <= max_m):
                        continue
                    p_m = prop_llrs.get(mid, {})
                    filt = {fk: (lv, mc) for fk, (lv, mc) in p_m.items() if mc >= min_mc}
                    if not filt:
                        continue
                    n_prop += 1
                    n_kf = len(known_fks_by_mol.get(mid, ()))
                    bk_llr = best_known_llr_w5.get(mid, -1e9)
                    best_fk, (best_lv, best_mc) = max(filt.items(), key=lambda kv: (kv[1][0], kv[1][1]))
                    if n_kf == 0 or best_lv > bk_llr:
                        n_trig += 1
                        trigs.append({
                            "dataset": ds,
                            "molecule_id": mid,
                            "consensus_mass": round(cons, 3),
                            "n_known_formulas": n_kf,
                            "best_known_llr": round(bk_llr, 4),
                            "novel_llr": round(best_lv, 4),
                            "novel_modcos": round(best_mc, 4),
                            "novel_fk": int(best_fk),
                            "matches_true_fk": int(best_fk) == ans_fk_by_mol.get(mid, -1),
                        })
                rec = condA_triggers[mode][cfg_name]
                rec["n_triggered"] += n_trig
                rec["n_proposed_any"] += n_prop
                rec["by_ds"][ds] = {"n_mols": len(mids), "n_proposed": n_prop, "n_triggered": n_trig}
                rec["triggered_mols"].extend(trigs)

            _record_cfg("base_400_mc65", 400.0, 1e9, 0.65)
            for mc in MODCOS_GRID:
                _record_cfg(f"ext_350_mc{int(round(mc*100))}", 350.0, 1e9, mc)
                _record_cfg(f"band_350_400_mc{int(round(mc*100))}", 350.0, 400.0, mc)

            # Part 2: wrong_formula audit on NP datasets (noref)
            if mode == "noref" and ds in NP_DATASETS:
                wf_A = []
                wf_B = []
                for mid in mids:
                    tfk = ans_fk_by_mol.get(mid, -1)
                    in_idx = tfk in idx_fkeys_set
                    cons = cons_map.get(mid, 0.0)
                    t_mass = ans_mass_by_mol.get(mid, 0.0)
                    in_A_cube = tfk in top2_condA_cube.get(mid, [])
                    in_B_cube = tfk in top2_condB_cube.get(mid, [])
                    in_A_w5 = tfk in top2_w5_condA.get(mid, [])
                    in_any_known = tfk in known_fks_by_mol.get(mid, [])
                    p_m = prop_llrs.get(mid, {})
                    rescued_400 = tfk in p_m and cons > 400.0
                    rescued_350 = tfk in p_m and cons > 350.0
                    if not in_A_cube:
                        wf_A.append({
                            "molecule_id": mid,
                            "formula": ans_formula_by_mol.get(mid, ""),
                            "exact_mass": round(t_mass, 3),
                            "consensus_mass": round(cons, 3),
                            "true_fk_in_index": in_idx,
                            "true_fk_in_known_cands": in_any_known,
                            "in_w5_top2": in_A_w5,
                            "rescued_by_51b_400": rescued_400,
                            "rescued_by_51b_350": rescued_350,
                        })
                    if not in_B_cube:
                        wf_B.append({
                            "molecule_id": mid,
                            "formula": ans_formula_by_mol.get(mid, ""),
                            "exact_mass": round(t_mass, 3),
                            "consensus_mass": round(cons, 3),
                            "true_fk_in_index": in_idx,
                            "true_fk_in_known_cands": in_any_known,
                            "in_w5_top2": in_A_w5,
                            "rescued_by_51b_400": rescued_400,
                            "rescued_by_51b_350": rescued_350,
                        })
                wrong_formula_audit[ds] = {
                    "n_mols": len(mids),
                    "n_wrong_formula_condA_cube": len(wf_A),
                    "n_wrong_formula_condB_cube": len(wf_B),
                    "n_wf_condA_true_fk_in_index": sum(1 for x in wf_A if x["true_fk_in_index"]),
                    "n_wf_condB_true_fk_in_index": sum(1 for x in wf_B if x["true_fk_in_index"]),
                    "n_wf_condA_rescued_51b_400": sum(1 for x in wf_A if x["rescued_by_51b_400"]),
                    "n_wf_condA_rescued_51b_350": sum(1 for x in wf_A if x["rescued_by_51b_350"]),
                    "n_wf_condB_rescued_51b_400": sum(1 for x in wf_B if x["rescued_by_51b_400"]),
                    "n_wf_condB_rescued_51b_350": sum(1 for x in wf_B if x["rescued_by_51b_350"]),
                    "condA_cases": wf_A if ds == "enveda_natural_products" else wf_A[:10],
                    "condB_cases": wf_B if ds == "enveda_natural_products" else wf_B[:10],
                }

        # -------------------------------------------------------------------
        # Part 3: Condition C (Leave-Formula-Out) on NP datasets (> 350 Da, noref)
        # -------------------------------------------------------------------
        if ds in NP_DATASETS:
            hidden_noref, _ = read_hide(er / "hide_noref.parquet", mids, ref)
            # In Condition C, true formula is masked from known_formula_keys (so we pass idx.keys minus nothing globally,
            # and handle per-mol masking cleanly by calling VNG.propose_novel_formulas with known_formula_keys=None
            # then filtering out `fk in idx_fkeys_set and fk != true_fk` and excluding same-formula parents!).
            # Even cleaner: use exact Leave-Formula-Out helper matching run_51b_novel_formula_condc.py!
            from pipeline.results.track2_w9e_formula_reach import run_51b_novel_formula_condc as R51B
            gt350_mids = [m for m in mids if cons_map.get(m, 0.0) > 350.0 and m in win_map and m in ans_fk_by_mol]
            masked_fk = {m: ans_fk_by_mol[m] for m in gt350_mids}
            prop_c = R51B._propose_novel_formulas_for_dataset(
                mids,
                win_gt350,
                flat_spec,
                ref,
                pidx,
                hidden=hidden_noref,
                excl_keys_by_mol=del_map,
                masked_fk_by_mol=masked_fk,
                index_fkeys_set=idx_fkeys_set,
                deltas=all_deltas,
                min_modcos=0.65,
                min_matched=2,
            )
            # For Stage-1 IK14 check on molecules where true_fk is in top-2 novel formulas
            top2_fks_by_mc: dict[float, dict[str, list[int]]] = {mc: {} for mc in MODCOS_GRID}
            for mid in gt350_mids:
                pdict = prop_c.get(mid, {})
                tfk = masked_fk[mid]
                cons = cons_map[mid]
                usable = usable_map.get(mid, [])
                fks_all = sorted(pdict.keys())
                llrs_all = _score_fks_llr(fks_all, usable, cons, sc_cfg) if fks_all else np.zeros(0)
                fk_to_llr = {fk: float(lv) for fk, lv in zip(fks_all, llrs_all.tolist()) if math.isfinite(lv)}

                row: dict[str, Any] = {
                    "dataset": ds,
                    "molecule_id": mid,
                    "consensus_mass": round(cons, 3),
                    "band": "350_400" if cons <= 400.0 else "gt400",
                    "true_fk": tfk,
                }
                for mc in MODCOS_GRID:
                    cands = [
                        (fk_to_llr[fk], float(pdict[fk]["max_modcos"]), fk)
                        for fk in fks_all
                        if fk in fk_to_llr and float(pdict[fk]["max_modcos"]) >= mc
                    ]
                    cands.sort(key=lambda x: (-x[0], -x[1], x[2]))
                    t2 = [x[2] for x in cands[:2]]
                    top2_fks_by_mc[mc][mid] = t2
                    k_mc = f"mc{int(round(mc*100))}"
                    row[f"top1_{k_mc}"] = len(t2) >= 1 and t2[0] == tfk
                    row[f"top2_{k_mc}"] = tfk in t2
                condC_rows.append(row)

            # Run Stage-1 (vnp1 + glyco) ONCE on union of top2_fks at mc65 (since mc>=65 is superset)
            tf_union = {m: top2_fks_by_mc[0.65].get(m, []) for m in mids}
            p1, _ = VNG.find_grounded_parents(
                mids, tf_union, flat_spec, ref, pidx,
                hidden=hidden_noref, excluded_parent_keys_by_mol=del_map,
                max_parents_per_mol=12, min_modcos=0.65, min_matched_peaks=2,
            )
            v1, _ = VNG.generate_grounded_virtual_candidates(
                p1, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=32, processes=4,
            )
            gp, _ = GR.find_grounded_conjugate_parents(
                mids, tf_union, flat_spec, ref, pidx,
                hidden=hidden_noref, excluded_parent_keys_by_mol=del_map,
                max_parents_per_mol=8, min_modcos=0.65,
            )
            vg, _ = GR.generate_conjugate_recomb_candidates(
                gp, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=16, processes=4,
            )
            # Record max parent modcos for true IK14 hits so we can slice exact mc65..mc75!
            hit_max_mc: dict[str, float] = {}
            for mid in gt350_mids:
                tset = del_map[mid]
                t_ik14s = {k[:14] for k in tset}
                best_hit_mc = 0.0
                for src_d in (v1, vg):
                    for r in src_d.get(mid, ()):
                        k = str(r.get("key", ""))
                        if k in tset or k[:14] in t_ik14s:
                            mc_val = float(r.get("parent_modcos", 0.0) or 0.0)
                            if mc_val > best_hit_mc:
                                best_hit_mc = mc_val
                hit_max_mc[mid] = best_hit_mc
            for row in condC_rows:
                if row["dataset"] == ds:
                    mid = row["molecule_id"]
                    hmc = hit_max_mc.get(mid, 0.0)
                    for mc in MODCOS_GRID:
                        k_mc = f"mc{int(round(mc*100))}"
                        row[f"s1_ik14_{k_mc}"] = bool(row[f"top2_{k_mc}"] and hmc >= mc)

        _log(f"Finished {ds} ({time.time() - t0:.1f}s)")

    # Summarize Condition C by band
    def _sum_c(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        out: dict[str, Any] = {"n": n}
        for mc in MODCOS_GRID:
            k_mc = f"mc{int(round(mc*100))}"
            t1 = sum(1 for r in sub if r[f"top1_{k_mc}"])
            t2 = sum(1 for r in sub if r[f"top2_{k_mc}"])
            s1 = sum(1 for r in sub if r[f"s1_ik14_{k_mc}"])
            out[k_mc] = {
                "top1_formula": t1,
                "top1_rate": round(t1 / max(1, n), 4),
                "top2_formula": t2,
                "top2_rate": round(t2 / max(1, n), 4),
                "stage1_ik14": s1,
                "stage1_ik14_rate": round(s1 / max(1, n), 4),
            }
        return out

    band_350_400 = [r for r in condC_rows if r["band"] == "350_400"]
    band_gt400 = [r for r in condC_rows if r["band"] == "gt400"]
    condC_summary = {
        "band_350_400": _sum_c(band_350_400),
        "band_gt400": _sum_c(band_gt400),
        "all_gt350": _sum_c(condC_rows),
    }

    # Check which 350 Da configs pass n_triggers_A == 0 on BOTH noref and twins across all 3,370 dev04 mols
    passing_350_configs = []
    for mc in MODCOS_GRID:
        k_mc = f"ext_350_mc{int(round(mc*100))}"
        tr_nr = condA_triggers["noref"][k_mc]["n_triggered"]
        tr_tw = condA_triggers["twins"][k_mc]["n_triggered"]
        if tr_nr == 0 and tr_tw == 0:
            passing_350_configs.append({"config": k_mc, "min_modcos": mc, "n_triggers_noref": 0, "n_triggers_twins": 0})

    report = {
        "idea": "W9-E #51b Follow-up (350-400 Da Extension & Cond A/B wrong_formula Audit)",
        "elapsed_sec": round(time.time() - t0, 2),
        "casmi_files_read": 0,
        "n_dev04_total": int(len(dev_mols_df)),
        "condA_unmasked_triggers": condA_triggers,
        "passing_350_zero_harm_configs": passing_350_configs,
        "wrong_formula_audit_np04_noref": wrong_formula_audit,
        "condC_leave_formula_out_np04_noref": condC_summary,
    }

    out_path = OUT_DIR / "idea51b_followup.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {out_path} ({report['elapsed_sec']}s)")
    print("Passing 350 Da zero-harm configs:", json.dumps(passing_350_configs, indent=2), flush=True)
    print("Cond A triggers (noref):", {k: v["n_triggered"] for k, v in condA_triggers["noref"].items()}, flush=True)
    print("Cond A triggers (twins):", {k: v["n_triggered"] for k, v in condA_triggers["twins"].items()}, flush=True)
    print("Cond C summary:", json.dumps(condC_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
