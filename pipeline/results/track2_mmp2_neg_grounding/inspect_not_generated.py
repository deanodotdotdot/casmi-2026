"""Step 1 diagnostic: extract the exact Condition B `not_generated` misses on
`enveda_0_4` (15/168), `timsbench` (3/17), and `public_natural_products` (`np_0_4`),
and inspect their adducts, spectra, reference-library adduct coverage, and
structural relationships to Top-5 seeds and reference parents.

Strictly zero CASMI reads; strictly enforces `hide_noref.parquet` / `hide_twins.parquet`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMMPA
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.formula import rules
from pipeline.formula_to_isomer import mmp_edit_gen as MEG
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import deep_reach_stage as DRS
from pipeline.isomer_rank import deep_reach_wide as DRW
from pipeline.isomer_rank import library_match as LM
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS

OUT_DIR = Path(__file__).resolve().parent


def _load_dev04_molecules_and_truth(datasets: tuple[str, ...]) -> tuple[dict[str, list[str]], dict[str, set[str]], dict[str, dict[str, Any]]]:
    cdir = DC.resolve_cube_dir()
    _, mols_df, base, _ = DC.load_cube(cdir, channels=[])
    truth = J._load_truth_keys(datasets, base=base)

    mids_by_ds: dict[str, list[str]] = {}
    ans_info: dict[str, dict[str, Any]] = {}
    for ds in datasets:
        sub = mols_df[mols_df["dataset"] == ds]
        mids_by_ds[ds] = sorted(sub["molecule_id"].astype(str).tolist())
        # Also load answers.parquet for SMILES and formula_key
        eval_dir = INPUTS / "evaluation" / ds
        ans_files = sorted(eval_dir.glob("*/answers.parquet"))
        if ans_files:
            adf = pq.read_table(ans_files[-1]).to_pandas()
            for r in adf.itertuples(index=False):
                mid = str(getattr(r, "case_id", getattr(r, "molecule_id", "")))
                smi = str(getattr(r, "answer_smiles", getattr(r, "smiles", "")) or "")
                fk = None
                if smi:
                    m = Chem.MolFromSmiles(smi)
                    if m is not None:
                        c = VNG._mol_neutral_counts(m)
                        if c is not None and rules.valid(c.reshape(1, -1))[0]:
                            fk = int(rules.pack_keys(c.reshape(1, -1))[0])
                ans_info[mid] = {
                    "smiles": smi,
                    "formula_key": fk,
                    "formula": str(getattr(r, "formula", "") or ""),
                    "truth_keys": sorted(truth.get(mid, set())),
                }
    return mids_by_ds, truth, ans_info


def _get_top2_formulas_and_seeds(
    ds: str,
    mids: list[str],
    truth: dict[str, set[str]],
    mode: str = "noref",
) -> tuple[dict[str, list[int]], dict[str, list[dict[str, Any]]]]:
    rk_path = INPUTS / "frozen_baselines" / "wave_d_s4_t1a" / ds / mode / "ranked.parquet"
    rk_df = pq.read_table(rk_path).to_pandas()
    by_m = {str(m): g.sort_values("rank", kind="mergesort").reset_index(drop=True) for m, g in rk_df.groupby("molecule_id", sort=False)}

    top2_by_mol: dict[str, list[int]] = {}
    seeds_by_mol: dict[str, list[dict[str, Any]]] = {}
    for mid in mids:
        tkeys = truth.get(mid, set())
        df = by_m.get(mid, pd.DataFrame())
        if not df.empty and tkeys:
            df_b = df[~df["key"].astype(str).isin(tkeys)].reset_index(drop=True)
        else:
            df_b = df
        # Top-2 formulas from Condition B ranked candidates
        fks: list[int] = []
        if not df_b.empty:
            for fk in df_b["formula_key"].astype(int).tolist():
                if fk not in fks:
                    fks.append(fk)
                if len(fks) >= 2:
                    break
        top2_by_mol[mid] = fks
        seeds_by_mol[mid] = [] if df_b.empty else [
            {
                "smiles": str(r["smiles"]),
                "formula_key": int(r["formula_key"]),
                "rank": i,
                "score": float(r["score"]),
                "key": str(r["key"]),
            }
            for i, (_, r) in enumerate(df_b.head(5).iterrows(), start=1)
        ]
    return top2_by_mol, seeds_by_mol


def main() -> None:
    datasets = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
    mids_by_ds, truth, ans_info = _load_dev04_molecules_and_truth(datasets)
    cache_dir = INPUTS / "track2_reach_v2" / "score_cache"
    ref = Reference(INPUTS / "isomer_rank" / "reference")
    idx = Index(INPUTS / "formula_to_isomer" / "index")
    pidx = VNG.RefParentIndex(idx, ref)
    lib_v1 = MEG.MMPLibrary.from_json(INPUTS / "track2_mmp_edit" / "coconut_mmp_lib.json")

    print(f"Reference adducts: {dict(sorted(ref.adduct_code.items()))}")
    # Count reference spectra by adduct
    adduct_inv = {v: k for k, v in ref.adduct_code.items()}
    ref_add_counts = {}
    if hasattr(ref, "spectrum_adduct"):
        vals, cnts = np.unique(ref.spectrum_adduct, return_counts=True)
        ref_add_counts = {adduct_inv.get(int(v), str(v)): int(c) for v, c in zip(vals, cnts)}
        print(f"Reference spectrum counts by adduct: {ref_add_counts}")

    # Load #19 (mmp_edit_v2) stage1 rescues for comparison
    v2_s1_path = Path(__file__).resolve().parents[1] / "track2_mmp_edit_v2" / "stage1_disjoint_dev04.json"
    v2_s1 = json.loads(v2_s1_path.read_text(encoding="utf-8")) if v2_s1_path.exists() else {}

    out_summary: dict[str, Any] = {"ref_adduct_counts": ref_add_counts, "datasets": {}}

    for ds in datasets:
        mids = mids_by_ds[ds]
        top2_by_mol, seeds_by_mol = _get_top2_formulas_and_seeds(ds, mids, truth, mode="noref")
        g_wide = json.loads((cache_dir / f"{ds}_noref_wide_gen_v1.json").read_text(encoding="utf-8"))
        g_gly = json.loads((cache_dir / f"{ds}_noref_glyco_live_gen_v1.json").read_text(encoding="utf-8"))
        g_mmp = json.loads((cache_dir / f"{ds}_noref_mmp_live_gen_v1.json").read_text(encoding="utf-8"))
        merged_B = DRS.merge_reach_v2_sources(mids, g_wide["mB"], glyco_by_mol=g_gly["mB"], mmp_by_mol=g_mmp["mB"])

        # Also check raw Stage-1 on non-shortlisted molecules for enveda + timsbench (exact match to a2_local_loss)
        er = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        spec_df = pq.read_table(er / "spectra" / "spectra.parquet").to_pandas()
        spec_by_mol = {str(m): g for m, g in spec_df.groupby("molecule_id", sort=False)}
        flat_spec = VNS.load_flat_spectra(er / "spectra" / "spectra.parquet", mids)
        hidden_noref, _ = LM.read_hide(er / "hide_noref.parquet", mids, ref)
        del_map = {m: set(truth.get(m, set())) for m in mids}

        in_live_pool = []
        wrong_formula = []
        missed_right_formula = []
        for mid in mids:
            tkeys = del_map[mid]
            live_keys = {str(g["key"]) for g in merged_B.get(mid, [])}
            if live_keys & tkeys:
                in_live_pool.append(mid)
                continue
            tfk = ans_info.get(mid, {}).get("formula_key")
            if tfk is None or tfk not in top2_by_mol.get(mid, []):
                wrong_formula.append(mid)
            else:
                missed_right_formula.append(mid)

        # For enveda & timsbench, split missed_right_formula into generated_cut_before_shortlist vs not_generated
        raw_hits: set[str] = set()
        if ds in ("enveda_natural_products", "timsbench_plant_standards") and missed_right_formula:
            cfg = DRW.WideStage1Config(vnp1_cap=10, vnp2_cap=6, regio_cap=10, use_flare_v2=True)
            sub_tf = {m: top2_by_mol[m] for m in missed_right_formula}
            sub_seeds = {m: seeds_by_mol[m] for m in missed_right_formula}
            p1, _ = VNG.find_grounded_parents(
                missed_right_formula, sub_tf, flat_spec, ref, pidx,
                hidden=hidden_noref, excluded_parent_keys_by_mol=del_map,
                max_parents_per_mol=cfg.max_vnp1_parents, min_modcos=cfg.min_gen_vnp1_modcos,
            )
            v1_raw, _ = VNG.generate_grounded_virtual_candidates(
                p1, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=cfg.max_raw_vnp1_per_mol, processes=4
            )
            p2, _ = DRW.find_grounded_2step_parents(
                missed_right_formula, sub_tf, flat_spec, ref, pidx,
                hidden=hidden_noref, excluded_parent_keys_by_mol=del_map,
                max_parents_per_mol=cfg.max_vnp2_parents, min_modcos=cfg.min_gen_vnp2_modcos,
            )
            v2_raw, _ = DRW.generate_raw_2step_candidates(
                p2, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=cfg.max_raw_vnp2_per_mol, processes=4
            )
            vr_raw, _ = DRW.generate_raw_regio_swap_candidates(
                sub_seeds, idx, deleted_keys_by_mol=del_map,
                max_candidates_per_mol=cfg.max_raw_regio_per_mol,
                paired_cap_per_seed=cfg.paired_cap_per_seed, include_paired=cfg.include_paired, processes=4
            )
            pm, _ = MEG.find_mmp_grounded_parents(
                missed_right_formula, sub_tf, flat_spec, ref, pidx, lib_v1,
                hidden=hidden_noref, excluded_parent_keys_by_mol=del_map,
                max_parents_per_mol=12, min_modcos=0.50,
            )
            vm_p, _ = MEG.generate_mmp_parent_edits(
                pm, idx, lib_v1, deleted_keys_by_mol=del_map, max_candidates_per_mol=64, max_products_per_parent=8
            )
            vm_s, _ = MEG.generate_mmp_seed_edits(
                sub_seeds, idx, lib_v1, deleted_keys_by_mol=del_map, max_candidates_per_mol=64, max_products_per_seed=12
            )
            for mid in missed_right_formula:
                tset = del_map[mid]
                hit = False
                for src_d in (v1_raw, v2_raw, vr_raw, vm_p, vm_s):
                    for r in src_d.get(mid, ()):
                        if str(r.get("key", "")) in tset:
                            hit = True
                            break
                    if hit:
                        break
                if hit:
                    raw_hits.add(mid)

        not_generated = [m for m in missed_right_formula if m not in raw_hits]
        cut_before_sl = [m for m in missed_right_formula if m in raw_hits]

        # Inspect adducts of missed_right_formula / not_generated
        adduct_breakdown = {
            "total": len(not_generated),
            "has_MH_plus": 0,
            "no_MH_plus_only_other": 0,
            "has_neg_mode": 0,
            "has_formate": 0,
            "has_NH4": 0,
            "has_Na_or_K": 0,
            "adduct_set_counts": {},
        }
        mol_details = []
        for mid in not_generated:
            sdf = spec_by_mol.get(mid, pd.DataFrame())
            adds = sorted(sdf["adduct"].astype(str).unique().tolist()) if not sdf.empty else []
            key_s = ",".join(adds)
            adduct_breakdown["adduct_set_counts"][key_s] = adduct_breakdown["adduct_set_counts"].get(key_s, 0) + 1
            if "[M+H]+" in adds:
                adduct_breakdown["has_MH_plus"] += 1
            else:
                adduct_breakdown["no_MH_plus_only_other"] += 1
            if any(a.endswith("-") for a in adds):
                adduct_breakdown["has_neg_mode"] += 1
            if "[M+CH2O2-H]-" in adds:
                adduct_breakdown["has_formate"] += 1
            if "[M+NH4]+" in adds:
                adduct_breakdown["has_NH4"] += 1
            if "[M+Na]+" in adds or "[M+K]+" in adds:
                adduct_breakdown["has_Na_or_K"] += 1
            if ds in ("enveda_natural_products", "timsbench_plant_standards"):
                info = ans_info.get(mid, {})
                mol_details.append({
                    "molecule_id": mid,
                    "formula": info.get("formula", ""),
                    "smiles": info.get("smiles", ""),
                    "truth_keys": info.get("truth_keys", []),
                    "adducts": adds,
                    "n_spectra": int(len(sdf)),
                    "n_peaks_per_spec": [int(len(x)) for x in sdf["ms2_mzs"].tolist()] if not sdf.empty else [],
                    "top1_seed_smiles": seeds_by_mol[mid][0]["smiles"] if seeds_by_mol[mid] else "",
                })

        print(f"\n=== {ds} (N={len(mids)}) ===")
        print(f"  in_live_pool={len(in_live_pool)}, wrong_formula={len(wrong_formula)}, cut_before_sl={len(cut_before_sl)}, not_generated={len(not_generated)}")
        print(f"  not_generated adduct summary: {adduct_breakdown}")
        if mol_details:
            for d in mol_details:
                print(f"    {d['molecule_id']} | {d['formula']:14s} | adds={d['adducts']} | n_peaks={d['n_peaks_per_spec']} | smi={d['smiles'][:55]}")

        out_summary["datasets"][ds] = {
            "n_mols": len(mids),
            "n_in_live_pool": len(in_live_pool),
            "n_wrong_formula": len(wrong_formula),
            "n_cut_before_shortlist": len(cut_before_sl),
            "n_not_generated": len(not_generated),
            "not_generated_mids": not_generated,
            "cut_before_shortlist_mids": cut_before_sl,
            "adduct_breakdown": adduct_breakdown,
            "details": mol_details,
        }

    out_path = OUT_DIR / "not_generated_profile.json"
    out_path.write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
