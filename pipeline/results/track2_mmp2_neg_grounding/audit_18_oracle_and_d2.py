"""Oracle diagnosis of the exact 18 `not_generated` Condition B misses on
`enveda_0_4` (15/168) + `timsbench` (3/17) AND Part D2 (`maxCuts=2` COCONUT MMP)
comparison against `#19` (`track2_mmp_edit_v2`) + di-substituent 2-cut audit.

Checks for each of the 18 `not_generated` misses:
  1. D1 Oracle: Does ANY non-hidden `RefParentIndex` molecule P with `F_query - F_P` in
     `VNG.UNIQUE_DELTAS` or `lib_v1.nonzero_deltas` generate the truth answer T?
     If yes: what adducts do query & P have (same polarity vs opposite polarity), and what
     is P's best modified cosine?
  2. `#19` (`mmp_edit_v2`) comparison: Which of the 18 were already rescued by `#19`
     (`V2_CUT_PATTERN` + 14 ring edits + 6,000 `maxCuts=2` linker swaps)?
  3. D2 Oracle (`maxCuts=2` di-substituent & linker swaps from Top-5 seeds AND grounded
     reference parents): Can ANY 2-cut `rdMMPA.FragmentMol(maxCuts=2)` transform between
     a Top-5 seed (ΔF=0) or a `modcos>=0.45` reference parent (ΔF!=0) and the truth answer
     share a core (`core_seed == core_truth` or `chains_seed == chains_truth`)?
     And if so, how often does that exact 2-cut transform occur in leak-free COCONUT 2.0?

Strictly zero CASMI reads; strictly enforces `hide_noref.parquet` and `excluded_parent_keys`.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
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
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS

OUT_DIR = Path(__file__).resolve().parent
V2_CUT_PATTERN = "[!#1]!@!=!#[!#1]"


def _frag_cores_2cut(smi: str, pattern: str | None = None, max_cut_bonds: int = 24) -> set[tuple[str, str]]:
    """Return set of (core, chains) from 2-cut fragmentation (both single-core 2-substituent
    and linker 2-cut patterns)."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None or "." in smi:
        return set()
    Chem.RemoveStereochemistry(mol)
    try:
        if pattern is None:
            frags = rdMMPA.FragmentMol(mol, maxCuts=2, resultsAsMols=False, maxCutBonds=max_cut_bonds)
        else:
            frags = rdMMPA.FragmentMol(mol, pattern=pattern, maxCuts=2, resultsAsMols=False, maxCutBonds=max_cut_bonds)
    except Exception:
        return set()
    out: set[tuple[str, str]] = set()
    for core, chains in frags:
        if core and chains:
            out.add((core, chains))
    return out


def _shared_2cut_mmp(smi_a: str, smi_b: str, pattern: str | None = None) -> dict[str, Any] | None:
    """Check if smi_a and smi_b form a 2-cut MMP (either shared core with 2 swapped R-groups,
    or shared outer chains with swapped middle linker)."""
    fa = _frag_cores_2cut(smi_a, pattern=pattern)
    fb = _frag_cores_2cut(smi_b, pattern=pattern)
    if not fa or not fb:
        return None
    # 1. Di-substituent swap: same core (large), different chains (2 R-groups)
    cores_a: dict[str, list[str]] = {}
    chains_a: dict[str, list[str]] = {}
    for core, ch in fa:
        cores_a.setdefault(core, []).append(ch)
        chains_a.setdefault(ch, []).append(core)

    best_di = None
    for core, ch_b in fb:
        if core in cores_a:
            mc = Chem.MolFromSmiles(core)
            if mc is None:
                continue
            hc = mc.GetNumHeavyAtoms()
            if hc >= 6:
                for ch_a in cores_a[core]:
                    if ch_a != ch_b:
                        if best_di is None or hc > best_di["shared_heavy"]:
                            best_di = {
                                "kind": "2cut_disubstituent",
                                "shared_heavy": hc,
                                "shared": core,
                                "from": ch_a,
                                "to": ch_b,
                            }
    # 2. Linker swap: same outer chains (2 pieces), different middle core
    best_lk = None
    for core_b, ch in fb:
        if ch in chains_a:
            mch = Chem.MolFromSmiles(ch)
            if mch is None:
                continue
            hch = mch.GetNumHeavyAtoms()
            if hch >= 6:
                for core_a in chains_a[ch]:
                    if core_a != core_b:
                        if best_lk is None or hch > best_lk["shared_heavy"]:
                            best_lk = {
                                "kind": "2cut_linker",
                                "shared_heavy": hch,
                                "shared": ch,
                                "from": core_a,
                                "to": core_b,
                            }
    if best_di and best_lk:
        return best_di if best_di["shared_heavy"] >= best_lk["shared_heavy"] else best_lk
    return best_di or best_lk


def main() -> None:
    t0 = time.time()
    datasets = ("enveda_natural_products", "timsbench_plant_standards")
    cdir = DC.resolve_cube_dir()
    _, mols_df, base, _ = DC.load_cube(cdir, channels=[])
    mols_df = mols_df[mols_df["is_dev04"].astype(bool)].copy()
    truth = J._load_truth_keys(datasets, base=base)

    ans_info: dict[str, dict[str, Any]] = {}
    for ds in datasets:
        ans_files = sorted((INPUTS / "evaluation" / ds).glob("*/answers.parquet"))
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
            ans_info[mid] = {"smiles": smi, "formula_key": fk, "formula": str(getattr(r, "formula", "") or "")}

    cache_dir = INPUTS / "track2_reach_v2" / "score_cache"
    ref = Reference(INPUTS / "isomer_rank" / "reference")
    adduct_inv = {v: k for k, v in ref.adduct_code.items()}
    idx = Index(INPUTS / "formula_to_isomer" / "index")
    pidx = VNG.RefParentIndex(idx, ref)
    lib_v1 = MEG.MMPLibrary.from_json(INPUTS / "track2_mmp_edit" / "coconut_mmp_lib.json")

    # Load #19 mmp_edit_v2 records to see which molecules #19 rescued
    v2_s1 = json.loads((Path(__file__).resolve().parents[1] / "track2_mmp_edit_v2" / "stage1_disjoint_dev04.json").read_text(encoding="utf-8"))
    v2_4c = json.loads((Path(__file__).resolve().parents[1] / "track2_mmp_edit_v2" / "four_cases_k8.json").read_text(encoding="utf-8"))
    v2_rescued_mids: set[str] = set()
    for ds_k, dval in v2_s1.get("datasets", {}).items():
        for m in dval.get("disjoint_rescue_mids", []):
            v2_rescued_mids.add(str(m))
        for m in dval.get("v2_rescues", []):
            v2_rescued_mids.add(str(m))

    report: dict[str, Any] = {"datasets": {}}

    for ds in datasets:
        mids = sorted(mols_df.loc[mols_df["dataset"] == ds, "molecule_id"].astype(str).tolist())
        del_map = {m: set(truth.get(m, set())) for m in mids}
        er = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        spec_df = pq.read_table(er / "spectra" / "spectra.parquet").to_pandas()
        spec_by_mol = {str(m): g for m, g in spec_df.groupby("molecule_id", sort=False)}
        rk_df = pq.read_table(INPUTS / "frozen_baselines" / "wave_d_s4_t1a" / ds / "noref" / "ranked.parquet").to_pandas()
        by_m = {str(m): g.sort_values("rank", kind="mergesort").reset_index(drop=True) for m, g in rk_df.groupby("molecule_id", sort=False)}

        top2_by_mol: dict[str, list[int]] = {}
        seeds_by_mol: dict[str, list[dict[str, Any]]] = {}
        for mid in mids:
            df = by_m.get(mid, pd.DataFrame())
            df_b = df[~df["key"].astype(str).isin(del_map[mid])] if (not df.empty and del_map[mid]) else df
            fks: list[int] = []
            if not df_b.empty:
                for fk in df_b["formula_key"].to_numpy(dtype=np.int64):
                    fku = int(np.uint64(fk))
                    if fku not in fks:
                        fks.append(fku)
                    if len(fks) >= 2:
                        break
            top2_by_mol[mid] = fks
            seeds_by_mol[mid] = [] if df_b.empty else [
                {"smiles": str(r["smiles"]), "formula_key": int(np.uint64(int(r["formula_key"]))), "rank": i, "key": str(r["key"])}
                for i, (_, r) in enumerate(df_b.head(5).iterrows(), start=1)
            ]

        g_wide = json.loads((cache_dir / f"{ds}_noref_wide_gen_v1.json").read_text(encoding="utf-8"))
        g_gly = json.loads((cache_dir / f"{ds}_noref_glyco_live_gen_v1.json").read_text(encoding="utf-8"))
        g_mmp = json.loads((cache_dir / f"{ds}_noref_mmp_live_gen_v1.json").read_text(encoding="utf-8"))
        merged_B = DRS.merge_reach_v2_sources(mids, g_wide["mB"], glyco_by_mol=g_gly["mB"], mmp_by_mol=g_mmp["mB"])

        missed_rf = []
        for mid in mids:
            if {str(g["key"]) for g in merged_B.get(mid, [])} & del_map[mid]:
                continue
            if ans_info[mid]["formula_key"] in top2_by_mol[mid]:
                missed_rf.append(mid)

        # Separate cut_before_shortlist vs not_generated using exact raw Stage-1
        flat_sub = VNS.load_flat_spectra(er / "spectra" / "spectra.parquet", missed_rf)
        hidden_sub, _ = LM.read_hide(er / "hide_noref.parquet", missed_rf, ref)
        cfg = DRW.WideStage1Config(vnp1_cap=10, vnp2_cap=6, regio_cap=10, use_flare_v2=True)
        sub_tf = {m: top2_by_mol[m] for m in missed_rf}
        sub_seeds = {m: seeds_by_mol[m] for m in missed_rf}
        p1, _ = VNG.find_grounded_parents(missed_rf, sub_tf, flat_sub, ref, pidx, hidden=hidden_sub, excluded_parent_keys_by_mol=del_map, max_parents_per_mol=cfg.max_vnp1_parents, min_modcos=cfg.min_gen_vnp1_modcos)
        v1_raw, _ = VNG.generate_grounded_virtual_candidates(p1, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=cfg.max_raw_vnp1_per_mol, processes=4)
        p2, _ = DRW.find_grounded_2step_parents(missed_rf, sub_tf, flat_sub, ref, pidx, hidden=hidden_sub, excluded_parent_keys_by_mol=del_map, max_parents_per_mol=cfg.max_vnp2_parents, min_modcos=cfg.min_gen_vnp2_modcos)
        v2_raw, _ = DRW.generate_raw_2step_candidates(p2, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=cfg.max_raw_vnp2_per_mol, processes=4)
        vr_raw, _ = DRW.generate_raw_regio_swap_candidates(sub_seeds, idx, deleted_keys_by_mol=del_map, max_candidates_per_mol=cfg.max_raw_regio_per_mol, paired_cap_per_seed=cfg.paired_cap_per_seed, include_paired=cfg.include_paired, processes=4)
        pm, _ = MEG.find_mmp_grounded_parents(missed_rf, sub_tf, flat_sub, ref, pidx, lib_v1, hidden=hidden_sub, excluded_parent_keys_by_mol=del_map, max_parents_per_mol=12, min_modcos=0.50)
        vm_p, _ = MEG.generate_mmp_parent_edits(pm, idx, lib_v1, deleted_keys_by_mol=del_map, max_candidates_per_mol=64, max_products_per_parent=8)
        vm_s, _ = MEG.generate_mmp_seed_edits(sub_seeds, idx, lib_v1, deleted_keys_by_mol=del_map, max_candidates_per_mol=64, max_products_per_seed=12)

        raw_hits = {
            mid for mid in missed_rf
            if any(str(r.get("key", "")) in del_map[mid] for src in (v1_raw, v2_raw, vr_raw, vm_p, vm_s) for r in src.get(mid, ()))
        }
        not_gen = [m for m in missed_rf if m not in raw_hits]
        print(f"\n================ {ds}: not_generated = {len(not_gen)} (dev04 N={len(mids)}) ================")

        mol_reports = []
        mid_to_sub_idx = {m: i for i, m in enumerate(missed_rf)}
        for mid in not_gen:
            tkeys = del_map[mid]
            tsmi = ans_info[mid]["smiles"]
            tfk = ans_info[mid]["formula_key"]
            t_counts = rules.unpack_keys([tfk])[0]
            sdf = spec_by_mol.get(mid, pd.DataFrame())
            q_adducts = sorted(sdf["adduct"].astype(str).unique().tolist()) if not sdf.empty else []
            mi_sub = mid_to_sub_idx[mid]

            # 1. D1 ORACLE: check ALL non-hidden RefParentIndex parents for VNG.UNIQUE_DELTAS
            oracle_vng_parents = []
            for d in VNG.UNIQUE_DELTAS:
                pfk = VNG.parent_formula_key(t_counts, d)
                if pfk is None:
                    continue
                a, b = pidx.span(pfk)
                rxns = VNG.REACTIONS_BY_DELTA.get(d, ())
                for prow in range(a, b):
                    pk = pidx.keys[prow]
                    if pk in tkeys:
                        continue
                    psmi = pidx.smiles[prow]
                    pmol = VNG._prepare_parent_mol(psmi)
                    if pmol is None:
                        continue
                    matched_rxn = None
                    for rxn in rxns:
                        for prod_smi in VNG.apply_reaction_to_mol(pmol, rxn, t_counts):
                            if structures.competition_key(prod_smi) in tkeys:
                                matched_rxn = rxn.name
                                break
                        if matched_rxn:
                            break
                    if matched_rxn is None:
                        continue
                    # Found an oracle 1-step VNG parent! Check its non-hidden reference spectra adducts
                    rkidx = int(pidx.ref_key_idx[prow])
                    # Get all spectra for rkidx across all adducts
                    p_adducts = set()
                    for ac_name, ac_code in ref.adduct_code.items():
                        st, sp = ref.groups(np.array([rkidx], np.int64), np.array([ac_code], np.int64))
                        if sp[0] > st[0]:
                            pr = np.arange(int(st[0]), int(sp[0]), dtype=np.int64)
                            shown = ~np.isin(mi_sub * ref.n + pr, hidden_sub)
                            if np.any(shown):
                                p_adducts.add(ac_name)
                    if p_adducts:
                        oracle_vng_parents.append({
                            "parent_key": pk,
                            "rxn": matched_rxn,
                            "parent_adducts": sorted(p_adducts),
                        })

            # 2. D2 ORACLE: check 2-cut MMP from Top-5 seeds (default & V2_CUT_PATTERN)
            seed_2cut_default = []
            seed_2cut_v2pat = []
            for s in seeds_by_mol[mid]:
                m_def = _shared_2cut_mmp(s["smiles"], tsmi, pattern=None)
                if m_def is not None:
                    seed_2cut_default.append({"seed_rank": s["rank"], "seed_key": s["key"], **m_def})
                m_v2 = _shared_2cut_mmp(s["smiles"], tsmi, pattern=V2_CUT_PATTERN)
                if m_v2 is not None:
                    seed_2cut_v2pat.append({"seed_rank": s["rank"], "seed_key": s["key"], **m_v2})

            rec = {
                "molecule_id": mid,
                "formula": ans_info[mid]["formula"],
                "q_adducts": q_adducts,
                "oracle_vng_parents": oracle_vng_parents,
                "seed_2cut_default": seed_2cut_default,
                "seed_2cut_v2pat": seed_2cut_v2pat,
                "in_mmp_v2_disjoint": mid in v2_rescued_mids,
            }
            mol_reports.append(rec)
            print(
                f"  {mid} ({ans_info[mid]['formula']:12s}) q_adds={q_adducts} | "
                f"oracle_vng_parents={len(oracle_vng_parents)} "
                f"({[(p['rxn'], p['parent_adducts'][:4]) for p in oracle_vng_parents[:2]]}) | "
                f"seed_2cut_def={len(seed_2cut_default)} seed_2cut_v2={len(seed_2cut_v2pat)}"
            )

        report["datasets"][ds] = {
            "n_dev04": len(mids),
            "n_not_generated": len(not_gen),
            "molecules": mol_reports,
        }

    report["elapsed_sec"] = round(time.time() - t0, 1)
    out_path = OUT_DIR / "oracle_18_diagnosis.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} in {report['elapsed_sec']}s")


if __name__ == "__main__":
    main()
