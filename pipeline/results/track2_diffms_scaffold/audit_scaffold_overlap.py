"""Check 1 (0-CU CPU kill-test): Murcko / generic-Murcko scaffold overlap and MCS
heavy-atom ratio between Condition B seeds / grounded reference parents and
`not_generated` timsTOF (`enveda_0_4`, `timsbench`) + `public_natural_products` misses.

Strictly dev04 only — ZERO reads of CASMI 2022 transfer or CASMI 2017.
Strictly enforces `hide_noref.parquet` and Condition B answer removal (`del_map`).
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
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdFMCS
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


def murcko_exact(mol: Chem.Mol | None) -> str:
    if mol is None:
        return ""
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:
        return ""


def murcko_generic(mol: Chem.Mol | None) -> str:
    if mol is None:
        return ""
    try:
        sc = MurckoScaffold.GetScaffoldForMol(mol)
        if sc is None or sc.GetNumAtoms() == 0:
            return ""
        gen = MurckoScaffold.MakeScaffoldGeneric(sc)
        return Chem.MolToSmiles(gen, isomericSmiles=False)
    except Exception:
        return ""


def murcko_mol(mol: Chem.Mol | None) -> Chem.Mol | None:
    if mol is None:
        return None
    try:
        sc = MurckoScaffold.GetScaffoldForMol(mol)
        if sc is None or sc.GetNumAtoms() == 0:
            return None
        return sc
    except Exception:
        return None


def morgan_fp(mol: Chem.Mol | None):
    if mol is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)


def mcs_heavy_ratio(truth_mol: Chem.Mol, cand_mol: Chem.Mol, ring_only: bool = True, timeout: int = 1) -> float:
    n_heavy = truth_mol.GetNumHeavyAtoms()
    if n_heavy == 0 or cand_mol is None:
        return 0.0
    try:
        res = rdFMCS.FindMCS(
            [truth_mol, cand_mol],
            timeout=timeout,
            ringMatchesRingOnly=ring_only,
            completeRingsOnly=ring_only,
            matchValences=False,
        )
        if res.numAtoms <= 0:
            return 0.0
        return float(res.numAtoms) / float(n_heavy)
    except Exception:
        return 0.0


def scaffold_substruct_match(truth_mol: Chem.Mol, cand_mol: Chem.Mol) -> tuple[bool, bool]:
    """Return (cand_scaffold_in_truth, truth_scaffold_in_cand)."""
    tsc = murcko_mol(truth_mol)
    csc = murcko_mol(cand_mol)
    c_in_t = bool(csc is not None and csc.GetNumHeavyAtoms() >= 3 and truth_mol.HasSubstructMatch(csc))
    t_in_c = bool(tsc is not None and tsc.GetNumHeavyAtoms() >= 3 and cand_mol.HasSubstructMatch(tsc))
    return c_in_t, t_in_c


def _load_dev04_data(datasets: tuple[str, ...]):
    cdir = DC.resolve_cube_dir()
    _, mols_df, base, _ = DC.load_cube(cdir, channels=[])
    truth = J._load_truth_keys(datasets, base=base)

    mids_dev04: dict[str, list[str]] = {}
    ans_info: dict[str, dict[str, Any]] = {}
    for ds in datasets:
        sub = mols_df[mols_df["dataset"] == ds]
        if "is_dev04" in sub.columns:
            sub_d = sub[sub["is_dev04"].astype(bool)]
        else:
            sub_d = sub
        mids_dev04[ds] = sorted(sub_d["molecule_id"].astype(str).tolist())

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
    return mids_dev04, truth, ans_info


def _get_top_formulas_and_seeds(ds: str, mids: list[str], truth: dict[str, set[str]]):
    rk_path = INPUTS / "frozen_baselines" / "wave_d_s4_t1a" / ds / "noref" / "ranked.parquet"
    rk_df = pq.read_table(rk_path).to_pandas()
    by_m = {str(m): g.sort_values("rank", kind="mergesort").reset_index(drop=True) for m, g in rk_df.groupby("molecule_id", sort=False)}
    top2: dict[str, list[int]] = {}
    seeds: dict[str, list[dict[str, Any]]] = {}
    for mid in mids:
        tkeys = truth.get(mid, set())
        df = by_m.get(mid, pd.DataFrame())
        df_b = df[~df["key"].astype(str).isin(tkeys)].reset_index(drop=True) if (not df.empty and tkeys) else df
        fks: list[int] = []
        if not df_b.empty:
            for fk in df_b["formula_key"].to_numpy(dtype=np.int64):
                fku = int(np.uint64(fk))
                if fku not in fks:
                    fks.append(fku)
                if len(fks) >= 2:
                    break
        top2[mid] = fks
        seeds[mid] = [] if df_b.empty else [
            {
                "smiles": str(r["smiles"]),
                "formula_key": int(r["formula_key"]),
                "rank": i,
                "score": float(r["score"]),
                "key": str(r["key"]),
            }
            for i, (_, r) in enumerate(df_b.head(5).iterrows(), start=1)
        ]
    return top2, seeds


def _retrieve_modcos_parents(
    mids: list[str],
    flat_spec: dict[str, Any],
    ref: Reference,
    pidx: VNG.RefParentIndex,
    hidden: dict[str, set[int]],
    del_map: dict[str, set[str]],
    min_modcos: float = 0.45,
    top_k: int = 16,
) -> dict[str, list[dict[str, Any]]]:
    """Retrieve top non-hidden reference parents with modcos >= min_modcos (same/compatible adduct)."""
    # Build ref_mol_key -> smiles map from pidx
    # Note: ref.mol_keys[ref_mol_idx] gives competition_key; pidx.key_to_smiles maps key -> smiles
    key_to_smiles = getattr(pidx, "key_to_smiles", {})
    out: dict[str, list[dict[str, Any]]] = {}
    for mid in mids:
        specs = flat_spec.get(mid, ())
        if not specs:
            out[mid] = []
            continue
        hid = hidden.get(mid, set())
        excl = del_map.get(mid, set())
        best_by_key: dict[str, dict[str, Any]] = {}
        for sp in specs:
            # Use VNG helper or ref search
            adduct = sp.adduct
            compat = set(LM.COMPATIBLE_ADDUCTS.get(adduct, (adduct,)))
            compat.add(adduct)
            for adm in compat:
                code = ref.adduct_code.get(adm)
                if code is None:
                    continue
                hits = ref.search_modified_cosine(
                    sp.mz,
                    sp.intensity,
                    sp.precursor_mz,
                    adduct_code=code,
                    min_score=min_modcos,
                    top_k=top_k * 2,
                )
                for h in hits:
                    spec_idx = int(h[0])
                    score = float(h[1])
                    if spec_idx in hid:
                        continue
                    rkey = str(ref.spectrum_key(spec_idx))
                    if rkey in excl:
                        continue
                    smi = key_to_smiles.get(rkey, "")
                    if not smi:
                        continue
                    prev = best_by_key.get(rkey)
                    if prev is None or score > prev["modcos"]:
                        best_by_key[rkey] = {"key": rkey, "smiles": smi, "modcos": score, "adduct": adm}
        ranked = sorted(best_by_key.values(), key=lambda x: -x["modcos"])[:top_k]
        out[mid] = ranked
    return out


def _eval_mol_overlap(
    mid: str,
    truth_smi: str,
    seed_rows: list[dict[str, Any]],
    parent_rows: list[dict[str, Any]],
    mcs_limit: int = 16,
) -> dict[str, Any]:
    tmol = Chem.MolFromSmiles(truth_smi)
    if tmol is None:
        return {"molecule_id": mid, "valid": False}
    t_me = murcko_exact(tmol)
    t_mg = murcko_generic(tmol)
    t_fp = morgan_fp(tmol)
    t_heavy = tmol.GetNumHeavyAtoms()

    def _check_pool(rows: list[dict[str, Any]], compute_mcs: bool = True) -> dict[str, Any]:
        exact_hit = False
        generic_hit = False
        substruct_cand_in_truth = False
        substruct_truth_in_cand = False
        best_tan = 0.0
        best_mcs_ring = 0.0
        best_mcs_any = 0.0
        best_smi = ""
        for idx_r, r in enumerate(rows):
            cmol = Chem.MolFromSmiles(r["smiles"])
            if cmol is None:
                continue
            c_me = murcko_exact(cmol)
            c_mg = murcko_generic(cmol)
            if t_me and c_me == t_me:
                exact_hit = True
            if t_mg and c_mg == t_mg:
                generic_hit = True
            cin, tin = scaffold_substruct_match(tmol, cmol)
            if cin:
                substruct_cand_in_truth = True
            if tin:
                substruct_truth_in_cand = True
            cfp = morgan_fp(cmol)
            tan = float(DataStructs.TanimotoSimilarity(t_fp, cfp)) if (t_fp is not None and cfp is not None) else 0.0
            if tan > best_tan:
                best_tan = tan
                best_smi = r["smiles"]
            if compute_mcs and idx_r < mcs_limit:
                mr = mcs_heavy_ratio(tmol, cmol, ring_only=True, timeout=1)
                if mr > best_mcs_ring:
                    best_mcs_ring = mr
                if mcs_limit > 5:
                    ma = mcs_heavy_ratio(tmol, cmol, ring_only=False, timeout=1)
                    if ma > best_mcs_any:
                        best_mcs_any = ma
                else:
                    best_mcs_any = best_mcs_ring
        return {
            "n_cands": len(rows),
            "exact_murcko": exact_hit,
            "generic_murcko": generic_hit,
            "cand_scaff_in_truth": substruct_cand_in_truth,
            "truth_scaff_in_cand": substruct_truth_in_cand,
            "best_tanimoto": round(best_tan, 4),
            "best_mcs_ring_ratio": round(best_mcs_ring, 4),
            "best_mcs_any_ratio": round(best_mcs_any, 4),
            "best_tanimoto_smiles": best_smi,
        }

    s_res = _check_pool(seed_rows, compute_mcs=True)
    p_res = _check_pool(parent_rows, compute_mcs=True)
    u_res = {
        "exact_murcko": s_res["exact_murcko"] or p_res["exact_murcko"],
        "generic_murcko": s_res["generic_murcko"] or p_res["generic_murcko"],
        "cand_scaff_in_truth": s_res["cand_scaff_in_truth"] or p_res["cand_scaff_in_truth"],
        "truth_scaff_in_cand": s_res["truth_scaff_in_cand"] or p_res["truth_scaff_in_cand"],
        "best_tanimoto": max(s_res["best_tanimoto"], p_res["best_tanimoto"]),
        "best_mcs_ring_ratio": max(s_res["best_mcs_ring_ratio"], p_res["best_mcs_ring_ratio"]),
        "best_mcs_any_ratio": max(s_res["best_mcs_any_ratio"], p_res["best_mcs_any_ratio"]),
    }
    return {
        "molecule_id": mid,
        "valid": True,
        "truth_heavy_atoms": t_heavy,
        "truth_murcko": t_me,
        "truth_generic_murcko": t_mg,
        "top5_seeds": s_res,
        "modcos45_parents": p_res,
        "union": u_res,
    }


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [r for r in rows if r.get("valid")]
    n = len(valid)
    if n == 0:
        return {"n": 0}
    out: dict[str, Any] = {"n": n}
    for key in ("top5_seeds", "modcos45_parents", "union"):
        ex = sum(1 for r in valid if r[key]["exact_murcko"])
        ge = sum(1 for r in valid if r[key]["generic_murcko"])
        cin = sum(1 for r in valid if r[key]["cand_scaff_in_truth"])
        tin = sum(1 for r in valid if r[key]["truth_scaff_in_cand"])
        tans = [r[key]["best_tanimoto"] for r in valid]
        mcsr = [r[key]["best_mcs_ring_ratio"] for r in valid]
        mcsa = [r[key]["best_mcs_any_ratio"] for r in valid]
        out[key] = {
            "exact_murcko_n": ex,
            "exact_murcko_pct": round(100.0 * ex / n, 2),
            "generic_murcko_n": ge,
            "generic_murcko_pct": round(100.0 * ge / n, 2),
            "cand_scaff_in_truth_n": cin,
            "cand_scaff_in_truth_pct": round(100.0 * cin / n, 2),
            "truth_scaff_in_cand_n": tin,
            "truth_scaff_in_cand_pct": round(100.0 * tin / n, 2),
            "mean_best_tanimoto": round(float(np.mean(tans)), 4),
            "mean_best_mcs_ring_ratio": round(float(np.mean(mcsr)), 4),
            "median_best_mcs_ring_ratio": round(float(np.median(mcsr)), 4),
            "mean_best_mcs_any_ratio": round(float(np.mean(mcsa)), 4),
            "mcs_ring_ge_050_n": sum(1 for x in mcsr if x >= 0.50),
            "mcs_ring_ge_050_pct": round(100.0 * sum(1 for x in mcsr if x >= 0.50) / n, 2),
        }
    return out


def main() -> None:
    t0 = time.time()
    datasets = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
    mids_dev04, truth, ans_info = _load_dev04_data(datasets)
    cache_dir = INPUTS / "track2_reach_v2" / "score_cache"
    ref = Reference(INPUTS / "isomer_rank" / "reference")
    idx = Index(INPUTS / "formula_to_isomer" / "index")
    pidx = VNG.RefParentIndex(idx, ref)
    lib_v1 = MEG.MMPLibrary.from_json(INPUTS / "track2_mmp_edit" / "coconut_mmp_lib.json")

    # Load not_generated_profile.json from track2_mmp2_neg_grounding for exact cross-check
    ng_prof_path = REPO_ROOT / "pipeline" / "results" / "track2_mmp2_neg_grounding" / "not_generated_profile.json"
    ng_prof = json.loads(ng_prof_path.read_text(encoding="utf-8"))

    # Check whether ref has search_modified_cosine; if not, inspect methods
    use_ref_search = hasattr(ref, "search_modified_cosine")
    print(f"Reference has search_modified_cosine: {use_ref_search}", flush=True)

    results_by_group: dict[str, Any] = {}
    all_details: dict[str, list[dict[str, Any]]] = {}

    for ds in datasets:
        mids = mids_dev04[ds]
        top2, seeds = _get_top_formulas_and_seeds(ds, mids, truth)
        g_wide = json.loads((cache_dir / f"{ds}_noref_wide_gen_v1.json").read_text(encoding="utf-8"))
        g_gly = json.loads((cache_dir / f"{ds}_noref_glyco_live_gen_v1.json").read_text(encoding="utf-8"))
        g_mmp = json.loads((cache_dir / f"{ds}_noref_mmp_live_gen_v1.json").read_text(encoding="utf-8"))
        merged_B = DRS.merge_reach_v2_sources(mids, g_wide["mB"], glyco_by_mol=g_gly["mB"], mmp_by_mol=g_mmp["mB"])

        er = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        flat_spec = VNS.load_flat_spectra(er / "spectra" / "spectra.parquet", mids)
        hidden, _ = LM.read_hide(er / "hide_noref.parquet", mids, ref)
        del_map = {m: set(truth.get(m, set())) for m in mids}

        # Identify right-formula misses outside merged_B (live shortlist)
        non_sl_right_f: list[str] = []
        for mid in mids:
            tset = del_map[mid]
            fk = ans_info.get(mid, {}).get("formula_key")
            if fk is None or fk not in top2.get(mid, []):
                continue
            in_sl = bool({str(g["key"]) for g in merged_B.get(mid, [])} & tset)
            if not in_sl:
                non_sl_right_f.append(mid)

        # For enveda + timsbench, reproduce exact a2_local_loss raw Stage-1 check to isolate the exact 15 + 3 = 18
        if ds in ("enveda_natural_products", "timsbench_plant_standards"):
            cfg = DRW.WideStage1Config(vnp1_cap=10, vnp2_cap=6, regio_cap=10, use_flare_v2=True)
            sub_tf = {m: top2.get(m, []) for m in non_sl_right_f}
            sub_seeds = {m: seeds.get(m, []) for m in non_sl_right_f}
            p1, _ = VNG.find_grounded_parents(
                non_sl_right_f, sub_tf, flat_spec, ref, pidx,
                hidden=hidden, excluded_parent_keys_by_mol=del_map,
                max_parents_per_mol=cfg.max_vnp1_parents, min_modcos=cfg.min_gen_vnp1_modcos,
            )
            v1_raw, _ = VNG.generate_grounded_virtual_candidates(p1, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=cfg.max_raw_vnp1_per_mol, processes=4)
            p2, _ = DRW.find_grounded_2step_parents(
                non_sl_right_f, sub_tf, flat_spec, ref, pidx,
                hidden=hidden, excluded_parent_keys_by_mol=del_map,
                max_parents_per_mol=cfg.max_vnp2_parents, min_modcos=cfg.min_gen_vnp2_modcos,
            )
            v2_raw, _ = DRW.generate_raw_2step_candidates(p2, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=cfg.max_raw_vnp2_per_mol, processes=4)
            vr_raw, _ = DRW.generate_raw_regio_swap_candidates(
                sub_seeds, idx, deleted_keys_by_mol=del_map,
                max_candidates_per_mol=cfg.max_raw_regio_per_mol,
                paired_cap_per_seed=cfg.paired_cap_per_seed,
                include_paired=cfg.include_paired, processes=4,
            )
            pm, _ = MEG.find_mmp_grounded_parents(
                non_sl_right_f, sub_tf, flat_spec, ref, pidx, lib_v1,
                hidden=hidden, excluded_parent_keys_by_mol=del_map,
                max_parents_per_mol=12, min_modcos=0.50,
            )
            vm_p, _ = MEG.generate_mmp_parent_edits(pm, idx, lib_v1, deleted_keys_by_mol=del_map, max_candidates_per_mol=64, max_products_per_parent=8)
            vm_s, _ = MEG.generate_mmp_seed_edits(sub_seeds, idx, lib_v1, deleted_keys_by_mol=del_map, max_candidates_per_mol=64, max_products_per_seed=12)

            raw_hits = set()
            for mid in non_sl_right_f:
                tset = del_map[mid]
                hit = False
                for src_d in (v1_raw, v2_raw, vr_raw, vm_p, vm_s):
                    for r in src_d.get(mid, ()):
                        if str(r.get("key", "")) in tset:
                            hit = True
                            break
                        s = str(r.get("smiles", "")).strip()
                        if s:
                            ck = structures.competition_key(s)
                            if ck and ck in tset:
                                hit = True
                                break
                    if hit:
                        break
                if hit:
                    raw_hits.add(mid)
            not_gen_a2 = [m for m in non_sl_right_f if m not in raw_hits]
        else:
            # For public_natural_products, use non_sl_right_f (right-formula misses outside live shortlist)
            not_gen_a2 = non_sl_right_f

        # Retrieve modcos >= 0.45 non-hidden grounded reference parents (VNG + MMP top-200 deltas)
        eval_mids = sorted(set(not_gen_a2) | set(ng_prof["datasets"].get(ds, {}).get("not_generated_mids", [])))
        eval_mids = [m for m in eval_mids if m in ans_info and m in set(mids)]
        sub_tf_eval = {m: top2.get(m, []) for m in eval_mids}
        flat_eval = VNS.load_flat_spectra(er / "spectra" / "spectra.parquet", eval_mids)
        hidden_eval, _ = LM.read_hide(er / "hide_noref.parquet", eval_mids, ref)
        del_eval = {m: del_map[m] for m in eval_mids}

        gp_mmp, _ = MEG.find_mmp_grounded_parents(
            eval_mids, sub_tf_eval, flat_eval, ref, pidx, lib_v1,
            hidden=hidden_eval, excluded_parent_keys_by_mol=del_eval,
            top_n_deltas=200, max_parents_per_mol=16, min_modcos=0.45,
        )
        gp_vng, _ = VNG.find_grounded_parents(
            eval_mids, sub_tf_eval, flat_eval, ref, pidx,
            hidden=hidden_eval, excluded_parent_keys_by_mol=del_eval,
            max_parents_per_mol=16, min_modcos=0.45,
        )
        parent_map: dict[str, list[dict[str, Any]]] = {}
        for mid in eval_mids:
            best_by_key: dict[str, dict[str, Any]] = {}
            for src in (gp_mmp, gp_vng):
                for p in src.get(mid, ()):
                    pk = str(p.get("parent_key", p.get("key", "")))
                    psmi = str(p.get("parent_smiles", p.get("smiles", "")))
                    pmc = float(p.get("modcos", p.get("best_modcos", 0.0)))
                    if not psmi:
                        continue
                    prev = best_by_key.get(pk)
                    if prev is None or pmc > prev["modcos"]:
                        best_by_key[pk] = {"key": pk, "smiles": psmi, "modcos": pmc}
            parent_map[mid] = sorted(best_by_key.values(), key=lambda x: -x["modcos"])[:16]

        mcs_lim = 16 if ds != "public_natural_products" else 3
        print(f"[{ds}] evaluating {len(not_gen_a2)} a2_not_generated molecules (mcs_lim={mcs_lim})...", flush=True)
        details_a2 = []
        for mid in not_gen_a2:
            details_a2.append(_eval_mol_overlap(mid, ans_info[mid]["smiles"], seeds.get(mid, []), parent_map.get(mid, []), mcs_limit=mcs_lim))
        all_details[f"{ds}_a2"] = details_a2
        results_by_group[f"{ds}_a2_not_generated"] = _summarize(details_a2)
        print(f"[{ds}] a2_not_generated n={len(not_gen_a2)} seeds={results_by_group[f'{ds}_a2_not_generated']['top5_seeds']} union={results_by_group[f'{ds}_a2_not_generated']['union']}", flush=True)

        # Also evaluate exact not_generated_profile.json mids (dev04 subset)
        prof_mids = [m for m in ng_prof["datasets"].get(ds, {}).get("not_generated_mids", []) if m in set(mids)]
        if prof_mids:
            details_prof = [
                _eval_mol_overlap(mid, ans_info[mid]["smiles"], seeds.get(mid, []), parent_map.get(mid, []), mcs_limit=mcs_lim)
                for mid in prof_mids
            ]
            all_details[f"{ds}_profile"] = details_prof
            results_by_group[f"{ds}_profile_not_generated_dev04"] = _summarize(details_prof)

    # Combined timsTOF (enveda + timsbench)
    comb_a2 = all_details["enveda_natural_products_a2"] + all_details["timsbench_plant_standards_a2"]
    results_by_group["timstof_combined_a2_not_generated"] = _summarize(comb_a2)
    comb_prof = all_details.get("enveda_natural_products_profile", []) + all_details.get("timsbench_plant_standards_profile", [])
    results_by_group["timstof_combined_profile_not_generated_dev04"] = _summarize(comb_prof)

    out = {
        "elapsed_s": round(time.time() - t0, 2),
        "casmi_files_read": 0,
        "summary_by_group": results_by_group,
        "timstof_a2_details": comb_a2,
        "timstof_profile_details": comb_prof,
    }
    out_path = OUT_DIR / "check1_scaffold_overlap.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
