"""Wave 7 Idea #33: Mandatory <20 min 0-CU CPU kill-test for offline Pickaxe / MetaCyc
1-2 step enzymatic COCONUT 2.0 virtual formula index.

Measures BOTH:
  - Arm A: Seed/Parent-grounded 1-2 step MetaCyc expansion (Top-10 Condition B known seeds
           + modcos >= 0.40 reference parents within ±180 Da, strictly honoring hide_noref
           and Condition B answer deletion).
  - Arm B: Static COCONUT 2.0 virtual-index upper bound + per-formula novel decoy count:
           B1 = exact 1-step across ALL in_coconut scaffolds (reported for ±60 Da and all ΔM);
           B2 = exact 2-step within ±60 Da using top-100 MetaCyc rules by coverage.

Target cohorts (zero CASMI reads):
  - `a2_18`: exact 15 Enveda + 3 TIMS Bench = 18 `not_generated` misses (`a2_local_loss.json`)
  - `prof_21`: exact 18 Enveda + 3 TIMS Bench = 21 `not_generated` right-formula misses (`not_generated_profile.json`)
  - `pub_np_50`: 50 deterministic `public_natural_products` `not_generated` dev04 misses

Kill-test gate:
  DROP immediately if < 3/18 (< 16.7%) exact IK14 answers are generated OR per-formula
  novel decoy count exceeds 500 after `NP_Score >= 0.5` + PAINS filtering (unless Arm A
  seed/parent-grounded expansion rescues >= 3/18 with bounded candidates/mol).
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from multiprocessing import get_context
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.formula import rules as frules
from pipeline.formula_to_isomer import pickaxe_virtual_index as PVI
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import library_match as LM
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS, ROOT
from pipeline.threading_guard import mp_worker_initializer

OUT_DIR = Path(__file__).resolve().parent
MINE_DIR = ROOT / "build" / "track2_pickaxe_enzymatic" / "mine_upstream"
RULES_TSV = MINE_DIR / "metacyc_generalized_rules.tsv"
COF_TSV = MINE_DIR / "metacyc_coreactants.tsv"
COV_TSV = MINE_DIR / "metacyc21_coverage.tsv"

# Worker globals (initialized once per worker process)
_W_RULESET_FULL: PVI.MetaCycRuleSet | None = None
_W_RULESET_TOP100: PVI.MetaCycRuleSet | None = None
_W_IDX: Index | None = None
_W_GLOBAL_EXCL: set[str] | None = None


def _init_worker(
    rules_path: str,
    cof_path: str,
    cov_path: str,
    index_path: str,
    global_excl: list[str],
) -> None:
    mp_worker_initializer(1)
    global _W_RULESET_FULL, _W_RULESET_TOP100, _W_IDX, _W_GLOBAL_EXCL
    _W_RULESET_FULL = PVI.MetaCycRuleSet.from_tsv(
        rules_path, cof_path, coverage_path=cov_path, include_cleavage=True,
        max_abs_mass_delta=200.0,
    )
    _W_RULESET_TOP100 = PVI.MetaCycRuleSet.from_tsv(
        rules_path, cof_path, coverage_path=cov_path, include_cleavage=False,
        max_1to1_rules=100, max_abs_mass_delta=100.0,
    )
    _W_IDX = Index(Path(index_path))
    _W_GLOBAL_EXCL = set(global_excl)


def _coconut_scaffolds_for_fk(
    idx: Index,
    fk: int,
    exclude_keys: set[str],
) -> list[tuple[str, str]]:
    """Return `(key14, smiles)` for all `in_coconut == True` entries of `fk` outside `exclude_keys`."""
    sp = idx.span(int(fk))
    if sp[1] <= sp[0]:
        return []
    tbl = idx.rows(sp)
    if tbl is None or tbl.num_rows == 0:
        return []
    mask = pc.equal(tbl["in_coconut"], True)
    sub = tbl.filter(mask)
    if sub.num_rows == 0:
        return []
    keys = sub["key"].to_pylist()
    smis = sub["smiles"].to_pylist()
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for k, s in zip(keys, smis):
        ks = str(k)
        if not s or ks in exclude_keys or ks in seen:
            continue
        seen.add(ks)
        out.append((ks, str(s)))
    return out


def _known_keys_for_fk(idx: Index, fk: int) -> set[str]:
    sp = idx.span(int(fk))
    if sp[1] <= sp[0]:
        return set()
    tbl = idx.rows(sp)
    if tbl is None or tbl.num_rows == 0:
        return set()
    return {str(k) for k in tbl["key"].to_pylist()}


def _eval_one_molecule(task: dict[str, Any]) -> dict[str, Any]:
    """Run Arm A (seed/parent 1-2 step) and Arm B (static COCONUT 1-step & 2-step) for one molecule."""
    assert _W_RULESET_FULL is not None
    assert _W_RULESET_TOP100 is not None
    assert _W_IDX is not None
    assert _W_GLOBAL_EXCL is not None

    t0 = time.time()
    mid = task["molecule_id"]
    ds = task["dataset"]
    tkeys = set(task["truth_keys"])
    tcounts = tuple(int(x) for x in task["target_counts"])
    tfk = int(task["target_fk"])
    ans_np_score = float(task["ans_np_score"])
    ans_pains_clean = bool(task["ans_pains_clean"])

    excl_reactants = _W_GLOBAL_EXCL | tkeys
    known_keys = _known_keys_for_fk(_W_IDX, tfk)

    # ---- ARM A: Seed/Parent-grounded 1-2 step ----
    arm_a_reactants = [(str(k), str(s)) for k, s in task["arm_a_reactants"]]
    hits_a = PVI.expand_reactants_to_target(
        reactants=arm_a_reactants,
        target_counts=tcounts,
        ruleset=_W_RULESET_FULL,
        exclude_reactant_keys=excl_reactants,
        known_keys=known_keys,
        deleted_keys=tkeys,
        steps=2,
        min_np_score=0.5,
        include_cleavage=True,
        max_products_per_rule=32,
        max_intermediates_per_reactant=256,
        max_total_candidates=2500,
        max_wall_seconds=20.0,
    )
    a_1step = {k: v for k, v in hits_a.items() if v.step_count == 1}
    a_1step_filt = {k: v for k, v in a_1step.items() if v.passes_np and v.passes_pains}
    a_all_filt = {k: v for k, v in hits_a.items() if v.passes_np and v.passes_pains}
    a_hit_keys = sorted(tkeys & set(hits_a.keys()))
    a_hit_info = (
        {
            "key": a_hit_keys[0],
            "step_count": hits_a[a_hit_keys[0]].step_count,
            "rule_path": hits_a[a_hit_keys[0]].rule_path,
            "parent_key": hits_a[a_hit_keys[0]].parent_key,
            "np_score": round(hits_a[a_hit_keys[0]].np_score, 4),
            "passes_np": hits_a[a_hit_keys[0]].passes_np,
            "passes_pains": hits_a[a_hit_keys[0]].passes_pains,
        }
        if a_hit_keys
        else None
    )

    # ---- ARM B1: Static COCONUT 1-step (exact formula-delta lookup across ALL 471k COCONUT) ----
    # Sort deltas by (abs(mass_delta), best coverage rank) and enforce <= 20s budget
    b1_hits_all: dict[str, PVI.FilteredProduct] = {}
    b1_hits_60da: dict[str, PVI.FilteredProduct] = {}
    b1_n_scaffolds_all = 0
    b1_n_scaffolds_60da = 0
    b1_cap_hit_all = False
    b1_cap_hit_60da = False
    b1_timed_out = False
    MAX_B1_DECOYS = 1500
    t_b1 = time.time()
    rule_rank_b1 = {r.name: i + 1 for i, r in enumerate(_W_RULESET_FULL.rules_1to1)}
    delta_items_b1 = sorted(
        _W_RULESET_FULL.by_delta.items(),
        key=lambda kv: (abs(float(kv[1][0].mass_delta)), min(rule_rank_b1[r.name] for r in kv[1])),
    )

    for delta, rules_for_d in delta_items_b1:
        if time.time() - t_b1 > 20.0:
            b1_timed_out = True
            break
        pcounts = tuple(int(tcounts[i] - delta[i]) for i in range(len(tcounts)))
        if any(c < 0 for c in pcounts):
            continue
        arr = np.asarray(pcounts, dtype=np.int32).reshape(1, -1)
        if not bool(frules.valid(arr)[0]):
            continue
        pfk = int(frules.pack_keys(arr)[0])
        scaffs = _coconut_scaffolds_for_fk(_W_IDX, pfk, excl_reactants)
        if not scaffs:
            continue
        mass_d = abs(float(rules_for_d[0].mass_delta))
        in_60 = mass_d <= 60.0
        b1_n_scaffolds_all += len(scaffs)
        if in_60:
            b1_n_scaffolds_60da += len(scaffs)

        for r_key, r_smi in scaffs:
            if time.time() - t_b1 > 20.0:
                b1_timed_out = True
                break
            rmol = Chem.MolFromSmiles(r_smi)
            if rmol is None:
                continue
            ratoms = PVI.mol_atom_counts(rmol)
            for rule in rules_for_d:
                for pm, pkey, psmi, _ in PVI.apply_rule_to_mol(
                    rmol, ratoms, rule, _W_RULESET_FULL.cof_mols, _W_RULESET_FULL.cof_atoms,
                    max_products=24, max_matches=64, target_counts=tcounts,
                ):
                    if pkey == r_key:
                        continue
                    if not PVI.is_novel_condition_b(pkey, known_keys, tkeys):
                        continue
                    is_ans = pkey in tkeys
                    if pkey not in b1_hits_all:
                        if is_ans or len(b1_hits_all) < MAX_B1_DECOYS:
                            np_val, p_clean = PVI.score_np_and_pains(pm)
                            fp = PVI.FilteredProduct(
                                key=pkey, smiles=psmi, formula_key=tfk,
                                np_score=np_val, passes_np=bool(np_val >= 0.5),
                                passes_pains=p_clean, step_count=1,
                                rule_path=rule.name, parent_key=r_key,
                            )
                            b1_hits_all[pkey] = fp
                            if in_60 and (is_ans or len(b1_hits_60da) < MAX_B1_DECOYS):
                                b1_hits_60da[pkey] = fp
                        else:
                            b1_cap_hit_all = True
                            if in_60:
                                b1_cap_hit_60da = True
                    elif in_60 and pkey not in b1_hits_60da:
                        if is_ans or len(b1_hits_60da) < MAX_B1_DECOYS:
                            b1_hits_60da[pkey] = b1_hits_all[pkey]
                        else:
                            b1_cap_hit_60da = True

    b1_all_filt = {k: v for k, v in b1_hits_all.items() if v.passes_np and v.passes_pains}
    b1_60_filt = {k: v for k, v in b1_hits_60da.items() if v.passes_np and v.passes_pains}
    b1_hit_keys = sorted(tkeys & set(b1_hits_all.keys()))
    b1_hit_info = (
        {
            "key": b1_hit_keys[0],
            "rule_path": b1_hits_all[b1_hit_keys[0]].rule_path,
            "parent_key": b1_hits_all[b1_hit_keys[0]].parent_key,
            "in_60da": b1_hit_keys[0] in b1_hits_60da,
            "np_score": round(b1_hits_all[b1_hit_keys[0]].np_score, 4),
            "passes_np": b1_hits_all[b1_hit_keys[0]].passes_np,
            "passes_pains": b1_hits_all[b1_hit_keys[0]].passes_pains,
        }
        if b1_hit_keys
        else None
    )

    # ---- ARM B2: Static COCONUT 2-step within ±60 Da (top-100 MetaCyc rules by coverage) ----
    # Precompute all distinct 2-step parent formulas F_parent = F_target - d1 - d2 with |m1+m2| <= 60 Da
    deltas_100 = list(_W_RULESET_TOP100.by_delta.keys())
    mass_of_d = {d: float(_W_RULESET_TOP100.by_delta[d][0].mass_delta) for d in deltas_100}
    parent_fks_2step: dict[tuple[int, ...], list[tuple[tuple[int, ...], tuple[int, ...]]]] = defaultdict(list)
    for d1 in deltas_100:
        m1 = mass_of_d[d1]
        for d2 in deltas_100:
            if abs(m1 + mass_of_d[d2]) > 60.0:
                continue
            pcounts = tuple(int(tcounts[i] - d1[i] - d2[i]) for i in range(len(tcounts)))
            if any(c < 0 for c in pcounts):
                continue
            # Require intermediate formula also valid (>= 0)
            icounts = tuple(int(pcounts[i] + d1[i]) for i in range(len(tcounts)))
            if any(c < 0 for c in icounts):
                continue
            parent_fks_2step[pcounts].append((d1, d2))

    # Collect COCONUT scaffolds for those 2-step parent formulas
    b2_scaffolds_total = 0
    b2_scaffolds_tested = 0
    b2_hits: dict[str, PVI.FilteredProduct] = {}
    b2_cap_hit = False
    b2_timed_out = False
    MAX_B2_SCAFFOLDS = 80
    MAX_B2_DECOYS = 1000
    t_b2 = time.time()

    scaff_jobs: list[tuple[float, tuple[int, ...], str, str]] = []
    for pcounts in parent_fks_2step.keys():
        arr = np.asarray(pcounts, dtype=np.int32).reshape(1, -1)
        if not bool(frules.valid(arr)[0]):
            continue
        pfk = int(frules.pack_keys(arr)[0])
        scaffs = _coconut_scaffolds_for_fk(_W_IDX, pfk, excl_reactants)
        if not scaffs:
            continue
        b2_scaffolds_total += len(scaffs)
        d_total = sum(
            (tcounts[i] - pcounts[i]) * PVI._ELEM_MASS[frules.ELEMENTS[i]]
            for i in range(len(tcounts))
        )
        for rk, rsmi in scaffs:
            scaff_jobs.append((abs(d_total), pcounts, rk, rsmi))

    scaff_jobs.sort(key=lambda x: (x[0], x[2]))
    for _, pcounts, r_key, r_smi in scaff_jobs[:MAX_B2_SCAFFOLDS]:
        if time.time() - t_b2 > 25.0:
            b2_timed_out = True
            break
        b2_scaffolds_tested += 1
        rmol = Chem.MolFromSmiles(r_smi)
        if rmol is None:
            continue
        ratoms = PVI.mol_atom_counts(rmol)
        pairs = parent_fks_2step[pcounts]
        d2_by_d1: dict[tuple[int, ...], list[tuple[int, ...]]] = defaultdict(list)
        for d1, d2 in pairs:
            d2_by_d1[d1].append(d2)

        for d1, d2_list in d2_by_d1.items():
            if time.time() - t_b2 > 25.0:
                b2_timed_out = True
                break
            icounts = tuple(int(pcounts[i] + d1[i]) for i in range(len(tcounts)))
            intermediates: dict[str, tuple[Chem.Mol, str]] = {}
            for rule1 in _W_RULESET_TOP100.by_delta.get(d1, ()):
                for imol, ikey, _, _ in PVI.apply_rule_to_mol(
                    rmol, ratoms, rule1, _W_RULESET_TOP100.cof_mols, _W_RULESET_TOP100.cof_atoms,
                    max_products=8, target_counts=icounts,
                ):
                    if ikey == r_key or ikey in excl_reactants:
                        continue
                    if ikey not in intermediates:
                        intermediates[ikey] = (imol, rule1.name)
                    if len(intermediates) >= 16:
                        break
                if len(intermediates) >= 16:
                    break

            for ikey, (imol, r1_name) in intermediates.items():
                iatoms = PVI.mol_atom_counts(imol)
                for d2 in d2_list:
                    for rule2 in _W_RULESET_TOP100.by_delta.get(d2, ()):
                        for pm, pkey, psmi, _ in PVI.apply_rule_to_mol(
                            imol, iatoms, rule2, _W_RULESET_TOP100.cof_mols, _W_RULESET_TOP100.cof_atoms,
                            max_products=8, target_counts=tcounts,
                        ):
                            if pkey == r_key or pkey == ikey:
                                continue
                            if not PVI.is_novel_condition_b(pkey, known_keys, tkeys):
                                continue
                            is_ans = pkey in tkeys
                            if pkey not in b2_hits:
                                if is_ans or len(b2_hits) < MAX_B2_DECOYS:
                                    np_val, p_clean = PVI.score_np_and_pains(pm)
                                    b2_hits[pkey] = PVI.FilteredProduct(
                                        key=pkey, smiles=psmi, formula_key=tfk,
                                        np_score=np_val, passes_np=bool(np_val >= 0.5),
                                        passes_pains=p_clean, step_count=2,
                                        rule_path=f"{r1_name}->{rule2.name}", parent_key=r_key,
                                    )
                                else:
                                    b2_cap_hit = True

    b2_filt = {k: v for k, v in b2_hits.items() if v.passes_np and v.passes_pains}
    b2_hit_keys = sorted(tkeys & set(b2_hits.keys()))
    b2_hit_info = (
        {
            "key": b2_hit_keys[0],
            "rule_path": b2_hits[b2_hit_keys[0]].rule_path,
            "parent_key": b2_hits[b2_hit_keys[0]].parent_key,
            "np_score": round(b2_hits[b2_hit_keys[0]].np_score, 4),
            "passes_np": b2_hits[b2_hit_keys[0]].passes_np,
            "passes_pains": b2_hits[b2_hit_keys[0]].passes_pains,
        }
        if b2_hit_keys
        else None
    )

    # Combined B1 U B2
    b12_raw_keys = set(b1_hits_all.keys()) | set(b2_hits.keys())
    b12_filt_keys = set(b1_all_filt.keys()) | set(b2_filt.keys())

    return {
        "molecule_id": mid,
        "dataset": ds,
        "is_a2_18": bool(task["is_a2_18"]),
        "is_prof_21": bool(task["is_prof_21"]),
        "formula": task["formula"],
        "truth_keys": sorted(tkeys),
        "ans_np_score": round(ans_np_score, 4),
        "ans_passes_np": bool(ans_np_score >= 0.5),
        "ans_pains_clean": ans_pains_clean,
        "n_known_isomers_for_formula": len(known_keys),
        "arm_a": {
            "n_reactants": len(arm_a_reactants),
            "raw_1step_count": len(a_1step),
            "filt_1step_count": len(a_1step_filt),
            "raw_12step_count": len(hits_a),
            "filt_12step_count": len(a_all_filt),
            "hit_raw_1step": bool(tkeys & set(a_1step.keys())),
            "hit_filt_1step": bool(tkeys & set(a_1step_filt.keys())),
            "hit_raw_12step": bool(tkeys & set(hits_a.keys())),
            "hit_filt_12step": bool(tkeys & set(a_all_filt.keys())),
            "hit_info": a_hit_info,
        },
        "arm_b1_static_1step": {
            "n_scaffolds_all": b1_n_scaffolds_all,
            "n_scaffolds_60da": b1_n_scaffolds_60da,
            "raw_all_count": len(b1_hits_all),
            "filt_all_count": len(b1_all_filt),
            "raw_60da_count": len(b1_hits_60da),
            "filt_60da_count": len(b1_60_filt),
            "cap_hit_all": b1_cap_hit_all,
            "cap_hit_60da": b1_cap_hit_60da,
            "hit_raw_all": bool(tkeys & set(b1_hits_all.keys())),
            "hit_filt_all": bool(tkeys & set(b1_all_filt.keys())),
            "hit_raw_60da": bool(tkeys & set(b1_hits_60da.keys())),
            "hit_filt_60da": bool(tkeys & set(b1_60_filt.keys())),
            "hit_info": b1_hit_info,
        },
        "arm_b2_static_2step_60da": {
            "n_scaffolds_total": b2_scaffolds_total,
            "n_scaffolds_tested": b2_scaffolds_tested,
            "raw_count": len(b2_hits),
            "filt_count": len(b2_filt),
            "cap_hit": b2_cap_hit,
            "timed_out": b2_timed_out,
            "hit_raw": bool(tkeys & set(b2_hits.keys())),
            "hit_filt": bool(tkeys & set(b2_filt.keys())),
            "hit_info": b2_hit_info,
        },
        "arm_b12_union": {
            "raw_count": len(b12_raw_keys),
            "filt_count": len(b12_filt_keys),
            "hit_raw": bool(tkeys & b12_raw_keys),
            "hit_filt": bool(tkeys & b12_filt_keys),
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }


def _find_modcos_parents_180da(
    mids: list[str],
    target_fk_by_mol: dict[str, list[int]],
    ds: str,
    ref: Reference,
    pidx: VNG.RefParentIndex,
    deltas: tuple[tuple[int, ...], ...],
    del_map: dict[str, set[str]],
    global_excl: set[str],
    min_modcos: float = 0.40,
    max_parents: int = 16,
) -> dict[str, list[tuple[str, str]]]:
    """Find up to `max_parents` reference parents with `modcos >= min_modcos` across MetaCyc
    1-step and 2-step deltas within `±180 Da`, delegating directly to `VNG.find_grounded_parents`
    (strictly honoring `hide_noref.parquet`, `del_map`, and `global_excl`)."""
    er = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
    flat_spec = VNS.load_flat_spectra(er / "spectra" / "spectra.parquet", mids)
    hidden_noref, _ = LM.read_hide(er / "hide_noref.parquet", mids, ref)
    excl_by_mol = {m: (global_excl | del_map.get(m, set())) for m in mids}
    raw_parents, _ = VNG.find_grounded_parents(
        mids,
        target_fk_by_mol,
        flat_spec,
        ref,
        pidx,
        deltas=deltas,
        hidden=hidden_noref,
        excluded_parent_keys_by_mol=excl_by_mol,
        max_parents_per_mol=max_parents,
        min_modcos=min_modcos,
    )
    out: dict[str, list[tuple[str, str]]] = {}
    for mid in mids:
        seen: set[str] = set()
        rows: list[tuple[str, str]] = []
        for p in raw_parents.get(mid, ()):
            pk = str(p["parent_key"])
            ps = str(p["parent_smiles"])
            if pk not in seen and ps:
                seen.add(pk)
                rows.append((pk, ps))
        out[mid] = rows
    return out


def _summarize_cohort(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"label": label, "n": 0}

    def _stats(vals: list[int]) -> dict[str, Any]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": round(float(np.mean(arr)), 2),
            "median": round(float(np.median(arr)), 1),
            "p90": round(float(np.percentile(arr, 90)), 1),
            "max": int(np.max(arr)),
            "frac_le_500": round(float(np.mean(arr <= 500)), 4),
        }

    return {
        "label": label,
        "n": n,
        "ans_passes_np_ge_0_5": sum(1 for r in rows if r["ans_passes_np"]),
        "ans_pains_clean": sum(1 for r in rows if r["ans_pains_clean"]),
        "ans_passes_both": sum(1 for r in rows if r["ans_passes_np"] and r["ans_pains_clean"]),
        "arm_a_seed_parent": {
            "recall_raw_1step": sum(1 for r in rows if r["arm_a"]["hit_raw_1step"]),
            "recall_filt_1step": sum(1 for r in rows if r["arm_a"]["hit_filt_1step"]),
            "recall_raw_12step": sum(1 for r in rows if r["arm_a"]["hit_raw_12step"]),
            "recall_filt_12step": sum(1 for r in rows if r["arm_a"]["hit_filt_12step"]),
            "decoys_filt_12step": _stats([r["arm_a"]["filt_12step_count"] for r in rows]),
            "decoys_raw_12step": _stats([r["arm_a"]["raw_12step_count"] for r in rows]),
        },
        "arm_b1_static_1step": {
            "recall_raw_60da": sum(1 for r in rows if r["arm_b1_static_1step"]["hit_raw_60da"]),
            "recall_filt_60da": sum(1 for r in rows if r["arm_b1_static_1step"]["hit_filt_60da"]),
            "recall_raw_all": sum(1 for r in rows if r["arm_b1_static_1step"]["hit_raw_all"]),
            "recall_filt_all": sum(1 for r in rows if r["arm_b1_static_1step"]["hit_filt_all"]),
            "decoys_filt_60da": _stats([r["arm_b1_static_1step"]["filt_60da_count"] for r in rows]),
            "decoys_filt_all": _stats([r["arm_b1_static_1step"]["filt_all_count"] for r in rows]),
            "n_cap_hit_60da": sum(1 for r in rows if r["arm_b1_static_1step"]["cap_hit_60da"]),
            "n_cap_hit_all": sum(1 for r in rows if r["arm_b1_static_1step"]["cap_hit_all"]),
        },
        "arm_b2_static_2step_60da": {
            "recall_raw": sum(1 for r in rows if r["arm_b2_static_2step_60da"]["hit_raw"]),
            "recall_filt": sum(1 for r in rows if r["arm_b2_static_2step_60da"]["hit_filt"]),
            "decoys_filt": _stats([r["arm_b2_static_2step_60da"]["filt_count"] for r in rows]),
            "n_cap_hit": sum(1 for r in rows if r["arm_b2_static_2step_60da"]["cap_hit"]),
        },
        "arm_b12_union": {
            "recall_raw": sum(1 for r in rows if r["arm_b12_union"]["hit_raw"]),
            "recall_filt": sum(1 for r in rows if r["arm_b12_union"]["hit_filt"]),
            "decoys_filt": _stats([r["arm_b12_union"]["filt_count"] for r in rows]),
        },
    }


def main() -> None:
    t_start = time.time()
    print("[kill_test_pickaxe] Loading global holdouts, cube, and target cohorts...", flush=True)
    global_excl = PVI.load_excluded_keys([
        REPO_ROOT / "legacy-pipeline" / "benchmark" / "frozen" / "final_slice_t1.txt",
        REPO_ROOT / "legacy-pipeline" / "benchmark" / "frozen" / "exclude_keys.txt",
    ])
    print(f"  Global excluded keys: {len(global_excl):,}", flush=True)

    # Validate MetaCyc rule provenance
    rs_meta = PVI.MetaCycRuleSet.from_tsv(
        RULES_TSV, COF_TSV, coverage_path=COV_TSV, include_cleavage=True,
        max_abs_mass_delta=200.0,
    )
    print(f"  MetaCyc rules: {rs_meta.provenance}", flush=True)

    datasets = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
    _, mols_df, base, _ = DC.load_cube(DC.resolve_cube_dir(), channels=[])
    truth = J._load_truth_keys(datasets, base=base)

    # Load exact 21 (enveda 18 + timsbench 3) from oracle_18_diagnosis.json & 15+3=18 mask via base_candidates
    o18 = json.loads((REPO_ROOT / "pipeline" / "results" / "track2_mmp2_neg_grounding" / "oracle_18_diagnosis.json").read_text())
    prof = json.loads((REPO_ROOT / "pipeline" / "results" / "track2_mmp2_neg_grounding" / "not_generated_profile.json").read_text())

    dev04_by_ds = {
        ds: set(mols_df[mols_df["dataset"] == ds]["molecule_id"].astype(str))
        for ds in datasets
    }

    target_mids_by_ds: dict[str, list[str]] = {
        "enveda_natural_products": [m["molecule_id"] for m in o18["datasets"]["enveda_natural_products"]["molecules"]],
        "timsbench_plant_standards": [m["molecule_id"] for m in o18["datasets"]["timsbench_plant_standards"]["molecules"]],
        "public_natural_products": [
            m for m in prof["datasets"]["public_natural_products"]["not_generated_mids"]
            if m in dev04_by_ds["public_natural_products"]
        ][:50],
    }

    # Load answers.parquet for exact SMILES, formula, counts, NP_Score, PAINS
    ans_info: dict[str, dict[str, Any]] = {}
    for ds in datasets:
        eval_dir = INPUTS / "evaluation" / ds
        adf = pq.read_table(sorted(eval_dir.glob("*/answers.parquet"))[-1]).to_pandas()
        want = set(target_mids_by_ds[ds])
        for r in adf.itertuples(index=False):
            mid = str(getattr(r, "case_id", getattr(r, "molecule_id", "")))
            if mid not in want:
                continue
            smi = str(getattr(r, "answer_smiles", getattr(r, "smiles", "")) or "")
            m = Chem.MolFromSmiles(smi)
            cvec = PVI.mol_neutral_counts_vec(m)
            fk = PVI.counts_to_formula_key(cvec)
            em = float(Descriptors.ExactMolWt(m))
            np_val, pains_clean = PVI.score_np_and_pains(m)
            ans_info[mid] = {
                "smiles": smi,
                "formula": str(getattr(r, "formula", "") or ""),
                "target_counts": cvec,
                "target_fk": fk,
                "exact_mass": em,
                "ans_np_score": np_val,
                "ans_pains_clean": pains_clean,
                "truth_keys": sorted(truth.get(mid, set())),
            }

    # Determine exact a2_18 membership (true formula in top-2 of base_candidates by formula_rank)
    a2_18_set: set[str] = set(target_mids_by_ds["timsbench_plant_standards"])
    b_env = base[base["dataset"] == "enveda_natural_products"]
    for mid in target_mids_by_ds["enveda_natural_products"]:
        bm = b_env[b_env["molecule_id"] == mid]
        fks_b = list(dict.fromkeys(bm.sort_values("formula_rank")["formula_key"].astype(int).tolist()))[:2]
        if ans_info[mid]["target_fk"] in fks_b:
            a2_18_set.add(mid)
    print(f"  Target counts: a2_18={len(a2_18_set)}, prof_21={len(target_mids_by_ds['enveda_natural_products']) + len(target_mids_by_ds['timsbench_plant_standards'])}, pub_np_50={len(target_mids_by_ds['public_natural_products'])}", flush=True)

    # Build Arm A reactants: Top-10 Condition B seeds + modcos >= 0.40 reference parents within ±180 Da
    idx = Index(INPUTS / "formula_to_isomer" / "index")
    ref = Reference(INPUTS / "isomer_rank" / "reference")
    pidx = VNG.RefParentIndex(idx, ref)

    # All 1-step MetaCyc deltas + top-100 2-step sum deltas within ±180 Da
    rs_top100 = PVI.MetaCycRuleSet.from_tsv(
        RULES_TSV, COF_TSV, coverage_path=COV_TSV, include_cleavage=False, max_1to1_rules=100,
    )
    delta_set: set[tuple[int, ...]] = set()
    for d, rlist in rs_meta.by_delta.items():
        if abs(float(rlist[0].mass_delta)) <= 180.0:
            delta_set.add(d)
    d100_list = list(rs_top100.by_delta.keys())
    m100 = {d: float(rs_top100.by_delta[d][0].mass_delta) for d in d100_list}
    for d1 in d100_list:
        for d2 in d100_list:
            if abs(m100[d1] + m100[d2]) <= 180.0:
                delta_set.add(tuple(int(d1[i] + d2[i]) for i in range(len(d1))))
    active_deltas = tuple(sorted(delta_set))
    print(f"  Active 1-2 step MetaCyc deltas within ±180Da: {len(active_deltas)}", flush=True)

    tasks: list[dict[str, Any]] = []
    for ds in datasets:
        mids = target_mids_by_ds[ds]
        del_map = {m: set(truth.get(m, set())) for m in mids}
        # Top-10 Condition B seeds from frozen wave_d_s4_t1a noref ranked.parquet
        rk_df = pq.read_table(INPUTS / "frozen_baselines" / "wave_d_s4_t1a" / ds / "noref" / "ranked.parquet").to_pandas()
        by_m = {str(m): g.sort_values("rank", kind="mergesort") for m, g in rk_df.groupby("molecule_id", sort=False)}
        # Grounded reference parents within ±180 Da
        t_par = time.time()
        ref_parents = _find_modcos_parents_180da(
            mids, {m: [ans_info[m]["target_fk"]] for m in mids}, ds, ref, pidx,
            deltas=active_deltas, del_map=del_map, global_excl=global_excl,
            min_modcos=0.40, max_parents=16,
        )
        print(f"  [{ds}] Found ±180Da modcos>=0.40 ref parents for {len(mids)} mols in {time.time()-t_par:.1f}s", flush=True)

        for mid in mids:
            tkeys = del_map[mid]
            excl = global_excl | tkeys
            reactants: list[tuple[str, str]] = []
            seen_r: set[str] = set()
            df = by_m.get(mid)
            if df is not None and not df.empty:
                dfb = df[~df["key"].astype(str).isin(excl)].head(10)
                for r in dfb.itertuples(index=False):
                    rk = str(r.key)
                    rs = str(r.smiles)
                    if rk not in seen_r and rs:
                        seen_r.add(rk)
                        reactants.append((rk, rs))
            for rk, rs in ref_parents.get(mid, []):
                if rk not in seen_r and rk not in excl and rs:
                    seen_r.add(rk)
                    reactants.append((rk, rs))

            info = ans_info[mid]
            tasks.append({
                "molecule_id": mid,
                "dataset": ds,
                "is_a2_18": mid in a2_18_set,
                "is_prof_21": ds in ("enveda_natural_products", "timsbench_plant_standards"),
                "formula": info["formula"],
                "truth_keys": info["truth_keys"],
                "target_counts": info["target_counts"],
                "target_fk": info["target_fk"],
                "ans_np_score": info["ans_np_score"],
                "ans_pains_clean": info["ans_pains_clean"],
                "arm_a_reactants": reactants,
            })

    # Run parallel kill-test across 16 CPU workers (<= budget_cores=28)
    n_workers = 16
    print(f"[kill_test_pickaxe] Launching {len(tasks)} molecules across {n_workers} workers...", flush=True)
    results: list[dict[str, Any]] = []
    ctx = get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=ctx,
        initializer=_init_worker,
        initargs=(
            str(RULES_TSV),
            str(COF_TSV),
            str(COV_TSV),
            str(INPUTS / "formula_to_isomer" / "index"),
            sorted(global_excl),
        ),
    ) as ex:
        futs = [ex.submit(_eval_one_molecule, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), start=1):
            res = fut.result()
            results.append(res)
            if i <= 10 or i % 5 == 0 or i == len(tasks):
                print(
                    f"  Progress {i:2d}/{len(tasks)} ({time.time()-t_start:5.1f}s) | "
                    f"{res['molecule_id']} ({res['formula']}, {res['elapsed_sec']}s) "
                    f"A={res['arm_a']['hit_filt_12step']}(n={res['arm_a']['filt_12step_count']}) "
                    f"B1={res['arm_b1_static_1step']['hit_filt_all']}(dec60={res['arm_b1_static_1step']['filt_60da_count']},all={res['arm_b1_static_1step']['filt_all_count']}) "
                    f"B2={res['arm_b2_static_2step_60da']['hit_filt']}(dec={res['arm_b2_static_2step_60da']['filt_count']})",
                    flush=True,
                )
    results.sort(key=lambda r: (r["dataset"], r["molecule_id"]))

    rows_a2_18 = [r for r in results if r["is_a2_18"]]
    rows_prof_21 = [r for r in results if r["is_prof_21"]]
    rows_pub_50 = [r for r in results if r["dataset"] == "public_natural_products"]

    summary = {
        "provenance": {
            "upstream_repo": "https://github.com/tyo-nu/MINE-Database",
            "upstream_commit": "25acc1c835797d5ae741f7609086c3f75c5df04c",
            "licence": "MIT",
            "metacyc_rules": rs_meta.provenance,
            "n_global_excluded_keys": len(global_excl),
            "casmi_files_read": 0,
            "gpu_cu_spent": 0.0,
        },
        "cohorts": {
            "a2_18": _summarize_cohort(rows_a2_18, "a2_18 (enveda_0_4 + timsbench exact a2_local_loss)"),
            "prof_21": _summarize_cohort(rows_prof_21, "prof_21 (enveda_0_4 + timsbench not_generated_profile)"),
            "pub_np_50": _summarize_cohort(rows_pub_50, "pub_np_50 (public_natural_products dev04 slice)"),
        },
        "elapsed_sec": round(time.time() - t_start, 2),
        "molecules": results,
    }

    out_path = OUT_DIR / "kill_test_results.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[kill_test_pickaxe] Wrote {out_path} in {summary['elapsed_sec']}s", flush=True)
    print(json.dumps(summary["cohorts"], indent=2), flush=True)


if __name__ == "__main__":
    main()
