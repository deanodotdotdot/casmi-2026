"""PG-06 Bucket 3 — Transform Grammar & 2-Hop Biosynthetic SMIRKS Oracle.

Starting from the top-5 closest structural COCONUT/ref parents per missed Condition-B target
(strictly excluding self-IK14!), evaluates exact `IK14` recall AND exact candidate count /
branching factor on CPU across 4 regimes:
  (1) `curated_1hop`: 1-hop application of current `VNG.CURATED_REACTIONS` (65 reactions)
  (2) `curated_2hop`: exact delta-targeted 2-hop application of `VNG.CURATED_REACTIONS`
      (`d1 + d2 == F_target - F_parent`)
  (3) `expanded_1hop`: 1-hop application of `CURATED_REACTIONS + EXPANDED_BIOSYNTHETIC_REACTIONS`
  (4) `expanded_2hop`: exact delta-targeted 2-hop application of `CURATED + EXPANDED`

The expanded biosynthetic SMIRKS library adds the 5 requested natural-product reaction classes:
  - Prenylation + oxirane/pyran cyclization (chromene/chroman/dihydrobenzofuran/geranyl)
  - Oxidative lactonization / Baeyer-Villiger (ketone -> ester/lactone, gamma/delta lactonization)
  - C-glycosylation / deoxy-sugar attachment (C-hexosyl, C-deoxyhexosyl, C-pentosyl, O-dideoxyhexosyl)
  - Decarboxylation variants (oxidative decarboxylation, ester demethoxycarbonylation)
  - Epoxide <-> vicinal diol (+ Meinwald rearrangement, methylenedioxy)

Outputs:
  - `pipeline/results/pregate_pg06_reach_funnel_oracle/bucket3_smirks_oracle.json`
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import sys
import time
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

from pipeline.formula import rules
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.results.pregate_pg06_reach_funnel_oracle import common as C
from pipeline.threading_guard import mp_worker_initializer

RDLogger.DisableLog("rdApp.*")

N_WORKERS = 8
MAX_INTERMEDIATES_PER_D1 = 12
MAX_PRODUCTS_PER_RXN = 10
MAX_PRODUCTS_HOP2 = 6


def _d(**elems: int) -> tuple[int, ...]:
    return VNG._delta(**elems)


EXPANDED_BIOSYNTHETIC_REACTIONS: tuple[VNG.Reaction, ...] = (
    # 1. Prenylation + oxirane / pyran cyclization
    VNG.Reaction(
        "prenyl_phenol_to_chromene",
        "[c:1]([O;H1:2]):[c:3][CH2][CH1]=[C]([CH3])[CH3]>>[c:1]1[O:2]C(C)(C)C=C[c:3]1",
        _d(H=-2),
        "prenyl_cyclization",
        1,
        8,
    ),
    VNG.Reaction(
        "prenyl_phenol_to_chroman",
        "[c:1]([O;H1:2]):[c:3][CH2][CH1]=[C]([CH3])[CH3]>>[c:1]1[O:2]C(C)(C)CC[c:3]1",
        _d(),
        "prenyl_cyclization",
        1,
        8,
    ),
    VNG.Reaction(
        "prenyl_phenol_to_dihydrobenzofuran",
        "[c:1]([O;H1:2]):[c:3][CH2][CH1]=[C]([CH3])[CH3]>>[c:1]1[O:2]C(C(C)(C)O)C[c:3]1",
        _d(O=1),
        "prenyl_cyclization",
        1,
        8,
    ),
    VNG.Reaction(
        "direct_chromene_annulation",
        "[c:1]([O;H1:2]):[c;H1:3]>>[c:1]1[O:2]C(C)(C)C=C[c:3]1",
        _d(C=5, H=6),
        "prenyl_cyclization",
        2,
        8,
    ),
    VNG.Reaction(
        "direct_chroman_annulation",
        "[c:1]([O;H1:2]):[c;H1:3]>>[c:1]1[O:2]C(C)(C)CC[c:3]1",
        _d(C=5, H=8),
        "prenyl_cyclization",
        2,
        8,
    ),
    VNG.Reaction(
        "prenyl_oxirane_cyclization",
        "[c:1]([O;H1:2]):[c:3][CH2][C:4]1[O][C:5]1([CH3])[CH3]>>[c:1]1[O:2][C:5](C)(C)[C:4](O)C[c:3]1",
        _d(),
        "prenyl_cyclization",
        1,
        8,
    ),
    VNG.Reaction(
        "c_geranylation_arom",
        "[c;H1:1]>>[c:1]CC=C(C)CCC=C(C)C",
        _d(C=10, H=16),
        "prenyl_cyclization",
        2,
        6,
    ),
    VNG.Reaction(
        "o_geranylation",
        "[O;H1;!$(O-C=O):1]>>[O:1]CC=C(C)CCC=C(C)C",
        _d(C=10, H=16),
        "prenyl_cyclization",
        2,
        6,
    ),
    # 2. Oxidative lactonization / Baeyer-Villiger
    VNG.Reaction(
        "baeyer_villiger_ketone",
        "[#6:1][C;!$(C-[O,N,S]):2](=[O:3])[#6:4]>>[#6:1][O][C:2](=[O:3])[#6:4]",
        _d(O=1),
        "lactonization_bv",
        2,
        8,
    ),
    VNG.Reaction(
        "gamma_lactonization",
        "[O;H1][C:1](=[O:2])[#6:3][#6:4][#6:5][O;H1:6]>>[C:1]1(=[O:2])[#6:3][#6:4][#6:5][O:6]1",
        _d(H=-2, O=-1),
        "lactonization_bv",
        1,
        6,
    ),
    VNG.Reaction(
        "delta_lactonization",
        "[O;H1][C:1](=[O:2])[#6:3][#6:4][#6:5][#6:6][O;H1:7]>>[C:1]1(=[O:2])[#6:3][#6:4][#6:5][#6:6][O:7]1",
        _d(H=-2, O=-1),
        "lactonization_bv",
        1,
        6,
    ),
    VNG.Reaction(
        "oxidative_lactonization_o_methyl",
        "[c:1]([C:2](=[O:3])[O;H1]):[c:4][CH3:5]>>[c:1]1[C:2](=[O:3])O[CH2:5][c:4]1",
        _d(H=-2),
        "lactonization_bv",
        1,
        6,
    ),
    VNG.Reaction(
        "ether_to_lactone",
        "[#6;R:1][O;R:2][CH2;R:3][#6;R:4]>>[#6:1][O:2][C:3](=O)[#6:4]",
        _d(H=-2, O=1),
        "lactonization_bv",
        2,
        8,
    ),
    # 3. C-glycosylation / deoxy-sugar attachment
    VNG.Reaction(
        "c_hexosylation_arom",
        "[c;H1:1]>>[c:1]C1OC(CO)C(O)C(O)C1O",
        _d(C=6, H=10, O=5),
        "c_glycosylation",
        2,
        8,
    ),
    VNG.Reaction(
        "c_deoxyhexosylation_arom",
        "[c;H1:1]>>[c:1]C1OC(C)C(O)C(O)C1O",
        _d(C=6, H=10, O=4),
        "c_glycosylation",
        2,
        8,
    ),
    VNG.Reaction(
        "c_pentosylation_arom",
        "[c;H1:1]>>[c:1]C1OCC(O)C(O)C1O",
        _d(C=5, H=8, O=4),
        "c_glycosylation",
        2,
        8,
    ),
    VNG.Reaction(
        "o_dideoxyhexosylation",
        "[O;H1:1]>>[O:1]C1OC(C)C(O)C(O)C1",
        _d(C=6, H=10, O=3),
        "c_glycosylation",
        2,
        8,
    ),
    VNG.Reaction(
        "o_dedideoxyhexosylation",
        "[#6:1][O;X2:2][C;R1]1[O;R1][C;R1]([CH3])[C;R1]([O;H1])[C;R1]([O;H1])[CH2;R1]1>>[#6:1][O;H1:2]",
        _d(C=-6, H=-10, O=-3),
        "c_glycosylation",
        1,
        6,
    ),
    VNG.Reaction(
        "c_dedeoxyhexosylation_arom",
        "[c:1][C;R1]1[O;R1][C;R1]([CH3])[C;R1]([O;H1])[C;R1]([O;H1])[C;R1]1([O;H1])>>[c:1]",
        _d(C=-6, H=-10, O=-4),
        "c_glycosylation",
        1,
        6,
    ),
    VNG.Reaction(
        "c_depentosylation_arom",
        "[c:1][C;R1]1[O;R1][CH2;R1][C;R1]([O;H1])[C;R1]([O;H1])[C;R1]1([O;H1])>>[c:1]",
        _d(C=-5, H=-8, O=-4),
        "c_glycosylation",
        1,
        6,
    ),
    # 4. Decarboxylation variants
    VNG.Reaction(
        "oxidative_decarboxylation_alpha_oh",
        "[C;H1,H2:1]([O;H1:2])C(=O)[O;H1]>>[C:1]=[O:2]",
        _d(C=-1, H=-2, O=-2),
        "decarboxylation_ext",
        1,
        6,
    ),
    VNG.Reaction(
        "ester_demethoxycarbonylation",
        "[#6:1]C(=O)O[CH3]>>[#6:1]",
        _d(C=-2, H=-2, O=-2),
        "decarboxylation_ext",
        1,
        6,
    ),
    # 5. Epoxide -> vicinal diol (& reverse + Meinwald + methylenedioxy)
    VNG.Reaction(
        "epoxide_to_vicinal_diol",
        "[C:1]1[O;X2][C:2]1>>[C:1]([O;H1])[C:2]([O;H1])",
        _d(H=2, O=1),
        "epoxide_diol",
        1,
        8,
    ),
    VNG.Reaction(
        "vicinal_diol_to_epoxide",
        "[C;X4:1]([O;H1])-[C;X4:2]([O;H1])>>[C:1]1[O][C:2]1",
        _d(H=-2, O=-1),
        "epoxide_diol",
        2,
        8,
    ),
    VNG.Reaction(
        "epoxide_meinwald_ketone",
        "[C;H1:1]1[O;X2][C:2]1>>[C:1](=O)[C:2]",
        _d(),
        "epoxide_diol",
        2,
        6,
    ),
    VNG.Reaction(
        "o_methylenedioxy_formation",
        "[c:1]([O;H1:2]):[c:3]([O;H1:4])>>[c:1]1[O:2][CH2][O:4][c:3]1",
        _d(C=1),
        "epoxide_diol",
        1,
        6,
    ),
    VNG.Reaction(
        "o_methylenedioxy_cleavage",
        "[c:1]1[O:2][CH2][O:4][c:3]1>>[c:1]([O;H1:2]):[c:3]([O;H1:4])",
        _d(C=-1),
        "epoxide_diol",
        1,
        6,
    ),
)

ALL_EXPANDED_REACTIONS: tuple[VNG.Reaction, ...] = VNG.CURATED_REACTIONS + EXPANDED_BIOSYNTHETIC_REACTIONS


def _build_delta_tables(reactions: Sequence[VNG.Reaction]):
    by_delta: dict[tuple[int, ...], list[VNG.Reaction]] = defaultdict(list)
    for r in reactions:
        by_delta[r.delta].append(r)
    deltas = list(by_delta.keys())
    two_hop: dict[tuple[int, ...], list[tuple[tuple[int, ...], tuple[int, ...]]]] = defaultdict(list)
    for d1 in deltas:
        for d2 in deltas:
            # Skip exact inverse pair d1 + d2 == 0 unless d1 != -d2 (or allow d1+d2==0 for regioisomerization)
            s = tuple(int(a + b) for a, b in zip(d1, d2))
            two_hop[s].append((d1, d2))
    return dict(by_delta), dict(two_hop)


_COMPILED_LOCAL: dict[str, Any] = {}


def _compile_local(rxn: VNG.Reaction):
    c = _COMPILED_LOCAL.get(rxn.name)
    if c is None:
        c = AllChem.ReactionFromSmarts(rxn.smirks)
        c.Initialize()
        _COMPILED_LOCAL[rxn.name] = c
    return c


def apply_rxn_exact(mol, rxn: VNG.Reaction, target_counts: np.ndarray, max_products: int = MAX_PRODUCTS_PER_RXN) -> list[str]:
    """Apply `rxn` to RDKit `mol`, returning sanitized canonical stereo-free SMILES matching `target_counts`."""
    crxn = _compile_local(rxn)
    try:
        prods = crxn.RunReactants((mol,), maxProducts=max(48, max_products * 4))
    except Exception:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for ptuple in prods:
        if not ptuple:
            continue
        pmol = ptuple[0]
        try:
            Chem.SanitizeMol(pmol)
        except Exception:
            continue
        if len(Chem.GetMolFrags(pmol)) != 1:
            continue
        c = VNG._mol_neutral_counts(pmol)
        if c is None or not np.array_equal(c, target_counts):
            continue
        Chem.RemoveStereochemistry(pmol)
        smi = Chem.MolToSmiles(pmol, canonical=True, isomericSmiles=False)
        if smi and smi not in seen:
            seen.add(smi)
            out.append(smi)
            if len(out) >= max_products:
                break
    return out


_TABLES_CACHE: dict[str, Any] = {}


def _get_tables():
    if not _TABLES_CACHE:
        _TABLES_CACHE["cur"] = _build_delta_tables(VNG.CURATED_REACTIONS)
        _TABLES_CACHE["exp"] = _build_delta_tables(ALL_EXPANDED_REACTIONS)
    return _TABLES_CACHE["cur"], _TABLES_CACHE["exp"]


def _eval_one_target_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Evaluate 1-hop & 2-hop curated vs expanded SMIRKS for one missed target from its top-5 parents."""
    (cur_by_d, cur_2h), (exp_by_d, exp_2h) = _get_tables()

    mid = task["molecule_id"]
    ds = task["dataset"]
    t_counts = np.asarray(task["target_counts"], dtype=np.int64)
    truth_ik14s = set(task["truth_ik14s"])
    parents = task["parents"]  # list of {parent_ik14, parent_smiles, parent_counts, tanimoto}

    def _run_regime(by_d, two_h, allow_2hop: bool) -> dict[str, Any]:
        # Deduplicate by canonical stereo-free SMILES FIRST before calling competition_key (10x faster, exact!)
        smi_route: dict[str, dict[str, Any]] = {}
        n_1hop_smis = 0
        n_2hop_smis = 0
        n_delta_matched_parents = 0

        for p in parents:
            pik = p["parent_ik14"]
            if pik in truth_ik14s:
                continue  # Strict self-IK14 guard
            pmol = VNG._prepare_parent_mol(p["parent_smiles"])
            if pmol is None:
                continue
            p_counts = np.asarray(p["parent_counts"], dtype=np.int64)
            d_tot = tuple(int(x) for x in (t_counts - p_counts).tolist())

            parent_matched_any = False

            # 1-hop
            rxns_1 = by_d.get(d_tot, ())
            if rxns_1:
                parent_matched_any = True
                for rxn in rxns_1:
                    for smi in apply_rxn_exact(pmol, rxn, t_counts, max_products=MAX_PRODUCTS_PER_RXN):
                        if smi not in smi_route:
                            smi_route[smi] = {
                                "hops": 1,
                                "rxn": rxn.name,
                                "cat": rxn.category,
                                "parent_ik14": pik,
                                "parent_tanimoto": p["tanimoto"],
                            }
                            n_1hop_smis += 1

            # 2-hop
            if allow_2hop:
                pairs = two_h.get(d_tot, ())
                if pairs:
                    parent_matched_any = True
                    by_d1: dict[tuple[int, ...], list[tuple[int, ...]]] = defaultdict(list)
                    for d1, d2 in pairs:
                        by_d1[d1].append(d2)
                    for d1, d2_list in by_d1.items():
                        inter_counts = p_counts + np.asarray(d1, dtype=np.int64)
                        if (inter_counts < 0).any() or (inter_counts > rules.KEY_MAX).any():
                            continue
                        if not rules.valid(inter_counts)[0]:
                            continue
                        inter_smis: list[tuple[str, str]] = []
                        seen_inter: set[str] = set()
                        for r1 in by_d.get(d1, ()):
                            for ismi in apply_rxn_exact(pmol, r1, inter_counts, max_products=6):
                                if ismi not in seen_inter:
                                    seen_inter.add(ismi)
                                    inter_smis.append((ismi, r1.name))
                                    if len(inter_smis) >= MAX_INTERMEDIATES_PER_D1:
                                        break
                            if len(inter_smis) >= MAX_INTERMEDIATES_PER_D1:
                                break
                        for ismi, r1_name in inter_smis:
                            imol = Chem.MolFromSmiles(ismi)
                            if imol is None:
                                continue
                            for d2 in d2_list:
                                for r2 in by_d.get(d2, ()):
                                    for psmi in apply_rxn_exact(imol, r2, t_counts, max_products=MAX_PRODUCTS_HOP2):
                                        if psmi not in smi_route:
                                            smi_route[psmi] = {
                                                "hops": 2,
                                                "rxn": f"{r1_name} -> {r2.name}",
                                                "cat": f"{r2.category}",
                                                "parent_ik14": pik,
                                                "parent_tanimoto": p["tanimoto"],
                                            }
                                            n_2hop_smis += 1
            if parent_matched_any:
                n_delta_matched_parents += 1

        all_keys: set[str] = set()
        hit_ik14 = False
        hit_route = None
        for smi, rmeta in smi_route.items():
            try:
                m = Chem.MolFromSmiles(smi)
                if m is None:
                    continue
                ik = Chem.MolToInchiKey(m)
            except Exception:
                continue
            if not ik:
                continue
            ik14 = ik[:14]
            all_keys.add(ik14)
            if ik14 in truth_ik14s and not hit_ik14:
                hit_ik14 = True
                hit_route = rmeta

        return {
            "hit_ik14": hit_ik14,
            "n_unique_ik14": len(all_keys),
            "n_1hop_cands": n_1hop_smis,
            "n_2hop_cands": n_2hop_smis,
            "n_delta_matched_parents": n_delta_matched_parents,
            "hit_route": hit_route,
        }

    return {
        "molecule_id": mid,
        "dataset": ds,
        "top1_tanimoto": parents[0]["tanimoto"] if parents else 0.0,
        "curated_1hop": _run_regime(cur_by_d, cur_2h, allow_2hop=False),
        "curated_2hop": _run_regime(cur_by_d, cur_2h, allow_2hop=True),
        "expanded_1hop": _run_regime(exp_by_d, exp_2h, allow_2hop=False),
        "expanded_2hop": _run_regime(exp_by_d, exp_2h, allow_2hop=True),
    }


def _summarize_regime(results: list[dict[str, Any]], key: str) -> dict[str, Any]:
    n = len(results)
    if n == 0:
        return {"n": 0}
    hits = [r for r in results if r[key]["hit_ik14"]]
    cands = [r[key]["n_unique_ik14"] for r in results]
    nz_cands = [c for c in cands if c > 0]
    routes = [r[key]["hit_route"] for r in hits if r[key]["hit_route"]]
    return {
        "n_targets": n,
        "ik14_hits": len(hits),
        "ik14_recall": round(len(hits) / n, 4),
        "targets_with_ge1_cand": len(nz_cands),
        "total_unique_candidates": int(sum(cands)),
        "mean_branching_per_target": round(float(np.mean(cands)), 2),
        "median_branching_per_target": round(float(np.median(cands)), 2),
        "p90_branching_per_target": round(float(np.percentile(cands, 90)), 2),
        "mean_branching_per_parent": round(float(np.mean(cands)) / 5.0, 2),
        "sample_hit_routes": routes[:12],
    }


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    t0 = time.time()
    _log("=== PG-06 Bucket 3: 2-Hop & Expanded Biosynthetic SMIRKS Oracle ===")

    top5_pq = C.WORK_BUILD / "bucket1_top5_parents.parquet"
    if not top5_pq.is_file():
        raise FileNotFoundError(f"Run bucket1_parent_proximity.py first: missing {top5_pq}")
    top5_df = pq.read_table(top5_pq).to_pandas()
    targets = C.load_dev04_targets(C.NP_DATASETS)

    # All missed NP04 Condition-B targets (`live_B_hit == False`)
    missed = targets[~targets["live_B_hit"]].copy().reset_index(drop=True)
    _log(
        f"Evaluating {len(missed):,} missed NP04 Condition-B targets "
        f"(enveda={(missed['dataset']=='enveda_natural_products').sum()}, "
        f"timsbench={(missed['dataset']=='timsbench_plant_standards').sum()}, "
        f"public_np={(missed['dataset']=='public_natural_products').sum()})"
    )

    p_by_mol: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in top5_df[top5_df["molecule_id"].isin(set(missed["molecule_id"]))].sort_values("rank_k").itertuples(index=False):
        pc = rules.unpack_keys(np.array([int(r.parent_formula_key)], dtype=np.uint64))[0]
        p_by_mol[str(r.molecule_id)].append({
            "parent_ik14": str(r.parent_ik14),
            "parent_smiles": str(r.parent_smiles),
            "parent_counts": pc.tolist(),
            "tanimoto": float(r.tanimoto),
        })

    tasks: list[dict[str, Any]] = []
    for r in missed.itertuples(index=False):
        mid = str(r.molecule_id)
        tc = rules.unpack_keys(np.array([int(r.formula_key)], dtype=np.uint64))[0]
        tasks.append({
            "molecule_id": mid,
            "dataset": str(r.dataset),
            "target_counts": tc.tolist(),
            "truth_ik14s": sorted(set(str(r.truth_ik14_csv).split(","))),
            "parents": p_by_mol.get(mid, [])[:5],
        })

    _log(f"Running SMIRKS oracle across {len(tasks)} targets on {N_WORKERS} CPU workers...")
    ctx = get_context("spawn")
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=N_WORKERS, mp_context=ctx, initializer=mp_worker_initializer) as ex:
        for idx_r, res in enumerate(ex.map(_eval_one_target_worker, tasks, chunksize=4), start=1):
            results.append(res)
            if idx_r % 50 == 0 or idx_r == len(tasks):
                _log(f"  progress: {idx_r}/{len(tasks)} targets ({time.time() - t0:.1f}s)")

    slices: dict[str, Any] = {}
    for sname, pred in (
        ("enveda_0_4_misses", lambda x: x["dataset"] == "enveda_natural_products"),
        ("timsbench_misses", lambda x: x["dataset"] == "timsbench_plant_standards"),
        ("public_np_misses", lambda x: x["dataset"] == "public_natural_products"),
        ("np_0_4_misses", lambda x: True),
        ("np_0_4_misses_close_t60", lambda x: x["top1_tanimoto"] >= 0.60),
    ):
        sub = [x for x in results if pred(x)]
        slices[sname] = {
            reg: _summarize_regime(sub, reg)
            for reg in ("curated_1hop", "curated_2hop", "expanded_1hop", "expanded_2hop")
        }

    # Detailed Enveda per-target hits
    enveda_hits_detail = [
        {
            "molecule_id": r["molecule_id"],
            "top1_tanimoto": r["top1_tanimoto"],
            "curated_1hop": r["curated_1hop"]["hit_ik14"],
            "curated_2hop": r["curated_2hop"]["hit_ik14"],
            "expanded_1hop": r["expanded_1hop"]["hit_ik14"],
            "expanded_2hop": r["expanded_2hop"]["hit_ik14"],
            "route_curated_2hop": r["curated_2hop"]["hit_route"],
            "route_expanded_2hop": r["expanded_2hop"]["hit_route"],
            "cands_curated_2hop": r["curated_2hop"]["n_unique_ik14"],
            "cands_expanded_2hop": r["expanded_2hop"]["n_unique_ik14"],
        }
        for r in results
        if r["dataset"] == "enveda_natural_products"
        and (r["curated_2hop"]["hit_ik14"] or r["expanded_2hop"]["hit_ik14"])
    ]

    report = {
        "bucket": "bucket3_smirks_oracle",
        "casmi_files_read": 0,
        "n_curated_reactions": len(VNG.CURATED_REACTIONS),
        "n_expanded_added_reactions": len(EXPANDED_BIOSYNTHETIC_REACTIONS),
        "n_total_expanded_reactions": len(ALL_EXPANDED_REACTIONS),
        "slices": slices,
        "enveda_oracle_hits": enveda_hits_detail,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_json = C.RES_DIR / "bucket3_smirks_oracle.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {out_json} ({report['elapsed_sec']}s)")
    for sname in ("enveda_0_4_misses", "np_0_4_misses"):
        _log(f"  [{sname}]")
        for reg in ("curated_1hop", "curated_2hop", "expanded_1hop", "expanded_2hop"):
            d = slices[sname][reg]
            _log(
                f"    {reg:14s}: {d['ik14_hits']:3d}/{d['n_targets']} ({d['ik14_recall']*100:5.1f}%), "
                f"mean_cands/target={d['mean_branching_per_target']:6.1f}, p90={d['p90_branching_per_target']:6.1f}"
            )


if __name__ == "__main__":
    main()
