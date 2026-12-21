"""Unified Track 2/3.5 deeper grounded candidate generator (`deep_reach_gen.py`).

Combines three complementary, strictly leak-free candidate generation sources on top of
known baseline rankings:

  1. `vnp_1step`: Track 2A 1-step parent-grounded virtual natural products
     (`F_query = F_parent + ΔF`, reusing `virtual_np_grounded.py` with strict `hide`
     enforcement and Condition B `deleted_keys` exemption).
  2. `vnp_2step`: 2-step parent-grounded biosynthetic tailoring chains
     (`F_query = F_parent + ΔF_1 + ΔF_2`), chaining high-frequency NP tailoring reaction
     pairs (`±CH2`, `±O`, `±H2`, `±H2O`, `±CH2O`, `±C2H2O`, `±C6H10O5`, `±C6H10O4`,
     `±C5H8O4`, `±C6H8O6`, `±C5H8`, `±C3H2O3`, `±CO2`) with exact formula-delta
     pre-filtering against `RefParentIndex` and fast Numba modified cosine grounding.
  3. `regio_swap`: Scaffold-preserving `ΔF = 0` regioisomer + paired functional-group
     redistribution expansion (Track 2B v2 `regio_gen.py` + `paired_fg_swap` on Top-K
     Murcko scaffolds, e.g., simultaneous OH/OMe/Me/C=O redistributions preserving exact
     formula and Murcko scaffold).

All three sources enforce:
  - Strict `hide` list enforcement (`mol_idx * ref.n + ref_spec_idx`) so zero hidden
    reference spectra leak as parents.
  - Exact formula conservation (`structures.neutral_form(smi).formula_key == target_fk`).
  - GLACIER/FLARE graph simulability (`3 <= n_heavy <= 100`, `max_degree <= 7`, 10 elements).
  - Exact `structures.competition_key()` deduplication against `index.arrow` (exempting
    only `deleted_keys` in Condition B Leave-Answer-Out).
  - `OMP_NUM_THREADS=1` inside multiprocessing worker pools via `pipeline.threading_guard`.

Zero imports from `pipeline.results.*` or `legacy-pipeline/` — safe for offline Kaggle/Colab.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
import os
import time
from typing import Any, Mapping, Sequence

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.rdchem import BondType

from pipeline.formula import rules
from pipeline.formula_to_isomer import regio_gen as RG
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR, TOL_DA
from pipeline.isomer_rank.reference import Reference
from pipeline.threading_guard import mp_worker_initializer

RDLogger.DisableLog("rdApp.*")

VERSION = "1.0"

SOURCE_VNP_1STEP = "vnp_1step"
SOURCE_VNP_2STEP = "vnp_2step"
SOURCE_REGIO_SWAP = "regio_swap"
ALL_SOURCES: tuple[str, ...] = (SOURCE_VNP_1STEP, SOURCE_VNP_2STEP, SOURCE_REGIO_SWAP)


# ---------------------------------------------------------------------------
# Curated 2-Step Biosynthetic Tailoring Reaction Pairs
# ---------------------------------------------------------------------------

# High-frequency 1-step tailoring reactions selected for 2-step chaining.
# Kept compact and chemically high-precision to avoid combinatorial blow-up.
CORE_2STEP_RXN_NAMES: tuple[str, ...] = (
    # ±CH2
    "o_methylation",
    "ester_methylation",
    "n_methylation",
    "c_methylation_arom",
    "o_demethylation",
    "n_demethylation_aliph",
    "c_demethylation_arom",
    # ±O
    "hydroxylation_arom",
    "hydroxylation_aliph",
    "epoxidation",
    "dehydroxylation_arom",
    "dehydroxylation_aliph",
    "de_epoxidation",
    # ±H2
    "hydrogenation_cc",
    "hydrogenation_co",
    "dehydrogenation_co",
    "dehydrogenation_cc",
    # ±H2O
    "dehydration",
    "hydration_cc",
    "lactone_hydrolysis",
    # ±CH2O
    "methoxylation_arom",
    "demethoxylation_arom",
    "demethoxylation_aliph",
    # ±C2H2O
    "o_acetylation",
    "n_acetylation",
    "o_deacetylation",
    "n_deacetylation",
    # ±Glycosyl
    "o_hexosylation",
    "o_deoxyhexosylation",
    "o_pentosylation",
    "o_glucuronidation",
    "o_deglycosylation_hex",
    "c_deglycosylation_hex",
    "o_dedeoxyhexosylation",
    "o_depentosylation_pyr",
    "o_deglucuronidation",
    # ±Prenyl / Malonyl / CO2
    "c_prenylation_arom",
    "o_prenylation",
    "deprenylation",
    "o_malonylation",
    "o_demalonylation",
    "carboxylation_arom",
    "decarboxylation",
)

CORE_2STEP_BY_DELTA: dict[tuple[int, ...], tuple[VNG.Reaction, ...]] = {}
for _rname in CORE_2STEP_RXN_NAMES:
    _rxn = VNG.REACTIONS_BY_NAME[_rname]
    CORE_2STEP_BY_DELTA.setdefault(_rxn.delta, ())
    CORE_2STEP_BY_DELTA[_rxn.delta] = (*CORE_2STEP_BY_DELTA[_rxn.delta], _rxn)


def _add_deltas(d1: tuple[int, ...], d2: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(a + b for a, b in zip(d1, d2))


def _is_zero_delta(d: tuple[int, ...]) -> bool:
    return all(x == 0 for x in d)


# High-value biosynthetic 2-step delta pairs (d1, d2).
# Ordered so step 1 runs first (e.g. hydroxylation -> o_methylation, or cleavage -> addition).
def _build_two_step_catalog() -> tuple[dict[tuple[int, ...], tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]], tuple[tuple[int, ...], ...]]:
    D = VNG._delta
    d_p_ch2 = D(C=1, H=2)
    d_m_ch2 = D(C=-1, H=-2)
    d_p_o = D(O=1)
    d_m_o = D(O=-1)
    d_p_h2 = D(H=2)
    d_m_h2 = D(H=-2)
    d_p_h2o = D(H=2, O=1)
    d_m_h2o = D(H=-2, O=-1)
    d_p_ch2o = D(C=1, H=2, O=1)
    d_m_ch2o = D(C=-1, H=-2, O=-1)
    d_p_ac = D(C=2, H=2, O=1)
    d_m_ac = D(C=-2, H=-2, O=-1)
    d_p_hex = D(C=6, H=10, O=5)
    d_m_hex = D(C=-6, H=-10, O=-5)
    d_p_dhex = D(C=6, H=10, O=4)
    d_m_dhex = D(C=-6, H=-10, O=-4)
    d_p_pent = D(C=5, H=8, O=4)
    d_m_pent = D(C=-5, H=-8, O=-4)
    d_p_glca = D(C=6, H=8, O=6)
    d_m_glca = D(C=-6, H=-8, O=-6)
    d_p_pren = D(C=5, H=8)
    d_m_pren = D(C=-5, H=-8)
    d_p_mal = D(C=3, H=2, O=3)
    d_m_mal = D(C=-3, H=-2, O=-3)
    d_p_co2 = D(C=1, O=2)
    d_m_co2 = D(C=-1, O=-2)

    # Curated ordered pairs (step1_delta, step2_delta) representing the most frequent
    # doubly-tailored natural product relationships (flavonoids, terpenoids, alkaloids,
    # lignans, saponins, phenolic glycosides).
    raw_pairs: list[tuple[tuple[int, ...], tuple[int, ...]]] = [
        # Double small tailoring
        (d_p_ch2, d_p_ch2),      # +C2H4 (di-methylation!)
        (d_m_ch2, d_m_ch2),      # -C2H4 (di-demethylation!)
        (d_p_o, d_p_o),          # +O2 (di-hydroxylation)
        (d_m_o, d_m_o),          # -O2 (di-deoxygenation)
        (d_p_h2, d_p_h2),        # +H4 (double hydrogenation)
        (d_m_h2, d_m_h2),        # -H4 (double dehydrogenation)
        (d_p_h2o, d_p_h2o),      # +H4O2
        (d_m_h2o, d_m_h2o),      # -H4O2
        (d_p_ac, d_p_ac),        # +C4H4O2 (di-acetylation)
        (d_m_ac, d_m_ac),        # -C4H4O2 (di-deacetylation)
        # Cross small tailoring (±CH2 with ±O, ±H2, ±H2O, ±CH2O, ±Ac, ±CO2)
        (d_p_o, d_p_ch2),        # +CH2O (hydroxylation -> O-methylation!)
        (d_m_ch2, d_m_o),        # -CH2O (demethylation -> dehydroxylation)
        (d_m_o, d_p_ch2),        # +CH2-O (dehydroxylation + methylation)
        (d_m_ch2, d_p_o),        # -CH2+O (demethylation + hydroxylation)
        (d_p_h2, d_p_ch2),       # +CH4 (hydrogenation + methylation)
        (d_m_h2, d_p_ch2),       # +C (dehydrogenation + methylation)
        (d_m_ch2, d_p_h2),       # -C (demethylation + hydrogenation)
        (d_m_ch2, d_m_h2),       # -CH4 (demethylation + dehydrogenation)
        (d_p_h2o, d_p_ch2),      # +CH4O (hydration + methylation)
        (d_m_h2o, d_p_ch2),      # +C-O (dehydration + methylation)
        (d_m_ch2, d_p_h2o),      # -C+O (demethylation + hydration)
        (d_m_ch2, d_m_h2o),      # -CH4O (demethylation + dehydration)
        (d_p_ch2o, d_p_ch2),     # +C2H4O (methoxylation + methylation)
        (d_m_ch2o, d_m_ch2),     # -C2H4O (demethoxylation + demethylation)
        (d_m_ch2o, d_p_ch2),     # -O (covered by 1-step, skip if redundant? keep distinct path!)
        (d_p_o, d_p_h2),         # +H2O
        (d_p_o, d_m_h2),         # +O-H2 (hydroxylation + dehydrogenation -> ketone!)
        (d_m_o, d_p_h2),         # -O+H2 (deoxygenation + hydrogenation)
        (d_m_o, d_m_h2),         # -H2O
        (d_p_o, d_p_h2o),        # +H2O2
        (d_m_o, d_m_h2o),        # -H2O2
        (d_p_o, d_p_ch2o),       # +CH2O2
        (d_m_o, d_m_ch2o),       # -CH2O2
        (d_p_ac, d_p_ch2),       # +C3H4O (acetylation + methylation)
        (d_m_ac, d_m_ch2),       # -C3H4O (deacetylation + demethylation)
        (d_m_ac, d_p_ch2),       # -C-O (deacetylation + methylation)
        (d_m_ch2, d_p_ac),       # +C+O (demethylation + acetylation)
        (d_p_o, d_p_ac),         # +C2H2O2 (hydroxylation + acetylation)
        (d_m_ac, d_m_o),         # -C2H2O2 (deacetylation + dehydroxylation)
        (d_p_h2, d_p_ac),        # +C2H4O
        (d_m_ac, d_m_h2),        # -C2H4O
        (d_m_h2o, d_p_ac),       # +C2
        (d_m_co2, d_p_ch2),      # -O2+H2
        (d_m_co2, d_m_ch2),      # -C2H2O2
        (d_m_co2, d_p_o),        # -CO
        (d_m_co2, d_m_o),        # -CO3
        (d_p_co2, d_p_ch2),      # +C2H2O2 (carboxylation + ester methylation)
        # Glycoside + tailoring (huge class in plant natural products!)
        (d_p_hex, d_p_ch2),      # +C7H12O5 (methylated hexoside)
        (d_m_hex, d_m_ch2),      # -C7H12O5
        (d_m_hex, d_p_ch2),      # -C5H8O5 (deglycosylation + methylation)
        (d_m_ch2, d_p_hex),      # +C5H8O5 (demethylation + hexosylation)
        (d_p_o, d_p_hex),        # +C6H10O6 (hydroxylation + hexosylation)
        (d_m_hex, d_m_o),        # -C6H10O6
        (d_m_o, d_p_hex),        # +C6H10O4 (same delta as deoxyhex, different isomer!)
        (d_p_hex, d_p_ac),       # +C8H12O6 (acetyl-hexoside)
        (d_m_ac, d_m_hex),       # -C8H12O6
        (d_p_hex, d_p_mal),      # +C9H12O8 (malonyl-hexoside!)
        (d_m_mal, d_m_hex),      # -C9H12O8
        (d_p_hex, d_p_hex),      # +C12H20O10 (di-hexoside!)
        (d_m_hex, d_m_hex),      # -C12H20O10
        (d_p_hex, d_p_dhex),     # +C12H20O9 (rutinoside / neohesperidoside!)
        (d_m_dhex, d_m_hex),     # -C12H20O9
        (d_p_hex, d_p_pent),     # +C11H18O9 (pentosyl-hexoside!)
        (d_m_pent, d_m_hex),     # -C11H18O9
        (d_p_dhex, d_p_ch2),     # +C7H12O4
        (d_m_dhex, d_m_ch2),     # -C7H12O4
        (d_p_dhex, d_p_ac),      # +C8H12O5
        (d_m_ac, d_m_dhex),      # -C8H12O5
        (d_p_pent, d_p_ch2),     # +C6H10O4
        (d_m_pent, d_m_ch2),     # -C6H10O4
        (d_p_glca, d_p_ch2),     # +C7H10O6 (methyl-glucuronide)
        (d_m_glca, d_m_ch2),     # -C7H10O6
        (d_m_hex, d_p_dhex),     # -O (hex -> deoxyhex swap!)
        (d_m_dhex, d_p_hex),     # +O (deoxyhex -> hex swap!)
        (d_m_hex, d_p_pent),     # -CH2O (hex -> pent swap!)
        (d_m_pent, d_p_hex),     # +CH2O (pent -> hex swap!)
        # Prenylation + tailoring (prenylated flavonoids, coumarins, terpenoids)
        (d_p_pren, d_p_ch2),     # +C6H10
        (d_m_pren, d_m_ch2),     # -C6H10
        (d_p_pren, d_p_o),       # +C5H8O
        (d_m_pren, d_m_o),       # -C5H8O
        (d_p_pren, d_p_h2),      # +C5H10
        (d_m_pren, d_m_h2),      # -C5H10
        (d_p_pren, d_p_h2o),     # +C5H10O
        (d_m_pren, d_m_h2o),     # -C5H10O
        (d_p_pren, d_p_pren),    # +C10H16 (geranyl / di-prenyl!)
        (d_m_pren, d_m_pren),    # -C10H16
    ]

    by_combined: dict[tuple[int, ...], list[tuple[tuple[int, ...], tuple[int, ...]]]] = defaultdict(list)
    for d1, d2 in raw_pairs:
        d12 = _add_deltas(d1, d2)
        if _is_zero_delta(d12):
            continue
        if d1 not in CORE_2STEP_BY_DELTA or d2 not in CORE_2STEP_BY_DELTA:
            continue
        if (d1, d2) not in by_combined[d12]:
            by_combined[d12].append((d1, d2))
    catalog = {k: tuple(v) for k, v in by_combined.items()}
    deltas = tuple(catalog.keys())
    return catalog, deltas


TWO_STEP_BY_DELTA, TWO_STEP_DELTAS = _build_two_step_catalog()
TWO_STEP_DELTA_MASSES: dict[tuple[int, ...], float] = {
    d: float(np.asarray(d, dtype=np.float64) @ rules.MASSES) for d in TWO_STEP_DELTAS
}


# ---------------------------------------------------------------------------
# Source 2: 2-Step Parent-Grounded Biosynthetic Chain Generator
# ---------------------------------------------------------------------------

def find_grounded_2step_parents(
    mol_ids: Sequence[str],
    mol_top_formulas: Mapping[str, Sequence[int]],
    spectra: Mapping[str, Any],
    ref: Reference,
    parent_index: VNG.RefParentIndex,
    *,
    hidden: np.ndarray | None = None,
    visible: np.ndarray | None = None,
    excluded_parent_keys_by_mol: Mapping[str, set[str]] | None = None,
    deltas: Sequence[tuple[int, ...]] = TWO_STEP_DELTAS,
    max_parents_per_mol: int = 8,
    min_modcos: float = 0.45,
    min_matched_peaks: int = VNG.DEFAULT_MIN_MATCHED_PEAKS,
    cross_adduct: bool = True,
    tol: float = TOL_DA,
    below_precursor: float = BELOW_PRECURSOR,
    np_parents_only: bool = False,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Find top-K spectral-neighbour reference parents at 2-step biosynthetic deltas `ΔF_12 = ΔF_1 + ΔF_2`.

    Reuses `virtual_np_grounded.find_grounded_parents` with `deltas=TWO_STEP_DELTAS`,
    strictly enforcing `hidden` (`mol_idx * ref.n + ref_spec_idx`) and `excluded_parent_keys_by_mol`.
    """
    return VNG.find_grounded_parents(
        mol_ids,
        mol_top_formulas,
        spectra,
        ref,
        parent_index,
        hidden=hidden,
        visible=visible,
        excluded_parent_keys_by_mol=excluded_parent_keys_by_mol,
        deltas=deltas,
        max_parents_per_mol=max_parents_per_mol,
        min_modcos=min_modcos,
        min_matched_peaks=min_matched_peaks,
        cross_adduct=cross_adduct,
        tol=tol,
        below_precursor=below_precursor,
        np_parents_only=np_parents_only,
    )


def _generate_2step_for_molecule_worker(task: tuple) -> tuple[str, list[dict[str, Any]]]:
    """Worker: apply 2-step biosynthetic SMIRKS chains `(rxn1, rxn2)` to grounded parents."""
    RDLogger.DisableLog("rdApp.*")

    mid, parents, known_keys_by_fkey, deleted_keys, max_virtual, max_inter_per_rxn, max_prod_step2 = task
    if not parents:
        return mid, []

    agg: dict[str, dict[str, Any]] = {}
    pmol_cache: dict[str, Any] = {}
    counts_cache: dict[int, np.ndarray] = {}

    for p in parents:
        tfk = int(p["target_fkey"])
        d12 = tuple(p["delta"])
        pair_list = TWO_STEP_BY_DELTA.get(d12, ())
        if not pair_list:
            continue
        psmi = p["parent_smiles"]
        if psmi not in pmol_cache:
            pmol_cache[psmi] = VNG._prepare_parent_mol(psmi)
        pmol = pmol_cache[psmi]
        if pmol is None:
            continue
        p_counts = VNG._mol_neutral_counts(pmol)
        if p_counts is None:
            continue
        if tfk not in counts_cache:
            counts_cache[tfk] = rules.unpack_keys([tfk])[0]
        t_counts = counts_cache[tfk]
        known_set = known_keys_by_fkey.get(tfk, set())
        modcos = float(p["modcos"])

        for d1, d2 in pair_list:
            inter_counts = p_counts + np.asarray(d1, dtype=np.int64)
            if (inter_counts < 0).any() or (inter_counts > rules.KEY_MAX).any():
                continue
            rxns1 = CORE_2STEP_BY_DELTA.get(d1, ())
            rxns2 = CORE_2STEP_BY_DELTA.get(d2, ())
            if not rxns1 or not rxns2:
                continue

            # Step 1: collect bounded unique intermediate SMILES
            inter_smis: list[str] = []
            inter_seen: set[str] = set()
            inter_rxn_map: dict[str, str] = {}
            for r1 in rxns1:
                prods1 = VNG.apply_reaction_to_mol(pmol, r1, inter_counts, max_products=max_inter_per_rxn)
                for is_smi in prods1:
                    if is_smi not in inter_seen:
                        inter_seen.add(is_smi)
                        inter_smis.append(is_smi)
                        inter_rxn_map[is_smi] = r1.name
                    if len(inter_smis) >= max_inter_per_rxn * 2:
                        break
                if len(inter_smis) >= max_inter_per_rxn * 2:
                    break

            # Step 2: apply r2 to each intermediate and check exact target formula
            for is_smi in inter_smis:
                imol = Chem.MolFromSmiles(is_smi)
                if imol is None:
                    continue
                r1_name = inter_rxn_map[is_smi]
                for r2 in rxns2:
                    prods2 = VNG.apply_reaction_to_mol(imol, r2, t_counts, max_products=max_prod_step2)
                    for smi in prods2:
                        ik14 = _plain_ik14(smi)
                        if not ik14:
                            continue
                        if ik14 in known_set and ik14 not in deleted_keys:
                            continue
                        chain_name = f"{r1_name}+{r2.name}"
                        rec = agg.get(ik14)
                        if rec is None:
                            agg[ik14] = {
                                "molecule_id": mid,
                                "key": ik14,
                                "smiles": smi,
                                "formula_key": tfk,
                                "source_family": SOURCE_VNP_2STEP,
                                "parent_modcos": modcos,
                                "parent_n_matched": int(p["n_matched"]),
                                "best_parent_key": p["parent_key"],
                                "best_reaction": chain_name,
                                "parent_is_np": bool(p["parent_is_np"]),
                                "n_routes": 1,
                                "parent_keys": {p["parent_key"]},
                            }
                        else:
                            rec["n_routes"] += 1
                            rec["parent_keys"].add(p["parent_key"])
                            if modcos > rec["parent_modcos"]:
                                rec["parent_modcos"] = modcos
                                rec["parent_n_matched"] = int(p["n_matched"])
                                rec["best_parent_key"] = p["parent_key"]
                                rec["best_reaction"] = chain_name
                                rec["parent_is_np"] = bool(p["parent_is_np"])

    rows = []
    for rec in agg.values():
        rec["n_parents"] = len(rec.pop("parent_keys"))
        rows.append(rec)
    rows.sort(key=lambda r: (-r["parent_modcos"], -r["n_parents"], -r["n_routes"], r["key"]))
    # Exact competition_key verification ONLY on top bounded candidates
    verified: list[dict[str, Any]] = []
    seen_ck: set[str] = set()
    for r in rows[: max_virtual * 2]:
        ckey = structures.competition_key(r["smiles"])
        if not ckey or ckey in seen_ck:
            continue
        known_set = known_keys_by_fkey.get(int(r["formula_key"]), set())
        if ckey in known_set and ckey not in deleted_keys:
            continue
        seen_ck.add(ckey)
        r["key"] = ckey
        verified.append(r)
        if len(verified) >= max_virtual:
            break
    return mid, verified


def generate_grounded_2step_candidates(
    parents_by_mol: Mapping[str, list[dict[str, Any]]],
    idx: Index,
    *,
    deleted_keys_by_mol: Mapping[str, set[str]] | None = None,
    max_virtual_per_mol: int = 24,
    max_inter_per_rxn: int = 5,
    max_prod_step2: int = 6,
    processes: int | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Generate deduplicated, contract-valid 2-step biosynthetic virtual NPs from grounded parents."""
    t0 = time.time()
    needed_fkeys: set[int] = set()
    for plist in parents_by_mol.values():
        for p in plist:
            needed_fkeys.add(int(p["target_fkey"]))

    known_by_fkey: dict[int, set[str]] = {}
    for fk in sorted(needed_fkeys):
        a, b = idx.span(fk)
        if b > a:
            known_by_fkey[fk] = set(idx.table.column("key").slice(a, b - a).to_pylist())
        else:
            known_by_fkey[fk] = set()

    tasks = []
    for mid, plist in parents_by_mol.items():
        if not plist:
            continue
        mol_fkeys = {int(p["target_fkey"]) for p in plist}
        local_known = {fk: known_by_fkey[fk] for fk in mol_fkeys}
        del_keys = set(deleted_keys_by_mol.get(mid, ())) if deleted_keys_by_mol else set()
        tasks.append((mid, plist, local_known, del_keys, int(max_virtual_per_mol), int(max_inter_per_rxn), int(max_prod_step2)))

    out: dict[str, list[dict[str, Any]]] = {str(m): [] for m in parents_by_mol}
    n_proc = min(processes or (os.cpu_count() or 1), 7, max(1, len(tasks)))
    if n_proc > 1 and len(tasks) >= 8:
        with ProcessPoolExecutor(
            n_proc,
            mp_context=get_context("spawn"),
            initializer=mp_worker_initializer,
        ) as ex:
            for mid, rows in ex.map(_generate_2step_for_molecule_worker, tasks, chunksize=max(1, len(tasks) // (n_proc * 4))):
                out[mid] = rows
    else:
        for t in tasks:
            mid, rows = _generate_2step_for_molecule_worker(t)
            out[mid] = rows

    n_total = sum(len(v) for v in out.values())
    n_mols_with = sum(1 for v in out.values() if v)
    stats = {
        "molecules_processed": len(parents_by_mol),
        "molecules_with_2step": int(n_mols_with),
        "total_2step_candidates": int(n_total),
        "mean_2step_per_mol": round(n_total / max(1, len(parents_by_mol)), 2),
        "seconds": round(time.time() - t0, 2),
    }
    return out, stats


# ---------------------------------------------------------------------------
# Source 3: Scaffold-Preserving ΔF = 0 Regioisomer + Paired Substituent-Swap
# ---------------------------------------------------------------------------

def _murcko_scaffold_smiles(mol: Chem.Mol) -> str:
    try:
        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        if scaf is None or scaf.GetNumAtoms() == 0:
            return ""
        Chem.RemoveStereochemistry(scaf)
        return Chem.MolToSmiles(scaf, canonical=True)
    except Exception:
        return ""


def gen_paired_fg_swap(
    mol: Chem.Mol,
    kmol: Chem.Mol,
    formula_str: str,
    charge: int,
    small_rings: int,
    bad_motifs: tuple[int, int, int],
    sym_ranks: list[int],
    *,
    cap: int = 50,
) -> list[str]:
    """Scaffold-preserving paired functional-group redistributions (`ΔF = 0`, Murcko-scaffold invariant).

    Generates distance-2 substituent redistributions on the same Murcko scaffold that single-step
    `move_sub` and `swap_subs` cannot reach:
      A. Simultaneous `methyl_transfer` (`-OCH3 -> -OH`) + small pendant `move_sub` (`-OH`, `-CH3`, `-OCH3`)
         on ring carbons of the same scaffold (very common in polymethoxylated flavones/coumarins/lignans).
      B. Simultaneous double-relocation of two small ring substituents (`-OH`, `-CH3`, `-OCH3`, halogens;
         size 1..2 heavy atoms) to two distinct H-bearing ring carbons on the same ring system.
    """
    seed_scaf = _murcko_scaffold_smiles(mol)
    if not seed_scaf:
        return []

    out: list[str] = []
    seen_out: set[str] = set()
    seed_smi = Chem.MolToSmiles(mol, canonical=True)
    seen_out.add(seed_smi)

    # Part A: methyl_transfer -> move_sub (capped tightly)
    mt_smis = RG.gen_methyl_transfer(mol, kmol, formula_str, charge, small_rings, bad_motifs, sym_ranks, cap=8)
    for msmi in mt_smis[:6]:
        if len(out) >= cap // 2:
            break
        prep = RG._prepare_seed(msmi)
        if prep is None:
            continue
        m2, km2, f2, c2, sr2, bm2, sy2 = prep
        sub_smis = RG.gen_move_sub(m2, km2, f2, c2, sr2, bm2, sy2, cap=12)
        for csmi in sub_smis:
            if csmi in seen_out:
                continue
            cmol = Chem.MolFromSmiles(csmi)
            if cmol is None or _murcko_scaffold_smiles(cmol) != seed_scaf:
                continue
            seen_out.add(csmi)
            out.append(csmi)
            if len(out) >= cap // 2:
                break

    # Part B: paired small-substituent double relocation on ring carbons (exact Murcko scaffold preserved)
    ring_sys = RG._atom_to_ring_sys(mol)
    if not ring_sys or len(out) >= cap:
        return out

    # Collect small exocyclic ring-attached pendants (1..2 heavy atoms: -OH, -CH3, -OCH3, -NH2, halogens)
    small_pends: list[tuple[int, int, int, int]] = []  # (u_ring, v_root, sz, rsys)
    seen_uv_sym: set[tuple[int, int]] = set()
    for b in mol.GetBonds():
        if b.GetBondType() != BondType.SINGLE or b.IsInRing():
            continue
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        ci, cj = RG._split_acyclic_bond(mol, i, j)
        for u, v, cu, cv in ((i, j, ci, cj), (j, i, cj, ci)):
            sz = len(cv)
            if sz < 1 or sz > 2 or len(cu) <= sz:
                continue
            if any(mol.GetAtomWithIdx(a).IsInRing() for a in cv):
                continue
            ua = mol.GetAtomWithIdx(u)
            if not ua.IsInRing() or ua.GetAtomicNum() != 6 or ua.GetFormalCharge() != 0:
                continue
            ksym = (sym_ranks[u], sym_ranks[v])
            if ksym in seen_uv_sym:
                continue
            seen_uv_sym.add(ksym)
            small_pends.append((u, v, sz, ring_sys.get(u, -1)))

    # Collect H-bearing ring carbons
    ring_h_sites: list[tuple[int, int]] = []  # (atom_idx, rsys)
    seen_t_sym: set[int] = set()
    for a in mol.GetAtoms():
        if a.GetAtomicNum() != 6 or not a.IsInRing() or a.GetFormalCharge() != 0 or a.GetTotalNumHs() < 1:
            continue
        if sym_ranks[a.GetIdx()] in seen_t_sym:
            continue
        seen_t_sym.add(sym_ranks[a.GetIdx()])
        ring_h_sites.append((a.GetIdx(), ring_sys.get(a.GetIdx(), -1)))

    if len(small_pends) < 2 or len(ring_h_sites) < 2:
        return out

    # Limit combinatorial pairs deterministically
    small_pends = small_pends[:6]
    ring_h_sites = ring_h_sites[:8]
    for a_i in range(len(small_pends)):
        if len(out) >= cap:
            break
        u1, v1, _, rs1 = small_pends[a_i]
        for b_i in range(a_i + 1, len(small_pends)):
            if len(out) >= cap:
                break
            u2, v2, _, rs2 = small_pends[b_i]
            if u1 == u2:
                continue
            for t1, trs1 in ring_h_sites:
                if len(out) >= cap:
                    break
                if t1 in (u1, u2) or (rs1 >= 0 and trs1 != rs1):
                    continue
                for t2, trs2 in ring_h_sites:
                    if len(out) >= cap:
                        break
                    if t2 in (u1, u2, t1) or (rs2 >= 0 and trs2 != rs2):
                        continue
                    rw = Chem.RWMol(kmol)
                    rw.RemoveBond(u1, v1)
                    rw.RemoveBond(u2, v2)
                    rw.AddBond(t1, v1, BondType.SINGLE)
                    rw.AddBond(t2, v2, BondType.SINGLE)
                    for idx_a in (u1, u2, t1, t2):
                        RG._reset_atom_h(rw.GetAtomWithIdx(idx_a))
                    res = RG._finalize_edit(rw, formula_str, small_rings, bad_motifs, expected_charge=charge)
                    if res is None:
                        continue
                    csmi, cmol = res
                    if csmi in seen_out:
                        continue
                    if _murcko_scaffold_smiles(cmol) != seed_scaf:
                        continue
                    seen_out.add(csmi)
                    out.append(csmi)
    return out


def _plain_ik14(smi: str) -> str | None:
    """Fast connectivity InChIKey14 without slow tautomer enumeration (for Stage-1 pre-dedup)."""
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        ik = Chem.MolToInchiKey(mol)
        if not ik or len(ik) < 14:
            return None
        return ik[:14]
    except Exception:
        return None


def _generate_regio_swap_worker(task: tuple) -> tuple[str, list[dict[str, Any]]]:
    """Worker: run Track 2B regio_gen + paired_fg_swap on top-K seeds for one molecule."""
    RDLogger.DisableLog("rdApp.*")
    mid, seeds_raw, known_keys_by_fkey, deleted_keys, max_cands, paired_cap, include_paired, key_mode = task
    if not seeds_raw:
        return mid, []

    seeds = [
        RG.SeedCandidate(
            smiles=str(s["smiles"]),
            formula_key=int(s["formula_key"]),
            rank=int(s["rank"]),
            score=float(s.get("score", 0.0)),
            key=str(s.get("key") or ""),
        )
        for s in seeds_raw
    ]

    # Build exclusion set = all known index keys at seed formulas MINUS deleted_keys (Cond B)
    excl: set[str] = set()
    for s in seeds:
        excl.update(known_keys_by_fkey.get(s.formula_key, set()))
        if s.key:
            excl.add(s.key)
    if deleted_keys:
        excl.difference_update(deleted_keys)

    # 1. Standard Track 2B regio_gen
    base_cands = RG.generate_from_seeds(
        seeds,
        exclude_keys=excl,
        max_candidates=max_cands,
        key_mode=key_mode,
    )

    agg: dict[str, dict[str, Any]] = {}
    for c in base_cands:
        agg[c.competition_key] = {
            "molecule_id": mid,
            "key": c.competition_key,
            "smiles": c.smiles,
            "formula_key": int(c.formula_key),
            "source_family": SOURCE_REGIO_SWAP,
            "regio_subfamily": "regio_base",
            "families": list(c.families),
            "n_routes": int(c.n_routes),
            "min_seed_rank": int(c.min_seed_rank),
            "best_seed_score": float(c.best_seed_score),
            "parent_modcos": 0.0,
            "parent_n_matched": 0,
            "best_parent_key": "",
            "best_reaction": ",".join(c.families),
        }

    # 2. Paired functional-group swap on top-K seeds (preserving Murcko scaffold & exact formula)
    if include_paired and paired_cap > 0:
        for s in seeds:
            prep = RG._prepare_seed(s.smiles)
            if prep is None:
                continue
            mol, kmol, formula_str, charge, small_rings, bad_motifs, sym_ranks = prep
            psmis = gen_paired_fg_swap(
                mol, kmol, formula_str, charge, small_rings, bad_motifs, sym_ranks, cap=paired_cap
            )
            for smi in psmis:
                ckey = structures.competition_key(smi) if key_mode == "exact" else _plain_ik14(smi)
                if not ckey or ckey in excl:
                    continue
                if key_mode == "exact":
                    nf = structures.neutral_form(smi)
                    if nf.drop is not None or int(nf.formula_key) != int(s.formula_key):
                        continue
                rec = agg.get(ckey)
                if rec is None:
                    agg[ckey] = {
                        "molecule_id": mid,
                        "key": ckey,
                        "smiles": smi,
                        "formula_key": int(s.formula_key),
                        "source_family": SOURCE_REGIO_SWAP,
                        "regio_subfamily": "paired_fg_swap",
                        "families": ["paired_fg_swap"],
                        "n_routes": 1,
                        "min_seed_rank": int(s.rank),
                        "best_seed_score": float(s.score),
                        "parent_modcos": 0.0,
                        "parent_n_matched": 0,
                        "best_parent_key": "",
                        "best_reaction": "paired_fg_swap",
                    }
                else:
                    rec["n_routes"] += 1
                    if "paired_fg_swap" not in rec["families"]:
                        rec["families"].append("paired_fg_swap")
                    if s.rank < rec["min_seed_rank"]:
                        rec["min_seed_rank"] = int(s.rank)
                    if s.score > rec["best_seed_score"]:
                        rec["best_seed_score"] = float(s.score)

    rows = list(agg.values())
    rows.sort(key=lambda r: (-r["n_routes"], r["min_seed_rank"], -r["best_seed_score"], r["key"]))
    return mid, rows[:max_cands]


def generate_regio_swap_candidates(
    seeds_by_mol: Mapping[str, list[dict[str, Any]]],
    idx: Index,
    *,
    deleted_keys_by_mol: Mapping[str, set[str]] | None = None,
    max_candidates_per_mol: int = 120,
    paired_cap_per_seed: int = 32,
    include_paired: bool = True,
    key_mode: str = "plain_ik14",
    processes: int | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Generate scaffold-preserving `ΔF = 0` regioisomer + paired-FG-swap candidates."""
    t0 = time.time()
    needed_fkeys: set[int] = set()
    for slist in seeds_by_mol.values():
        for s in slist:
            needed_fkeys.add(int(s["formula_key"]))

    known_by_fkey: dict[int, set[str]] = {}
    for fk in sorted(needed_fkeys):
        a, b = idx.span(fk)
        if b > a:
            known_by_fkey[fk] = set(idx.table.column("key").slice(a, b - a).to_pylist())
        else:
            known_by_fkey[fk] = set()

    tasks = []
    for mid, slist in seeds_by_mol.items():
        if not slist:
            continue
        mol_fkeys = {int(s["formula_key"]) for s in slist}
        local_known = {fk: known_by_fkey[fk] for fk in mol_fkeys}
        del_keys = set(deleted_keys_by_mol.get(mid, ())) if deleted_keys_by_mol else set()
        tasks.append((mid, slist, local_known, del_keys, int(max_candidates_per_mol), int(paired_cap_per_seed), bool(include_paired), str(key_mode)))

    # LPT ordering: largest molecules first to avoid straggler tails
    tasks.sort(key=lambda t: -max((len(s["smiles"]) for s in t[1]), default=0))

    out: dict[str, list[dict[str, Any]]] = {str(m): [] for m in seeds_by_mol}
    n_proc = min(processes or (os.cpu_count() or 1), 7, max(1, len(tasks)))
    if n_proc > 1 and len(tasks) >= 8:
        with ProcessPoolExecutor(
            n_proc,
            mp_context=get_context("spawn"),
            initializer=mp_worker_initializer,
        ) as ex:
            for mid, rows in ex.map(_generate_regio_swap_worker, tasks, chunksize=1):
                out[mid] = rows
    else:
        for t in tasks:
            mid, rows = _generate_regio_swap_worker(t)
            out[mid] = rows

    n_total = sum(len(v) for v in out.values())
    n_mols_with = sum(1 for v in out.values() if v)
    stats = {
        "molecules_processed": len(seeds_by_mol),
        "molecules_with_regio": int(n_mols_with),
        "total_regio_candidates": int(n_total),
        "mean_regio_per_mol": round(n_total / max(1, len(seeds_by_mol)), 2),
        "seconds": round(time.time() - t0, 2),
    }
    return out, stats


# ---------------------------------------------------------------------------
# Unified Three-Source Merger (Deduplicated per Molecule with Provenance)
# ---------------------------------------------------------------------------

def merge_three_sources(
    mol_ids: Sequence[str],
    vnp1_by_mol: Mapping[str, Sequence[Mapping[str, Any]]],
    vnp2_by_mol: Mapping[str, Sequence[Mapping[str, Any]]],
    regio_by_mol: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    """Deduplicate and merge candidate pools from all three sources per molecule.

    Preserves multi-source convergence metadata (`sources`, `has_vnp1`, `has_vnp2`,
    `has_regio`, `parent_modcos`, `n_routes`).
    """
    out: dict[str, list[dict[str, Any]]] = {}
    for mid in mol_ids:
        m = str(mid)
        agg: dict[str, dict[str, Any]] = {}
        for src_name, src_map in (
            (SOURCE_VNP_1STEP, vnp1_by_mol),
            (SOURCE_VNP_2STEP, vnp2_by_mol),
            (SOURCE_REGIO_SWAP, regio_by_mol),
        ):
            for r in src_map.get(m, ()):
                k = str(r["key"])
                rec = agg.get(k)
                modcos = float(r.get("parent_modcos", 0.0) or 0.0)
                n_mp = int(r.get("parent_n_matched", 0) or 0)
                n_rt = int(r.get("n_routes", 1) or 1)
                if rec is None:
                    agg[k] = {
                        "molecule_id": m,
                        "key": k,
                        "smiles": str(r["smiles"]),
                        "formula_key": int(r["formula_key"]),
                        "sources": [src_name],
                        "primary_source": src_name,
                        "has_vnp1": src_name == SOURCE_VNP_1STEP,
                        "has_vnp2": src_name == SOURCE_VNP_2STEP,
                        "has_regio": src_name == SOURCE_REGIO_SWAP,
                        "regio_subfamily": str(r.get("regio_subfamily", "")),
                        "parent_modcos": modcos,
                        "parent_n_matched": n_mp,
                        "best_parent_key": str(r.get("best_parent_key", "")),
                        "best_reaction": str(r.get("best_reaction", "")),
                        "n_routes": n_rt,
                        "min_seed_rank": int(r.get("min_seed_rank", 99) or 99),
                    }
                else:
                    if src_name not in rec["sources"]:
                        rec["sources"].append(src_name)
                    rec["has_vnp1"] = rec["has_vnp1"] or (src_name == SOURCE_VNP_1STEP)
                    rec["has_vnp2"] = rec["has_vnp2"] or (src_name == SOURCE_VNP_2STEP)
                    rec["has_regio"] = rec["has_regio"] or (src_name == SOURCE_REGIO_SWAP)
                    rec["n_routes"] += n_rt
                    if modcos > rec["parent_modcos"]:
                        rec["parent_modcos"] = modcos
                        rec["parent_n_matched"] = n_mp
                        rec["best_parent_key"] = str(r.get("best_parent_key", ""))
                        rec["best_reaction"] = str(r.get("best_reaction", ""))
                    if int(r.get("min_seed_rank", 99) or 99) < rec["min_seed_rank"]:
                        rec["min_seed_rank"] = int(r.get("min_seed_rank", 99) or 99)
                    if not rec["regio_subfamily"] and r.get("regio_subfamily"):
                        rec["regio_subfamily"] = str(r["regio_subfamily"])
        out[m] = list(agg.values())
    return out
