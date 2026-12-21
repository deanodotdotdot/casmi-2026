"""Widened FLARE v2 + ens4 Stage-1 Pre-Filter for `deep_reach` (`deep_reach_wide.py`, Track 2).

Addresses the 21.4 pp Stage-1 -> Stage-2 recall cliff (`70.0% -> 48.6%` on `np_0_4`,
`84.8% -> 66.1%` on `enveda_0_4`) identified by `#29` (`local-isomer-reranker`) and `#48`
(`oracle-search`):
  1. Generates the full three-source Stage-1 candidate pool (`vnp_1step`, `vnp_2step`,
     `regio_swap` with paired functional-group swaps) under strict leak-free `hide` and
     Condition B `deleted_keys` invariants.
  2. Screens raw `regio_swap` candidates with fast `ens4_AB_ema`, then scores the screened
     `regio_swap` pool PLUS raw `vnp_1step` and `vnp_2step` pools with BOTH `ens4_AB_ema`
     and `FLARE v2` (`flare_v2_ema.pt`, `formate_equal`, `combined`, `strip_stereo=False`).
  3. Ranks candidates per source using within-molecule standardized `FLARE v2 + ens4_AB_ema`
     (with gentle intra-source grounding/route tie-breakers) and applies widened per-source
     caps `(vnp1_cap, vnp2_cap, regio_cap)` before LPT exact `competition_key` verification.
  4. Deduplicates `(molecule_id, key)` against existing Stage-2 score caches (e.g. the
     14,912 already-scored `deep_reach` pairs) so Stage-2 scores ONLY net-new pairs,
     emitting a `--mode plan` via `colab_batch_score.py` whenever net-new pairs exceed
     the 10,000-pair local CPU cap.

Zero imports from `pipeline.results.*` or `legacy-pipeline/` — safe for offline Kaggle/Colab.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.rdchem import BondType

from pipeline.formula import rules
from pipeline.formula_to_isomer import regio_gen as RG
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import combiner, contrastive, scorers
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR, TOL_DA
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS, OUT
from pipeline.threading_guard import mp_worker_initializer

RDLogger.DisableLog("rdApp.*")

VERSION = "1.0"
LOG2 = math.log(2.0)
LOCAL_SCORE_CAP = 10_000
# Hard ceiling on the unified Stage-1 budget sent to Stage-2 per molecule (Kaggle 2x T4 runtime).
UNIFIED_MAX_TOTAL_CAP = 32

SOURCE_VNP_1STEP = "vnp_1step"
SOURCE_VNP_2STEP = "vnp_2step"
SOURCE_REGIO_SWAP = "regio_swap"
ALL_SOURCES: tuple[str, ...] = (SOURCE_VNP_1STEP, SOURCE_VNP_2STEP, SOURCE_REGIO_SWAP)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WideStage1Config:
    """Configuration for widened Stage-1 generation + FLARE v2 / ens4 pre-filtering."""
    # Widened per-source output caps sent to Stage-2
    vnp1_cap: int = 8
    vnp2_cap: int = 4
    regio_cap: int = 8
    # Optional hard cap on total merged candidates per molecule (None = no extra cap)
    total_cap_per_mol: int | None = None

    # Raw Stage-1 generation parameters (before FLARE v2 + ens4 pre-filtering)
    min_gen_vnp1_modcos: float = 0.50
    max_raw_vnp1_per_mol: int = 24
    max_vnp1_parents: int = 12

    min_gen_vnp2_modcos: float = 0.55
    max_raw_vnp2_per_mol: int = 16
    max_vnp2_parents: int = 8

    max_raw_regio_per_mol: int = 120
    paired_cap_per_seed: int = 16
    include_paired: bool = True

    # Two-stage Stage-1 pre-filter: fast ens4 screen -> FLARE v2 + ens4 re-rank
    regio_ens4_screen_k: int = 32
    use_flare_v2: bool = True
    flare_weight: float = 0.55
    ens4_weight: float = 0.45
    # Gentle intra-source tie-breakers (strictly within Stage-1 pre-filter, never vs knowns!)
    vnp_modcos_tie_weight: float = 0.35
    regio_route_tie_weight: float = 0.10
    # Optional floor on regio ens4 z-score vs max known ens4 (None = disabled)
    min_regio_rk_vs_top: float | None = None

    # Reach v3 (Idea #15 (b)): ONE cross-source `FLARE v2 + ens4` Stage-1 budget per molecule.
    # When set, the per-source caps above are NOT applied: `vnp_1step`, `vnp_2step` and the
    # ens4-screened `regio_swap` pools are z-scored TOGETHER per molecule and the best
    # `unified_total_cap` verified keys are kept. `None` keeps the legacy per-source path bit-exact.
    unified_total_cap: int | None = None
    # Optional per-source floor inside the unified budget (best `n` verified keys of each source).
    unified_min_per_source: int = 0
    # Extra candidates ranked before exact-key verification (absorbs failed/known/duplicate keys).
    unified_buffer_extra: int = 6

    def validate(self) -> None:
        for name, val in (
            ("vnp1_cap", self.vnp1_cap),
            ("vnp2_cap", self.vnp2_cap),
            ("regio_cap", self.regio_cap),
            ("max_raw_vnp1_per_mol", self.max_raw_vnp1_per_mol),
            ("max_raw_vnp2_per_mol", self.max_raw_vnp2_per_mol),
            ("max_raw_regio_per_mol", self.max_raw_regio_per_mol),
            ("regio_ens4_screen_k", self.regio_ens4_screen_k),
        ):
            if isinstance(val, bool) or int(val) < 0:
                raise ValueError(f"{name} must be >= 0, got {val!r}")
        if self.total_cap_per_mol is not None:
            if isinstance(self.total_cap_per_mol, bool) or int(self.total_cap_per_mol) < 1:
                raise ValueError(f"total_cap_per_mol must be >= 1 or None, got {self.total_cap_per_mol!r}")
        if self.unified_total_cap is not None:
            if isinstance(self.unified_total_cap, bool) or not (1 <= int(self.unified_total_cap) <= UNIFIED_MAX_TOTAL_CAP):
                raise ValueError(
                    f"unified_total_cap must be in [1, {UNIFIED_MAX_TOTAL_CAP}] or None, got {self.unified_total_cap!r}"
                )
            if self.total_cap_per_mol is not None:
                raise ValueError("unified_total_cap and total_cap_per_mol are mutually exclusive")
        for name, val in (
            ("unified_min_per_source", self.unified_min_per_source),
            ("unified_buffer_extra", self.unified_buffer_extra),
        ):
            if isinstance(val, bool) or int(val) < 0:
                raise ValueError(f"{name} must be >= 0, got {val!r}")
        if self.unified_total_cap is not None and int(self.unified_min_per_source) * len(ALL_SOURCES) > int(self.unified_total_cap):
            raise ValueError("unified_min_per_source * n_sources must not exceed unified_total_cap")
        if not (0.0 <= float(self.min_gen_vnp1_modcos) <= 1.0):
            raise ValueError(f"min_gen_vnp1_modcos out of [0, 1]: {self.min_gen_vnp1_modcos!r}")
        if not (0.0 <= float(self.min_gen_vnp2_modcos) <= 1.0):
            raise ValueError(f"min_gen_vnp2_modcos out of [0, 1]: {self.min_gen_vnp2_modcos!r}")
        for name, val in (
            ("flare_weight", self.flare_weight),
            ("ens4_weight", self.ens4_weight),
            ("vnp_modcos_tie_weight", self.vnp_modcos_tie_weight),
            ("regio_route_tie_weight", self.regio_route_tie_weight),
        ):
            if not math.isfinite(float(val)) or float(val) < 0.0:
                raise ValueError(f"{name} must be finite and >= 0.0, got {val!r}")


# ---------------------------------------------------------------------------
# Curated 2-Step Biosynthetic Tailoring Catalog (self-contained)
# ---------------------------------------------------------------------------

CORE_2STEP_RXN_NAMES: tuple[str, ...] = (
    "o_methylation", "ester_methylation", "n_methylation", "c_methylation_arom",
    "o_demethylation", "n_demethylation_aliph", "c_demethylation_arom",
    "hydroxylation_arom", "hydroxylation_aliph", "epoxidation",
    "dehydroxylation_arom", "dehydroxylation_aliph", "de_epoxidation",
    "hydrogenation_cc", "hydrogenation_co", "dehydrogenation_co", "dehydrogenation_cc",
    "dehydration", "hydration_cc", "lactone_hydrolysis",
    "methoxylation_arom", "demethoxylation_arom", "demethoxylation_aliph",
    "o_acetylation", "n_acetylation", "o_deacetylation", "n_deacetylation",
    "o_hexosylation", "o_deoxyhexosylation", "o_pentosylation", "o_glucuronidation",
    "o_deglycosylation_hex", "c_deglycosylation_hex", "o_dedeoxyhexosylation",
    "o_depentosylation_pyr", "o_deglucuronidation",
    "c_prenylation_arom", "o_prenylation", "deprenylation",
    "o_malonylation", "o_demalonylation", "carboxylation_arom", "decarboxylation",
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


def _build_two_step_catalog() -> tuple[
    dict[tuple[int, ...], tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]],
    tuple[tuple[int, ...], ...],
]:
    D = VNG._delta
    d_p_ch2, d_m_ch2 = D(C=1, H=2), D(C=-1, H=-2)
    d_p_o, d_m_o = D(O=1), D(O=-1)
    d_p_h2, d_m_h2 = D(H=2), D(H=-2)
    d_p_h2o, d_m_h2o = D(H=2, O=1), D(H=-2, O=-1)
    d_p_ch2o, d_m_ch2o = D(C=1, H=2, O=1), D(C=-1, H=-2, O=-1)
    d_p_ac, d_m_ac = D(C=2, H=2, O=1), D(C=-2, H=-2, O=-1)
    d_p_hex, d_m_hex = D(C=6, H=10, O=5), D(C=-6, H=-10, O=-5)
    d_p_dhex, d_m_dhex = D(C=6, H=10, O=4), D(C=-6, H=-10, O=-4)
    d_p_pent, d_m_pent = D(C=5, H=8, O=4), D(C=-5, H=-8, O=-4)
    d_p_glca, d_m_glca = D(C=6, H=8, O=6), D(C=-6, H=-8, O=-6)
    d_p_pren, d_m_pren = D(C=5, H=8), D(C=-5, H=-8)
    d_p_mal, d_m_mal = D(C=3, H=2, O=3), D(C=-3, H=-2, O=-3)
    d_p_co2, d_m_co2 = D(C=1, O=2), D(C=-1, O=-2)

    raw_pairs = [
        (d_p_ch2, d_p_ch2), (d_m_ch2, d_m_ch2), (d_p_o, d_p_o), (d_m_o, d_m_o),
        (d_p_h2, d_p_h2), (d_m_h2, d_m_h2), (d_p_h2o, d_p_h2o), (d_m_h2o, d_m_h2o),
        (d_p_ac, d_p_ac), (d_m_ac, d_m_ac),
        (d_p_o, d_p_ch2), (d_m_ch2, d_m_o), (d_m_o, d_p_ch2), (d_m_ch2, d_p_o),
        (d_p_h2, d_p_ch2), (d_m_h2, d_p_ch2), (d_m_ch2, d_p_h2), (d_m_ch2, d_m_h2),
        (d_p_h2o, d_p_ch2), (d_m_h2o, d_p_ch2), (d_m_ch2, d_p_h2o), (d_m_ch2, d_m_h2o),
        (d_p_ch2o, d_p_ch2), (d_m_ch2o, d_m_ch2), (d_m_ch2o, d_p_ch2),
        (d_p_o, d_p_h2), (d_p_o, d_m_h2), (d_m_o, d_p_h2), (d_m_o, d_m_h2),
        (d_p_o, d_p_h2o), (d_m_o, d_m_h2o), (d_p_o, d_p_ch2o), (d_m_o, d_m_ch2o),
        (d_p_ac, d_p_ch2), (d_m_ac, d_m_ch2), (d_m_ac, d_p_ch2), (d_m_ch2, d_p_ac),
        (d_p_o, d_p_ac), (d_m_ac, d_m_o), (d_p_h2, d_p_ac), (d_m_ac, d_m_h2),
        (d_m_h2o, d_p_ac), (d_m_co2, d_p_ch2), (d_m_co2, d_m_ch2),
        (d_m_co2, d_p_o), (d_m_co2, d_m_o), (d_p_co2, d_p_ch2),
        (d_p_hex, d_p_ch2), (d_m_hex, d_m_ch2), (d_m_hex, d_p_ch2), (d_m_ch2, d_p_hex),
        (d_p_o, d_p_hex), (d_m_hex, d_m_o), (d_m_o, d_p_hex),
        (d_p_hex, d_p_ac), (d_m_ac, d_m_hex), (d_p_hex, d_p_mal), (d_m_mal, d_m_hex),
        (d_p_hex, d_p_hex), (d_m_hex, d_m_hex), (d_p_hex, d_p_dhex), (d_m_dhex, d_m_hex),
        (d_p_hex, d_p_pent), (d_m_pent, d_m_hex),
        (d_p_dhex, d_p_ch2), (d_m_dhex, d_m_ch2), (d_p_dhex, d_p_ac), (d_m_ac, d_m_dhex),
        (d_p_pent, d_p_ch2), (d_m_pent, d_m_ch2), (d_p_glca, d_p_ch2), (d_m_glca, d_m_ch2),
        (d_m_hex, d_p_dhex), (d_m_dhex, d_p_hex), (d_m_hex, d_p_pent), (d_m_pent, d_p_hex),
        (d_p_pren, d_p_ch2), (d_m_pren, d_m_ch2), (d_p_pren, d_p_o), (d_m_pren, d_m_o),
        (d_p_pren, d_p_h2), (d_m_pren, d_m_h2), (d_p_pren, d_p_h2o), (d_m_pren, d_m_h2o),
        (d_p_pren, d_p_pren), (d_m_pren, d_m_pren),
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
    return catalog, tuple(catalog.keys())


TWO_STEP_BY_DELTA, TWO_STEP_DELTAS = _build_two_step_catalog()


def _plain_ik14(smi: str) -> str | None:
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        ik = Chem.MolToInchiKey(mol)
        return ik[:14] if (ik and len(ik) >= 14) else None
    except Exception:
        return None


def _murcko_scaffold_smiles(mol: Chem.Mol) -> str:
    try:
        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        if scaf is None or scaf.GetNumAtoms() == 0:
            return ""
        Chem.RemoveStereochemistry(scaf)
        return Chem.MolToSmiles(scaf, canonical=True)
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# Stage-1 Raw Generators (vnp_1step, vnp_2step, regio_swap)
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
    min_modcos: float = 0.55,
    min_matched_peaks: int = VNG.DEFAULT_MIN_MATCHED_PEAKS,
    cross_adduct: bool = True,
    tol: float = TOL_DA,
    below_precursor: float = BELOW_PRECURSOR,
    np_parents_only: bool = False,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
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


def _generate_2step_worker(task: tuple) -> tuple[str, list[dict[str, Any]]]:
    RDLogger.DisableLog("rdApp.*")
    mid, parents, known_keys_by_fkey, deleted_keys, max_virtual, max_inter, max_prod2 = task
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

            inter_smis: list[str] = []
            inter_seen: set[str] = set()
            inter_rxn_map: dict[str, str] = {}
            for r1 in rxns1:
                for is_smi in VNG.apply_reaction_to_mol(pmol, r1, inter_counts, max_products=max_inter):
                    if is_smi not in inter_seen:
                        inter_seen.add(is_smi)
                        inter_smis.append(is_smi)
                        inter_rxn_map[is_smi] = r1.name
                    if len(inter_smis) >= max_inter * 2:
                        break
                if len(inter_smis) >= max_inter * 2:
                    break

            for is_smi in inter_smis:
                imol = Chem.MolFromSmiles(is_smi)
                if imol is None:
                    continue
                r1_name = inter_rxn_map[is_smi]
                for r2 in rxns2:
                    for smi in VNG.apply_reaction_to_mol(imol, r2, t_counts, max_products=max_prod2):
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
    return mid, rows[:max_virtual]


def generate_raw_2step_candidates(
    parents_by_mol: Mapping[str, list[dict[str, Any]]],
    idx: Index,
    *,
    deleted_keys_by_mol: Mapping[str, set[str]] | None = None,
    max_virtual_per_mol: int = 16,
    max_inter_per_rxn: int = 5,
    max_prod_step2: int = 6,
    processes: int = 3,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    t0 = time.time()
    needed_fkeys = {int(p["target_fkey"]) for plist in parents_by_mol.values() for p in plist}
    known_by_fkey: dict[int, set[str]] = {}
    for fk in sorted(needed_fkeys):
        a, b = idx.span(fk)
        known_by_fkey[fk] = set(idx.table.column("key").slice(a, b - a).to_pylist()) if b > a else set()

    tasks = []
    for mid, plist in parents_by_mol.items():
        if not plist:
            continue
        local_known = {int(p["target_fkey"]): known_by_fkey[int(p["target_fkey"])] for p in plist}
        del_keys = set(deleted_keys_by_mol.get(mid, ())) if deleted_keys_by_mol else set()
        tasks.append((mid, plist, local_known, del_keys, int(max_virtual_per_mol), int(max_inter_per_rxn), int(max_prod_step2)))

    out: dict[str, list[dict[str, Any]]] = {str(m): [] for m in parents_by_mol}
    n_proc = min(max(1, int(processes)), max(1, len(tasks)))
    if n_proc > 1 and len(tasks) >= 8:
        with ProcessPoolExecutor(
            n_proc,
            mp_context=get_context("spawn"),
            initializer=mp_worker_initializer,
        ) as ex:
            for mid, rows in ex.map(_generate_2step_worker, tasks, chunksize=max(1, len(tasks) // (n_proc * 4))):
                out[mid] = rows
    else:
        for t in tasks:
            mid, rows = _generate_2step_worker(t)
            out[mid] = rows

    n_total = sum(len(v) for v in out.values())
    return out, {
        "molecules_processed": len(parents_by_mol),
        "total_2step_raw": int(n_total),
        "mean_2step_raw": round(n_total / max(1, len(parents_by_mol)), 2),
        "seconds": round(time.time() - t0, 2),
    }


def gen_paired_fg_swap(
    mol: Chem.Mol,
    kmol: Chem.Mol,
    formula_str: str,
    charge: int,
    small_rings: int,
    bad_motifs: tuple[int, int, int],
    sym_ranks: list[int],
    *,
    cap: int = 16,
) -> list[str]:
    seed_scaf = _murcko_scaffold_smiles(mol)
    if not seed_scaf:
        return []
    out: list[str] = []
    seen_out: set[str] = {Chem.MolToSmiles(mol, canonical=True)}

    mt_smis = RG.gen_methyl_transfer(mol, kmol, formula_str, charge, small_rings, bad_motifs, sym_ranks, cap=8)
    for msmi in mt_smis[:6]:
        if len(out) >= cap // 2:
            break
        prep = RG._prepare_seed(msmi)
        if prep is None:
            continue
        m2, km2, f2, c2, sr2, bm2, sy2 = prep
        for csmi in RG.gen_move_sub(m2, km2, f2, c2, sr2, bm2, sy2, cap=12):
            if csmi in seen_out:
                continue
            cmol = Chem.MolFromSmiles(csmi)
            if cmol is None or _murcko_scaffold_smiles(cmol) != seed_scaf:
                continue
            seen_out.add(csmi)
            out.append(csmi)
            if len(out) >= cap // 2:
                break

    ring_sys = RG._atom_to_ring_sys(mol)
    if not ring_sys or len(out) >= cap:
        return out

    small_pends: list[tuple[int, int, int, int]] = []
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

    ring_h_sites: list[tuple[int, int]] = []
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
                    if csmi in seen_out or _murcko_scaffold_smiles(cmol) != seed_scaf:
                        continue
                    seen_out.add(csmi)
                    out.append(csmi)
    return out


def _generate_regio_swap_worker(task: tuple) -> tuple[str, list[dict[str, Any]]]:
    RDLogger.DisableLog("rdApp.*")
    mid, seeds_raw, known_keys_by_fkey, deleted_keys, max_cands, paired_cap, include_paired = task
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
    excl: set[str] = set()
    for s in seeds:
        excl.update(known_keys_by_fkey.get(s.formula_key, set()))
        if s.key:
            excl.add(s.key)
    if deleted_keys:
        excl.difference_update(deleted_keys)

    base_cands = RG.generate_from_seeds(seeds, exclude_keys=excl, max_candidates=max_cands, key_mode="plain_ik14")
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

    if include_paired and paired_cap > 0:
        for s in seeds:
            prep = RG._prepare_seed(s.smiles)
            if prep is None:
                continue
            mol, kmol, formula_str, charge, small_rings, bad_motifs, sym_ranks = prep
            for smi in gen_paired_fg_swap(mol, kmol, formula_str, charge, small_rings, bad_motifs, sym_ranks, cap=paired_cap):
                ckey = _plain_ik14(smi)
                if not ckey or ckey in excl:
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


def generate_raw_regio_swap_candidates(
    seeds_by_mol: Mapping[str, list[dict[str, Any]]],
    idx: Index,
    *,
    deleted_keys_by_mol: Mapping[str, set[str]] | None = None,
    max_candidates_per_mol: int = 120,
    paired_cap_per_seed: int = 16,
    include_paired: bool = True,
    processes: int = 3,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    t0 = time.time()
    needed_fkeys = {int(s["formula_key"]) for slist in seeds_by_mol.values() for s in slist}
    known_by_fkey: dict[int, set[str]] = {}
    for fk in sorted(needed_fkeys):
        a, b = idx.span(fk)
        known_by_fkey[fk] = set(idx.table.column("key").slice(a, b - a).to_pylist()) if b > a else set()

    tasks = []
    for mid, slist in seeds_by_mol.items():
        if not slist:
            continue
        local_known = {int(s["formula_key"]): known_by_fkey[int(s["formula_key"])] for s in slist}
        del_keys = set(deleted_keys_by_mol.get(mid, ())) if deleted_keys_by_mol else set()
        tasks.append((mid, slist, local_known, del_keys, int(max_candidates_per_mol), int(paired_cap_per_seed), bool(include_paired)))
    tasks.sort(key=lambda t: -max((len(s["smiles"]) for s in t[1]), default=0))

    out: dict[str, list[dict[str, Any]]] = {str(m): [] for m in seeds_by_mol}
    n_proc = min(max(1, int(processes)), max(1, len(tasks)))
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
    return out, {
        "molecules_processed": len(seeds_by_mol),
        "total_regio_raw": int(n_total),
        "mean_regio_raw": round(n_total / max(1, len(seeds_by_mol)), 2),
        "seconds": round(time.time() - t0, 2),
    }


def merge_three_sources(
    mol_ids: Sequence[str],
    vnp1_by_mol: Mapping[str, Sequence[Mapping[str, Any]]],
    vnp2_by_mol: Mapping[str, Sequence[Mapping[str, Any]]],
    regio_by_mol: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    """Deduplicate and merge candidate pools from all three sources per molecule."""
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
                pf_sc = float(r.get("stage1_pf_score", float("nan")))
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
                        "stage1_pf_score": pf_sc if math.isfinite(pf_sc) else 0.0,
                        "stage1_ens4_z": float(r.get("stage1_ens4_z", float("nan"))),
                        "stage1_flare_v2": float(r.get("stage1_flare_v2", float("nan"))),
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
                    if math.isfinite(pf_sc) and pf_sc > rec["stage1_pf_score"]:
                        rec["stage1_pf_score"] = pf_sc
        out[m] = list(agg.values())
    return out


# ---------------------------------------------------------------------------
# Pure Stage-1 Scoring & Selection Logic (Unit-Testable)
# ---------------------------------------------------------------------------

def _safe_zscore(vals: np.ndarray) -> np.ndarray:
    """Within-molecule z-score over finite entries (returns 0.0 when std < 1e-8)."""
    out = np.zeros(len(vals), dtype=np.float64)
    if len(vals) <= 1:
        return out
    fin = np.isfinite(vals)
    if int(fin.sum()) <= 1:
        return out
    mu = float(np.mean(vals[fin]))
    sd = float(np.std(vals[fin]))
    if sd < 1e-8:
        return out
    out[fin] = (vals[fin] - mu) / sd
    return out


def score_and_select_pool_for_mol(
    rows: Sequence[Mapping[str, Any]],
    *,
    source: str,
    cap: int,
    ens4_scores: Mapping[str, float],
    flare2_scores: Mapping[str, float] | None,
    cfg: WideStage1Config,
    max_known_rk: float = -1e9,
    buffer_extra: int = 2,
) -> list[dict[str, Any]]:
    """Rank one molecule's single-source Stage-1 candidates by FLARE v2 + ens4 and keep top `cap + buffer_extra`.

    Pure deterministic function (no I/O, no RDKit, no torch) so unit tests can verify
    exact monotonicity, tie-breaking, and cap enforcement.
    """
    if cap <= 0 or not rows:
        return []

    filtered: list[dict[str, Any]] = []
    ens4_arr: list[float] = []
    fl2_arr: list[float] = []
    for r in rows:
        smi = str(r["smiles"])
        rz = float(ens4_scores.get(smi, float("nan")))
        if source == SOURCE_REGIO_SWAP:
            if not math.isfinite(rz):
                continue
            if cfg.min_regio_rk_vs_top is not None and max_known_rk > -1e8:
                if rz < max_known_rk + float(cfg.min_regio_rk_vs_top):
                    continue
        f2 = float(flare2_scores.get(smi, float("nan"))) if flare2_scores is not None else float("nan")
        filtered.append(dict(r))
        ens4_arr.append(rz)
        fl2_arr.append(f2)

    if not filtered:
        return []

    e_np = np.asarray(ens4_arr, dtype=np.float64)
    f_np = np.asarray(fl2_arr, dtype=np.float64)
    ez = _safe_zscore(e_np)
    fz = _safe_zscore(f_np)
    use_fl = bool(cfg.use_flare_v2) and bool(np.isfinite(f_np).any())

    scored: list[tuple[float, float, str, dict[str, Any]]] = []
    for i, rc in enumerate(filtered):
        e_i = float(ez[i]) if math.isfinite(e_np[i]) else 0.0
        f_i = float(fz[i]) if (use_fl and math.isfinite(f_np[i])) else 0.0
        if use_fl and math.isfinite(f_np[i]) and math.isfinite(e_np[i]):
            comb = float(cfg.flare_weight) * f_i + float(cfg.ens4_weight) * e_i
        elif use_fl and math.isfinite(f_np[i]):
            comb = f_i
        elif math.isfinite(e_np[i]):
            comb = e_i
        else:
            comb = 0.0

        # Gentle intra-source tie-breaker (strictly Stage-1 ordering, NEVER vs knowns)
        if source in (SOURCE_VNP_1STEP, SOURCE_VNP_2STEP):
            modcos = float(rc.get("parent_modcos", 0.0) or 0.0)
            comb += float(cfg.vnp_modcos_tie_weight) * modcos
        else:
            n_rt = int(rc.get("n_routes", 1) or 1)
            comb += float(cfg.regio_route_tie_weight) * (math.log1p(n_rt) - LOG2)

        rc["stage1_ens4_z"] = float(e_np[i]) if math.isfinite(e_np[i]) else float("nan")
        rc["stage1_flare_v2"] = float(f_np[i]) if math.isfinite(f_np[i]) else float("nan")
        rc["stage1_pf_score"] = float(comb)
        raw_tie = float(f_np[i]) if (use_fl and math.isfinite(f_np[i])) else (float(e_np[i]) if math.isfinite(e_np[i]) else -1e9)
        scored.append((comb, raw_tie, str(rc.get("key", "")), rc))

    scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
    return [x[3] for x in scored[: int(cap) + int(buffer_extra)]]


def score_unified_pool_for_mol(
    rows_by_source: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    ens4_scores: Mapping[str, float],
    flare2_scores: Mapping[str, float] | None,
    cfg: WideStage1Config,
    max_known_rk: float = -1e9,
) -> list[dict[str, Any]]:
    """Rank one molecule's candidates from ALL Stage-1 sources on ONE `FLARE v2 + ens4` scale.

    Pure deterministic function (no I/O, no RDKit, no torch). Candidates are grouped by SMILES
    across sources; `ens4` and `FLARE v2` are z-scored over the molecule's whole cross-source pool
    (not per source), so a molecule with few grounded parents fills its budget with regio swaps and
    vice versa. The gentle intra-Stage-1 tie-breakers of the per-source path are kept (parent
    modified cosine for parent-grounded candidates, route count for regio swaps); they are never
    compared with known candidates.

    Returns one entry per SMILES, best first: `{"smiles", "score", "raw_tie", "sources",
    "rows": [(source, row), ...]}`.
    """
    groups: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for src in ALL_SOURCES:
        for r in rows_by_source.get(src, ()) or ():
            smi = str(r["smiles"])
            rz = float(ens4_scores.get(smi, float("nan")))
            if src == SOURCE_REGIO_SWAP:
                if not math.isfinite(rz):
                    continue
                if cfg.min_regio_rk_vs_top is not None and max_known_rk > -1e8 and rz < max_known_rk + float(cfg.min_regio_rk_vs_top):
                    continue
            g = groups.get(smi)
            if g is None:
                g = {"smiles": smi, "rows": [], "sources": []}
                groups[smi] = g
                order.append(smi)
            g["rows"].append((src, r))
            if src not in g["sources"]:
                g["sources"].append(src)
    if not order:
        return []

    e_np = np.asarray([float(ens4_scores.get(s, float("nan"))) for s in order], dtype=np.float64)
    if flare2_scores is not None:
        f_np = np.asarray([float(flare2_scores.get(s, float("nan"))) for s in order], dtype=np.float64)
    else:
        f_np = np.full(len(order), np.nan, dtype=np.float64)
    ez = _safe_zscore(e_np)
    fz = _safe_zscore(f_np)
    use_fl = bool(cfg.use_flare_v2) and bool(np.isfinite(f_np).any())

    out: list[dict[str, Any]] = []
    for i, smi in enumerate(order):
        g = groups[smi]
        e_ok = math.isfinite(e_np[i])
        f_ok = use_fl and math.isfinite(f_np[i])
        if f_ok and e_ok:
            comb = float(cfg.flare_weight) * float(fz[i]) + float(cfg.ens4_weight) * float(ez[i])
        elif f_ok:
            comb = float(fz[i])
        elif e_ok:
            comb = float(ez[i])
        else:
            comb = 0.0
        vnp_mc = [
            float(r.get("parent_modcos", 0.0) or 0.0)
            for s, r in g["rows"]
            if s in (SOURCE_VNP_1STEP, SOURCE_VNP_2STEP)
        ]
        if vnp_mc:
            comb += float(cfg.vnp_modcos_tie_weight) * max(vnp_mc)
        else:
            n_rt = max(int(r.get("n_routes", 1) or 1) for _, r in g["rows"])
            comb += float(cfg.regio_route_tie_weight) * (math.log1p(n_rt) - LOG2)
        raw_tie = float(f_np[i]) if f_ok else (float(e_np[i]) if e_ok else -1e9)
        out.append({
            "smiles": smi,
            "score": float(comb),
            "raw_tie": raw_tie,
            "ens4_z": float(e_np[i]) if e_ok else float("nan"),
            "flare_v2": float(f_np[i]) if math.isfinite(f_np[i]) else float("nan"),
            "sources": list(g["sources"]),
            "rows": list(g["rows"]),
        })
    out.sort(key=lambda x: (-x["score"], -x["raw_tie"], x["smiles"]))
    return out


def select_unified_verified_for_mol(
    ranked: Sequence[Mapping[str, Any]],
    *,
    exact_keys: Mapping[tuple[str, int], str | None],
    known_keys_by_fkey: Mapping[int, set[str]],
    deleted_keys: set[str] | None,
    total_cap: int,
    min_per_source: int = 0,
) -> dict[str, list[dict[str, Any]]]:
    """Keep the best `total_cap` verified exact keys from a unified ranking (pure, deterministic).

    A candidate is dropped when its exact key is missing, already kept, or a known index key that
    is not a deleted answer (Condition B). With `min_per_source > 0`, the best verified keys of each
    source are reserved first, then the budget is filled in global order. Returns per-source rows
    (each carrying the exact key and the unified Stage-1 score) ready for `merge_three_sources`.
    """
    del_k = set(deleted_keys or ())

    def _ckey(item: Mapping[str, Any]) -> str | None:
        for _src, r in item["rows"]:
            ck = exact_keys.get((str(r["smiles"]), int(r["formula_key"])))
            if not ck:
                continue
            if ck in known_keys_by_fkey.get(int(r["formula_key"]), set()) and ck not in del_k:
                return None
            return ck
        return None

    keyed: list[tuple[int, str, Mapping[str, Any]]] = []
    seen: set[str] = set()
    for pos, item in enumerate(ranked):
        ck = _ckey(item)
        if not ck or ck in seen:
            continue
        seen.add(ck)
        keyed.append((pos, ck, item))

    chosen: list[tuple[int, str, Mapping[str, Any]]] = []
    chosen_keys: set[str] = set()
    if min_per_source > 0:
        for src in ALL_SOURCES:
            n_src = 0
            for pos, ck, item in keyed:
                if n_src >= int(min_per_source):
                    break
                if src in item["sources"] and ck not in chosen_keys:
                    chosen.append((pos, ck, item))
                    chosen_keys.add(ck)
                    n_src += 1
    for pos, ck, item in keyed:
        if len(chosen) >= int(total_cap):
            break
        if ck not in chosen_keys:
            chosen.append((pos, ck, item))
            chosen_keys.add(ck)
    chosen = sorted(chosen, key=lambda x: x[0])[: int(total_cap)]

    out: dict[str, list[dict[str, Any]]] = {s: [] for s in ALL_SOURCES}
    for _pos, ck, item in chosen:
        for src, r in item["rows"]:
            rc = dict(r)
            rc["key"] = ck
            rc["stage1_pf_score"] = float(item["score"])
            rc["stage1_ens4_z"] = float(item["ens4_z"])
            rc["stage1_flare_v2"] = float(item["flare_v2"])
            out[src].append(rc)
    return out


# ---------------------------------------------------------------------------
# Batched Stage-1 Neural Pre-Filter (`ens4_AB_ema` + `FLARE v2`)
# ---------------------------------------------------------------------------

def score_pairs_ens4(
    mols: Sequence[str],
    pairs: Sequence[tuple[str, str]],
    spectra_path: Path,
    rk_stats: Sequence[Mapping[str, Any]] | None,
    ens4_cache: dict[tuple[str, str], float],
    *,
    processes: int = 3,
    spec_rk: dict[str, Any] | None = None,
    cfg: combiner.Configuration | None = None,
    ranker: Any = None,
    threads: int | None = None,
    multispec_pool_mode: str | None = None,
) -> dict[str, Any]:
    """Score cache-miss `(mol_id, smiles)` pairs with `ens4_AB_ema` (or runtime `cfg.ranker`) and populate `ens4_cache`."""
    from pipeline.isomer_rank.stage import read_spectra
    import torch

    t0 = time.time()
    miss = [p for p in dict.fromkeys(pairs) if p not in ens4_cache]
    if not miss:
        return {"n_miss": 0, "seconds": 0.0}

    mol_to_idx = {str(m): i for i, m in enumerate(mols)}
    vmol = np.array([mol_to_idx[m] for m, _ in miss], dtype=np.int64)
    vsmis = [s for _, s in miss]
    uniq_smis, inv_codes = np.unique(np.asarray(vsmis, dtype=object), return_inverse=True)
    uniq_list = uniq_smis.tolist()

    n_thr = threads if threads is not None else max(1, min(int(processes), 4))
    torch.set_num_threads(max(1, int(n_thr)))
    mp = contrastive.lse_v1_params(multispec_pool_mode)
    if cfg is not None and cfg.ranker and cfg.ranker.get("ranker_files"):
        folder = scorers.checkpoint_folder(ranker)
        rk_files = list(cfg.ranker["ranker_files"])
        rk_shas = list(cfg.ranker.get("ranker_sha256s") or [None] * len(rk_files))
        aw_table = (
            contrastive.resolve_adduct_weights(mp["adduct_weights"])
            if mp["active"]
            else (
                contrastive.resolve_adduct_weights(cfg.ranker["adduct_weights"])
                if cfg.ranker.get("adduct_weights")
                else "formate_equal"
            )
        )
        pooling = cfg.ranker.get("pooling") or "weighted-mean"
        inst_ov = cfg.ranker.get("instrument_override")
        eff_lse_tau = cfg.ranker.get("lse_tau") if cfg.ranker.get("lse_tau") is not None else mp["ens4_tau"]
        eff_default_aw = (
            cfg.ranker.get("unknown_adduct_weight")
            if cfg.ranker.get("unknown_adduct_weight") is not None
            else (mp["unknown_adduct_weight"] if mp["active"] else None)
        )
        rk_models = [
            contrastive.Ranker(
                scorers.resolve_ranker_checkpoint(fn, folder),
                threads=n_thr,
                expected_sha256=sha,
                log=lambda *_: None,
            )
            for fn, sha in zip(rk_files, rk_shas)
        ]
    else:
        w_ship = combiner.resolve(VNS.ENS4_WEIGHT_SET)
        folder = scorers.checkpoint_folder(ranker) if ranker is not None else None
        rk_paths = [scorers.resolve_ranker_checkpoint(fn, folder) for fn in w_ship["ranker_files"]]
        aw_table = mp["adduct_weights"] if mp["active"] else "formate_equal"
        pooling = "weighted-mean"
        inst_ov = None
        eff_lse_tau = mp["ens4_tau"]
        eff_default_aw = mp["unknown_adduct_weight"] if mp["active"] else None
        rk_models = [contrastive.Ranker(p, threads=n_thr, log=lambda *_: None) for p in rk_paths]
    if spec_rk is None:
        spec_rk = read_spectra(spectra_path, list(mols), ranker_columns=True)

    rk_res = contrastive.cosines_of_several(
        rk_models,
        vmol,
        inv_codes.astype(np.int64),
        lambda codes: [uniq_list[int(c)] for c in codes],
        spec_rk,
        len(mols),
        weights=aw_table,
        processes=max(1, int(processes)),
        pooling=pooling,
        instrument_override=inst_ov,
        lse_tau=eff_lse_tau,
        default_adduct_weight=eff_default_aw,
        log=lambda *_: None,
    )
    cos_parts = [np.asarray(r["cosine"], np.float64) for r in rk_res]
    had_cuda = any(getattr(m, "_is_cuda", False) for m in rk_models)
    del rk_models
    if had_cuda:
        torch.cuda.empty_cache()
    if rk_stats is not None:
        rk_z = VNS._map_virtual_ranker_zscore(cos_parts, vmol, rk_stats)
    else:
        rk_z = np.mean(np.stack(cos_parts, axis=0), axis=0)
    for (m, s), rz in zip(miss, rk_z):
        ens4_cache[(m, s)] = float(rz)
    return {"n_miss": len(miss), "n_unique_smiles": len(uniq_list), "seconds": round(time.time() - t0, 2)}


def score_pairs_flare2(
    mols: Sequence[str],
    pairs: Sequence[tuple[str, str]],
    spectra_path: Path,
    flare2_cache: dict[tuple[str, str], float],
    *,
    processes: int = 3,
    spec_rk: dict[str, Any] | None = None,
    flare_v2_ckpt: Path | None = None,
    adduct_weights_table: str | dict | None = None,
    multispec_pool_mode: str | None = None,
) -> dict[str, Any]:
    """Score cache-miss `(mol_id, smiles)` pairs with `FLARE v2` (`flare_v2_ema.pt`) and populate `flare2_cache`."""
    from pipeline.flare import scorer as flare_scorer
    from pipeline.isomer_rank.stage import read_spectra
    import torch

    t0 = time.time()
    miss = [p for p in dict.fromkeys(pairs) if p not in flare2_cache]
    if not miss:
        return {"n_miss": 0, "seconds": 0.0}

    ckpt = Path(flare_v2_ckpt) if flare_v2_ckpt is not None else (INPUTS / "flare" / "flare_v2_ema.pt")
    mol_to_idx = {str(m): i for i, m in enumerate(mols)}
    vmol = np.array([mol_to_idx[m] for m, _ in miss], dtype=np.int64)
    vsmis = [s for _, s in miss]
    short_all = np.arange(len(miss), dtype=np.int64)

    n_thr = max(1, min(int(processes), 4))
    torch.set_num_threads(n_thr)
    if spec_rk is None:
        spec_rk = read_spectra(spectra_path, list(mols), ranker_columns=True)

    mp = contrastive.lse_v1_params(multispec_pool_mode)
    eff_aw = mp["adduct_weights"] if mp["active"] else (adduct_weights_table or "formate_equal")
    fl2_out = flare_scorer.score_shortlist(
        ckpt,
        vmol,
        short_all,
        vsmis,
        spec_rk,
        len(mols),
        adduct_weights_table=eff_aw,
        pooling="weighted-mean",
        lse_tau=mp["flare_v2_tau"],
        flare_mode="combined",
        strip_stereo=False,
        threads=n_thr,
        processes=max(1, int(processes)),
        cache_dir=False,
        log=lambda *_: None,
    )
    fl2_sc = np.asarray(fl2_out["flare_score"], np.float64)
    for (m, s), fv in zip(miss, fl2_sc):
        flare2_cache[(m, s)] = float(fv)
    return {"n_miss": len(miss), "seconds": round(time.time() - t0, 2)}


def prefilter_wide_stage1(
    ds: str,
    mols: Sequence[str],
    vnp1_raw: Mapping[str, list[dict[str, Any]]],
    vnp2_raw: Mapping[str, list[dict[str, Any]]],
    regio_raw: Mapping[str, list[dict[str, Any]]],
    spectra_path: Path,
    rk_stats: Sequence[Mapping[str, Any]],
    max_known_rk_by_mol: Mapping[str, float],
    idx: Index,
    cfg: WideStage1Config,
    *,
    deleted_keys_by_mol: Mapping[str, set[str]] | None = None,
    ens4_cache: dict[tuple[str, str], float] | None = None,
    flare2_cache: dict[tuple[str, str], float] | None = None,
    exact_key_cache: dict[tuple[str, int], str | None] | None = None,
    spec_rk: dict[str, Any] | None = None,
    flare_v2_ckpt: Path | str | None = None,
    flare_v2_adduct_weights: str | None = None,
    cfg_ranker: combiner.Configuration | None = None,
    ranker: Any = None,
    multispec_pool_mode: str | None = None,
    threads: int | None = None,
    processes: int = 3,
    log=print,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Run widened two-stage Stage-1 pre-filtering (`ens4` screen -> `FLARE v2 + ens4` rank -> exact key dedup)."""
    from pipeline.isomer_rank.stage import read_spectra

    cfg.validate()
    t0 = time.time()
    if ens4_cache is None:
        ens4_cache = {}
    if flare2_cache is None:
        flare2_cache = {}
    if exact_key_cache is None:
        exact_key_cache = {}
    if spec_rk is None:
        spec_rk = read_spectra(spectra_path, list(mols), ranker_columns=True)

    # 1. Score ALL raw Stage-1 pairs with fast ens4_AB_ema
    all_raw_pairs: list[tuple[str, str]] = []
    for src_map in (vnp1_raw, vnp2_raw, regio_raw):
        for mid in mols:
            m = str(mid)
            for r in src_map.get(m, ()):
                all_raw_pairs.append((m, str(r["smiles"])))
    eff_mp = multispec_pool_mode
    if eff_mp is None and cfg_ranker is not None and cfg_ranker.ranker and cfg_ranker.ranker.get("lse_tau") is not None:
        eff_mp = "lse_v1"
    st_ens4 = score_pairs_ens4(
        mols, all_raw_pairs, spectra_path, rk_stats, ens4_cache,
        processes=processes, spec_rk=spec_rk, cfg=cfg_ranker, ranker=ranker, threads=threads,
        multispec_pool_mode=eff_mp,
    )

    # 2. Fast ens4 screen on regio_swap to top `regio_ens4_screen_k` per molecule
    regio_screened: dict[str, list[dict[str, Any]]] = {}
    for mid in mols:
        m = str(mid)
        rlist = regio_raw.get(m, ())
        if not rlist:
            regio_screened[m] = []
            continue
        scored_r: list[tuple[float, str, dict[str, Any]]] = []
        for r in rlist:
            rz = ens4_cache.get((m, str(r["smiles"])), float("nan"))
            if not math.isfinite(rz):
                continue
            n_rt = int(r.get("n_routes", 1) or 1)
            sc = rz + 0.015 * (math.log1p(n_rt) - LOG2)
            scored_r.append((sc, str(r["key"]), r))
        scored_r.sort(key=lambda x: (-x[0], x[1]))
        regio_screened[m] = [x[2] for x in scored_r[: int(cfg.regio_ens4_screen_k)]]

    # 3. Score screened regio + raw vnp1 + raw vnp2 with FLARE v2 (when enabled)
    st_fl2 = {"n_miss": 0, "seconds": 0.0}
    if cfg.use_flare_v2:
        fl_pairs: list[tuple[str, str]] = []
        for src_map in (vnp1_raw, vnp2_raw, regio_screened):
            for mid in mols:
                m = str(mid)
                for r in src_map.get(m, ()):
                    fl_pairs.append((m, str(r["smiles"])))
        st_fl2 = score_pairs_flare2(
            mols, fl_pairs, spectra_path, flare2_cache,
            processes=processes, spec_rk=spec_rk,
            flare_v2_ckpt=Path(flare_v2_ckpt) if flare_v2_ckpt is not None else None,
            adduct_weights_table=flare_v2_adduct_weights,
            multispec_pool_mode=eff_mp,
        )

    if cfg.unified_total_cap is not None:
        return _prefilter_unified_tail(
            ds, mols, vnp1_raw, vnp2_raw, regio_screened, max_known_rk_by_mol, idx, cfg,
            deleted_keys_by_mol=deleted_keys_by_mol, ens4_cache=ens4_cache, flare2_cache=flare2_cache,
            exact_key_cache=exact_key_cache, st_ens4=st_ens4, st_fl2=st_fl2, t0=t0, processes=processes, log=log,
        )

    # 4. Per-source selection with FLARE v2 + ens4
    buf_by_src: dict[str, dict[str, list[dict[str, Any]]]] = {
        SOURCE_VNP_1STEP: {},
        SOURCE_VNP_2STEP: {},
        SOURCE_REGIO_SWAP: {},
    }
    pairs_to_verify: list[tuple[str, int]] = []
    needed_fkeys: set[int] = set()
    for src_name, raw_map, cap in (
        (SOURCE_VNP_1STEP, vnp1_raw, cfg.vnp1_cap),
        (SOURCE_VNP_2STEP, vnp2_raw, cfg.vnp2_cap),
        (SOURCE_REGIO_SWAP, regio_screened, cfg.regio_cap),
    ):
        for mid in mols:
            m = str(mid)
            rows = raw_map.get(m, ())
            if not rows or cap <= 0:
                buf_by_src[src_name][m] = []
                continue
            e_map = {str(r["smiles"]): ens4_cache.get((m, str(r["smiles"])), float("nan")) for r in rows}
            f_map = (
                {str(r["smiles"]): flare2_cache.get((m, str(r["smiles"])), float("nan")) for r in rows}
                if cfg.use_flare_v2
                else None
            )
            kept = score_and_select_pool_for_mol(
                rows,
                source=src_name,
                cap=int(cap),
                ens4_scores=e_map,
                flare2_scores=f_map,
                cfg=cfg,
                max_known_rk=max_known_rk_by_mol.get(m, -1e9),
                buffer_extra=2,
            )
            buf_by_src[src_name][m] = kept
            for r in kept:
                pair = (str(r["smiles"]), int(r["formula_key"]))
                if pair not in exact_key_cache:
                    pairs_to_verify.append(pair)
                needed_fkeys.add(int(r["formula_key"]))

    # 5. Exact competition_key verification ONLY for cache misses
    t_key = time.time()
    if pairs_to_verify:
        new_keys = RG.resolve_exact_keys(list(dict.fromkeys(pairs_to_verify)), workers=max(1, int(processes)))
        exact_key_cache.update(new_keys)
    key_sec = round(time.time() - t_key, 2)

    known_by_fkey: dict[int, set[str]] = {}
    for fk in sorted(needed_fkeys):
        a, b = idx.span(fk)
        known_by_fkey[fk] = set(idx.table.column("key").slice(a, b - a).to_pylist()) if b > a else set()

    verified_by_src: dict[str, dict[str, list[dict[str, Any]]]] = {
        SOURCE_VNP_1STEP: {},
        SOURCE_VNP_2STEP: {},
        SOURCE_REGIO_SWAP: {},
    }
    for src_name, cap in (
        (SOURCE_VNP_1STEP, cfg.vnp1_cap),
        (SOURCE_VNP_2STEP, cfg.vnp2_cap),
        (SOURCE_REGIO_SWAP, cfg.regio_cap),
    ):
        for mid in mols:
            m = str(mid)
            del_k = deleted_keys_by_mol.get(m, set()) if deleted_keys_by_mol else set()
            seen_ck: set[str] = set()
            ver: list[dict[str, Any]] = []
            for r in buf_by_src[src_name].get(m, ()):
                fk = int(r["formula_key"])
                ckey = exact_key_cache.get((str(r["smiles"]), fk))
                if not ckey or ckey in seen_ck:
                    continue
                if ckey in known_by_fkey.get(fk, set()) and ckey not in del_k:
                    continue
                seen_ck.add(ckey)
                rc = dict(r)
                rc["key"] = ckey
                ver.append(rc)
                if len(ver) >= int(cap):
                    break
            verified_by_src[src_name][m] = ver

    merged = merge_three_sources(
        mols,
        verified_by_src[SOURCE_VNP_1STEP],
        verified_by_src[SOURCE_VNP_2STEP],
        verified_by_src[SOURCE_REGIO_SWAP],
    )

    # Optional unified total_cap_per_mol
    if cfg.total_cap_per_mol is not None:
        tcap = int(cfg.total_cap_per_mol)
        for m, clist in merged.items():
            if len(clist) > tcap:
                clist.sort(key=lambda r: (-float(r.get("stage1_pf_score", 0.0)), str(r["key"])))
                merged[m] = clist[:tcap]

    n_merged = sum(len(v) for v in merged.values())
    stats = {
        "dataset": ds,
        "n_mols": len(mols),
        "n_merged": int(n_merged),
        "mean_per_mol": round(n_merged / max(1, len(mols)), 2),
        "ens4_stats": st_ens4,
        "flare2_stats": st_fl2,
        "exact_key_misses": len(pairs_to_verify),
        "exact_key_seconds": key_sec,
        "total_seconds": round(time.time() - t0, 2),
    }
    log(
        f"  [{ds}] wide Stage-1 pre-filter: {n_merged:,} kept ({stats['mean_per_mol']:.2f}/mol) | "
        f"ens4={st_ens4['seconds']}s (miss={st_ens4['n_miss']:,}) | "
        f"flare2={st_fl2['seconds']}s (miss={st_fl2['n_miss']:,}) | "
        f"keys={key_sec}s in {stats['total_seconds']}s"
    )
    return merged, stats


def _prefilter_unified_tail(
    ds: str,
    mols: Sequence[str],
    vnp1_raw: Mapping[str, list[dict[str, Any]]],
    vnp2_raw: Mapping[str, list[dict[str, Any]]],
    regio_screened: Mapping[str, list[dict[str, Any]]],
    max_known_rk_by_mol: Mapping[str, float],
    idx: Index,
    cfg: WideStage1Config,
    *,
    deleted_keys_by_mol: Mapping[str, set[str]] | None,
    ens4_cache: Mapping[tuple[str, str], float],
    flare2_cache: Mapping[tuple[str, str], float],
    exact_key_cache: dict[tuple[str, int], str | None],
    st_ens4: Mapping[str, Any],
    st_fl2: Mapping[str, Any],
    t0: float,
    processes: int,
    log=print,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Unified cross-source Stage-1 budget (steps 4-5 of `prefilter_wide_stage1` when `unified_total_cap` is set)."""
    tcap = int(cfg.unified_total_cap)
    n_buf = tcap + int(cfg.unified_buffer_extra)
    ranked_by_mol: dict[str, list[dict[str, Any]]] = {}
    pairs_to_verify: list[tuple[str, int]] = []
    needed_fkeys: set[int] = set()
    for mid in mols:
        m = str(mid)
        rows_by_src = {
            SOURCE_VNP_1STEP: vnp1_raw.get(m, ()),
            SOURCE_VNP_2STEP: vnp2_raw.get(m, ()),
            SOURCE_REGIO_SWAP: regio_screened.get(m, ()),
        }
        smis = {str(r["smiles"]) for rows in rows_by_src.values() for r in rows}
        ranked = score_unified_pool_for_mol(
            rows_by_src,
            ens4_scores={s: ens4_cache.get((m, s), float("nan")) for s in smis},
            flare2_scores={s: flare2_cache.get((m, s), float("nan")) for s in smis} if cfg.use_flare_v2 else None,
            cfg=cfg,
            max_known_rk=max_known_rk_by_mol.get(m, -1e9),
        )
        # Verification buffer: the global top `tcap + buffer_extra`, plus (with a per-source floor)
        # the best `floor + 2` candidates of each source so the floor survives failed keys.
        buf_ids: set[int] = set(range(min(n_buf, len(ranked))))
        floor = int(cfg.unified_min_per_source)
        if floor > 0:
            for src in ALL_SOURCES:
                n_src = 0
                for j, item in enumerate(ranked):
                    if n_src >= floor + 2:
                        break
                    if src in item["sources"]:
                        buf_ids.add(j)
                        n_src += 1
        buf = [ranked[j] for j in sorted(buf_ids)]
        ranked_by_mol[m] = buf
        for item in buf:
            for _src, r in item["rows"]:
                pair = (str(r["smiles"]), int(r["formula_key"]))
                if pair not in exact_key_cache:
                    pairs_to_verify.append(pair)
                needed_fkeys.add(int(r["formula_key"]))

    t_key = time.time()
    if pairs_to_verify:
        exact_key_cache.update(RG.resolve_exact_keys(list(dict.fromkeys(pairs_to_verify)), workers=max(1, int(processes))))
    key_sec = round(time.time() - t_key, 2)
    known_by_fkey: dict[int, set[str]] = {}
    for fk in sorted(needed_fkeys):
        a, b = idx.span(fk)
        known_by_fkey[fk] = set(idx.table.column("key").slice(a, b - a).to_pylist()) if b > a else set()

    verified_by_src: dict[str, dict[str, list[dict[str, Any]]]] = {s: {} for s in ALL_SOURCES}
    for mid in mols:
        m = str(mid)
        per_src = select_unified_verified_for_mol(
            ranked_by_mol.get(m, []),
            exact_keys=exact_key_cache,
            known_keys_by_fkey=known_by_fkey,
            deleted_keys=(deleted_keys_by_mol.get(m, set()) if deleted_keys_by_mol else set()),
            total_cap=tcap,
            min_per_source=int(cfg.unified_min_per_source),
        )
        for src in ALL_SOURCES:
            verified_by_src[src][m] = per_src[src]
    merged = merge_three_sources(
        mols,
        verified_by_src[SOURCE_VNP_1STEP],
        verified_by_src[SOURCE_VNP_2STEP],
        verified_by_src[SOURCE_REGIO_SWAP],
    )
    for m, clist in merged.items():
        clist.sort(key=lambda r: (-float(r.get("stage1_pf_score", 0.0)), str(r["key"])))
        if len(clist) > tcap:
            raise RuntimeError(f"unified Stage-1 budget overflow for {m}: {len(clist)} > {tcap}")
    n_merged = sum(len(v) for v in merged.values())
    stats = {
        "dataset": ds,
        "n_mols": len(mols),
        "n_merged": int(n_merged),
        "mean_per_mol": round(n_merged / max(1, len(mols)), 2),
        "unified_total_cap": tcap,
        "unified_min_per_source": int(cfg.unified_min_per_source),
        "ens4_stats": dict(st_ens4),
        "flare2_stats": dict(st_fl2),
        "exact_key_misses": len(pairs_to_verify),
        "exact_key_seconds": key_sec,
        "total_seconds": round(time.time() - t0, 2),
    }
    log(
        f"  [{ds}] unified Stage-1 budget {tcap}: {n_merged:,} kept ({stats['mean_per_mol']:.2f}/mol) | "
        f"keys={key_sec}s (miss={len(pairs_to_verify):,}) in {stats['total_seconds']}s"
    )
    return merged, stats


# ---------------------------------------------------------------------------
# Deduplication Against Existing Stage-2 Score Cache
# ---------------------------------------------------------------------------

def load_existing_score_cache_keys(
    existing_score_cache_dir: Path | None,
    dataset: str,
) -> set[tuple[str, str]]:
    """Return set of `(molecule_id, key)` pairs already scored in `<dir>/<dataset>_stage2_scores.parquet`."""
    if existing_score_cache_dir is None:
        return set()
    p = Path(existing_score_cache_dir) / f"{dataset}_stage2_scores.parquet"
    if not p.is_file():
        return set()
    t = pq.read_table(p, columns=["molecule_id", "key"])
    mids = t.column("molecule_id").to_pylist()
    keys = t.column("key").to_pylist()
    return {(str(m), str(k)) for m, k in zip(mids, keys)}


def deduplicate_against_score_cache(
    unique_pairs: Sequence[Mapping[str, Any]],
    existing_keys: set[tuple[str, str]],
) -> tuple[list[dict[str, Any]], int]:
    """Split `unique_pairs` into net-new pairs not present in `existing_keys` and count of reused pairs."""
    net_new: list[dict[str, Any]] = []
    n_reused = 0
    seen: set[tuple[str, str]] = set()
    for row in unique_pairs:
        pk = (str(row["molecule_id"]), str(row["key"]))
        if pk in seen:
            continue
        seen.add(pk)
        if pk in existing_keys:
            n_reused += 1
            continue
        net_new.append({
            "molecule_id": pk[0],
            "key": pk[1],
            "smiles": str(row["smiles"]),
        })
    return net_new, n_reused


# ---------------------------------------------------------------------------
# Full `dev04` Widened Stage-1 + Deduplicated Stage-2 Plan Builder
# ---------------------------------------------------------------------------

def run_dev04_wide_plan(
    out_root: Path,
    cfg: WideStage1Config,
    *,
    existing_score_cache_dir: Path | None = None,
    profile: str = "wave_d_s4_t1a",
    tier: str = "dev04",
    modes: Sequence[str] = ("noref", "twins"),
    datasets: Sequence[str] | None = None,
    score_mode: str = "auto",
    processes: int = 3,
    log=print,
) -> dict[str, Any]:
    """Generate widened Stage-1 pools on `dev04`, deduplicate vs existing score cache, and emit `--mode plan` or score locally."""
    from pipeline.evaluation import dev04_cube as DC
    from pipeline.evaluation import frozen_baselines as FB
    from pipeline.evaluation import judge as J
    from pipeline.isomer_rank.stage import read_spectra

    cfg.validate()
    t_all = time.time()
    out_root = Path(out_root).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    cache_dir = out_root / "score_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    target_ds = tuple(datasets) if datasets is not None else tuple(DC.DEV_DATASETS)
    for ds in target_ds:
        CBS.enforce_casmi_lock(dataset=ds)

    cdir = DC.resolve_cube_dir()
    need_chans = J.needed_channels_for_spec(J.preset_arrangement("wave_d_s4"))
    _, molecules, base, channels = DC.load_cube(cdir, channels=need_chans)
    truth = J._load_truth_keys(target_ds, base=base)
    base_dirs = FB.resolve_baseline_dirs(profile, target_ds, modes)

    ref = Reference()
    idx = Index()
    pidx = VNG.RefParentIndex(idx, ref, np_only=False)
    log(f"Loaded Reference ({ref.n:,}) & RefParentIndex ({pidx.n_parents:,} in {pidx.seconds_to_build}s)")

    ds_payloads: dict[str, dict[str, Any]] = {}
    total_unique = 0
    total_reused = 0
    total_net_new = 0
    per_ds_counts: dict[str, dict[str, Any]] = {}

    for ds in target_ds:
        known = VNS.compute_wave_d_s4_known_for_dataset(ds, molecules, base, channels, tier=tier)
        mols = known["mols"]
        if not mols:
            continue
        spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        CBS.enforce_casmi_lock(dataset=ds, spectra_path=spectra_path)
        flat_spec = VNS.load_flat_spectra(spectra_path, mols)
        spec_rk = read_spectra(spectra_path, list(mols), ranker_columns=True)

        ds_sub_idx = np.flatnonzero(base["dataset"].astype(str).to_numpy() == ds)
        spec_w = J.preset_arrangement("wave_d_s4")
        rk_parts = [J._resolve_col(channels, base, col_ref)[ds_sub_idx] for col_ref in spec_w["ranker_cols"]]
        rk_z_all = scorers.combine_checkpoint_cosines(rk_parts, known["mol_arr"], mode="zscore_mean")
        max_known_rk: dict[str, float] = {}
        for mi, mid in enumerate(mols):
            rows_m = known["order_m"][known["starts_m"][mi] : known["ends_m"][mi]]
            vals = rk_z_all[rows_m]
            fin = vals[np.isfinite(vals)]
            max_known_rk[mid] = float(np.max(fin)) if len(fin) else -1e9

        fb_by_mode: dict[str, tuple[pd.DataFrame, dict[str, pd.DataFrame]]] = {}
        for mode in modes:
            bdir = base_dirs[(ds, mode)]
            mols_df = pq.read_table(bdir / "molecules.parquet").to_pandas()
            rk_df = pq.read_table(bdir / "ranked.parquet").to_pandas()
            by_mid = {
                str(mid): grp.sort_values("rank", kind="mergesort").reset_index(drop=True)
                for mid, grp in rk_df.groupby("molecule_id", sort=False)
            }
            fb_by_mode[mode] = (mols_df, by_mid)

        ds_unique: dict[tuple[str, str], dict[str, Any]] = {}
        ds_ens4_cache: dict[tuple[str, str], float] = {}
        ds_flare2_cache: dict[tuple[str, str], float] = {}
        ds_exact_key_cache: dict[tuple[str, int], str | None] = {}
        merged_A_by_mode: dict[str, dict[str, list[dict[str, Any]]]] = {}
        merged_B_by_mode: dict[str, dict[str, list[dict[str, Any]]]] = {}

        for mode in modes:
            gen_cache_p = cache_dir / f"{ds}_{mode}_wide_gen_v1.json"
            if gen_cache_p.is_file():
                gdata = json.loads(gen_cache_p.read_text(encoding="utf-8"))
                mA, mB = gdata["mA"], gdata["mB"]
            else:
                _, by_mid = fb_by_mode[mode]
                hide_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / f"hide_{mode}.parquet"
                hidden, _ = read_hide(hide_p, mols, ref)
                del_map = {m: set(truth.get(m, set())) for m in mols}

                seeds_A: dict[str, list[dict[str, Any]]] = {}
                seeds_B: dict[str, list[dict[str, Any]]] = {}
                for mid in mols:
                    df_m = by_mid.get(mid)
                    if df_m is None or df_m.empty:
                        seeds_A[mid], seeds_B[mid] = [], []
                        continue
                    seeds_A[mid] = [
                        {"smiles": str(r["smiles"]), "formula_key": int(r["formula_key"]), "rank": i, "score": float(r["score"]), "key": str(r["key"])}
                        for i, (_, r) in enumerate(df_m.head(5).iterrows(), start=1)
                    ]
                    df_b = df_m[~df_m["key"].astype(str).isin(del_map[mid])]
                    seeds_B[mid] = [
                        {"smiles": str(r["smiles"]), "formula_key": int(r["formula_key"]), "rank": i, "score": float(r["score"]), "key": str(r["key"])}
                        for i, (_, r) in enumerate(df_b.head(5).iterrows(), start=1)
                    ]

                # Cond A raw generation
                p1A, _ = VNG.find_grounded_parents(
                    mols, known["top_formulas"], flat_spec, ref, pidx,
                    hidden=hidden, max_parents_per_mol=cfg.max_vnp1_parents, min_modcos=cfg.min_gen_vnp1_modcos,
                )
                v1A_raw, _ = VNG.generate_grounded_virtual_candidates(
                    p1A, idx, deleted_keys_by_mol=None, max_virtual_per_mol=cfg.max_raw_vnp1_per_mol, processes=processes,
                )
                p2A, _ = find_grounded_2step_parents(
                    mols, known["top_formulas"], flat_spec, ref, pidx,
                    hidden=hidden, max_parents_per_mol=cfg.max_vnp2_parents, min_modcos=cfg.min_gen_vnp2_modcos,
                )
                v2A_raw, _ = generate_raw_2step_candidates(
                    p2A, idx, deleted_keys_by_mol=None, max_virtual_per_mol=cfg.max_raw_vnp2_per_mol, processes=processes,
                )
                vrA_raw, _ = generate_raw_regio_swap_candidates(
                    seeds_A, idx, deleted_keys_by_mol=None,
                    max_candidates_per_mol=cfg.max_raw_regio_per_mol,
                    paired_cap_per_seed=cfg.paired_cap_per_seed,
                    include_paired=cfg.include_paired,
                    processes=processes,
                )
                mA, _ = prefilter_wide_stage1(
                    f"{ds}/{mode}/A", mols, v1A_raw, v2A_raw, vrA_raw, spectra_path,
                    known["rk_stats"], max_known_rk, idx, cfg,
                    deleted_keys_by_mol=None,
                    ens4_cache=ds_ens4_cache, flare2_cache=ds_flare2_cache, exact_key_cache=ds_exact_key_cache,
                    spec_rk=spec_rk, processes=processes, log=log,
                )

                # Cond B raw generation (strictly excluding truth from parents & exempting deleted_keys)
                p1B, _ = VNG.find_grounded_parents(
                    mols, known["top_formulas"], flat_spec, ref, pidx,
                    hidden=hidden, excluded_parent_keys_by_mol=del_map,
                    max_parents_per_mol=cfg.max_vnp1_parents, min_modcos=cfg.min_gen_vnp1_modcos,
                )
                v1B_raw, _ = VNG.generate_grounded_virtual_candidates(
                    p1B, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=cfg.max_raw_vnp1_per_mol, processes=processes,
                )
                p2B, _ = find_grounded_2step_parents(
                    mols, known["top_formulas"], flat_spec, ref, pidx,
                    hidden=hidden, excluded_parent_keys_by_mol=del_map,
                    max_parents_per_mol=cfg.max_vnp2_parents, min_modcos=cfg.min_gen_vnp2_modcos,
                )
                v2B_raw, _ = generate_raw_2step_candidates(
                    p2B, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=cfg.max_raw_vnp2_per_mol, processes=processes,
                )
                vrB_raw, _ = generate_raw_regio_swap_candidates(
                    seeds_B, idx, deleted_keys_by_mol=del_map,
                    max_candidates_per_mol=cfg.max_raw_regio_per_mol,
                    paired_cap_per_seed=cfg.paired_cap_per_seed,
                    include_paired=cfg.include_paired,
                    processes=processes,
                )
                mB, _ = prefilter_wide_stage1(
                    f"{ds}/{mode}/B", mols, v1B_raw, v2B_raw, vrB_raw, spectra_path,
                    known["rk_stats"], max_known_rk, idx, cfg,
                    deleted_keys_by_mol=del_map,
                    ens4_cache=ds_ens4_cache, flare2_cache=ds_flare2_cache, exact_key_cache=ds_exact_key_cache,
                    spec_rk=spec_rk, processes=processes, log=log,
                )

                DC._atomic_write_json(gen_cache_p, {"mA": mA, "mB": mB})

            merged_A_by_mode[mode] = mA
            merged_B_by_mode[mode] = mB
            for md in (mA, mB):
                for mid, clist in md.items():
                    for r in clist:
                        pk = (str(mid), str(r["key"]))
                        if pk not in ds_unique:
                            ds_unique[pk] = {"molecule_id": str(mid), "key": str(r["key"]), "smiles": str(r["smiles"])}

        existing_keys = load_existing_score_cache_keys(existing_score_cache_dir, ds)
        net_new, n_reused = deduplicate_against_score_cache(list(ds_unique.values()), existing_keys)
        total_unique += len(ds_unique)
        total_reused += n_reused
        total_net_new += len(net_new)
        per_ds_counts[ds] = {
            "n_mols": len(mols),
            "total_unique_pairs": len(ds_unique),
            "reused_cached_pairs": int(n_reused),
            "net_new_pairs": len(net_new),
            "mean_unique_per_mol": round(len(ds_unique) / max(1, len(mols)), 2),
        }
        log(
            f"[{ds}] Phase 1 complete: total_unique={len(ds_unique):,} | "
            f"reused_cached={n_reused:,} | net_new={len(net_new):,} ({per_ds_counts[ds]['mean_unique_per_mol']:.2f}/mol)"
        )
        ds_payloads[ds] = {
            "known": known,
            "mols": mols,
            "spectra_path": spectra_path,
            "unique_all": list(ds_unique.values()),
            "net_new": net_new,
        }

    log(
        f"TOTAL across {len(ds_payloads)} datasets: unique={total_unique:,} | "
        f"reused={total_reused:,} | net_new={total_net_new:,} (local cap={LOCAL_SCORE_CAP:,})"
    )

    if score_mode == "plan" or (score_mode == "auto" and total_net_new > LOCAL_SCORE_CAP):
        plan_dir = out_root / "colab_plan"
        plan_dir.mkdir(parents=True, exist_ok=True)
        plans: dict[str, Any] = {}
        for ds, pl in ds_payloads.items():
            cand_df = pd.DataFrame(pl["net_new"], columns=["molecule_id", "key", "smiles"])
            ds_pdir = plan_dir / ds
            ds_pdir.mkdir(parents=True, exist_ok=True)
            cand_p = ds_pdir / "candidates.parquet"
            DC._atomic_write_parquet(cand_p, cand_df)
            if len(cand_df) > 0:
                plans[ds] = CBS.build_plan(cand_p, ds_pdir, dataset=ds, profile=profile)
            else:
                plans[ds] = {"status": "ZERO_NET_NEW", "n_rows": 0}
        plan_summary = {
            "status": "PRE_RUN_REVIEW_NEEDED",
            "config": asdict(cfg),
            "total_unique_pairs": int(total_unique),
            "total_reused_cached_pairs": int(total_reused),
            "total_net_new_pairs": int(total_net_new),
            "local_score_cap": LOCAL_SCORE_CAP,
            "per_dataset": per_ds_counts,
            "plan_dir": str(plan_dir),
            "plans": plans,
            "elapsed_seconds": round(time.time() - t_all, 1),
        }
        DC._atomic_write_json(out_root / "colab_plan_summary.json", plan_summary)
        log(f"Net-new pairs ({total_net_new:,}) > {LOCAL_SCORE_CAP:,} (or --score-mode plan) -> wrote Colab --mode plan to {plan_dir}. Stopping for pre-run review.")
        return plan_summary

    # Local scoring path (ONLY when total_net_new <= LOCAL_SCORE_CAP)
    for ds, pl in ds_payloads.items():
        net_new = pl["net_new"]
        out_cache_p = cache_dir / f"{ds}_stage2_scores.parquet"
        frames: list[pd.DataFrame] = []
        if existing_score_cache_dir is not None:
            ex_p = Path(existing_score_cache_dir) / f"{ds}_stage2_scores.parquet"
            if ex_p.is_file():
                frames.append(pq.read_table(ex_p).to_pandas())
        if net_new:
            new_df = VNS.score_virtual_candidates_live(
                ds,
                pl["mols"],
                net_new,
                pl["spectra_path"],
                cache_path=cache_dir / f"{ds}_net_new_scores.parquet",
                processes=processes,
                log=log,
            )
            frames.append(new_df)
        if frames:
            merged_df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["molecule_id", "key"], keep="last")
            DC._atomic_write_parquet(out_cache_p, merged_df)

    summary = {
        "status": "SCORED_LOCALLY",
        "config": asdict(cfg),
        "total_unique_pairs": int(total_unique),
        "total_reused_cached_pairs": int(total_reused),
        "total_net_new_pairs": int(total_net_new),
        "per_dataset": per_ds_counts,
        "cache_dir": str(cache_dir),
        "elapsed_seconds": round(time.time() - t_all, 1),
    }
    DC._atomic_write_json(out_root / "run_summary.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Widened FLARE v2 + ens4 Stage-1 pre-filter for deep_reach (Track 2).")
    p.add_argument("--out", type=Path, default=OUT / "track2_deep_reach_wide")
    p.add_argument("--existing-score-cache-dir", type=Path, default=None)
    p.add_argument("--profile", default="wave_d_s4_t1a")
    p.add_argument("--tier", choices=("fast", "dev04"), default="dev04")
    p.add_argument("--score-mode", choices=("auto", "local", "plan"), default="auto")
    p.add_argument("--vnp1-cap", type=int, default=8)
    p.add_argument("--vnp2-cap", type=int, default=4)
    p.add_argument("--regio-cap", type=int, default=8)
    p.add_argument("--total-cap", type=int, default=None)
    p.add_argument("--no-flare-v2", action="store_true")
    p.add_argument("--processes", type=int, default=3)
    args = p.parse_args(argv)

    cfg = WideStage1Config(
        vnp1_cap=args.vnp1_cap,
        vnp2_cap=args.vnp2_cap,
        regio_cap=args.regio_cap,
        total_cap_per_mol=args.total_cap,
        use_flare_v2=not args.no_flare_v2,
    )
    res = run_dev04_wide_plan(
        args.out,
        cfg,
        existing_score_cache_dir=args.existing_score_cache_dir,
        profile=args.profile,
        tier=args.tier,
        score_mode=args.score_mode,
        processes=args.processes,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
