"""Unit tests for Wave 17 live unannotated COCONUT enzymatic expansion (`live_coconut_enz` + `live_glacier_search`)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pipeline.c3_placer import live_coconut_enz as LCE
from pipeline.c3_placer import live_glacier_search as LGS
from pipeline.c3_placer import live_stage as LS
from pipeline.formula import rules
from pipeline.formula_to_isomer import glyco_recomb as GR
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.glacier_search import adaptive_router as AR
from pipeline.paths import ROOT

POLICY_PATH = ROOT / "pipeline" / "results" / "w16_o5_adaptive_routing" / "routing_policy_v1.json"
CFG_W16 = ROOT / "pipeline" / "results" / "w16_o1_live_w1a_sub" / "c3_placer_sub2_w1a_r1_rank13.json"
CFG_W17 = ROOT / "pipeline" / "results" / "w17_coconut_enz_r0" / "c3_placer_w17_coconut_enz_rank13.json"
CFG_W17_BIO = ROOT / "pipeline" / "results" / "w17_coconut_enz_r0" / "c3_placer_w17_bioactive_enz_rank13.json"


def _fk_of(formula: str) -> int:
    counts = rules.parse_formula(formula)
    assert counts is not None
    return int(rules.pack_keys(np.asarray([counts], dtype=np.int64))[0])


def _mass_of(formula: str) -> float:
    counts = rules.parse_formula(formula)
    assert counts is not None
    return float(rules.mass_of(np.asarray([counts], dtype=np.int64))[0])


def _write_synthetic_store(path: Path, rows: list[dict]) -> Path:
    schema = pa.schema([
        ("ik14", pa.string()),
        ("smiles", pa.string()),
        ("formula", pa.string()),
        ("formula_key", pa.uint64()),
        ("exact_mass", pa.float64()),
        ("polarity", pa.string()),
        ("mz", pa.list_(pa.float32())),
        ("inten", pa.list_(pa.float32())),
    ])
    tbl = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(tbl, path)
    return path


class _RecordingScorerBundle:
    """Deterministic scorer bundle that records Tier-1, ens4-only, and Tier-2 calls separately."""

    def __init__(
        self,
        *,
        ens4_map: dict[str, float] | None = None,
        t2_boost_keys: set[str] | None = None,
        step_clock_ens4=None,
        step_clock_t1=None,
        step_clock_t2=None,
    ) -> None:
        self.ens4_map = dict(ens4_map or {})
        self.t2_boost_keys = set(t2_boost_keys or ())
        self.step_clock_ens4 = step_clock_ens4
        self.step_clock_t1 = step_clock_t1
        self.step_clock_t2 = step_clock_t2
        self.ens4_calls: list[list[str]] = []
        self.t1_calls: list[list[str]] = []
        self.t2_calls: list[list[str]] = []
        self.cleared_count = 0

    def score_ens4_only(self, mid: str, smiles):
        smis = list(smiles)
        self.ens4_calls.append(smis)
        if self.step_clock_ens4 is not None:
            self.step_clock_ens4(len(smis))
        return np.array(
            [self.ens4_map.get(s, float(len(s) % 13) / 20.0) for s in smis],
            dtype=np.float64,
        )

    def score_tier1(self, mid: str, smiles, formula_strs):
        smis = list(smiles)
        self.t1_calls.append(smis)
        if self.step_clock_t1 is not None:
            self.step_clock_t1(len(smis))
        e = np.array([self.ens4_map.get(s, float(len(s) % 17) / 17.0) for s in smis], dtype=np.float64)
        h = np.array([float(sum(ord(c) for c in s) % 23) / 23.0 for s in smis], dtype=np.float64)
        return e, h

    def score_tier2(self, mid: str, smiles):
        smis = list(smiles)
        self.t2_calls.append(smis)
        if self.step_clock_t2 is not None:
            self.step_clock_t2(len(smis))
        keys = LGS.batch_competition_keys(smis, n_threads=1)
        gl = np.array(
            [0.98 if k in self.t2_boost_keys else 0.4 + 0.01 * (sum(ord(c) for c in s) % 29) for s, k in zip(smis, keys)],
            dtype=np.float64,
        )
        h2 = np.array(
            [0.95 if k in self.t2_boost_keys else 0.3 + 0.01 * (len(s) % 19) for s, k in zip(smis, keys)],
            dtype=np.float64,
        )
        h1 = np.array([0.2 + 0.01 * (i % 11) for i in range(len(smis))], dtype=np.float64)
        return gl, h2, h1

    def clear_per_query_cache(self) -> None:
        self.cleared_count += 1


class _FakeIdx:
    def __init__(self, keys_by_fk: dict[int, list[str]]) -> None:
        self.keys_by_fk = keys_by_fk

    def entries(self, fk: int):
        return {"key": pa.array(self.keys_by_fk.get(int(fk), []), type=pa.string())}


def _make_frame_and_pre(mid: str, fk: int, smi: str, key: str, *, extra_fks: list[int] | None = None):
    pre_rows = [
        {
            "molecule_id": mid, "rank": 1, "key": key, "smiles": smi, "formula_key": fk, "formula_rank": 1,
            "score": 8.0, "formula": 0.0, "promoted": False, "simulated": 0.25,
        },
        {
            "molecule_id": mid, "rank": 2, "key": key + "_2", "smiles": smi, "formula_key": fk, "formula_rank": 1,
            "score": 7.9, "formula": 0.0, "promoted": False, "simulated": 0.20,
        },
    ]
    rows = [
        {
            "cand": 0, "key": key, "formula_key": fk, "formula_llr": -0.1, "prior": 0.0, "in_shortlist": True,
            "lib": np.nan, "glacier_v2": 0.25, "flare_v1": 0.5, "flare_v2": 0.65, "iceberg_bf": np.nan, "cos_ens4": 0.4,
        },
        {
            "cand": 1, "key": key + "_2", "formula_key": fk, "formula_llr": -0.1, "prior": 0.0, "in_shortlist": True,
            "lib": np.nan, "glacier_v2": 0.20, "flare_v1": 0.4, "flare_v2": 0.60, "iceberg_bf": np.nan, "cos_ens4": 0.3,
        },
    ]
    for j, efk in enumerate(extra_fks or (), start=2):
        rows.append(
            {
                "cand": j, "key": f"{key}_E{j}", "formula_key": int(efk), "formula_llr": -0.1 - 0.1 * j,
                "prior": 0.0, "in_shortlist": True, "lib": np.nan, "glacier_v2": 0.15, "flare_v1": 0.3,
                "flare_v2": 0.55, "iceberg_bf": np.nan, "cos_ens4": 0.2,
            }
        )
    return pd.DataFrame(rows), pre_rows


# ----------------------------------------------------------------------------- 1. Reactions, Store, Polarity ModCos + ens4 union, Cap


def test_reaction_catalog_135_nonzero_deltas():
    assert len(LCE.CURATED_REACTIONS) == len(VNG.CURATED_REACTIONS) + len(GR.CONJUGATE_REACTIONS) == 135
    assert len({r.name for r in LCE.CURATED_REACTIONS}) == 135
    for d in LCE.ALL_DELTAS:
        assert any(x != 0 for x in d)
        assert d in LCE.DELTA_MASS


def test_store_loading_polarity_modcos_ens4_union_and_deterministic_cap(tmp_path):
    # Target formula: C7H8O (mass 108.0575; e.g. anisole COc1ccccc1 or cresols Cc1ccc(O)cc1).
    # Parent formula: C6H6O (phenol Oc1ccccc1, delta = +CH2) and C7H8O2 (guaiacol COc1ccccc1O, delta = -O)
    # and C7H6O2 (salicylaldehyde O=Cc1ccccc1O, delta = +H2-O).
    fk_target = _fk_of("C7H8O")
    fk_c6h6o = _fk_of("C6H6O")
    fk_c7h8o2 = _fk_of("C7H8O2")
    fk_c7h6o2 = _fk_of("C7H6O2")

    p1_smi = "Oc1ccccc1"          # phenol -> o_methylation -> anisole COc1ccccc1 (also c_methylation -> cresols)
    p2_smi = "COc1ccccc1O"        # guaiacol -> dehydroxylation_arom -> anisole (and others)
    p3_smi = "O=Cc1ccccc1O"       # salicylaldehyde -> carbonyl_to_methylene -> o-cresol Cc1ccccc1O
    p4_smi = "O=Cc1ccc(O)cc1"     # 4-hydroxybenzaldehyde -> carbonyl_to_methylene -> p-cresol Cc1ccc(O)cc1
    k1, k2, k3, k4 = LGS.batch_competition_keys([p1_smi, p2_smi, p3_smi, p4_smi], n_threads=1)

    m_p1, m_p2, m_p3, m_p4 = _mass_of("C6H6O"), _mass_of("C7H8O2"), _mass_of("C7H6O2"), _mass_of("C7H6O2")

    # p1 matches query POS spectrum (unsorted peaks in parquet to verify sorting!)
    # p3 matches ONLY NEG spectrum (should NOT match POS query!)
    # p4 matches ens4 strongly (top_ens4=1) despite 0.0 ModCos
    # p2 has low ModCos and low ens4 (should be excluded by top_modcos=1 U top_ens4=1!)
    rows = [
        {"ik14": k1, "smiles": p1_smi, "formula": "C6H6O", "formula_key": fk_c6h6o, "exact_mass": m_p1,
         "polarity": "pos", "mz": [77.04, 65.04], "inten": [0.9, 0.8]},
        {"ik14": k1, "smiles": p1_smi, "formula": "C6H6O", "formula_key": fk_c6h6o, "exact_mass": m_p1,
         "polarity": "neg", "mz": [50.0], "inten": [1.0]},
        {"ik14": k2, "smiles": p2_smi, "formula": "C7H8O2", "formula_key": fk_c7h8o2, "exact_mass": m_p2,
         "polarity": "pos", "mz": [41.0, 42.0], "inten": [0.5, 0.5]},
        {"ik14": k3, "smiles": p3_smi, "formula": "C7H6O2", "formula_key": fk_c7h6o2, "exact_mass": m_p3,
         "polarity": "neg", "mz": [65.04, 77.04], "inten": [0.8, 0.9]},
        {"ik14": k4, "smiles": p4_smi, "formula": "C7H6O2", "formula_key": fk_c7h6o2, "exact_mass": m_p4,
         "polarity": "pos", "mz": [43.0, 44.0], "inten": [0.5, 0.5]},
        # Null list row for defensive loading check
        {"ik14": "NULLSPECKEY000", "smiles": "Oc1ccccc1", "formula": "C6H6O", "formula_key": fk_c6h6o,
         "exact_mass": m_p1, "polarity": "pos", "mz": None, "inten": None},
    ]
    pq_a = _write_synthetic_store(tmp_path / "store_a.parquet", rows)
    pq_b = _write_synthetic_store(tmp_path / "store_b.parquet", list(reversed(rows)))

    store_a = LCE.CoconutEnzStore(pq_a)
    store_b = LCE.CoconutEnzStore(pq_b)
    assert store_a.n_parents == 5
    assert store_a.n_pos_spectra == 3
    assert store_a.n_neg_spectra == 2
    assert store_a.spec_for_ik14("NULLSPECKEY000", "pos") is None

    # Verify unsorted peaks got sorted ascending
    mz1, it1, _ = store_a.spec_for_ik14(k1, "pos")
    assert np.all(mz1[:-1] <= mz1[1:])
    assert np.allclose(mz1, [65.04, 77.04], atol=1e-4)

    # Query POS MS2 matching p1 directly (peaks at 65.04 and 77.04)
    q_ms2_pos = [(np.array([65.04, 77.04], dtype=np.float64), np.array([0.8, 0.9], dtype=np.float64), 109.0648, "pos")]
    bundle = _RecordingScorerBundle(ens4_map={p1_smi: 0.1, p2_smi: 0.2, p3_smi: 0.05, p4_smi: 0.95})

    cands_a, stats_a, hit_dl_a = LCE.generate_coconut_enz_candidates(
        "m1",
        store=store_a,
        target_formulas=[(fk_target, -0.1)],
        query_ms2=q_ms2_pos,
        scorer_bundle=bundle,
        known_by_fk={},
        shortlist_keys=frozenset(),
        protected_keys=frozenset(),
        top_formulas=5,
        top_modcos=1,
        top_ens4=1,
        max_products=20,
        n_threads=1,
    )
    assert not hit_dl_a
    # Only score_ens4_only called, NEVER score_tier1 (no W13-C1 h1_bce on cross-formula parents)!
    assert len(bundle.ens4_calls) == 1
    assert len(bundle.t1_calls) == 0
    assert stats_a["coconut_parents_selected"] == 2  # p1 (top ModCos) U p4 (top ens4)

    out_keys = {c["key"] for c in cands_a}
    anisole_k, pcresol_k = LGS.batch_competition_keys(["COc1ccccc1", "Cc1ccc(O)cc1"], n_threads=1)
    assert anisole_k in out_keys  # from p1 (Sim-ModCos)
    assert pcresol_k in out_keys  # from p4 (ens4)
    # p3 only had NEG spectrum (0.0 POS ModCos) and lowest ens4 -> NOT selected!
    assert all(c["best_parent_key"] in {k1, k4} for c in cands_a)
    for c in cands_a:
        assert c["seed_source"] == "coconut_enz"
        assert c["round_found"] == 0
        assert c["search_round"] == 0
        assert c["operator"]
        assert not any(ch in c["smiles"] for ch in ("@", "/", "\\"))

    # Verify deterministic cap independent of parquet row order!
    cands_cap_a, stats_cap_a, _ = LCE.generate_coconut_enz_candidates(
        "m1",
        store=store_a,
        target_formulas=[(fk_target, -0.1)],
        query_ms2=q_ms2_pos,
        scorer_bundle=bundle,
        known_by_fk={},
        shortlist_keys=frozenset(),
        protected_keys=frozenset(),
        top_formulas=5,
        top_modcos=4,
        top_ens4=4,
        max_products=2,
        n_threads=1,
    )
    cands_cap_b, stats_cap_b, _ = LCE.generate_coconut_enz_candidates(
        "m1",
        store=store_b,
        target_formulas=[(fk_target, -0.1)],
        query_ms2=q_ms2_pos,
        scorer_bundle=bundle,
        known_by_fk={},
        shortlist_keys=frozenset(),
        protected_keys=frozenset(),
        top_formulas=5,
        top_modcos=4,
        top_ens4=4,
        max_products=2,
        n_threads=1,
    )
    assert stats_cap_a["coconut_prods_raw"] > 2
    assert len(cands_cap_a) == 2
    assert cands_cap_a == cands_cap_b

    # Verify NEG query matches p3 (polarity matching)
    q_ms2_neg = [(np.array([65.04, 77.04], dtype=np.float64), np.array([0.8, 0.9], dtype=np.float64), 107.0502, "neg")]
    cands_neg, _, _ = LCE.generate_coconut_enz_candidates(
        "m1",
        store=store_a,
        target_formulas=[(fk_target, -0.1)],
        query_ms2=q_ms2_neg,
        scorer_bundle=_RecordingScorerBundle(ens4_map={p3_smi: 0.01}),
        known_by_fk={},
        shortlist_keys=frozenset(),
        protected_keys=frozenset(),
        top_formulas=5,
        top_modcos=1,
        top_ens4=0,
        max_products=20,
        n_threads=1,
    )
    assert len(cands_neg) >= 1
    assert all(c["best_parent_key"] == k3 for c in cands_neg)

    store_a.close()
    store_b.close()


# ----------------------------------------------------------------------------- 2. Strict exclusion enforcement & exact formula


def test_strict_exclusions_and_exact_formula_conservation(tmp_path):
    fk_target = _fk_of("C7H8O")
    fk_p = _fk_of("C6H6O")
    p_smi = "Oc1ccccc1"
    p_key = LGS.batch_competition_keys([p_smi], n_threads=1)[0]
    anisole_k, ocresol_k, mcresol_k, pcresol_k = LGS.batch_competition_keys(
        ["COc1ccccc1", "Cc1ccccc1O", "Cc1cccc(O)c1", "Cc1ccc(O)cc1"], n_threads=1
    )

    store_p = _write_synthetic_store(
        tmp_path / "excl.parquet",
        [
            {"ik14": p_key, "smiles": p_smi, "formula": "C6H6O", "formula_key": fk_p,
             "exact_mass": _mass_of("C6H6O"), "polarity": "pos", "mz": [65.04], "inten": [1.0]},
        ],
    )
    store = LCE.CoconutEnzStore(store_p)
    bundle = _RecordingScorerBundle()
    q_ms2 = [(np.array([65.04], dtype=np.float64), np.array([1.0], dtype=np.float64), 109.0648, "pos")]

    # Exclude 1 via known_by_fk, 1 via shortlist_keys, 1 via protected_keys, 1 via excluded_backfill_keys
    cands, _, _ = LCE.generate_coconut_enz_candidates(
        "m1",
        store=store,
        target_formulas=[(fk_target, -0.1)],
        query_ms2=q_ms2,
        scorer_bundle=bundle,
        known_by_fk={fk_target: frozenset({anisole_k})},
        shortlist_keys=frozenset({ocresol_k}),
        protected_keys=frozenset({mcresol_k}),
        excluded_backfill_keys=frozenset({pcresol_k}),
        top_formulas=5,
        top_modcos=10,
        top_ens4=10,
        max_products=50,
        n_threads=1,
    )
    emitted_keys = {c["key"] for c in cands}
    assert not (emitted_keys & {anisole_k, ocresol_k, mcresol_k, pcresol_k})

    # Verify exact formula conservation on all products (when none excluded)
    cands_all, _, _ = LCE.generate_coconut_enz_candidates(
        "m1",
        store=store,
        target_formulas=[(fk_target, -0.1)],
        query_ms2=q_ms2,
        scorer_bundle=bundle,
        known_by_fk={},
        shortlist_keys=frozenset(),
        protected_keys=frozenset(),
        top_formulas=5,
        top_modcos=10,
        top_ens4=10,
        max_products=50,
        n_threads=1,
    )
    assert {anisole_k, ocresol_k, mcresol_k, pcresol_k}.issubset({c["key"] for c in cands_all})
    target_counts = rules.unpack_keys([fk_target])[0]
    from rdkit import Chem

    for c in cands_all:
        mol = Chem.MolFromSmiles(c["smiles"])
        assert mol is not None
        assert np.array_equal(VNG._mol_neutral_counts(mol), target_counts)
        assert not any(ch in c["smiles"] for ch in ("@", "/", "\\"))

    # Parent exclusion: protected_keys, excluded_backfill_keys, and excluded_parent_keys all block parent expansion
    for kw in (
        {"protected_keys": frozenset({p_key})},
        {"excluded_backfill_keys": frozenset({p_key})},
        {"excluded_parent_keys": frozenset({p_key})},
    ):
        c_blk, st_blk, _ = LCE.generate_coconut_enz_candidates(
            "m1",
            store=store,
            target_formulas=[(fk_target, -0.1)],
            query_ms2=q_ms2,
            scorer_bundle=bundle,
            known_by_fk={},
            shortlist_keys=frozenset(),
            top_formulas=5,
            top_modcos=10,
            top_ens4=10,
            max_products=50,
            n_threads=1,
            **({"protected_keys": frozenset(), **kw}),
        )
        assert c_blk == []
        assert st_blk["coconut_parents_cand"] == 0

    # Key in excluded_parent_keys is STILL allowed to be emitted as a product from a different parent (Cond B!)
    c_condb, _, _ = LCE.generate_coconut_enz_candidates(
        "m1",
        store=store,
        target_formulas=[(fk_target, -0.1)],
        query_ms2=q_ms2,
        scorer_bundle=bundle,
        known_by_fk={},
        shortlist_keys=frozenset(),
        protected_keys=frozenset(),
        excluded_parent_keys=frozenset({anisole_k}),
        top_formulas=5,
        top_modcos=10,
        top_ens4=10,
        max_products=50,
        n_threads=1,
    )
    assert anisole_k in {c["key"] for c in c_condb}
    store.close()


# ----------------------------------------------------------------------------- 3. Direct Tier-2 bypass test


def test_direct_tier2_bypass_never_truncated_by_tier1(tmp_path):
    # Target: C7H8O. Give r0_raw MORE than r0_keep=2 reach seeds so Tier-1 runs and truncates r0_raw -> 2.
    # Also supply a COCONUT parent (phenol) whose products (anisole, cresols) have TERRIBLE ens4/h1 scores (-100),
    # yet MUST bypass Tier-1 completely and ALL enter score_tier2 directly alongside r0_kept!
    fk_target = _fk_of("C7H8O")
    fk_p = _fk_of("C6H6O")
    p_smi = "Oc1ccccc1"
    p_key = LGS.batch_competition_keys([p_smi], n_threads=1)[0]
    anisole_k = LGS.batch_competition_keys(["COc1ccccc1"], n_threads=1)[0]

    store_p = _write_synthetic_store(
        tmp_path / "bypass.parquet",
        [
            {"ik14": p_key, "smiles": p_smi, "formula": "C6H6O", "formula_key": fk_p,
             "exact_mass": _mass_of("C6H6O"), "polarity": "pos", "mz": [65.04], "inten": [1.0]},
        ],
    )
    store = LCE.CoconutEnzStore(store_p)

    # 4 reach1hop seeds (disjoint from anisole/cresols) > r0_keep=2 -> triggers Tier-1 truncation on r0_raw!
    reach_smis = ["OCc1ccccc1", "CC1=CC(=O)CC(C)=C1", "CC1=CC=C(O)C=C1", "C=CC1=CC(O)CC1"]
    # Wait: use exact C7H8O isomers distinct from anisole/o,m,p-cresol:
    reach_smis = ["OCc1ccccc1", "Cc1ccc(O)o1", "C#CCC1=CCOC1", "CC1=CC(=O)C=C1C"]
    valid_reach = []
    tc = rules.unpack_keys([fk_target])[0]
    from rdkit import Chem
    for s in ["OCc1ccccc1", "CC1=CC(=O)CC1=C", "C=CC1(O)C=CC=C1", "C1=CC(OC=C)=CC1"]:
        m = Chem.MolFromSmiles(s)
        if m is not None and np.array_equal(VNG._mol_neutral_counts(m), tc):
            valid_reach.append({"smiles": s, "formula_key": fk_target, "parent_modcos": 0.5})
    assert len(valid_reach) >= 3

    # Give anisole a terrible ens4 score (-99.0) so Tier-1 WOULD drop it if it ever entered Tier-1,
    # and boost anisole in Tier-2 so it wins Top-1 emitted!
    bundle = _RecordingScorerBundle(
        ens4_map={"COc1ccccc1": -99.0, p_smi: 0.9},
        t2_boost_keys={anisole_k},
    )
    df, pre_rows = _make_frame_and_pre("m1", fk_target, "OCc1ccccc1", "K_SHORT_1")

    rows, info = LGS.generate(
        {
            "routing_policy_file": str(POLICY_PATH),
            "budget_minutes": 10.0,
            "deep": {"r0_keep": 2, "r1_keep": 0, "parents_per_round": 4, "parents_top": 2,
                     "top_formulas": 1, "k_parents": 10, "top_k": 12},
            "standard": {"r0_keep": 2, "r1_keep": 0, "parents_per_round": 4, "parents_top": 2,
                         "top_formulas": 1, "k_parents": 10, "top_k": 12},
            "coconut_enz": {
                "enabled": True,
                "store_file": str(store_p),
                "deep": {"top_formulas": 5, "top_modcos": 10, "top_ens4": 10, "max_products": 50},
                "standard": {"top_formulas": 5, "top_modcos": 10, "top_ens4": 10, "max_products": 50},
            },
        },
        molecules=["m1"],
        frames={"m1": df},
        pre={"m1": pre_rows},
        capture={"idx": _FakeIdx({}), "novels_ready_by_mol": {"m1": valid_reach}},
        opts={},
        spectra_path=tmp_path / "missing.parquet",
        processes=1,
        device="cpu",
        log=lambda *_: None,
        _scorer_bundle=bundle,
        _coconut_store=store,
    )

    # Tier-1 was called ONLY on r0_raw (reach seeds), NEVER on coconut_enz products!
    all_t1_smis = {s for call in bundle.t1_calls for s in call}
    assert "COc1ccccc1" not in all_t1_smis

    # Tier-2 received BOTH r0_kept (2) AND ALL coconut_enz products (including anisole)!
    all_t2_smis = [s for call in bundle.t2_calls for s in call]
    assert "COc1ccccc1" in all_t2_smis
    assert info["counts"]["r0_kept"] == 2
    assert info["counts"]["coconut_prods_gen"] >= 4
    assert info["counts"]["coconut_prods_t2_scored"] == info["counts"]["coconut_prods_gen"]
    assert info["counts"]["t2_scored"] == info["counts"]["r0_kept"] + info["counts"]["coconut_prods_gen"]
    assert info["counts"]["coconut_emitted"] >= 1
    assert info["coconut_enz_enabled"] is True
    assert info["coconut_telemetry"]["coconut_prods_t2_scored"] == info["counts"]["coconut_prods_gen"]

    # Anisole won Rank-1 among emitted rows with seed_source == "coconut_enz" and operator set!
    assert rows["m1"][0]["key"] == anisole_k
    assert rows["m1"][0]["seed_source"] == "coconut_enz"
    assert rows["m1"][0]["operator"] == "o_methylation"
    store.close()


def test_coconut_enz_runs_even_when_r0_raw_is_empty_and_cond_b_rescue(tmp_path):
    """When r0_raw is empty (no BRICS/Reach/2hop/backfill), coconut_enz still runs & rescues Cond B answer."""
    fk_target = _fk_of("C7H8O")
    fk_p = _fk_of("C6H6O")
    p_smi = "Oc1ccccc1"
    p_key = LGS.batch_competition_keys([p_smi], n_threads=1)[0]
    anisole_k = LGS.batch_competition_keys(["COc1ccccc1"], n_threads=1)[0]

    store_p = _write_synthetic_store(
        tmp_path / "empty_r0.parquet",
        [
            {"ik14": p_key, "smiles": p_smi, "formula": "C6H6O", "formula_key": fk_p,
             "exact_mass": _mass_of("C6H6O"), "polarity": "pos", "mz": [65.04], "inten": [1.0]},
            # Also put anisole itself in store as a bogus parent to verify Cond B blocks it as a parent
            # while STILL allowing it to be emitted from phenol!
            {"ik14": anisole_k, "smiles": "COc1ccccc1", "formula": "C7H8O", "formula_key": fk_target,
             "exact_mass": _mass_of("C7H8O"), "polarity": "pos", "mz": [65.04], "inten": [1.0]},
        ],
    )
    store = LCE.CoconutEnzStore(store_p)
    emu_p = tmp_path / "emulate.json"
    emu_p.write_text(json.dumps({"m1": {"exclude_parent": [anisole_k], "delete_known": [anisole_k]}}))

    df, pre_rows = _make_frame_and_pre("m1", fk_target, "INVALID_NOT_BACKFILLED", "K_SHORT_1")
    bundle = _RecordingScorerBundle(t2_boost_keys={anisole_k})

    rows, info = LGS.generate(
        {
            "routing_policy_file": str(POLICY_PATH),
            "budget_minutes": 10.0,
            "backfill_top_shortlist": 0,  # force r0_raw to be empty!
            "emulate_file": str(emu_p),
            "deep": {"r0_keep": 10, "r1_keep": 0, "parents_per_round": 4, "parents_top": 2,
                     "top_formulas": 1, "k_parents": 10, "top_k": 12},
            "standard": {"r0_keep": 10, "r1_keep": 0, "parents_per_round": 4, "parents_top": 2,
                         "top_formulas": 1, "k_parents": 10, "top_k": 12},
            "coconut_enz": {
                "enabled": True,
                "store_file": str(store_p),
                "deep": {"top_formulas": 5, "top_modcos": 10, "top_ens4": 10, "max_products": 50},
            },
        },
        molecules=["m1"],
        frames={"m1": df},
        pre={"m1": pre_rows},
        capture={"idx": _FakeIdx({fk_target: [anisole_k]})},
        opts={},
        spectra_path=tmp_path / "missing.parquet",
        processes=1,
        device="cpu",
        log=lambda *_: None,
        _scorer_bundle=bundle,
        _coconut_store=store,
    )
    assert info["counts"]["r0_kept"] == 0
    assert info["counts"]["coconut_prods_gen"] >= 1
    assert rows["m1"][0]["key"] == anisole_k
    store.close()


# ----------------------------------------------------------------------------- 4. Strict 0.0 bit-exact OFF parity


def test_default_off_bit_exact_parity_and_no_import(tmp_path):
    fk = _fk_of("C10H12O2")
    df, pre_rows = _make_frame_and_pre("m1", fk, "CC(=O)OCc1ccccc1", "K_SHORT_1")

    base_cfg = {
        "routing_policy_file": str(POLICY_PATH),
        "budget_minutes": 10.0,
        "deep": {"r0_keep": 15, "r1_keep": 15, "parents_per_round": 4, "parents_top": 2,
                 "top_formulas": 1, "k_parents": 10, "top_k": 8},
        "standard": {"r0_keep": 15, "r1_keep": 15, "parents_per_round": 4, "parents_top": 2,
                     "top_formulas": 1, "k_parents": 10, "top_k": 8},
    }
    off_cfg = {
        **base_cfg,
        "coconut_enz": {"enabled": False, "store_file": "/nonexistent/must_not_be_opened.parquet"},
    }

    rows_omit, info_omit = LGS.generate(
        base_cfg,
        molecules=["m1"],
        frames={"m1": df},
        pre={"m1": pre_rows},
        capture={"idx": _FakeIdx({})},
        opts={},
        spectra_path=tmp_path / "missing.parquet",
        processes=1,
        device="cpu",
        log=lambda *_: None,
        _scorer_bundle=_RecordingScorerBundle(),
    )
    rows_off, info_off = LGS.generate(
        off_cfg,
        molecules=["m1"],
        frames={"m1": df},
        pre={"m1": pre_rows},
        capture={"idx": _FakeIdx({})},
        opts={},
        spectra_path=tmp_path / "missing.parquet",
        processes=1,
        device="cpu",
        log=lambda *_: None,
        _scorer_bundle=_RecordingScorerBundle(),
    )
    assert rows_omit == rows_off
    assert "coconut_enz_enabled" not in info_omit
    assert "coconut_enz_enabled" not in info_off
    assert "coconut_load" not in info_omit["timing_s"]
    assert "coconut_load" not in info_off["timing_s"]
    assert info_omit["counts"] == info_off["counts"]

    # Verify in a fresh subprocess that live_coconut_enz is NOT even imported when disabled!
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "import pandas as pd, numpy as np\n"
        "from pipeline.c3_placer import live_glacier_search as LGS\n"
        "from pipeline.formula import rules\n"
        "fk = int(rules.pack_keys(np.asarray([rules.parse_formula('C10H12O2')], np.int64))[0])\n"
        "pre = [{'molecule_id': 'm1', 'rank': 1, 'key': 'K1', 'smiles': 'CC(=O)OCc1ccccc1', 'formula_key': fk, 'formula_rank': 1, 'score': 8.0, 'formula': 0.0, 'promoted': False, 'simulated': 0.2}]\n"
        "df = pd.DataFrame([{'cand': 0, 'key': 'K1', 'formula_key': fk, 'formula_llr': -0.1, 'prior': 0.0, 'in_shortlist': True, 'lib': np.nan, 'glacier_v2': 0.2, 'flare_v1': 0.5, 'flare_v2': 0.6, 'iceberg_bf': np.nan, 'cos_ens4': 0.4}])\n"
        "class B:\n"
        "    def score_tier1(self, m, s, f): return np.zeros(len(s)), np.zeros(len(s))\n"
        "    def score_tier2(self, m, s): return np.zeros(len(s)), np.zeros(len(s)), np.zeros(len(s))\n"
        f"LGS.generate({{'routing_policy_file': {str(POLICY_PATH)!r}, 'budget_minutes': 5.0, 'coconut_enz': {{'enabled': False}}}}, "
        "molecules=['m1'], frames={'m1': df}, pre={'m1': pre}, capture={}, opts={}, spectra_path=Path('/nonexistent'), processes=1, device='cpu', log=lambda *_: None, _scorer_bundle=B())\n"
        "assert 'pipeline.c3_placer.live_coconut_enz' not in sys.modules, 'live_coconut_enz was imported when OFF!'\n"
    )
    subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), check=True)


# ----------------------------------------------------------------------------- 5. bundle_files & Kaggle zero-collision check


def test_bundle_files_and_kaggle_zero_collision_dry_run(tmp_path, monkeypatch):
    from pipeline import config as CFG
    from pipeline.deploy import kaggle_upload as KU

    # 1. W17 config includes coconut_glacier_parents.parquet; W16 config does not!
    files_w17 = LS.bundle_files(CFG_W17)
    names_w17 = [f.name for f in files_w17]
    assert len(names_w17) == len(set(names_w17))
    assert "c3_placer_w17_coconut_enz_rank13.json" in names_w17
    assert "coconut_glacier_parents.parquet" in names_w17
    assert "routing_policy_v1.json" in names_w17
    assert "c3_placer_gpu_p2_twohop_v2.pt" in names_w17
    assert "w15_ma1a_joint_rxn_ema.pt" in names_w17

    files_w16 = LS.bundle_files(CFG_W16)
    assert "coconut_glacier_parents.parquet" not in [f.name for f in files_w16]

    # 2. Missing store_file when coconut_enz.enabled=True raises FileNotFoundError!
    bad_cfg = json.loads(CFG_W17.read_text())
    bad_cfg["generators"]["other"]["coconut_enz"]["store_file"] = "/nonexistent/missing_coconut_store.parquet"
    bad_p = tmp_path / "bad_coco_cfg.json"
    bad_p.write_text(json.dumps(bad_cfg))
    with pytest.raises(FileNotFoundError):
        LS.bundle_files(bad_p)

    # 3. Profile w17_sub_coconut_enz loads cleanly & renders Kaggle notebook source
    pcfg = CFG.PipelineConfig.from_profile("w17_sub_coconut_enz")
    c3_specs = KU.c3_placer_bundle_files(pcfg)
    c3_names = [s.split(":", 1)[1] for s in c3_specs]
    assert "coconut_glacier_parents.parquet" in c3_names
    assert len(c3_names) == len(set(c3_names))
    src = KU.notebook_source(
        weights=pcfg.weights,
        stack_options={"c3_placer_config": Path(pcfg.c3_placer_config).name},
    )
    assert "c3_placer_w17_coconut_enz_rank13.json" in src

    # 4. Real kaggle_upload.ranker_dir() deduplication when deep_reach_predicted_parent_store_file
    #    and c3_placer_bundle_files point to the SAME file, and STILL collides on DIFFERENT files!
    fake_ranker_src = tmp_path / "ranker_src"
    fake_ranker_src.mkdir()
    ckpt_name = KU.checkpoint_name()
    stub_ckpt = fake_ranker_src / ckpt_name
    stub_ckpt.write_bytes(b"ckpt")
    (fake_ranker_src / KU.record_name(ckpt_name)).write_text(json.dumps({"copy": {"sha256": KU.sha256(stub_ckpt)}}))
    stub_wheel = tmp_path / "rdkit-2026.3.3-cp312-cp312-manylinux_2_28_x86_64.whl"
    stub_wheel.write_bytes(b"wheel")
    stub_glac = tmp_path / "glacier_msg.ckpt"
    stub_glac.write_bytes(b"glac")

    coco_a = tmp_path / "dir_a" / "coconut_glacier_parents.parquet"
    coco_a.parent.mkdir()
    coco_a.write_bytes(b"same_store")
    coco_b = tmp_path / "dir_b" / "coconut_glacier_parents.parquet"
    coco_b.parent.mkdir()
    coco_b.write_bytes(b"different_store")

    out_ds = tmp_path / "ranker_ds"
    monkeypatch.setattr(KU, "RANKER", fake_ranker_src)
    monkeypatch.setattr(KU, "RANKER_DATASET", out_ds)
    monkeypatch.setattr(KU, "glacier_files", lambda: {"glacier_msg.ckpt": stub_glac})
    monkeypatch.setattr(KU, "wheels", lambda: [stub_wheel])
    monkeypatch.setattr(KU, "git_commit", lambda: "deadbeef")
    monkeypatch.setattr(KU, "fast_chem_native_path", lambda: None)

    # Same resolved file -> ZERO collision!
    res_dir = KU.ranker_dir(
        weights="ranker",
        deep_reach_predicted_parent_store_file=str(coco_a),
        anacross_files=[f"{coco_a}:coconut_glacier_parents.parquet"],
    )
    manifest = json.loads((res_dir / "ranker_manifest.json").read_text())
    assert "coconut_glacier_parents.parquet" in manifest["files"]
    assert manifest["files"]["coconut_glacier_parents.parquet"]["sha256"] == KU.sha256(coco_a)

    # Two DIFFERENT files with the same basename -> MUST still fail with collision!
    with pytest.raises(SystemExit, match="collides"):
        KU.ranker_dir(
            weights="ranker",
            deep_reach_predicted_parent_store_file=str(coco_a),
            anacross_files=[f"{coco_b}:coconut_glacier_parents.parquet"],
        )


# ----------------------------------------------------------------------------- 6. WallClockDeadlineController non-overrunning


def test_deadline_non_overrunning_with_coconut_enz_enabled(tmp_path):
    """Slow ens4 parent scoring and/or slow Tier-2 scoring with coconut_enz enabled NEVER overruns 120s budget."""
    fk_target = _fk_of("C7H8O")
    fk_p = _fk_of("C6H6O")
    # 20 distinct phenol-like C6H6O parents (same SMILES, unique ik14s) so ens4 chunking runs multiple chunks
    p_rows = [
        {"ik14": f"COCOPARENT{i:04d}", "smiles": "Oc1ccccc1", "formula": "C6H6O", "formula_key": fk_p,
         "exact_mass": _mass_of("C6H6O"), "polarity": "pos", "mz": [65.04], "inten": [1.0]}
        for i in range(20)
    ]
    store_p = _write_synthetic_store(tmp_path / "dl_store.parquet", p_rows)
    store = LCE.CoconutEnzStore(store_p)

    # Case A: 10s setup + 60s per ens4 chunk under 120s budget -> MUST stop at <= 120s!
    now_a = [0.0]
    ticks_a = [0]

    def _clock_a() -> float:
        if ticks_a[0] == 1:
            now_a[0] = 10.0
        ticks_a[0] += 1
        return now_a[0]

    bundle_a = _RecordingScorerBundle(
        step_clock_ens4=lambda _n: now_a.__setitem__(0, now_a[0] + 60.0),
        step_clock_t2=lambda _n: now_a.__setitem__(0, now_a[0] + 60.0),
    )
    df, pre_rows = _make_frame_and_pre("m0", fk_target, "OCc1ccccc1", "K_m0")
    _, info_a = LGS.generate(
        {
            "routing_policy_file": str(POLICY_PATH),
            "budget_minutes": 2.0,
            "hard_stop_margin_s": 5.0,
            "min_cands_routed": 10,
            "score_chunk_size": 4,
            "deep": {"r0_keep": 10, "r1_keep": 10, "parents_per_round": 4, "parents_top": 2,
                     "top_formulas": 1, "k_parents": 10, "top_k": 5},
            "standard": {"r0_keep": 10, "r1_keep": 10, "parents_per_round": 4, "parents_top": 2,
                         "top_formulas": 1, "k_parents": 10, "top_k": 5},
            "coconut_enz": {
                "enabled": True,
                "store_file": str(store_p),
                "deep": {"top_formulas": 5, "top_modcos": 20, "top_ens4": 20, "max_products": 50},
            },
        },
        molecules=["m0"],
        frames={"m0": df},
        pre={"m0": pre_rows},
        capture={"idx": _FakeIdx({})},
        opts={},
        spectra_path=tmp_path / "missing.parquet",
        processes=1,
        device="cpu",
        log=lambda *_: None,
        _scorer_bundle=bundle_a,
        _clock=_clock_a,
        _coconut_store=store,
    )
    assert now_a[0] <= 120.0, f"Case A overran 120s budget: elapsed={now_a[0]}s"
    assert info_a["stopped_by_deadline"] >= 1

    # Case B: 10s setup + 15s per ens4 candidate -> probe chunk (4) takes 60s, stops cleanly at 70s <= 120s!
    now_b = [0.0]
    ticks_b = [0]

    def _clock_b() -> float:
        if ticks_b[0] == 1:
            now_b[0] = 10.0
        ticks_b[0] += 1
        return now_b[0]

    bundle_b = _RecordingScorerBundle(
        step_clock_ens4=lambda n: now_b.__setitem__(0, now_b[0] + 15.0 * n),
    )
    _, info_b = LGS.generate(
        {
            "routing_policy_file": str(POLICY_PATH),
            "budget_minutes": 2.0,
            "hard_stop_margin_s": 5.0,
            "min_cands_routed": 10,
            "deep": {"r0_keep": 10, "r1_keep": 10, "parents_per_round": 4, "parents_top": 2,
                     "top_formulas": 1, "k_parents": 10, "top_k": 5},
            "standard": {"r0_keep": 10, "r1_keep": 10, "parents_per_round": 4, "parents_top": 2,
                         "top_formulas": 1, "k_parents": 10, "top_k": 5},
            "coconut_enz": {
                "enabled": True,
                "store_file": str(store_p),
                "deep": {"top_formulas": 5, "top_modcos": 20, "top_ens4": 20, "max_products": 50},
            },
        },
        molecules=["m0"],
        frames={"m0": df},
        pre={"m0": pre_rows},
        capture={"idx": _FakeIdx({})},
        opts={},
        spectra_path=tmp_path / "missing.parquet",
        processes=1,
        device="cpu",
        log=lambda *_: None,
        _scorer_bundle=bundle_b,
        _clock=_clock_b,
        _coconut_store=store,
    )
    assert now_b[0] <= 120.0, f"Case B overran 120s budget: elapsed={now_b[0]}s"
    assert info_b["stopped_by_deadline"] >= 1

    # Case C: BudgetConfig accounts for coconut_enz max_products (DEEP nom=1400, STD nom=670) on N=400 & N=4000
    for n_total in (400, 4000):
        decs = []
        for i in range(n_total):
            r = i % 4
            t = AR.TIER_DEEP if r == 0 else (AR.TIER_STANDARD if r == 1 else AR.TIER_SKIP)
            u = 0.85 if r == 0 else (0.55 if r == 1 else 0.1)
            decs.append(AR.RouteDecision(f"q{i:04d}", t, AR.TIER_NAMES[t], 1.0 - 2.0 * u, u, "sim"))
        bcfg = AR.BudgetConfig(
            target_minutes=165.0,
            ms_per_candidate=18.0,
            fixed_query_overhead_s=2.0,
            tier2_multiplier=1400.0 / 670.0,
            min_cands_routed=40,
            max_cands_per_query=1400,
        )
        plan = AR.allocate_batch_budgets(decs, bcfg)
        assert plan.projected_total_minutes <= 165.0 + 1e-6
        assert plan.n_deep > 0
        assert plan.tier2_cands <= 1400

    # Case D: CoconutEnzStore load stops cleanly if deadline is already expired
    with pytest.raises(TimeoutError):
        LCE.CoconutEnzStore(store_p, should_stop=lambda: True)

    store.close()


# ----------------------------------------------------------------------------- 7. Extra parent store (Bioactive-898k)


def _write_synthetic_extra_store(path: Path, rows: list[dict]) -> Path:
    schema = pa.schema([
        ("ik14", pa.string()),
        ("smiles", pa.string()),
        ("formula_key", pa.uint64()),
        ("exact_mass", pa.float64()),
    ])
    tbl = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(tbl, path)
    return path


def test_extra_store_dedup_zero_modcos_ens4_scoring_and_cache(tmp_path):
    LCE.clear_coconut_enz_store_cache()
    try:
        fk_target = _fk_of("C7H8O")
        fk_c6h6o = _fk_of("C6H6O")
        fk_c7h6o2 = _fk_of("C7H6O2")
        fk_c7h6o = _fk_of("C7H6O")

        p1_smi = "Oc1ccccc1"          # phenol (in COCONUT with POS spectrum -> anisole/cresols)
        p2_smi = "O=Cc1ccccc1O"       # salicylaldehyde (extra-only, low ens4)
        p3_smi = "O=Cc1ccccc1"        # benzaldehyde (extra-only, high ens4 -> benzyl alcohol, NOT reachable from phenol!)
        k1, k2, k3 = LGS.batch_competition_keys([p1_smi, p2_smi, p3_smi], n_threads=1)
        anisole_k, benzyl_k = LGS.batch_competition_keys(["COc1ccccc1", "OCc1ccccc1"], n_threads=1)

        coco_p = _write_synthetic_store(
            tmp_path / "coco_base.parquet",
            [
                {"ik14": k1, "smiles": p1_smi, "formula": "C6H6O", "formula_key": fk_c6h6o,
                 "exact_mass": _mass_of("C6H6O"), "polarity": "pos", "mz": [65.04, 77.04], "inten": [0.8, 0.9]},
            ],
        )
        # Include k1 again in extra store (with bogus smiles) to verify COCONUT wins dedup!
        extra_p = _write_synthetic_extra_store(
            tmp_path / "bioactive_extra.parquet",
            [
                {"ik14": k1, "smiles": "SHOULD_BE_DEDUPED", "formula_key": fk_c6h6o, "exact_mass": 999.0},
                {"ik14": k2, "smiles": p2_smi, "formula_key": fk_c7h6o2, "exact_mass": _mass_of("C7H6O2")},
                {"ik14": k3, "smiles": p3_smi, "formula_key": fk_c7h6o, "exact_mass": _mass_of("C7H6O")},
            ],
        )

        # 1. Cache keys (store, None) and (store, extra) are distinct; extra=None is bit-exact COCONUT-only.
        st_only = LCE.get_coconut_enz_store(coco_p, extra_store_path=None, use_cache=True)
        st_only_2 = LCE.get_coconut_enz_store(coco_p, extra_store_path=None, use_cache=True)
        st_bio = LCE.get_coconut_enz_store(coco_p, extra_store_path=extra_p, use_cache=True)
        st_bio_2 = LCE.get_coconut_enz_store(coco_p, extra_store_path=extra_p, use_cache=True)
        assert st_only is st_only_2
        assert st_bio is st_bio_2
        assert st_only is not st_bio

        assert (st_only.n_coconut_parents, st_only.n_extra_parents, st_only.n_total_parents) == (1, 0, 1)
        assert (st_bio.n_coconut_parents, st_bio.n_extra_parents, st_bio.n_total_parents) == (1, 2, 3)
        assert st_bio.smiles[st_bio.ik_to_pid[k1]] == p1_smi  # COCONUT preserved on duplicate ik14
        assert len(st_bio.by_fk[fk_c6h6o]) == 1
        assert st_bio.spec_for_ik14(k1, "pos") is not None
        assert st_bio.spec_for_ik14(k2, "pos") is None
        assert st_bio.spec_for_ik14(k2, "neg") is None
        assert st_bio.spec_for_ik14(k3, "pos") is None
        assert tuple(st_bio._pos_span[st_bio.ik_to_pid[k3]].tolist()) == (0, 0)
        assert tuple(st_bio._neg_span[st_bio.ik_to_pid[k3]].tolist()) == (0, 0)

        q_ms2 = [(np.array([65.04, 77.04], dtype=np.float64), np.array([0.8, 0.9], dtype=np.float64), 109.0648, "pos")]
        bundle = _RecordingScorerBundle(ens4_map={p1_smi: 0.1, p2_smi: 0.05, p3_smi: 0.95})

        # 2. Extra parents NEVER enter Top-{top_modcos} Sim-ModCos (top_ens4=0 -> only k1 selected)
        cands_mc, st_mc, _ = LCE.generate_coconut_enz_candidates(
            "m1",
            store=st_bio,
            target_formulas=[(fk_target, -0.1)],
            query_ms2=q_ms2,
            scorer_bundle=bundle,
            known_by_fk={},
            shortlist_keys=frozenset(),
            protected_keys=frozenset(),
            top_formulas=5,
            top_modcos=10,
            top_ens4=0,
            max_products=50,
            n_threads=1,
        )
        assert st_mc["coconut_parents_scored"] == 3
        assert st_mc["coconut_parents_selected"] == 1
        assert all(c["best_parent_key"] == k1 for c in cands_mc)
        # Bit-exact parity with COCONUT-only when top_ens4=0
        cands_only, _, _ = LCE.generate_coconut_enz_candidates(
            "m1",
            store=st_only,
            target_formulas=[(fk_target, -0.1)],
            query_ms2=q_ms2,
            scorer_bundle=bundle,
            known_by_fk={},
            shortlist_keys=frozenset(),
            protected_keys=frozenset(),
            top_formulas=5,
            top_modcos=10,
            top_ens4=0,
            max_products=50,
            n_threads=1,
        )
        assert cands_mc == cands_only

        # 3. Extra parent k3 IS selected via Top-{top_ens4} ens4 and generates p-cresol with parent_modcos == 0.0!
        cands_union, st_union, _ = LCE.generate_coconut_enz_candidates(
            "m1",
            store=st_bio,
            target_formulas=[(fk_target, -0.1)],
            query_ms2=q_ms2,
            scorer_bundle=bundle,
            known_by_fk={},
            shortlist_keys=frozenset(),
            protected_keys=frozenset(),
            top_formulas=5,
            top_modcos=1,
            top_ens4=1,
            max_products=50,
            n_threads=1,
        )
        assert st_union["coconut_parents_selected"] == 2  # k1 (ModCos) U k3 (ens4)
        by_key = {c["key"]: c for c in cands_union}
        assert anisole_k in by_key and by_key[anisole_k]["best_parent_key"] == k1
        assert benzyl_k in by_key and by_key[benzyl_k]["best_parent_key"] == k3
        assert by_key[benzyl_k]["parent_modcos"] == 0.0

        # 4. Deadline check during extra store load
        with pytest.raises(TimeoutError):
            LCE.CoconutEnzStore(coco_p, extra_store_path=extra_p, should_stop=lambda: True)
    finally:
        LCE.clear_coconut_enz_store_cache()


def test_bioactive_enz_profile_bundle_fail_open_and_telemetry(tmp_path, monkeypatch):
    from pipeline import config as CFG
    from pipeline.deploy import kaggle_upload as KU

    LCE.clear_coconut_enz_store_cache()
    try:
        # 1. Both W17 profiles parse cleanly in local and Kaggle modes
        for pname in ("w17_sub_coconut_enz", "w17_sub_bioactive_enz"):
            loc = CFG.PipelineConfig.from_profile(pname, kaggle_mode=False)
            kag = CFG.PipelineConfig.from_profile(pname, kaggle_mode=True)
            wb = KU.notebook_set(loc.weights)
            stack = kag.to_stack_options(weights_block=wb)
            assert stack == CFG.validate_stack_options(stack, weights_block=wb)
            assert Path(loc.c3_placer_config).is_file()

        cfg_coco = json.loads(CFG_W17.read_text())
        cfg_bio = json.loads(CFG_W17_BIO.read_text())
        assert cfg_coco["generators"]["other"]["coconut_enz"].get("extra_store_file") is None
        assert cfg_bio["generators"]["other"]["coconut_enz"]["extra_store_file"] == LCE.DEFAULT_EXTRA_STORE_FILE
        assert cfg_bio["generators"]["other"]["coconut_enz"]["deep"] == {
            "top_formulas": 10, "top_modcos": 100, "top_ens4": 500, "max_products": 1000,
        }
        assert cfg_bio["generators"]["other"]["coconut_enz"]["standard"] == {
            "top_formulas": 5, "top_modcos": 50, "top_ens4": 250, "max_products": 500,
        }

        # 2. bundle_files & kaggle_upload bundle bioactive_898k_parents.parquet ONLY for w17_sub_bioactive_enz
        files_coco = [f.name for f in LS.bundle_files(CFG_W17)]
        files_bio = [f.name for f in LS.bundle_files(CFG_W17_BIO)]
        assert "bioactive_898k_parents.parquet" not in files_coco
        assert "bioactive_898k_parents.parquet" in files_bio
        assert "coconut_glacier_parents.parquet" in files_bio
        assert len(files_bio) == len(set(files_bio))

        pcfg_bio = CFG.PipelineConfig.from_profile("w17_sub_bioactive_enz", kaggle_mode=False)
        c3_specs = KU.c3_placer_bundle_files(pcfg_bio)
        c3_names = [s.split(":", 1)[1] for s in c3_specs]
        assert "bioactive_898k_parents.parquet" in c3_names
        assert "coconut_glacier_parents.parquet" in c3_names
        assert len(c3_names) == len(set(c3_names))

        # Missing extra_store_file raises FileNotFoundError in bundle_files
        bad_bio = json.loads(CFG_W17_BIO.read_text())
        bad_bio["generators"]["other"]["coconut_enz"]["extra_store_file"] = "/nonexistent/missing_bio.parquet"
        bad_bio_p = tmp_path / "bad_bio_cfg.json"
        bad_bio_p.write_text(json.dumps(bad_bio))
        with pytest.raises(FileNotFoundError):
            LS.bundle_files(bad_bio_p)

        # 3. Live LGS.generate records extra-store telemetry & supports fail_open on missing extra_store_file
        fk_target = _fk_of("C7H8O")
        fk_c6h6o = _fk_of("C6H6O")
        fk_c7h6o2 = _fk_of("C7H6O2")
        p1_smi = "Oc1ccccc1"
        p3_smi = "O=Cc1ccc(O)cc1"
        k1, k3 = LGS.batch_competition_keys([p1_smi, p3_smi], n_threads=1)
        pcresol_k = LGS.batch_competition_keys(["Cc1ccc(O)cc1"], n_threads=1)[0]

        coco_p = _write_synthetic_store(
            tmp_path / "coco_tel.parquet",
            [{"ik14": k1, "smiles": p1_smi, "formula": "C6H6O", "formula_key": fk_c6h6o,
              "exact_mass": _mass_of("C6H6O"), "polarity": "pos", "mz": [65.04], "inten": [1.0]}],
        )
        extra_p = _write_synthetic_extra_store(
            tmp_path / "extra_tel.parquet",
            [{"ik14": k3, "smiles": p3_smi, "formula_key": fk_c7h6o2, "exact_mass": _mass_of("C7H6O2")}],
        )
        df, pre_rows = _make_frame_and_pre("m1", fk_target, "OCc1ccccc1", "K_SHORT_1")
        bundle = _RecordingScorerBundle(ens4_map={p1_smi: 0.1, p3_smi: 0.99}, t2_boost_keys={pcresol_k})

        rows_bio, info_bio = LGS.generate(
            {
                "routing_policy_file": str(POLICY_PATH),
                "budget_minutes": 10.0,
                "deep": {"r0_keep": 5, "r1_keep": 0, "parents_per_round": 4, "parents_top": 2,
                         "top_formulas": 1, "k_parents": 10, "top_k": 12},
                "standard": {"r0_keep": 5, "r1_keep": 0, "parents_per_round": 4, "parents_top": 2,
                             "top_formulas": 1, "k_parents": 10, "top_k": 12},
                "coconut_enz": {
                    "enabled": True,
                    "store_file": str(coco_p),
                    "extra_store_file": str(extra_p),
                    "deep": {"top_formulas": 5, "top_modcos": 10, "top_ens4": 10, "max_products": 50},
                },
            },
            molecules=["m1"],
            frames={"m1": df},
            pre={"m1": pre_rows},
            capture={"idx": _FakeIdx({})},
            opts={},
            spectra_path=tmp_path / "missing.parquet",
            processes=1,
            device="cpu",
            log=lambda *_: None,
            _scorer_bundle=bundle,
        )
        assert info_bio["coconut_telemetry"]["n_coconut_parents"] == 1
        assert info_bio["coconut_telemetry"]["n_extra_parents"] == 1
        assert info_bio["coconut_telemetry"]["n_total_parents"] == 2
        assert info_bio["coconut_extra_store_file"] == str(extra_p)
        assert rows_bio["m1"][0]["key"] == pcresol_k

        # fail_open=True with missing extra_store_file degrades cleanly to COCONUT-only
        _, info_fo = LGS.generate(
            {
                "routing_policy_file": str(POLICY_PATH),
                "budget_minutes": 10.0,
                "deep": {"r0_keep": 5, "r1_keep": 0, "parents_per_round": 4, "parents_top": 2,
                         "top_formulas": 1, "k_parents": 10, "top_k": 12},
                "coconut_enz": {
                    "enabled": True,
                    "store_file": str(coco_p),
                    "extra_store_file": "/nonexistent/missing_bio.parquet",
                    "fail_open": True,
                    "deep": {"top_formulas": 5, "top_modcos": 10, "top_ens4": 10, "max_products": 50},
                },
            },
            molecules=["m1"],
            frames={"m1": df},
            pre={"m1": pre_rows},
            capture={"idx": _FakeIdx({})},
            opts={},
            spectra_path=tmp_path / "missing.parquet",
            processes=1,
            device="cpu",
            log=lambda *_: None,
            _scorer_bundle=bundle,
        )
        assert info_fo["coconut_telemetry"]["n_coconut_parents"] == 1
        assert info_fo["coconut_telemetry"]["n_extra_parents"] == 0
        assert "coconut_extra_store_file" not in info_fo
    finally:
        LCE.clear_coconut_enz_store_cache()
