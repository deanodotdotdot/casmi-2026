"""Unit and invariant tests for `pipeline.formula_to_isomer.glyco_recomb`."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from pipeline.formula import rules
from pipeline.formula_to_isomer import glyco_recomb as GR
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer import virtual_np_grounded as VNG


def test_all_conjugate_reactions_compile_and_have_valid_deltas() -> None:
    assert len(GR.CONJUGATE_REACTIONS) >= 50
    for rxn in GR.CONJUGATE_REACTIONS:
        cr = AllChem.ReactionFromSmarts(rxn.smirks)
        assert cr is not None, f"Failed to compile SMIRKS for {rxn.name}"
        assert len(rxn.delta) == len(rules.ELEMENTS)
        assert any(x != 0 for x in rxn.delta), f"Zero delta for {rxn.name}"


def test_forward_conjugate_reaction_formula_conservation() -> None:
    quercetin = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
    pmol = VNG._prepare_parent_mol(quercetin)
    assert pmol is not None
    p_counts = VNG._mol_neutral_counts(pmol)
    assert p_counts is not None

    for rname in (
        "o_malonyl_hexosylation",
        "o_galloyl_hexosylation",
        "o_coumaroyl_hexosylation",
        "o_rutinosylation",
        "o_gentiobiosylation",
        "o_coumaroylation",
        "c_hexosylation",
        "o_sulfate_hexosylation",
    ):
        rxn = GR.CONJUGATE_BY_NAME[rname]
        t_counts = p_counts + np.asarray(rxn.delta, dtype=np.int64)
        prods = VNG.apply_reaction_to_mol(pmol, rxn, t_counts, max_products=3)
        assert len(prods) >= 1, f"{rname} produced 0 products on quercetin"
        for smi in prods:
            nf = structures.neutral_form(smi)
            assert nf.drop is None
            assert np.array_equal(rules.unpack_keys([int(nf.formula_key)])[0], t_counts)


def test_ms2_conjugate_evidence_detects_neutral_loss_and_diagnostic_ion() -> None:
    # Simulate a coumaroyl-hexoside [M+H]+ spectrum at m/z 611.160 with:
    # - neutral loss of coumaroyl-hexose (308.0896 Da -> fragment at 303.0704)
    # - diagnostic coumaroyl+ ion at m/z 147.0441
    prec = 611.160
    mz = np.array([147.0441, 303.0704, 465.1232], dtype=np.float64)
    it = np.array([0.6, 1.0, 0.4], dtype=np.float64)
    flat_spec = {
        "mol": np.array([0], dtype=np.int64),
        "adduct": ["[M+H]+"],
        "precursor_mz": np.array([prec], dtype=np.float64),
        "mz": mz,
        "it": it,
        "off": np.array([0, 3], dtype=np.int64),
    }
    ev = GR.detect_ms2_conjugate_evidence(["m0"], flat_spec)
    assert "m0" in ev
    d_coum_hex = VNG._delta(C=15, H=16, O=7)
    d_coum = VNG._delta(C=9, H=6, O=2)
    assert ev["m0"].get(d_coum_hex, 0.0) >= 0.9
    assert ev["m0"].get(d_coum, 0.0) >= 0.5


def test_core_migration_moves_hexose_to_other_sites_preserving_formula() -> None:
    # Quercetin 3-O-glucoside (isoquercitrin) -> should migrate hexose to 7-O, 4'-O, 3'-O, 5-O, etc.
    isoq = "O=c1c(OC2OC(CO)C(O)C(O)C2O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
    nf = structures.neutral_form(isoq)
    assert nf.drop is None
    fk = int(nf.formula_key)
    seed_key = structures.competition_key(isoq)
    assert seed_key is not None

    task = (
        "m_test",
        [{"smiles": isoq, "formula_key": fk, "rank": 1, "score": 10.0, "key": seed_key}],
        {fk: {seed_key}},
        set(),
        32,
    )
    mid, rows = GR._generate_core_recomb_worker(task)
    assert mid == "m_test"
    assert len(rows) >= 2
    for r in rows:
        assert r["key"] != seed_key
        assert int(r["formula_key"]) == fk
        nf_r = structures.neutral_form(r["smiles"])
        assert nf_r.drop is None and int(nf_r.formula_key) == fk


def test_merge_glyco_sources_deduplicates_and_combines_metadata() -> None:
    p = {
        "m1": [{
            "molecule_id": "m1", "key": "KEY1", "smiles": "CCO", "formula_key": 1,
            "parent_modcos": 0.72, "parent_n_matched": 4, "best_parent_key": "P1",
            "best_reaction": "o_coumaroylation", "reaction_category": "phenolic_acyl",
            "ms2_support": 0.8, "n_routes": 2,
        }]
    }
    c = {
        "m1": [{
            "molecule_id": "m1", "key": "KEY1", "smiles": "CCO", "formula_key": 1,
            "parent_modcos": 0.0, "parent_n_matched": 0, "best_parent_key": "S1",
            "best_reaction": "migrate_coumaroyl", "reaction_category": "core_migration",
            "ms2_support": 0.0, "n_routes": 3, "min_seed_rank": 2,
        }]
    }
    merged = GR.merge_glyco_sources(["m1"], p, c)
    assert len(merged["m1"]) == 1
    r = merged["m1"][0]
    assert r["has_glyco_parent"] and r["has_glyco_core"]
    assert r["n_routes"] == 5
    assert math.isclose(r["parent_modcos"], 0.72)
    assert math.isclose(r["ms2_support"], 0.8)


def test_glyco_admission_policy_zero_harm_invariants() -> None:
    # Load GlycoAdmissionPolicy & admit_candidates from run_dev04_eval
    import importlib.util
    ev_path = Path(__file__).resolve().parents[1] / "results/track2_glyco_recomb/run_dev04_eval.py"
    spec = importlib.util.spec_from_file_location("glyco_eval_mod", ev_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["glyco_eval_mod"] = mod
    spec.loader.exec_module(mod)

    with pytest.raises(ValueError):
        mod.GlycoAdmissionPolicy(kmax=3).validate()
    with pytest.raises(ValueError):
        mod.GlycoAdmissionPolicy(protect_top_m=1).validate()
    with pytest.raises(ValueError):
        mod.GlycoAdmissionPolicy(min_place=2).validate()

    known = [
        {"molecule_id": "m1", "key": f"K{i}", "smiles": "C", "formula_key": 1, "formula_rank": 1,
         "score": 20.0 - i, "prior": 5.0, "spectral": 10.0 - 0.5 * i, "fragment": 0.0, "analogue": 0.0,
         "formula": 0.0, "promoted": (i == 4)}
        for i in range(1, 11)
    ]
    # Novel with high modcos/ms2_support but sp_plus_f LOWER than K5 -> must NOT jump ahead of K5 or promoted K4 or places 1..3
    novels = [
        {"molecule_id": "m1", "key": "G1", "smiles": "CC", "formula_key": 1, "formula_rank": 1,
         "has_glyco_parent": True, "parent_modcos": 0.99, "parent_n_matched": 10, "ms2_support": 1.0,
         "n_routes": 5, "sp_plus_f": 9.2, "sp_neural": 9.2, "formula": 0.0, "glacier_v2": 0.8},
        {"molecule_id": "m1", "key": "G2", "smiles": "CCC", "formula_key": 1, "formula_rank": 1,
         "has_glyco_core": True, "n_routes": 2, "sp_plus_f": 12.0, "sp_neural": 12.0, "formula": 0.0, "glacier_v2": 0.9},
        {"molecule_id": "m1", "key": "G3", "smiles": "CCCC", "formula_key": 1, "formula_rank": 1,
         "has_glyco_core": True, "n_routes": 2, "sp_plus_f": 11.5, "sp_neural": 11.5, "formula": 0.0, "glacier_v2": 0.85},
    ]
    pol = mod.GlycoAdmissionPolicy(kmax=2, protect_top_m=2, min_place=4)
    out = mod.admit_candidates(known, novels, pol, top_k=25)
    # Places 1..3 and library-promoted K4 must be untouched at top 4
    assert [r["key"] for r in out[:4]] == ["K1", "K2", "K3", "K4"]
    gen_rows = [r for r in out if r["is_generated"]]
    assert len(gen_rows) <= 2
    for gr in gen_rows:
        assert gr["prior"] == 0.0
        assert gr["promoted"] is False
