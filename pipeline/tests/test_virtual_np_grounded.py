"""Unit tests for Track 2A Grounded Virtual Natural Products (`virtual_np_grounded.py` and `virtual_np_stage.py`)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from pipeline.formula import rules
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer.virtual_np_grounded import (
    CURATED_REACTIONS,
    REACTIONS_BY_DELTA,
    REACTIONS_BY_NAME,
    _compile_reaction,
    _prepare_parent_mol,
    apply_reaction_to_mol,
    find_grounded_parents,
    modified_cosine,
    pair_modified_cosines,
    parent_formula_key,
)
from pipeline.isomer_rank.cosine import cosine as plain_cosine
from pipeline.isomer_rank.virtual_np_stage import AdmissionPolicy, admit_virtual_candidates


# ---------------------------------------------------------------------------
# 1. Modified (mass-shifted) cosine tests
# ---------------------------------------------------------------------------

def test_modified_cosine_zero_shift_matches_plain_cosine():
    am = np.array([100.05, 150.10, 200.15, 250.20])
    ai = np.array([0.4, 1.0, 0.6, 0.2])
    bm = np.array([100.052, 150.101, 220.0, 250.205])
    bi = np.array([0.5, 0.9, 0.3, 0.25])
    mc, mp = modified_cosine(am, ai, bm, bi, delta_mz=0.0, tol=0.01, below_precursor=0.0, min_matched_peaks=1)
    pc = plain_cosine(am, ai, bm, bi, tol=0.01)
    assert mp == 3
    assert np.isclose(mc, pc, atol=1e-12)


def test_modified_cosine_exact_shifted_and_mixed_peaks():
    # Parent has peaks at 100, 150, 200. Query has direct match at 100 and +14.01565 (CH2) shifted matches at 164.01565, 214.01565.
    delta_ch2 = float(np.asarray(REACTIONS_BY_NAME["o_methylation"].delta, dtype=np.float64) @ rules.MASSES)
    bm = np.array([100.05, 150.10, 200.15])
    bi = np.array([0.5, 1.0, 0.5])
    am = np.array([100.05, 150.10 + delta_ch2, 200.15 + delta_ch2])
    ai = np.array([0.5, 1.0, 0.5])

    mc, mp = modified_cosine(am, ai, bm, bi, delta_mz=delta_ch2, precursor_a=350.0, precursor_b=350.0 - delta_ch2, tol=0.01)
    assert mp == 3
    assert np.isclose(mc, 1.0, atol=1e-12)

    # Without shift, only 1 peak (100.05) matches -> much lower cosine
    mc0, mp0 = modified_cosine(am, ai, bm, bi, delta_mz=0.0, precursor_a=350.0, precursor_b=350.0 - delta_ch2, tol=0.01)
    assert mp0 == 1
    assert mc0 < 0.3


def test_modified_cosine_precursor_stripping_and_min_matched_shrinkage():
    # Only precursor peak matches -> stripped when below_precursor=1.5
    am = np.array([120.0, 300.0])
    ai = np.array([0.2, 1.0])
    bm = np.array([180.0, 286.0])
    bi = np.array([0.2, 1.0])
    mc, mp = modified_cosine(am, ai, bm, bi, delta_mz=14.0, precursor_a=300.0, precursor_b=286.0, below_precursor=1.5)
    assert mp == 0
    assert mc == 0.0

    # 1 fragment peak match with min_matched_peaks=2 -> shrunk by 1/2
    am2 = np.array([120.0, 250.0])
    ai2 = np.array([1.0, 0.01])
    bm2 = np.array([120.0, 180.0])
    bi2 = np.array([1.0, 0.01])
    mc1, mp1 = modified_cosine(am2, ai2, bm2, bi2, delta_mz=14.0, precursor_a=300.0, precursor_b=286.0, min_matched_peaks=1)
    mc2, mp2 = modified_cosine(am2, ai2, bm2, bi2, delta_mz=14.0, precursor_a=300.0, precursor_b=286.0, min_matched_peaks=2)
    assert mp1 == 1 and mp2 == 1
    assert np.isclose(mc2, mc1 * 0.5, atol=1e-12)


def test_pair_modified_cosines_batch_and_empty():
    s0, m0 = pair_modified_cosines(
        np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float64),
        np.zeros(0), np.zeros(0), np.array([0]), np.zeros(0),
        np.zeros(0), np.zeros(0), np.array([0]), np.zeros(0),
    )
    assert len(s0) == 0 and len(m0) == 0


# ---------------------------------------------------------------------------
# 2. Exact ΔFormula SMIRKS compilation & conservation tests
# ---------------------------------------------------------------------------

def test_all_curated_reactions_compile_and_have_nonzero_delta():
    assert len(CURATED_REACTIONS) >= 59
    for rxn in CURATED_REACTIONS:
        assert any(x != 0 for x in rxn.delta), f"reaction {rxn.name} has zero delta"
        compiled = _compile_reaction(rxn)
        assert compiled is not None


@pytest.mark.parametrize(
    "rxn_name,parent_smi,expected_prod_smi",
    [
        ("o_methylation", "Oc1ccccc1", "COc1ccccc1"),
        ("o_demethylation", "COc1ccccc1", "Oc1ccccc1"),
        ("hydroxylation_arom", "c1ccccc1", "Oc1ccccc1"),
        ("c_prenylation_arom", "c1ccccc1", "CC(C)=CCc1ccccc1"),
        ("o_glucuronidation", "Oc1ccccc1", "O=C(O)C1OC(Oc2ccccc2)C(O)C(O)C1O"),
        ("o_hexosylation", "Oc1ccccc1", "OCC1OC(Oc2ccccc2)C(O)C(O)C1O"),
    ],
)
def test_smirks_exact_formula_conservation(rxn_name: str, parent_smi: str, expected_prod_smi: str):
    rxn = REACTIONS_BY_NAME[rxn_name]
    p_nf = structures.neutral_form(parent_smi)
    assert p_nf is not None
    p_counts = rules.unpack_keys([p_nf.formula_key])[0]
    t_counts = p_counts + np.asarray(rxn.delta, dtype=np.int64)
    t_fkey = int(rules.pack_keys(t_counts)[0])

    # Reverse formula lookup recovers exact parent formula key
    assert parent_formula_key(t_counts, rxn.delta) == int(p_nf.formula_key)

    pmol = _prepare_parent_mol(parent_smi)
    assert pmol is not None
    prods = apply_reaction_to_mol(pmol, rxn, t_counts)
    assert len(prods) >= 1
    expected_key = structures.competition_key(expected_prod_smi)
    prod_keys = {structures.competition_key(s) for s in prods}
    assert expected_key in prod_keys
    for s in prods:
        nf = structures.neutral_form(s)
        assert nf is not None and int(nf.formula_key) == t_fkey


# ---------------------------------------------------------------------------
# 3. Strict hide-list non-leakage test
# ---------------------------------------------------------------------------

def test_find_grounded_parents_honors_hide_list():
    # Synthetic query (anisole, C7H8O) and parent (phenol, C6H6O) differing by +CH2
    p_nf = structures.neutral_form("Oc1ccccc1")
    q_nf = structures.neutral_form("COc1ccccc1")
    assert p_nf is not None and q_nf is not None
    p_fkey = int(p_nf.formula_key)
    q_fkey = int(q_nf.formula_key)
    delta_ch2 = REACTIONS_BY_NAME["o_methylation"].delta
    dmz = float(np.asarray(delta_ch2, dtype=np.float64) @ rules.MASSES)

    # Minimal mock Reference with 1 parent spectrum (index 0)
    class MockRef:
        n = 1
        adducts = ["[M+H]+"]
        adduct_code = {"[M+H]+": 0}
        peak_mz = np.array([65.039, 77.039, 95.049], dtype=np.float64)
        peak_intensity = np.array([0.5, 1.0, 0.8], dtype=np.float64)
        spectrum_peak_starts = np.array([0, 3], dtype=np.int64)
        spectrum_precursor_mz = np.array([95.049], dtype=np.float64)

        def groups(self, key_index, adduct_code):
            ok = (np.asarray(key_index) == 0) & (np.asarray(adduct_code) == 0)
            st = np.zeros(len(ok), np.int64)
            en = np.where(ok, 1, 0).astype(np.int64)
            return st, en

    class MockParentIndex:
        unique_fkeys = np.array([p_fkey], dtype=np.uint64)
        starts = np.array([0, 1], dtype=np.int64)
        ref_key_idx = np.array([0], dtype=np.int64)
        is_np = np.array([True], dtype=bool)
        keys = [structures.competition_key("Oc1ccccc1")]
        smiles = ["Oc1ccccc1"]

        def span(self, fk):
            return (0, 1) if int(fk) == p_fkey else (0, 0)

    spectra = {
        "mol": np.array([0], dtype=np.int64),
        "adduct": ["[M+H]+"],
        "precursor_mz": np.array([109.065], dtype=np.float64),
        "mz": np.array([65.039, 77.039 + dmz, 95.049 + dmz], dtype=np.float64),
        "it": np.array([0.5, 1.0, 0.8], dtype=np.float64),
        "off": np.array([0, 3], dtype=np.int64),
    }

    # Without hide: parent is found with high modified cosine
    parents_vis, stats_vis = find_grounded_parents(
        ["mol_0"], {"mol_0": [q_fkey]}, spectra, MockRef(), MockParentIndex(),
        hidden=None, deltas=[delta_ch2], min_modcos=0.5, min_matched_peaks=2,
    )
    assert len(parents_vis["mol_0"]) == 1
    assert parents_vis["mol_0"][0]["modcos"] > 0.99
    assert stats_vis["reference_pairs_hidden"] == 0

    # With hide code 0 * 1 + 0 = 0: parent MUST be completely hidden (zero leakage!)
    parents_hid, stats_hid = find_grounded_parents(
        ["mol_0"], {"mol_0": [q_fkey]}, spectra, MockRef(), MockParentIndex(),
        hidden=np.array([0], dtype=np.int64), deltas=[delta_ch2], min_modcos=0.5, min_matched_peaks=2,
    )
    assert len(parents_hid["mol_0"]) == 0
    assert stats_hid["reference_pairs_hidden"] == 1
    assert stats_hid["reference_pairs_scored"] == 0

    # With excluded_parent_keys_by_mol: excluded parent key is strictly blocked even without hide list
    p_key = structures.competition_key("Oc1ccccc1")
    parents_excl, stats_excl = find_grounded_parents(
        ["mol_0"], {"mol_0": [q_fkey]}, spectra, MockRef(), MockParentIndex(),
        hidden=None, excluded_parent_keys_by_mol={"mol_0": {p_key}}, deltas=[delta_ch2], min_modcos=0.5, min_matched_peaks=2,
    )
    assert len(parents_excl["mol_0"]) == 0
    assert stats_excl["candidate_mol_parent_pairs"] == 0


# ---------------------------------------------------------------------------
# 4. Zero-harm admission policy tests (kmax <= 2, place >= 3, zero parent prior)
# ---------------------------------------------------------------------------

def test_admission_policy_validation_bounds():
    with pytest.raises(ValueError, match="kmax"):
        AdmissionPolicy(kmax=3).validate()
    with pytest.raises(ValueError, match="min_place"):
        AdmissionPolicy(min_place=2).validate()
    AdmissionPolicy(kmax=2, min_place=3).validate()


def test_admission_protects_rank1_rank2_and_library_hits():
    known_keys = [f"KNOWN{i:09d}" for i in range(10)]
    known_sp = np.array([10.0, 9.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.5, 0.2, 0.1])
    known_lib = np.array([True, True, True, False, False, False, False, False, False, False])

    # Even with astronomically high sp_v and modcos=1.0, virtuals CANNOT displace Rank 1, 2, or lib hit at Rank 3
    virtuals = [
        {"key": "VIRT0000000001", "parent_modcos": 1.0, "parent_n_matched": 50, "sp_v": 999.0},
        {"key": "VIRT0000000002", "parent_modcos": 0.99, "parent_n_matched": 40, "sp_v": 998.0},
        {"key": "VIRT0000000003", "parent_modcos": 0.98, "parent_n_matched": 30, "sp_v": 997.0},
    ]
    policy = AdmissionPolicy(kmax=2, min_place=3, min_admit_modcos=0.60, protect_library_hits=True)
    merged = admit_virtual_candidates(known_keys, known_sp, known_lib, virtuals, policy, top_k=10)

    assert len(merged) == 10
    assert merged[0]["key"] == "KNOWN000000000" and not merged[0]["is_generated"]
    assert merged[1]["key"] == "KNOWN000000001" and not merged[1]["is_generated"]
    assert merged[2]["key"] == "KNOWN000000002" and not merged[2]["is_generated"]  # library hit protected
    assert merged[3]["key"] == "VIRT0000000001" and merged[3]["is_generated"]
    assert merged[4]["key"] == "VIRT0000000002" and merged[4]["is_generated"]
    # Hard kmax=2 cap enforced: VIRT3 excluded
    assert sum(1 for x in merged if x["is_generated"]) == 2
    assert "VIRT0000000003" not in {x["key"] for x in merged}


def test_admission_modcos_orders_virtual_tier_only_not_against_known():
    known_keys = [f"KNOWN{i:09d}" for i in range(6)]
    known_sp = np.array([10.0, 9.0, 8.5, 8.0, 5.0, 4.0])
    known_lib = np.zeros(6, dtype=bool)

    # Virtual has modcos=1.0, but pure spectral sp_v=6.0 (weaker than known ranks 3 and 4 at 8.5, 8.0)
    # So it MUST NOT displace known ranks 3 or 4; it enters only at rank 5 (0-based index 4) where sp_v >= 5.0!
    virtuals = [
        {"key": "VIRT_LOW_MOD", "parent_modcos": 0.65, "parent_n_matched": 5, "sp_v": 6.0},
        {"key": "VIRT_HI_MOD", "parent_modcos": 0.95, "parent_n_matched": 5, "sp_v": 6.0},
    ]
    policy = AdmissionPolicy(kmax=1, min_place=3, min_admit_modcos=0.60, min_sp_vs_known_top=-5.0, sp_slot_margin=0.0)
    merged = admit_virtual_candidates(known_keys, known_sp, known_lib, virtuals, policy, top_k=6)

    assert [x["key"] for x in merged[:4]] == known_keys[:4]
    # Within virtual tier, VIRT_HI_MOD beats VIRT_LOW_MOD and enters at rank 5
    assert merged[4]["key"] == "VIRT_HI_MOD" and merged[4]["is_generated"]
    assert sum(1 for x in merged if x["is_generated"]) == 1


def test_condition_a_vs_b_index_deduplication():
    import pyarrow as pa
    from pipeline.formula_to_isomer.virtual_np_grounded import generate_grounded_virtual_candidates

    p_smi = "Oc1ccccc1"
    ans_smi = "COc1ccccc1"
    ans_key = structures.competition_key(ans_smi)
    q_nf = structures.neutral_form(ans_smi)
    assert ans_key is not None and q_nf is not None
    q_fkey = int(q_nf.formula_key)
    delta_ch2 = REACTIONS_BY_NAME["o_methylation"].delta

    class MockIndex:
        table = pa.table({"key": pa.array([ans_key], pa.string())})

        def span(self, fk):
            return (0, 1) if int(fk) == q_fkey else (0, 0)

    parents = {
        "m1": [{
            "target_fkey": q_fkey,
            "delta": delta_ch2,
            "delta_mass": 14.01565,
            "parent_key": structures.competition_key(p_smi),
            "parent_smiles": p_smi,
            "parent_is_np": True,
            "modcos": 0.90,
            "n_matched": 5,
        }]
    }
    # Condition A (deleted_keys_by_mol=None): ans_key is in Index -> excluded as already known
    vA, _ = generate_grounded_virtual_candidates(parents, MockIndex(), deleted_keys_by_mol=None, processes=1)
    assert ans_key not in {r["key"] for r in vA["m1"]}

    # Condition B (deleted_keys_by_mol={"m1": {ans_key}}): ans_key is exempted from Index exclusion -> recovered!
    vB, _ = generate_grounded_virtual_candidates(parents, MockIndex(), deleted_keys_by_mol={"m1": {ans_key}}, processes=1)
    assert ans_key in {r["key"] for r in vB["m1"]}


def test_default_admission_policy_obeys_track2_rules():
    p = AdmissionPolicy()
    p.validate()
    assert p.kmax <= 2
    assert p.min_place >= 3
    assert p.protect_library_hits is True

