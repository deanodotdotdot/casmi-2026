"""Chemical and evaluation invariants for the experimental generator screen."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from rdkit import Chem
from rdkit.Chem import Descriptors

from benchmark.scorer import key_and_composition
from predict.class3.generate import Generator, Relative
from rankers.class3_round10.generators import graph_products, graph_candidates, extended_table, ExtendedGenerator, feasible_relatives
from rankers.class3_round10.run import heavy_graph


def mass(s):
    return Descriptors.ExactMolWt(Chem.MolFromSmiles(s))


@pytest.mark.parametrize("mode,source,target", [
    ("positional_isomers", "CCCO", "CC(O)C"),
    ("backbone_homologation", "C1CCCCC1", "C1CCCCCC1"),
    ("backbone_homologation", "C1CCCCC1", "C1CCCC1"),
    ("heteroatom_exchange", "c1ccccc1", "c1ccncc1"),
    ("heteroatom_exchange", "CCO", "CCN"),
    ("ring_topology", "CCCCCC", "C1CCCCC1"),
    ("ring_topology", "C1CCCCC1", "CCCCCC"),
])
def test_graph_edit_can_recover_expected_structure(mode, source, target):
    canon = Chem.MolToSmiles(Chem.MolFromSmiles(target))
    products = graph_products(source, mode)
    assert canon in {s for s, _, _ in products}
    out = graph_candidates(mass(target), [Relative("ref", source, 1)], mode, Generator())
    assert canon in {c.smiles for c in out}
    for c in out:
        assert abs(mass(c.smiles) - mass(target)) <= mass(target) * 5e-6
        assert Chem.GetFormalCharge(Chem.MolFromSmiles(c.smiles)) == 0
        assert "." not in c.smiles


def test_mass_feasibility_reaches_beyond_unusable_prefix():
    gen = Generator()
    refs = [Relative("bad", "[Na+]", 1), Relative("good", "c1ccccc1", 2)]
    assert [r.key for r in feasible_relatives(gen, mass("Cc1ccccc1"), refs, 1)] == ["good"]


@pytest.mark.parametrize("arm", ["conjugate_core", "conjugate_exchange", "triple_core"])
def test_combo_extensions_preserve_base_and_mass_order(arm):
    base = Generator().table
    t = extended_table(arm)
    assert set(base.combos).issubset(set(t.combos))
    assert len(t.combos) > len(base.combos)
    assert all(a <= b for a, b in zip(t.combo_mass, t.combo_mass[1:]))
    assert min(abs(t.combo_mass)) >= .5


def test_triple_edit_reaches_three_hydroxylations():
    gen = ExtendedGenerator(extended_table("triple_core"))
    target = "Oc1cc(O)cc(O)c1"
    got = gen.candidates(mass(target), [Relative("benzene", "c1ccccc1", 1)])
    assert Chem.MolToSmiles(Chem.MolFromSmiles(target)) in {c.smiles for c in got}


def test_heavy_graph_prefilter_keeps_tautomers_and_exact_judge_acceptance():
    keto, enol = "CC(=O)CC", "C=C(O)CC"
    assert key_and_composition(keto) == key_and_composition(enol)
    assert heavy_graph(keto) == heavy_graph(enol)
    assert heavy_graph("CCCO") != heavy_graph("CC(O)C")


def test_positional_edit_reaches_same_mass_gap_in_original_generator():
    refs = [Relative("ref", "CCCO", 1)]
    gen = Generator()
    assert gen.candidates(mass("CC(O)C"), refs) == []
    assert graph_candidates(mass("CC(O)C"), refs, "positional_isomers", gen)
