"""Validate chemistry examples and answer-free candidate construction."""
import copy
import pytest
from rdkit import Chem
from rankers.class3_novel30.generators import (
    ARMS, RULES, GRAPH_EXAMPLES, exact_mass, products, candidates, augment,
)
from predict.class3.generate import Candidate, Generator, Relative

EXAMPLES = [(arm, a, b) for arm in ARMS for a, b in
            ([(a, b) for _, a, b in RULES[arm]] if arm in RULES else [GRAPH_EXAMPLES[arm]])]


@pytest.mark.parametrize('arm,source,target', EXAMPLES)
def test_expected_structure_and_mass(arm, source, target):
    mass = exact_mass(target)
    ps = products(source, arm, round(mass - exact_mass(source), 6))
    expected = Chem.MolToSmiles(Chem.MolFromSmiles(target))
    assert expected in dict(ps)
    for s, m in ps:
        mol = Chem.MolFromSmiles(s)
        assert len(Chem.GetMolFrags(mol)) == 1
        assert abs(m - mass) < 1e-4
        assert Chem.GetFormalCharge(mol) == Chem.GetFormalCharge(Chem.MolFromSmiles(source))


def test_mass_filter_and_original_relative_ranks():
    rels = [Relative('incompatible', 'CC', 1), Relative('ketone', 'CCC(C)=O', 37)]
    cs, used = candidates('oxime', exact_mass('CCC(C)=NO'), rels, Generator())
    assert used == 1 and cs
    assert all(c.provenance[0][:2] == (37, 'ketone') for c in cs)
    assert not candidates('oxime', 1000.0, rels, Generator())[0]


def test_baseline_budget_and_provenance_are_preserved():
    base = [Candidate(f'base{i}', 100, provenance=[(1, 'r', ('base',), 1)]) for i in range(299)]
    before = copy.deepcopy(base)
    extras = [Candidate('new', 100, provenance=[(20, 'x', ('new',), 1)]),
              Candidate('base0', 100, provenance=[(2, 'x', ('extra',), 1)])]
    out, fresh, added = augment(base, extras)
    assert len(out) == 300 and fresh == added == 1
    assert base == before
    assert next(c for c in out if c.smiles == 'base0') == before[0]
    assert augment(out, [Candidate('newer', 100, provenance=[(1, 'x', ('x',), 1)])])[2] == 0


def test_same_mass_mechanisms_are_not_skipped():
    source, target = 'CC(=O)NCC', 'CNC(=O)CC'
    cs, _ = candidates('amide_reversal', exact_mass(target), [Relative('r', source, 12)], Generator())
    assert Chem.MolToSmiles(Chem.MolFromSmiles(target)) in {c.smiles for c in cs}
