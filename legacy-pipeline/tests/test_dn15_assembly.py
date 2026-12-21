"""Synthetic mechanism, visibility and candidate-contract tests; no DEV truth."""
import inspect
import json

import pytest
from rdkit import Chem
from rdkit.Chem import Descriptors

from predict.class3.generate import Relative
from rankers.dn15_assembly import chemistry as C

EXAMPLES = [
    ('single_cut', 'CCNC(=O)c1ccccc1', ['CNC(=O)c1ccccc1', 'CCNCCC']),
    ('brics_linker', 'CCCOc1ccc(OCCC)cc1', ['CCCOCCOCCC', 'COc1ccc(OC)cc1']),
    ('scaffold_graft', 'CCCc1cccs1', ['CCCc1ccccc1', 'Cc1cccs1']),
]


@pytest.mark.parametrize('arm,target,parents', EXAMPLES)
def test_actual_two_parent_assembly(arm, target, parents):
    mass = Descriptors.ExactMolWt(Chem.MolFromSmiles(target))
    rels = [Relative(f'parent{i}', s, i + 1) for i, s in enumerate(parents)]
    products, stats = C.assembly(mass, rels, arm)
    canonical = Chem.MolToSmiles(Chem.MolFromSmiles(target))
    assert canonical in [p['smiles'] for p in products]
    assert canonical not in [Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in parents]
    assert stats['attempts'] > 0
    for record in products:
        m = Chem.MolFromSmiles(record['smiles'])
        assert m is not None and '.' not in record['smiles']
        assert all(a.GetAtomicNum() for a in m.GetAtoms())
        assert abs(Descriptors.ExactMolWt(m) - mass) <= mass * 5e-6
        assert all(p['recipient'] != p['donor'] for p in record['sources'])
        assert all({p['recipient'], p['donor']} <= {'parent0', 'parent1'} for p in record['sources'])
    # Removing a hidden donor removes its fragments; no persistent/global vocabulary.
    assert C.assembly(mass, rels[:1], arm)[0] == []
    assert products == C.assembly(mass, rels, arm)[0]
    assert products == C.assembly(mass, rels[::-1], arm)[0]


def test_single_cut_conserves_mass_and_reconnects():
    rel = Relative('x', 'CCN(CC)C(=O)c1ccccc1', 1)
    plans, _ = C.plans_for(rel, 'single_cut')
    expected = Chem.MolToSmiles(Chem.MolFromSmiles(rel.smiles))
    for p in plans:
        joined = C.join(p.core, p.sides, (0,))
        assert Chem.MolToSmiles(joined) == expected
        assert abs(p.core.mass + p.side_mass - Descriptors.ExactMolWt(joined)) < 1e-8


def test_brics_two_anchor_reconstruction_and_typed_exits():
    rel = Relative('x', 'CCCOc1ccc(OCCC)cc1', 1)
    plans, _ = C.plans_for(rel, 'brics_linker')
    assert plans
    for p in plans:
        assert len(p.core.ports) == 2 and len(p.sides) == 2
        assert Chem.MolToSmiles(C.join(p.core, p.sides, (0, 1))) == rel.smiles
        assert all(frozenset((s.ports[0][3], p.core.ports[i][3])) in C.COMPATIBLE for i, s in enumerate(p.sides))


def test_scaffold_geometry_and_core_topology_change():
    rels = [Relative('a', 'CCc1cc(CCC)ccc1', 1), Relative('b', 'Cc1cc(C)cs1', 2)]
    target = 'CCc1cc(CCC)cs1'
    products, _ = C.assembly(Descriptors.ExactMolWt(Chem.MolFromSmiles(target)), rels, 'scaffold_graft')
    assert Chem.MolToSmiles(Chem.MolFromSmiles(target)) in [p['smiles'] for p in products]
    for p in products:
        assert any(Chem.MolFromSmiles(s['core']).GetRingInfo().NumRings() for s in p['sources'])


def test_generator_interface_has_no_truth_or_ids():
    assert tuple(inspect.signature(C.assembly).parameters) == ('mass', 'relatives', 'arm')
    source = inspect.getsource(C)
    assert 'read_parquet' not in source and 'read_csv' not in source and 'read_text' not in source


def test_bad_inputs_and_mass_mismatch():
    for arm in C.ARMS:
        assert C.assembly(100., [Relative('x', 'bad molecule', 1)], arm)[0] == []
        assert C.assembly(10000., [Relative('a', 'CCOCC', 1), Relative('b', 'CCCOCCC', 2)], arm)[0] == []
        assert C.plans_for(Relative('x', '[13CH3]O', 1), arm)[0] == []


def test_worker_whitelist_ignores_all_answer_fields():
    import pandas as pd
    from rankers.dn15_assembly.run import reference_tasks
    base = {'molecule_id': 'x', 'condition': 'exact', 'mass': 111., 'keys': ['a', 'b'],
            'answer': 'hidden', 'formula': 'C100', 'fingerprint': 'hidden', 'group': 'would-be 3'}
    deep = {'class3': {'x': {'a': (1., 1., 1., 1.), 'b': (.5, .4, .3, .2), 'hidden': (1., 1., 1., 0.)}}}
    smiles = {'a': 'CCO', 'b': 'CCC', 'hidden': 'N#N'}
    before = list(reference_tasks(pd.DataFrame([base]), deep, smiles, 'single_cut'))
    base.update(answer='different', formula='N100', fingerprint='changed', group='would-be A')
    after = list(reference_tasks(pd.DataFrame([base]), deep, smiles, 'single_cut'))
    assert before == after
    assert [r.key for r in before[0][2]] == ['a', 'b']


def test_undefined_assembly_features_cannot_be_fabricated():
    import numpy as np
    from predict.class3.channel import FEATURES, COL
    from rankers.dn15_assembly.score import mask_undefined, UNDEFINED
    x = np.ones((3, len(FEATURES)))
    out = mask_undefined(x, np.array([False, True, True]))
    assert np.array_equal(out[0], x[0])
    for name in UNDEFINED:
        assert np.isnan(out[1:, COL[name]]).all()
    for name in set(FEATURES) - set(UNDEFINED):
        assert np.array_equal(out[:, COL[name]], x[:, COL[name]])


def test_missing_smiles_does_not_corrupt_provenance_rank_audit():
    from rankers.dn15_assembly.audit import allowed_donors
    assert allowed_donors(['a', 'missing', 'b', 'c'], {'a', 'b', 'c'}, 2) == {'a': 1, 'b': 3}


def test_dev_query_cache_excludes_other_ids_without_loading_spectra():
    from rankers.dn15_assembly.score import dev_query_offsets
    offsets, total = dev_query_offsets(['a', 'excluded', 'a', 'b', 'excluded'], {'a', 'b'})
    assert offsets == {'a': (0, 2), 'b': (2, 3)}
    assert total == 5


def test_recovery_rejects_changed_bytes_and_preserves_original_pin(tmp_path):
    import hashlib
    import pytest
    from rankers.dn15_assembly.recovery import ORIGINAL, resolved, verified
    path = ORIGINAL / 'build/example.bin'
    target = tmp_path / 'build/example.bin'
    target.parent.mkdir()
    target.write_bytes(b'original')
    expected = hashlib.sha256(b'original').hexdigest()
    assert verified(path, expected, tmp_path)['sha256'] == expected
    assert resolved(path, tmp_path) == target
    assert resolved(tmp_path / 'unrelated', tmp_path) == tmp_path / 'unrelated'
    target.write_bytes(b'changed')
    with pytest.raises(AssertionError, match='original input hash mismatch'):
        verified(path, expected, tmp_path)


def test_completed_control_parity_does_not_read_unused_probability_archive(tmp_path, monkeypatch):
    from rankers.dn15_assembly import score
    (tmp_path / 'control_probability_parity.json').write_text('{}')
    monkeypatch.setattr(score, 'RESULTS', tmp_path)
    def unexpected(*args, **kwargs):
        raise AssertionError('completed control parity must not re-read unused jobs')
    monkeypatch.setattr(score.pd, 'read_parquet', unexpected)
    assert score.control_jobs() == set()
