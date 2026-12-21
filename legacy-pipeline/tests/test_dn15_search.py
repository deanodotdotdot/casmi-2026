"""Meaningful contract/mechanism checks; no benchmark answer reads."""
import inspect
import numpy as np
import pandas as pd
import pytest
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

from rankers.dn15_search.search import (ARMS, Reference, run_search, posterior,
                                      state, crossover, rng_for, disagreement)
from rankers.dn15_search.run import assert_safe, choose_seeds
from rankers.dn15_search.score import compatible_features, MISSING
from predict.class3.channel import COL
from benchmark.scorer import key_and_composition

SMILES = ('CCOC(=O)c1ccccc1', 'CCC(=O)Oc1ccccc1', 'COC(=O)Cc1ccccc1')
MASS = Descriptors.ExactMolWt(Chem.MolFromSmiles(SMILES[0]))
REFS = [Reference(str(i), s, i + 1, .7, .6) for i, s in enumerate(SMILES)]


def test_positive_rejudging_recomputes_identity_and_mass():
    from rankers.dn15_search.positive_audit import rejudge
    key, composition = key_and_composition('CCO')
    row = {'smiles': 'CCO', 'key': key, 'composition': composition}
    mass = Descriptors.ExactMolWt(Chem.MolFromSmiles('CCO'))
    assert rejudge(row, {(key, composition)}, mass)['mass_error_ppm'] == 0
    with pytest.raises(AssertionError, match='saved identity'):
        rejudge({**row, 'smiles': 'CCC'}, {(key, composition)}, mass)
    with pytest.raises(AssertionError, match='mass error'):
        rejudge(row, {(key, composition)}, mass + 1)


@pytest.mark.parametrize('arm', ARMS)
def test_global_search_is_deterministic_mass_constrained_and_multistep(arm):
    RDLogger.DisableLog('rdApp.*')
    first, stats = run_search(arm, 'fixture', MASS, REFS, SMILES, proposals=1024)
    run_search(arm, 'another-query', MASS, REFS, SMILES, proposals=128)
    second, repeat = run_search(arm, 'fixture', MASS, REFS, SMILES, proposals=1024)
    assert first == second and stats == repeat
    assert stats['attempts'] == 1024
    assert stats['max_depth'] > 1 and len(first) > 20
    assert len({r['smiles'] for r in first}) == len(first)
    assert first == sorted(first, key=lambda r: (-r['objective'], r['smiles']))
    formula = rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(SMILES[0]))
    for r in first:
        m = Chem.MolFromSmiles(r['smiles'])
        assert len(Chem.GetMolFrags(m)) == 1
        assert rdMolDescriptors.CalcMolFormula(m) == formula
        assert abs(Descriptors.ExactMolWt(m) - MASS) <= MASS * 5e-6
    if arm == 'population_crossover':
        assert stats['crossover_valid'] > 0
    if arm == 'disagreement_particles':
        assert stats['resamples'] == 8 and stats['restarts'] == 64
    if arm == 'posterior_annealing':
        assert stats['targets'] == 8
        assert stats['target_min_bits'] < stats['target_max_bits']


def test_no_oracle_arguments_and_no_filesystem_in_search():
    import rankers.dn15_search.search as module
    assert set(inspect.signature(run_search).parameters) == {'arm', 'query_id', 'mass', 'refs', 'seed_smiles', 'proposals'}
    text = inspect.getsource(module)
    assert 'read_parquet' not in text and 'open(' not in text and 'benchmark' not in text
    safe = {'molecule_id': 'opaque', 'condition': 'exact', 'mass': MASS, 'refs': []}
    assert_safe(safe)
    for field in ('answer', 'formula', 'group', 'fp', 'scaffold', 'true_smiles'):
        with pytest.raises(AssertionError):
            assert_safe({**safe, field: 'forbidden'})
    assert run_search(ARMS[0], 'fixture', MASS, [], [SMILES[0]], proposals=128)[1]['seeds'] == 1
    assert run_search(ARMS[0], 'fixture', MASS, REFS, [], proposals=128)[0] == []


def test_posterior_and_disagreement_respond_to_visible_references():
    p, _ = posterior(REFS)
    q, _ = posterior([Reference('other', 'CCCCCC', 1, .9, .9)])
    assert not np.allclose(p, q)
    st = state(Chem.MolFromSmiles(SMILES[0]), MASS)
    assert not np.allclose(disagreement(st, p), disagreement(st, q))
    assert np.isclose(disagreement(st, p).sum(), 1)


def test_crossover_is_actual_two_parent_recombination():
    parents = ('CCCCOC(=O)CCC', 'CC(C)COC(=O)C(C)C')
    mass = Descriptors.ExactMolWt(Chem.MolFromSmiles(parents[0]))
    a, b = [state(Chem.MolFromSmiles(s), mass) for s in parents]
    rng, cache = rng_for('cross', 'test'), {}
    products = [crossover(a, b, mass, rng, cache) for _ in range(200)]
    products = [p for p in products if p]
    assert products
    assert all(p.smiles not in (a.smiles, b.smiles) and p.formula == a.formula for p in products)


def test_visible_mass_seed_works_without_control_and_is_not_truth_selected():
    refs = [{'key': str(i), 'smiles': s, 'rank': i + 1, 'sim': .5, 'cos': .5, 'values': [.5]*4}
            for i, s in enumerate(SMILES)]
    job = {'molecule_id': 'x', 'condition': 'exact', 'mass': MASS, 'refs': refs}
    assert choose_seeds(job, []) == list(SMILES)
    assert choose_seeds({**job, 'mass': MASS + 10}, []) == []
    blank = {'key': 'unavailable', 'smiles': None, 'rank': 1, 'sim': .9, 'cos': .9, 'values': [.9]*4}
    assert choose_seeds({**job, 'refs': [blank, *refs]}, []) == list(SMILES)
    p, _ = posterior([Reference('unavailable', None, 1, .9, .9), *REFS])
    np.testing.assert_allclose(p, posterior(REFS)[0])


def test_metric_identity_uses_tautomers_and_composition_not_smiles():
    assert key_and_composition('CC=O') == key_and_composition('C=CO')
    assert key_and_composition('CC=O') != key_and_composition('CCO')


def test_saved_identity_judging_requires_key_and_composition():
    from rankers.dn15_search.evaluate import saved_reach
    key, composition = key_and_composition('CC=O')
    accepted = {(key, composition)}
    assert saved_reach([dict(zip(('key', 'composition'), key_and_composition('C=CO')))], accepted)
    assert not saved_reach([{'key': key, 'composition': 'C999'}], accepted)
    assert not saved_reach([{'key': None, 'composition': composition}], accepted)


def test_cached_candidate_keys_preserve_selection():
    from predict.class3.generate import Candidate, inchikey14
    from predict.class3.channel import select
    smiles = ['CC=O', 'C=CO', 'CCO', 'CCC']
    plain = [(Candidate(s, Descriptors.ExactMolWt(Chem.MolFromSmiles(s))), .5) for s in smiles]
    cached = [(Candidate(s, c.mass, key=key_and_composition(s)[0], inchikey14=inchikey14(s)), p)
              for s, (c, p) in zip(smiles, plain)]
    assert [c.smiles for c in select(plain, .02, 3, {})] == [c.smiles for c in select(cached, .02, 3, {})]


def test_condition_reuse_requires_identical_full_generator_inputs_and_baseline():
    from rankers.dn15_search.execute_cached import equivalent
    a = {'molecule_id': 'x', 'mass': MASS, 'condition': 'exact', 'refs': []}
    b = {**a, 'condition': 'r0.7'}
    assert equivalent(a, b, ['same'], ['same'])
    assert not equivalent(a, {**b, 'molecule_id': 'y'}, [], [])
    assert not equivalent(a, {**b, 'mass': MASS + .001}, [], [])
    assert not equivalent(a, b, ['same'], ['different'])
    with pytest.raises(AssertionError):
        equivalent(a, {**b, 'answer': 'forbidden'}, [], [])
    r = {'key': 'k', 'smiles': None, 'rank': 1, 'sim': 0., 'cos': 0., 'values': [0., 0., 0., 0.]}
    assert not equivalent({**a, 'refs': [r]}, {**b, 'refs': [{**r, 'cos': -0.}]}, [], [])


def test_compatible_features_leave_unknown_semantics_missing(monkeypatch):
    from predict.scorers import frag2
    def forbidden_loss_read(*args, **kwargs):
        raise AssertionError('unused learned loss artifact must not be read')
    monkeypatch.setattr(frag2, '_loss_llr', forbidden_loss_read)
    refs = [{'smiles': s, 'values': [.7, .6, .5, 0.]} for s in SMILES]
    rows = pd.DataFrame([{'adduct': '[M+H]+', 'precursor_mz': MASS + 1.007276,
                          'ms2_mzs': np.array([77.04, 105.03]),
                          'ms2_normalized_intensities': np.array([.6, 1.])}])
    X = compatible_features(list(SMILES), refs, rows)
    assert np.isnan(X[:, [COL[c] for c in MISSING]]).all()
    assert np.isfinite(X[:, [COL['ap'], COL['tan_max'], COL['n_cand']]]).all()
    Y = compatible_features(list(reversed(SMILES)), refs, rows)
    np.testing.assert_allclose(X, Y[::-1], equal_nan=True, atol=1e-12)


def test_recovery_keeps_original_hashes_and_does_not_mask_corruption(tmp_path):
    from hashlib import sha256
    from rankers.dn15_search.recover import checked, resolve
    original, mirror = tmp_path / 'vanished', tmp_path / 'mirror'
    mirror.mkdir()
    (mirror / 'input').write_bytes(b'pinned')
    expected = sha256(b'pinned').hexdigest()
    r = checked(original / 'input', expected, original, mirror)
    assert r['resolved'] == str(mirror / 'input')
    assert r['sha256'] == expected
    with pytest.raises(ValueError, match='hash mismatch'):
        checked(original / 'input', sha256(b'other').hexdigest(), original, mirror)
    with pytest.raises(FileNotFoundError):
        checked(original / 'missing', expected, original, mirror)
    original.mkdir()
    (original / 'input').write_bytes(b'corrupted original')
    assert resolve(original / 'input', original, mirror) == original / 'input'
    with pytest.raises(ValueError, match='hash mismatch'):
        checked(original / 'input', expected, original, mirror)


def test_raw_row_counts_are_distinct_from_uncapped_and_capped_unions():
    from rankers.dn15_search.report import count_fields
    # Two baseline rows; five proposals include one invalid, one baseline
    # overlap and one repeated new identity. Only one new identity survives cap.
    t = pd.DataFrame([{'base_valid_count': 2, 'raw_count': 5, 'invalid_key': 1,
                       'raw_valid_candidates': 6, 'raw_unique_metric_new': 2,
                       'n_valid_candidates': 3}])
    r = count_fields(t).iloc[0]
    assert r.raw_valid_proposal_rows == 4
    assert r.raw_valid_rows_with_baseline_before_dedup == 6
    assert r.raw_retained_union_rows == 4
    assert r.n_valid_candidates == 3
    assert 'raw_retained_union_rows' not in t


def test_immutable_source_lookup_requires_an_actual_git_hash_match():
    from rankers.dn15_search.provenance import PACKAGE, digest, git, immutable_snapshot
    path = PACKAGE / 'score.py'
    committed = git('show', f'HEAD:{path}')
    record = immutable_snapshot(path, digest(committed))
    assert digest(git('show', f"{record['commit']}:{path}")) == record['sha256']
    with pytest.raises(ValueError, match='No immutable ancestor snapshot'):
        immutable_snapshot(path, '0' * 64)
