"""Numerical parity against the authoritative legacy fit, including augmentation."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from labtools.artifacts import file_hash
from labtools.stages import stack_fit
from predict.rerank import TreeModel


def fixture(tmp, retier):
    rng = np.random.default_rng(42)
    rows = []
    for c in ['class1', 'class1_k1', 'class1_k3', 'class1_k10', 'class2']:
        for m in range(15):
            for pos in range(1, 5):
                rows.append(dict(condition=c, molecule_id=f't{m:02}', candidate_key=f'k{pos}', position=pos,
                                 is_answer=pos == m % 4 + 1, x=rng.normal(), fitted=rng.normal()))
    plain = pd.DataFrame(rows)
    regrouped = plain[plain.condition == 'class2'].copy()
    regrouped['x'] += .7
    plain.to_parquet(tmp / 'candidates.parquet', index=False)
    regrouped.to_parquet(tmp / 'retier_candidates.parquet', index=False)
    population = sorted(set(plain.molecule_id))
    (tmp / 'train_ids.txt').write_text('\n'.join(population))
    (tmp / 'exclude_ids.txt').write_text('held\ndev\n')
    inputs = {k: str(tmp / (k + '.txt')) for k in ('train_ids', 'exclude_ids')}
    inputs['candidates'] = str(tmp / 'candidates.parquet')
    if retier:
        inputs['retier_candidates'] = str(tmp / 'retier_candidates.parquet')
    # Source folds differ from the outer GroupKFold: the adapter must preserve
    # legacy test-only replacement while rejecting any source self-fit.
    for prefix, df in [('', plain), ('retier_', regrouped)]:
        block = df[stack_fit.KEY].copy()
        block['fitted'] = -df.fitted.to_numpy()
        candidate_hash = file_hash(tmp / (prefix + 'candidates.parquet'))
        tab = pa.Table.from_pandas(block, preserve_index=False)
        tab = tab.replace_schema_metadata({b'lab.candidates_sha256': candidate_hash.encode()})
        path = tmp / (prefix + 'oof_features.parquet')
        pq.write_table(tab, path)
        folds = [{'fold': k, 'scoring_molecule_ids': population[k::5],
                  'training_molecule_ids': sorted(set(population) - set(population[k::5]))} for k in range(5)]
        provenance = dict(version=1, candidates_sha256=candidate_hash, features_sha256=file_hash(path), folds=folds)
        prov = tmp / (prefix + 'oof_provenance.json')
        prov.write_text(json.dumps(provenance))
        if not prefix or retier:
            inputs[prefix + 'oof_features'], inputs[prefix + 'oof_provenance'] = str(path), str(prov)
    p = dict(features=['x', 'fitted'], fitted_features=['fitted'], max_rounds=8, top=4, threads=1,
             setting={'max_depth': 2, 'min_child_weight': 0}, retier_train=retier, retier_weight_share=.2)
    request = dict(inputs=inputs, parameters=p, outputs={k: str(tmp / name) for k, name in
                   [('model', 'model.json'), ('oof', 'oof.parquet'), ('training', 'training.json')]})
    return request, plain, regrouped


def legacy_tier(frame, population):
    """Construct legacy arrays independently; query order must not use factorize."""
    from benchmark.merge_rerank import CONDITIONS
    ids = np.array(sorted(population))
    mol = np.searchsorted(ids, frame.molecule_id.to_numpy())
    cond = frame.condition.to_numpy()
    group = np.array([CONDITIONS.index(c) for c in cond]) * len(ids) + mol
    matrix = frame[['x', 'fitted']].to_numpy()
    heldout = matrix.copy(); heldout[:, 1] *= -1
    return SimpleNamespace(ids=ids, mol=mol, cond=cond, group=group, y=frame.is_answer.to_numpy(), n=len(frame),
                           matrix=lambda f: matrix, matrix_oof=lambda f: heldout,
                           weights=lambda class2: np.where(cond == 'class2', class2, .25))


@pytest.mark.parametrize('retier,plain_validation', [(None, False), ('keep', False), ('resample', False), ('resample', True)])
def test_legacy_adapter_exact_rounds_oof_refit(tmp_path, retier, plain_validation):
    import benchmark.merge_rerank as mr
    from rankers import regroup
    request, frame, retier_frame = fixture(tmp_path, retier)
    request['parameters']['plain_validation'] = plain_validation
    stack_fit.run(request)
    p = request['parameters']; features = p['features']
    plain = legacy_tier(frame, set(frame.molecule_id))
    rt = legacy_tier(retier_frame, set(retier_frame.molecule_id))
    augmented = regroup.Augmented(plain, rt, .2) if retier else plain
    with stack_fit.legacy_settings(8, 1):
        if retier:
            expected_oof, rounds = regroup.cross_validate(augmented, features, p['setting'], 2., 'rank:ndcg',
                                                          augmented.matrix_oof(features), plain_validation=plain_validation)
            expected, n_best, metric = regroup.fit_rows(augmented, features, p['setting'], 2., 'rank:ndcg', plain_validation)
        else:
            expected_oof, rounds = mr.cross_validate(plain, features, p['setting'], 2., 'rank:ndcg', test_matrix=plain.matrix_oof(features))
            expected, n_best, metric = mr.fit(plain.matrix(features), plain.y.astype(int), plain.weights(2.), plain.mol,
                                              plain.group, p['setting'], 'rank:ndcg', features)
    actual = TreeModel.read(request['outputs']['model'])
    record = json.load(open(request['outputs']['training']))
    assert record['rounds'] == n_best
    assert record['inner_metric'] == metric
    assert [f['rounds'] for f in record['folds']] == rounds
    np.testing.assert_array_equal(pd.read_parquet(request['outputs']['oof']).margin, expected_oof)
    np.testing.assert_allclose(actual.raw(augmented.matrix(features)), expected.raw(augmented.matrix(features)), atol=1e-5, rtol=0)
    for fold in record['folds']:
        assert not set(fold['train_ids']) & set(fold['test_ids'])
    assert not set(record['inner_train_ids']) & set(record['inner_validation_ids'])
    if retier:
        oof = pd.read_parquet(request['outputs']['oof'])
        assert oof.groupby('molecule_id').fold.nunique().eq(1).all()
        assert np.all(augmented.weights(2.)[plain.n:] == .5)


def test_training_and_source_fold_leakage_are_rejected(tmp_path):
    request, _, _ = fixture(tmp_path, 'resample')
    (tmp_path / 'exclude_ids.txt').write_text('t00\n')
    with pytest.raises(ValueError, match='selection overlaps'):
        stack_fit.run(request)
    (tmp_path / 'exclude_ids.txt').write_text('held\n')
    prov = json.load(open(request['inputs']['oof_provenance']))
    prov['folds'][0]['training_molecule_ids'].append(prov['folds'][0]['scoring_molecule_ids'][0])
    (tmp_path / 'oof_provenance.json').write_text(json.dumps(prov))
    with pytest.raises(ValueError, match='train on scored'):
        stack_fit.run(request)


def test_oof_bytes_and_candidate_identity_are_bound(tmp_path):
    request, _, _ = fixture(tmp_path, None)
    block = pq.read_table(request['inputs']['oof_features'])
    pq.write_table(block.slice(1), request['inputs']['oof_features'])
    with pytest.raises(ValueError, match='provenance does not bind'):
        stack_fit.run(request)


def test_historical_feature_training_must_exclude_dev_and_final(tmp_path):
    request, _, _ = fixture(tmp_path, None)
    prov = json.load(open(request['inputs']['oof_provenance']))
    prov['folds'][0]['training_molecule_ids'].append('held')
    (tmp_path / 'oof_provenance.json').write_text(json.dumps(prov))
    with pytest.raises(ValueError, match='source fold includes forbidden'):
        stack_fit.run(request)
