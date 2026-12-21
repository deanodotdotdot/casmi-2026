"""Tiny complete evaluations, no production data or held-out score reads."""
import json
import subprocess
import sys

import pandas as pd
import pytest

from labtools.evaluate import ROOT, evaluate, read_json


def fixture(tmp):
    suite = read_json(ROOT / 'suites/dev-v2.json')
    suite.update(frozen='frozen.json', exclude='exclude.txt', metadata='answers.parquet',
                 would_be='wb.parquet', metric_keys='keys.parquet', training_exclusions=['train.txt'])
    suite['slices'] = ['slice', 'refs', 'would_be']
    suite['tables'] = {v: v + '.parquet' for v in ('ordinary', 'kept', 'resampled')}
    (tmp / 'frozen.json').write_text(json.dumps({'molecules': {m: {} for m in ['a', 'b', 'missing', 'held']}}))
    (tmp / 'exclude.txt').write_text('held\n')
    (tmp / 'train.txt').write_text('excluded-key\n')
    pd.DataFrame({'molecule_id': ['a', 'b', 'missing', 'held'], 'refs': ['1']*4, 'slice': ['np']*4,
                  'np_score': [1.]*4}).to_parquet(tmp / 'answers.parquet')
    pd.DataFrame({'molecule_id': ['a', 'b', 'missing', 'held'], 'would_be': ['A', 'B', 'B', 'A']}).to_parquet(tmp / 'wb.parquet')
    pd.DataFrame({'candidate_key': ['right', 'wrong'], 'metric_key': ['right', 'wrong']}).to_parquet(tmp / 'keys.parquet')
    rows = []
    for cond in ['class1', 'class2']:
        for m in ['a', 'b', 'held']:
            for position, key in enumerate(['wrong', 'right'], 1):
                rows.append(dict(condition=cond, molecule_id=m, candidate_key=key, position=position,
                                 is_answer=key == 'right', candidate=float(key == 'right'), baseline=float(key == 'wrong')))
    for v in suite['tables']:
        pd.DataFrame(rows).to_parquet(tmp / suite['tables'][v])
    candidate = dict(version=1, name='candidate', column='candidate', training_exclusions=['train.txt'])
    baseline = dict(version=1, name='baseline', column='baseline', training_exclusions=['train.txt'])
    return suite, candidate, baseline


def test_complete_cli_and_report(tmp_path):
    suite, candidate, baseline = fixture(tmp_path)
    for name, doc in [('suite', suite), ('candidate', candidate), ('baseline', baseline)]:
        (tmp_path / (name + '.json')).write_text(json.dumps(doc))
    result = subprocess.run([sys.executable, str(ROOT / 'lab'), 'evaluate', '--suite-file', str(tmp_path / 'suite.json'),
                             '--experiment', str(tmp_path / 'candidate.json'), '--baseline', str(tmp_path / 'baseline.json'),
                             '--input-root', str(tmp_path), '--output', str(tmp_path / 'out')], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    doc = read_json(tmp_path / 'out/result.json')
    assert doc['readings']['class2_B']['candidate_mrr'] == .5
    assert doc['readings']['class2_B']['retrieval_recall'] == .5
    assert doc['readings']['class2_B']['paired']['difference'] == .25
    assert all(r['molecule_id'] != 'held' for rows in doc['per_molecule'].values() for r in rows)
    assert 'regrouped_resampled' in (tmp_path / 'out/report.md').read_text()
    assert doc['evaluation_status'] == 'completed'


def test_completed_is_not_promotion(tmp_path):
    s, c, b = fixture(tmp_path)
    c['column'] = 'baseline'
    d = evaluate(c, b, s, tmp_path / 'out', tmp_path)
    assert d['evaluation_status'] == 'completed'
    assert d['promotion']['status'] == 'failed'


def test_reject_policy_in_candidate_and_stale_exclusions(tmp_path):
    s, c, b = fixture(tmp_path)
    c['promotion'] = {}
    with pytest.raises(ValueError, match='unknown'):
        evaluate(c, b, s, tmp_path / 'out', tmp_path)
    del c['promotion']
    (tmp_path / 'bad.txt').write_text('other')
    c['training_exclusions'] = ['bad.txt']
    with pytest.raises(ValueError, match='training exclusions'):
        evaluate(c, b, s, tmp_path / 'out', tmp_path)


def test_both_regrouped_required(tmp_path):
    s, c, b = fixture(tmp_path)
    (tmp_path / 'resampled.parquet').unlink()
    with pytest.raises(FileNotFoundError):
        evaluate(c, b, s, tmp_path / 'out', tmp_path)
    assert not (tmp_path / 'out').exists()


def test_shipped_tree_model_uses_serving_order(tmp_path):
    import numpy as np
    from predict.rerank import FEATURES, TreeModel
    from rankers.report import order_rank
    from labtools.evaluate import Inputs, score_frame
    model_path = ROOT / 'predict/rerank_model.json'
    frame = pd.DataFrame({f: [0., 1., .5] for f in FEATURES})
    frame['molecule_id'] = ['a'] * 3
    frame['candidate_key'] = ['x', 'y', 'z']
    frame['_metric_key'] = ['same', 'same', 'other']
    frame['position'] = [1, 2, 3]
    frame['condition'] = 'class2'
    frame['mol'] = 0
    model = TreeModel.read(model_path)
    margins = model.raw(frame[list(model.features)].to_numpy(float)).astype(float)
    from benchmark.merge_rerank import order_key
    from types import SimpleNamespace
    t = SimpleNamespace(position=frame.position.to_numpy(), group=frame.mol.to_numpy(), metric_key=frame._metric_key.to_numpy())
    frame['expected'] = order_key(t, margins, 'A')
    actual = score_frame(frame.drop(columns='expected'), {'model': str(model_path)}, 'ordinary', Inputs(tmp_path))
    valid = ~np.isneginf(frame['expected'])
    np.testing.assert_array_equal(actual[valid], order_rank(frame.loc[valid], 'expected'))
    assert (actual[~valid] > 25).all()


def test_column_deduplicates_and_drops_invalid_keys(tmp_path):
    from labtools.evaluate import Inputs, score_frame
    from rankers.report import per_molecule
    frame = pd.DataFrame({'condition': ['class2'] * 4, 'molecule_id': ['a'] * 4,
                          'candidate_key': ['invalid', 'x', 'alias', 'y'],
                          '_metric_key': [None, 'same', 'same', 'different'],
                          'position': [1, 2, 3, 4], 'value': [4., 3., 2., 1.],
                          'is_answer': [True, False, True, False]})
    ranks = score_frame(frame, {'column': 'value'}, 'ordinary', Inputs(tmp_path))
    assert ranks[1] == 1 and ranks[3] == 2 and (ranks[[0, 2]] > 25).all()
    assert per_molecule(frame, {'candidate': ranks}, ['a']).loc['a', 'candidate_rr'] == 0


def test_missing_score_rows_error_but_present_nan_is_valid(tmp_path):
    from labtools.evaluate import join_features
    frame = pd.DataFrame({'condition': ['class2'] * 2, 'molecule_id': ['a'] * 2, 'candidate_key': ['x', 'y']})
    scores = frame.assign(extra=[float('nan'), 1.])
    scores.to_parquet(tmp_path / 'scores.parquet')
    assert pd.isna(join_features(frame, tmp_path / 'scores.parquet').loc[0, 'extra'])
    scores.iloc[:1].to_parquet(tmp_path / 'scores.parquet')
    with pytest.raises(ValueError, match='missing candidate rows'):
        join_features(frame, tmp_path / 'scores.parquet')


def test_export_prior_changes_the_order(tmp_path):
    from predict.rerank import MODEL_FORMAT
    from labtools.evaluate import Inputs, score_frame
    model = {'format': MODEL_FORMAT, 'features': ['value'], 'objective': 'rank:ndcg', 'base_margin': 0.,
             'trees': [], 'meta': {'prior': {'kind': 'linear', 'weights': {'value': 1.}}, 'prior_beta': 2.}}
    path = tmp_path / 'model.json'
    path.write_text(json.dumps(model))
    frame = pd.DataFrame({'condition': ['class2'] * 2, 'molecule_id': ['a'] * 2,
                          'candidate_key': ['x', 'y'], '_metric_key': ['x', 'y'],
                          'position': [1, 2], 'value': [0., 1.]})
    assert score_frame(frame, {'model': str(path)}, 'ordinary', Inputs(tmp_path)).tolist() == [2, 1]


def test_scope_mismatch_fails_before_reading_data(tmp_path):
    s, c, b = fixture(tmp_path)
    c = read_json(ROOT / 'experiments/champion.json')
    with pytest.raises(ValueError, match='model scope'):
        evaluate(c, b, s, tmp_path / 'out', tmp_path)


def top300_fixture(tmp_path):
    """The fixture at the champion's scope with every scorer's score tables (zeros); returns (suite, champion, s1)."""
    from predict.rerank import FEATURES
    from predict.scorers import load
    s, c, b = fixture(tmp_path)
    scoped = read_json(ROOT / 'suites/dev-v2-top300.json')
    s['scope'] = scoped['scope']
    for name in ('champion', 's1'):
        spec = read_json(ROOT / f'experiments/{name}.json')
        spec['training_exclusions'] = ['train.txt']
        if name == 'champion':
            c = spec
        else:
            b = spec
    clean = tmp_path / 'build/rankers/regroup/dev_glacier_clean.txt'
    clean.parent.mkdir(parents=True)
    clean.write_text('a\nb\nheld\n')
    for variant, filename in s['tables'].items():
        frame = pd.read_parquet(tmp_path / filename)
        for col in FEATURES:
            if col not in frame:
                frame[col] = 0.
        frame.to_parquet(tmp_path / filename)
        suffix = {'ordinary': 't1', 'kept': 't1_retier', 'resampled': 't1_retier_resample'}[variant]
        for scorer in ('frag2', 'glacier', 'analogue', 'poolstruct'):
            scores = frame[['condition', 'molecule_id', 'candidate_key']].copy()
            for col in load(scorer).columns:
                scores[col] = 0.
            path = tmp_path / f'build/rankers/{scorer}/scores_{suffix}_top300.parquet'
            path.parent.mkdir(parents=True, exist_ok=True)
            scores.to_parquet(path)
    return s, c, b


def test_current_champion_and_s1_on_synthetic_top300_inputs(tmp_path):
    """Real exported models and actual scorer column schemas; synthetic data only."""
    s, c, b = top300_fixture(tmp_path)
    result = evaluate(c, b, s, tmp_path / 'out', tmp_path)
    assert result['evaluation_status'] == 'completed'
    assert result['selection']['molecule_ids'] == ['a', 'b']
    assert result['readings']['class2_B']['n'] == 1
    assert any('scores_t1_top300' in p for p in result['inputs'])
    assert all('/scores_t1.parquet' not in p for p in result['inputs'])


def test_nonboolean_answer_labels_rejected(tmp_path):
    s, c, b = fixture(tmp_path)
    path = tmp_path / 'ordinary.parquet'
    frame = pd.read_parquet(path)
    frame['is_answer'] = frame['is_answer'].map({True: 'True', False: 'False'})
    frame.to_parquet(path)
    with pytest.raises(ValueError, match='non-null booleans'):
        evaluate(c, b, s, tmp_path / 'out', tmp_path)


def test_exported_stacked_model_joins_its_scorer_tables(tmp_path):
    """A model experiment reads the scorers its export names (meta.scorers) from the suite's score tables, and its
    scope comes from the export (meta.top, meta.table_tag), not from a registered variant."""
    s, c, b = top300_fixture(tmp_path)
    model = {'version': 1, 'name': 'export', 'model': 'predict/rerank_model_combined3_regroup_top300.json',
             'training_exclusions': ['train.txt']}
    result = evaluate(model, b, s, tmp_path / 'out', tmp_path)
    assert result['evaluation_status'] == 'completed'
    for scorer in ('frag2', 'glacier', 'analogue'):
        assert any(f'/{scorer}/scores_t1_retier_resample_top300.parquet' in p for p in result['inputs'])
    from labtools.evaluate import evaluation_inputs  # what the CLI binds into the manifest before preparing
    bound = evaluation_inputs(model, b, s, tmp_path)
    assert any('/glacier/scores_t1_top300.parquet' in p for p in bound)


def test_model_export_scope_reads_table_tag(tmp_path):
    from labtools.evaluate import Inputs, model_details, validate_model_scope
    from predict.rerank import MODEL_FORMAT
    s, _, _ = fixture(tmp_path)
    path = tmp_path / 'tagged.json'
    path.write_text(json.dumps({'format': MODEL_FORMAT, 'features': ['value'], 'objective': 'rank:ndcg', 'base_margin': 0.,
                                'trees': [], 'meta': {'top': 300, 'table_tag': 'b75'}}))
    spec = {'model': str(path)}
    cfg, model = model_details(spec, Inputs(tmp_path))
    s['scope'] = {'top': 300, 'tag': None, 'scorer_extra': {}}
    with pytest.raises(ValueError, match='tag=b75'):
        validate_model_scope(spec, cfg, model, s)
    s['scope'] = {'top': 300, 'tag': 'b75', 'scorer_extra': {'glacier_top_positions': 100}}
    validate_model_scope(spec, cfg, model, s)


def test_metric_keys_layer_several_files(tmp_path):
    s, c, b = fixture(tmp_path)
    keys = pd.read_parquet(tmp_path / 'keys.parquet')
    keys.iloc[:1].to_parquet(tmp_path / 'shared.parquet')
    keys.iloc[1:].to_parquet(tmp_path / 'extra.parquet')
    s['metric_keys'] = ['shared.parquet']
    with pytest.raises(ValueError, match='missing from metric-key mapping'):
        evaluate(c, b, s, tmp_path / 'out', tmp_path)
    s['metric_keys'] = ['shared.parquet', 'extra.parquet']
    assert evaluate(c, b, s, tmp_path / 'out', tmp_path)['evaluation_status'] == 'completed'
    keys.assign(metric_key='other').to_parquet(tmp_path / 'extra.parquet')
    s['metric_keys'] = ['keys.parquet', 'extra.parquet']
    with pytest.raises(ValueError, match='duplicate candidate metric keys'):
        evaluate(c, b, s, tmp_path / 'out2', tmp_path)


def test_dev_v2_metric_keys_cover_its_tables():
    """The shipped suite's layered key files cover all three tables (only where build/ data is present)."""
    from labtools.evaluate import Inputs, metric_keys
    suite = read_json(ROOT / 'suites/dev-v2.json')
    paths = [ROOT / p for p in [*([suite['metric_keys']] if isinstance(suite['metric_keys'], str) else suite['metric_keys']),
                                *suite['tables'].values()]]
    if not all(p.exists() for p in paths):
        pytest.skip('needs the shared build/ tables')
    keys = metric_keys(suite, Inputs(ROOT))
    for table in suite['tables'].values():
        assert pd.read_parquet(ROOT / table, columns=['candidate_key'])['candidate_key'].isin(keys.index).all(), table


def test_no_snapshots_reads_input_root_score_tables(tmp_path, monkeypatch):
    """The CLI passes MASS_SPEC_SNAPSHOTS='[]' when no --snapshot is given: score tables then come from the input root."""
    from labtools.evaluate import Inputs
    table = tmp_path / 'build/rankers/frag2/scores_t1.parquet'
    table.parent.mkdir(parents=True)
    table.write_bytes(b'table')
    for value in ('[]', ''):
        monkeypatch.setenv('MASS_SPEC_SNAPSHOTS', value)
        assert Inputs(tmp_path).path('build/rankers/frag2/scores_t1.parquet') == table.resolve()
    monkeypatch.setenv('MASS_SPEC_SNAPSHOTS', json.dumps([str(tmp_path / 'snapshot')]))
    with pytest.raises(ValueError, match='missing from explicit snapshots'):
        Inputs(tmp_path).path('build/rankers/frag2/scores_t1.parquet')
