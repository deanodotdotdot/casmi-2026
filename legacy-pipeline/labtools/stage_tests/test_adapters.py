"""Real scorer, grouped fitting, serving ordering and evaluator on tiny synthetic data."""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from labtools.artifacts import read_json
from labtools.evaluate import evaluate as legacy_evaluate
from labtools.stages.engine import ROOT, execute, plan
from .test_engine import file_input, edge, output


def fixture(tmp):
    rows = []
    train = [f't{i}' for i in range(10)]
    for condition in ['class1', 'class2']:
        for mid in train + ['a', 'b', 'held']:
            for pos, key in enumerate(['wrong', 'right'], 1):
                rows.append({'condition': condition, 'molecule_id': mid, 'candidate_key': key, 'position': pos,
                             'is_answer': key == 'right', 'baseline': float(key == 'wrong'), 'candidate': float(key == 'right'),
                             'tier_b': 0.})
    frame = pd.DataFrame(rows)
    frame[frame.molecule_id.isin(train)].to_parquet(tmp / 'train.parquet', index=False)
    frame[~frame.molecule_id.isin(train)].to_parquet(tmp / 'dev.parquet', index=False)
    pd.DataFrame({'molecule_id': train + ['a', 'b', 'held'], 'ionization_mode': 'positive'}).to_parquet(tmp / 'queries.parquet')
    pd.DataFrame({'candidate_key': ['wrong', 'right'], 'smiles': ['C', 'CCO']}).to_parquet(tmp / 'structures.parquet')
    pd.DataFrame({'candidate_key': ['wrong', 'right'], 'metric_key': ['wrong', 'right']}).to_parquet(tmp / 'keys.parquet')
    (tmp / 'train_ids.txt').write_text('\n'.join(train))
    (tmp / 'dev_ids.txt').write_text('a\nb\nmissing\n')
    (tmp / 'forbidden_train.txt').write_text('a\nb\nmissing\nheld\n')
    (tmp / 'exclude.txt').write_text('held\n')
    (tmp / 'train_exclusion.txt').write_text('representation-excluded-key\n')
    (tmp / 'frozen.json').write_text(json.dumps({'molecules': ['a', 'b', 'missing', 'held']}))
    pd.DataFrame({'molecule_id': ['a', 'b', 'missing', 'held'], 'refs': ['1'] * 4, 'slice': ['np'] * 4}).to_parquet(tmp / 'metadata.parquet')
    pd.DataFrame({'molecule_id': ['a', 'b', 'missing', 'held'], 'would_be': ['A', 'B', 'B', 'A']}).to_parquet(tmp / 'wb.parquet')
    suite = read_json(ROOT / 'suites/dev-v2.json')
    suite.update(frozen='frozen.json', exclude='exclude.txt', metadata='metadata.parquet', would_be='wb.parquet',
                 metric_keys='keys.parquet', training_exclusions=['train_exclusion.txt'], slices=['refs', 'slice', 'would_be'])
    suite['tables'] = {v: 'dev.parquet' for v in ['ordinary', 'kept', 'resampled']}
    (tmp / 'suite.json').write_text(json.dumps(suite))
    return suite


def pipeline(tmp):
    suite = fixture(tmp)
    stages = {}
    for name, file in [('train_candidates', 'train.parquet'), ('dev_candidates', 'dev.parquet')]:
        stages[name] = {'producer': 'snapshot', 'inputs': {'candidates': file_input(file, 'candidates/v1')},
                        'outputs': {'candidates': output('candidates.parquet', 'candidates/v1')}}
    for name, candidate in [('train_features', 'train_candidates'), ('dev_features', 'dev_candidates')]:
        stages[name] = {'producer': 'score', 'parameters': {'scorer': 'example'},
                        'inputs': {'candidates': edge(candidate, 'candidates', 'candidates/v1'),
                                   'queries': file_input('queries.parquet', 'clean-queries/v1'),
                                   'structures': file_input('structures.parquet', 'structures/v1')},
                        'outputs': {'features': output('features.parquet', 'features/v1')}}
    stages['fit'] = {'producer': 'fit', 'parameters': {'features': ['example_heavy'], 'rounds': 3, 'top': 100,
                                                      'setting': {'max_depth': 2, 'min_child_weight': 0}},
                     'inputs': {'candidates': edge('train_candidates', 'candidates', 'candidates/v1'),
                                'features_example': edge('train_features', 'features', 'features/v1'),
                                'train_ids': file_input('train_ids.txt', 'ids/v1'),
                                'exclude_ids': file_input('forbidden_train.txt', 'ids/v1')},
                     'outputs': {'model': output('model.json', 'tree-model/v1'), 'oof': output('oof.parquet', 'oof/v1')}}
    stages['candidate'] = {'producer': 'predict', 'parameters': {'top': 100},
                            'inputs': {'candidates': edge('dev_candidates', 'candidates', 'candidates/v1'),
                                       'features_example': edge('dev_features', 'features', 'features/v1'),
                                       'model': edge('fit', 'model', 'tree-model/v1'),
                                       'dev_ids': file_input('dev_ids.txt', 'ids/v1'),
                                       'exclude_ids': file_input('exclude.txt', 'ids/v1'),
                                       'metric_keys': file_input('keys.parquet', 'metric-keys/v1')},
                            'outputs': {'predictions': output('predictions.parquet', 'candidate-order/v1')}}
    stages['baseline'] = copy.deepcopy(stages['candidate'])
    stages['baseline']['parameters'] = {'column': 'baseline'}
    del stages['baseline']['inputs']['model']
    del stages['baseline']['inputs']['features_example']
    inputs = {'suite': file_input('suite.json', 'suite/v1'), 'frozen': file_input('frozen.json', 'json/v1'),
              'exclude': file_input('exclude.txt', 'ids/v1'), 'metadata': file_input('metadata.parquet', 'metadata/v1'),
              'would_be': file_input('wb.parquet', 'groups/v1'), 'metric_keys': file_input('keys.parquet', 'metric-keys/v1'),
              'training_exclusion_0': file_input('train_exclusion.txt', 'ids/v1')}
    for v in ['ordinary', 'kept', 'resampled']:
        inputs['candidates_' + v] = edge('dev_candidates', 'candidates', 'candidates/v1')
        inputs['candidate_' + v] = edge('candidate', 'predictions', 'candidate-order/v1')
        inputs['baseline_' + v] = edge('baseline', 'predictions', 'candidate-order/v1')
    stages['evaluate'] = {'producer': 'evaluate', 'inputs': inputs,
                          'outputs': {'evaluation': output('evaluation', 'evaluation/v1')}}
    doc = {'version': 1, 'name': 'synthetic-stage-loop', 'target': 'evaluate', 'stages': stages}
    path = tmp / 'pipeline.json'
    path.write_text(json.dumps(doc))
    return path, doc, suite


def run_pipeline(tmp, path):
    return execute(path, input_root=tmp, store=tmp / 'store', runs_root=tmp / 'runs')


def test_real_stage_loop_matches_existing_evaluator_and_reuses_features(tmp_path):
    path, doc, suite = pipeline(tmp_path)
    run, record = run_pipeline(tmp_path, path)
    artifacts = {s['name']: Path(s['artifact']) / 'outputs' for s in record['stages']}
    result = read_json(artifacts['evaluate'] / 'evaluation/result.json')
    assert read_json(run / 'job.json')['result_path'] == str(artifacts['evaluate'] / 'evaluation')
    from labtools.control import status
    observation = status(runs_root=tmp_path / 'runs')['jobs'][0]
    assert observation['promotion'] == result['promotion']['status']
    assert observation['result'] == str(artifacts['evaluate'] / 'evaluation/result.json')
    candidate = {'version': 1, 'name': 'candidate', 'column': 'candidate', 'training_exclusions': ['train_exclusion.txt']}
    baseline = {**candidate, 'name': 'baseline', 'column': 'baseline'}
    old = legacy_evaluate(candidate, baseline, suite, tmp_path / 'reference', tmp_path)
    assert result['readings'] == old['readings']
    assert result['promotion'] == old['promotion']
    assert result['selection']['molecule_ids'] == old['selection']['molecule_ids']
    assert result['readings']['class2_B']['candidate_mrr'] == .5  # missing retrieval stays a miss
    predictions = pd.read_parquet(artifacts['candidate'] / 'predictions.parquet')
    assert 'held' not in set(predictions.molecule_id)
    model = read_json(artifacts['fit'] / 'model.json')
    for fold in model['meta']['stage_training']['folds']:
        assert not set(fold['train_ids']) & set(fold['test_ids'])
    doc['stages']['fit']['parameters']['rounds'] = 4
    path.write_text(json.dumps(doc))
    planned = plan(path, input_root=tmp_path, store=tmp_path / 'store')
    states = {s['name']: s['status'] for s in planned['stages']}
    assert states['train_features'] == states['dev_features'] == states['baseline'] == 'reuse'
    assert states['fit'] == states['candidate'] == states['evaluate'] == 'run'


def test_fit_rejects_forbidden_population(tmp_path):
    path, doc, _ = pipeline(tmp_path)
    (tmp_path / 'forbidden_train.txt').write_text('t0\nheld\n')
    doc['target'] = 'fit'; path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match='stage fit failed'):
        run_pipeline(tmp_path, path)
    logs = '\n'.join(p.read_text() for p in (tmp_path / 'runs').rglob('producer.log'))
    assert 'forbidden or undeclared' in logs


def test_fitted_features_require_fold_specific_inputs(tmp_path):
    path, doc, _ = pipeline(tmp_path)
    doc['target'] = 'fit'
    doc['stages']['fit']['parameters']['fitted_features'] = ['example_heavy']
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match='stage fit failed'):
        run_pipeline(tmp_path, path)
    logs = '\n'.join(p.read_text() for p in (tmp_path / 'runs').rglob('producer.log'))
    assert 'fold_provenance_0' in logs


def test_candidate_order_and_tiers_are_preserved_for_scorer(tmp_path, monkeypatch):
    from labtools.stages.score import run
    fixture(tmp_path)
    monkeypatch.setenv('MASS_SPEC_INPUT_ROOT', str(tmp_path))
    work = tmp_path / 'work'; work.mkdir()
    request = {'workspace': str(work), 'parameters': {'scorer': 'example'},
               'inputs': {k: str(tmp_path / v) for k, v in {'candidates': 'dev.parquet', 'queries': 'queries.parquet', 'structures': 'structures.parquet'}.items()},
               'outputs': {'features': str(work / 'scores.parquet')}}
    run(request)
    scores = pd.read_parquet(work / 'scores.parquet')
    assert scores.loc[scores.candidate_key == 'right', 'example_heavy'].eq(3.).all()
    assert scores.loc[scores.candidate_key == 'wrong', 'example_heavy'].eq(1.).all()
    from labtools.stages.common import joined
    inputs = {'candidates': str(tmp_path / 'dev.parquet'), 'features_example': str(work / 'scores.parquet')}
    assert len(joined(inputs)) == len(scores)
    changed = pd.read_parquet(inputs['candidates'])
    changed['tier_b'] = 1.
    changed.to_parquet(inputs['candidates'])
    with pytest.raises(ValueError, match='different candidates'):
        joined(inputs)


def test_prediction_populations_are_intersected_without_dropping_missing_retrievals(tmp_path):
    path, doc, _ = pipeline(tmp_path)
    (tmp_path / 'clean_ids.txt').write_text('a\nb\n')
    doc['stages']['candidate']['inputs']['keep_ids'] = file_input('clean_ids.txt', 'ids/v1')
    path.write_text(json.dumps(doc))
    _, record = run_pipeline(tmp_path, path)
    result = read_json(Path(record['stages'][-1]['artifact']) / 'outputs/evaluation/result.json')
    assert result['selection']['molecule_ids'] == ['a', 'b']
    assert result['readings']['class2_B']['n'] == 1
    assert result['readings']['class2_B']['candidate_mrr'] == 1.
