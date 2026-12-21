import json
from pathlib import Path

import pytest

from labtools.recipes.champion import build, score_stage

ROOT = Path(__file__).resolve().parents[2]


def base():
    groups = {'policy': ['suite', 'frozen', 'frozen_t2', 'exclude', 'metadata', 'would_be', 'metric_keys',
                         'merge_parameters', 'dev_ids', 'keep_ids', 'train_ids', 'train_exclude_ids', 'exclude_keys', 'exclude_alias_keys'],
              'model': ['model'], 'structures': ['structures'], 'library': ['library'], 'glacier_asset': ['checkpoint'],
              'analogue_asset': ['structures'], 'frag2_asset': ['losses']}
    for tier in [1, 2]:
        groups[f'queries_t{tier}'] = ['queries']; groups[f'visibility_t{tier}'] = ['visibility']
        for variant in (['ordinary', 'kept', 'resampled'] if tier == 1 else ['ordinary', 'resampled']):
            prefix = '' if tier == 1 else 't2_'
            groups[f'candidates_{prefix}{variant}'] = ['candidates']
            for scorer in ['frag2', 'glacier', 'analogue', 'poolstruct']:
                groups[f'features_{prefix}{scorer}_{variant}'] = ['features']
            if tier == 2:
                groups[f'features_t2_frag2_oof_{variant}'] = ['features', 'provenance']
    source = str(ROOT / 'predict/rerank_model_combined3_regroup_top300_poolstruct.json')
    contracts = {'candidates': 'candidates/v1', 'features': 'features/v1', 'model': 'tree-model/v1',
                 'structures': 'structures/v1', 'library': 'library/v1'}
    stages = {name: {'producer': 'snapshot',
                    'inputs': {output: {'file': source, 'contract': contracts.get(output, 'json/v1')} for output in outputs},
                    'outputs': {output: {'path': output + '.json', 'contract': contracts.get(output, 'json/v1')} for output in outputs}}
              for name, outputs in groups.items()}
    stages['structures']['inputs']['structures'] = {'file': '/pool.parquet', 'contract': 'structures/v1'}
    stages['library']['inputs']['library'] = {'file': '/library.parquet', 'contract': 'library/v1'}
    return dict(version=1, name='champion-test', target='model', stages=stages)


def test_recipe_binds_actual_champion_and_legacy_training():
    inference = build(base())
    fit_graph = build(base(), training=True)
    fit = fit_graph['stages']['fit']
    assert len(fit['parameters']['features']) == 92
    assert fit['parameters']['max_rounds'] == 800
    assert fit['parameters']['retier_train'] == 'resample'
    assert fit['parameters']['retier_weight_share'] == .2
    assert fit['inputs']['exclude_ids']['output'] == 'train_exclude_ids'
    assert fit['inputs']['training_universe']['output'] == 'frozen_t2'
    assert inference['stages']['model'] == inference['stages']['baseline_model']
    assert fit_graph['stages']['candidate_ordinary']['inputs']['model']['stage'] == 'fit'
    assert fit_graph['stages']['baseline_ordinary']['inputs']['model']['stage'] == 'baseline_model'


def test_real_scorer_scope_and_assets_are_explicit():
    b = base()
    graph = build(b, parameters={'threads': 12, 'recompute_scorers': ['glacier', 'analogue']})
    glacier = graph['stages']['recomputed_glacier_ordinary']
    assert glacier['parameters']['processes'] == 4
    assert glacier['parameters']['extra'] == {'glacier_top_positions': 100}
    assert 'checkpoint' in glacier['inputs']
    assert graph['stages']['recomputed_analogue_ordinary']['inputs']['visibility']['stage'] == 'visibility_t1'
    assert graph['stages']['baseline_ordinary']['inputs']['features_glacier']['stage'] == 'baseline_features_glacier_ordinary'
    with pytest.raises(ValueError, match='OOF'):
        build(b, training=True, parameters={'recompute_scorers': ['frag2']})


@pytest.mark.parametrize('changed', ['model', 'features_frag2_ordinary'])
def test_candidate_override_never_changes_baseline_recipe(tmp_path, changed):
    from copy import deepcopy
    from labtools.stages.engine import plan
    b = base()
    replacement = deepcopy(b['stages'][changed])
    new = tmp_path / 'changed.json'; new.write_text('{"changed": true}')
    alias = next(iter(replacement['inputs']))
    replacement['inputs'][alias]['file'] = str(new)
    plans = []
    for name, graph in [('original', build(b)), ('candidate', build(b, overrides={changed: {'replace': replacement}}))]:
        path = tmp_path / (name + '.json'); path.write_text(json.dumps(graph))
        plans.append({s['name']: s['key'] for s in plan(path, input_root=ROOT, store=tmp_path / 'store')['stages']})
    before, after = plans
    assert before['baseline_ordinary'] == after['baseline_ordinary']
    assert before['candidate_ordinary'] != after['candidate_ordinary']
    assert before['candidate_ordinary'] == before['baseline_ordinary']
    with pytest.raises(ValueError, match='baseline cannot be overridden'):
        build(b, overrides={'baseline_model': {'replace': replacement}})
