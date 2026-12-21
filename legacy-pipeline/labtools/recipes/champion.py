"""A real champion graph assembled from an immutable, verified baseline bundle."""
from copy import deepcopy
import json

METHOD = 'merge_rerank_combined3_regroup_top300_poolstruct'
SCORERS = ('frag2', 'glacier', 'analogue', 'poolstruct')
VARIANTS = ('ordinary', 'kept', 'resampled')


def ref(stage, output, contract):
    return {'stage': stage, 'output': output, 'contract': contract}


def output(path, contract):
    return {'path': path, 'contract': contract}


def asset(base, stage, name):
    item = base['stages'][stage]['outputs'][name]
    return ref(stage, name, item['contract'])


def score_stage(base, scorer, candidates, *, tier=1, threads=4):
    """Actual serving scorer, explicit visibility, assets and GLACIER scope."""
    inputs = {'candidates': candidates, 'queries': asset(base, f'queries_t{tier}', 'queries'),
              # These large, immutable assets are already verified by the bundle.
              # Keep explicit file inputs rather than copy another pool/library.
              'structures': deepcopy(base['stages']['structures']['inputs']['structures'])}
    parameters = {'scorer': scorer, 'processes': threads}
    if scorer == 'analogue':
        inputs.update(library=deepcopy(base['stages']['library']['inputs']['library']), visibility=asset(base, f'visibility_t{tier}', 'visibility'),
                      analogue_structures=asset(base, 'analogue_asset', 'structures'))
        parameters['assets'] = {'build/rankers/analogue/kaggle_dataset/analogue_structures.parquet': 'analogue_structures'}
    elif scorer == 'glacier':
        inputs['checkpoint'] = asset(base, 'glacier_asset', 'checkpoint')
        parameters.update(processes=4, extra={'glacier_top_positions': 100},
                          assets={'build/rankers/glacier/kaggle_dataset/glacier_msg.ckpt': 'checkpoint'})
    elif scorer == 'frag2':
        inputs['losses'] = asset(base, 'frag2_asset', 'losses')
        parameters['extra_inputs'] = {'frag2_losses': 'losses'}
    elif scorer != 'poolstruct':
        raise ValueError('unknown champion scorer')
    return {'producer': 'score', 'parameters': parameters, 'inputs': inputs,
            'outputs': {'features': output('features.parquet', 'features/v1')}}


def build(base, *, training=False, parameters=None, overrides=None, target=None):
    """All resolved paths/settings become explicit graph inputs or parameters."""
    p = parameters or {}
    if set(p) - {'threads', 'recompute_scorers'}:
        raise ValueError('champion recipe parameters support threads/recompute_scorers; use stage overrides for other changes')
    recompute = p.get('recompute_scorers', [])
    if not isinstance(recompute, list) or not set(recompute) <= set(SCORERS):
        raise ValueError('recompute_scorers must name champion scorers')
    if training and recompute:
        raise ValueError('training scorer replacement also needs explicitly fitted OOF artifacts; use stage overrides')
    graph = deepcopy(base)
    stages = graph['stages']
    model = json.load(open(stages['model']['inputs']['model']['file']))
    meta = model['meta']
    if meta['scorers'] != list(SCORERS) or meta['top'] != 300 or meta.get('retier_train') != 'resample':
        raise ValueError('bundle model is not the reviewed champion recipe')
    # Candidate overrides must never rewrite the comparison baseline. Identical
    # snapshot recipes still share the same content-addressed artifact.
    baseline_nodes = ['model'] + [f'features_{s}_{v}' for s in SCORERS for v in VARIANTS]
    for name in baseline_nodes:
        stages['baseline_' + name] = deepcopy(stages[name])
    for scorer in recompute:
        for variant in VARIANTS:
            stages[f'recomputed_{scorer}_{variant}'] = score_stage(base, scorer, asset(base, 'candidates_' + variant, 'candidates'),
                                                                  threads=p.get('threads', 4))
    for label in ('candidate', 'baseline'):
        for variant in VARIANTS:
            inputs = {'candidates': asset(base, 'candidates_' + variant, 'candidates'),
                      'model': ref('fit', 'model', 'tree-model/v1') if training and label == 'candidate'
                      else asset(graph, 'baseline_model' if label == 'baseline' else 'model', 'model'),
                      'merge_parameters': asset(base, 'policy', 'merge_parameters'),
                      'metric_keys': asset(base, 'policy', 'metric_keys'),
                      'dev_ids': asset(base, 'policy', 'dev_ids'),
                      'exclude_ids': asset(base, 'policy', 'exclude'),
                      'keep_ids': asset(base, 'policy', 'keep_ids')}
            inputs.update({'features_' + s: ref(f'recomputed_{s}_{variant}', 'features', 'features/v1')
                           if label == 'candidate' and s in recompute else asset(graph, ('baseline_' if label == 'baseline' else '')
                                                                                + f'features_{s}_{variant}', 'features')
                           for s in SCORERS})
            stages[f'{label}_{variant}'] = {'producer': 'predict',
                'parameters': {'method': METHOD, 'top': 300, 'scorer_extra': {'glacier_top_positions': 100}},
                'inputs': inputs, 'outputs': {'predictions': output('predictions.parquet', 'candidate-order/v1')}}
    if training:
        inputs = {'candidates': asset(base, 'candidates_t2_ordinary', 'candidates'),
                  'retier_candidates': asset(base, 'candidates_t2_resampled', 'candidates'),
                  'train_ids': asset(base, 'policy', 'train_ids'),
                  'exclude_ids': asset(base, 'policy', 'train_exclude_ids'),
                  'training_universe': asset(base, 'policy', 'frozen_t2')}
        for prefix, variant in [('', 'ordinary'), ('retier_', 'resampled')]:
            inputs.update({prefix + 'features_' + s: asset(base, f'features_t2_{s}_{variant}', 'features') for s in SCORERS})
            for name in ('features', 'provenance'):
                inputs[prefix + 'oof_' + name] = asset(base, f'features_t2_frag2_oof_{variant}', name)
        from predict.scorers import load
        stages['fit'] = {'producer': 'labtools.stages.stack_fit:run',
            'parameters': {'features': model['features'], 'fitted_features': list(load('frag2').columns),
                           'max_rounds': meta['max_rounds'], 'top': meta['top'], 'setting': meta['setting'],
                           'threads': p.get('threads', 12), 'folds': 5, 'retier_train': 'resample',
                           'retier_weight_share': meta['retier_weight_share'], 'plain_validation': meta['plain_validation'],
                           'scorers': list(SCORERS)},
            'inputs': inputs, 'outputs': {'model': output('model.json', 'tree-model/v1'),
                                          'oof': output('oof.parquet', 'oof/v1'),
                                          'training': output('training.json', 'json/v1')}}
    inputs = {k: asset(base, 'policy', k) for k in ('suite', 'frozen', 'exclude', 'metadata', 'would_be', 'metric_keys')}
    inputs.update(training_exclusion_0=asset(base, 'policy', 'exclude_keys'),
                  training_exclusion_1=asset(base, 'policy', 'exclude_alias_keys'))
    for variant in VARIANTS:
        inputs['candidates_' + variant] = asset(base, 'candidates_' + variant, 'candidates')
        for label in ('candidate', 'baseline'):
            inputs[label + '_' + variant] = ref(label + '_' + variant, 'predictions', 'candidate-order/v1')
    stages['evaluate'] = {'producer': 'evaluate', 'inputs': inputs,
        'parameters': {'candidate_name': 'champion-legacy-refit' if training else 'champion-staged', 'baseline_name': 'champion'},
        'outputs': {'evaluation': output('evaluation', 'evaluation/v1')}}
    for name, override in (overrides or {}).items():
        if name not in stages:
            raise ValueError(f'override names an unknown stage: {name}')
        if name.startswith('baseline_'):
            raise ValueError('the pinned comparison baseline cannot be overridden by a candidate recipe')
        if set(override) == {'parameters'}:
            stages[name]['parameters'] = {**stages[name].get('parameters', {}), **deepcopy(override['parameters'])}
        elif set(override) == {'replace'}:
            old = {k: v['contract'] for k, v in stages[name]['outputs'].items()}
            new = {k: v['contract'] for k, v in override['replace'].get('outputs', {}).items()}
            if old != new:
                raise ValueError('stage replacement changes output contracts')
            stages[name] = deepcopy(override['replace'])
        else:
            raise ValueError('overrides require parameters or replace')
    graph['target'] = target or 'evaluate'
    return graph
