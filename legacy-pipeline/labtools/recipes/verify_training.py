"""Bounded real-data wiring check, never a new model selection or champion refit.

Uses the first 20 permitted tier-2 molecules, complete candidate groups, all champion
features and historical source-fold values. The 12-round ceiling is a test parameter.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from labtools.artifacts import atomic_json, file_hash
from labtools.stages.common import KEY, ids


def source(base, stage, output):
    return base['stages'][stage]['inputs'][output]['file']


def legacy_tier(frame, features, heldout, population):
    from benchmark.merge_rerank import CONDITIONS
    population = np.array(sorted(population))
    mol = np.searchsorted(population, frame.molecule_id.to_numpy())
    cond = frame.condition.to_numpy()
    group = np.array([CONDITIONS.index(c) for c in cond]) * len(population) + mol
    matrix = frame[features].to_numpy()
    return SimpleNamespace(ids=population, mol=mol, cond=cond, group=group, y=frame.is_answer.to_numpy(), n=len(frame),
                           matrix=lambda f: matrix, matrix_oof=lambda f: heldout,
                           weights=lambda class2: np.where(cond == 'class2', class2, .25))


def run(bundle, workspace):
    from labtools.bundles import locate, resolve
    from labtools.recipes.champion import build, SCORERS
    from labtools.stages.engine import execute
    from labtools.stages.stack_fit import legacy_settings
    from labtools.stages.import_features import write_features
    from predict.rerank import TreeModel
    from rankers import regroup
    from benchmark import merge_rerank as mr
    base = resolve(locate(bundle))
    workspace = Path(workspace).resolve(); workspace.mkdir(parents=True, exist_ok=True)
    selected = sorted(ids(source(base, 'policy', 'train_ids')))[:20]
    selected_path = workspace / 'train_ids.txt'; selected_path.write_text('\n'.join(selected) + '\n')
    params = deepcopy(build(base, training=True)['stages']['fit']['parameters'])
    params.update(max_rounds=12, threads=4)
    frames, matrices, input_files = {}, {}, {}
    for prefix, variant in [('', 'ordinary'), ('retier_', 'resampled')]:
        original = source(base, f'candidates_t2_{variant}', 'candidates')
        frame = pd.read_parquet(original, filters=[('molecule_id', 'in', selected)])
        for scorer in SCORERS:
            feature_path = source(base, f'features_t2_{scorer}_{variant}', 'features')
            block = pd.read_parquet(feature_path, filters=[('molecule_id', 'in', selected)])
            frame = frame.merge(block, on=KEY, how='left', validate='one_to_one', sort=False)
        path = workspace / (prefix + 'candidates.parquet'); frame.to_parquet(path, index=False)
        input_files[prefix + 'candidates'] = str(path)
        src = source(base, f'features_t2_frag2_oof_{variant}', 'features')
        block = pd.read_parquet(src, filters=[('molecule_id', 'in', selected)])
        out = workspace / (prefix + 'oof_features.parquet')
        write_features(block, out, file_hash(path), {'source_sha256': file_hash(src), 'selection': selected})
        provenance = json.load(open(source(base, f'features_t2_frag2_oof_{variant}', 'provenance')))
        for fold in provenance['folds']:
            fold['scoring_molecule_ids'] = sorted(set(fold['scoring_molecule_ids']) & set(selected))
        provenance.update(features_sha256=file_hash(out), candidates_sha256=file_hash(path))
        prov = workspace / (prefix + 'oof_provenance.json'); atomic_json(prov, provenance)
        input_files[prefix + 'oof_features'] = str(out); input_files[prefix + 'oof_provenance'] = str(prov)
        matrix = frame[params['features']].to_numpy(copy=True)
        block = block.set_index(KEY).reindex(pd.MultiIndex.from_frame(frame[KEY]))
        for column in params['fitted_features']:
            matrix[:, params['features'].index(column)] = block[column].to_numpy()
        frames[variant], matrices[variant] = frame, matrix
    input_files.update(train_ids=str(selected_path), exclude_ids=source(base, 'policy', 'train_exclude_ids'),
                       training_universe=source(base, 'policy', 'frozen_t2'))
    stage = {'producer': 'labtools.stages.stack_fit:run', 'parameters': params,
             'inputs': {k: {'file': v, 'contract': 'candidates/v1' if k.endswith('candidates') else 'features/v1'
                           if k.endswith('features') else 'json/v1'} for k, v in input_files.items()},
             'outputs': {'model': {'path': 'model.json', 'contract': 'tree-model/v1'},
                         'oof': {'path': 'oof.parquet', 'contract': 'oof/v1'},
                         'training': {'path': 'training.json', 'contract': 'json/v1'}}}
    graph = {'version': 1, 'name': 'champion-training-wiring', 'target': 'fit', 'stages': {'fit': stage}}
    graph_path = workspace / 'pipeline.json'; atomic_json(graph_path, graph)
    _, record = execute(graph_path, store=workspace / 'store', runs_root=workspace / 'runs')
    artifact = Path(record['stages'][-1]['artifact']) / 'outputs'
    plain = legacy_tier(frames['ordinary'], params['features'], matrices['ordinary'], selected)
    retier = legacy_tier(frames['resampled'], params['features'], matrices['resampled'], set(frames['resampled'].molecule_id))
    aug = regroup.Augmented(plain, retier, .2)
    with legacy_settings(12, 4):
        expected_oof, rounds = regroup.cross_validate(aug, params['features'], params['setting'], 2., 'rank:ndcg', aug.matrix_oof(params['features']))
        expected, n_best, metric = regroup.fit_rows(aug, params['features'], params['setting'], 2., 'rank:ndcg')
    actual_model = TreeModel.read(artifact / 'model.json')
    actual_oof = pd.read_parquet(artifact / 'oof.parquet')
    training = json.load(open(artifact / 'training.json'))
    error = float(np.max(np.abs(actual_model.raw(aug.matrix(params['features'])) - expected.raw(aug.matrix(params['features'])))))
    checks = {'oof_exact': bool(np.array_equal(actual_oof.margin.to_numpy(), expected_oof)),
              'fold_rounds_exact': [f['rounds'] for f in training['folds']] == rounds,
              'refit_rounds_exact': training['rounds'] == n_best, 'inner_metric_exact': training['inner_metric'] == metric,
              'export_matches_booster': error <= 1e-5}
    result = {'passed': all(checks.values()), 'checks': checks, 'max_export_abs_error': error,
              'molecules': selected, 'ordinary_rows': len(frames['ordinary']), 'resampled_rows': len(frames['resampled']),
              'features': len(params['features']), 'max_rounds': 12, 'threads': 4, 'fold_rounds': rounds, 'refit_rounds': n_best,
              'artifact': str(artifact), 'model_sha256': file_hash(artifact / 'model.json'),
              'oof_sha256': file_hash(artifact / 'oof.parquet'), 'pipeline_sha256': file_hash(graph_path),
              'scope': 'representative real tier2 wiring validation, not a new champion or full training reproduction'}
    atomic_json(workspace / 'parity.json', result)
    if not result['passed']:
        raise ValueError('real-data legacy training parity failed')
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bundle', default='champion-baseline')
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    print(json.dumps(run(args.bundle, args.output), indent=2))


if __name__ == '__main__':
    main()
