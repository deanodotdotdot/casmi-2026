"""Reproducible dev-only scorer and authoritative evaluator parity checks.

python -m labtools.recipes.verify scorers --bundle champion-baseline --output build/lab/champion-check
python -m labtools.recipes.verify evaluation --staged-result /stage/evaluation/result.json --input-root /shared --output build/lab/reference
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from labtools.artifacts import atomic_json, file_hash
from labtools.stages.common import KEY, table


def select(request):
    frame = table(request['inputs']['candidates'])
    selected = set(request['parameters']['molecule_ids'])
    from labtools.stages.common import ids
    allowed = ids(request['inputs']['dev_ids']) & ids(request['inputs']['keep_ids']) - ids(request['inputs']['exclude_ids'])
    if not selected <= allowed:
        raise ValueError('representative selection is outside permitted clean dev')
    frame[frame.molecule_id.isin(selected)].to_parquet(request['outputs']['candidates'], index=False)


def compare_features(request):
    from .champion import SCORERS, VARIANTS
    result = {}
    passed = True
    for variant in VARIANTS:
        for scorer in SCORERS:
            key = f'{scorer}_{variant}'
            actual = table(request['inputs']['computed_' + key]).set_index(KEY)
            expected = table(request['inputs']['reference_' + key]).set_index(KEY).reindex(actual.index)
            x, y = actual.to_numpy(float), expected[actual.columns].to_numpy(float)
            equal = (x == y) | (np.isnan(x) & np.isnan(y))
            finite = np.isfinite(x) & np.isfinite(y)
            result[key] = {'rows': len(actual), 'columns': len(actual.columns), 'equal': bool(equal.all()),
                           'differing_values': int((~equal).sum()),
                           'max_finite_abs_difference': float(np.max(np.abs(x[finite] - y[finite]))) if finite.any() else 0.,
                           'computed_sha256': file_hash(request['inputs']['computed_' + key]),
                           'reference_sha256': file_hash(request['inputs']['reference_' + key])}
            passed &= bool(equal.all())
    atomic_json(request['outputs']['parity'], {'passed': passed, 'comparisons': result,
                                              'molecule_ids': request['parameters']['molecule_ids']})
    if not passed:
        raise ValueError('recomputed feature values differ; inspect parity.json')


def scorer_pipeline(bundle, selected):
    from labtools.bundles import locate, resolve
    from .champion import SCORERS, VARIANTS, asset, output, ref, score_stage
    base = resolve(locate(bundle), name='champion-scorer-parity')
    graph = base['stages']; comparisons = {}
    for variant in VARIANTS:
        stage = 'sample_' + variant
        graph[stage] = {'producer': 'labtools.recipes.verify:select', 'parameters': {'molecule_ids': selected},
            'inputs': {'candidates': asset(base, 'candidates_' + variant, 'candidates'),
                       'dev_ids': asset(base, 'policy', 'dev_ids'), 'keep_ids': asset(base, 'policy', 'keep_ids'),
                       'exclude_ids': asset(base, 'policy', 'exclude')},
            'outputs': {'candidates': output('candidates.parquet', 'candidates/v1')}}
        for scorer in SCORERS:
            name = f'computed_{scorer}_{variant}'
            graph[name] = score_stage(base, scorer, ref(stage, 'candidates', 'candidates/v1'))
            comparisons[name] = ref(name, 'features', 'features/v1')
            comparisons[f'reference_{scorer}_{variant}'] = asset(base, f'features_{scorer}_{variant}', 'features')
    graph['parity'] = {'producer': 'labtools.recipes.verify:compare_features', 'inputs': comparisons,
                       'parameters': {'molecule_ids': selected}, 'outputs': {'parity': output('parity.json', 'json/v1')}}
    base['target'] = 'parity'
    return base


def evaluation(staged_result, input_root, output):
    from labtools.evaluate import evaluate
    root = Path(__file__).resolve().parents[2]
    spec = json.load(open(root / 'experiments/champion.json'))
    suite = json.load(open(root / 'suites/dev-v2-top300.json'))
    old = evaluate(spec, spec, suite, output / 'authoritative', input_root)
    staged = json.load(open(staged_result))
    checks = {name: staged[name] == old[name] for name in ('readings', 'slices', 'per_molecule', 'promotion')}
    checks['selection'] = staged['selection']['molecule_ids'] == old['selection']['molecule_ids']
    result = {'passed': all(checks.values()), 'checks': checks, 'readings': old['readings'],
              'selected_molecules': len(old['selection']['molecule_ids']),
              'authoritative_sha256': file_hash(output / 'authoritative/result.json'),
              'staged_sha256': file_hash(staged_result), 'staged_result': str(Path(staged_result).resolve()),
              'authoritative_result': str((output / 'authoritative/result.json').resolve())}
    atomic_json(output / 'parity.json', result)
    if not result['passed']:
        raise ValueError('staged evaluation differs from the authoritative evaluator')
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('what', choices=['scorers', 'evaluation'])
    ap.add_argument('--bundle', default='champion-baseline')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--input-root', type=Path, default=Path.cwd())
    ap.add_argument('--staged-result', type=Path)
    ap.add_argument('--store', type=Path)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.what == 'scorers':
        from labtools.stages.engine import execute
        graph = scorer_pipeline(args.bundle, ['b1_000d5a7c', 'b1_000bed85'])
        path = args.output / 'pipeline.json'; atomic_json(path, graph)
        _, record = execute(path, input_root=args.input_root, store=args.store, runs_root=args.output / 'runs')
        result_path = Path(record['stages'][-1]['artifact']) / 'outputs/parity.json'
        result = json.load(open(result_path)); result['artifact'] = str(result_path)
        atomic_json(args.output / 'parity.json', result)
    else:
        result = evaluation(args.staged_result, args.input_root, args.output)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
