"""Compare every dev evaluator candidate rank, not only accepted-answer metrics."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from labtools.artifacts import atomic_json, file_hash
from labtools.evaluate import Inputs, metric_keys, model_details, score_frame
from labtools.stages.common import KEY


def run(staged_run, authoritative_result, input_root, output):
    record = json.load(open(staged_run))
    reference = json.load(open(authoritative_result))
    root = Path(__file__).resolve().parents[2]
    spec = json.load(open(root / 'experiments/champion.json'))
    suite = json.load(open(root / 'suites/dev-v2-top300.json'))
    resolver = Inputs(input_root)
    mapping = metric_keys(suite, resolver)
    selected = reference['selection']['molecule_ids']
    stages = {s['name']: s for s in record['stages']}
    details = model_details(spec, resolver)
    checks = {}
    for variant in ('ordinary', 'kept', 'resampled'):
        source = resolver.path(suite['tables'][variant])
        frame = pd.read_parquet(source, filters=[('molecule_id', 'in', selected), ('condition', 'in', ['class1', 'class2'])])
        frame['molecule_id'] = frame.molecule_id.astype(str)
        frame['_metric_key'] = frame.candidate_key.map(mapping)
        expected = score_frame(frame, spec, variant, resolver, suite['scope'], details)
        path = Path(stages['candidate_' + variant]['artifact']) / 'outputs/predictions.parquet'
        actual = pd.read_parquet(path).set_index(KEY).stage_order.reindex(pd.MultiIndex.from_frame(frame[KEY])).to_numpy()
        equal = np.array_equal(actual, -expected.astype(float))
        checks[variant] = {'rows': len(frame), 'exact': bool(equal), 'different_rows': int(np.sum(actual != -expected)),
                           'predictions_sha256': file_hash(path)}
    result = {'passed': all(c['exact'] for c in checks.values()), 'comparisons': checks,
              'scope': 'all candidate ranks in the authoritative dev evaluator conditions, class1/class2, three variants',
              'staged_run': str(Path(staged_run).resolve()), 'staged_run_sha256': file_hash(staged_run),
              'authoritative_result': str(Path(authoritative_result).resolve()), 'authoritative_sha256': file_hash(authoritative_result)}
    atomic_json(output, result)
    if not result['passed']:
        raise ValueError('staged candidate order differs from authoritative ordering')
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--staged-run', type=Path, required=True)
    ap.add_argument('--authoritative-result', type=Path, required=True)
    ap.add_argument('--input-root', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    print(json.dumps(run(args.staged_run, args.authoritative_result, args.input_root, args.output), indent=2))


if __name__ == '__main__':
    main()
