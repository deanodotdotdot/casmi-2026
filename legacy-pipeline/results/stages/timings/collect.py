"""Validate completed timing runs and collect concise, portable evidence."""
import argparse
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=ROOT / 'build/lab')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from labtools.artifacts import atomic_json, file_hash, read_json
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    from labtools.stages.common import KEY
    locations = {'inference': 'timing-inference', 'scorers': 'timing-scorers',
                 'representations': 'timing-representations-v2', 'molecular-reuse': 'timing-molecular-reuse'}
    reports = {name: read_json(args.runs / relative / 'timings.json') for name, relative in locations.items()}
    for report in reports.values():
        assert 'failed_run' not in report
        for run in report['runs']:
            assert run['status'] == 'completed'
            assert file_hash(run['run']) == run['run_sha256']
            record = read_json(run['run'])
            assert len(run['stages']) == len(record['stages'])
            for row, stage in zip(run['stages'], record['stages'], strict=True):
                assert row['key'] == stage['key'] and row['action'] == stage['action']
                assert row['wall_seconds'] >= row.get('worker_seconds', 0)
                assert file_hash(Path(row['artifact']) / 'artifact.json') == row['artifact_sha256']
            assert run['outside_stage_and_plan_seconds'] >= 0
            if run['label'].startswith('warm'):
                assert all(s['action'] == 'reused' and 'worker_seconds' not in s for s in run['stages'])
    def stage(report, name):
        return next(s for s in reports[report]['runs'][0]['stages'] if s['name'] == name)
    def output(report, name, relative):
        return Path(stage(report, name)['artifact']) / 'outputs' / relative
    selection = read_json(args.runs / 'timing-inputs-v2/selection.json')
    assert selection['scorer_graph_sha256'] == reports['scorers']['experiment_sha256']
    assert selection['representation_graph_sha256'] == reports['representations']['experiment_sha256']
    parity = read_json(output('scorers', 'parity', 'parity.json'))
    assert parity['passed'] and all(x['equal'] for x in parity['comparisons'].values())
    reference_path = output('scorers', 'computed_glacier_ordinary', 'features.parquet')
    reference = pd.read_parquet(reference_path).set_index(KEY).sort_index()
    feature_equality = {}
    for name in ('representations', 'molecular-reuse'):
        path = output(name, 'representation_features', 'features.parquet')
        actual = pd.read_parquet(path).set_index(KEY).sort_index()
        equal = (actual.index.equals(reference.index) and
                 np.array_equal(actual.to_numpy(), reference[actual.columns].to_numpy(), equal_nan=True))
        assert equal
        feature_equality[name] = {'rows': len(actual), 'columns': len(actual.columns), 'exact': bool(equal),
                                  'feature_sha256': file_hash(path), 'direct_feature_sha256': file_hash(reference_path)}
    work = {}
    for name in ('representations', 'molecular-reuse'):
        path = Path(reports[name]['runs'][0]['run']).parent / 'simulations/representation-work.json'
        work[name] = read_json(path)
    assert work['molecular-reuse']['computed'] == 0
    assert work['representations']['computed'] == work['molecular-reuse']['reused']
    assert file_hash(output('representations', 'simulations', 'simulations.json')) == file_hash(output('molecular-reuse', 'simulations', 'simulations.json'))
    populations = {}
    for name in ('candidates_ordinary', 'candidates_kept', 'candidates_resampled',
                 'candidate_ordinary', 'candidate_kept', 'candidate_resampled'):
        path = next((Path(stage('inference', name)['artifact']) / 'outputs').glob('*.parquet'))
        metadata = pq.read_metadata(path)
        populations[name] = {'rows': metadata.num_rows, 'columns': metadata.num_columns,
                             'bytes': path.stat().st_size, 'sha256': file_hash(path)}
    evaluated = read_json(output('inference', 'evaluate', 'evaluation/result.json'))
    assert evaluated['promotion']['status'] == 'failed'
    summary = {'format': 1, 'scope': 'Current staged workflow; full training intentionally not measured',
               'eligible_development_molecules': len(evaluated['selection']['molecule_ids']),
               'populations': populations, 'scorer_parity': parity,
               'molecular_work': work, 'representation_feature_equality': feature_equality,
               'timing_integrity_checks_passed': True,
               'reports': {name: {'cold_seconds': report['runs'][0]['total_seconds'],
                                  'warm_median_seconds': statistics.median(r['total_seconds'] for r in report['runs'][1:])
                                  if len(report['runs']) > 1 else None,
                                  'source': str(args.runs / locations[name] / 'timings.json'),
                                  'source_sha256': file_hash(args.runs / locations[name] / 'timings.json')}
                           for name, report in reports.items()}}
    documents = {**reports, 'selection': selection, 'verification': summary}
    for name in documents:
        if (args.output / (name + '.json')).exists():
            raise ValueError('refusing to replace existing evidence; choose a new output directory')
    for name, doc in documents.items():
        atomic_json(args.output / (name + '.json'), doc)
    print(json.dumps({'verified': True, 'reports': list(reports), 'molecular_work': work,
                      'representation_features_exact': True}, indent=2))


if __name__ == '__main__':
    main()
