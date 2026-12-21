"""Record the champion: our best-scoring Kaggle submission (POLICY.md). Never invoked by doctor or by evaluation."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess

from .artifacts import file_identities, file_hash, identity, read_json
from .paths import ROOT


def serving_changes(root, revision, directories):
    """Changes to shipped source/assets, ignoring prose; include untracked candidate code."""
    def paths(*args):
        return subprocess.check_output(['git', '-C', str(root), *args], text=True).splitlines()
    suffixes = ('.py', '.json', '.txt')
    committed = paths('ls-tree', '-r', '--name-only', revision, '--', *directories)
    current = paths('ls-files', '--', *directories)
    untracked = paths('ls-files', '--others', '--exclude-standard', '--', *directories)
    files = sorted(p for p in set(committed + current) if p.endswith(suffixes))
    return (any(p.endswith(suffixes) for p in untracked) or
            bool(files and subprocess.run(['git', '-C', str(root), 'diff', '--quiet', revision, '--', *files]).returncode))


def dataset_files(directory):
    """A Kaggle dataset directory's files, skipping hidden ones (macOS `._*` metadata, `.DS_Store`)."""
    directory = Path(directory)
    return sorted(p for p in directory.rglob('*')
                  if p.is_file() and not any(part.startswith('.') for part in p.relative_to(directory).parts))


def kaggle_block(root, version, submission):
    """The Kaggle submission a champion record names: its kernel version's record folder and, from
    results/kaggle/submissions.csv, the submission's public score."""
    import csv
    with open(root / 'results/kaggle/submissions.csv', newline='') as stream:
        rows = {r['ref']: r for r in csv.DictReader(stream)}
    if str(submission) not in rows:
        raise ValueError(f'submission {submission} is not in results/kaggle/submissions.csv')
    row = rows[str(submission)]
    if not row['publicScore']:
        raise ValueError(f'submission {submission} has no public score yet')
    best = max(float(r['publicScore']) for r in rows.values() if r['publicScore'])
    return {'version': int(version), 'record': f'results/kaggle/v{version}', 'submission': int(submission),
            'submitted': row['date'], 'public_score': float(row['publicScore']), 'best_public_score_recorded': best,
            'is_best': float(row['publicScore']) >= best}


def build_record(root, input_root, code_ref='HEAD', suite_path='suites/dev-v2-top300.json', kaggle_version=16, submission=None):
    root, input_root = Path(root).resolve(), Path(input_root).resolve()
    from .evaluate import evaluation_inputs
    def pinned(relative):
        return {'path': relative, 'sha256': file_hash(root / relative)}
    experiment = read_json(root / 'experiments/champion.json')
    params = read_json(root / 'predict/merge_params.json')
    method = experiment['method']
    config = params['variants'][method]
    suite = read_json(root / suite_path)
    dependencies = evaluation_inputs(experiment, experiment, suite, input_root)
    # Also pin the shared inputs from which the candidate tables and baseline scorer features are built.
    production = ['build/clean/combined.parquet', 'build/pool/pool.parquet',
                  'build/benchmark/tier1_queries.parquet', 'build/benchmark/peak_twins.parquet',
                  'build/ranker/checkpoints/final/best.pt', 'build/ranker/pool_A.parquet',
                  'build/ranker/pool_A_embeddings.npy', 'build/ranker/pool_A_embeddings_keys.parquet']
    for dataset in config.get('kaggle', {}).get('datasets', []):
        directory = input_root / dataset['local']
        files = dataset_files(directory)
        if not files:
            raise ValueError(f'baseline dataset is missing or empty: {directory}')
        production += [str(p.relative_to(input_root)) for p in files]
    dependencies.update(file_identities([input_root / p for p in production], known=dependencies))
    data = {}
    for absolute, record in dependencies.items():
        p = Path(absolute)
        if p.is_relative_to(input_root) and str(p.relative_to(input_root)).startswith('build/'):
            data[str(p.relative_to(input_root))] = record
        elif p.is_relative_to(root) and (p.relative_to(root).parts[0] == 'predict' or p.relative_to(root).parts[:2] == ('benchmark', 'frozen')):
            continue
        else:
            raise ValueError(f'cannot pin input outside the input root: {p}; use the real shared input root')
    frozen = {str(p.relative_to(root)): {'sha256': file_hash(p)} for p in sorted((root / 'benchmark/frozen').iterdir()) if p.is_file()}
    engine = {p: {'sha256': file_hash(root / p)} for p in ('labtools/evaluate.py', 'benchmark/scorer.py',
              'benchmark/merge_rerank.py', 'benchmark/conditions.py', 'rankers/report.py', 'rankers/common.py', 'rankers/realistic.py')}
    revision = subprocess.check_output(['git', '-C', str(root), 'rev-parse', '--verify', f'{code_ref}^{{commit}}'], text=True).strip()
    trees = {p: subprocess.check_output(['git', '-C', str(root), 'rev-parse', f'{revision}:{p}'], text=True).strip()
             for p in ('predict', 'clean', 'ranker', 'pool')}
    if serving_changes(root, revision, trees):
        raise ValueError('commit serving changes first, then pin that code revision')
    record_dir = f'results/kaggle/v{kaggle_version}'
    evidence = [pinned(f'{record_dir}/code_manifest.json')]
    evidence += [pinned(f'{record_dir}/push.json')] if (root / record_dir / 'push.json').exists() else [pinned('results/rankers/perf/README.md')]
    kaggle = kaggle_block(root, kaggle_version, submission) if submission is not None else None
    if kaggle is not None and not kaggle['is_best']:
        raise ValueError(f"submission {submission} scored {kaggle['public_score']}, below the best recorded {kaggle['best_public_score_recorded']}")
    return {'format': 1, 'id': method + '-' + identity({'code': revision, 'data': data, 'suite': pinned(suite_path)})[:12],
            'recorded_at': datetime.now(timezone.utc).isoformat(),
            'role': 'the champion: our best-scoring Kaggle submission (POLICY.md); the baseline for development comparisons, '
                    'except on molecules its own training rows hold',
            'kaggle': kaggle,
            'method': method, 'experiment': pinned('experiments/champion.json'),
            'parameters': pinned('predict/merge_params.json'), 'model': pinned('predict/' + config['rerank']['model']),
            'code': {'git_commit': revision, 'trees': trees},
            'environment': {'uv_lock': pinned('uv.lock'), 'pyproject': pinned('pyproject.toml')},
            'evaluation': {'suite': pinned(suite_path), 'frozen': frozen, 'engine': engine,
                           'engine_revision': revision, 'completed_result': None,
                           'note': 'No new suite evaluation is implied by pinning these inputs.'},
            'data': {'version': identity(data), 'files': data,
                     'origin_record': pinned(f'{record_dir}/manifest.json'),
                     'note': 'Hashes describe the current local inputs; the historical manifest does not supply these hashes.'},
            'evidence': evidence}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, default=ROOT)
    parser.add_argument('--code-ref', default='HEAD')
    parser.add_argument('--suite', default='suites/dev-v2-top300.json', help='reviewed suite path relative to this checkout')
    parser.add_argument('--kaggle-version', type=int, default=16, help='the kernel version of the submission that is the champion (results/kaggle/v<N>/)')
    parser.add_argument('--submission', type=int, default=None, help="that submission's ref in results/kaggle/submissions.csv; it must hold the best public score")
    parser.add_argument('--output', type=Path, required=True, help='new record for review; existing files are never overwritten')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('choose a new output; review the record before replacing champion.json')
    record = build_record(ROOT, args.input_root, args.code_ref, args.suite, args.kaggle_version, args.submission)
    import json
    with args.output.open('x') as stream:
        stream.write(json.dumps(record, indent=2, sort_keys=True) + '\n')
    print(args.output)


if __name__ == '__main__':
    main()
