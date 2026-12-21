"""Replay a completed bounded raw worker request with tracing disabled.

Only prediction inputs and the worker's physically permitted lookup assets enter
this process. The completed worker's embeddings are read-only; execution caches
and outputs go to a new private directory. No judge labels are accepted.
"""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--request', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    request = json.loads(Path(args.request).read_text())
    old = Path(request['work'])
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ.update(MASS_SPEC_RUN=str(output), MASS_SPEC_INPUT_ROOT=str(old / 'permitted'),
                      MASS_SPEC_IDENTITY='bounded-exact-trace-off-replay', GLACIER_WORKERS='1x4',
                      GLACIER_SIM_CACHE=str(output / 'cache/glacier'), NUMBA_CACHE_DIR=str(output / 'cache/numba'))
    from predict.run import predict
    from labtools.artifacts import atomic_json
    from benchmark.competition.contracts import file_record
    view = Path(request['serving'])
    predict(view / 'queries.parquet', view / 'library.parquet', view / 'pool.parquet', request['method'],
            output / 'submission.csv', cleaned=False, timing_json=output / 'timing.json', trace_path=None,
            pool_tiers=request['candidate_tiers'], checkpoint=request['checkpoint'],
            pool_embeddings=old / 'pool_A_embeddings', merge_params=request['merge_params'],
            pool_cache_dir=output / 'pool_cache', pool_counts=view / 'pool.parquet', fragment_cache=output / 'fragments',
            processes=request['processes'], threads=request['threads'])
    traced = Path(request['output']) / 'submission.csv'
    same = traced.read_bytes() == (output / 'submission.csv').read_bytes()
    record = {'same_full_submission_bytes': same, 'method': request['method'],
              'traced': {'path': str(traced), **file_record(traced)},
              'without_trace': {'path': str(output / 'submission.csv'), **file_record(output / 'submission.csv')},
              'request': {'path': str(Path(args.request).resolve()), **file_record(args.request)},
              'scope': 'same two measured development molecules; private caches; no judge labels'}
    atomic_json(output / 'comparison.json', record)
    print(json.dumps(record, indent=2))
    if not same:
        raise ValueError('trace changes full submitted bytes')


if __name__ == '__main__':
    main()
