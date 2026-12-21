"""Exercise the actual bundle with cold/warm runs and a single ordering override.

Only development candidate ordering is computed. No suite or held-out score is read.
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from labtools.artifacts import atomic_json, file_hash, read_json
from labtools.bundles import locate
from labtools.stages.engine import execute, plan


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--bundle', default='champion-baseline')
    parser.add_argument('--store', default=str(ROOT / 'build/lab/bundle-reuse-store'))
    parser.add_argument('--output', default=str(ROOT / 'build/lab/bundle-reuse-check.json'))
    args = parser.parse_args()
    manifest = locate(args.bundle)
    base = read_json(ROOT / 'experiments/bundle-example.json')
    base['bundle'] = str(manifest)
    experiment = ROOT / 'build/lab/bundle-reuse-base.json'
    atomic_json(experiment, base)
    runs, reports = [], []
    for label in ('cold', 'warm'):
        run, report = execute(experiment, store=Path(args.store))
        runs.append(str(run))
        reports.append({'label': label, 'stages': report['stages']})
    if not all(s['action'] == 'reused' for s in reports[1]['stages']):
        raise AssertionError('warm graph did not fully reuse verified stage artifacts')
    base['name'] = 'bundle-poolstruct-column-override'
    base['overrides'] = {'predict_kept': {'parameters': {'higher_better': False}}}
    override = ROOT / 'build/lab/bundle-reuse-override.json'
    atomic_json(override, base)
    planned = plan(override, store=Path(args.store))
    if {s['name'] for s in planned['stages'] if s['status'] == 'run'} != {'predict_kept'}:
        raise AssertionError('one ordering override invalidated unrelated stages')
    run, report = execute(override, store=Path(args.store))
    runs.append(str(run))
    reports.append({'label': 'one-stage-override', 'stages': report['stages']})
    if {s['name'] for s in report['stages'] if s['action'] == 'executed'} != {'predict_kept'}:
        raise AssertionError('override executed more than its changed stage')
    result = {'format': 1, 'manifest': str(manifest), 'manifest_sha256': file_hash(manifest),
              'bundle_id': read_json(manifest)['id'], 'runs': runs, 'checks': reports,
              'final_slice_scored': False, 'suite_evaluated': False}
    atomic_json(args.output, result)
    print(args.output)


if __name__ == '__main__':
    main()
