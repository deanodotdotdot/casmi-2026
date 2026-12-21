"""Path-only continuation after the historical worktree disappeared.

The original producer code and input manifests remain immutable. This launcher
maps their paths in memory, verifies the original hashes for stage dependencies,
and records the mapping separately. Spawned workers repeat only the path setup.
"""
from __future__ import annotations
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
ORIGINAL = Path('/home/dean/mass-spec-c3-round10')
MIRROR = Path('/home/dean/mass-spec-dn15-manager/build/dn15_recovery/round10')


def resolved(path, mirror=MIRROR):
    path = Path(path)
    return mirror / path.relative_to(ORIGINAL) if path.is_relative_to(ORIGINAL) else path


def verified(path, expected, mirror=MIRROR):
    from predict.paths import file_hash
    actual_path = resolved(path, mirror)
    actual = file_hash(actual_path)
    assert actual == expected, (str(path), str(actual_path), 'original input hash mismatch')
    return {'original': str(path), 'resolved': str(actual_path), 'sha256': actual}


def configure_paths():
    from rankers.dn15_assembly import run
    run.PREVIOUS = MIRROR
    run.OLD = MIRROR / 'results/c3_followups'
    run.CFG['model'] = str(MIRROR / 'predict/class3/channel_c3.json')


def main(stage, arm):
    from predict.paths import file_hash
    from rankers.dn15_assembly import run
    manifest = json.loads((run.RESULTS / 'inputs.json').read_text())
    required = {
        'generate': ['build/c3_followups/jobs.parquet', 'build/c3_followups/analogues_class1.parquet',
                     'build/radius/analogues_deep.parquet', 'predict/class3/channel_c3.json'],
        'coverage': ['build/c3_followups/jobs.parquet', 'results/c3_followups/generation.csv', 'results/c3_followups/novelty.csv'],
        'features': ['build/c3_followups/jobs.parquet', 'build/c3_followups/analogues_class1.parquet',
                     'build/radius/analogues_deep.parquet', 'predict/class3/channel_c3.json'],
        'rank': ['build/c3_followups/jobs.parquet', 'predict/class3/channel_c3.json', 'predict/merge_params.json'],
        'read': ['build/c3_followups/jobs.parquet', 'results/c3_followups/class3_per_molecule.csv',
                 'results/c3_followups/cost_per_molecule.csv', 'results/c3_followups/novelty.csv'],
    }
    pins = manifest['pins']
    paths = list(pins) if stage == 'audit' else [str(ORIGINAL / p) for p in required[stage]]
    checked = [verified(path, pins[path]) for path in paths]
    record = {'created_utc': datetime.now(timezone.utc).isoformat(), 'stage': stage, 'arm': arm, 'inputs': checked,
              'original_manifest_sha256': file_hash(run.RESULTS / 'inputs.json'),
              'source': run.source_hashes(), 'original_pins_rewritten': False,
              'chemistry_or_budget_change': False}
    run.write_json(run.RESULTS / arm / f'recovery_{stage}.json', record)
    if stage in ('generate', 'coverage'):
        getattr(run, stage)(arm)
    elif stage == 'audit':
        from rankers.dn15_assembly import audit
        audit.file_hash = lambda p: file_hash(resolved(p))
        audit.main(arm)
    else:
        from rankers.dn15_assembly import score
        getattr(score, stage)(arm)


# Spawn executes this launcher as __mp_main__ before importing worker functions.
# This setup loads no input table and does not change the generator's source.
if __name__ in ('__main__', '__mp_main__'):
    configure_paths()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('generate', 'coverage', 'features', 'rank', 'read', 'audit'))
    parser.add_argument('--arm', required=True, choices=('single_cut', 'brics_linker', 'scaffold_graft'))
    args = parser.parse_args()
    main(args.stage, args.arm)
