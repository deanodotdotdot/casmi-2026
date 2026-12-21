"""Path-only recovery of vanished historical inputs, with original SHA256 pins.

The original producer files and completed evidence are never rewritten. This
wrapper is used only for subsequent scoring/verification stages once every
required historical byte stream has been recovered exactly.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from predict.paths import file_hash
from rankers.dn15_search.run import PREVIOUS, RESULTS, CONTROL, write_json
from rankers.dn15_search.search import ARMS

MIRROR = Path('/home/dean/mass-spec-dn15-manager/build/dn15_recovery/round10')


def resolve(path, original=PREVIOUS, mirror=MIRROR):
    path = Path(path)
    if path.exists():
        return path
    try:
        relative = path.relative_to(original)
    except ValueError:
        return path
    return mirror / relative


def checked(path, expected, original=PREVIOUS, mirror=MIRROR):
    recovered = resolve(path, original, mirror)
    actual = file_hash(recovered)
    if actual != expected:
        raise ValueError(f'Historical input hash mismatch: {path} -> {recovered}')
    return {'original': str(path), 'resolved': str(recovered), 'sha256': actual}


def verify_pins():
    panel = json.loads((RESULTS / 'panel.json').read_text())
    return [checked(Path(path), digest) for path, digest in
            {**panel['inputs'], **panel['baseline_files'], **panel['exclusion_sha256']}.items()]


def main(stage, arm):
    pins = verify_pins()  # Missing probability archive must fail, never substitute.
    receipt = RESULTS / f'{arm or "all"}_{stage}_path_recovery.json'
    write_json(receipt, {'utc': datetime.now(timezone.utc).isoformat(),
                        'stage': stage, 'arm': arm, 'path_only': True,
                        'original_hashes_unchanged': True, 'resolved_inputs': pins,
                        'wrapper_sha256': file_hash(Path(__file__))})
    if stage in ('rank', 'read'):
        from rankers.dn15_search import score
        # score_one's spawned workers read only private candidate checkpoints,
        # cleaned query rows and the unchanged local pinned channel model.
        score.PREVIOUS = MIRROR if not PREVIOUS.exists() else PREVIOUS
        score.OLD = score.PREVIOUS / 'results/c3_followups'
        (score.rank if stage == 'rank' else score.read)(arm)
    else:
        from rankers.dn15_search import report
        report.file_hash = lambda path: file_hash(resolve(path))
        report.verify()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=('rank', 'read', 'verify'))
    ap.add_argument('--arm', choices=(CONTROL, *ARMS))
    args = ap.parse_args()
    if args.stage != 'verify' and args.arm is None:
        ap.error('--arm required for scoring')
    main(args.stage, args.arm)
