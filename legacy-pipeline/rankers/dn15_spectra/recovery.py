"""Path-only recovery of missing round10 inputs; original SHA256 pins stay fixed.

The manager reported the original worktree's disappearance on 2026-11-07.
Generation uses private prepared inputs and must continue with unchanged source.
This separate entry point runs subsequent stages against byte-verified mirrors.
"""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import argparse
from datetime import datetime, timezone
import json
from predict.paths import file_hash

ORIGINAL = Path('/home/dean/mass-spec-c3-round10')
MIRROR = Path('/home/dean/mass-spec-dn15-manager/build/dn15_recovery/round10')
RESULTS = ROOT / 'results/dn15/spectra'


def resolve_pinned(path, expected):
    """Resolve only a missing historical path; refuse changed existing bytes."""
    path = Path(path)
    actual = path
    if not path.is_file() and path.is_relative_to(ORIGINAL):
        actual = MIRROR / path.relative_to(ORIGINAL)
    if not actual.is_file():
        raise FileNotFoundError(f'Pinned input unavailable: {path}; mirror: {actual}')
    digest = file_hash(actual)
    if digest != expected:
        raise ValueError(f'Pinned input mismatch: {actual}; {digest} != {expected}')
    return actual


def install():
    """Validate all small historical stage inputs before rebinding module paths."""
    from rankers.dn15_spectra import run
    pins = json.loads((RESULTS / 'inputs.json').read_text())['inputs']
    rows = []
    for name, expected in pins.items():
        path = Path(name)
        if path.is_relative_to(ORIGINAL / 'results'):
            resolved = resolve_pinned(path, expected)
            rows.append({'original': name, 'resolved': str(resolved), 'sha256': expected})
    params = ORIGINAL / 'predict/merge_params.json'
    expected = json.loads((RESULTS / 'control/ranking_run.json').read_text())['historical_merge_params_sha256']
    resolved_params = resolve_pinned(params, expected)
    rows.append({'original': str(params), 'resolved': str(resolved_params), 'sha256': expected})
    validation = ORIGINAL / 'results/c3_followups/validation.json'
    # This tracked file existed at the assignment base; it is not newly blessed.
    expected = file_hash(ROOT / 'results/c3_followups/validation.json')
    resolved_validation = resolve_pinned(validation, expected)
    rows.append({'original': str(validation), 'resolved': str(resolved_validation), 'sha256': expected})
    historical = resolved_params.parents[1]
    assert all(Path(r['resolved']).is_relative_to(historical) for r in rows)
    run.PREVIOUS = historical
    run.OLD = historical / 'results/c3_followups'
    from rankers.dn15_spectra import scoring
    scoring.PREVIOUS = run.PREVIOUS
    scoring.OLD = run.OLD
    return rows


def main(stage, arm):
    from rankers.dn15_spectra import run, scoring
    rows = install()
    run.write_json(RESULTS / arm / f'path_recovery_{stage}.json', {
        'utc': datetime.now(timezone.utc).isoformat(), 'stage': stage, 'arm': arm,
        'files': rows, 'resolver_sha256': file_hash(__file__),
        'unchanged_generation_source': {n: file_hash(Path(__file__).parent / n)
                                        for n in ('generate.py', 'run.py')},
        'effect': 'Path-only recovery; no candidate, model, parameter, label, budget or input hash changes.'})
    if stage == 'evaluate':
        run.evaluate(arm)
    else:
        getattr(scoring, stage)(arm)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=('evaluate', 'features', 'rank', 'read', 'report'))
    ap.add_argument('arm', choices=('complement', 'loss_paths', 'consensus_core'))
    args = ap.parse_args()
    main(args.stage, args.arm)
