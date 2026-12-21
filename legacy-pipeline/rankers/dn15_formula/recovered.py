"""Path-only recovery for historical files that disappeared during F1.

The original runner/generator bytes and manifest pins remain untouched. Spawned
workers import this entry point and receive the same path configuration, without
loading data at import. Only the parent verifies inputs and starts a stage.
"""
from pathlib import Path
import argparse
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rankers.dn15_formula import run as R

ORIGINAL = Path('/home/dean/mass-spec-c3-round10')
RECOVERED = R.BUILD / 'recovered_round10'


def resolve(path):
    path = Path(path)
    return RECOVERED / path.relative_to(ORIGINAL) if path.is_relative_to(ORIGINAL) else path


def install():
    R.PREVIOUS = RECOVERED
    R.OLD = RECOVERED / 'results/c3_followups'
    R.CFG = {**R.CFG, 'model': str(RECOVERED / 'predict/class3/channel_c3.json')}


def verify():
    panel = json.loads((R.RESULTS/'panel.json').read_text())
    for path, expected in {**panel['inputs'], **panel['reused_results']}.items():
        assert R.file_hash(resolve(path)) == expected, path
    for path, details in panel['exclusions'].items():
        assert R.file_hash(ROOT/path)==details['sha256'],path
    assert R.file_hash(R.BUILD/'generation_inputs.json.gz') == panel['generator_input_sha256']
    return {'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'original_manifest_sha256': R.file_hash(R.RESULTS/'panel.json'),
            'recovery_receipt_sha256': R.file_hash(R.RESULTS/'historical_input_recovery.json'),
            'wrapper_sha256': R.file_hash(Path(__file__)),
            'source_sha256': {str(p.relative_to(ROOT)): R.file_hash(p)
                              for p in Path(__file__).parent.glob('*.py')},
            'shared_evaluator_sha256': {p: R.file_hash(ROOT/p) for p in (
                'benchmark/scorer.py', 'benchmark/class3_radius/read1.py',
                'benchmark/class3_radius/core.py', 'benchmark/conditions.py',
                'predict/merge.py', 'predict/class3/channel.py', 'predict/class3/generate.py',
                'predict/scorers/frag2.py', 'rankers/class3/common.py',
                'rankers/class3_round10/run.py', 'rankers/class3_round11/run.py',
                'predict/scorers/analogue.py', 'predict/formula.py', 'pool/windows.py',
                'ranker/model.py', 'ranker/score.py', 'benchmark/aliases.py')},
            'all_original_input_hashes_match': True, 'path_only_recovery': True}


# Spawn repeats only these assignments, not the verification or a stage.
if __name__ in ('__main__', '__mp_main__'):
    install()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['generate','coverage','features','rank','read','report'])
    parser.add_argument('--arm', choices=[R.CONTROL,*R.ARMS])
    args = parser.parse_args()
    receipt = verify()
    output = R.RESULTS / (args.arm or '') / f'recovered_{args.stage}.json'
    R.write_json(output, receipt)
    if args.stage == 'report':
        from rankers.dn15_formula import report
        report.main()
    else:
        assert args.arm
        getattr(R, args.stage)(args.arm)


if __name__ == '__main__':
    main()
