"""Verify historical generation and corrected evaluation against immutable Git blobs."""
from __future__ import annotations
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from predict.paths import file_hash
from rankers.dn15_assembly.run import RESULTS, write_json


def blob_hash(commit, name):
    raw = subprocess.check_output(['git', 'show', f'{commit}:rankers/dn15_assembly/{name}'], cwd=ROOT)
    return hashlib.sha256(raw).hexdigest()


def main(arm, producer, evaluator):
    dest = RESULTS / arm
    generated = json.loads((dest / 'generation_run.json').read_text())['source']
    launch = json.loads((dest / 'launch.json').read_text())['source']
    assert generated == launch
    for name, digest in generated.items():
        assert blob_hash(producer, name) == digest, (name, 'historical producer mismatch')
    evaluation = {n: blob_hash(evaluator, n) for n in ('run.py', 'score.py', 'audit.py', 'control.py')}
    for name, digest in evaluation.items():
        assert file_hash(Path(__file__).parent / name) == digest, (name, 'evaluation source differs')
    features = dest / 'feature_run.json'
    if features.exists():
        for name, digest in json.loads(features.read_text())['source'].items():
            assert blob_hash(evaluator, name) == digest, (name, 'feature source mismatch')
    changed = sorted(n for n in generated if blob_hash(evaluator, n) != generated[n])
    write_json(dest / 'stage_provenance.json', {'generation_producer_commit': producer, 'evaluation_commit': evaluator,
        'generation_manifest_verified_against_producer': True, 'evaluation_files_verified_against_commit': evaluation,
        'historical_files_differing_from_corrected_tree': changed,
        'generation_manifest_rewritten': False, 'chemistry_bytes_equal': generated['chemistry.py'] == blob_hash(evaluator, 'chemistry.py'),
        'runner_bytes_equal': generated['run.py'] == blob_hash(evaluator, 'run.py'),
        'note': 'Historical generation retains its own source pin. Corrected input isolation and verification use their separate immutable source.'})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm', required=True)
    p.add_argument('--producer', required=True)
    p.add_argument('--evaluator', required=True)
    a = p.parse_args()
    main(a.arm, a.producer, a.evaluator)
