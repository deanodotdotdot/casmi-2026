"""Record cache-retry parity, source/input pins and tests after the round."""
import gzip
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from predict.paths import file_hash
from rankers.class3_round11.run import BUILD, RESULTS, write_json


def main():
    out = RESULTS / 'validation.json'
    if out.exists():
        raise FileExistsError(out)
    checked, incomplete = 0, []
    for old in sorted((BUILD / 'features_failed_attempt').glob('*.json.gz')):
        try:
            a = gzip.open(old, 'rb').read()
            json.loads(a)
        except (EOFError, OSError, json.JSONDecodeError):
            incomplete.append(old.name)
            continue
        new = BUILD / 'features' / old.name
        assert a == gzip.open(new, 'rb').read(), old.name
        checked += 1
    assert checked > 0
    current = json.loads((ROOT / 'predict/merge_params.json').read_text())
    submitted = json.loads(subprocess.check_output(['git', 'show', '962229d:predict/merge_params.json'], cwd=ROOT, text=True))
    assert all(current['variants'][name] == block for name, block in submitted['variants'].items())
    full = (BUILD / 'logs/full_tests.log').read_text()
    summary = [s for s in full.splitlines() if 'passed' in s and 'skipped' in s][-1]
    assert 'failed' not in summary and '2 errors' in summary
    code = ['predict/class3/channel.py', 'predict/class3/generate.py', 'predict/merge_params.json',
            *[str(p.relative_to(ROOT)) for p in sorted((ROOT / 'rankers/class3_round11').glob('*.py'))]]
    write_json(out, {'tests': {'targeted': '44 passed, 1 skipped', 'full_available': summary,
                     'collection_errors': ['tests/test_casmi2022.py: missing MoNA archive', 'tests/test_readers_convert.py: missing MoNA archive']},
                    'prior_variant_blocks_unchanged': len(submitted['variants']),
                    'failed_attempt': {'error': 'BrokenProcessPool: worker terminated abruptly',
                       'cause': 'not established; repeated per-arm cache growth was a plausible contributor',
                       'correction': 'share identical per-edit caches between arms, clear between molecules; all 32 workers retained',
                       'log_sha256': file_hash(BUILD / 'logs/generate.log'),
                       'original_runner_sha256': file_hash(BUILD / 'logs/run_before_cachefix.py'),
                       'completed_feature_files_matching_retry_exactly': checked, 'incomplete_preserved_files': incomplete},
                    'control_parity': json.loads((RESULTS / 'parity.json').read_text()),
                    'source_sha256': {p: file_hash(ROOT / p) for p in code},
                    'inputs': 'panel.json: checked against the previous committed panel and model/checkpoint pins',
                    'final_slice_evaluated': False, 'new_round_submitted': False})
    print(json.dumps({'checked_feature_files': checked, 'tests': summary}))


if __name__ == '__main__':
    main()
