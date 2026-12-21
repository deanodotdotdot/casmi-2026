"""Read shared legacy fixture data while every writable lab output stays private."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


if __name__ == '__main__':
    import argparse
    import json
    import subprocess
    import time
    import clean
    import pytest
    import benchmark.peak_hash as peak_hash

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-root', type=Path, default=ROOT)
    ap.add_argument('--output', type=Path, default=ROOT / 'build/lab/integration-check/result.json')
    args = ap.parse_args()
    inputs = args.input_root.resolve()
    peak_hash.TWINS = inputs / 'build/benchmark/peak_twins.parquet'
    peak_hash.COMBINED = inputs / 'build/clean/combined.parquet'
    clean.DATA = inputs / 'data'

    class Counts:
        def __init__(self):
            self.counts = {}

        def pytest_runtest_logreport(self, report):
            if report.when == 'call' or report.outcome in ('failed', 'skipped'):
                key = report.outcome
                self.counts[key] = self.counts.get(key, 0) + 1

    counts = Counts()
    start = time.monotonic()
    paths = ['tests', 'labtools/stage_tests', 'labtools/recipe_tests',
             'labtools/bundle_tests', 'labtools/representation_tests']
    code = pytest.main([*paths, '-q'], plugins=[counts])
    result = {'exit_code': int(code), 'counts': counts.counts,
              'seconds': time.monotonic() - start, 'paths': paths,
              'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
              'shared_read_only_inputs': str(inputs), 'python': sys.version}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    raise SystemExit(code)
