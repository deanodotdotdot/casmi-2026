"""Read-only readiness checks and a small fixture-only contract suite."""
from __future__ import annotations

import importlib.metadata
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib

from .artifacts import file_hash, identity, read_json, environment_identity, source_identity
from .paths import ROOT


CHECK_TESTS = (
    'tests/test_rankers.py::test_load_contract',
    'tests/test_rankers.py::test_check_output_shapes',
    'tests/test_rankers.py::test_reranker_extra_columns',
    'tests/test_rankers.py::test_scorer_rows_are_cleaned_like_the_pipeline',
    'tests/test_lab_control.py::test_raw_input_parity_preserves_once_cleaned_nonidempotent_peaks',
    'tests/test_poolprior.py::test_retiered_row_gets_zero_evidence',
    'tests/test_poolprior.py::test_score_table_passes_the_tables_tier',
    'tests/test_poolprior.py::test_reranker_passes_the_rows_tier',
    'tests/test_hygiene.py::test_dedup_by_metric_key_and_its_table_mirror',
    'tests/test_lab.py::test_current_champion_and_s1_on_synthetic_top300_inputs',
)


def check(root=ROOT):
    env = {k: v for k, v in os.environ.items() if not k.startswith('MASS_SPEC_')}
    command = [sys.executable, '-m', 'pytest', '-q', *CHECK_TESTS]
    result = subprocess.run(command, cwd=root, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return {'format': 1, 'scope': 'contract and raw-input parity on synthetic fixtures; no training or held-out reads',
            'command': command, 'exit_code': result.returncode, 'output': result.stdout}


def environment_checks(root):
    checks = []
    def add(name, state, detail):
        checks.append({'name': name, 'status': state, 'detail': detail})
    try:
        from packaging.specifiers import SpecifierSet
        from packaging.version import Version
        project = tomllib.loads((root / 'pyproject.toml').read_text())
        lock = tomllib.loads((root / 'uv.lock').read_text())
        requirement = project['project']['requires-python']
        add('python', 'ok' if Version('.'.join(map(str, sys.version_info[:3]))) in SpecifierSet(requirement) else 'error',
            f'{sys.executable}: requires {requirement}')
        normalize = lambda name: re.sub(r'[-_.]+', '-', name).lower()
        versions = {}
        for package in lock['package']:
            if 'version' in package:
                versions.setdefault(normalize(package['name']), set()).add(Version(package['version']))
        required = project['project']['dependencies'] + ['pytest']
        for requirement in required:
            name = re.match(r'[A-Za-z0-9_.-]+', requirement)[0]
            try:
                installed = importlib.metadata.version(name)
                valid = Version(installed) in versions.get(normalize(name), set())
                add('package:' + name, 'ok' if valid else 'error', f'{installed}; must match uv.lock (run lab bootstrap)')
            except importlib.metadata.PackageNotFoundError:
                add('package:' + name, 'error', 'missing; run lab bootstrap')
    except (ImportError, OSError, ValueError, KeyError) as error:
        add('environment', 'error', f'{error}; run lab bootstrap')
    if 'PYTHONHASHSEED' in os.environ:
        add('PYTHONHASHSEED', 'error', 'unset this variable: lab children use python -I, which ignores it')
    if (root / 'build').is_symlink():
        add('build ownership', 'error', 'whole-build symlink; use --input-root and private build/lab/')
    if (root / '.venv').is_symlink():
        add('environment ownership', 'error', 'shared .venv symlink; lab bootstrap can detach it safely')
    return checks


def doctor(root=ROOT, input_root=None, champion_path=None, code_only=False, run=None):
    root = Path(root).resolve()
    inputs = Path(input_root or root).resolve()
    checks = environment_checks(root)
    def add(name, state, detail):
        checks.append({'name': name, 'status': state, 'detail': detail})
    def verify(name, path, expected):
        path = Path(path)
        if not path.is_file():
            add(name, 'error', f'missing: {path}')
        elif expected.get('bytes') is not None and path.stat().st_size != expected['bytes']:
            add(name, 'error', f'stale size: {path}; rebuild/recover the pinned artifact')
        elif file_hash(path) != expected['sha256']:
            add(name, 'error', f'hash mismatch: {path}; rebuild/recover the pinned artifact')
        else:
            add(name, 'ok', str(path))
    champion = None
    try:
        champion = read_json(champion_path or root / 'champion.json')
        if champion['format'] != 1:
            raise ValueError('unsupported champion format')
        for key in ('experiment', 'parameters', 'model'):
            rec = champion[key]
            verify('champion:' + key, root / rec['path'], rec)
        for key, rec in champion['environment'].items():
            verify('champion:' + key, root / rec['path'], rec)
        suite_rec = champion['evaluation']['suite']
        verify('evaluation:suite', root / suite_rec['path'], suite_rec)
        for rel, rec in champion['evaluation']['frozen'].items():
            verify('evaluation:' + rel, root / rel, rec)
        for rel, rec in champion['evaluation'].get('engine', {}).items():
            verify('evaluation engine:' + rel, root / rel, rec)
        for rec in [champion['data']['origin_record'], *champion['evidence']]:
            verify('evidence:' + rec['path'], root / rec['path'], rec)
        params = read_json(root / champion['parameters']['path'])
        experiment = read_json(root / champion['experiment']['path'])
        if experiment['method'] != champion['method'] or params['variants'][champion['method']]['rerank']['model'] != Path(champion['model']['path']).name:
            raise ValueError('champion method/model/experiment disagree')
        revision = champion['code']['git_commit']
        for directory, tree in champion['code']['trees'].items():
            actual = subprocess.check_output(['git', '-C', str(root), 'rev-parse', f'{revision}:{directory}'], text=True).strip()
            if actual != tree:
                raise ValueError(f'champion code tree mismatch: {directory}')
        from .champion import serving_changes
        different = serving_changes(root, revision, champion['code']['trees'])
        add('champion:code', 'warning' if different else 'ok',
            f'pinned {revision}; ' + ('working serving code differs; use the pinned revision to reproduce the baseline' if different else 'working serving code matches'))
        if identity(champion['data']['files']) != champion['data']['version']:
            raise ValueError('data version does not match its file manifest')
        if code_only:
            add('data', 'skipped', 'explicit --code-only; artifact readiness has not been checked')
        else:
            for rel, rec in champion['data']['files'].items():
                verify('data:' + rel, inputs / rel, rec)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        add('champion record', 'error', str(error))
    if run:
        try:
            manifest = read_json(Path(run) / 'manifest.json')
            for rel, sha in manifest['source']['files'].items():
                verify('run source:' + rel, root / rel, {'sha256': sha})
            if source_identity(root)['sha256'] != manifest['source']['sha256']:
                add('run source identity', 'error', 'source files were added, removed or changed since this run')
            for path, rec in manifest['inputs'].items():
                verify('run input:' + path, path, rec)
            if manifest['environment'] != environment_identity():
                add('run environment', 'error', 'current interpreter/packages/settings differ from the run manifest')
        except (OSError, ValueError, KeyError) as error:
            add('run manifest', 'error', str(error))
    return {'format': 1, 'status': 'failed' if any(c['status'] == 'error' for c in checks) else 'ready',
            'scope': 'code-only' if code_only else 'code-and-data',
            'champion': champion['id'] if champion else None, 'checks': checks}
