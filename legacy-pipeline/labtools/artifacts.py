"""Content identities, exclusive runs and atomic immutable publication (stdlib only)."""
from __future__ import annotations
import contextlib
import fcntl
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .paths import ROOT, file_hash


def read_json(path):
    return json.loads(Path(path).read_text())


def canonical(doc):
    return json.dumps(doc, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def identity(doc):
    return hashlib.sha256(canonical(doc)).hexdigest()


def atomic_json(path, doc):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(canonical(doc) + b'\n')
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


@contextlib.contextmanager
def locked(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def source_identity(root=ROOT):
    """Working content, including uncommitted/untracked source, not just a Git commit label."""
    root = Path(root)
    paths = subprocess.check_output(['git', 'ls-files', '-z', '--cached', '--others', '--exclude-standard'], cwd=root).decode().split('\0')
    files = {}
    for rel in sorted(set(paths)):
        p = root / rel
        if p.is_file() and not rel.startswith(('data/', 'results/', 'docs/')) and (p.suffix in ('.py', '.json', '.toml', '.lock') or rel == 'lab' or rel.startswith('benchmark/frozen/')):
            files[rel] = file_hash(p)
    return {'sha256': identity(files), 'files': files,
            'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()}


HASH_SEED_IGNORED = 'PYTHONHASHSEED is ignored by lab processes (they run under python -I); unset it'


def environment_identity():
    """The runtime that affects results. PYTHON* variables are not part of it: every lab child runs with -I, which
    ignores them (labtools.cli rejects PYTHONHASHSEED rather than record a seed that is not applied)."""
    packages = sorted([d.metadata['Name'], d.version] for d in importlib.metadata.distributions() if d.metadata['Name'])
    return {'python': sys.version, 'platform': platform.platform(), 'packages': packages,
            'runtime_env': {k: v for k, v in sorted(os.environ.items()) if any(k.startswith(prefix) for prefix in ('OMP_', 'MKL_', 'OPENBLAS_', 'NUMBA_', 'TORCH_', 'GLACIER_', 'ICEBERG_')) and not k.endswith(('CACHE', 'CACHE_DIR')) or k in ('CUBLAS_WORKSPACE_CONFIG', 'CUDA_VISIBLE_DEVICES')},
            'lock_sha256': file_hash(ROOT / 'uv.lock'), 'pyproject_sha256': file_hash(ROOT / 'pyproject.toml')}


def file_identities(paths, known=None):
    """{resolved path: {sha256, bytes}}; `known` holds identities already computed in this process (each large input
    is hashed once when a workspace is prepared, then verified once when the run ends)."""
    known = known or {}
    out = {}
    for p in sorted({str(Path(p).resolve()) for p in paths}):
        out[p] = known[p] if p in known else {'sha256': file_hash(p), 'bytes': Path(p).stat().st_size}
    return out


def verify_files(records):
    for p, rec in records.items():
        if not Path(p).is_file() or file_hash(p) != rec['sha256']:
            raise ValueError(f'input changed during operation: {p}')


def prepare(experiment, input_root, inputs=(), suite=None, runs_root=None, known=None):
    name = experiment['name']
    if not re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_.-]*', name):
        raise ValueError('experiment name must be a safe single path component')
    input_root = Path(input_root).resolve()
    records = file_identities([Path(p) if Path(p).is_absolute() else input_root / p for p in inputs], known)
    from .control import assignment
    owner = assignment(ROOT, os.environ.get('MASS_SPEC_OWNER'))
    if (ROOT / 'champion.json').exists() and 'champion' not in owner:
        champion = read_json(ROOT / 'champion.json')
        owner['champion'] = {'id': champion['id'], 'method': champion['method'],
                             'sha256': file_hash(ROOT / 'champion.json'), 'code_revision': champion['code']['git_commit']}
    manifest = {'format': 1, 'experiment': experiment, 'suite': suite, 'source': source_identity(), 'assignment': owner,
                'environment': environment_identity(), 'inputs': records, 'input_root': str(input_root)}
    key = identity(manifest)
    root = Path(runs_root or os.environ.get('MASS_SPEC_RUNS_ROOT') or ROOT / 'build/lab').resolve() / name / key
    # A checkout may share read-only input files, never the writable build root.
    if (ROOT / 'build').is_symlink() and root.is_relative_to((ROOT / 'build').resolve()):
        raise ValueError('whole build symlink is unsupported; use --runs-root and --input-root')
    root.mkdir(parents=True, exist_ok=True)
    with locked(root / '.manifest.lock'):
        path = root / 'manifest.json'
        if path.exists() and read_json(path) != manifest:
            raise ValueError('workspace identity collision')
        atomic_json(path, manifest)
    return root, key, manifest


def run_environment(root, key, input_root):
    env = dict(os.environ)
    env.update(MASS_SPEC_RUN=str(root), MASS_SPEC_IDENTITY=key, MASS_SPEC_INPUT_ROOT=str(Path(input_root).resolve()),
               NUMBA_CACHE_DIR=str(root / 'cache/numba'), PYTHONPYCACHEPREFIX=str(root / 'cache/pycache'),
               GLACIER_SIM_CACHE=str(root / 'cache/glacier'), ICEBERG_SIM_CACHE=str(root / 'cache/iceberg'))
    return env


def tree_hashes(path):
    path = Path(path)
    out = {}
    for p in sorted(path.rglob('*')):
        if p.is_symlink():
            raise ValueError(f'published artifacts cannot contain symlinks: {p}')
        if p.is_file():
            out[str(p.relative_to(path))] = file_hash(p)
    return out


def producer_outputs(root):
    """Immutable products recorded on success; execution status, locks and logs are mutable."""
    return {p: h for p, h in tree_hashes(root).items()
            if p not in ('run.json', 'producer.log', 'job.json') and not Path(p).name.endswith('.lock')}


def verify_prepared(manifest):
    verify_files(manifest['inputs'])
    if source_identity()['sha256'] != manifest['source']['sha256']:
        raise ValueError('working source differs from prepared manifest')


def publish(source, store):
    """Hold the producer lock while deciding eligibility and taking a stable copy."""
    source = Path(source).resolve()
    guard = contextlib.nullcontext() if (source / 'result.json').exists() else locked(source / '.run.lock')
    with guard:
        return _publish_locked(source, store)


def _publish_locked(source, store):
    """Copy a completed evaluation into a hash directory; identical publishes are idempotent."""
    source, store = Path(source).resolve(), Path(store).resolve()
    if store.is_relative_to(source):
        raise ValueError('artifact store must be outside source')
    if (source / 'result.json').exists():
        result = read_json(source / 'result.json')
        completed = result.get('evaluation_status') == 'completed'
        manifest = read_json(source / 'manifest.json')
        if result.get('manifest_sha256') != identity(manifest):
            raise ValueError('evaluation manifest binding does not match')
    else:
        record = read_json(source / 'run.json') if (source / 'run.json').exists() else {}
        completed = record.get('status') == 'completed' and record.get('exit_code') == 0
        if completed and record.get('outputs') != producer_outputs(source):
            raise ValueError('producer outputs changed after completion')
    if not completed:
        raise ValueError('only completed evaluations or successful producer runs can be published')
    if not (source / 'manifest.json').exists():
        raise ValueError('publication requires the evaluation manifest')
    hashes = tree_hashes(source)
    key = identity(hashes)
    store.mkdir(parents=True, exist_ok=True)
    target = store / key
    with locked(store / '.publish.lock'):
        if target.exists():
            if tree_hashes(target) != hashes:
                raise ValueError('published content was modified')
            return target
        tmp = Path(tempfile.mkdtemp(prefix='.publishing-', dir=store))
        try:
            shutil.copytree(source, tmp, dirs_exist_ok=True)
            if tree_hashes(tmp) != hashes or tree_hashes(source) != hashes:
                raise ValueError('artifact changed during publication')
            for p in tmp.rglob('*'):
                p.chmod(0o555 if p.is_dir() else 0o444)
            tmp.chmod(0o555)
            os.replace(tmp, target)
        finally:
            if tmp.exists():
                tmp.chmod(0o755)
                for p in tmp.rglob('*'):
                    p.chmod(0o755 if p.is_dir() else 0o644)
                shutil.rmtree(tmp)
    return target


def bootstrap(shared_env=None):
    """Reuse an explicitly selected compatible interpreter, else create this checkout's own env."""
    if shared_env:
        env = Path(shared_env).resolve()
        other_root = env.parent
        if (other_root / 'uv.lock').exists() and all(file_hash(ROOT / p) == file_hash(other_root / p) for p in ('uv.lock', 'pyproject.toml')):
            python = env / 'bin/python'
            if python.exists():
                return python
    local_env = ROOT / '.venv'
    if local_env.is_symlink():
        local_env.unlink()  # detach only the link; never modify the shared target
    subprocess.run(['uv', 'sync', '--locked', '--project', str(ROOT)], check=True)
    return ROOT / '.venv/bin/python'


def verify_snapshot(path):
    path = Path(path).resolve()
    hashes = tree_hashes(path)
    if path.name != identity(hashes):
        raise ValueError('snapshot directory name does not match its content hash')
    return path
