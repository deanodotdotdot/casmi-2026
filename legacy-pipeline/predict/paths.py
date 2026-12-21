"""Explicit read/write roots for migrated experiment producers.

Unset environment preserves historical commands. A lab run never falls back to shared caches.
"""
from __future__ import annotations
import hashlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def active() -> bool:
    return bool(os.environ.get('MASS_SPEC_RUN'))


def input_path(relative: str | Path) -> Path:
    return Path(os.environ.get('MASS_SPEC_INPUT_ROOT', ROOT)) / relative


def output_path(relative: str | Path) -> Path:
    root = Path(os.environ.get('MASS_SPEC_RUN', ROOT)).resolve()
    relative = Path(relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('output path must be relative and stay inside experiment')
    target = root / relative
    if active() and not target.resolve().is_relative_to(root):
        raise ValueError(f'output escapes experiment through a symlink: {target}')
    return target


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


_MANIFEST: dict = {}  # the manifest's inputs, read once per process


def manifest_inputs() -> dict:
    """The input identities of the running lab workspace's manifest (labtools.artifacts.prepare), or {} without one.

    The parent process hashed these inputs when it prepared the workspace and verifies them again once the producer
    exits, so a cache key can use the recorded hash instead of re-reading a multi-GB file.
    """
    import json
    if not active():
        return {}
    path = Path(os.environ['MASS_SPEC_RUN']) / 'manifest.json'
    if not path.is_file():
        return {}
    key = (str(path), path.stat().st_mtime_ns)
    if _MANIFEST.get('key') != key:
        _MANIFEST.update(key=key, inputs=json.loads(path.read_text()).get('inputs', {}))
    return _MANIFEST['inputs']


def cache_path(relative, dependencies=(), signature='') -> Path:
    """Content-address a private cache by producer, dependencies and environment identity.

    Legacy calls keep their old filename; lab runs never reuse unmanifested shared caches. A dependency recorded in the
    workspace manifest contributes its recorded hash; any other dependency is hashed here.
    """
    path = output_path(relative)
    if not active():
        return path
    recorded = manifest_inputs()
    h = hashlib.sha256(signature.encode())
    h.update(os.environ.get('MASS_SPEC_IDENTITY', '').encode())
    for dep in dependencies:
        p = Path(dep).resolve()
        h.update(str(p).encode())
        h.update((recorded[str(p)]['sha256'] if str(p) in recorded else file_hash(p)).encode())
    return path.parent / h.hexdigest() / path.name


def snapshot_roots() -> list[str]:
    """The explicit published snapshot directories of this process (MASS_SPEC_SNAPSHOTS, a JSON list; unset or empty
    means none)."""
    import json
    roots = json.loads(os.environ.get('MASS_SPEC_SNAPSHOTS') or '[]')
    if os.environ.get('MASS_SPEC_SNAPSHOT'):  # original single-snapshot context
        roots.append(os.environ['MASS_SPEC_SNAPSHOT'])
    return roots


def snapshot_path(relative: str | Path) -> Path | None:
    """Resolve an explicit immutable input overlay; conflicting files are an error."""
    matches = [Path(root) / relative for root in snapshot_roots() if (Path(root) / relative).is_file()]
    if len(matches) > 1:
        raise ValueError(f'ambiguous snapshot input {relative}; use an explicit absolute path')
    return matches[0] if matches else None
