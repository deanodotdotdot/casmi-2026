"""Content-bound bundles with relative payload paths, verifiable after relocation.

Provenance retains original source/model paths and byte hashes; identities bind
those declared locations without requiring them to exist when a bundle is judged.
"""
from __future__ import annotations

import json
from pathlib import Path

from labtools.artifacts import atomic_json, environment_identity, identity
from labtools.paths import file_hash

ROOT = Path(__file__).resolve().parents[2]
SERVING = 'competition-serving/v1'
JUDGE = 'competition-judge/v1'
PREDICTION = 'competition-prediction/v1'
EVALUATION = 'competition-evaluation/v1'
PANEL = 'competition-panel/v1'


def file_record(path):
    p = Path(path)
    return {'sha256': file_hash(p), 'bytes': p.stat().st_size}


def metric_identity():
    from rdkit import __version__
    source = json.loads((ROOT / 'benchmark/competition/organizer_source.json').read_text())
    return {'name': 'mrr@25-heavy-composition-tautomer-inchikey14', 'version': 1,
            'rdkit': __version__, 'scorer_sha256': file_hash(ROOT / 'benchmark/competition/metric.py'),
            'organizer_sha256': file_hash(ROOT / 'benchmark/competition/organizer.py'),
            'organizer_source': source,
            'format_sha256': file_hash(ROOT / 'predict/submission.py'),
            'organizer_parity': 'pinned-scoring-functions; differential fixtures required; not exhaustive proof'}


def safe_relative(value):
    p = Path(value)
    if not value or p.is_absolute() or '..' in p.parts or str(p) == '.':
        raise ValueError(f'not a bundle-relative path: {value}')
    return p


def seal(directory, document):
    """Write one immutable manifest after payloads exist. Existing manifests are never replaced."""
    directory = Path(directory)
    path = directory / 'manifest.json'
    if path.exists():
        raise ValueError(f'completed manifest already exists: {path}')
    doc = dict(document)
    doc['files'] = {p.relative_to(directory).as_posix(): file_record(p)
                    for p in sorted(directory.rglob('*')) if p.is_file()}
    doc['identity'] = identity(doc)
    atomic_json(path, doc)
    return doc


def load(directory, contract=None):
    directory = Path(directory)
    doc = json.loads((directory / 'manifest.json').read_text())
    digest = doc.pop('identity', None)
    if digest != identity(doc):
        raise ValueError(f'manifest identity mismatch: {directory}')
    doc['identity'] = digest
    if contract is not None and doc.get('contract') != contract:
        raise ValueError(f'expected {contract}: {directory}')
    files = {p.relative_to(directory).as_posix() for p in directory.rglob('*') if p.is_file()}
    if files != set(doc['files']) | {'manifest.json'}:
        raise ValueError(f'unmanifested or missing payload: {directory}')
    for name, expected in doc['files'].items():
        p = directory / safe_relative(name)
        if p.is_symlink() or not p.resolve().is_relative_to(directory.resolve()) or file_record(p) != expected:
            raise ValueError(f'payload identity mismatch: {name}')
    return doc


def source_identity():
    """Include dynamic scorers, generator edit/model JSON, and chemistry support code."""
    from labtools.stages.engine import source_files
    files = source_files('benchmark.competition.serving:run_worker',
                         ['benchmark/competition', 'predict', 'clean', 'ranker', 'pool'])
    return {'identity': identity(files), 'files': files}


def runtime_identity():
    """The stage engine uses the same package/version identity."""
    import rdkit
    env = environment_identity()
    contrib = Path(rdkit.__file__).parent / 'Contrib'
    # These are learned assets shipped inside RDKit, not ordinary package
    # version strings. Hash their actual bytes as well as the package version.
    env['installed_structure_priors'] = {name: file_record(contrib / name) for name in (
        'NP_Score/publicnp.model.gz', 'NP_Score/npscorer.py',
        'SA_Score/fpscores.pkl.gz', 'SA_Score/sascorer.py')}
    return env


def verify_unchanged(records):
    for path, record in records.items():
        if file_record(path) != record:
            raise ValueError(f'input changed during execution: {path}')
