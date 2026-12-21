"""Artifact-bound evidence admission for a new independent measured cohort.

Byte binding and consistency are executable; independence/authenticity remain a
review claim, never inferred from a provenance string or a small serving pool.
"""
import json
from pathlib import Path

from .contracts import file_record, load
from .splits import metric_keys


def verify_cohort(directory, enrollment, raw_source=None, *, expected_raw=None):
    if not directory:
        raise ValueError('naturally absent panel unavailable without artifact-bound cohort evidence')
    cohort = load(directory, 'competition-cohort/v1')
    root = Path(directory)
    required = {'measurements.json', 'source_history.json', 'reference_universes.json', 'structural_authentication.json'}
    if not required <= set(cohort['files']) or cohort.get('raw_source') != (file_record(raw_source) if raw_source else expected_raw):
        raise ValueError('cohort lacks bound measurements, source history, authentication or absence universes')
    measurements = {r['molecule_id']: r for r in json.loads((root / 'measurements.json').read_text())}
    history = json.loads((root / 'source_history.json').read_text())
    authentication = json.loads((root / 'structural_authentication.json').read_text())
    universes = json.loads((root / 'reference_universes.json').read_text())
    if not universes or not authentication.get('evidence_files'):
        raise ValueError('cohort needs materialized reference universes and authentication evidence files')
    for f in authentication['evidence_files']:
        if f not in cohort['files'] or f in required:
            raise ValueError('authentication references missing evidence payload')
    absent = set()
    for universe in universes:
        name = universe['metric_keys_file']
        if name not in cohort['files'] or not universe.get('source_artifact_sha256') or universe.get('scope') != 'complete-declared-reference':
            raise ValueError('absence universe must bind a complete declared reference artifact')
        absent |= set(json.loads((root / name).read_text()))
    for m in enrollment['molecules']:
        r = measurements.get(m['molecule_id'])
        if not r or sorted(r['raw_rows']) != sorted(m['raw_rows']) or sorted(r['metric_keys']) != metric_keys(m['smiles']):
            raise ValueError('cohort measurements differ from enrollment')
        h = history.get(m.get('source'), {})
        if h.get('status') != 'unseen-declared' or h.get('evidence_file') not in cohort['files']:
            raise ValueError('explored/trained/unknown sources cannot be independent confirmation')
        if set(r['metric_keys']) & absent:
            raise ValueError('cohort target occurs in a declared reference universe')
    return cohort
