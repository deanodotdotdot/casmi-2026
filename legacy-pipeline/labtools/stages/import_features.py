"""Import reviewed legacy baseline pairings; never infer provenance from overlapping keys.

The binding is a present-day byte pin with historical sidecar evidence. It is NOT proof
that the historical scorer used these candidate bytes, assets, or training exclusions.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from labtools.artifacts import atomic_json, file_hash, identity
from labtools.stages.common import KEY, ids, table


def checked(path, record):
    path = Path(path)
    if not path.is_file() or path.stat().st_size != record['bytes'] or file_hash(path) != record['sha256']:
        raise ValueError(f'stale or missing pinned input: {path}')


def load_binding(inputs, binding_id):
    doc = json.loads(Path(inputs['bindings']).read_text())
    if doc.get('format') != 'legacy-baseline-bindings/v1' or doc.get('trust') != 'reviewed-current-byte-pairing':
        raise ValueError('unsupported legacy provenance; a reviewed byte pairing is required')
    binding = doc['bindings'][binding_id]
    for name in ('source_candidates', 'legacy_features', 'legacy_record'):
        checked(inputs[name], binding[name])
    record = json.loads(Path(inputs['legacy_record']).read_text())
    for field in ('scorer', 'version', 'table', 'columns', 'rows', 'molecules', 'conditions', 'fold', 'derived_from'):
        if record.get(field) != binding['record'].get(field):
            raise ValueError(f'legacy record differs from reviewed scope: {field}')
    if 'population_ids' in binding:
        checked(inputs['population_ids'], binding['population_ids'])
        if record.get('scope', {}).get('molecules_file') != binding['population_ids']['path']:
            raise ValueError('historical feature population differs from its pinned ID file')
    elif record.get('scope', {}).get('molecules_file'):
        raise ValueError('legacy feature population lacks a pinned ID file')
    top = record.get('scope', {}).get('top')
    derived = record.get('derived_from')
    if top is None and derived and record['table'].endswith(f"_top{binding['top']}"):
        if record['scorer'] != 'poolstruct' or derived.get('scorer') != 'poolprior' or 'derivation_source' not in binding:
            raise ValueError('unsupported historical feature derivation')
        checked(inputs['derivation_source'], binding['derivation_source'])
        import hashlib
        digest = hashlib.md5()
        with open(inputs['derivation_source'], 'rb') as stream:
            for block in iter(lambda: stream.read(1 << 20), b''):
                digest.update(block)
        if digest.hexdigest() != derived['md5']:
            raise ValueError('historical derivation source MD5 mismatch')
        top = binding['top']
    if record.get('limit') is not None or top != binding['top']:
        raise ValueError('legacy record has a different candidate scope')
    return binding, record


def import_frame(inputs, binding_id):
    binding, record = load_binding(inputs, binding_id)
    # Validate complete source scope using identity columns only, including excluded
    # molecules. Never deserialize held-out feature values merely to validate an import.
    source_keys = pd.read_parquet(inputs['source_candidates'], columns=KEY)
    feature_keys = pd.read_parquet(inputs['legacy_features'], columns=KEY)
    for frame in (source_keys, feature_keys):
        if frame[KEY].isna().any().any() or frame.duplicated(KEY).any():
            raise ValueError('duplicate or null source candidate identities')
        frame[KEY] = frame[KEY].astype(str)
    if 'population_ids' in binding:
        source_keys = source_keys[source_keys.molecule_id.isin(ids(inputs['population_ids']))]
    if 'scoring_molecule_ids' in binding:
        source_keys = source_keys[source_keys.molecule_id.isin(binding['scoring_molecule_ids'])]
    if len(feature_keys) != record['rows'] or feature_keys.molecule_id.nunique() != record['molecules']:
        raise ValueError('legacy row or molecule count disagrees with its record')
    if record.get('conditions') is not None and set(feature_keys.condition) != set(record['conditions']):
        raise ValueError('legacy conditions disagree with its record')
    if set(pq.read_schema(inputs['legacy_features']).names) != set(KEY + record['columns']):
        raise ValueError('legacy feature columns disagree with its record')
    source_index = pd.MultiIndex.from_frame(source_keys)
    feature_index = pd.MultiIndex.from_frame(feature_keys)
    if len(source_index) != len(feature_index) or not source_index.isin(feature_index).all():
        raise ValueError('legacy feature keys do not exactly cover the pinned candidate scope')
    target = table(inputs['candidates'])
    population = sorted(set(target.molecule_id))
    if 'scoring_molecule_ids' in binding and not set(population) <= set(binding['scoring_molecule_ids']):
        raise ValueError('target includes molecules outside this source fold')
    original = pd.read_parquet(inputs['source_candidates'], filters=[('molecule_id', 'in', population)])
    # Target may only select whole molecules; no position, tier, candidate-set, or
    # base-feature change can be disguised by re-binding a legacy feature block.
    original[KEY] = original[KEY].astype(str)
    try:
        pd.testing.assert_frame_equal(target.reset_index(drop=True), original.reset_index(drop=True), check_dtype=False, check_exact=True)
    except AssertionError as exc:
        raise ValueError('target candidates are not an unchanged whole-molecule subset of the pinned source') from exc
    values = pd.read_parquet(inputs['legacy_features'], filters=[('molecule_id', 'in', population)])
    values[KEY] = values[KEY].astype(str)
    result = target[KEY].merge(values, on=KEY, how='left', sort=False, validate='one_to_one', indicator=True)
    if (result.pop('_merge') != 'both').any():
        raise ValueError('legacy feature block is missing target rows')
    if set(record['columns']) & set(target.columns):
        raise ValueError('legacy feature columns collide with candidate columns')
    if 'derivation_source' in binding:
        columns = {f"poolprior_{c.removeprefix('poolstruct_')}": c for c in record['columns']}
        parent = pd.read_parquet(inputs['derivation_source'], columns=KEY + list(columns),
                                 filters=[('molecule_id', 'in', population)]).rename(columns=columns)
        parent[KEY] = parent[KEY].astype(str)
        parent = target[KEY].merge(parent, on=KEY, how='left', sort=False, validate='one_to_one')
        try:
            pd.testing.assert_frame_equal(result, parent, check_dtype=False, check_exact=True)
        except AssertionError as exc:
            raise ValueError('derived features do not equal their pinned source column projection') from exc
    if np.isinf(result[record['columns']].to_numpy(float)).any():
        raise ValueError('infinite legacy features')
    return result, {
        'format': 'legacy-feature-import/v1', 'binding_id': binding_id,
        'binding_sha256': identity(binding), 'bindings_sha256': file_hash(inputs['bindings']),
        'candidates_sha256': file_hash(inputs['candidates']),
        'source_candidates_sha256': binding['source_candidates']['sha256'],
        'source_features_sha256': binding['legacy_features']['sha256'],
        'legacy_record_sha256': binding['legacy_record']['sha256'],
        'trust': 'reviewed-current-byte-pairing',
        'historical_execution_reproduced': False,
        'rows': len(result), 'molecule_ids': population,
        'checks': ['pinned bytes', 'historical sidecar scope', 'exact complete source keys',
                   'unchanged whole-molecule target subset', 'complete target keys', 'finite-or-NaN features'] +
                  (['historical derivation MD5', 'exact derived column projection'] if 'derivation_source' in binding else []),
    }


def write_features(frame, destination, candidate_hash, provenance):
    tab = pa.Table.from_pandas(frame, preserve_index=False)
    metadata = dict(tab.schema.metadata or {})
    metadata[b'lab.candidates_sha256'] = candidate_hash.encode()
    metadata[b'lab.import_provenance'] = json.dumps(provenance, sort_keys=True).encode()
    pq.write_table(tab.replace_schema_metadata(metadata), destination)


def run(request):
    if set(request['parameters']) != {'binding_id'}:
        raise ValueError('legacy import requires only binding_id')
    frame, provenance = import_frame(request['inputs'], request['parameters']['binding_id'])
    write_features(frame, request['outputs']['features'], provenance['candidates_sha256'], provenance)
    if 'provenance' in request['outputs']:
        provenance['features_sha256'] = file_hash(request['outputs']['features'])
        atomic_json(request['outputs']['provenance'], provenance)
