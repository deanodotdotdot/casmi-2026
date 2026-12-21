"""Immutable, verified per-computation objects; no candidate keys or pickle payloads."""
from __future__ import annotations

import base64
from pathlib import Path

import numpy as np

from labtools.artifacts import atomic_json, identity, locked, read_json

CONTRACT = 'molecular-representations/v1'


def encode(value):
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise ValueError('object arrays are not representation payloads')
        a = np.ascontiguousarray(value)
        return {'array': {'dtype': a.dtype.str, 'shape': list(a.shape),
                          'data': base64.b64encode(a.tobytes()).decode('ascii')}}
    if isinstance(value, tuple):
        return {'tuple': [encode(v) for v in value]}
    if isinstance(value, list):
        return [encode(v) for v in value]
    if isinstance(value, dict):
        return {k: encode(v) for k, v in value.items()}
    return value


def decode(value):
    if isinstance(value, dict) and set(value) == {'array'}:
        a = value['array']
        dtype = np.dtype(a['dtype'])
        if dtype.hasobject:
            raise ValueError('object array in representation')
        return np.frombuffer(base64.b64decode(a['data'], validate=True), dtype=dtype).reshape(a['shape']).copy()
    if isinstance(value, dict) and set(value) == {'tuple'}:
        return tuple(decode(v) for v in value['tuple'])
    if isinstance(value, list):
        return [decode(v) for v in value]
    if isinstance(value, dict):
        return {k: decode(v) for k, v in value.items()}
    return value


def item_id(recipe, request):
    return identity({'recipe': recipe, 'request': request})


def entry(recipe, request, value):
    payload = encode(value)
    return {'id': item_id(recipe, request), 'request': request, 'value': payload,
            'value_sha256': identity(payload)}


def verify_entry(recipe, row):
    if (set(row) != {'id', 'request', 'value', 'value_sha256'}
            or row['id'] != item_id(recipe, row['request'])
            or row['value_sha256'] != identity(row['value'])):
        raise ValueError('corrupt representation entry or incompatible identity')
    return decode(row['value'])


class Store:
    """One lock per numerical work unit. Corruption fails; it is never overwritten."""
    def __init__(self, root):
        self.root = Path(root)

    def resolve(self, recipe, request, compute):
        key = item_id(recipe, request)
        path = self.root / 'objects' / key[:2] / f'{key}.json'
        with locked(self.root / 'locks' / f'{key}.lock'):
            if path.exists():
                obj = read_json(path)
                if set(obj) != {'contract', 'recipe', 'entry'} or obj['contract'] != CONTRACT or obj['recipe'] != recipe:
                    raise ValueError('incompatible representation object')
                verify_entry(recipe, obj['entry'])
                return obj['entry'], True
            row = entry(recipe, request, compute(request))
            atomic_json(path, {'contract': CONTRACT, 'recipe': recipe, 'entry': row})
            path.chmod(0o444)
            return row, False


def write_bundle(path, recipe, entries):
    unique = {}
    for row in entries:
        verify_entry(recipe, row)
        if row['id'] in unique and unique[row['id']] != row:
            raise ValueError('conflicting representation entries')
        unique[row['id']] = row
    body = {'contract': CONTRACT, 'recipe': recipe, 'entries': [unique[k] for k in sorted(unique)]}
    atomic_json(path, {**body, 'sha256': identity(body)})


class Bundle:
    def __init__(self, path):
        doc = read_json(path)
        if set(doc) != {'contract', 'recipe', 'entries', 'sha256'} or doc['contract'] != CONTRACT:
            raise ValueError('a versioned molecular representation artifact is required; legacy caches have no verified lineage')
        body = {k: v for k, v in doc.items() if k != 'sha256'}
        if doc['sha256'] != identity(body):
            raise ValueError('corrupt representation bundle')
        self.recipe = doc['recipe']
        self.entries = {}
        for row in doc['entries']:
            verify_entry(self.recipe, row)
            if row['id'] in self.entries:
                raise ValueError('duplicate representation item')
            self.entries[row['id']] = row

    def require_recipe(self, expected):
        if self.recipe != expected:
            raise ValueError('representation identity differs: checkpoint, implementation, settings or numerical runtime')

    def get(self, request):
        key = item_id(self.recipe, request)
        if key not in self.entries:
            raise ValueError(f'missing representation item {key}; extend the representation stage before scoring')
        return verify_entry(self.recipe, self.entries[key])
