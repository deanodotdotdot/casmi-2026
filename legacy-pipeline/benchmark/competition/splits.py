"""Freeze source and chemical-family experiments before any fitting or scoring.

This is a grouping contract, not a certificate that a source is newly collected.
Source histories are bound inputs; absent histories are unknown, never fresh.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from labtools.artifacts import atomic_json, identity
from .contracts import file_record, metric_identity
from .metric import key_and_composition

SPLIT = 'competition-split/v1'
PARTITIONS = ('train', 'development', 'confirmation')
FAMILY_DEFINITION = 'RDKit Murcko scaffold without stereo; all acyclic molecules share one conservative block; v1'


def metric_keys(smiles):
    keys = sorted({key_and_composition(s.strip())[0] for s in str(smiles).split(';') if s.strip()} - {None, ''})
    if not keys:
        raise ValueError('split membership requires a valid metric identity')
    return keys


def family_of(smiles):
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    families = []
    for s in str(smiles).split(';'):
        mol = Chem.MolFromSmiles(s.strip())
        if mol is None:
            raise ValueError('invalid structure in family membership')
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        families.append('scaffold:' + scaffold if scaffold else 'acyclic:all')
    return sorted(set(families))


def family_clusters(rows):
    """Independent transitive components for overlapping accepted family tokens."""
    parents = list(range(len(rows)))
    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    seen = {}
    for i, row in enumerate(rows):
        for token in row['family_ids']:
            if token in seen:
                parents[root(i)] = root(seen[token])
            else:
                seen[token] = i
    tokens = {}
    for i, row in enumerate(rows):
        tokens.setdefault(root(i), set()).update(row['family_ids'])
    return {r['molecule_id']: 'family:' + identity(sorted(tokens[root(i)]))[:24] for i, r in enumerate(rows)}


def freeze(records, output, *, mode='joint', seed=0, fractions=(.7, .2, .1), source_history=None):
    """Records JSON: molecule_id, smiles, source, optional aliases/partition.

    All metric aliases are indivisible. `source` blocks whole sources, `family`
    blocks scaffold families, `joint` takes their transitive union. Requested
    partitions override hashing, but never permit a connected group to split.
    """
    output = Path(output)
    if output.exists():
        raise ValueError('frozen split already exists')
    if type(seed) is not int or mode not in ('source', 'family', 'joint') or len(fractions) != 3 or not all(math.isfinite(f) for f in fractions) or min(fractions) < 0 or abs(sum(fractions) - 1) > 1e-8:
        raise ValueError('invalid split grouping or fractions')
    raw = json.loads(Path(records).read_text())
    rows = raw['molecules'] if isinstance(raw, dict) else raw
    if not rows or len({r['molecule_id'] for r in rows}) != len(rows):
        raise ValueError('split requires unique nonempty molecule IDs')
    from .panels import ids_file, reject_excluded
    final = Path(__file__).resolve().parents[1] / 'frozen/final_slice_t1.txt'
    reject_excluded([r['molecule_id'] for r in rows], ids_file(final))
    history = json.loads(Path(source_history).read_text()) if source_history else {}
    # A past explored/trained source may never be certified fresh by repartitioning.
    dependencies = {str(Path(records).resolve()): file_record(records), str(final): file_record(final)}
    if source_history:
        dependencies[str(Path(source_history).resolve())] = file_record(source_history)
    out = []
    for r in rows:
        source = r.get('source')
        if not source or source in ('unknown', 'unverified'):
            raise ValueError('source blocking requires identified sources')
        status = history.get(source, {}).get('status', 'unknown')
        if status not in ('unknown', 'explored', 'trained', 'unseen-declared'):
            raise ValueError('unknown source-history status')
        out.append({'molecule_id': str(r['molecule_id']), 'source': source,
                    'metric_keys': metric_keys(r['smiles']), 'family_ids': family_of(r['smiles']),
                    'aliases': sorted(set(r.get('aliases', ())) | {str(r.get('molecule_key', r['molecule_id']))}),
                    'requested_partition': r.get('partition', r.get('split')), 'source_exposure': status})
    out.sort(key=lambda r: r['molecule_id'])
    family_groups = family_clusters(out)
    for row in out:
        row['family_cluster'] = family_groups[row['molecule_id']]
    parent = list(range(len(out)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union_tokens(kind, tokens):
        seen = {}
        for i, row in enumerate(out):
            for token in tokens(row):
                tag = kind + ':' + token
                if tag in seen:
                    parent[root(i)] = root(seen[tag])
                else:
                    seen[tag] = i
    union_tokens('identity', lambda r: r['metric_keys'] + r['aliases'] + [r['molecule_id']])
    # Identity cluster is independent of source/family experiment blocks.
    clusters = {}
    for i, row in enumerate(out):
        clusters.setdefault(root(i), set()).update(row['metric_keys'])
    units = {key: 'molecule:' + identity(sorted(keys))[:24] for key, keys in clusters.items()}
    for i, row in enumerate(out):
        row['population_unit'] = units[root(i)]
    if mode in ('source', 'joint'):
        union_tokens('source', lambda r: [r['source']])
    if mode in ('family', 'joint'):
        union_tokens('family', lambda r: r['family_ids'])
    groups = {}
    for i, row in enumerate(out):
        groups.setdefault(root(i), []).append(row)
    for members in groups.values():
        group = identity(sorted(r['molecule_id'] for r in members))
        requested = {r.pop('requested_partition') for r in members} - {None}
        if len(requested) > 1 or requested - set(PARTITIONS):
            raise ValueError('alias/source/family group crosses requested split partitions')
        x = int(identity([seed, group])[:16], 16) / 2**64
        partition = next(iter(requested)) if requested else PARTITIONS[0 if x < fractions[0] else 1 if x < sum(fractions[:2]) else 2]
        if partition == 'confirmation' and any(r['source_exposure'] in ('explored', 'trained') for r in members):
            raise ValueError('previously explored/trained sources cannot become fresh confirmation')
        for r in members:
            r.update(partition=partition, split_group=group,
                     confirmation_eligibility='unverified-source-history' if partition == 'confirmation' else 'not-confirmation')
    definition = {'mode': mode, 'seed': seed, 'fractions': list(fractions), 'family_definition': FAMILY_DEFINITION,
                  'family_distance': 'scaffold disjointness only; no claimed Tanimoto distance threshold',
                  'metric': metric_identity(), 'unknown_source_history': 'never confirmation-eligible'}
    doc = {'contract': SPLIT, 'definition': definition, 'molecules': out, 'inputs': dependencies,
           'disjoint_checks': disjoint_checks(out), 'frozen_before_fit': True}
    doc['identity'] = identity(doc)
    atomic_json(output, doc)
    return doc


def disjoint_checks(rows):
    result = {}
    for name, field in [('identity', 'metric_keys'), ('family', 'family_ids'), ('source', 'source')]:
        by = {p: {v for r in rows if r['partition'] == p for v in (r[field] if isinstance(r[field], list) else [r[field]])} for p in PARTITIONS}
        result[name] = all(not (by[a] & by[b]) for i, a in enumerate(PARTITIONS) for b in PARTITIONS[i + 1:])
    return result


def load_split(path):
    doc = json.loads(Path(path).read_text())
    payload = {k: v for k, v in doc.items() if k != 'identity'}
    if doc.get('contract') != SPLIT or identity(payload) != doc.get('identity'):
        raise ValueError('split content identity mismatch')
    if doc['definition']['metric'] != metric_identity() or doc['disjoint_checks'] != disjoint_checks(doc['molecules']):
        raise ValueError('split metric or grouping checks differ')
    return doc


class SplitGuard:
    """Resolve IDs, aliases and judge metric keys, with fail-closed unknowns."""
    def __init__(self, path):
        self.doc = load_split(path)
        self.rows = self.doc['molecules']
        self.lookup = {}
        for row in self.rows:
            for key in [row['molecule_id'], *row['aliases'], *row['metric_keys']]:
                self.lookup.setdefault(key, []).append(row)

    def partition(self, key, smiles=None):
        rows = [r for k in [str(key), *(metric_keys(smiles) if smiles else [])] for r in self.lookup.get(k, ())]
        parts = {r['partition'] for r in rows}
        if len(parts) != 1:
            raise ValueError(f'unknown or conflicting split identity: {key}')
        return next(iter(parts))

    def require(self, keys, partitions=('train',)):
        for key in set(keys):
            if self.partition(key) not in partitions:
                raise ValueError(f'heldout split exposure before fitting: {key}')

    def excluded_keys(self, allowed=('train',)):
        return {k for r in self.rows if r['partition'] not in allowed for k in [r['molecule_id'], *r['aliases'], *r['metric_keys']]}
