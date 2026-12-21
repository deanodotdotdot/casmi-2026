"""Graph producers for explicit molecule requests and reusable representations."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from labtools.artifacts import atomic_json, identity
from labtools.stages.common import params
from .providers import Computer, glacier_request, recipe
from .store import Bundle, CONTRACT, Store, write_bundle


def run(request):
    p = params(request, ('kind',), ('object_store',))
    if request['contracts'] != {'representations': CONTRACT}:
        raise ValueError(f'output must be representations: {CONTRACT}')
    inputs = request['inputs']
    if set(inputs) - {'requests', 'checkpoint', 'fingerprints', 'prior'} or 'requests' not in inputs:
        raise ValueError('representations require requests and explicit checkpoint/fingerprints when applicable')
    kind = p['kind']
    provenance = recipe(kind, inputs.get('checkpoint'))
    fps = Bundle(inputs['fingerprints']) if 'fingerprints' in inputs else None
    if kind == 'ranker-embeddings':
        if fps is None:
            raise ValueError('ranker embeddings require a fingerprint artifact')
        fps.require_recipe(recipe('ranker-fingerprints'))
    elif fps is not None:
        raise ValueError('only ranker embeddings consume fingerprint artifacts')
    rows = pd.read_parquet(inputs['requests'])
    if kind == 'glacier':
        if set(rows) != {'smiles', 'adduct', 'energy'}:
            raise ValueError('GLACIER requests require smiles, adduct, energy only')
        units = [glacier_request(r.smiles, r.adduct, r.energy) for r in rows.itertuples(index=False)]
    elif kind == 'ranker-embeddings':
        if set(rows) != {'batch', 'position', 'smiles'} or rows[['batch', 'position']].duplicated().any():
            raise ValueError('embedding requests require explicit batch, position and smiles')
        units = []
        for _, group in rows.groupby('batch', sort=False):
            group = group.sort_values('position', kind='stable')
            if group.position.tolist() != list(range(len(group))) or len(group) > 4096:
                raise ValueError('each numerical embedding batch must have positions 0..N-1 and at most 4096 rows')
            units.append({'smiles': group.smiles.tolist()})
    else:
        if set(rows) != {'smiles'}:
            raise ValueError('fingerprint requests require smiles only')
        units = [{'smiles': s} for s in rows.smiles]
    if any(not isinstance(s, str) for u in units for s in (u['smiles'] if isinstance(u['smiles'], list) else [u['smiles']])):
        raise ValueError('SMILES must be exact strings')
    units = {identity(u): u for u in units}
    prior = Bundle(inputs['prior']) if 'prior' in inputs else None
    if prior is not None:
        prior.require_recipe(provenance)
    # A locator affects the outer stage recipe but never the molecular object identity.
    # Explicit external stores are mutable local memoization stores, never data roots.
    configured = request.get('stores', {}).get('representations')
    store_path = Path(p.get('object_store') or configured or Path(request['workspace']) / 'representations-store').resolve()
    input_root = Path(request['input_root']).resolve()
    if (input_root != Path(__file__).resolve().parents[2] and store_path.is_relative_to(input_root)
            and (not configured or store_path != Path(configured).resolve())):
        raise ValueError('shared input-root is read-only; use a separate representation object store')
    store = Store(store_path)
    compute = Computer(kind, inputs.get('checkpoint'), fps, provenance['model_sha256'])
    entries, counts = [], {'computed': 0, 'reused': 0, 'prior': 0}
    from .store import item_id
    for unit in units.values():
        key = item_id(provenance, unit)
        if prior is not None and key in prior.entries:
            entries.append(prior.entries[key])
            counts['prior'] += 1
        else:
            row, hit = store.resolve(provenance, unit, compute)
            entries.append(row)
            counts['reused' if hit else 'computed'] += 1
    if recipe(kind, inputs.get('checkpoint')) != provenance:
        raise ValueError('representation inputs or implementation changed during computation')
    write_bundle(request['outputs']['representations'], provenance, entries)
    # Work accounting is deliberately outside the immutable numerical artifact.
    counts.update(kind=kind, unit='numerical-batch' if kind == 'ranker-embeddings' else 'molecule',
                  recipe_sha256=identity(provenance))
    atomic_json(Path(request['workspace']) / 'representation-work.json', counts)
    return counts


def requests(request):
    """Derive only the required requests, using the existing GLACIER scope rules."""
    p = params(request, ('kind',), ('top_positions',))
    inputs = request['inputs']
    from labtools.stages.common import table
    import pyarrow.parquet as pq
    candidates = table(inputs['candidates']).sort_values(['condition', 'molecule_id', 'position'], kind='stable')
    schema = pq.read_schema(inputs['structures'])
    key = 'candidate_key' if 'candidate_key' in schema.names else 'molecule_key'
    structures = pd.read_parquet(inputs['structures'], columns=[key, 'smiles'],
                                 filters=[(key, 'in', sorted(set(candidates.candidate_key)))]).drop_duplicates()
    if structures[key].duplicated().any() or structures.smiles.isna().any():
        raise ValueError('ambiguous or missing structures')
    smiles = dict(zip(structures[key].astype(str), structures.smiles))
    if not set(candidates.candidate_key) <= smiles.keys():
        raise ValueError('missing candidate structures')
    if p['kind'] != 'glacier':
        if p['kind'] not in ('mist-fingerprints', 'ranker-fingerprints'):
            raise ValueError('embedding requests need explicit numerical batch membership')
        out = pd.DataFrame({'smiles': sorted(set(smiles.values()))})
    else:
        from predict.scorers import MoleculeInput
        from predict.scorers.glacier._scorer import GlacierScorer, measured_spectra
        rows = pd.read_parquet(inputs['queries'], filters=[('molecule_id', 'in', sorted(set(candidates.molecule_id)))])
        rows['molecule_id'] = rows.molecule_id.astype(str)
        groups = {m: g for m, g in rows.groupby('molecule_id', sort=False)}
        scorer, units = GlacierScorer(), {}
        for (_, mid), group in candidates.groupby(['condition', 'molecule_id'], sort=False):
            if mid not in groups:
                raise ValueError(f'missing query {mid}')
            keys = group.candidate_key.tolist()
            m = MoleculeInput(mid, groups[mid], keys, [smiles[k] for k in keys])
            for i in scorer.chosen(m, p.get('top_positions', 40)):
                for spectrum in measured_spectra(m.rows):
                    unit = glacier_request(m.smiles[i], spectrum.adduct, spectrum.energy)
                    units[identity(unit)] = unit
        out = pd.DataFrame([units[k] for k in sorted(units)], columns=['smiles', 'adduct', 'energy'])
    if request['contracts'] != {'requests': 'representation-requests/v1'}:
        raise ValueError('output must be requests: representation-requests/v1')
    out.to_parquet(request['outputs']['requests'], index=False)
