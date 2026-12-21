"""The serving Scorer interface over explicit candidate, query and visible-library inputs."""
import os
from pathlib import Path
import numpy as np
import pandas as pd

from .common import KEY, joined, params


def run(request):
    p = params(request, ('scorer',), ('processes', 'extra', 'assets', 'extra_inputs', 'representations'))
    inputs = request['inputs']
    # Asset lookup is restricted to explicit files mounted in this stage's private input tree.
    root = Path(request['workspace']) / 'inputs'
    root.mkdir()
    for relative, alias in p.get('assets', {}).items():
        rel = Path(relative)
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError('asset paths must be relative')
        dest = root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(Path(inputs[alias]).resolve())
    os.environ['MASS_SPEC_INPUT_ROOT'] = str(root)
    from predict.scorers import load, MoleculeInput, Context, check_output
    scorer = load(p['scorer'])
    if p.get('representations'):
        # Optional implementations are bound into the recipe by the planner. Loading
        # them here keeps unrelated score stages independent of representation code.
        from importlib import import_module
        import_module('labtools.representations').bind(
            scorer, {kind: inputs[alias] for kind, alias in p['representations'].items()})
    df = joined(inputs).sort_values(['condition', 'molecule_id', 'position'], kind='stable').reset_index(drop=True)
    queries = pd.read_parquet(inputs['queries'], filters=[('molecule_id', 'in', sorted(set(df.molecule_id)))])
    queries['molecule_id'] = queries['molecule_id'].astype(str)
    rows = {m: group for m, group in queries.groupby('molecule_id', sort=False)}
    missing = set(df.molecule_id) - rows.keys()
    if missing:
        raise ValueError(f'candidate queries missing: {sorted(missing)[:5]}')
    import pyarrow.parquet as pq
    schema = pq.read_schema(inputs['structures'])
    key = 'candidate_key' if 'candidate_key' in schema.names else 'molecule_key'
    structures = pd.read_parquet(inputs['structures'], columns=[key, 'smiles'],
                                 filters=[(key, 'in', sorted(set(df.candidate_key)))]).drop_duplicates()
    if structures[key].duplicated().any() or structures.smiles.isna().any():
        raise ValueError('ambiguous or missing candidate structures')
    smiles = dict(zip(structures[key].astype(str), structures.smiles))
    library, masks = None, None
    if scorer.uses_library:
        from predict.search import Library
        library = Library(inputs['library'])
        masks = pd.read_parquet(inputs['visibility'])
        if set(masks.columns) != {'condition', 'observation_key'} or masks.duplicated().any():
            raise ValueError('visibility must list unique allowed (condition, observation_key) pairs')
        if not set(masks.observation_key) <= set(library.observation_key):
            raise ValueError('visibility contains observations outside the bound library')
    extra = dict(p.get('extra', {}))
    extra.update({name: inputs[alias] for name, alias in p.get('extra_inputs', {}).items()})
    output = []
    if set(scorer.matrix_inputs) & {'is_answer', 'answer', 'label'}:
        raise ValueError('scorers may not consume answer labels')
    for cond, part in df.groupby('condition', sort=False):
        visible = None
        if library is not None:
            # Object-array np.isin uses repeated equality scans for these strings.
            # Match the benchmark's hash membership at linear library cost.
            allowed = set(masks.loc[masks.condition == cond, 'observation_key'])
            visible = np.fromiter((key in allowed for key in library.observation_key),
                                  dtype=bool, count=len(library.observation_key))
        ctx = Context('benchmark', library=library, visible=visible,
                      index=library.index(visible) if library is not None else None,
                      smiles_of=smiles.get, processes=p.get('processes', 4), key=cond, extra=extra)
        scorer.prepare(ctx)
        groups = list(part.groupby('molecule_id', sort=False))
        for start in range(0, len(groups), 64):
            batch, frames = [], []
            for mid, g in groups[start:start + 64]:
                keys = g.candidate_key.tolist()
                batch.append(MoleculeInput(mid, rows[mid], keys, [smiles[k] for k in keys],
                                          tier_b=g.tier_b.to_numpy(float) if 'tier_b' in g else None,
                                          matrix=g[list(scorer.matrix_inputs)].to_numpy(float) if scorer.matrix_inputs else None))
                frames.append(g[KEY])
            result = check_output(scorer, batch, scorer.score(batch, ctx))
            for m, frame in zip(batch, frames):
                values = np.asarray(result[m.molecule_id], dtype=np.float32)
                if np.isinf(values).any():
                    raise ValueError('infinite scorer values')
                out = frame.copy()
                out[list(scorer.columns)] = values
                output.append(out)
    result = pd.concat(output, ignore_index=True) if output else pd.DataFrame(columns=KEY + list(scorer.columns))
    from labtools.artifacts import file_hash
    import pyarrow as pa
    tab = pa.Table.from_pandas(result, preserve_index=False)
    metadata = dict(tab.schema.metadata or {})
    metadata[b'lab.candidates_sha256'] = file_hash(inputs['candidates']).encode()
    pq.write_table(tab.replace_schema_metadata(metadata), request['outputs']['features'])
