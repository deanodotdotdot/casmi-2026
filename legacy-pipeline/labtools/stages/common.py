"""Data checks shared by stage adapters; score joins preserve candidate row order."""
from pathlib import Path
import numpy as np
import pandas as pd

KEY = ['condition', 'molecule_id', 'candidate_key']


def table(path):
    df = pd.read_parquet(path)
    if not set(KEY) <= set(df):
        raise ValueError(f'missing candidate identity columns: {path}')
    for c in KEY:
        if df[c].isna().any():
            raise ValueError('null candidate identity')
        df[c] = df[c].astype(str)
    if df.duplicated(KEY).any():
        raise ValueError('duplicate candidate identities')
    if 'position' in df:
        pos = df['position'].to_numpy(float)
        if (not np.isfinite(pos).all() or (pos < 1).any() or (pos != np.floor(pos)).any()
                or df.duplicated(['condition', 'molecule_id', 'position']).any()):
            raise ValueError('invalid candidate positions')
    return df


def joined(inputs, name='candidates', prefix='features_'):
    from labtools.artifacts import file_hash
    import pyarrow.parquet as pq
    df = table(inputs[name])
    candidate_digest = None
    for key, path in inputs.items():
        if key.startswith(prefix):
            if candidate_digest is None:
                candidate_digest = file_hash(inputs[name])
            metadata = pq.read_metadata(path).metadata or {}
            if metadata.get(b'lab.candidates_sha256') != candidate_digest.encode():
                raise ValueError('feature block belongs to different candidates or lacks candidate provenance')
            block = table(path)
            if set(block.columns).difference(KEY) & set(df):
                raise ValueError('feature columns collide with candidate table')
            df = df.merge(block, on=KEY, how='left', validate='one_to_one', indicator=True, sort=False)
            if (df['_merge'] != 'both').any():
                raise ValueError('feature block is missing candidate rows; explicit NaN values are allowed')
            df = df.drop(columns='_merge')
    return df


def ids(path):
    return {s.split('#')[0].strip() for s in Path(path).read_text().splitlines() if s.split('#')[0].strip()}


def params(request, required=(), optional=()):
    p = request['parameters']
    if set(required) - p.keys() or p.keys() - set(required) - set(optional):
        raise ValueError(f'parameters require {required}, permit {optional}; received {list(p)}')
    return p
