"""Explicit graph consumer of original-batch ranker structure embeddings.

Query vectors are explicit model-bound inputs, not silently regenerated spectrum
representations. This stage exposes the existing RankerScorer.scores arithmetic.
"""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from labtools.artifacts import file_hash
from labtools.stages.common import KEY, params, table
from .consumers import bind_ranker


def run(request):
    params(request)
    inputs = request['inputs']
    if set(inputs) != {'candidates', 'queries', 'batches', 'embeddings', 'checkpoint'}:
        raise ValueError('similarity requires candidates, queries, batches, embeddings and checkpoint')
    if request['contracts'] != {'features': 'features/v1'}:
        raise ValueError('similarity output must be features: features/v1')
    from predict.ranker import RankerScorer
    from ranker.model import PairModel
    df = table(inputs['candidates'])
    query_table = pq.read_table(inputs['queries'])
    if (query_table.schema.metadata or {}).get(b'lab.checkpoint_sha256') != file_hash(inputs['checkpoint']).encode():
        raise ValueError('query vectors lack the explicit ranker checkpoint identity')
    queries = query_table.to_pandas()
    if set(queries) != {'molecule_id', 'vector'} or queries.molecule_id.duplicated().any():
        raise ValueError('queries require one explicit vector per molecule_id')
    queries = dict(zip(queries.molecule_id.astype(str), queries.vector))
    batch_frame = pd.read_parquet(inputs['batches'])
    if set(batch_frame) != {'batch', 'position', 'candidate_key', 'smiles'}:
        raise ValueError('batch mapping requires batch, position, candidate_key and smiles')
    batches = []
    for _, group in batch_frame.groupby('batch', sort=False):
        group = group.sort_values('position', kind='stable')
        if group.position.tolist() != list(range(len(group))):
            raise ValueError('numerical batch positions must be 0..N-1')
        batches.append({'keys': group.candidate_key.astype(str).tolist(), 'smiles': group.smiles.tolist()})
    ranker = RankerScorer.__new__(RankerScorer)
    ranker.model, _ = PairModel.load(inputs['checkpoint'], 'cpu')
    ranker.device = 'cpu'
    bind_ranker(ranker, embeddings=inputs['embeddings'], checkpoint=inputs['checkpoint'], batches=batches)
    frames = []
    for (_, mid), group in df.groupby(['condition', 'molecule_id'], sort=False):
        if mid not in queries:
            raise ValueError(f'missing query vector: {mid}')
        query = np.asarray(queries[mid])
        if query.dtype != np.float32 or not np.isfinite(query).all():
            raise ValueError('query vectors must be finite float32')
        out = group[KEY].copy()
        out['representation_cos'] = ranker.scores(query[None], group.candidate_key.tolist())[0]
        frames.append(out)
    result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=KEY + ['representation_cos'])
    result = pa.Table.from_pandas(result, preserve_index=False)
    meta = dict(result.schema.metadata or {})
    meta[b'lab.candidates_sha256'] = file_hash(inputs['candidates']).encode()
    pq.write_table(result.replace_schema_metadata(meta), request['outputs']['features'])
