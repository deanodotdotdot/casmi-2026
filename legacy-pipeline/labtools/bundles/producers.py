"""Small, explicit bundle producers for use in lab stage graphs."""
from pathlib import Path
import json
import shutil
from unittest.mock import patch

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from labtools.artifacts import atomic_json, file_hash
from labtools.stages.common import ids


def verified_snapshot(request):
    hashes = request['parameters'].get('sha256')
    if set(request['parameters']) != {'sha256'} or set(hashes) != set(request['inputs']) or set(hashes) != set(request['outputs']):
        raise ValueError('verified snapshot requires one expected SHA256 per named input/output')
    for name, source in request['inputs'].items():
        if file_hash(source) != hashes[name]:
            raise ValueError(f'stale bundle input: {name}')
        shutil.copyfile(source, request['outputs'][name])
        if file_hash(request['outputs'][name]) != hashes[name]:
            raise ValueError(f'bundle input changed while copying: {name}')


def visibility(request):
    """Execute the existing benchmark condition/twin implementation with explicit inputs."""
    from benchmark import conditions
    p = request['parameters']
    if set(p) != {'tier'} or p['tier'] not in (1, 2):
        raise ValueError('visibility requires tier 1 or tier 2')
    frozen = json.loads(Path(request['inputs']['frozen']).read_text())
    twins = pd.read_parquet(request['inputs']['twins'])
    twin_keys = frozenset(twins.loc[twins.tier == p['tier'], 'twin_observation_key'])
    library = pd.read_parquet(request['inputs']['library'], columns=['molecule_key', 'observation_key'])
    if library.observation_key.isna().any() or library.observation_key.duplicated().any():
        raise ValueError('library observation identities are not unique')
    pieces = []
    with patch.object(conditions, 'frozen', lambda tier: frozen), patch.object(conditions, 'twin_observation_keys', lambda tier: twin_keys):
        for condition in conditions.CONDITIONS:
            mask = conditions.library_mask(library.molecule_key, library.observation_key, p['tier'], condition)
            pieces.append(pd.DataFrame({'condition': condition, 'observation_key': library.loc[mask, 'observation_key']}))
    tab = pa.Table.from_pandas(pd.concat(pieces, ignore_index=True), preserve_index=False)
    metadata = dict(tab.schema.metadata or {})
    for alias in ('library', 'frozen', 'twins'):
        metadata[f'lab.{alias}_sha256'.encode()] = file_hash(request['inputs'][alias]).encode()
    pq.write_table(tab.replace_schema_metadata(metadata), request['outputs']['visibility'])


def check_folds(folds, input_root, source_candidates, frozen_t1, frozen_t2, final_ids):
    """Validate existing molecule groups and lists, retaining historical trust limits."""
    import hashlib
    root = Path(input_root)
    doc = json.loads(Path(folds).read_text())
    full_source = root / 'build/merge/rerank_t2.parquet'
    digest = hashlib.md5()
    with full_source.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    if digest.hexdigest() != doc['table_md5']:
        raise ValueError('historical folds are stale for their source candidate table')
    source_ids = set(pd.read_parquet(source_candidates, columns=['molecule_id']).molecule_id.astype(str))
    frozen_ids = set(json.loads(Path(frozen_t2).read_text())['molecules'])
    forbidden = set(json.loads(Path(frozen_t1).read_text())['molecules']) | ids(final_ids)
    scored = [str(m) for fold in doc['folds'].values() for m in fold]
    if len(scored) != len(set(scored)) or set(scored) != source_ids or not source_ids <= frozen_ids or source_ids & forbidden:
        raise ValueError('fold groups do not partition permitted tier2 candidates')
    records = []
    for k, testing in sorted(doc['folds'].items()):
        train = ids(root / f'build/rankers/hygiene/train_fold{k}.txt')
        test = ids(root / f'build/rankers/hygiene/test_fold{k}.txt')
        if test != set(testing) or train != source_ids - test:
            raise ValueError(f'fold {k} train/test lists disagree with the frozen partition')
        loss = json.loads((root / f'build/rankers/hygiene/frag2_losses_fold{k}.json').read_text())
        if f'train_fold{k}.txt' not in loss.get('fitted_on', ''):
            raise ValueError('historical loss-table declaration names a different training population')
        records.append({'fold': int(k), 'training_molecule_ids': sorted(train), 'scoring_molecule_ids': sorted(test)})
    return records
