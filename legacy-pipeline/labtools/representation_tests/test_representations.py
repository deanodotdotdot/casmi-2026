from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from labtools.representations import Bundle, Store, bind, bind_ranker, fingerprint_set
from labtools.representations.providers import Computer, recipe
from labtools.representations.stage import run
from labtools.representations.store import CONTRACT, item_id


def produce(tmp_path, name, kind, rows, *, store=None, **inputs):
    work = tmp_path / name
    work.mkdir()
    rows.to_parquet(work / 'requests.parquet', index=False)
    request = {'parameters': {'kind': kind, 'object_store': str(store or tmp_path / 'store')},
               'inputs': {'requests': str(work / 'requests.parquet'), **{k: str(v) for k, v in inputs.items()}},
               'outputs': {'representations': str(work / 'representations.json')},
               'contracts': {'representations': CONTRACT}, 'workspace': str(work), 'input_root': str(work / 'input')}
    stats = run(request)
    return work / 'representations.json', stats


def test_store_exact_atomic_corruption_and_identity(tmp_path):
    store, calls = Store(tmp_path), []
    r = {'checkpoint': 'a', 'runtime': 4, 'implementation': 1}
    q = {'smiles': 'CCO', 'adduct': '[M+H]+', 'energy': 35.0}
    a = np.array([0., -0., np.nextafter(1., 2.)], dtype=np.float64)

    def calculate(q):
        calls.append(q)
        return (a, None)

    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(lambda _: store.resolve(r, q, calculate), range(4)))
    assert len(calls) == 1
    assert sum(not hit for _, hit in rows) == 1
    from labtools.representations.store import verify_entry
    assert verify_entry(r, rows[0][0])[0].tobytes() == a.tobytes()
    for field in r:
        changed = {**r, field: 'different'}
        assert not store.resolve(changed, q, calculate)[1]
    for field, value in [('smiles', 'OCC'), ('adduct', '[M+Na]+'), ('energy', 36.)]:
        assert not store.resolve(r, {**q, field: value}, calculate)[1]
    path = tmp_path / 'objects' / item_id(r, q)[:2] / f'{item_id(r, q)}.json'
    path.chmod(0o644)
    path.write_text('{}')
    with pytest.raises(ValueError, match='incompatible'):
        store.resolve(r, q, calculate)


def test_fingerprints_overlap_failures_smiles_identity_and_consumer(tmp_path):
    a, cold = produce(tmp_path, 'cold', 'ranker-fingerprints', pd.DataFrame({'smiles': ['CCO', 'COC', 'bad smiles']}))
    b, warm = produce(tmp_path, 'warm', 'ranker-fingerprints', pd.DataFrame({'smiles': ['COC', 'CCO', 'bad smiles']}))
    assert a.read_bytes() == b.read_bytes()
    assert cold['computed'] == 3 and warm['reused'] == 3 and warm['computed'] == 0
    c, partial = produce(tmp_path, 'partial', 'ranker-fingerprints', pd.DataFrame({'smiles': ['CCO', 'OCC']}))
    assert partial['computed'] == 1 and partial['reused'] == 1
    from ranker.structures import FingerprintSet
    mapping = {'new-key': 'CCO', 'other': 'COC', 'invalid': 'bad smiles'}
    expected = FingerprintSet.compute(list(mapping), list(mapping.values()))
    got = fingerprint_set(a, mapping)
    for field in ['offsets', 'idx', 'cnt', 'mass']:
        np.testing.assert_array_equal(getattr(got, field), getattr(expected, field))
    assert got.failures == expected.failures
    with pytest.raises(ValueError, match='missing representation'):
        fingerprint_set(a, {'new-key': 'CCCC'})
    assert Bundle(c).get({'smiles': 'CCO'})[0].dtype == np.uint16


def test_mist_artifact_is_used_for_scoring(tmp_path, monkeypatch):
    from predict.scorers.mist import MistScorer
    from predict.scorers import MoleculeInput
    path, _ = produce(tmp_path, 'mist', 'mist-fingerprints', pd.DataFrame({'smiles': ['CCO', 'COC']}))
    raw, cached = MistScorer(), MistScorer()
    for s in (raw, cached):
        s.spectra = lambda rows: [('spectrum',)]
        s.predict = lambda spectra, formula: (np.linspace(.1, .9, 4096), 3., -2., np.arange(4096) * .001,
                                             np.ones(4096, bool), .75)
    m = MoleculeInput('query', None, ['a', 'b'], ['CCO', 'COC'])
    expected = raw.score_molecule(m)
    bind(cached, {'mist-fingerprints': path})
    monkeypatch.setattr('predict.scorers.mist.featurize.fingerprint', lambda _: pytest.fail('must use artifact'))
    np.testing.assert_array_equal(cached.score_molecule(m), expected)


@pytest.fixture
def fake_glacier(tmp_path, monkeypatch):
    import predict.scorers.glacier as glacier
    ck = tmp_path / 'input/build/rankers/glacier/kaggle_dataset/glacier_msg.ckpt'
    ck.parent.mkdir(parents=True)
    ck.write_bytes(b'checkpoint version one')
    monkeypatch.setenv('MASS_SPEC_INPUT_ROOT', str(tmp_path / 'input'))
    monkeypatch.delenv('GLACIER_WORKERS', raising=False)
    calls = []
    monkeypatch.setattr(glacier, 'load', lambda *a, **kw: object())

    def simulate(model, smiles, energies, adduct='[M+H]+', instrument='QTOF', batch_size=1, device='cpu'):
        calls.extend(smiles)
        return [SimpleNamespace(mz=np.array([15., 30., 31.]), intensity=np.array([.1, .2, .3]) * (1 + len(s) / 10)) for s in smiles]

    monkeypatch.setattr(glacier, 'simulate', simulate)
    return ck, calls


def test_glacier_cold_warm_overlap_consumer_and_weight_invalidation(tmp_path, fake_glacier):
    from predict.scorers.glacier._scorer import GlacierScorer
    from predict.scorers import Context, MoleculeInput
    ck, calls = fake_glacier
    req = pd.DataFrame({'smiles': ['CCO', 'COC'], 'adduct': '[M+H]+', 'energy': 35.})
    a, cold = produce(tmp_path, 'g1', 'glacier', req, checkpoint=ck)
    b, warm = produce(tmp_path, 'g2', 'glacier', req, checkpoint=ck)
    assert a.read_bytes() == b.read_bytes() and len(calls) == 2
    extended = pd.concat([req, pd.DataFrame({'smiles': ['OCC'], 'adduct': '[M+H]+', 'energy': 35.})])
    c, partial = produce(tmp_path, 'g3', 'glacier', extended, checkpoint=ck)
    assert partial['computed'] == 1 and partial['reused'] == 2 and len(calls) == 3
    rows = pd.DataFrame({'ms2_mzs': [[15., 30., 31.]], 'ms2_normalized_intensities': [[.1, .2, .3]],
                         'precursor_mz': [47.], 'adduct': ['[M+H]+']})
    m = MoleculeInput('query', rows, ['a', 'b', 'c'], extended.smiles.tolist())
    ctx = Context('benchmark', processes=4, log=lambda _: None)
    raw = GlacierScorer()
    raw.model, raw.device, raw.cache_dir = object(), 'cpu', tmp_path / 'legacy'
    expected = raw.score([m], ctx)['query']
    n = len(calls)
    cached = bind(GlacierScorer(), {'glacier': c})
    cached.prepare(ctx)
    np.testing.assert_array_equal(cached.score([m], ctx)['query'], expected)
    assert len(calls) == n
    with pytest.raises(ValueError, match='missing representation'):
        cached.simulate([('CCCO', '[M+H]+', 35.)])
    ck.write_bytes(b'checkpoint version two')
    with pytest.raises(ValueError, match='identity differs'):
        cached.prepare(ctx)
    _, invalidated = produce(tmp_path, 'g4', 'glacier', req, checkpoint=ck)
    assert invalidated['computed'] == 2


def test_embedding_original_batch_and_real_ranker_consumer(tmp_path, monkeypatch):
    import torch
    from ranker.model import PairModel
    from ranker.embed import embed_structures
    from predict.ranker import RankerScorer
    from ranker.structures import FingerprintSet
    torch.manual_seed(1)

    class Model:
        def __init__(self):
            self.structure_encoder = torch.nn.Linear(4096, 8).eval()
        def eval(self):
            return self
        def autocast(self, device):
            return nullcontext()
        def encode_structures(self, fp):
            return self.structure_encoder(fp)

    model = Model()
    monkeypatch.setattr(PairModel, 'load', lambda *a, **kw: (model, {}))
    ck = tmp_path / 'ranker.pt'
    ck.write_bytes(b'exact checkpoint bytes')
    mapping = {'a': 'CCO', 'b': 'COC', 'c': 'CCCO'}
    fpspath, _ = produce(tmp_path, 'fps', 'ranker-fingerprints', pd.DataFrame({'smiles': list(mapping.values())}))
    requests = pd.DataFrame({'batch': ['original'] * 2, 'position': [0, 1], 'smiles': ['CCO', 'COC']})
    a, cold = produce(tmp_path, 'e1', 'ranker-embeddings', requests, checkpoint=ck, fingerprints=fpspath)
    b, warm = produce(tmp_path, 'e2', 'ranker-embeddings', requests, checkpoint=ck, fingerprints=fpspath)
    assert a.read_bytes() == b.read_bytes() and warm['computed'] == 0
    requests.loc[2] = ['new-batch', 0, 'CCCO']
    c, partial = produce(tmp_path, 'e3', 'ranker-embeddings', requests, checkpoint=ck, fingerprints=fpspath)
    assert partial['computed'] == 1 and partial['reused'] == 1
    ranker = RankerScorer.__new__(RankerScorer)
    ranker.model, ranker.device = model, 'cpu'
    batches = [{'keys': ['a', 'b'], 'smiles': ['CCO', 'COC']}, {'keys': ['c'], 'smiles': ['CCCO']}]
    bind_ranker(ranker, embeddings=c, checkpoint=ck, batches=batches, fingerprints=fpspath)
    fps = FingerprintSet.compute(list(mapping), list(mapping.values()))
    original = np.concatenate([embed_structures(model, fps, x['keys']).astype(np.float16).astype(np.float32) for x in batches])
    np.testing.assert_array_equal(ranker.vectors(list(mapping)), original)
    query = np.arange(16, dtype=np.float32).reshape(2, 8)
    np.testing.assert_array_equal(ranker.scores(query, ['c', 'a']), query @ original[[2, 0]].T)
    used = ranker.fingerprints(['a', 'b'], lambda positions: [mapping[['a', 'b'][i]] for i in positions])
    np.testing.assert_array_equal(ranker.embed_fingerprints(used, ['b', 'a']), original[[1, 0]])
    with pytest.raises(ValueError, match='missing representation'):
        Bundle(a).get({'smiles': ['COC', 'CCO']})
    # Actual graph consumer emits candidate-bound features from those artifacts.
    import pyarrow as pa
    import pyarrow.parquet as pq
    from labtools.artifacts import file_hash
    from labtools.representations.similarity import run as score
    candidates = pd.DataFrame({'condition': ['c', 'c'], 'molecule_id': ['q', 'q'],
                               'candidate_key': ['c', 'a'], 'position': [1, 2]})
    candidates.to_parquet(tmp_path / 'candidates.parquet', index=False)
    qtable = pa.table({'molecule_id': ['q'], 'vector': pa.array([query[0]], type=pa.list_(pa.float32()))})
    pq.write_table(qtable.replace_schema_metadata({b'lab.checkpoint_sha256': file_hash(ck).encode()}), tmp_path / 'query.parquet')
    batch_map = requests.copy()
    batch_map['candidate_key'] = ['a', 'b', 'c']
    batch_map.to_parquet(tmp_path / 'batches.parquet', index=False)
    score({'parameters': {}, 'inputs': {'candidates': str(tmp_path / 'candidates.parquet'),
                                       'queries': str(tmp_path / 'query.parquet'), 'batches': str(tmp_path / 'batches.parquet'),
                                       'embeddings': str(c), 'checkpoint': str(ck)},
           'outputs': {'features': str(tmp_path / 'similarity.parquet')}, 'contracts': {'features': 'features/v1'}})
    got = pd.read_parquet(tmp_path / 'similarity.parquet')
    np.testing.assert_array_equal(got.representation_cos.to_numpy(), (query[:1] @ original[[2, 0]].T)[0])
    assert pq.read_metadata(tmp_path / 'similarity.parquet').metadata[b'lab.candidates_sha256'] == file_hash(tmp_path / 'candidates.parquet').encode()


def test_legacy_cache_rejected_and_runtime_identity(tmp_path, monkeypatch):
    bad = tmp_path / 'old.json'
    bad.write_text(json.dumps({'smiles': 'CCO', 'mz': [2.], 'intensity': [1.]}))
    with pytest.raises(ValueError, match='legacy caches'):
        Bundle(bad)
    a = recipe('ranker-fingerprints')
    monkeypatch.setenv('OMP_NUM_THREADS', '7')
    assert recipe('ranker-fingerprints') != a


def test_implementation_change_invalidates_existing_items(tmp_path, monkeypatch):
    rows = pd.DataFrame({'smiles': ['CCO']})
    _, cold = produce(tmp_path, 'old-code', 'ranker-fingerprints', rows)
    from labtools.representations import providers
    before = providers.implementation
    monkeypatch.setattr(providers, 'implementation', lambda kind: {**before(kind), 'changed.py': 'abc'})
    _, new = produce(tmp_path, 'new-code', 'ranker-fingerprints', rows)
    assert cold['computed'] == 1 and new['computed'] == 1 and new['reused'] == 0


def test_glacier_request_graph_then_score_adapter(tmp_path, fake_glacier, monkeypatch):
    from labtools.representations.stage import requests
    from labtools.stages.score import run as score
    from predict.scorers.glacier._scorer import GlacierScorer
    ck, calls = fake_glacier
    work = tmp_path / 'request-graph'
    work.mkdir()
    candidates = pd.DataFrame({'condition': ['condition'] * 3, 'molecule_id': ['q'] * 3,
                               'candidate_key': ['a', 'b', 'unused'], 'position': [1, 2, 3]})
    structures = pd.DataFrame({'candidate_key': ['a', 'b', 'unused'], 'smiles': ['CCO', 'COC', 'CCCC']})
    queries = pd.DataFrame({'molecule_id': ['q'], 'ms2_mzs': [[15., 30., 31.]],
                            'ms2_normalized_intensities': [[.1, .2, .3]], 'precursor_mz': [47.], 'adduct': ['[M+H]+']})
    inputs = {}
    for name, df in [('candidates', candidates), ('structures', structures), ('queries', queries)]:
        path = work / f'{name}.parquet'
        df.to_parquet(path, index=False)
        inputs[name] = str(path)
    requests({'parameters': {'kind': 'glacier', 'top_positions': 2}, 'inputs': inputs,
              'outputs': {'requests': str(work / 'requests.parquet')}, 'contracts': {'requests': 'representation-requests/v1'}})
    asked = pd.read_parquet(work / 'requests.parquet')
    assert set(asked.smiles) == {'CCO', 'COC'}
    artifact, _ = produce(tmp_path, 'produced', 'glacier', asked, checkpoint=ck)
    inputs.update(representations=str(artifact), checkpoint=str(ck))
    monkeypatch.setattr('predict.scorers.glacier.SCORER', GlacierScorer())
    score({'parameters': {'scorer': 'glacier', 'representations': {'glacier': 'representations'},
                          'assets': {'build/rankers/glacier/kaggle_dataset/glacier_msg.ckpt': 'checkpoint'},
                          'extra': {'glacier_top_positions': 2}, 'processes': 4}, 'inputs': inputs,
           'outputs': {'features': str(work / 'features.parquet')}, 'workspace': str(work)})
    got = pd.read_parquet(work / 'features.parquet')
    assert got.glacier_cos.notna().tolist() == [True, True, False]
    assert len(calls) == 2


def test_shared_inputs_never_receive_store_writes(tmp_path):
    work = tmp_path / 'work'
    work.mkdir()
    pd.DataFrame({'smiles': ['CCO']}).to_parquet(work / 'r.parquet')
    request = {'parameters': {'kind': 'ranker-fingerprints', 'object_store': str(tmp_path / 'shared/store')},
               'inputs': {'requests': str(work / 'r.parquet')}, 'outputs': {'representations': str(work / 'out.json')},
               'contracts': {'representations': CONTRACT}, 'workspace': str(work), 'input_root': str(tmp_path / 'shared')}
    with pytest.raises(ValueError, match='read-only'):
        run(request)
    assert not (tmp_path / 'shared').exists()
