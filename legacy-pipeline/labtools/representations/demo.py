"""Small real-model equality demonstration. No labels, held-out metrics or writes to inputs.

Run as a module with --input-root, --fixtures (ordinary/queries/structures.parquet),
--workspace (new private directory), and --evidence (new summary JSON).
"""
from __future__ import annotations

import argparse
from collections import Counter
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from labtools.artifacts import atomic_json, file_hash, identity
from .stage import run
from .store import CONTRACT, Bundle


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-root', required=True, type=Path)
    ap.add_argument('--fixtures', required=True, type=Path)
    ap.add_argument('--workspace', required=True, type=Path)
    ap.add_argument('--evidence', required=True, type=Path)
    args = ap.parse_args()
    args.workspace.mkdir(parents=True, exist_ok=False)
    if args.evidence.exists():
        raise ValueError('evidence already exists; choose a new path')
    os.environ['MASS_SPEC_INPUT_ROOT'] = str(args.input_root)
    os.environ['MASS_SPEC_RUN'] = str(args.workspace)
    os.environ.pop('GLACIER_WORKERS', None)
    os.environ.pop('GLACIER_MAX_THREADS', None)
    os.environ['GLACIER_SIM_CACHE'] = str(args.workspace / 'legacy-cache-unused')
    checkpoint = args.input_root / 'build/rankers/glacier/kaggle_dataset/glacier_msg.ckpt'
    ranker_checkpoint = args.input_root / 'build/ranker/checkpoints/final30B75/best.pt'
    evidence = {'description': 'Exact representation reuse; consistency only, no ranking evaluation',
                'runtime': {'device': 'cpu', 'torch_threads': 4, 'glacier_workers': None}, 'work': {}}

    def produce(name, kind, rows, **inputs):
        w = args.workspace / name
        w.mkdir()
        rows.to_parquet(w / 'requests.parquet', index=False)
        req = {'parameters': {'kind': kind, 'object_store': str(args.workspace / 'store')},
               'inputs': {'requests': str(w / 'requests.parquet'), **{k: str(v) for k, v in inputs.items()}},
               'outputs': {'representations': str(w / 'representations.json')}, 'contracts': {'representations': CONTRACT},
               'workspace': str(w), 'input_root': str(args.input_root)}
        t = time.perf_counter()
        stats = run(req)
        evidence['work'][name] = {**stats, 'elapsed_seconds': time.perf_counter() - t,
                                  'artifact_sha256': file_hash(req['outputs']['representations'])}
        return Path(req['outputs']['representations'])

    # Use a same-composition subgroup from the existing clean development fixture.
    from predict.scorers import MoleculeInput, Context
    from predict.scorers.glacier._scorer import GlacierScorer, composition, measured_spectra
    from .consumers import bind, bind_ranker
    columns = ['condition', 'molecule_id', 'candidate_key', 'position']
    frame = pd.read_parquet(args.fixtures / 'ordinary.parquet', columns=columns)
    structures = pd.read_parquet(args.fixtures / 'structures.parquet')
    key = 'candidate_key' if 'candidate_key' in structures else 'molecule_key'
    smiles_of = dict(zip(structures[key], structures.smiles))
    queries = pd.read_parquet(args.fixtures / 'queries.parquet')
    selected = None
    for (condition, mid), group in frame.groupby(['condition', 'molecule_id'], sort=False):
        group = group.sort_values('position').head(100)
        rows = queries.loc[queries.molecule_id == mid]
        if not measured_spectra(rows):
            continue
        comps = [composition(smiles_of[k]) for k in group.candidate_key]
        counts = Counter(c for c in comps if c is not None)
        if counts and max(counts.values()) >= 3:
            chosen = max(counts, key=counts.get)
            selected = group.loc[np.array(comps) == chosen].head(3).copy()
            selected['position'] = range(1, len(selected) + 1)
            break
    if selected is None:
        raise ValueError('fixture needs three comparable same-composition candidates')
    rows = queries.loc[queries.molecule_id == mid]
    m = MoleculeInput(mid, rows, selected.candidate_key.tolist(), [smiles_of[k] for k in selected.candidate_key])
    from .providers import glacier_request
    units = [glacier_request(s, sp.adduct, sp.energy) for s in m.smiles for sp in measured_spectra(rows)]
    # Exercise both trained adducts and the unknown-energy embedding as well as
    # the unchanged scorer's fixed-energy policy on real measured query rows.
    units += [glacier_request(s, a, e) for s in m.smiles[:2]
              for a in ('[M+H]+', '[M+Na]+') for e in (35., None)]
    units = {identity(u): u for u in units}
    units = list(units.values())
    initial = [u for u in units if u['smiles'] in m.smiles[:2]]
    cold = produce('glacier-cold', 'glacier', pd.DataFrame(initial), checkpoint=checkpoint)
    warm = produce('glacier-warm', 'glacier', pd.DataFrame(initial), checkpoint=checkpoint)
    full = produce('glacier-partial', 'glacier', pd.DataFrame(units), checkpoint=checkpoint)
    assert cold.read_bytes() == warm.read_bytes()
    ctx = Context('benchmark', processes=4, log=lambda _: None, extra={'glacier_top_positions': 100})
    raw = GlacierScorer()
    raw.prepare(ctx)
    direct = raw.score([m], ctx)[mid]
    raw.simulate([(u['smiles'], u['adduct'], -1. if u['energy'] is None else u['energy']) for u in units], lambda _: None)
    cached = bind(GlacierScorer(), {'glacier': full})
    cached.prepare(ctx)
    cached_values = cached.score([m], ctx)[mid]
    assert np.array_equal(direct, cached_values, equal_nan=True)
    arrays = []
    for u in units:
        v = Bundle(full).get(u)
        original = raw.sims[(u['smiles'], u['adduct'], -1. if u['energy'] is None else u['energy'])]
        assert (v is None and original is None) or all(np.array_equal(x, y) for x, y in zip(v, original))
        arrays.append(v is not None)
    evidence['glacier'] = {'molecules': len(m.smiles), 'simulations': len(units), 'nonempty': sum(arrays),
                           'scorer_values_equal': True, 'simulation_arrays_equal': True,
                           'candidate_subset_then_extension': True, 'query_id': mid,
                           'adducts': ['[M+H]+', '[M+Na]+'], 'energies': [35., None],
                           'finite_scorer_values': int(np.isfinite(direct).sum()),
                           'nonzero_finite_scorer_values': int((np.isfinite(direct) & (direct != 0)).sum()),
                           'checkpoint_sha256': file_hash(checkpoint)}
    # Exercise the graph score adapter with those same real queries and structures.
    stage_work = args.workspace / 'glacier-score-consumer'
    stage_work.mkdir()
    selected.to_parquet(stage_work / 'candidates.parquet', index=False)
    import predict.scorers.glacier as glacier_module
    glacier_module.SCORER = GlacierScorer()
    from labtools.stages.score import run as score
    score({'parameters': {'scorer': 'glacier', 'processes': 4, 'extra': {'glacier_top_positions': 100},
                          'representations': {'glacier': 'representations'},
                          'assets': {'build/rankers/glacier/kaggle_dataset/glacier_msg.ckpt': 'checkpoint'}},
           'inputs': {'candidates': str(stage_work / 'candidates.parquet'), 'queries': str(args.fixtures / 'queries.parquet'),
                      'structures': str(args.fixtures / 'structures.parquet'), 'representations': str(full), 'checkpoint': str(checkpoint)},
           'outputs': {'features': str(stage_work / 'features.parquet')}, 'workspace': str(stage_work)})
    scored = pd.read_parquet(stage_work / 'features.parquet')
    np.testing.assert_array_equal(scored[list(raw.columns)].to_numpy(), direct.astype(np.float32))
    evidence['glacier']['graph_score_adapter_equal'] = True

    # Preserve exact original batch, and separately measure why singleton replacement is invalid.
    import torch
    from ranker.model import PairModel
    from ranker.structures import FingerprintSet
    from ranker.embed import embed_structures
    from predict.ranker import RankerScorer
    pool = args.input_root / 'build/rankers/perf/data/pool_A.parquet'
    t = pq.ParquetFile(pool).read_row_group(0, columns=['molecule_key', 'smiles']).slice(0, 33).to_pandas()
    fp_rows = pd.DataFrame({'smiles': t.smiles[:32]})
    fp = produce('fingerprints-cold', 'ranker-fingerprints', fp_rows)
    fpwarm = produce('fingerprints-warm', 'ranker-fingerprints', fp_rows)
    fpext = produce('fingerprints-partial', 'ranker-fingerprints', pd.DataFrame({'smiles': t.smiles}))
    assert fp.read_bytes() == fpwarm.read_bytes()
    batch = pd.DataFrame({'batch': ['original'] * 32, 'position': range(32), 'smiles': t.smiles[:32]})
    emb = produce('embeddings-cold', 'ranker-embeddings', batch, checkpoint=ranker_checkpoint, fingerprints=fpext)
    embwarm = produce('embeddings-warm', 'ranker-embeddings', batch, checkpoint=ranker_checkpoint, fingerprints=fpext)
    assert emb.read_bytes() == embwarm.read_bytes()
    batch.loc[32] = ['extension', 0, t.smiles.iloc[32]]
    embext = produce('embeddings-partial', 'ranker-embeddings', batch, checkpoint=ranker_checkpoint, fingerprints=fpext)
    torch.set_num_threads(4)
    model, _ = PairModel.load(ranker_checkpoint, 'cpu')
    fps = FingerprintSet.compute(t.molecule_key.tolist(), t.smiles.tolist())
    keys = t.molecule_key.tolist()
    original = embed_structures(model, fps, keys[:32]).astype(np.float16)
    singleton = embed_structures(model, fps, keys[:32], batch_size=1).astype(np.float16)
    expected = np.concatenate([original, embed_structures(model, fps, keys[32:]).astype(np.float16)]).astype(np.float32)
    ranker = RankerScorer.__new__(RankerScorer)
    ranker.model, ranker.device = model, 'cpu'
    bind_ranker(ranker, embeddings=embext, checkpoint=ranker_checkpoint, fingerprints=fpext,
                batches=[{'keys': keys[:32], 'smiles': t.smiles[:32].tolist()},
                         {'keys': keys[32:], 'smiles': t.smiles[32:].tolist()}])
    np.testing.assert_array_equal(ranker.vectors(keys), expected)
    probe = np.random.default_rng(0).normal(size=(1, expected.shape[1])).astype(np.float32)
    probe /= np.linalg.norm(probe)
    np.testing.assert_array_equal(ranker.scores(probe, keys[::2]), probe @ expected[::2].T)
    evidence['embeddings'] = {'original_batch_size': 32, 'extension_batch_size': 1,
                              'vectors_equal_original_batches': True, 'ranker_scores_equal_synthetic_probe': True,
                              'singleton_equal_rows': int((original == singleton).all(axis=1).sum()),
                              'singleton_different_elements': int((original != singleton).sum()),
                              'singleton_max_abs_diff': float(np.abs(original - singleton).max()),
                              'checkpoint_sha256': file_hash(ranker_checkpoint)}
    evidence['inputs'] = {str(p): file_hash(p) for p in [args.fixtures / 'ordinary.parquet',
                         args.fixtures / 'queries.parquet', args.fixtures / 'structures.parquet', pool]}
    evidence['implementation_sha256'] = identity(Bundle(full).recipe['implementation'])
    atomic_json(args.evidence, evidence)
    print(args.evidence)


if __name__ == '__main__':
    main()
