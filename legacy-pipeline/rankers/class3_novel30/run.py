"""Execute the 30 preregistered independent generation screens."""
from __future__ import annotations
import argparse
import gzip
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from predict.paths import file_hash, input_path
from rankers.class3_round10.run import heavy_graph, write_json
from rankers.class3_novel30.generators import ARMS, candidates, augment, products

PREVIOUS = Path('/home/dean/mass-spec-c3-round10')
OLD = PREVIOUS / 'results/c3_followups'
BUILD = ROOT / 'build/c3_novel30'
RESULTS = ROOT / 'results/c3_novel30'
CONTROL = 'mass_feasible'
CFG = {'model': str(ROOT / 'predict/class3/channel_c3.json'), 'slots': [2, 5, 10], 'threshold': .02,
       'gate_library': False, 'relatives': 20, 'max_candidates': 300, 'pairs': True, 'relative_selection': 'mass_feasible'}
W = {}


def prepare():
    if (RESULTS / 'panel.json').exists():
        raise FileExistsError('panel exists')
    panel = json.loads((OLD / 'panel.json').read_text())
    inputs = {PREVIOUS / 'build/c3_followups/jobs.parquet': panel['jobs_sha256'],
              PREVIOUS / 'build/c3_followups/analogues_class1.parquet': panel['class1_deep_sha256'],
              PREVIOUS / 'build/radius/analogues_deep.parquet': panel['class3_deep_sha256']}
    for p, digest in inputs.items():
        assert file_hash(p) == digest, p
    assert file_hash(Path(CFG['model'])) == json.loads((OLD / 'ranking_run.json').read_text())['model_sha256']
    BUILD.mkdir(parents=True, exist_ok=True)
    for name in ('cost_base.csv', 'novelty.csv'):
        shutil.copy2(OLD / name, RESULTS / name)
    refs = ['panel.json', 'generation.csv', 'class3_per_molecule.csv', 'cost_per_molecule.csv']
    panel.update(arms=ARMS, control=CONTROL, reused_inputs={str(k): v for k, v in inputs.items()},
                 reused_results={str(OLD / k): file_hash(OLD / k) for k in refs},
                 decision_sha256=file_hash(RESULTS / 'DECISIONS.md'), model_sha256=file_hash(Path(CFG['model'])),
                 code_hashes={p.name: file_hash(p) for p in Path(__file__).parent.glob('*.py')})
    write_json(RESULTS / 'panel.json', panel)


def init_worker():
    from benchmark.baselines import raw_query_rows
    from predict.class3.channel import Channel
    from predict.scorers.analogue import Structures, LOCAL_STRUCTURES
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    t = pd.read_parquet(input_path('build/ranker/pool_A.parquet'), columns=['molecule_key', 'smiles'])
    W.update(rows=raw_query_rows(1), smiles=dict(zip(t.molecule_key, t.smiles)), structures=Structures(LOCAL_STRUCTURES),
             channel=Channel(CFG))


def one(task):
    from predict.class3.channel import base_features, relatives_of
    from benchmark.scorer import key_and_composition
    j, analogues = task
    cache = BUILD / 'jobs' / f"{j['molecule_id']}_{j['condition']}.json.gz"
    if cache.exists():
        with gzip.open(cache, 'rt') as f:
            return json.load(f)
    channel = W['channel']
    base = channel.candidates(analogues, W['smiles'].get, j['mass'])
    rels = relatives_of(analogues, W['smiles'].get, len(analogues))
    ag, accepted = heavy_graph(j['answer']), key_and_composition(j['answer'])
    labels = {}
    def label(cs):
        for c in cs:
            if c.smiles not in labels:
                labels[c.smiles] = heavy_graph(c.smiles) == ag and key_and_composition(c.smiles) == accepted
        return any(labels[c.smiles] for c in cs)
    base_reached = label(base)
    assert len(base) == j['base_count'] and base_reached == j['base_reached'], j['molecule_id']
    common = {k: j[k] for k in ('molecule_id', 'condition', 'group', 'original_panel')}
    meta, parts = [], []
    for arm in ARMS:
        extra, relatives = candidates(arm, j['mass'], rels, channel.generator)
        cs, fresh, added = augment(base, extra)
        reached = label(cs)
        assert not base_reached or reached
        required = added > 0 and (reached or j['condition'] == 'class1' or (j['condition'] == 'exact' and j['cost_id']))
        meta.append({**common, 'arm': arm, 'n_candidates': len(cs), 'reached': reached,
                     'base_reached': base_reached, 'raw_new': fresh, 'added': added,
                     'compatible_relatives': relatives, 'inference': required})
        if required:
            an = channel.feature_analogues(analogues, cs)
            X = base_features(cs, an, W['structures'], W['rows'][j['molecule_id']], j['n_spectra'])
            rows = [{'smiles': c.smiles, 'mass': c.mass, 'provenance': c.provenance, 'is_answer': labels[c.smiles]} for c in cs]
            parts.append((arm, rows, X.tolist()))
    if parts:
        p = BUILD / 'features' / cache.name
        with gzip.open(p.with_suffix('.tmp'), 'wt') as f:
            json.dump(parts, f)
        p.with_suffix('.tmp').replace(p)
    with gzip.open(cache.with_suffix('.tmp'), 'wt') as f:
        json.dump(meta, f)
    cache.with_suffix('.tmp').replace(cache)
    channel.generator._parsed.clear()
    channel.generator._products.clear()
    products.cache_clear()
    return meta


def generate():
    from benchmark.class3_radius.dump import deep_lists
    if (RESULTS / 'generation.csv').exists():
        raise FileExistsError('completed generation exists')
    # A checkpoint is reusable only with the original generator/runner bytes.
    pin = BUILD / 'generation_source.json'
    current = {name: file_hash(Path(__file__).parent / name) for name in ('run.py', 'generators.py')}
    if pin.exists():
        assert json.loads(pin.read_text()) == current, 'source changed; preserve previous run in a separate directory'
    else:
        write_json(pin, current)
    jobs = pd.read_parquet(PREVIOUS / 'build/c3_followups/jobs.parquet')
    old = pd.read_csv(OLD / 'generation.csv')
    baseline = old[old.arm.eq(CONTROL)][['molecule_id', 'condition', 'n_candidates', 'reached']]
    jobs = jobs.merge(baseline.rename(columns={'n_candidates': 'base_count', 'reached': 'base_reached'}),
                      on=['molecule_id', 'condition'], validate='one_to_one').to_dict('records')
    deep = {'class1': deep_lists(PREVIOUS / 'build/c3_followups/analogues_class1.parquet'),
            'class3': deep_lists(PREVIOUS / 'build/radius/analogues_deep.parquet')}
    def tasks():
        for j in jobs:
            source = deep['class1' if j['condition'] == 'class1' else 'class3'].get(j['molecule_id'], {})
            yield j, {k: source[k] for k in j['keys']}
    for name in ('features', 'jobs'):
        (BUILD / name).mkdir(parents=True, exist_ok=True)
    rows, started = [], time.time()
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0)), mp_context=get_context('spawn'), initializer=init_worker) as pool:
        for ix, meta in enumerate(pool.map(one, tasks(), chunksize=1)):
            rows.extend(meta)
            if (ix + 1) % 100 == 0:
                print(f'Generated/features {ix+1}/{len(jobs)}; {time.time()-started:.1f}s', flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / 'generation.csv', index=False)
    write_json(RESULTS / 'generation.json', {'jobs': len(jobs), 'arms': len(ARMS), 'seconds': time.time()-started,
               'processes': len(os.sched_getaffinity(0)), 'control_counts_and_reach_equal': len(jobs), 'source': current})


def rank():
    from rankers.class3_followups import run as prior
    prior.BUILD, prior.RESULTS, prior.CFG = BUILD, RESULTS, CFG
    prior.rank()


def read():
    from benchmark.class3_radius.core import BY_NAME, fp64, select_radius
    from benchmark.class3_radius.read1 import pool_window, RowStructures, row_hidden_fn, base_length
    from benchmark.class3_radius.structures import answers_t1
    from benchmark.conditions import hidden_candidate_keys
    from predict.class3.generate import Candidate
    from predict.class3.channel import select
    from rankers.class3_round11.run import identity
    from rankers.class3.common import shifted
    if (RESULTS / 'class3_per_molecule.csv').exists():
        raise FileExistsError('completed reading exists')
    gen = pd.read_csv(RESULTS / 'generation.csv')
    p = pd.read_parquet(BUILD / 'probabilities.parquet')
    ans = answers_t1().set_index('molecule_id')
    forbidden = frozenset(hidden_candidate_keys(1, 'class3'))
    reachable = sorted(set(gen.loc[gen.condition.ne('class1') & gen.reached, 'molecule_id']))
    lengths = base_length(ans.loc[reachable].reset_index(), forbidden)
    assert lengths['below_9'] == 0
    high = p[p.p.ge(.02)].sort_values(['molecule_id', 'condition', 'arm', 'p', 'smiles'], ascending=[True, True, True, False, True])
    smiles = sorted(set(high.smiles))
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0)), mp_context=get_context('spawn')) as pool:
        ident = {s: (k, ik) for s, k, ik in pool.map(identity, smiles, chunksize=50)}
    print(f'Identity keys for {len(ident)} structures', flush=True)
    win, pool_rows = pool_window(np.round(high.mass.to_numpy(), 6))
    rs = RowStructures(win.smiles)
    pool = {k: [m for m, _ in values] for k, values in pool_rows.items()}
    lists, label = {}, {}
    for key, group in high.groupby(['molecule_id', 'condition', 'arm'], sort=False):
        lists[key] = [(Candidate(r.smiles, r.mass, key=ident[r.smiles][0], inchikey14=ident[r.smiles][1]), r.p) for r in group.itertuples(index=False)]
        label.update({(key[0], r.smiles): bool(r.is_answer) for r in group.itertuples(index=False)})
    old = pd.read_csv(OLD / 'class3_per_molecule.csv')
    base = old[old.arm.eq(CONTROL)].set_index(['molecule_id', 'condition'])
    c3, insertions = [], {}
    slots = (2, 5, 10)
    for ix, row in enumerate(gen.itertuples(index=False)):
        mid, cond, arm = row.molecule_id, row.condition, row.arm
        scored = lists.get((mid, cond, arm), [])
        if row.inference and cond in ('class1', 'exact'):
            insertions[(mid, 'class1' if cond == 'class1' else 'class2', arm)] = len(select(scored, .02, 3, pool))
        if cond == 'class1':
            continue
        b = base.loc[(mid, cond)]
        if row.added == 0:
            rr, slot = b.rr, b.slot
            # The prior result records RR/slot but not C3 insertion counts.
            # Do not invent these diagnostics when reusing an identical list.
            inserted = float('nan')
        elif not row.inference:
            assert not row.reached
            rr, slot, inserted = 0., 0, float('nan')
        else:
            f = ans.at[mid, 'fp']
            hidden = row_hidden_fn(BY_NAME[cond], fp64(f[None, :])[0], ans.at[mid, 'scaffold'], rs)
            chosen = select_radius(scored, .02, 3, pool_rows, forbidden, hidden)
            slot = next((s for s, c in zip(slots, chosen) if label[(mid, c.smiles)]), 0)
            rr, inserted = 1 / slot if slot else 0., len(chosen)
        c3.append({'molecule_id': mid, 'condition': cond, 'arm': arm, 'group': row.group,
                   'original_panel': row.original_panel, 'rr': rr, 'slot': slot, 'reached': row.reached,
                   'base_rr': b.rr, 'base_reached': b.reached, 'added': row.added,
                   'n_candidates': row.n_candidates, 'inserted': inserted})
        if (ix + 1) % 10000 == 0:
            print(f'Selected {ix+1}/{len(gen)}', flush=True)
    pd.DataFrame(c3).to_csv(RESULTS / 'class3_per_molecule.csv', index=False)
    oldcost = pd.read_csv(OLD / 'cost_per_molecule.csv')
    basecost = oldcost[oldcost.arm.eq(CONTROL)]
    changed = gen.set_index(['molecule_id', 'condition', 'arm'])
    costs = []
    for r in basecost.itertuples(index=False):
        for arm in ARMS:
            cond = 'class1' if r.group == 'class1_refs' else 'exact'
            g = changed.loc[(r.molecule_id, cond, arm)]
            if g.added:
                assert g.inference
                n = insertions[(r.molecule_id, 'class1' if cond == 'class1' else 'class2', arm)]
            else:
                n = r.inserted
            rank = shifted(r.base_rank, n, slots)
            after = 1/rank if rank else 0.
            costs.append({'molecule_id': r.molecule_id, 'group': r.group, 'fold': r.fold, 'arm': arm,
                          'inserted': n, 'base_rank': r.base_rank, 'with_rank': rank, 'pool_rr': r.base_rr,
                          'base_rr': r.with_rr, 'with_rr': after, 'delta': after-r.with_rr,
                          'delta_pool': after-r.base_rr, 'added': g.added})
    pd.DataFrame(costs).to_csv(RESULTS / 'cost_per_molecule.csv', index=False)
    write_json(RESULTS / 'validation.json', {'arms': len(ARMS), 'class3_rows': len(c3), 'cost_rows': len(costs),
               'base_count_and_reach_parity_jobs': 4901, 'exact_pool_lengths': lengths,
               'selection': 'shared select/select_radius, official key and composition labels',
               'unchanged_lists': 'reuse pinned mass-feasible results; generation count/reach checked on every job',
               'insertion_measurement': 'unreachable non-cost lists may skip inference; missing counts are NaN'})
    print('Reading complete', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=['prepare', 'generate', 'rank', 'read'])
    globals()[ap.parse_args().stage]()
