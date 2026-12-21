"""Prepare, generate, rank and read the predeclared C3 round-11 candidates."""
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

PREVIOUS = Path('/home/dean/mass-spec-c3-round10')
BUILD = ROOT / 'build/c3_round11'
RESULTS = ROOT / 'results/c3_round11'
CFG = {'model': str(ROOT / 'predict/class3/channel_c3.json'), 'slots': [2, 5, 10], 'threshold': .02,
       'gate_library': False, 'relatives': 20, 'max_candidates': 300, 'pairs': True}
OPTIONS = {
    'baseline': {},
    'mass_feasible': {'relative_selection': 'mass_feasible'},
    'conjugate_exchange': {'edit_combinations': 'conjugate_exchange'},
    'mass_exchange': {'relative_selection': 'mass_feasible', 'edit_combinations': 'conjugate_exchange'},
    'mass_backfill': {'relative_selection': 'mass_feasible_if_empty'},
    'mass_exchange_backfill': {'relative_selection': 'mass_feasible_if_empty', 'edit_combinations': 'conjugate_exchange'},
}
ARMS = (*OPTIONS, 'mass_exchange_single')
CONTROLS = ('baseline', 'mass_feasible', 'conjugate_exchange')
W = {}


def slots(arm):
    return (2,) if arm == 'mass_exchange_single' else (2, 5, 10)


def prepare():
    if (RESULTS / 'panel.json').exists():
        raise FileExistsError('panel exists')
    old = PREVIOUS / 'results/c3_followups'
    panel = json.loads((old / 'panel.json').read_text())
    inputs = {PREVIOUS / 'build/c3_followups/jobs.parquet': panel['jobs_sha256'],
              PREVIOUS / 'build/c3_followups/analogues_class1.parquet': panel['class1_deep_sha256'],
              PREVIOUS / 'build/radius/analogues_deep.parquet': panel['class3_deep_sha256']}
    for path, digest in inputs.items():
        assert file_hash(path) == digest, path
    validation = json.loads((old / 'validation.json').read_text())
    for path, digest in validation['input_sha256'].items():
        assert file_hash(input_path(path)) == digest, path
    assert file_hash(Path(CFG['model'])) == json.loads((old / 'ranking_run.json').read_text())['model_sha256']
    BUILD.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    for name in ('cost_base.csv', 'novelty.csv'):
        shutil.copy2(old / name, RESULTS / name)
    panel.update(previous_panel_sha256=file_hash(old / 'panel.json'), reuse_sources={str(k): v for k, v in inputs.items()},
                 source_code_sha256=file_hash(Path(__file__)), options=OPTIONS, arms=ARMS)
    write_json(RESULTS / 'panel.json', panel)


def init_worker():
    from benchmark.baselines import raw_query_rows
    from predict.class3.channel import Channel
    from predict.scorers.analogue import Structures, LOCAL_STRUCTURES
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    t = pd.read_parquet(input_path('build/ranker/pool_A.parquet'), columns=['molecule_key', 'smiles'])
    W.update(rows=raw_query_rows(1), smiles=dict(zip(t.molecule_key, t.smiles)), structures=Structures(LOCAL_STRUCTURES),
             channels={a: Channel({**CFG, **options}) for a, options in OPTIONS.items()})
    # The arms differ only in combinations/retrieval: edit indices and per-edit
    # products are identical. Share caches within one molecule, then clear them.
    shared = W['channels']['baseline'].generator
    for channel in W['channels'].values():
        assert channel.generator.table.edits == shared.table.edits
        channel.generator._parsed = shared._parsed
        channel.generator._products = shared._products


def one(task):
    from predict.class3.channel import base_features
    from benchmark.scorer import key_and_composition
    j, analogues = task
    standard = dict(list(analogues.items())[:100])
    cands = {}
    for arm, channel in W['channels'].items():
        an = standard if channel.relative_selection == 'spectral' else analogues
        cands[arm] = channel.candidates(an, W['smiles'].get, j['mass'])
    ag, accepted = heavy_graph(j['answer']), key_and_composition(j['answer'])
    labels = {}
    for cs in cands.values():
        for c in cs:
            if c.smiles not in labels:
                labels[c.smiles] = heavy_graph(c.smiles) == ag and key_and_composition(c.smiles) == accepted
    required = bool(j['old_inference']) or any(labels.values())
    meta, parts = [], []
    for arm, cs in cands.items():
        meta.append({'molecule_id': j['molecule_id'], 'condition': j['condition'], 'group': j['group'],
                     'original_panel': j['original_panel'], 'arm': arm, 'n_candidates': len(cs),
                     'reached': any(labels[c.smiles] for c in cs), 'inference': required})
        if required:
            channel = W['channels'][arm]
            an = standard if channel.relative_selection == 'spectral' else channel.feature_analogues(analogues, cs)
            X = base_features(cs, an, W['structures'], W['rows'][j['molecule_id']], j['n_spectra'])
            rows = [{'smiles': c.smiles, 'mass': c.mass, 'provenance': c.provenance, 'is_answer': labels[c.smiles]} for c in cs]
            parts.append((arm, rows, X.tolist()))
    if required:
        with gzip.open(BUILD / 'features' / f"{j['molecule_id']}_{j['condition']}.json.gz", 'wt') as f:
            json.dump(parts, f)
    W['channels']['baseline'].generator._parsed.clear()
    W['channels']['baseline'].generator._products.clear()
    return meta


def generate():
    from benchmark.class3_radius.dump import deep_lists
    if (RESULTS / 'generation.csv').exists():
        raise FileExistsError('completed generation exists')
    jobs = pd.read_parquet(PREVIOUS / 'build/c3_followups/jobs.parquet')
    old = pd.read_csv(PREVIOUS / 'results/c3_followups/generation.csv')
    inference = old[old.arm.eq('baseline')][['molecule_id', 'condition', 'inference']].rename(columns={'inference': 'old_inference'})
    jobs = jobs.merge(inference, on=['molecule_id', 'condition'], validate='one_to_one').to_dict('records')
    deep = {'class1': deep_lists(PREVIOUS / 'build/c3_followups/analogues_class1.parquet'),
            'class3': deep_lists(PREVIOUS / 'build/radius/analogues_deep.parquet')}
    def tasks():
        for j in jobs:
            source = deep['class1' if j['condition'] == 'class1' else 'class3'].get(j['molecule_id'], {})
            yield j, {k: source[k] for k in j['keys']}
    (BUILD / 'features').mkdir(parents=True, exist_ok=True)
    rows, started = [], time.time()
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0)), mp_context=get_context('spawn'), initializer=init_worker) as pool:
        for ix, meta in enumerate(pool.map(one, tasks(), chunksize=1)):
            rows.extend(meta)
            if (ix + 1) % 500 == 0:
                print(f'Generated/features {ix + 1}/{len(jobs)} ({time.time()-started:.1f}s)', flush=True)
    frame = pd.DataFrame(rows)
    single = frame[frame.arm.eq('mass_exchange')].assign(arm='mass_exchange_single')
    frame = pd.concat([frame, single], ignore_index=True)
    frame.to_csv(RESULTS / 'generation.csv', index=False)
    keys = ['molecule_id', 'condition', 'arm']
    check = frame[frame.arm.isin(CONTROLS)].merge(old, on=keys, validate='one_to_one', suffixes=('_new', '_old'))
    assert len(check) == len(jobs) * len(CONTROLS)
    assert (check.n_candidates_new == check.n_candidates_old).all() and (check.reached_new == check.reached_old).all()
    write_json(RESULTS / 'generation.json', {'jobs': len(jobs), 'seconds': time.time()-started, 'processes': len(os.sched_getaffinity(0)),
               'control_rows_matching_counts_and_reach': len(check), 'source_sha256': file_hash(Path(__file__))})


def rank():
    from rankers.class3_followups import run as prior
    prior.BUILD, prior.RESULTS, prior.CFG = BUILD, RESULTS, CFG
    prior.rank()


def identity(smiles):
    from benchmark.scorer import key_and_composition
    from predict.class3.generate import inchikey14
    return smiles, key_and_composition(smiles)[0], inchikey14(smiles)


def paired(v):
    v = np.asarray(v, float)
    rng = np.random.default_rng(20261107)
    boot = v[rng.integers(0, len(v), (4000, len(v)))].mean(axis=1)
    return {'delta': float(v.mean()), 'ci95': np.quantile(boot, [.025, .975]).tolist(), 'gained': int((v > 0).sum()), 'lost': int((v < 0).sum())}


def read():
    from benchmark.class3_radius.core import BY_NAME, fp64, select_radius
    from benchmark.class3_radius.read1 import pool_window, RowStructures, row_hidden_fn, base_length
    from benchmark.class3_radius.structures import answers_t1
    from benchmark.class3_radius.novelty import distribution
    from benchmark.conditions import hidden_candidate_keys
    from predict.class3.generate import Candidate
    from predict.class3.channel import select
    from rankers.class3.common import shifted
    if (RESULTS / 'readings.json').exists():
        raise FileExistsError('completed reading exists')
    p = pd.read_parquet(BUILD / 'probabilities.parquet')
    old = pd.read_parquet(PREVIOUS / 'build/c3_followups/probabilities.parquet')
    old = old[old.arm.isin(CONTROLS)]
    keys = ['molecule_id', 'condition', 'arm', 'smiles']
    parity = old.merge(p, on=keys, validate='one_to_one', suffixes=('_old', '_new'))
    assert len(parity) == len(old) and np.array_equal(parity.p_old, parity.p_new)
    p = pd.concat([p, p[p.arm.eq('mass_exchange')].assign(arm='mass_exchange_single')], ignore_index=True)
    gen = pd.read_csv(RESULTS / 'generation.csv')
    ans = answers_t1().set_index('molecule_id')
    forbidden = frozenset(hidden_candidate_keys(1, 'class3'))
    reachable = set(gen.loc[gen.condition.ne('class1') & gen.reached, 'molecule_id'])
    lengths = base_length(ans.loc[sorted(reachable)].reset_index(), forbidden)
    assert lengths['below_9'] == 0
    write_json(RESULTS / 'pool_lengths.json', {'reachable_n': len(reachable), 'exact_pool_lengths': lengths})
    high = p[p.p.ge(.02)].sort_values(['molecule_id', 'condition', 'arm', 'p', 'smiles'], ascending=[True, True, True, False, True])
    smiles = sorted(set(high.smiles))
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0)), mp_context=get_context('spawn')) as pool:
        ident = {s: (k, ik) for s, k, ik in pool.map(identity, smiles, chunksize=50)}
    print(f'Identity keys for {len(ident)} distinct high-score structures', flush=True)
    win, pool_rows = pool_window(np.round(high.mass.to_numpy(), 6))
    rs = RowStructures(win.smiles)
    pool = {k: [m for m, _ in values] for k, values in pool_rows.items()}
    lists, label = {}, {}
    for key, group in high.groupby(['molecule_id', 'condition', 'arm'], sort=False):
        lists[key] = [(Candidate(r.smiles, r.mass, key=ident[r.smiles][0], inchikey14=ident[r.smiles][1]), r.p) for r in group.itertuples(index=False)]
        label.update({(key[0], r.smiles): bool(r.is_answer) for r in group.itertuples(index=False)})
    c3, insertions = [], {}
    for ix, row in enumerate(gen.itertuples(index=False)):
        mid, cond, arm = row.molecule_id, row.condition, row.arm
        scored, sl = lists.get((mid, cond, arm), []), slots(arm)
        if cond in ('class1', 'exact'):
            insertions[(mid, 'class1' if cond == 'class1' else 'class2', arm)] = len(select(scored, .02, len(sl), pool))
        if cond == 'class1':
            continue
        f = ans.at[mid, 'fp']
        hidden = row_hidden_fn(BY_NAME[cond], fp64(f[None, :])[0], ans.at[mid, 'scaffold'], rs)
        chosen = select_radius(scored, .02, len(sl), pool_rows, forbidden, hidden)
        slot = next((s for s, c in zip(sl, chosen) if label[(mid, c.smiles)]), 0)
        c3.append({'molecule_id': mid, 'condition': cond, 'arm': arm, 'group': row.group, 'original_panel': row.original_panel,
                   'rr': 1 / slot if slot else 0., 'slot': slot, 'reached': row.reached, 'n_candidates': row.n_candidates, 'inserted': len(chosen)})
        if (ix + 1) % 5000 == 0:
            print(f'Selected {ix+1}/{len(gen)}', flush=True)
    c3 = pd.DataFrame(c3)
    c3.to_csv(RESULTS / 'class3_per_molecule.csv', index=False)
    oldr = pd.read_csv(PREVIOUS / 'results/c3_followups/class3_per_molecule.csv')
    check = c3.merge(oldr[oldr.arm.isin(CONTROLS)], on=['molecule_id', 'condition', 'arm'], validate='one_to_one', suffixes=('_new', '_old'))
    assert len(check) == 2146 * 2 * len(CONTROLS) and np.array_equal(check.rr_new, check.rr_old)
    costs = []
    for r in pd.read_csv(RESULTS / 'cost_base.csv').itertuples(index=False):
        for arm in ARMS:
            n = insertions[(r.molecule_id, 'class1' if r.group == 'class1_refs' else 'class2', arm)]
            position = shifted(r.base_rank, n, slots(arm))
            before, after = (1 / r.base_rank if r.base_rank else 0.), (1 / position if position else 0.)
            costs.append({'molecule_id': r.molecule_id, 'group': r.group, 'fold': r.fold, 'arm': arm, 'inserted': n,
                          'base_rank': r.base_rank, 'with_rank': position, 'base_rr': before, 'with_rr': after, 'delta': after-before})
    costs = pd.DataFrame(costs)
    costs.to_csv(RESULTS / 'cost_per_molecule.csv', index=False)
    oldc = pd.read_csv(PREVIOUS / 'results/c3_followups/cost_per_molecule.csv')
    cp = costs.merge(oldc[oldc.arm.isin(CONTROLS)], on=['molecule_id', 'group', 'arm'], validate='one_to_one', suffixes=('_new', '_old'))
    assert len(cp) == len(oldc[oldc.arm.isin(CONTROLS)]) and np.array_equal(cp.with_rank_new, cp.with_rank_old)
    novelty = pd.read_csv(RESULTS / 'novelty.csv')
    report = {'class3': {}, 'costs': {}, 'adaptive_development': True, 'final_slice_read': False, 'public_board_projection': None}
    for scope in ('all_dev', 'original600', 'additional1546'):
        report['class3'][scope] = {}
        for cond in ('exact', 'r0.7'):
            report['class3'][scope][cond] = {}
            for group in ('all', 'would-be A', 'would-be B', 'would-be 3'):
                def mask(frame):
                    k = frame.condition.eq(cond)
                    if group != 'all': k &= frame.group.eq(group)
                    if scope != 'all_dev': k &= frame.original_panel.eq(scope == 'original600')
                    return k
                t, nv = c3[mask(c3)], novelty[mask(novelty)]
                controls = {a: t[t.arm.eq(a)].set_index('molecule_id').sort_index() for a in CONTROLS}
                g = {'n': len(controls['baseline']), 'nn_lib': distribution(nv.nn_lib), 'champion_pool_only_mrr': 0., 'arms': {}}
                for arm in ARMS:
                    x = t[t.arm.eq(arm)].set_index('molecule_id').reindex(controls['baseline'].index)
                    g['arms'][arm] = {'mrr': float(x.rr.mean()), 'reach': int(x.reached.sum()),
                                      'comparisons': {a: paired(x.rr - base.rr) for a, base in controls.items()}}
                report['class3'][scope][cond][group] = g
    for group, t in costs.groupby('group'):
        controls = {a: t[t.arm.eq(a)].set_index('molecule_id').sort_index() for a in CONTROLS}
        g = {'n': len(controls['baseline']), 'pool_only_mrr': float(controls['baseline'].base_rr.mean()), 'arms': {}}
        for arm in ARMS:
            x = t[t.arm.eq(arm)].set_index('molecule_id').reindex(controls['baseline'].index)
            g['arms'][arm] = {'with_mrr': float(x.with_rr.mean()), 'insertion_share': float((x.inserted > 0).mean()),
                              'versus_pool_only': paired(x.delta), 'comparisons': {a: paired(x.with_rr - base.with_rr) for a, base in controls.items()}}
        report['costs'][group] = g
    write_json(RESULTS / 'readings.json', report)
    write_json(RESULTS / 'parity.json', {'control_probability_rows': len(parity), 'maximum_probability_difference': 0.,
               'control_class3_rows': len(check), 'control_rr_disagreements': 0, 'control_cost_rows': len(cp), 'control_rank_disagreements': 0,
               'exact_pool_lengths_on_reached': lengths, 'judge': 'official key/composition labels from generation; shared selection; all control RRs match direct prior judge'})
    print('Reading complete', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=['prepare', 'generate', 'rank', 'read'])
    globals()[ap.parse_args().stage]()
