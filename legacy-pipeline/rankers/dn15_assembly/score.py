"""Conditional frozen-tree ranking with undefined assembly provenance set to NaN.

The first nine features and tan_rel describe one-parent edit provenance. They are
undefined for two-parent assembly, and are never fabricated. The frozen tree's
missing-value routes supply a preregistered compatible ranking; this is an
extrapolation, not a newly calibrated probability model. Baseline features remain
unchanged. The threshold/slots and evaluator pool masking are unchanged.
"""
from __future__ import annotations
import argparse
import gzip
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from rankers.dn15_assembly.run import BUILD, RESULTS, PREVIOUS, OLD, CFG, MAX_NEW, W, ALIAS_CLEAN, write_json, jobs_and_references, source_hashes
from predict.paths import input_path, file_hash
from predict.class3.generate import Candidate
from predict.class3.channel import COL, FEATURES

UNDEFINED = tuple(FEATURES[:9]) + ('tan_rel',)


def dev_query_offsets(metadata_ids, allowed):
    """Use ID metadata solely to exclude other rows from a sorted query cache."""
    counts = pd.Series(metadata_ids).value_counts(sort=False).sort_index()
    offsets = np.r_[0, np.cumsum(counts.to_numpy())]
    return {m: (int(offsets[i]), int(offsets[i+1])) for i, m in enumerate(counts.index) if m in allowed}, int(offsets[-1])


def candidates(records):
    out = []
    for r in records:
        if 'provenance' in r:
            prov = [(p[0], p[1], tuple(p[2]), p[3]) for p in r['provenance']]
        else:
            # Shape adapters only. All provenance-derived numerical columns are
            # overwritten with NaN below, including edit_prior after tree preparation.
            sources = {(p['recipient_rank'], p['recipient']) for p in r['sources']} | {(p['donor_rank'], p['donor']) for p in r['sources']}
            prov = [(rank, key, ('assembly',), 1) for rank, key in sorted(sources)]
        out.append(Candidate(r['smiles'], r['mass'], key=r['key'], provenance=prov))
    return out


def mask_undefined(X, rows):
    X = X.copy()
    if np.any(rows):
        X[np.ix_(np.flatnonzero(rows), [COL[c] for c in UNDEFINED])] = np.nan
    return X


def control_jobs():
    # Exact probability parity is immutable common evidence. Once complete, no
    # control features are requested, so their historical job index is unused.
    if (RESULTS / 'control_probability_parity.json').exists():
        return set()
    oldp = pd.read_parquet(PREVIOUS / 'build/c3_followups/probabilities.parquet', columns=['molecule_id', 'condition', 'arm'])
    oldp = oldp[oldp.arm.eq('mass_feasible')]
    return set(zip(oldp.molecule_id, oldp.condition))


def init_features():
    from predict.scorers.analogue import Structures, LOCAL_STRUCTURES
    from predict.class3.channel import Channel
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    W.update(structures=Structures(LOCAL_STRUCTURES), channel=Channel(CFG))


def feature_one(task):
    from predict.class3.channel import base_features
    mid, cond, arm, analogues, rows, ns, need_control, need_arm = task
    path = BUILD / arm / 'features' / f'{mid}_{cond}.json.gz'
    if path.exists():
        return str(path)
    with gzip.open(BUILD / arm / 'jobs' / f'{mid}_{cond}.json.gz', 'rt') as f:
        gen = json.load(f)
    parts = []
    base = gen['baseline']
    basecs = candidates(base)
    # Features see the baseline's historical reference window. Additional donors
    # are already among the first 96 visible relatives (inside its first 100).
    an = W['channel'].feature_analogues(analogues, basecs)
    for name, records in [('control', base)] * need_control + [(arm, base + gen['raw_extra'][:MAX_NEW])] * need_arm:
        records = sorted(records, key=lambda r: r['smiles'])
        cs = candidates(records)
        X = base_features(cs, an, W['structures'], rows, ns)
        X = mask_undefined(X, np.array(['sources' in r for r in records]))
        parts.append((name, records, X.tolist()))
    with gzip.open(path.with_suffix('.tmp'), 'wt') as f:
        json.dump(parts, f)
    path.with_suffix('.tmp').replace(path)
    return str(path)


def features(arm):
    coverage = json.loads((RESULTS / arm / 'coverage.json').read_text())
    assert coverage['ranking_required'], 'Decisive reach null; scoring was not preregistered for this arm'
    dest = RESULTS / arm / 'feature_run.json'
    if dest.exists():
        raise FileExistsError(dest)
    jobs, deep = jobs_and_references()
    gen = pd.read_csv(RESULTS / arm / 'paired_coverage.csv').set_index(['molecule_id', 'condition'])
    controls = control_jobs()
    # Query table is filtered to the DEV assignment before spectra enter workers.
    queries = pd.read_parquet(input_path('build/benchmark/tier1_queries.parquet'), filters=[('molecule_id', 'in', jobs.molecule_id.unique().tolist())])
    queries['molecule_id'] = queries.molecule_id.astype(str)
    raw = {m: g.reset_index(drop=True) for m, g in queries.groupby('molecule_id', sort=False)}
    control_done = (RESULTS / 'control_probability_parity.json').exists()
    tasks = []
    for j in jobs.itertuples(index=False):
        g = gen.loc[(j.molecule_id, j.condition)]
        need_control = not control_done and (j.molecule_id, j.condition) in controls
        need_arm = bool(g.added and (g.reached or j.condition == 'class1' or (j.condition == 'exact' and j.cost_id)))
        if not (need_control or need_arm):
            continue
        source = deep['class1' if j.condition == 'class1' else 'class3'].get(j.molecule_id, {})
        visible = {k: source[k] for k in j.keys}
        tasks.append((j.molecule_id, j.condition, arm, visible, raw[j.molecule_id], j.n_spectra, need_control, need_arm))
    (BUILD / arm / 'features').mkdir(exist_ok=True)
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0)), mp_context=get_context('spawn'), initializer=init_features) as pool:
        for ix, path in enumerate(pool.map(feature_one, tasks, chunksize=1), 1):
            if ix % 100 == 0:
                print(f'{arm} features {ix}/{len(tasks)}, {time.monotonic()-start:.1f}s', flush=True)
    write_json(dest, {'jobs': len(tasks), 'seconds': time.monotonic()-start, 'source': source_hashes(), 'undefined_features': UNDEFINED})


def rank(arm):
    import torch
    import pyarrow.parquet as pq
    from ranker.model import PairModel
    from ranker.score import load_queries, QUERY_COLUMNS
    from predict.class3.channel import ChannelModel, StructureEmbedder, ranker_columns, edit_prior
    from predict.merge import load_params, molecule_query
    path = BUILD / arm / 'probabilities.parquet'
    if path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(4)
    model = PairModel.load(input_path('build/ranker/checkpoints/final/best.pt'), 'cpu')[0]
    embedder = StructureEmbedder(model)
    channel = ChannelModel.read(CFG['model'])
    jobs = pd.read_parquet(PREVIOUS / 'build/c3_followups/jobs.parquet', columns=['molecule_id', 'answer'])
    from benchmark.scorer import key_and_composition
    answers = {r.molecule_id: key_and_composition(r.answer) for r in jobs.drop_duplicates('molecule_id').itertuples(index=False)}
    # benchmark/build.py writes answers and queries sorted by molecule_id, so
    # the query-only order locates this cache without reading the answer table.
    # Read only ID metadata for exclusion/offsets; non-DEV spectra are never loaded.
    source = input_path('build/benchmark/tier1_queries.parquet')
    metadata = pq.read_table(source, columns=['molecule_id']).column('molecule_id').to_pylist()
    offsets, total = dev_query_offsets(metadata, set(answers))
    dev_path = BUILD / arm / 'dev_queries.parquet'
    if not dev_path.exists():
        tab = pq.read_table(source, columns=QUERY_COLUMNS, filters=[('molecule_id', 'in', list(answers))])
        pq.write_table(tab, dev_path)
    rq = load_queries(dev_path)
    assert set(rq) == set(answers)
    assert all(len(rq[m]) == hi-lo for m, (lo, hi) in offsets.items())
    emb = np.load(input_path('build/merge/query_embeddings_t1.npy'), mmap_mode='r')
    assert total == len(emb)
    params = load_params(PREVIOUS / 'predict/merge_params.json')
    query = {m: molecule_query(m, rq[m], emb[lo:hi], params, lambda *_: None)
             for m, (lo, hi) in offsets.items()}
    rows = []
    start = time.monotonic()
    files = sorted((BUILD / arm / 'features').glob('*.json.gz'))
    for ix, file in enumerate(files, 1):
        mid, condition = file.name.removesuffix('.json.gz').rsplit('_', 1)
        with gzip.open(file, 'rt') as f:
            parts = json.load(f)
        for name, records, x in parts:
            cs = candidates(records)
            X = np.asarray(x, float)
            if not cs:
                continue
            e, ok = embedder.embed([c.smiles for c in cs])
            X = ranker_columns(X, e, ok, query[mid])
            X[:, COL['edit_prior']] = edit_prior(cs, channel.prior, channel.prior_default)
            new = np.array(['sources' in r for r in records])
            X = mask_undefined(X, new)
            probs = channel.trees.proba(X)
            for r, p in zip(records, probs):
                rows.append({'molecule_id': mid, 'condition': condition, 'arm': name, 'smiles': r['smiles'],
                             'mass': r['mass'], 'key': r['key'], 'p': float(p),
                             'is_answer': (r['key'], r['composition']) == answers[mid]})
        if ix % 100 == 0:
            print(f'{arm} ranking {ix}/{len(files)}, {time.monotonic()-start:.1f}s', flush=True)
    probs = pd.DataFrame(rows)
    assert np.isfinite(probs.p).all()
    control = probs[probs.arm.eq('control')]
    if len(control):
        old = pd.read_parquet(PREVIOUS / 'build/c3_followups/probabilities.parquet')
        old = old[old.arm.eq('mass_feasible')]
        p = control.merge(old, on=['molecule_id', 'condition', 'smiles'], suffixes=('_new', '_old'), validate='one_to_one')
        assert len(p) == len(control) == len(old)
        maxdiff = float(abs(p.p_new-p.p_old).max())
        assert maxdiff == 0., f'control probabilities drifted: {maxdiff}'
        write_json(RESULTS / 'control_probability_parity.json', {'rows': len(p), 'max_abs_difference': maxdiff,
                                                              'torch_threads': 4, 'historical_parameters': str(PREVIOUS / 'predict/merge_params.json')})
    probs[probs.arm.ne('control')].to_parquet(path, index=False)
    write_json(RESULTS / arm / 'ranking_run.json', {'seconds': time.monotonic()-start, 'rows': len(probs), 'torch_threads': 4,
        'probabilities_sha256': file_hash(path), 'model_sha256': file_hash(Path(CFG['model'])),
        'undefined_features': UNDEFINED, 'ranking': 'frozen tree with missing-value routes for assembly-only provenance features; not calibrated on assembly'})


def read(arm):
    from benchmark.class3_radius.core import BY_NAME, fp64, select_radius, fingerprint, generic_scaffold
    from benchmark.class3_radius.read1 import pool_window, RowStructures, row_hidden_fn, base_length
    from benchmark.conditions import hidden_candidate_keys
    from predict.class3.channel import select
    from predict.class3.generate import inchikey14
    from rankers.class3.common import shifted
    from rankers.class3_novel30.report import paired
    out = RESULTS / arm
    if (out / 'scores.json').exists():
        raise FileExistsError('completed score reading')
    gen = pd.read_csv(out / 'paired_coverage.csv')
    probabilities = pd.read_parquet(BUILD / arm / 'probabilities.parquet')
    jobs = pd.read_parquet(PREVIOUS / 'build/c3_followups/jobs.parquet')
    answers = jobs.drop_duplicates('molecule_id').set_index('molecule_id').answer.to_dict()
    reachable = gen.loc[gen.condition.ne('class1') & gen.reached, 'molecule_id'].unique()
    lengths = base_length(pd.DataFrame({'molecule_id': reachable}), hidden_candidate_keys(1, 'class3'))
    assert lengths['below_9'] == 0
    high = probabilities[probabilities.p.ge(.02)].sort_values(['molecule_id', 'condition', 'p', 'smiles'], ascending=[True, True, False, True])
    win, pool_rows = pool_window(np.round(high.mass.to_numpy(), 6))
    structures = RowStructures(win.smiles)
    pool = {k: [m for m, _ in values] for k, values in pool_rows.items()}
    forbidden = frozenset(hidden_candidate_keys(1, 'class3'))
    scored = {}
    labels = {}
    for key, frame in high.groupby(['molecule_id', 'condition'], sort=False):
        scored[key] = [(Candidate(r.smiles, r.mass, key=r.key, inchikey14=inchikey14(r.smiles)), r.p) for r in frame.itertuples(index=False)]
        labels.update({(key[0], r.smiles): r.is_answer for r in frame.itertuples(index=False)})
    old = pd.read_csv(OLD / 'class3_per_molecule.csv')
    base = old[old.arm.eq('mass_feasible')].set_index(['molecule_id', 'condition'])
    costbase = pd.read_csv(OLD / 'cost_per_molecule.csv')
    costbase = costbase[costbase.arm.eq('mass_feasible')]
    cost_ids = set(costbase.molecule_id)
    c3, insertions = [], {}
    for row in gen.itertuples(index=False):
        key = row.molecule_id, row.condition
        if row.added and (row.condition == 'class1' or (row.condition == 'exact' and row.molecule_id in cost_ids)):
            insertions[key] = len(select(scored.get(key, []), .02, 3, pool))
        if row.condition == 'class1':
            continue
        b = base.loc[key]
        if row.added == 0:
            rr, slot = b.rr, b.slot
        elif not row.reached:
            rr, slot = 0., 0
        else:
            f = fingerprint(answers[row.molecule_id])
            hidden = row_hidden_fn(BY_NAME[row.condition], fp64(f[None, :])[0], generic_scaffold(answers[row.molecule_id]), structures)
            chosen = select_radius(scored.get(key, []), .02, 3, pool_rows, forbidden, hidden)
            slot = next((s for s, c in zip((2, 5, 10), chosen) if labels[(row.molecule_id, c.smiles)]), 0)
            rr = 1/slot if slot else 0.
        c3.append({'molecule_id': row.molecule_id, 'condition': row.condition, 'group': row.group,
                   'base_rr': b.rr, 'rr': rr, 'delta': rr-b.rr, 'slot': slot, 'base_reached': b.reached, 'reached': row.reached})
    costs = []
    changed = gen.set_index(['molecule_id', 'condition'])
    for r in costbase.itertuples(index=False):
        cond = 'class1' if r.group == 'class1_refs' else 'exact'
        g = changed.loc[(r.molecule_id, cond)]
        inserted = insertions[(r.molecule_id, cond)] if g.added else r.inserted
        rank = shifted(r.base_rank, inserted, (2, 5, 10))
        after = 1/rank if rank else 0.
        costs.append({'molecule_id': r.molecule_id, 'group': r.group, 'fold': r.fold, 'inserted': inserted,
                      'base_rank': r.base_rank, 'with_rank': rank, 'pool_rr': r.base_rr, 'base_rr': r.with_rr,
                      'with_rr': after, 'delta': after-r.with_rr, 'delta_pool': after-r.base_rr})
    c3, costs = pd.DataFrame(c3), pd.DataFrame(costs)
    c3.to_csv(out / 'paired_scores.csv', index=False)
    costs.to_csv(out / 'paired_costs.csv', index=False)
    summary = {'class3': {}, 'costs': {}, 'pool_lengths': lengths, 'ranking': 'frozen tree, missing assembly provenance; extrapolative',
               'threshold': .02, 'slots': [2, 5, 10], 'bootstrap': '4000 replicates seed 20261107, descriptive/unadjusted', 'cost_ids': len(cost_ids)}
    for cond in ('exact', 'r0.7'):
        summary['class3'][cond] = {}
        for group in ('all', 'would-be A', 'would-be B', 'would-be 3'):
            t = c3[c3.condition.eq(cond)]
            if group != 'all':
                t = t[t.group.eq(group)]
            summary['class3'][cond][group] = {'n': len(t), 'baseline_mrr': float(t.base_rr.mean()), 'mrr': float(t.rr.mean()), 'paired': paired(t.delta)}
    for group, t in costs.groupby('group'):
        summary['costs'][group] = {'n': len(t), 'baseline_mrr': float(t.base_rr.mean()), 'mrr': float(t.with_rr.mean()),
                                  'paired': paired(t.delta), 'versus_pool': paired(t.delta_pool)}
    from benchmark.class3_radius.novelty import distribution
    clean = set(ALIAS_CLEAN.read_text().split())
    novelty = pd.read_csv(OLD / 'novelty.csv')
    subset = {'class3': {}, 'costs': {}, 'ids_sha256': file_hash(ALIAS_CLEAN),
              'scope': 'Conservative negative-alias exclusion only; not a complete provenance audit of historical models'}
    for cond in ('exact', 'r0.7'):
        subset['class3'][cond] = {}
        for group in ('all', 'would-be A', 'would-be B', 'would-be 3'):
            t = c3[c3.condition.eq(cond) & c3.molecule_id.isin(clean)]
            nv = novelty[novelty.condition.eq(cond) & novelty.molecule_id.isin(clean)]
            if group != 'all':
                t, nv = t[t.group.eq(group)], nv[nv.group.eq(group)]
            subset['class3'][cond][group] = {'n': len(t), 'baseline_mrr': float(t.base_rr.mean()),
                'mrr': float(t.rr.mean()), 'paired': paired(t.delta), 'nn_lib': distribution(nv.nn_lib)}
    for group, t in costs[costs.molecule_id.isin(clean)].groupby('group'):
        subset['costs'][group] = {'n': len(t), 'baseline_mrr': float(t.base_rr.mean()), 'mrr': float(t.with_rr.mean()),
                                'paired': paired(t.delta), 'versus_pool': paired(t.delta_pool)}
    summary['encoder_alias_clean_subset'] = subset
    write_json(out / 'scores.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['features', 'rank', 'read'])
    parser.add_argument('--arm', required=True, choices=('single_cut', 'brics_linker', 'scaffold_graft'))
    args = parser.parse_args()
    globals()[args.stage](args.arm)
