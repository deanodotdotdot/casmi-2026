"""Frozen-tree compatibility path without unaudited embeddings or invented edits.

Historical channel probabilities remain fixed. New structures use only defined
RDKit/visible-analogue/fragment features. All unavailable features are NaN, which
the shipped trees explicitly support. This is an uncalibrated distribution shift,
not an assertion that the original trained channel supports evolutionary paths.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from rankers.dn15_search.run import (BUILD, RESULTS, OLD, PREVIOUS, CONTROL, CFG,
                                     read_gz, write_json, save_gz, worker_init)
from rankers.dn15_search.search import ARMS
from predict.class3.channel import FEATURES, COL

MISSING = ('n_prov', 'n_rel', 'rel_rank', 'rel_sim', 'rel_cos', 'single', 'n_edits',
           'products_min', 'edit_prior', 'tan_rel', 'rk_score', 'rk_rank', 'rk_z',
           'rk_gap', 'np', 'sa', 'np_rank')


def compatible_features(smiles, analogues, rows):
    """All list-relative values refer to this separately scored subchannel."""
    from predict.scorers.analogue import fingerprint, tanimoto, P
    from predict.scorers import frag2 as F
    from predict.class3.channel import FR_COLUMNS
    n = len(smiles)
    X = np.full((n, len(FEATURES)), np.nan)
    if not n:
        return X
    refs = [(r, fingerprint(r['smiles'])) for r in analogues[:100]]
    refs = [(r, f) for r, f in refs if f is not None]
    f = [fingerprint(s) for s in smiles]
    ok = np.array([v is not None for v in f])
    if refs and ok.any():
        T = tanimoto(np.stack([v for v in f if v is not None]), np.stack([v for _, v in refs]))
        cos = np.clip([r['values'][1] for r, _ in refs], 0, None)
        ent = np.clip([r['values'][2] for r, _ in refs], 0, None)
        for c, v in (('ap', (T * cos ** P).max(1)), ('ap_ent', (T * ent ** P).max(1)),
                     ('tan_max', T.max(1)), ('n50', (T >= .5).sum(1))):
            X[ok, COL[c]] = v
    # The shared routine also computes learned loss columns that this channel
    # discards. Supply an inert table so even the unused fitted artifact is not
    # read. FR_COLUMNS are mathematically independent of this argument.
    fx = F.molecule_features([F.structure(s) for s in smiles], F.spectra_of(rows),
                             loss_llr=np.zeros((len(F.LOSSES), 2, 2)))
    for c in FR_COLUMNS:
        X[:, COL['fr_' + c]] = fx[:, F.COLUMNS.index('frag2_' + c)]
    X[:, COL['n_cand']] = np.log1p(n)
    X[:, COL['top_sim']] = max((r['values'][0] for r in analogues[:100]), default=np.nan)
    X[:, COL['n_spectra']] = len(rows)
    return X


def clear_query_caches():
    from predict.scorers import frag2
    for v in vars(frag2).values():
        if callable(getattr(v, 'cache_clear', None)):
            v.cache_clear()
    for name in ('_CACHE', '_STRUCTURES', '_STRUCT_CACHE'):
        v = getattr(frag2, name, None)
        if isinstance(v, dict):
            v.clear()


def score_one(task):
    from predict.class3.channel import ChannelModel, edit_prior
    from predict.class3.generate import inchikey14
    from rankers.class3_round10.rank import as_candidates
    arm, job, rows, base_prob = task
    name = f"{job['molecule_id']}_{job['condition']}.json.gz"
    output = BUILD / arm / 'scores' / name
    if output.exists():
        return None
    model = ChannelModel.read(CFG['model'])
    extra = read_gz(BUILD / arm / name)['extra']
    extra = sorted(extra, key=lambda c: c['smiles'])
    records = list(base_prob)
    if extra:
        X = compatible_features([c['smiles'] for c in extra], job['refs'], rows)
        p = model.trees.proba(X)
        records += [{'smiles': c['smiles'], 'mass': c['mass'], 'p': float(v), 'source': 'new_missing_features',
                     'key': c['key'], 'inchikey14': inchikey14(c['smiles'])}
                    for c, v in zip(extra, p)]
    fallback = False
    base = read_gz(BUILD / CONTROL / name)['base']
    if base and not base_prob:
        # A newly reached query can lack historical probabilities because the
        # prior experiment proved it unreachable. Score its old candidates with
        # the same missing-encoder path; retain only genuinely defined priors.
        fallback = True
        base = sorted(base, key=lambda c: c['smiles'])
        X = compatible_features([c['smiles'] for c in base], job['refs'], rows)
        cs = as_candidates(base)
        X[:, COL['edit_prior']] = edit_prior(cs, model.prior, model.prior_default)
        p = model.trees.proba(X)
        records += [{'smiles': c['smiles'], 'mass': c['mass'], 'p': float(v), 'source': 'legacy_missing_encoder'}
                    for c, v in zip(base, p)]
    save_gz(output, {'records': records, 'baseline_probability_fallback': fallback})
    clear_query_caches()
    from predict.class3 import generate
    generate._IK14.clear()
    return None


def rank(arm):
    from predict.paths import input_path, file_hash
    import torch
    torch.set_num_threads(4)  # numerical pin; no encoder is called
    path = RESULTS / f'{arm}_ranking.json'
    if path.exists():
        raise FileExistsError(path)
    ppath = PREVIOUS / 'build/c3_followups/probabilities.parquet'
    assert file_hash(ppath) == json.loads((OLD / 'ranking_run.json').read_text())['probabilities_sha256']
    old = pd.read_parquet(ppath)
    old = old[old.arm.eq(CONTROL)]
    saved = {key: g[['smiles', 'mass', 'p']].assign(source='frozen_baseline').to_dict('records')
             for key, g in old.groupby(['molecule_id', 'condition'])}
    paired = pd.read_csv(RESULTS / f'{arm}_paired.csv')
    # Every potential nonzero RR and all cross-fit costs are scored. Zero reach
    # proves RR=0 without running the expensive feature computation.
    needed = paired[(paired.reached | paired.cost_id) & paired.added.gt(0)]
    required = set(zip(needed.molecule_id, needed.condition))
    queries = pd.read_parquet(input_path('build/benchmark/tier1_queries.parquet'))
    queries = {m: t.reset_index(drop=True) for m, t in queries.groupby('molecule_id') if m in set(needed.molecule_id)}
    jobs = read_gz(BUILD / 'generation_inputs.json.gz')
    tasks = [(arm, j, queries[j['molecule_id']], saved.get((j['molecule_id'], j['condition']), []))
             for j in jobs if (j['molecule_id'], j['condition']) in required]
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0)),
                             mp_context=get_context('spawn'), initializer=worker_init) as pool:
        for i, _ in enumerate(pool.map(score_one, tasks, chunksize=1), 1):
            if i % 100 == 0:
                print(f'Scored {arm} {i}/{len(tasks)}; {time.monotonic()-started:.1f}s', flush=True)
    write_json(path, {'arm': arm, 'scored_jobs': len(tasks), 'seconds': time.monotonic()-started,
                      'torch_threads': 4, 'encoder_calls': 0, 'model_sha256': file_hash(Path(CFG['model'])),
                      'baseline_probability_sha256': file_hash(ppath), 'missing_features': list(MISSING),
                      'score_source_sha256': file_hash(Path(__file__)),
                      'subchannel_features': 'new candidates scored separately; historical probabilities unchanged',
                      'caveat': 'Frozen trees with missing-feature routing; evolutionary structures are out of distribution. No fitted calibration.'})


def read(arm):
    from benchmark.class3_radius.core import BY_NAME, fp64, select_radius, fingerprint, generic_scaffold
    from benchmark.class3_radius.read1 import pool_window, RowStructures, row_hidden_fn, base_length
    from benchmark.conditions import hidden_candidate_keys
    from benchmark.scorer import key_and_composition
    from predict.class3.generate import Candidate
    from predict.class3.channel import select
    from rankers.class3.common import shifted
    output = RESULTS / f'{arm}_scored.csv'
    if output.exists():
        raise FileExistsError(output)
    paired = pd.read_csv(RESULTS / f'{arm}_paired.csv')
    answers = pd.read_parquet(BUILD / 'evaluation_only.parquet').drop_duplicates('molecule_id').set_index('molecule_id')
    baseline_p = pd.read_parquet(PREVIOUS / 'build/c3_followups/probabilities.parquet')
    baseline_p = baseline_p[baseline_p.arm.eq(CONTROL)]
    probabilities = {(m, c): t[['smiles', 'mass', 'p']].to_dict('records')
                     for (m, c), t in baseline_p.groupby(['molecule_id', 'condition'])}
    fallback_jobs = 0
    if arm != CONTROL:
        for path in sorted((BUILD / arm / 'scores').glob('*.json.gz')):
            mid, cond = path.name.removesuffix('.json.gz').rsplit('_', 1)
            doc = read_gz(path)
            probabilities[(mid, cond)] = doc['records']
            fallback_jobs += doc['baseline_probability_fallback']
    masses = sorted({round(r['mass'], 6) for group in probabilities.values() for r in group if r['p'] >= .02})
    window, pool_rows = pool_window(np.array(masses))
    structures = RowStructures(window.smiles)
    pool = {k: [m for m, _ in values] for k, values in pool_rows.items()}
    forbidden = frozenset(hidden_candidate_keys(1, 'class3'))
    reached = sorted(set(paired.loc[paired.condition.ne('class1') & paired.reached, 'molecule_id']))
    lengths = base_length(answers.loc[reached].reset_index(), forbidden)
    assert lengths['below_9'] == 0
    old = pd.read_csv(OLD / 'class3_per_molecule.csv')
    old = old[old.arm.eq(CONTROL)].set_index(['molecule_id', 'condition'])
    c3, insertions, key_cache = [], {}, {}
    def kc(smiles):
        if smiles not in key_cache:
            key_cache[smiles] = key_and_composition(smiles)
        return key_cache[smiles]
    for j in paired.itertuples(index=False):
        key = (j.molecule_id, j.condition)
        proba = probabilities.get(key, [])
        scored = sorted([(Candidate(r['smiles'], r['mass'], key=r.get('key'), inchikey14=r.get('inchikey14')), r['p'])
                         for r in proba if r['p'] >= .02],
                        key=lambda p: (-p[1], p[0].smiles))
        if j.cost_id and j.condition in ('class1', 'exact'):
            insertions[key] = len(select(scored, .02, 3, pool))
        if j.condition == 'class1':
            continue
        if not j.reached:
            rr, slot, inserted = 0., 0, None
        else:
            smi = answers.at[j.molecule_id, 'answer']
            f = fingerprint(smi)
            hidden = row_hidden_fn(BY_NAME[j.condition], fp64(f[None, :])[0], generic_scaffold(smi), structures)
            chosen = select_radius(scored, .02, 3, pool_rows, forbidden, hidden)
            accepted = [kc(s) for s in smi.split(';')]
            slot = next((s for s, c in zip((2, 5, 10), chosen) if kc(c.smiles) in accepted), 0)
            rr, inserted = 1 / slot if slot else 0., len(chosen)
        b = old.loc[key]
        if arm == CONTROL or j.added == 0:
            assert abs(rr - b.rr) < 1e-14, (key, rr, b.rr)
        c3.append({**j._asdict(), 'rr': rr, 'slot': slot, 'inserted': inserted, 'delta_rr': rr - b.rr})
        key_cache.clear()
        from predict import merge
        from predict.class3 import generate
        merge.METRIC_KEYS.clear()
        generate._IK14.clear()
    pd.DataFrame(c3).to_csv(output, index=False)
    oldcost = pd.read_csv(OLD / 'cost_per_molecule.csv')
    oldcost = oldcost[oldcost.arm.eq(CONTROL)]
    costs = []
    for r in oldcost.itertuples(index=False):
        cond = 'class1' if r.group == 'class1_refs' else 'exact'
        n = insertions[(r.molecule_id, cond)]
        rank = shifted(r.base_rank, n, (2, 5, 10))
        rr = 1 / rank if rank else 0.
        if arm == CONTROL:
            assert n == r.inserted and abs(rr - r.with_rr) < 1e-14
        costs.append({'molecule_id': r.molecule_id, 'group': r.group, 'fold': r.fold, 'arm': arm,
                      'inserted': n, 'base_rank': r.base_rank, 'with_rank': rank, 'pool_rr': r.base_rr,
                      'base_rr': r.with_rr, 'with_rr': rr, 'delta': rr-r.with_rr, 'delta_pool': rr-r.base_rr})
    pd.DataFrame(costs).to_csv(RESULTS / f'{arm}_cost.csv', index=False)
    write_json(RESULTS / f'{arm}_selection.json', {'class3_rows': len(c3), 'cost_rows': len(costs),
               'baseline_probability_fallback_jobs': fallback_jobs, 'exact_pool_lengths': lengths,
               'rule': {'threshold': .02, 'slots': [2, 5, 10]},
               'control_scores_reproduced': arm == CONTROL, 'crossfit2_cost_n': 609})
    print(f'Selection complete: {arm}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=('rank', 'read'))
    ap.add_argument('--arm', required=True, choices=(CONTROL, *ARMS))
    args = ap.parse_args()
    (rank if args.stage == 'rank' else read)(args.arm)
