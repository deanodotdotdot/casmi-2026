"""Build the seven populations (data/P1..P7.parquet) with the final-slice molecules and keys removed first.

P1 tier-1 slices np+tb minus final slice; P2 COCONUT CSV (deduplicated on the metric key); P3 pool tier A;
P4 pool random sample (2 M rows, p per row group); P5 absent cohort dev rows; P6 temporal panel dev rows;
P7 NP67 sample (2 M in-range rows drawn per shard).  Metric keys for P2 and P7 are computed here, before anything else.
Run: .venv/bin/python -I -B build_pops.py [P1 P2 ...]  (no argument = all missing populations).
"""
import sys
sys.path.insert(0, '/tmp/claude-1001/-home-dean-mass-spec/2677d3d2-19ce-4ce3-868b-86cf541dc592/scratchpad/bounds')
from common import *  # noqa: F401,F403
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from multiprocessing import get_context

WORKERS = 28
SEED = 20261108
N_TARGET = 2_000_000


def chunks(seq, n):
    return [seq[i:i + n] for i in range(0, len(seq), n)]


# ---- workers (module-level, spawn-safe, no large globals) ------------------------------------------------------------

def pool_inrange_rg(args):
    rg, lo, hi = args
    f = pq.ParquetFile(POOL)
    m = f.read_row_group(rg, columns=['exact_mass']).column(0).to_numpy()
    return rg, int(((m >= lo) & (m <= hi)).sum())


def pool_sample_rg(args):
    rg, p, lo, hi, excl_path = args
    excl = set(open(excl_path).read().split())
    rng = np.random.default_rng([SEED, 7, rg])
    f = pq.ParquetFile(POOL)
    cols = ['molecule_key', 'smiles', 'exact_mass', 'tier', 'cid', 'in_coconut', 'in_library']
    t = f.read_row_group(rg, columns=cols).to_pandas()
    keep = (t['exact_mass'] >= lo) & (t['exact_mass'] <= hi) & (rng.random(len(t)) < p)
    t = t.loc[keep].copy()
    n_drop = int(t['molecule_key'].isin(excl).sum())
    t = t.loc[~t['molecule_key'].isin(excl)]
    t['rg'] = rg
    return t, n_drop


def np67_shard_counts(path):
    m = pq.read_table(path, columns=['mass']).column(0).to_numpy()
    return int(np.nansum((m >= MASS_LO) & (m <= MASS_HI)))


def np67_shard_sample(args):
    i, shard, parsed, n_take = args
    rng = np.random.default_rng([SEED, 67, i])
    s = pq.read_table(shard, columns=['idx', 'smiles', 'block', 'np_score', 'pathway']).to_pandas()
    p = pq.read_table(parsed, columns=['idx', 'mass', 'formula', 'composition', 'charge']).to_pandas()
    assert (s['idx'].values == p['idx'].values).all(), shard
    in_range = np.flatnonzero((p['mass'].values >= MASS_LO) & (p['mass'].values <= MASS_HI))
    if n_take >= len(in_range):
        take = in_range
    else:
        take = rng.choice(in_range, size=n_take, replace=False)
    take = np.sort(take)
    out = s.iloc[take].copy()
    for c in ('mass', 'formula', 'composition', 'charge'):
        out[c] = p[c].values[take]
    return out


# ---- populations --------------------------------------------------------------------------------------------------

def stage_p1(final_ids, excl):
    t = pd.read_parquet(TIER1)
    t = t[t['slice'].isin(['np', 'tb'])]
    n0 = len(t)
    t = t[~t['molecule_id'].isin(final_ids)]
    log(f'P1: {n0} np+tb rows, {len(t)} after dropping final-slice molecule_ids')
    t = t.rename(columns={'np_score': 'file_np_score'})[['molecule_id', 'molecule_key', 'inchikey14', 'smiles', 'exact_mass', 'molecular_formula', 'slice', 'file_np_score', 'in_coconut']]
    t.to_parquet(DATA / 'P1.parquet', index=False)


def stage_p3(final_ids, excl):
    # tier A: read per row group and filter (the table is sorted by mass; tier is a dictionary column)
    f = pq.ParquetFile(POOL)
    frames = []
    for rg in range(f.metadata.num_row_groups):
        t = f.read_row_group(rg, columns=['molecule_key', 'smiles', 'exact_mass', 'tier', 'cid', 'in_coconut', 'in_library', 'in_taxonomy', 'in_pathway', 'in_chebi'])
        d = t.to_pandas()
        frames.append(d[d['tier'] == 'A'])
    t = pd.concat(frames, ignore_index=True)
    n0 = len(t)
    t = t[~t['molecule_key'].isin(excl)].reset_index(drop=True)
    log(f'P3 tier A: {n0} rows, {len(t)} after dropping final-slice keys')
    t.to_parquet(DATA / 'P3.parquet', index=False)


def stage_p4(final_ids, excl, pool):
    f = pq.ParquetFile(POOL)
    ncol = f.schema_arrow.get_field_index('exact_mass')
    # in-range rows: row groups fully inside by statistics, boundary groups by reading the mass column
    inrange = []
    tasks = []
    for rg in range(f.metadata.num_row_groups):
        st = f.metadata.row_group(rg).column(ncol).statistics
        n = f.metadata.row_group(rg).num_rows
        if st.min >= MASS_LO and st.max <= MASS_HI:
            inrange.append((rg, n))
        elif st.max < MASS_LO or st.min > MASS_HI:
            inrange.append((rg, 0))
        else:
            tasks.append((rg, MASS_LO, MASS_HI))
    for rg, n in pool.imap_unordered(pool_inrange_rg, tasks):
        inrange.append((rg, n))
    total_in = sum(n for _, n in inrange)
    p = N_TARGET / total_in
    log(f'P4: {f.metadata.num_rows} rows in the pool, {total_in} in range ({MASS_LO}-{MASS_HI} by the pool mass); sampling rate {p:.5f}')
    excl_path = DATA / 'excl_keys.txt'
    tasks = [(rg, p, MASS_LO, MASS_HI, str(excl_path)) for rg, n in inrange if n > 0]
    frames, dropped = [], 0
    for t, nd in pool.imap_unordered(pool_sample_rg, tasks, chunksize=1):
        frames.append(t)
        dropped += nd
    t = pd.concat(frames, ignore_index=True)
    log(f'P4: {len(t)} sampled rows; {dropped} dropped as final-slice keys')
    t.to_parquet(DATA / 'P4.parquet', index=False)


def stage_p5(final_ids, excl):
    d = json.load(open(COHORT))
    ci = d['columns'].index('split')
    rows = [r for r in d['rows'] if r[ci] == 'dev']  # only the dev split is retained in memory from here on
    d2 = pd.DataFrame(rows, columns=d['columns'])
    d = None
    t = d2[['molecule_id', 'molecule_key', 'smiles', 'exact_mass', 'chem_class', 'np_score', 'primary_lib', 'stratum', 'source', 'in_tier1', 'in_exclude_keys', 'in_competition_train']].copy()
    n0 = len(t)
    t = t[~t['molecule_key'].isin(excl)]
    log(f'P5 absent cohort dev: {n0} rows, {len(t)} after dropping final-slice keys')
    t.to_parquet(DATA / 'P5.parquet', index=False)


def stage_p6(final_ids, excl):
    p = json.load(open(PANEL))
    rows = [m for m in p['molecules'] if m['split'] == 'dev']  # only the dev split is retained in memory from here on
    t = pd.DataFrame(rows)[['molecule_key', 'smiles', 'exact_mass', 'inchikey14', 'pool_cid', 'deposition_cid', 'np_score', 'np_like', 'source', 'tier1', 'tier2', 'documented']]
    p = None
    n0 = len(t)
    t = t[~(t['molecule_key'].isin(excl) | t['inchikey14'].isin(excl))]
    log(f'P6 temporal dev: {n0} rows, {len(t)} after dropping final-slice keys')
    t.to_parquet(DATA / 'P6.parquet', index=False)


def stage_p2(final_ids, excl, pool):
    cols = ['identifier', 'canonical_smiles', 'standard_inchi_key', 'molecular_formula', 'exact_molecular_weight', 'formal_charge',
            'np_classifier_pathway', 'np_classifier_superclass', 'np_classifier_class', 'np_classifier_is_glycoside',
            'contains_sugar', 'contains_ring_sugars', 'contains_linear_sugars', 'np_likeness', 'heavy_atom_count', 'annotation_level', 'total_atom_count']
    t = pd.read_csv(COCONUT, usecols=cols, dtype=str)
    log(f'P2: {len(t)} rows in the CSV')
    t = t[t['canonical_smiles'].notna() & (t['canonical_smiles'] != '')].copy()
    t['icb'] = t['standard_inchi_key'].str[:14]
    uniq = sorted(set(t['canonical_smiles']))
    log(f'P2: {len(uniq)} distinct SMILES; computing metric keys')
    keys = {}
    for ch, ks in zip(chunks(uniq, 2000), pool.imap(metric_keys_chunk, chunks(uniq, 2000), chunksize=1)):
        keys.update(zip(ch, ks))
    t['metric_key'] = t['canonical_smiles'].map(keys)
    n0 = len(t)
    bad = int(t['metric_key'].isna().sum())
    drop_final = t['metric_key'].isin(excl) | t['icb'].isin(excl)
    t = t[~drop_final & t['metric_key'].notna()]
    log(f'P2: {n0} rows with SMILES; {bad} without a metric key (kept out); {int(drop_final.sum())} dropped as final-slice keys; {len(t)} rows left')
    # one row per metric key, preferring a row with an NPClassifier annotation (2D molecules, stereoisomer rows collapsed)
    t['_has'] = t['np_classifier_pathway'].notna().astype(int)
    t = t.sort_values('_has', ascending=False, kind='stable').drop_duplicates('metric_key', keep='first').drop(columns='_has').reset_index(drop=True)
    log(f'P2: {len(t)} unique metric keys')
    t.to_parquet(DATA / 'P2.parquet', index=False)


def stage_p7(final_ids, excl, pool):
    import glob
    shards = sorted(glob.glob(str(NP67 / 'shards' / 'part-*.parquet')))
    parsed = [p.replace('/shards/', '/parsed/') for p in shards]
    counts = pool.map(np67_shard_counts, parsed, chunksize=1)
    total = int(sum(counts))
    log(f'P7: {len(shards)} shards, {total} in-range rows (parsed mass 157-1159)')
    # proportional allocation of the 2 M sample (largest-remainder rounding)
    exact = N_TARGET * np.array(counts, float) / total
    n_take = np.floor(exact).astype(int)
    for j in np.argsort(-(exact - n_take))[:N_TARGET - n_take.sum()]:
        n_take[j] += 1
    tasks = [(i, shards[i], parsed[i], int(n_take[i])) for i in range(len(shards))]
    frames = list(pool.imap_unordered(np67_shard_sample, tasks, chunksize=1))
    t = pd.concat(frames, ignore_index=True).sort_values('idx').reset_index(drop=True)
    log(f'P7: {len(t)} rows sampled; computing metric keys')
    smi = t['smiles'].tolist()
    keys = []
    for ks in pool.imap(metric_keys_chunk, chunks(smi, 2000), chunksize=1):
        keys.extend(ks)
    t['metric_key'] = keys
    n0 = len(t)
    bad = int(t['metric_key'].isna().sum())
    drop = t['metric_key'].isin(excl) | t['block'].isin(excl)
    t = t[~drop & t['metric_key'].notna()].reset_index(drop=True)
    log(f'P7: {n0} sampled; {bad} no metric key (dropped); {int(drop.sum())} dropped as final-slice keys/blocks; {len(t)} left')
    t.to_parquet(DATA / 'P7.parquet', index=False)


if __name__ == '__main__':
    want = sys.argv[1:] or POPS
    final_ids, excl = load_exclusion()
    (DATA / 'excl_keys.txt').write_text('\n'.join(sorted(excl)) + '\n')
    log(f'exclusion: {len(final_ids)} final-slice molecule_ids, {len(excl)} keys/blocks')
    ctx = get_context('spawn')
    need_pool = any(p in want and not (DATA / f'{p}.parquet').exists() for p in ('P2', 'P4', 'P7'))
    pool = ctx.Pool(WORKERS) if need_pool else None
    t0 = time.time()
    for p in want:
        if (DATA / f'{p}.parquet').exists():
            log(f'{p} exists, skipping')
            continue
        if p == 'P1': stage_p1(final_ids, excl)
        elif p == 'P2': stage_p2(final_ids, excl, pool)
        elif p == 'P3': stage_p3(final_ids, excl)
        elif p == 'P4': stage_p4(final_ids, excl, pool)
        elif p == 'P5': stage_p5(final_ids, excl)
        elif p == 'P6': stage_p6(final_ids, excl)
        elif p == 'P7': stage_p7(final_ids, excl, pool)
        log(f'{p} done ({time.time()-t0:.0f}s elapsed)')
    if pool:
        pool.close(); pool.join()
