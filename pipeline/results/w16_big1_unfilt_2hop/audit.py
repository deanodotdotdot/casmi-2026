"""CPU-only, blind-formula W16 Big1B audit. Run with python -I; outputs stay here.

No production hook is installed. The generator and admission ledger are isolated.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import os
from pathlib import Path
import resource
import sys
import time

for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[_k] = '1'
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from scipy import sparse
from scipy.special import expit

from pipeline.paths import INPUTS
from pipeline.evaluation import boardsim_ac as BAC, boardsim_ac_data as BAD, dev04_cube as DC
from pipeline.evaluation import identity
from pipeline.formula import rules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG, mmp_edit_gen as MEG, structures
from pipeline.formula_to_isomer.lookup import Index
from pipeline.subformula_ranker.scorer import SubformulaRankerScorer
from pipeline.results.w15_ma1a_lite.read_guard import ReadGuard
from pipeline.results.w16_big1_unfilt_2hop import archived_prm as PRM
from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)
RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
SCRATCH = HERE / 'cache'
FOLDS = ['0', '1', '2', '3', '4']
ANCHORS = ['enveda_natural_products', 'timsbench_plant_standards']
CKPT = INPUTS / 'w13c1_subformula_v2/w13c1_subformula_v2_last.pt'
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096, includeChirality=False)


def log(s):
    print(time.strftime('%H:%M:%S'), s, flush=True)


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def fstr(fk):
    return ''.join(e + (str(int(n)) if n != 1 else '') for e, n in
                   zip(rules.ELEMENTS, rules.unpack_keys([int(fk)])[0]) if n)


def read_queries(guard):
    """The row predicate is inside every development payload read, including indirect readers."""
    mols = pq.read_table(INPUTS / 'dev04_cube/molecules.parquet',
                         filters=[('is_dev04', '==', True), ('fold', 'in', FOLDS)]).to_pandas()
    assert mols.is_dev04.all() and mols.fold.astype(str).isin(FOLDS).all()
    # This source is an unsplit dev04 manifest. Split it before opening any candidate/spectrum payload.
    raw = pq.read_table(INPUTS / 'eval_boardsim_ac/timstof_np_expanded.parquet',
                        filters=[('is_dev04', '==', True), ('fold', 'in', FOLDS)]).to_pandas()
    assigned = BAD.assign_congener_clusters(raw, tau_cluster=.72)
    dev = BAD.filter_manifest_by_split(assigned, split='dev_2_3')
    dev = dev[dev.in_primary_pool].copy()
    # Anchor readings are the explicitly requested dev04 datasets, independent of board split.
    anchors = assigned[assigned.dataset.isin(ANCHORS) & assigned.in_primary_pool].copy()
    pairs = set(zip(dev.dataset, dev.molecule_id))
    anchors = anchors[~anchors.apply(lambda r: (r.dataset, r.molecule_id) in pairs, axis=1)]
    anchors['board_split'] = 'anchor_dev04'
    q = pd.concat([dev, anchors], ignore_index=True).sort_values(['dataset', 'molecule_id'])
    q = q.reset_index(drop=True)
    q['in_dev23'] = q.board_split.eq('dev_2_3')
    assert set(q.molecule_id) <= guard.dev_ids
    protected = identity.load_protected(ROOT / 'legacy-pipeline/benchmark/frozen')['keys']
    assert not set(q.primary_key) & set(protected)
    return q


def context(q, guard):
    """Reuse the shipped score/cache interpretation, under predicated parquet reads."""
    guard.dev_ids=set(q.molecule_id.astype(str))
    # All indirect reads are restricted to the dev04 allowlist. The cube loader needs aligned rows.
    with guard.delegated_phase():
        return BAC.BoardSimContext(q, cache_dir=SCRATCH / 'board', load_bdn=False, load_reach=True, log=log)


def make_pool():
    path = SCRATCH / 'parents.parquet'
    if path.exists():
        return pq.read_table(path).to_pandas()
    idx = Index(INPUTS / 'formula_to_isomer/index')
    refkeys = np.load(INPUTS / 'isomer_rank/reference/keys.npy', allow_pickle=False)
    refkeys = {x.decode() if isinstance(x, bytes) else str(x) for x in refkeys}
    e180 = np.load(INPUTS / 'isomer_rank/e180_only_keys.npy', allow_pickle=False)
    banned = {x.decode() if isinstance(x, bytes) else str(x) for x in e180}
    banned |= set(identity.load_protected(ROOT / 'legacy-pipeline/benchmark/frozen')['keys'])
    t = idx.table.select(['key', 'smiles', 'formula_key', 'in_library'])
    t = t.filter(pc.equal(t['in_library'], True)).to_pandas()
    t = t[t.key.isin(refkeys) & ~t.key.isin(banned)].copy()
    t['parent_source'] = 'ref'
    c = pq.read_table(INPUTS / 'w12_coconut_glacier_parents/coconut_glacier_parents.parquet',
                       columns=['ik14', 'smiles', 'formula_key']).to_pandas().rename(columns={'ik14': 'key'})
    c['parent_source'] = 'coconut_glacier'
    pool = pd.concat([c, t[c.columns]], ignore_index=True)
    pool = pool[~pool.key.isin(banned)].drop_duplicates('key').reset_index(drop=True)
    pq.write_table(pa.Table.from_pandas(pool, preserve_index=False), path)
    return pool


def fp_chunk(smis):
    indptr, indices = [0], []
    for smi in smis:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            a = []
        else:
            Chem.RemoveStereochemistry(m)
            a = list(GEN.GetFingerprint(m).GetOnBits())
        indices.extend(a)
        indptr.append(len(indices))
    return np.array(indptr, dtype=np.int64), np.array(indices, dtype=np.int32)


def pool_fps(pool):
    path = SCRATCH / 'morgan4096.npz'
    if path.exists():
        return sparse.load_npz(path)
    chunks = [pool.smiles.iloc[s:s+4096].tolist() for s in range(0, len(pool), 4096)]
    mats = []
    # Parent plus three workers = four processes total.
    with ProcessPoolExecutor(max_workers=3) as ex:
        for i, (ptr, inds) in enumerate(ex.map(fp_chunk, chunks)):
            mats.append(sparse.csr_matrix((np.ones(len(inds), np.float32), inds, ptr), shape=(len(ptr)-1,4096)))
            if i % 16 == 0:
                log(f'parent fingerprints {i*4096}/{len(pool)}')
    mat = sparse.vstack(mats, format='csr')
    sparse.save_npz(path, mat)
    return mat


def retrieve(limit=0):
    SCRATCH.mkdir(exist_ok=True)
    with ReadGuard(HERE / 'retrieval_read_guard.json') as guard:
        q = read_queries(guard)
        if limit:
            q = q.iloc[:limit].copy()
        q.to_json(SCRATCH / 'queries.json', orient='records')
        log(f'{len(q)} queries; reading full parent pool')
        pool = make_pool()
        mat = pool_fps(pool)
        norms = np.sqrt(np.asarray(mat.sum(axis=1)).ravel())
        log(f'parent pool {len(pool)}, nnz={mat.nnz}')
        ids = q.molecule_id.tolist()
        base = pq.read_table(INPUTS / 'dev04_cube/base_candidates.parquet',
                             filters=[('molecule_id', 'in', ids)]).to_pandas()
        scorer = SubformulaRankerScorer(CKPT, device='cpu', spec_batch_size=16, use_amp=False)
        scorer.model.eval()
        encs, formula_map, shortmap = {}, {}, {}
        spectra = {}
        for ds, g in q.groupby('dataset'):
            mids = g.molecule_id.tolist()
            sp = pq.read_table(DC._spectra_parquet_for(ds), filters=[('molecule_id','in',mids)]).to_pandas()
            for mid, sg in sp.groupby('molecule_id'):
                spectra[mid] = sg.to_dict('records')
        for (ds,mid), g in base.groupby(['dataset','molecule_id']):
            # Blind surviving predicted formulas: no is_answer removal, formula labels never used here.
            fg = g.groupby('formula_key', sort=False).formula_llr_fix3.max().sort_values(ascending=False, kind='stable')
            formula_map[mid] = [(int(k),float(v)) for k,v in fg.iloc[:3].items()]
            shortmap[mid] = set(g.loc[g.in_shortlist,'key'])
        dump(SCRATCH / 'formulas.json', formula_map)
        rows, timing = [], []
        with gzip.open(HERE / 'parent_top25.jsonl.gz','wt') as out:
            for qi, qr in q.iterrows():
                mid = qr.molecule_id
                fm = formula_map.get(mid, [])
                if not fm or mid not in spectra:
                    log(f'no blind formula/spectra: {mid}')
                    continue
                t0 = time.perf_counter()
                enc = scorer.encode_molecule_spectra({0:spectra[mid]}, {0:fstr(fm[0][0])}, infer_missing_adduct=True).get(0)
                if enc is None:
                    continue
                logits = np.asarray(enc['mean_fp_logits'], np.float32)
                encs[mid] = logits
                pred = expit(logits[:4096])
                scores = np.asarray(mat @ pred).ravel() / np.maximum(norms * np.linalg.norm(pred), 1e-12)
                acc = set(str(qr.accepted_keys_csv).split(',')) | {qr.primary_key}
                nfetch, good = 256, []
                while True:
                    take = min(nfetch, len(scores))
                    ix = np.argpartition(-scores, take-1)[:take]
                    ix = ix[np.lexsort((ix,-scores[ix]))]
                    k2s = dict(zip(pool.key.iloc[ix],pool.smiles.iloc[ix]))
                    exc = BAD.compute_congener_exclusions(acc, qr.primary_smiles, k2s,
                                                         regime='tier3b',tau_cluster=.72)
                    exc |= shortmap.get(mid,set())
                    good = [int(j) for j in ix if pool.key.iat[int(j)] not in exc]
                    if len(good)>=25 or take==len(scores):
                        break
                    nfetch *= 2
                qfp = BAD.morgan2048_fp(qr.primary_smiles)
                for rank, j in enumerate(good[:25],1):
                    p = pool.iloc[j]
                    tan = float(DataStructs.TanimotoSimilarity(qfp,BAD.morgan2048_fp(p.smiles)))
                    assert tan < .72 and p.key not in acc and p.key not in shortmap.get(mid,set())
                    r = dict(dataset=qr.dataset,molecule_id=mid,fold=str(qr.fold),is_dev04=True,
                             in_dev23=bool(qr.in_dev23),cluster_id=qr.cluster_id,parent_rank=rank,
                             parent_key=p.key,parent_smiles=p.smiles,parent_formula_key=int(p.formula_key),
                             parent_formula=fstr(p.formula_key),parent_source=p.parent_source,
                             score_fp_cosine=float(scores[j]),tanimoto_eval_only=tan,prefetch=take)
                    rows.append(r)
                    out.write(json.dumps(r)+'\n')
                out.flush()
                timing.append(time.perf_counter()-t0)
                if qi%20==0:
                    log(f'retrieval {qi}/{len(q)} mean={np.mean(timing):.3f}s/mol')
        np.savez_compressed(SCRATCH / 'query_h1.npz', **encs)
        dump(HERE/'retrieval_timing.json',dict(n_queries=len(q),scored_queries=len(timing),n_parents=len(pool),
             seconds=float(sum(timing)),mean_seconds=float(np.mean(timing)),
             peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
             method='W13-C1 H1 sigmoid Morgan4096 FP cosine; all masses; formula-conditioned on blind Rank1',
             no_delta_gate=True,tau_cluster=.72,shortlist_excluded=True))
    log('retrieval complete')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['retrieve'])
    ap.add_argument('--limit',type=int,default=0)
    a = ap.parse_args()
    retrieve(a.limit)
