"""Private staged runner: prepare, generate, coverage, features, rank, read.

Run with MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec and python -I. The
generation process receives a physically separate, allowlisted input artifact.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import gzip
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

from predict.paths import input_path, file_hash
from predict.class3.generate import Candidate, Relative
from rankers.dn15_formula.generators import ARMS, NEW_CAP, Query

BUILD = ROOT / 'build/dn15_formula'
RESULTS = ROOT / 'results/dn15/formula'
PREVIOUS = Path('/home/dean/mass-spec-c3-round10')
OLD = PREVIOUS / 'results/c3_followups'
CONTROL = 'mass_feasible'
CFG = {'model': str(PREVIOUS / 'predict/class3/channel_c3.json'), 'slots': [2, 5, 10],
       'threshold': .02, 'gate_library': False, 'relatives': 20, 'max_candidates': 300,
       'pairs': True, 'relative_selection': 'mass_feasible'}
SPECTRUM_COLUMNS = ['ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'adduct']
W = {}


def write_json(path, obj):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def write_gz(path, obj):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with gzip.open(tmp, 'wt') as f:
        json.dump(obj, f, allow_nan=False)
    tmp.replace(path)


def read_gz(path):
    with gzip.open(path, 'rt') as f:
        return json.load(f)


def source_pin(stage):
    current = {p.name: file_hash(p) for p in Path(__file__).parent.glob('*.py') if p.name != 'report.py'}
    path = BUILD / f'{stage}_source.json'
    if path.exists():
        assert json.loads(path.read_text()) == current, 'source changed: preserve run before any replacement'
    else:
        write_json(path, current)
    return current


def prepare():
    from benchmark.class3_radius.dump import deep_lists
    from benchmark.conditions import hidden_candidate_keys, twin_observation_keys
    from benchmark.aliases import consensus_masses
    decision = RESULTS / 'DECISIONS.md'
    assert decision.exists(), 'decisions must precede all comparative reads'
    panel = json.loads((OLD / 'panel.json').read_text())
    inputs = {PREVIOUS / 'build/c3_followups/jobs.parquet': panel['jobs_sha256'],
              PREVIOUS / 'build/c3_followups/analogues_class1.parquet': panel['class1_deep_sha256'],
              PREVIOUS / 'build/radius/analogues_deep.parquet': panel['class3_deep_sha256']}
    validation = json.loads((OLD / 'validation.json').read_text())
    inputs.update({input_path(p): h for p, h in validation['input_sha256'].items()})
    inputs[Path(CFG['model'])] = json.loads((OLD/'ranking_run.json').read_text())['model_sha256']
    inputs[PREVIOUS/'predict/merge_params.json'] = validation['source_sha256']['predict/merge_params.json']
    clean_ids=Path('/home/dean/mass-spec-dn15-manager/results/dn15/manager/encoder_alias_clean_dev_ids.txt')
    assert clean_ids.exists(), 'manager encoder provenance subset must be pinned before reads'
    inputs[clean_ids]=file_hash(clean_ids)
    for p, h in inputs.items():
        assert file_hash(p) == h, p
    jobs = pd.read_parquet(PREVIOUS/'build/c3_followups/jobs.parquet')
    final_ids = set((ROOT/'benchmark/frozen/final_slice_t1.txt').read_text().splitlines())
    assert not set(jobs.molecule_id) & final_ids
    assert jobs.molecule_id.nunique() == 2146 and len(jobs) == 4901
    masses = consensus_masses(1)
    assert all(abs(r.mass-masses.loc[r.molecule_id]) < 1e-10 for r in jobs.itertuples())
    deep = {'class1': deep_lists(PREVIOUS/'build/c3_followups/analogues_class1.parquet'),
            'class3': deep_lists(PREVIOUS/'build/radius/analogues_deep.parquet')}
    hidden = hidden_candidate_keys(1, 'class3')
    p = pd.read_parquet(input_path('build/ranker/pool_A.parquet'), columns=['molecule_key','smiles'])
    smiles = dict(zip(p.molecule_key, p.smiles))
    q = pd.read_parquet(input_path('build/benchmark/tier1_queries.parquet'), columns=['molecule_id', *SPECTRUM_COLUMNS])
    q = q[q.molecule_id.isin(set(jobs.molecule_id))]
    spectra = {m: [[list(map(float, r.ms2_mzs)), list(map(float, r.ms2_normalized_intensities)),
                    float(r.precursor_mz), str(r.adduct)] for r in t.itertuples(index=False)]
               for m, t in q.groupby('molecule_id', sort=False)}
    safe, hidden_collisions = [], 0
    for j in jobs.itertuples(index=False):
        source = deep['class1' if j.condition == 'class1' else 'class3'].get(j.molecule_id, {})
        if j.condition != 'class1':
            hidden_collisions += len(set(j.keys) & hidden)
        refs = [[k, smiles.get(k), rank+1, *[float(v) for v in source[k]]]
                for rank, k in enumerate(j.keys)]
        safe.append({'molecule_id': j.molecule_id, 'condition': j.condition,
                     'mass': float(j.mass), 'references': refs, 'spectra': spectra[j.molecule_id]})
    assert hidden_collisions == 0
    write_gz(BUILD/'generation_inputs.json.gz', safe)
    # Separate evaluator-owned state; never loaded by generation workers.
    evaluation = jobs.drop(columns=['keys']).to_dict('records')
    write_gz(BUILD/'evaluation_inputs.json.gz', evaluation)
    exclusions = {p: {'sha256': file_hash(ROOT/p), 'lines': len((ROOT/p).read_text().splitlines())}
                  for p in ('benchmark/frozen/exclude_keys.txt', 'benchmark/frozen/exclude_alias_keys.txt',
                            'benchmark/frozen/final_slice_t1.txt', 'benchmark/frozen/alias_keys_t1.json')}
    reused = {str(OLD/n): file_hash(OLD/n) for n in ('panel.json','generation.csv','class3_per_molecule.csv',
                                                  'cost_per_molecule.csv','cost_base.csv','novelty.csv')}
    record = {**panel, 'arms': list(ARMS), 'decision_sha256': file_hash(decision),
              'inputs': {str(p): h for p, h in inputs.items()}, 'reused_results': reused,
              'generator_input_sha256': file_hash(BUILD/'generation_inputs.json.gz'),
              'generator_fields': list(safe[0]), 'reference_fields': ['key','smiles','rank','sim','cos','ent','dm'],
              'spectrum_fields': SPECTRUM_COLUMNS, 'final_ids_used_only_for_exclusion': True,
              'hidden_key_collisions': hidden_collisions, 'query_twin_observation_exclusions': len(twin_observation_keys(1)),
              'visibility': 'Pinned historical evaluator-owned exact/radius masks and twin-filtered deep retrieval; no donor outside mask.',
              'training': 'None: fixed primitive dictionary, no negative pool, no representation learning.',
              'exclusions': exclusions, 'same_mass_seed_formulas': 'Only formulas of visible seeds within observed mass tolerance.',
              'champion_drift': 'Expected merge_params hash mismatch; historical round10 parameters used unchanged.',
              'affinity': sorted(os.sched_getaffinity(0))}
    write_json(RESULTS/'panel.json', record)
    print('Prepared 4901 allowlisted generation jobs and separate evaluation state', flush=True)


def candidate_rows(cs):
    return [asdict(c) for c in cs]


def candidates(rows):
    out = []
    for row in rows:
        c = Candidate(**{k: v for k, v in row.items() if k in Candidate.__dataclass_fields__})
        c.provenance = [(p[0], p[1], tuple(p[2]), p[3]) for p in c.provenance]
        out.append(c)
    return out


def narrow_input(j):
    assert set(j) == {'molecule_id','condition','mass','references','spectra'}
    rels = tuple(Relative(k, s, rank, sim, cos) for k, s, rank, sim, cos, ent, dm in j['references'] if s)
    return Query(float(j['mass']), rels, tuple(tuple(x) for x in j['spectra']))


def analogues(j):
    return {k: (sim, cos, ent, dm) for k, s, rank, sim, cos, ent, dm in j['references']}


def path_for(arm, j, folder='candidates'):
    return BUILD / arm / folder / f"{j['molecule_id']}_{j['condition']}.json.gz"


def clear_caches():
    from predict import merge
    from predict import formula as F
    from rankers.class3_round10.run import heavy_graph
    merge.METRIC_KEYS.clear()
    F._SPACE.clear()
    heavy_graph.cache_clear()


def init_generation():
    from predict.class3.channel import Channel
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    W['channel'] = Channel(CFG)


def fresh_candidates(base, extra):
    """Metric-key validity/dedup BEFORE cap, retaining baseline byte for byte."""
    from predict.merge import metric_key
    from predict.class3.generate import inchikey14
    seen = {metric_key(c.smiles) for c in base}
    fresh, invalid = [], 0
    for c in extra:
        c.key = metric_key(c.smiles)
        if c.key is None:
            invalid += 1
            continue
        if c.key in seen:
            continue
        seen.add(c.key)
        c.inchikey14 = inchikey14(c.smiles)
        fresh.append(c)
    return fresh, invalid


def formula_products(query):
    """Reuse the same parent-free computation across evaluator visibility masks.

    Cache identity binds observed mass/peaks and implementation, never ID, answer,
    group, mask or visible reference. All candidates still undergo each view's
    baseline-key exclusion and new-candidate cap separately.
    """
    from rankers.dn15_formula import generators as G
    from predict.merge import metric_key, METRIC_KEYS
    from predict.class3.generate import inchikey14
    signature={'mass':query.mass,'spectra':query.spectra,
               'generator_sha256':file_hash(Path(G.__file__)),
               'identity_sha256':file_hash(ROOT/'predict/merge.py')}
    key=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    path=BUILD/'formula_beam'/'raw_formula'/f'{key}.json.gz'
    def compute_or_reuse():
        if path.exists():
            saved=read_gz(path)
            raw=candidates(saved['raw'])
            METRIC_KEYS.update({c.smiles:c.key for c in raw})
            return raw,{**saved['stats'],'formula_cache_hit':True}
        raw,stats=G.generate(Query(query.mass,(),query.spectra),'formula_beam')
        for c in raw:
            c.key=metric_key(c.smiles)
            c.inchikey14=inchikey14(c.smiles) if c.key is not None else None
        write_gz(path,{'raw':candidate_rows(raw),'stats':stats,'signature':signature})
        return raw,{**stats,'formula_cache_hit':False}
    import fcntl
    path.parent.mkdir(parents=True,exist_ok=True)
    # Distinct query IDs can still have identical allowed observations. Lock
    # their pure computation as well; no duplicate temp-file writers.
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return compute_or_reuse()


def one_generate(task):
    from rankers.dn15_formula.generators import generate
    arm, j = task
    path = path_for(arm, j)
    if path.exists():
        return read_gz(path)['meta']
    query = narrow_input(j)  # assert answer/group/formula/fingerprint fields cannot cross
    start = time.time()
    if arm == CONTROL:
        channel = W['channel']
        smi = {r.key: r.smiles for r in query.relatives}
        base = channel.candidates(analogues(j), smi.get, query.mass)
        raw, extra, stats, invalid = [], [], {}, 0
        channel.generator._parsed.clear()
        channel.generator._products.clear()
    else:
        base = candidates(read_gz(path_for(CONTROL,j))['base'])
        raw, stats = formula_products(query) if arm=='formula_beam' else generate(query, arm)
        extra, invalid = fresh_candidates(base, raw)
    capped = extra[:NEW_CAP]
    meta = {'molecule_id': j['molecule_id'], 'condition': j['condition'], 'arm': arm,
            'base_count': len(base), 'raw_valid_smiles': len(raw), 'raw_new_keys': len(extra),
            'invalid_keys': invalid, 'added': len(capped), 'n_candidates': len(base)+len(capped),
            'candidate_saturated': len(extra)>NEW_CAP, 'generation_s': time.time()-start, **stats}
    write_gz(path, {'base': candidate_rows(base), 'raw_extra': candidate_rows(extra), 'meta': meta})
    clear_caches()
    return meta


def manager_update(arm):
    path = Path('/home/dean/mass-spec-dn15-manager/results/dn15/manager/updates/formula.md')
    if path.exists():
        write_json(RESULTS/arm/'manager_update.json', {'path': str(path), 'sha256': file_hash(path), 'text': path.read_text(),
                                                    'checked_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})


def generate(arm):
    out = RESULTS/arm/'generation.json'
    if out.exists():
        raise FileExistsError(out)
    pin = source_pin(f'{arm}_generate')
    if not (RESULTS/arm/'manager_update.json').exists():
        manager_update(arm)
    jobs = read_gz(BUILD/'generation_inputs.json.gz')
    if arm=='formula_beam':
        # Warm every query-only artifact on exact jobs before processing other
        # masks. Three independent queries compute at once; no workers wait on
        # another condition's identical generation of the same query.
        jobs.sort(key=lambda j:(j['condition']!='exact',j['molecule_id'],j['condition']))
    start = time.time()
    count = 0
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0)), mp_context=get_context('spawn'),
                             initializer=init_generation) as pool:
        for meta in pool.map(one_generate, ((arm,j) for j in jobs), chunksize=1):
            count += 1
            if count % 100 == 0 or count == len(jobs):
                print(f'{arm}: generated {count}/{len(jobs)}; {time.time()-start:.1f}s', flush=True)
    write_json(out, {'jobs': count, 'seconds': time.time()-start, 'processes': len(os.sched_getaffinity(0)), 'source': pin})


def one_coverage(task):
    """Evaluator-only task. Never called by answer-blind generation workers."""
    arm,j,count,expected = task
    from benchmark.scorer import key_and_composition
    from rankers.class3_round10.run import heavy_graph
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    import re
    def formula_counts(text):
        return {e:int(n or 1) for e,n in re.findall(r'([A-Z][a-z]?)(\d*)',text)}
    payload = read_gz(path_for(arm,j))
    base, raw, meta = payload['base'], payload['raw_extra'], payload['meta']
    accepted, graph = key_and_composition(j['answer']), heavy_graph(j['answer'])
    def hit(c):
        return heavy_graph(c['smiles']) == graph and key_and_composition(c['smiles']) == accepted
    bh, rh, ch = any(map(hit,base)), any(map(hit,raw)), any(map(hit,raw[:NEW_CAP]))
    assert len(base) == count and bh == expected, (j['molecule_id'],j['condition'])
    inferred_formulas=meta.get('inferred_formulas',[])
    answer_formula=rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(j['answer']))
    formula_reached=any(formula_counts(f)==formula_counts(answer_formula) for f in inferred_formulas)
    result = {**{k:v for k,v in meta.items() if k not in ('formula_details','inferred_formulas')},
                        **{k:j[k] for k in ('group','original_panel','cost_id')},
                        'base_reached': bh, 'raw_reached': bh or rh, 'reached': bh or ch,
                        'new_raw_reach': rh and not bh, 'new_capped_reach': ch and not bh,
                        'retained_baseline_answer': bh, 'inferred_formulas': json.dumps(inferred_formulas),
                        'formula_reached_evaluation_only': formula_reached}
    clear_caches()
    return result


def coverage(arm):
    out = RESULTS/arm/'paired.csv'
    if out.exists():
        raise FileExistsError(out)
    labels = read_gz(BUILD/'evaluation_inputs.json.gz')
    old = pd.read_csv(OLD/'generation.csv')
    old = old[old.arm.eq(CONTROL)].set_index(['molecule_id','condition'])
    tasks = [(arm,j,int(old.loc[(j['molecule_id'],j['condition'])].n_candidates),
              bool(old.loc[(j['molecule_id'],j['condition'])].reached)) for j in labels]
    records=[]
    start=time.time()
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0)),mp_context=get_context('spawn')) as pool:
        for i,record in enumerate(pool.map(one_coverage,tasks,chunksize=1),1):
            records.append(record)
            if i%500==0 or i==len(tasks):
                print(f'{arm}: evaluated {i}/{len(tasks)}; {time.time()-start:.1f}s',flush=True)
    df = pd.DataFrame(records)
    df.to_csv(out,index=False)
    write_json(RESULTS/arm/'coverage.json', {'jobs':len(df), 'control_counts_and_reach_equal':len(df),
              'new_reach': {c:{'raw':int(t.new_raw_reach.sum()),'capped':int(t.new_capped_reach.sum())}
                            for c,t in df.groupby('condition')},
              'paired_sha256':file_hash(out), 'judge':'exact competition key AND composition, heavy graph only as necessary rejection'})
    print(df.groupby(['condition','group'])[['new_raw_reach','new_capped_reach','added']].sum().to_string(),flush=True)


def init_features():
    from predict.class3.channel import Channel
    from predict.scorers.analogue import Structures, LOCAL_STRUCTURES
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    W.update(channel=Channel(CFG), structures=Structures(LOCAL_STRUCTURES))


def one_feature(task):
    from predict.class3.channel import base_features
    from predict.scorers import frag2 as F2
    arm,j = task
    path = path_for(arm,j,'features')
    if path.exists():
        return
    payload = read_gz(path_for(arm,j))
    cs = candidates(payload['base']+payload['raw_extra'][:NEW_CAP])
    rows = pd.DataFrame(j['spectra'],columns=SPECTRUM_COLUMNS)
    if arm == 'formula_beam':
        # Parent-free compatible evidence ranking; not a fabricated channel probability.
        X = F2.molecule_features([F2.structure(c.smiles) for c in cs], F2.spectra_of(rows))
        score = X[:, F2.COLUMNS.index('frag2_weighted')] if len(cs) else np.zeros(0)
        record = {'smiles':[c.smiles for c in cs], 'scores':[float(x) if np.isfinite(x) else None for x in score]}
    else:
        channel = W['channel']
        X = base_features(cs,channel.feature_analogues(analogues(j),cs),W['structures'],rows,len(rows))
        record = {'smiles':[c.smiles for c in cs], 'X':[[float(v) if np.isfinite(v) else None for v in x] for x in X]}
    write_gz(path,record)
    clear_caches()


def feature_tasks(arm):
    df = pd.read_csv(RESULTS/arm/'paired.csv').set_index(['molecule_id','condition'])
    for j in read_gz(BUILD/'generation_inputs.json.gz'):
        r = df.loc[(j['molecule_id'],j['condition'])]
        # Always include control reachable/cost jobs to reproduce its frozen scores.
        required = r.reached or j['condition']=='class1' or (j['condition']=='exact' and r.cost_id)
        if required and (arm==CONTROL or r.added):
            yield arm,j


def features(arm):
    source_pin(f'{arm}_features')
    tasks = list(feature_tasks(arm))
    start=time.time()
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0)),mp_context=get_context('spawn'),initializer=init_features) as pool:
        for i,_ in enumerate(pool.map(one_feature,tasks,chunksize=1),1):
            if i%100==0 or i==len(tasks):
                print(f'{arm}: features {i}/{len(tasks)}; {time.time()-start:.1f}s',flush=True)
    write_json(RESULTS/arm/'features.json',{'jobs':len(tasks),'seconds':time.time()-start})


def rank(arm):
    from predict.class3.channel import ChannelModel, StructureEmbedder, ranker_columns
    from predict.merge import load_params, molecule_query
    from ranker.score import load_queries
    from ranker.model import PairModel
    import torch
    out=BUILD/arm/'probabilities.parquet'
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(4)  # numerical pin, still confined to CPUs 3–5
    if arm != 'formula_beam':
        model=PairModel.load(input_path('build/ranker/checkpoints/final/best.pt'),'cpu')[0]
        embedder=StructureEmbedder(model)
        channel=ChannelModel.read(CFG['model'])
        rq=load_queries(input_path('build/benchmark/tier1_queries.parquet'))
        ids=pd.read_parquet(input_path('build/benchmark/tier1_answers.parquet'),columns=['molecule_id']).molecule_id.astype(str).tolist()
        emb=np.load(input_path('build/merge/query_embeddings_t1.npy'),mmap_mode='r')
        starts=np.r_[0,np.cumsum([len(rq[m]) for m in ids])].astype(int)
        assert starts[-1]==len(emb)
        params=load_params(PREVIOUS/'predict/merge_params.json')
        positions={m:i for i,m in enumerate(ids)}
    records=[]
    start=time.time()
    tasks=list(feature_tasks(arm))
    for ix,(_,j) in enumerate(tasks,1):
        feat=read_gz(path_for(arm,j,'features'))
        payload=read_gz(path_for(arm,j))
        cs=candidates(payload['base']+payload['raw_extra'][:NEW_CAP])
        assert feat['smiles']==[c.smiles for c in cs]
        if arm=='formula_beam':
            p=np.asarray([x if x is not None else np.nan for x in feat['scores']])
        else:
            X=np.asarray(feat['X'],float).reshape(len(cs),-1) if cs else np.zeros((0,len(channel.features)))
            if cs:
                i=positions[j['molecule_id']]
                query=molecule_query(j['molecule_id'],rq[j['molecule_id']],emb[starts[i]:starts[i+1]],params,lambda *_:None)
                e,ok=embedder.embed([c.smiles for c in cs])
                X=ranker_columns(X,e,ok,query)
            p=channel.proba(X,cs)
        records.extend({'molecule_id':j['molecule_id'],'condition':j['condition'],'arm':arm,
                        'smiles':c.smiles,'mass':c.mass,'p':float(v)} for c,v in zip(cs,p))
        if ix%100==0 or ix==len(tasks):
            print(f'{arm}: ranked {ix}/{len(tasks)}; {time.time()-start:.1f}s',flush=True)
    pd.DataFrame(records,columns=['molecule_id','condition','arm','smiles','mass','p']).to_parquet(out,index=False)
    write_json(RESULTS/arm/'ranking.json',{'jobs':len(tasks),'rows':len(records),'seconds':time.time()-start,'torch_threads':4,
              'score':'frag2_weighted, uncalibrated evidence share' if arm=='formula_beam' else 'frozen round10 channel probability',
              'sha256':file_hash(out)})


def read(arm):
    from benchmark.class3_radius.core import BY_NAME, fp64, select_radius, fingerprint, generic_scaffold
    from benchmark.class3_radius.read1 import pool_window, RowStructures, row_hidden_fn, base_length
    from benchmark.conditions import hidden_candidate_keys
    from benchmark.scorer import key_and_composition
    from predict.class3.channel import select
    from rankers.class3.common import shifted
    from rankers.class3_round11.run import identity
    gen=pd.read_csv(RESULTS/arm/'paired.csv')
    probs=pd.read_parquet(BUILD/arm/'probabilities.parquet')
    answers=pd.DataFrame(read_gz(BUILD/'evaluation_inputs.json.gz')).drop_duplicates('molecule_id').set_index('molecule_id')
    old=pd.read_csv(OLD/'class3_per_molecule.csv')
    base=old[old.arm.eq(CONTROL)].set_index(['molecule_id','condition'])
    forbidden=frozenset(hidden_candidate_keys(1,'class3'))
    reachable=sorted(set(gen.loc[gen.condition.ne('class1') & gen.reached,'molecule_id']))
    # base_length consumes only the reachable DEV IDs, observed masses and answer fingerprints for mask evaluation.
    ev=answers.loc[reachable].copy()
    ev['smiles']=ev.answer
    ev['fp']=[fingerprint(s) for s in ev.answer]
    ev['scaffold']=[generic_scaffold(s) for s in ev.answer]
    # Reader's pool length diagnostic looks up the observed query masses itself.
    lengths=base_length(ev.reset_index(),forbidden)
    assert lengths['below_9']==0
    high=probs[probs.p.ge(.02)].sort_values(['molecule_id','condition','p','smiles'],ascending=[True,True,False,True])
    smiles=sorted(set(high.smiles))
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0)),mp_context=get_context('spawn')) as pool:
        ident={s:(k,ik) for s,k,ik in pool.map(identity,smiles,chunksize=50)}
    win,pool_rows=pool_window(np.round(high.mass.to_numpy(),6))
    rs=RowStructures(win.smiles)
    pkeys={k:[m for m,_ in values] for k,values in pool_rows.items()}
    lists={key:[(Candidate(r.smiles,r.mass,key=ident[r.smiles][0],inchikey14=ident[r.smiles][1]),r.p)
                for r in t.itertuples(index=False)] for key,t in high.groupby(['molecule_id','condition'],sort=False)}
    inferred={(j['molecule_id'],j['condition']) for _,j in feature_tasks(arm)}
    c3,insertions=[],{}
    for r in gen.itertuples(index=False):
        mid,cond=r.molecule_id,r.condition
        scored=lists.get((mid,cond),[])
        if (mid,cond) in inferred and cond in ('exact','class1'):
            insertions[(mid,cond)]=len(select(scored,.02,3,pkeys))
        if cond=='class1':
            continue
        b=base.loc[(mid,cond)]
        if not r.added and arm!=CONTROL:
            rr,slot=b.rr,b.slot
        elif not r.reached:
            rr,slot=0.,0
        else:
            a=ev.loc[mid]
            hidden=row_hidden_fn(BY_NAME[cond],fp64(a.fp[None,:])[0],a.scaffold,rs)
            chosen=select_radius(scored,.02,3,pool_rows,forbidden,hidden)
            accepted=key_and_composition(a.answer)
            slot=next((s for s,c in zip((2,5,10),chosen) if key_and_composition(c.smiles)==accepted),0)
            rr=1/slot if slot else 0.
        c3.append({'molecule_id':mid,'condition':cond,'arm':arm,'group':r.group,'base_rr':float(b.rr),
                   'rr':rr,'slot':slot,'delta':rr-b.rr,'base_reached':bool(b.reached),'reached':r.reached,'added':r.added})
    costs=[]
    changed=gen.set_index(['molecule_id','condition'])
    oldcost=pd.read_csv(OLD/'cost_per_molecule.csv')
    for r in oldcost[oldcost.arm.eq(CONTROL)].itertuples(index=False):
        cond='class1' if r.group=='class1_refs' else 'exact'
        added=changed.loc[(r.molecule_id,cond)].added
        n=insertions[(r.molecule_id,cond)] if added or arm==CONTROL else r.inserted
        pos=shifted(r.base_rank,n,(2,5,10))
        after=1/pos if pos else 0.
        costs.append({'molecule_id':r.molecule_id,'group':r.group,'fold':r.fold,'arm':arm,'inserted':n,
                      'base_rank':r.base_rank,'with_rank':pos,'pool_rr':r.base_rr,'base_rr':r.with_rr,
                      'with_rr':after,'delta':after-r.with_rr,'delta_pool':after-r.base_rr,'added':added})
    for name,records in (('class3_scores.csv',c3),('costs.csv',costs)):
        path=RESULTS/arm/name
        if path.exists():
            raise FileExistsError(path)
        pd.DataFrame(records).to_csv(path,index=False)
    if arm==CONTROL:
        assert all(abs(r['delta'])<1e-14 for r in c3), 'control MRR mismatch'
        assert all(abs(r['delta'])<1e-14 for r in costs), 'control cost mismatch'
        prior_path=PREVIOUS/'build/c3_followups/probabilities.parquet'
        prior=pd.read_parquet(prior_path)
        prior=prior[prior.arm.eq(CONTROL)]
        merged=probs.merge(prior,on=['molecule_id','condition','smiles'],suffixes=('','_old'),validate='one_to_one')
        assert len(merged)==len(probs)
        assert np.array_equal(merged.p.to_numpy(),merged.p_old.to_numpy()), 'control probability mismatch'
        write_json(RESULTS/arm/'probability_parity.json',{'rows':len(merged),'max_absolute_difference':0.,
                   'prior_sha256':file_hash(prior_path),'note':'All regenerated reachable/cost control scores equal historical scores; other arms historical inference included additional unreachable jobs.'})
    write_json(RESULTS/arm/'reading.json',{'class3_rows':len(c3),'cost_rows':len(costs),'pool_lengths':lengths,
               'threshold':.02,'slots':[2,5,10], 'control_score_parity':arm==CONTROL})
    print(pd.DataFrame(c3).groupby(['condition','group'])[['rr','delta']].mean().to_string(),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','generate','coverage','features','rank','read'])
    parser.add_argument('--arm',choices=[CONTROL,*ARMS])
    args=parser.parse_args()
    if args.stage=='prepare':
        prepare()
    else:
        assert args.arm
        globals()[args.stage](args.arm)


if __name__=='__main__':
    main()
