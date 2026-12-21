"""Private answer-blind generation checkpoints and evaluator-owned full-panel coverage reads."""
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
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import pandas as pd
import numpy as np
from predict.paths import input_path,file_hash
from rankers.dn15_learned.train import dump
from rankers.dn15_learned.generate import ARMS,propose,augment
from rankers.dn15_learned.model import Model
from rankers.class3_round10.rank import as_candidates
BUILD=ROOT/'build/dn15_learned'
RESULTS=ROOT/'results/dn15/learned'
PREVIOUS=Path('/home/dean/mass-spec-c3-round10')
OLD=PREVIOUS/'results/c3_followups'
CONTROL='mass_feasible'
CFG={'model':str(PREVIOUS/'predict/class3/channel_c3.json'),'slots':[2,5,10],'threshold':.02,
     'gate_library':False,'relatives':20,'max_candidates':300,'pairs':True,'relative_selection':'mass_feasible'}
W={}


def write_gzip(path,obj):
    if path.exists():raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(path.with_suffix('.tmp'),'wt') as f:json.dump(obj,f,allow_nan=False)
    path.with_suffix('.tmp').replace(path)


def read_gzip(path):
    with gzip.open(path,'rt') as f:return json.load(f)


def candidate_records(cs,identities=None):
    from benchmark.scorer import key_and_composition
    identities={} if identities is None else identities
    for c in cs:
        if c.smiles not in identities:identities[c.smiles]=key_and_composition(c.smiles)
    return [{'smiles':c.smiles,'mass':c.mass,'provenance':c.provenance,
             'metric_key':identities[c.smiles][0],'composition':identities[c.smiles][1]} for c in cs]


def job_path(arm,mid,condition):return BUILD/arm/'jobs'/f'{mid}_{condition}.json.gz'


def prepare():
    from benchmark.conditions import hidden_candidate_keys,library_mask,query_observation_keys,twin_observation_keys
    from benchmark.peak_hash import meta
    panel=json.loads((OLD/'panel.json').read_text())
    pins={PREVIOUS/'build/c3_followups/jobs.parquet':panel['jobs_sha256'],
          PREVIOUS/'build/c3_followups/analogues_class1.parquet':panel['class1_deep_sha256'],
          PREVIOUS/'build/radius/analogues_deep.parquet':panel['class3_deep_sha256']}
    ranking=json.loads((OLD/'ranking_run.json').read_text())
    pins[Path(CFG['model'])]=ranking['model_sha256']
    pins[PREVIOUS/'build/c3_followups/probabilities.parquet']=ranking['probabilities_sha256']
    for path,digest in pins.items():assert file_hash(path)==digest,path
    for name in ('generation.csv','class3_per_molecule.csv','cost_per_molecule.csv','cost_base.csv','novelty.csv','panel.json','ranking_run.json'):
        pins[OLD/name]=file_hash(OLD/name)
    for path in (PREVIOUS/'predict/merge_params.json',input_path('build/ranker/checkpoints/final/best.pt'),
                 input_path('build/merge/query_embeddings_t1.npy'),input_path('build/benchmark/tier1_queries.parquet')):
        pins[path]=file_hash(path)
    columns=['molecule_id','condition','mass','n_spectra','keys']
    jobs=pd.read_parquet(PREVIOUS/'build/c3_followups/jobs.parquet',columns=columns)
    assert len(jobs)==4901 and jobs[jobs.condition.eq('exact')].molecule_id.nunique()==2146
    final=set((ROOT/'benchmark/frozen/final_slice_t1.txt').read_text().splitlines())
    assert not set(jobs.molecule_id)&final
    forbidden=hidden_candidate_keys(1,'class3')
    assert all(not set(ks)&forbidden for ks in jobs.loc[jobs.condition.ne('class1'),'keys'])
    table=pd.read_parquet(input_path('build/clean/combined.parquet'),columns=['molecule_key','observation_key'])
    twins=twin_observation_keys(1)
    query_keys=query_observation_keys(1)
    maskaudit={}
    for cond in ('class1','class3'):
        visible=library_mask(table.molecule_key,table.observation_key,1,cond)
        bad=table.observation_key.isin(twins|query_keys).to_numpy()
        assert not np.any(visible&bad)
        maskaudit[cond]={'visible_rows':int(visible.sum()),'query_or_twin_visible':int((visible&bad).sum())}
    needed=set(k for ks in jobs['keys'] for k in ks)
    smi=pd.read_parquet(input_path('build/ranker/pool_A.parquet'),columns=['molecule_key','smiles'],filters=[('molecule_key','in',sorted(needed))])
    BUILD.mkdir(parents=True,exist_ok=True)
    assert not (BUILD/'query_inputs.parquet').exists()
    jobs.to_parquet(BUILD/'query_inputs.parquet',index=False)
    smi.to_parquet(BUILD/'reference_smiles.parquet',index=False)
    for n in ('novelty.csv','cost_base.csv'):
        if (RESULTS/n).exists():raise FileExistsError(RESULTS/n)
        shutil.copy2(OLD/n,RESULTS/n)
    record={**panel,'pins':{str(k):v for k,v in pins.items()},'decision_sha256':file_hash(RESULTS/'DECISIONS.md'),
            'query_input_columns':columns,'query_inputs_sha256':file_hash(BUILD/'query_inputs.parquet'),
            'reference_smiles_sha256':file_hash(BUILD/'reference_smiles.parquet'),'query_twins':len(twins),
            'twin_source_metadata':meta(input_path('build/benchmark/peak_twins.parquet')),'mask_audit':maskaudit,
            'generation_contract':'Only mass and visible Relative records enter propose(); no answer/group/formula/fingerprint fields.',
            'preexisting_drift':'lab doctor parameters mismatch; historical round10 model/params used without reblessing.'}
    dump(RESULTS/'panel.json',record)
    print('Pinned inputs; 4901 answer-blind jobs prepared',flush=True)


def tasks():
    from benchmark.class3_radius.dump import deep_lists
    jobs=pd.read_parquet(BUILD/'query_inputs.parquet').to_dict('records')
    deep={'class1':deep_lists(PREVIOUS/'build/c3_followups/analogues_class1.parquet'),
          'class3':deep_lists(PREVIOUS/'build/radius/analogues_deep.parquet')}
    for j in jobs:
        source=deep['class1' if j['condition']=='class1' else 'class3'].get(j['molecule_id'],{})
        yield {k:j[k] for k in ('molecule_id','condition','mass','n_spectra')},{k:source[k] for k in j['keys']}


def init_worker(arm,modelpath):
    from predict.class3.channel import Channel
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    table=pd.read_parquet(BUILD/'reference_smiles.parquet')
    W.update(arm=arm,smiles=dict(zip(table.molecule_key,table.smiles)),channel=Channel(CFG))
    if arm!=CONTROL:W['model']=Model(read_gzip(modelpath))


def one(task):
    from predict.class3.channel import relatives_of
    j,analogues=task
    assert set(j)=={'molecule_id','condition','mass','n_spectra'}
    arm=W['arm']
    path=job_path(arm,j['molecule_id'],j['condition'])
    if path.exists():return read_gzip(path)['stats']
    start=time.time()
    if arm==CONTROL:
        cs=W['channel'].candidates(analogues,W['smiles'].get,j['mass'])
        records=candidate_records(cs)
        stats={'n_candidates':len(cs),'seconds':time.time()-start}
        out={'capped':records,'raw':records,'stats':stats}
        W['channel'].generator._parsed.clear()
        W['channel'].generator._products.clear()
    else:
        base_rows=read_gzip(job_path(CONTROL,j['molecule_id'],j['condition']))['capped']
        base=as_candidates(base_rows)
        for c,r in zip(base,base_rows):c.key=r['metric_key']
        rels=relatives_of(analogues,W['smiles'].get,len(analogues))
        proposals,stats=propose(arm,j['mass'],rels,W['model'])
        raw,cap,counts=augment(base,proposals)
        stats.update(counts,n_candidates=len(cap),raw_candidates=len(raw),base_count=len(base),seconds=time.time()-start)
        identities={r['smiles']:(r['metric_key'],r['composition']) for r in base_rows}
        identities.update({p.candidate.smiles:(p.key,p.composition) for p in proposals})
        out={'capped':candidate_records(cap,identities),'raw':candidate_records(raw,identities),'stats':stats}
    write_gzip(path,out)
    return stats


def generate(arm,modelpath):
    panel=json.loads((RESULTS/'panel.json').read_text())
    assert file_hash(RESULTS/'DECISIONS.md')==panel['decision_sha256']
    for p in ('query_inputs.parquet','reference_smiles.parquet'):
        key='query_inputs_sha256' if p.startswith('query') else 'reference_smiles_sha256'
        assert file_hash(BUILD/p)==panel[key]
    pin={'arm':arm,'model_sha256':file_hash(modelpath) if arm!=CONTROL else None,
         'source':{n:file_hash(Path(__file__).parent/n) for n in ('run.py','generate.py','chemistry.py','model.py','train.py')},'panel_sha256':file_hash(RESULTS/'panel.json')}
    dest=BUILD/arm
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'pin.json').exists():assert json.loads((dest/'pin.json').read_text())==pin,'source/input changed: preserve checkpoints separately'
    else:dump(dest/'pin.json',pin)
    output=RESULTS/f'{arm}_generation_run.json'
    if output.exists():raise FileExistsError(output)
    start=time.time()
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0)),mp_context=get_context('spawn'),initializer=init_worker,initargs=(arm,modelpath)) as pool:
        for i,stats in enumerate(pool.map(one,tasks(),chunksize=1)):
            if (i+1)%100==0 or i+1==4901:print(f'{arm}: {i+1}/4901; {time.time()-start:.1f}s',flush=True)
    dump(output,{**pin,'jobs':4901,'seconds':time.time()-start,'affinity':sorted(os.sched_getaffinity(0))})


def evaluate_one(task):
    from benchmark.scorer import key_and_composition,split_guesses
    arm,j=task
    d=read_gzip(job_path(arm,j['molecule_id'],j['condition']))
    base=read_gzip(job_path(CONTROL,j['molecule_id'],j['condition']))
    accepted={key_and_composition(s) for s in split_guesses(j['answer'])}
    keys={r['smiles']:(r['metric_key'],r['composition']) for rows in (d['raw'],d['capped'],base['capped']) for r in rows}
    def reached(rows):return any(keys[r['smiles']] in accepted for r in rows)
    def nkeys(rows):return len({keys[r['smiles']][0] for r in rows if keys[r['smiles']][0]})
    baseline_smiles={r['smiles'] for r in base['capped']}
    assert baseline_smiles<={r['smiles'] for r in d['capped']}
    for c in base['capped']:
        assert c in d['capped'],'baseline provenance/rows changed'
    return {k:j[k] for k in ('molecule_id','condition','group','original_panel','cost_id')}|d['stats']|{
        'raw_reached':reached(d['raw']),'capped_reached':reached(d['capped']),
        'base_reached':reached(base['capped']),'raw_valid_keys':nkeys(d['raw']),'capped_valid_keys':nkeys(d['capped']),
        'base_valid_keys':nkeys(base['capped']),'base_count':len(base['capped']),
        'raw_candidates':len(d['raw']),'n_candidates':len(d['capped']),
        'invalid_candidates':sum(keys[r['smiles']][0] is None for r in d['capped']),
        'baseline_rows_retained':len(base['capped'])}


def coverage(arm):
    result=RESULTS/f'{arm}_per_molecule.csv'
    if result.exists():raise FileExistsError(result)
    # Answers/groups exist only in this evaluator stage, after all generation checkpoints are complete.
    jobs=pd.read_parquet(PREVIOUS/'build/c3_followups/jobs.parquet').to_dict('records')
    start=time.time()
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0)),mp_context=get_context('spawn')) as pool:
        rows=[]
        for i,row in enumerate(pool.map(evaluate_one,((arm,j) for j in jobs),chunksize=1)):
            rows.append(row)
            if (i+1)%500==0:print(f'Coverage {arm}: {i+1}/4901; {time.time()-start:.1f}s',flush=True)
    d=pd.DataFrame(rows)
    old=pd.read_csv(OLD/'generation.csv')
    old=old[old.arm.eq(CONTROL)][['molecule_id','condition','n_candidates','reached']]
    joined=d.merge(old,on=['molecule_id','condition'],validate='one_to_one',suffixes=('','_old'))
    assert np.array_equal(joined.base_count,joined.n_candidates_old)
    assert np.array_equal(joined.base_reached,joined.reached)
    assert not (d.base_reached&~d.capped_reached).any()
    d.to_csv(result,index=False)
    dump(RESULTS/f'{arm}_coverage_run.json',{'rows':len(d),'seconds':time.time()-start,'baseline_count_reach_parity':len(joined),
        'csv_sha256':file_hash(result),'metric':'benchmark.scorer.key_and_composition; no raw-SMILES identity labels',
        'new_reach_exact':int((d.condition.eq('exact')&d.capped_reached&~d.base_reached).sum()),
        'new_reach_radius':int((d.condition.eq('r0.7')&d.capped_reached&~d.base_reached).sum())})
    print(f'Coverage completed {arm}',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['prepare','generate','coverage'])
    ap.add_argument('--arm',choices=[CONTROL,*ARMS],default=CONTROL)
    ap.add_argument('--model',type=Path,default=BUILD/'training/primary100000/model.json.gz')
    args=ap.parse_args()
    if args.stage=='prepare':prepare()
    elif args.stage=='generate':generate(args.arm,args.model)
    else:coverage(args.arm)
if __name__=='__main__':main()
