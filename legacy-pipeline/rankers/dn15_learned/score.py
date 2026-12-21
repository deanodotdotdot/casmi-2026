"""Conditional frozen-channel scoring and held-out crossfit2 insertion costs."""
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
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from rankers.dn15_learned.run import BUILD,RESULTS,PREVIOUS,OLD,CONTROL,CFG,ARMS,tasks,read_gzip,write_gzip,job_path,as_candidates
from rankers.dn15_learned.train import dump
from predict.paths import file_hash,input_path
W={}


def init_features(arm):
    from predict.class3.channel import Channel
    from predict.scorers.analogue import Structures,LOCAL_STRUCTURES
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    mids=pd.read_parquet(BUILD/'query_inputs.parquet',columns=['molecule_id']).molecule_id.unique().tolist()
    rows=pd.read_parquet(input_path('build/benchmark/tier1_queries.parquet'),filters=[('molecule_id','in',mids)])
    W.update(arm=arm,rows={mid:g.reset_index(drop=True) for mid,g in rows.groupby('molecule_id')},
             structures=Structures(LOCAL_STRUCTURES),channel=Channel(CFG))


def features_one(task):
    from predict.class3.channel import base_features
    from benchmark.scorer import key_and_composition,split_guesses
    j,analogues,answer=task
    arm=W['arm']
    path=BUILD/arm/'features'/f"{j['molecule_id']}_{j['condition']}.json.gz"
    if path.exists():return
    saved=read_gzip(job_path(arm,j['molecule_id'],j['condition']))
    rows=saved['capped']
    cs=as_candidates(rows)
    accepted={key_and_composition(s) for s in split_guesses(answer)}
    for row in rows:row['is_answer']=(row['metric_key'],row['composition']) in accepted
    X=base_features(cs,W['channel'].feature_analogues(analogues,cs),W['structures'],W['rows'][j['molecule_id']],j['n_spectra'])
    # Missing feature values remain NaN after JSON null -> float decoding.
    xx=np.where(np.isfinite(X),X,None).tolist()
    write_gzip(path,{'rows':rows,'features':xx})


def features(arm):
    sourcepin={'score_source_sha256':file_hash(Path(__file__)),'generation_sha256':file_hash(RESULTS/f'{arm}_generation_run.json')}
    pin=BUILD/arm/'scoring_pin.json'
    if pin.exists():assert json.loads(pin.read_text())==sourcepin
    else:dump(pin,sourcepin)
    dest=RESULTS/f'{arm}_features_run.json'
    if dest.exists():raise FileExistsError(dest)
    d=pd.read_csv(RESULTS/f'{arm}_per_molecule.csv')
    required=(d.condition.eq('class1') | (d.condition.eq('exact') & d.cost_id) | d.capped_reached)
    if arm!=CONTROL:required &= d.added.gt(0)
    else:
        prior=pd.read_parquet(PREVIOUS/'build/c3_followups/probabilities.parquet',columns=['molecule_id','condition','arm'])
        keys=set(zip(prior.loc[prior.arm.eq(CONTROL),'molecule_id'],prior.loc[prior.arm.eq(CONTROL),'condition']))
        required |= np.array([(r.molecule_id,r.condition) in keys for r in d.itertuples(index=False)])
    chosen=set(zip(d.loc[required,'molecule_id'],d.loc[required,'condition']))
    answers=pd.read_parquet(PREVIOUS/'build/c3_followups/jobs.parquet',columns=['molecule_id','answer']).drop_duplicates('molecule_id').set_index('molecule_id').answer.to_dict()
    def work():
        for j,an in tasks():
            if (j['molecule_id'],j['condition']) in chosen:yield j,an,answers[j['molecule_id']]
    start=time.time()
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0)),mp_context=get_context('spawn'),initializer=init_features,initargs=(arm,)) as pool:
        for i,_ in enumerate(pool.map(features_one,work(),chunksize=1)):
            if (i+1)%100==0:print(f'Features {arm}: {i+1}/{len(chosen)}; {time.time()-start:.1f}s',flush=True)
    dump(dest,{**sourcepin,'jobs':len(chosen),'seconds':time.time()-start,'processes':len(os.sched_getaffinity(0))})


def rank(arm):
    import torch
    from ranker.model import PairModel
    from ranker.score import load_queries
    from predict.class3.channel import StructureEmbedder,ChannelModel,ranker_columns
    from predict.merge import molecule_query,load_params
    dest=BUILD/arm/'probabilities.parquet'
    if dest.exists():raise FileExistsError(dest)
    panel=json.loads((RESULTS/'panel.json').read_text())
    for path in (CFG['model'],str(PREVIOUS/'predict/merge_params.json'),str(input_path('build/ranker/checkpoints/final/best.pt')),
                 str(input_path('build/merge/query_embeddings_t1.npy')),str(input_path('build/benchmark/tier1_queries.parquet'))):
        assert file_hash(path)==panel['pins'][path],path
    torch.set_num_threads(4)
    model=PairModel.load(input_path('build/ranker/checkpoints/final/best.pt'),'cpu')[0]
    embedder=StructureEmbedder(model)
    channel=ChannelModel.read(CFG['model'])
    # ID/order metadata provides array offsets only; final-slice spectra are excluded from constructed queries.
    ids=pd.read_parquet(input_path('build/benchmark/tier1_answers.parquet'),columns=['molecule_id']).molecule_id.astype(str).tolist()
    allq=load_queries(input_path('build/benchmark/tier1_queries.parquet'))
    embeddings=np.load(input_path('build/merge/query_embeddings_t1.npy'),mmap_mode='r')
    offsets=np.r_[0,np.cumsum([len(allq[mid]) for mid in ids])].astype(int)
    assert offsets[-1]==len(embeddings)
    eligible=set(pd.read_parquet(BUILD/'query_inputs.parquet',columns=['molecule_id']).molecule_id)
    params=load_params(PREVIOUS/'predict/merge_params.json')
    queries={mid:molecule_query(mid,allq[mid],embeddings[offsets[i]:offsets[i+1]],params,lambda *_:None)
             for i,mid in enumerate(ids) if mid in eligible}
    del allq
    start=time.time()
    records=[]
    paths=sorted((BUILD/arm/'features').glob('*.json.gz'))
    for i,path in enumerate(paths):
        mid,cond=path.name.removesuffix('.json.gz').rsplit('_',1)
        d=read_gzip(path)
        rows=d['rows'];cs=as_candidates(rows)
        if cs:
            X=np.asarray(d['features'],np.float64)
            embeddings_,ok=embedder.embed([c.smiles for c in cs])
            X=ranker_columns(X,embeddings_,ok,queries[mid])
            probabilities=channel.proba(X,cs)
            records.extend({'molecule_id':mid,'condition':cond,'arm':arm,'smiles':c.smiles,'mass':c.mass,
                            'p':float(p),'is_answer':r['is_answer']} for c,p,r in zip(cs,probabilities,rows))
        if (i+1)%100==0:print(f'Rank {arm}: {i+1}/{len(paths)}; {time.time()-start:.1f}s',flush=True)
    df=pd.DataFrame(records,columns=['molecule_id','condition','arm','smiles','mass','p','is_answer'])
    assert df.p.between(0,1).all()
    df.to_parquet(dest,index=False)
    parity=None
    if arm==CONTROL:
        old=pd.read_parquet(PREVIOUS/'build/c3_followups/probabilities.parquet')
        old=old[old.arm.eq(CONTROL)]
        joined=old.merge(df,on=['molecule_id','condition','smiles'],suffixes=('_old',''),validate='one_to_one')
        assert len(joined)==len(old)
        err=float(np.abs(joined.p-joined.p_old).max())
        assert np.allclose(joined.p,joined.p_old,rtol=0,atol=1e-7),err
        assert np.array_equal(joined.is_answer,joined.is_answer_old)
        parity={'rows':len(joined),'max_probability_error':err,'tolerance':1e-7}
    dump(RESULTS/f'{arm}_ranking_run.json',{'jobs':len(paths),'rows':len(df),'seconds':time.time()-start,
        'torch_threads':4,'affinity':sorted(os.sched_getaffinity(0)),'probabilities_sha256':file_hash(dest),
        'model_sha256':file_hash(CFG['model']),'control_probability_parity':parity})


def identity(s):
    from predict.merge import metric_key
    from predict.class3.generate import inchikey14
    return s,metric_key(s),inchikey14(s)


def select_and_cost(arm):
    from benchmark.class3_radius.core import BY_NAME,fp64,select_radius,fingerprint,generic_scaffold
    from benchmark.class3_radius.read1 import pool_window,RowStructures,row_hidden_fn,base_length
    from benchmark.conditions import hidden_candidate_keys
    from predict.class3.generate import Candidate
    from predict.class3.channel import select
    from rankers.class3.common import shifted
    dest=RESULTS/f'{arm}_class3_scores.csv'
    if dest.exists():raise FileExistsError(dest)
    p=pd.read_parquet(BUILD/arm/'probabilities.parquet')
    gen=pd.read_csv(RESULTS/f'{arm}_per_molecule.csv')
    # Evaluator answers are already DEV-only jobs. No final-slice labels are loaded.
    answers=pd.read_parquet(PREVIOUS/'build/c3_followups/jobs.parquet',columns=['molecule_id','answer']).drop_duplicates('molecule_id').set_index('molecule_id').answer.to_dict()
    high=p[p.p.ge(.02)].sort_values(['molecule_id','condition','p','smiles'],ascending=[True,True,False,True])
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0)),mp_context=get_context('spawn')) as pool:
        ids={s:(k,ik) for s,k,ik in pool.map(identity,sorted(set(high.smiles)),chunksize=50)}
    print(f'Selection {arm}: identity keys {len(ids)}',flush=True)
    win,pool_rows=pool_window(np.round(high.mass.to_numpy(),6))
    rs=RowStructures(win.smiles)
    plain_pool={k:[m for m,_ in v] for k,v in pool_rows.items()}
    forbidden=frozenset(hidden_candidate_keys(1,'class3'))
    scored={key:[(Candidate(r.smiles,r.mass,key=ids[r.smiles][0],inchikey14=ids[r.smiles][1]),r.p)
                 for r in group.itertuples(index=False)] for key,group in high.groupby(['molecule_id','condition'],sort=False)}
    labels={(r.molecule_id,r.smiles):bool(r.is_answer) for r in high.itertuples(index=False)}
    old=pd.read_csv(OLD/'class3_per_molecule.csv')
    old=old[old.arm.eq(CONTROL)].set_index(['molecule_id','condition'])
    slots=(2,5,10)
    class3=[];insertions={}
    for row in gen.itertuples(index=False):
        mid,cond=row.molecule_id,row.condition
        changed=arm==CONTROL or row.added>0
        cs=scored.get((mid,cond),[])
        if changed and (cond=='class1' or (cond=='exact' and row.cost_id)):
            insertions[(mid,cond)]=len(select(cs,.02,3,plain_pool))
        if cond=='class1':continue
        b=old.loc[(mid,cond)]
        if not changed:
            rr,slot=b.rr,b.slot
            ninsert=None
        elif not row.capped_reached:
            rr,slot,ninsert=0.,0,None
        else:
            f=fingerprint(answers[mid])
            hidden=row_hidden_fn(BY_NAME[cond],fp64(f[None,:])[0],generic_scaffold(answers[mid]),rs)
            chosen=select_radius(cs,.02,3,pool_rows,forbidden,hidden)
            slot=next((slot for slot,c in zip(slots,chosen) if labels[(mid,c.smiles)]),0)
            rr=1/slot if slot else 0.
            ninsert=len(chosen)
        class3.append({'molecule_id':mid,'condition':cond,'group':row.group,'rr':rr,'slot':slot,'inserted':ninsert,
                       'base_rr':b.rr,'capped_reached':row.capped_reached,'base_reached':row.base_reached})
    c3=pd.DataFrame(class3)
    costbase=pd.read_csv(OLD/'cost_per_molecule.csv')
    costbase=costbase[costbase.arm.eq(CONTROL)]
    byjob=gen.set_index(['molecule_id','condition'])
    costs=[]
    for r in costbase.itertuples(index=False):
        cond='class1' if r.group=='class1_refs' else 'exact'
        changed=arm==CONTROL or byjob.loc[(r.molecule_id,cond),'added']>0
        count=insertions[(r.molecule_id,cond)] if changed else r.inserted
        rank_=shifted(r.base_rank,count,slots)
        after=1/rank_ if rank_ else 0.
        costs.append({'molecule_id':r.molecule_id,'group':r.group,'fold':r.fold,'inserted':count,'base_rank':r.base_rank,
                      'with_rank':rank_,'pool_rr':r.base_rr,'base_rr':r.with_rr,'with_rr':after,
                      'delta':after-r.with_rr,'delta_pool':after-r.base_rr})
    cost=pd.DataFrame(costs)
    parity=None
    if arm==CONTROL:
        assert np.allclose(c3.rr,c3.base_rr,rtol=0,atol=1e-14)
        assert np.allclose(cost.delta,0,rtol=0,atol=1e-14)
        parity={'class3_score_rows':len(c3),'cost_score_rows':len(cost),'all_equal':True}
    # Existing exact pool-size evidence is pinned; assert enough entries on any newly reachable mass.
    reach_ids=sorted(set(gen.loc[gen.condition.ne('class1')&gen.capped_reached,'molecule_id']))
    reached_frame=pd.DataFrame({'molecule_id':reach_ids})
    lengths=base_length(reached_frame,forbidden)
    assert lengths['below_9']==0
    c3.to_csv(dest,index=False)
    cost.to_csv(RESULTS/f'{arm}_cost_scores.csv',index=False)
    dump(RESULTS/f'{arm}_selection_run.json',{'class3_rows':len(c3),'cost_rows':len(cost),'control_score_parity':parity,
        'pool_lengths':lengths,'threshold':.02,'slots':[2,5,10],
        'class3_sha256':file_hash(dest),'cost_sha256':file_hash(RESULTS/f'{arm}_cost_scores.csv'),
        'cost_baseline':'609 held-out crossfit2 predictions, pinned round10 cost tables'})


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['features','rank','select'])
    ap.add_argument('--arm',choices=[CONTROL,*ARMS],required=True)
    args=ap.parse_args()
    {'features':features,'rank':rank,'select':select_and_cost}[args.stage](args.arm)
if __name__=='__main__':main()
