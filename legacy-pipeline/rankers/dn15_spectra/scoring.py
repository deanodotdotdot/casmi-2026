"""Conditional frozen-channel scoring with unchanged published insertion rule."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import json
import os
import time
import numpy as np
import pandas as pd
from rankers.dn15_spectra.run import (ROOT,BUILD,RESULTS,OLD,PREVIOUS,CFG,read_gz,write_gz,write_json,
    as_candidates,candidate_rows,correct_labels,paired,clear_caches)
from predict.paths import input_path,file_hash

W={}


def init_features():
    from predict.class3.channel import Channel
    from predict.scorers.analogue import Structures,LOCAL_STRUCTURES
    W.update(channel=Channel(CFG),structures=Structures(LOCAL_STRUCTURES))


def feature_one(task):
    from predict.class3.channel import base_features
    arm,name=task
    out=BUILD/arm/'features'/name
    if out.exists():return name,0
    d=read_gz(BUILD/'inputs'/name)
    path=BUILD/'control'/name if arm=='control' else BUILD/arm/'candidates'/name
    rows=read_gz(path)['candidates']
    cs=as_candidates(rows)
    an=W['channel'].feature_analogues(d['analogues'],cs)
    X=base_features(cs,an,W['structures'],pd.DataFrame(d['rows']),d['n_spectra'])
    if arm=='control':
        parts=read_gz(PREVIOUS/'build/c3_followups/features'/name)
        previous=next(p for p in parts if p[0]=='mass_feasible')
        assert [x['smiles'] for x in previous[1]]==[c.smiles for c in cs],name
        old=np.asarray(previous[2],float)
        assert (not cs and old.size==0) or (X.shape==old.shape and np.array_equal(X,old,equal_nan=True)),name
    write_gz(out,{'candidates':rows,'features':X.tolist()})
    clear_caches()
    return name,len(cs)


def features(arm):
    started=time.time()
    if arm=='control':
        old=pd.read_csv(OLD/'generation.csv')
        todo=old[old.arm.eq('mass_feasible')&old.inference]
    else:
        summary=json.loads((RESULTS/arm/'coverage.json').read_text())
        assert summary['rank_scoring_required'],'No new reach; do not run expensive scoring for a decisive coverage null.'
        jobs=pd.read_parquet(BUILD/'evaluation.parquet')
        gen=pd.read_csv(RESULTS/arm/'paired.csv')
        selected=gen[gen.added.gt(0)&(gen.capped_reached|(gen.condition.eq('exact')&gen.cost_id))]
        recs=selected[['molecule_id','condition']].to_dict('records')
        for j in jobs[jobs.condition.eq('class1')].itertuples(index=False):
            name=f'{j.molecule_id}_{j.condition}.json.gz'
            if read_gz(BUILD/arm/'candidates'/name)['stats']['added']:
                recs.append({'molecule_id':j.molecule_id,'condition':j.condition})
        todo=pd.DataFrame(recs)
    tasks=[(arm,f'{r.molecule_id}_{r.condition}.json.gz') for r in todo.itertuples(index=False)]
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0)),mp_context=get_context('spawn'),initializer=init_features) as pool:
        count=0
        for ix,(_,n) in enumerate(pool.map(feature_one,tasks,chunksize=1)):
            count+=n
            if (ix+1)%100==0 or ix+1==len(tasks):
                print(f'Features {arm} {ix+1}/{len(tasks)}; {time.time()-started:.1f}s',flush=True)
    write_json(RESULTS/arm/'feature_run.json',{'jobs':len(tasks),'rows_newly_computed':count,
        'seconds':time.time()-started,'control_base_features_exact':arm=='control'})


def rank(arm):
    from predict.class3.channel import ChannelModel,StructureEmbedder,ranker_columns
    from predict.merge import molecule_query,load_params
    from ranker.model import PairModel
    from ranker.score import load_queries
    import torch
    out=BUILD/arm/'probabilities.parquet'
    if out.exists():raise FileExistsError(out)
    torch.set_num_threads(4)  # historical numerical pin, inside assigned 3-CPU affinity
    model=PairModel.load(input_path('build/ranker/checkpoints/final/best.pt'),'cpu')[0]
    embedder=StructureEmbedder(model)
    channel=ChannelModel.read(CFG['model'])
    rq=load_queries(input_path('build/benchmark/tier1_queries.parquet'))
    # Identifiers only align frozen embeddings; no final-slice prediction or metric is accessed.
    ids=pd.read_parquet(input_path('build/benchmark/tier1_answers.parquet'),columns=['molecule_id']).molecule_id.astype(str).tolist()
    emb=np.load(input_path('build/merge/query_embeddings_t1.npy'),mmap_mode='r')
    starts=np.r_[0,np.cumsum([len(rq[m]) for m in ids])].astype(int)
    assert starts[-1]==len(emb)
    pinned_params=PREVIOUS/'predict/merge_params.json'
    expected=json.loads((OLD/'validation.json').read_text())['source_sha256']['predict/merge_params.json']
    assert file_hash(pinned_params)==expected
    params=load_params(pinned_params)
    files=sorted((BUILD/arm/'features').glob('*.json.gz'))
    needed={p.name.removesuffix('.json.gz').rsplit('_',1)[0] for p in files}
    queries={m:molecule_query(m,rq[m],emb[starts[i]:starts[i+1]],params,lambda *_:None) for i,m in enumerate(ids) if m in needed}
    recs=[]
    start=time.time()
    for ix,path in enumerate(files):
        mid,cond=path.name.removesuffix('.json.gz').rsplit('_',1)
        d=read_gz(path)
        cs=as_candidates(d['candidates'])
        X=np.asarray(d['features'],float)
        if cs:
            e,ok=embedder.embed([c.smiles for c in cs])
            X=ranker_columns(X,e,ok,queries[mid])
        p=channel.proba(X,cs)
        recs.extend({'molecule_id':mid,'condition':cond,'smiles':c.smiles,'mass':c.mass,'p':float(v)} for c,v in zip(cs,p))
        clear_caches()
        if (ix+1)%100==0 or ix+1==len(files):
            print(f'Ranked {arm} {ix+1}/{len(files)}; {time.time()-start:.1f}s',flush=True)
    frame=pd.DataFrame(recs,columns=['molecule_id','condition','smiles','mass','p'])
    frame[['mass','p']]=frame[['mass','p']].astype(float)
    assert np.isfinite(frame.p).all() and frame.p.between(0,1).all()
    frame.to_parquet(out,index=False)
    parity=None
    if arm=='control':
        old=pd.read_parquet(PREVIOUS/'build/c3_followups/probabilities.parquet')
        old=old[old.arm.eq('mass_feasible')]
        assert len(frame)==len(old)
        merged=frame.merge(old,on=['molecule_id','condition','smiles'],validate='one_to_one',suffixes=('','_old'))
        assert len(merged)==len(old)
        delta=np.abs(merged.p-merged.p_old)
        assert np.all(delta<=1e-12),float(delta.max())
        parity={'rows':len(merged),'max_probability_difference':float(delta.max())}
    write_json(RESULTS/arm/'ranking_run.json',{'jobs':len(files),'rows':len(frame),'seconds':time.time()-start,
        'torch_threads':4,'affinity':sorted(os.sched_getaffinity(0)),'probabilities_sha256':file_hash(out),
        'model_sha256':file_hash(CFG['model']),'historical_merge_params_sha256':expected,'probability_parity':parity,
        'scoring_source_sha256':file_hash(__file__),
        'feature_semantics':'anchor cut-retain then explicit attachments; unknown sequence uses frozen default prior; no refit',
        'limitation':'new assembly operations are out of training distribution; probabilities need not be calibrated'})


def read(arm):
    from benchmark.class3_radius.core import BY_NAME,fp64,select_radius,reciprocal_rank
    from benchmark.class3_radius.read1 import pool_window,RowStructures,row_hidden_fn,base_length
    from benchmark.conditions import hidden_candidate_keys
    from benchmark.scorer import key_and_composition
    from predict.scorers.analogue import fingerprint
    from predict.class3.generate import Candidate
    from predict.class3.channel import select
    from rankers.class3.common import shifted
    dest=RESULTS/arm/'score_paired.csv'
    if dest.exists():raise FileExistsError(dest)
    p=pd.read_parquet(BUILD/arm/'probabilities.parquet')
    old=pd.read_csv(OLD/'class3_per_molecule.csv')
    base=old[old.arm.eq('mass_feasible')].set_index(['molecule_id','condition'])
    oldcost=pd.read_csv(OLD/'cost_per_molecule.csv')
    oldcost=oldcost[oldcost.arm.eq('mass_feasible')]
    jobs=pd.read_parquet(BUILD/'evaluation.parquet')
    if arm=='control':
        gen=pd.read_csv(RESULTS/'control/paired.csv')
        gen['capped_reached']=gen.base_reached
        gen['added']=0
    else:
        gen=pd.read_csv(RESULTS/arm/'paired.csv')
    high=p[p.p.ge(.02)].sort_values(['molecule_id','condition','p','smiles'],ascending=[True,True,False,True])
    win,pool_rows=(pool_window(np.round(high.mass.to_numpy(),6)) if len(high)
                   else (pd.DataFrame({'smiles':[]}),{}))
    rs=RowStructures(win.smiles)
    pool={k:[m for m,_ in vals] for k,vals in pool_rows.items()}
    forbidden=frozenset(hidden_candidate_keys(1,'class3'))
    lists={key:[(Candidate(r.smiles,r.mass),r.p) for r in group.itertuples(index=False)]
           for key,group in high.groupby(['molecule_id','condition'],sort=False)}
    ans=jobs.drop_duplicates('molecule_id').set_index('molecule_id')
    reachable=sorted(set(gen.loc[gen.capped_reached&gen.condition.ne('class1'),'molecule_id']))
    lengths=base_length(ans.loc[reachable].reset_index(),forbidden)
    assert lengths['below_9']==0
    features_set={p.name.removesuffix('.json.gz') for p in (BUILD/arm/'features').glob('*.json.gz')}
    c3=[]
    insertions={}
    for j in jobs.itertuples(index=False):
        mid,cond=j.molecule_id,j.condition
        name=f'{mid}_{cond}'
        scored=lists.get((mid,cond),[])
        computed=name in features_set
        if cond in ('exact','class1') and computed:
            insertions[(mid,cond)]=len(select(scored,.02,3,pool))
        if cond=='class1':continue
        g=gen[(gen.molecule_id==mid)&(gen.condition==cond)].iloc[0]
        b=base.loc[(mid,cond)]
        if not computed:
            if arm=='control' or g.added==0:
                rr,slot=b.rr,b.slot
            else:
                assert not g.capped_reached
                rr,slot=0.,0
            inserted=None
        else:
            f=fingerprint(j.answer)
            hidden=row_hidden_fn(BY_NAME[cond],fp64(f[None,:])[0],None,rs)
            chosen=select_radius(scored,.02,3,pool_rows,forbidden,hidden)
            rr,slot=reciprocal_rank([key_and_composition(c.smiles) for c in chosen],[key_and_composition(j.answer)],(2,5,10))
            inserted=len(chosen)
        c3.append({'molecule_id':mid,'condition':cond,'group':j.group,'arm':arm,'rr':rr,'slot':slot,
            'base_rr':b.rr,'delta':rr-b.rr,'reached':g.capped_reached,'base_reached':b.reached,
            'added':int(g.added),'inserted':inserted,'scored':computed})
        clear_caches()
    costs=[]
    for r in oldcost.itertuples(index=False):
        cond='class1' if r.group=='class1_refs' else 'exact'
        name=f'{r.molecule_id}_{cond}.json.gz'
        n=insertions.get((r.molecule_id,cond))
        added=0 if arm=='control' else read_gz(BUILD/arm/'candidates'/name)['stats']['added']
        if n is None:
            assert added==0
            n=r.inserted
        rank_=shifted(r.base_rank,n,(2,5,10))
        after=1/rank_ if rank_ else 0.
        # Canonical reciprocal ranks avoid CSV-parser roundoff counting unchanged
        # ranks as microscopic "gains" in the paired bootstrap diagnostics.
        previous_rr=1/r.with_rank if r.with_rank else 0.
        pool_rr=1/r.base_rank if r.base_rank else 0.
        costs.append({'molecule_id':r.molecule_id,'group':r.group,'fold':r.fold,'arm':arm,'inserted':n,
            'base_rank':r.base_rank,'with_rank':rank_,'pool_rr':pool_rr,'base_rr':previous_rr,
            'with_rr':after,'delta':after-previous_rr,'delta_pool':after-pool_rr,'added':added})
    c3=pd.DataFrame(c3); costs=pd.DataFrame(costs)
    if arm=='control':
        assert np.allclose(c3.delta,0,rtol=0,atol=1e-14)
        assert np.allclose(costs.delta,0,rtol=0,atol=1e-14)
    c3.to_csv(dest,index=False)
    costs.to_csv(RESULTS/arm/'cost_paired.csv',index=False)
    write_json(RESULTS/arm/'selection.json',{'class3_jobs':len(c3),'cost_rows':len(costs),'cost_unique_molecules':costs.molecule_id.nunique(),
        'slots':[2,5,10],'threshold':.02,'base_pool_lengths':lengths,'control_rr_cost_parity':arm=='control'})


def report(arm):
    from benchmark.class3_radius.novelty import distribution
    d=pd.read_csv(RESULTS/arm/'score_paired.csv')
    costs=pd.read_csv(RESULTS/arm/'cost_paired.csv')
    novelty=pd.read_csv(OLD/'novelty.csv')
    r={'class3':{},'costs':{},'adaptive_dev':True,'bootstrap_replicates':4000,'seed':20261107,'selection_adjusted':False,
       'cost_baseline':'609 held-out crossfit2 predictions; incremental versus frozen mass_feasible',
       'public_board_projection':None,'radius_limit':'depth1000 post-filter approximation'}
    for cond in ('exact','r0.7'):
        r['class3'][cond]={}
        for group in ('all','would-be A','would-be B','would-be 3'):
            t=d[d.condition.eq(cond)&(True if group=='all' else d.group.eq(group))]
            nv=novelty[novelty.condition.eq(cond)&(True if group=='all' else novelty.group.eq(group))]
            r['class3'][cond][group]={'n':len(t),'base_mrr':float(t.base_rr.mean()),'mrr':float(t.rr.mean()),
                'paired':paired(t.delta),'nn_lib':distribution(nv.nn_lib)}
    for group,t in costs.groupby('group'):
        r['costs'][group]={'n':len(t),'mrr':float(t.with_rr.mean()),'pool_mrr':float(t.pool_rr.mean()),
                         'incremental':paired(t.delta),'versus_pool':paired(t.delta_pool)}
    pin=json.loads((RESULTS/'model_provenance.json').read_text())
    for name,digest in pin['inputs'].items():
        assert file_hash(name)==digest,name
    ids_path=next(name for name in pin['inputs'] if name.endswith('_ids.txt'))
    from pathlib import Path
    clean=set(Path(ids_path).read_text().split())
    r['inherited_encoder_exposure']='Historical encoder may include benchmark aliases as hard negatives; full-panel ranking is exposure-affected.'
    r['conservative_alias_clean_subset']={'class3':{},'costs':{},'scope':'Alias-negative screen only; not complete training-provenance clearance.'}
    sub=r['conservative_alias_clean_subset']
    for cond in ('exact','r0.7'):
        sub['class3'][cond]={}
        for group in ('all','would-be A','would-be B','would-be 3'):
            t=d[d.molecule_id.isin(clean)&d.condition.eq(cond)&(True if group=='all' else d.group.eq(group))]
            nv=novelty[novelty.molecule_id.isin(clean)&novelty.condition.eq(cond)&(True if group=='all' else novelty.group.eq(group))]
            sub['class3'][cond][group]={'n':len(t),'base_mrr':float(t.base_rr.mean()),'mrr':float(t.rr.mean()),
                                      'paired':paired(t.delta),'nn_lib':distribution(nv.nn_lib)}
    for group,t in costs[costs.molecule_id.isin(clean)].groupby('group'):
        sub['costs'][group]={'n':len(t),'mrr':float(t.with_rr.mean()),'incremental':paired(t.delta),'versus_pool':paired(t.delta_pool)}
    write_json(RESULTS/arm/'scores.json',r)
