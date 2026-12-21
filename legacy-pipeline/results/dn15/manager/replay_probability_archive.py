"""Replay the deleted historical probability archive; require its original hash.

Uses the validated historical source snapshot, original fixed settings and only
its original 1680 inference jobs. No new candidate or comparative selection.
"""
import gzip,hashlib,json,os,sys,time
from datetime import datetime,timezone
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
ROOT=Path(__file__).resolve().parents[3]
SOURCE=ROOT/'build/dn15_recovery/replay_source'
MIRROR=ROOT/'build/dn15_recovery/round10'
WORK=ROOT/'build/dn15_recovery/probability_replay'
sys.path.insert(0,str(SOURCE))
import numpy as np
import pandas as pd


def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def init():
    from rankers.class3_followups import run as R
    from predict.class3.channel import Channel
    from predict.scorers.analogue import Structures,LOCAL_STRUCTURES
    from rankers.class3_round10.generators import extended_table,ExtendedGenerator
    from predict.paths import input_path
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    R.BUILD=WORK
    t=pd.read_parquet(input_path('build/ranker/pool_A.parquet'),columns=['molecule_key','smiles'])
    rows=pd.read_parquet(WORK/'dev_queries.parquet')
    R.W.update(rows={m:g.reset_index(drop=True) for m,g in rows.groupby('molecule_id',sort=False)},
        smiles=dict(zip(t.molecule_key,t.smiles)),structures=Structures(LOCAL_STRUCTURES),
        baseline=Channel(R.CFG),mass_feasible=Channel({**R.CFG,'relative_selection':'mass_feasible','analogue_depth':1000}),
        extensions={a:ExtendedGenerator(extended_table(a)) for a in R.ARMS[2:]})


def one(task):
    from rankers.class3_followups import run as R
    j,refs=task
    path=WORK/'features'/f"{j['molecule_id']}_{j['condition']}.json.gz"
    if path.exists():return None
    value=R.one(task)
    R.heavy_graph.cache_clear()
    from predict import merge
    from predict.class3 import generate
    merge.METRIC_KEYS.clear();generate._IK14.clear()
    return value


def main():
    from predict.paths import input_path
    from benchmark.class3_radius.dump import deep_lists
    WORK.mkdir(parents=True,exist_ok=True);(WORK/'features').mkdir(exist_ok=True)
    jobs=pd.read_parquet(MIRROR/'build/c3_followups/jobs.parquet')
    old=pd.read_csv(MIRROR/'results/c3_followups/generation.csv')
    required=set(zip(old.loc[old.inference,'molecule_id'],old.loc[old.inference,'condition']))
    assert len(required)==1680
    qs=pd.read_parquet(input_path('build/benchmark/tier1_queries.parquet'),filters=[('molecule_id','in',jobs.molecule_id.unique().tolist())])
    qs.to_parquet(WORK/'dev_queries.parquet',index=False)
    deep={'class1':deep_lists(MIRROR/'build/c3_followups/analogues_class1.parquet'),'class3':deep_lists(MIRROR/'build/radius/analogues_deep.parquet')}
    tasks=[]
    for j in jobs.to_dict('records'):
        if (j['molecule_id'],j['condition']) not in required:continue
        source=deep['class1' if j['condition']=='class1' else 'class3'].get(j['molecule_id'],{})
        tasks.append((j,{k:source[k] for k in j['keys']}))
    expected={(r.molecule_id,r.condition,r.arm):(r.n_candidates,r.reached) for r in old.itertuples(index=False)}
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0)),mp_context=get_context('spawn'),initializer=init) as pool:
        for i,meta in enumerate(pool.map(one,tasks,chunksize=1),1):
            if meta:
                for r in meta:assert (r['n_candidates'],r['reached'])==expected[r['molecule_id'],r['condition'],r['arm']]
            if i%50==0:print('Historical feature replay',i,len(tasks),round(time.monotonic()-start,1),flush=True)
    print('Historical features complete; ranking with numerical torch pin four',flush=True)
    import torch
    from ranker.model import PairModel
    from ranker.score import load_queries
    from predict.class3.channel import ChannelModel,StructureEmbedder,ranker_columns
    from rankers.class3_round10.rank import as_candidates
    from predict.merge import load_params,molecule_query
    torch.set_num_threads(4)
    model=PairModel.load(input_path('build/ranker/checkpoints/final/best.pt'),'cpu')[0]
    embedder=StructureEmbedder(model);channel=ChannelModel.read(MIRROR/'predict/class3/channel_c3.json')
    rq=load_queries(WORK/'dev_queries.parquet')
    ids_table=pd.read_parquet(input_path('build/benchmark/tier1_queries.parquet'),columns=['molecule_id'])
    sizes=ids_table.groupby('molecule_id',sort=True).size()
    ids=list(sizes.index.astype(str));starts=np.r_[0,np.cumsum(sizes.to_numpy())].astype(int)
    emb=np.load(input_path('build/merge/query_embeddings_t1.npy'),mmap_mode='r')
    assert starts[-1]==len(emb)
    params=load_params(MIRROR/'predict/merge_params.json')
    queries={m:molecule_query(m,rq[m],emb[starts[i]:starts[i+1]],params,lambda *_:None) for i,m in enumerate(ids) if m in rq}
    records=[]
    for i,path in enumerate(sorted((WORK/'features').glob('*.json.gz')),1):
        mid,cond=path.name.removesuffix('.json.gz').rsplit('_',1)
        with gzip.open(path,'rt') as f:parts=json.load(f)
        for arm,rows,xx in parts:
            cs=as_candidates(rows);X=np.asarray(xx,np.float64)
            if cs:
                e,ok=embedder.embed([c.smiles for c in cs]);X=ranker_columns(X,e,ok,queries[mid])
            p=channel.proba(X,cs)
            records.extend({'molecule_id':mid,'condition':cond,'arm':arm,'smiles':c.smiles,'mass':c.mass,'p':float(prob),'is_answer':row['is_answer']} for c,prob,row in zip(cs,p,rows))
        if i%100==0:print('Historical ranking',i,1680,flush=True)
    dest=WORK/'probabilities.parquet';pd.DataFrame(records).to_parquet(dest,index=False)
    actual=digest(dest);wanted=json.loads((MIRROR/'results/c3_followups/ranking_run.json').read_text())['probabilities_sha256']
    report={'utc':datetime.now(timezone.utc).isoformat(),'rows':len(records),'jobs':1680,'actual_sha256':actual,'original_sha256':wanted,'match':actual==wanted,'seconds':time.monotonic()-start,'affinity':sorted(os.sched_getaffinity(0)),'torch_threads':4,'new_comparative_trial':False}
    with (ROOT/'results/dn15/manager/probability_recovery.json').open('x') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps(report),flush=True)
    assert actual==wanted,'Replay did not recover original bytes; never rebless'
    import shutil
    shutil.copyfile(dest,MIRROR/'build/c3_followups/probabilities.parquet')


if __name__=='__main__':main()
