"""Private, checkpointed DN15 experiments; every worker reads answer-free files.

MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec /home/dean/mass-spec/.venv/bin/python -I rankers/dn15_spectra/run.py prepare
Stages: control, evaluate-control, generate ARM, evaluate ARM, features ARM,
rank ARM, read ARM, report ARM. Generation and evaluation are separate commands.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from predict.paths import input_path,file_hash
from rankers.dn15_spectra.generate import ARMS,Query,ObservedSpectrum,generate,EXTRA_CAP,MAX_REFERENCES
PREVIOUS=Path('/home/dean/mass-spec-c3-round10')
OLD=PREVIOUS/'results/c3_followups'
BUILD=ROOT/'build/dn15_spectra'
RESULTS=ROOT/'results/dn15/spectra'
CFG={'model':str(ROOT/'predict/class3/channel_c3.json'),'slots':[2,5,10],'threshold':.02,'gate_library':False,
     'relatives':20,'max_candidates':300,'pairs':True,'relative_selection':'mass_feasible','analogue_depth':1000}
SAFE_COLUMNS=['ms2_mzs','ms2_normalized_intensities','precursor_mz','adduct']
W={}


def write_json(path,obj):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def read_gz(path):
    with gzip.open(path,'rt') as f:
        return json.load(f)


def write_gz(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    tmp=path.with_suffix('.tmp')
    with gzip.open(tmp,'wt') as f:
        json.dump(obj,f)
    tmp.replace(path)


def clean_spectra(rows):
    """Feature extraction from already cleaned data; deduplicate query observations.

    Reuse the fixed fragment scorer's 40-peak, 1% intensity feature selection,
    never clean/renormalize the raw query input. Twins cannot create consensus.
    """
    from predict.scorers.frag2 import spectra_of
    out=[]
    for s in spectra_of(rows[SAFE_COLUMNS]):
        duplicate=any(s.carriers==v.carriers and len(s.mz)==len(v.mz)
                      and np.allclose(s.mz,v.mz,atol=1e-4,rtol=0)
                      and np.allclose(s.w,v.weights,atol=1e-4,rtol=0) for v in out)
        if not duplicate:
            out.append(ObservedSpectrum(tuple(s.mz),tuple(s.w),tuple(s.carriers)))
    return tuple(out)


def prepare():
    from benchmark.baselines import raw_query_rows
    from benchmark.class3_radius.dump import deep_lists
    from benchmark.conditions import hidden_candidate_keys,query_observation_keys,twin_observation_keys,library_mask
    from benchmark.class3_radius.core import fp64,popcount64,tanimoto_one
    from predict.scorers.analogue import fingerprint
    import pyarrow.parquet as pq
    if (RESULTS/'inputs.json').exists():
        raise FileExistsError('prepared inputs exist')
    panel=json.loads((OLD/'panel.json').read_text())
    inputs={PREVIOUS/'build/c3_followups/jobs.parquet':panel['jobs_sha256'],
            PREVIOUS/'build/c3_followups/analogues_class1.parquet':panel['class1_deep_sha256'],
            PREVIOUS/'build/radius/analogues_deep.parquet':panel['class3_deep_sha256']}
    for p,h in inputs.items():
        assert file_hash(p)==h,p
    prior_validation=json.loads((OLD/'validation.json').read_text())
    for name,h in prior_validation['input_sha256'].items():
        assert file_hash(input_path(name))==h,name
        inputs[input_path(name)]=h
    assert file_hash(Path(CFG['model']))==json.loads((OLD/'ranking_run.json').read_text())['model_sha256']
    inputs[Path(CFG['model'])]=file_hash(Path(CFG['model']))
    jobs=pd.read_parquet(PREVIOUS/'build/c3_followups/jobs.parquet')
    final_ids=set((ROOT/'benchmark/frozen/final_slice_t1.txt').read_text().split())
    assert not set(jobs.molecule_id)&final_ids
    assert jobs[jobs.condition.eq('exact')].molecule_id.nunique()==2146
    assert len(jobs)==4901
    rows=raw_query_rows(1)
    deep={'class1':deep_lists(PREVIOUS/'build/c3_followups/analogues_class1.parquet'),
          'class3':deep_lists(PREVIOUS/'build/radius/analogues_deep.parquet')}
    pa_=pd.read_parquet(input_path('build/ranker/pool_A.parquet'),columns=['molecule_key','smiles'])
    smiles=dict(zip(pa_.molecule_key,pa_.smiles))
    hidden=hidden_candidate_keys(1,'class3')
    # Metadata-only visibility audit: no hidden library spectra or structures enter workers.
    meta=pq.read_table(input_path('build/clean/combined.parquet'),columns=['molecule_key','observation_key']).to_pandas()
    viskeys={}
    counts={}
    for condition in ('class1','class3'):
        visible=library_mask(meta.molecule_key,meta.observation_key,1,condition)
        forbidden_obs=query_observation_keys(1)|twin_observation_keys(1)
        assert not set(meta.loc[visible,'observation_key'])&forbidden_obs
        viskeys[condition]=set(meta.loc[visible,'molecule_key'])
        counts[condition]=int(visible.sum())
    lib=pd.read_parquet(PREVIOUS/'build/radius/library.parquet',columns=['molecule_key'])
    f=fp64(np.load(PREVIOUS/'build/radius/library_fp.npy',mmap_mode='r'))
    pop=popcount64(f)
    librow={k:i for i,k in enumerate(lib.molecule_key)}
    radius_checks=0
    all_keys=set()
    n_specs=[]
    inputs_dir=BUILD/'inputs'
    for ix,j in enumerate(jobs.to_dict('records')):
        mid,cond=j['molecule_id'],j['condition']
        source=deep['class1' if cond=='class1' else 'class3'].get(mid,{})
        keys=list(j['keys'])
        assert set(keys)<=viskeys['class1' if cond=='class1' else 'class3']
        if cond!='class1':
            assert not set(keys)&hidden
        if cond=='r0.7' and keys:
            # Evaluator-owned audit. The fingerprint and answer never enter safe payloads.
            ri=np.array([librow[k] for k in keys])
            q=fp64(fingerprint(j['answer'])[None,:])[0]
            assert np.all(tanimoto_one(q,f[ri],pop[ri])<.7)
            radius_checks+=len(ri)
        an={k:source[k] for k in keys}
        qrows=rows[mid][SAFE_COLUMNS]
        spectra=clean_spectra(qrows)
        n_specs.append(len(spectra))
        all_keys.update(keys)
        payload={'mass':float(j['mass']),'analogues':an,'smiles':{k:smiles[k] for k in keys if smiles.get(k)},
                 'spectra':[asdict(s) for s in spectra],'n_spectra':len(qrows),
                 'rows':[{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in r.items()} for r in qrows.to_dict('records')]}
        assert set(payload)=={'mass','analogues','smiles','spectra','n_spectra','rows'}
        write_gz(inputs_dir/f'{mid}_{cond}.json.gz',payload)
        if (ix+1)%1000==0:
            print(f'Prepared and audited {ix+1}/{len(jobs)}',flush=True)
    jobs.drop(columns=['keys']).to_parquet(BUILD/'evaluation.parquet',index=False)
    jobs[['molecule_id','condition']].to_csv(BUILD/'index.csv',index=False)
    excluded={}
    for name in ('exclude_keys.txt','exclude_alias_keys.txt'):
        p=ROOT/'benchmark/frozen'/name
        ks=set(p.read_text().split())
        excluded[name]={'sha256':file_hash(p),'count':len(ks),'visible_inference_reference_overlap':len(all_keys&ks)}
    inputs.update({input_path('build/benchmark/tier1_queries.parquet'):file_hash(input_path('build/benchmark/tier1_queries.parquet')),
                   PREVIOUS/'build/radius/library.parquet':file_hash(PREVIOUS/'build/radius/library.parquet'),
                   PREVIOUS/'build/radius/library_fp.npy':file_hash(PREVIOUS/'build/radius/library_fp.npy')})
    for name in ('generation.csv','class3_per_molecule.csv','cost_per_molecule.csv','cost_base.csv','novelty.csv','panel.json','ranking_run.json'):
        inputs[OLD/name]=file_hash(OLD/name)
    write_json(RESULTS/'inputs.json',{'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        'inputs':{str(p):h for p,h in inputs.items()},'jobs':len(jobs),'dev_n':2146,'hard_n':1010,
        'generator_payload_fields':list(payload),'generator_query_fields':['mass','relatives','spectra'],
        'evaluation_only_fields':list(jobs.drop(columns=['keys']).columns),'visible_library_rows':counts,
        'radius_donor_fingerprint_checks':radius_checks,'alias_forbidden_keys':len(hidden),
        'query_observation_keys':len(query_observation_keys(1)),'query_twin_keys':len(twin_observation_keys(1)),
        'final_ids_read_only_for_exclusion':True,'final_slice_evaluated':False,'final_overlap':0,
        'exclusions':excluded,'training':'none; inference-local fragments only; no representation or negative pools',
        'unique_usable_spectra_distribution':pd.Series(n_specs).value_counts().sort_index().to_dict(),
        'radius_limit':'depth1000 post-filter approximation; can omit eligible neighbours after hiding'})


def candidate_rows(cs):
    return [{'smiles':c.smiles,'mass':c.mass,'provenance':c.provenance,'key':c.key,'inchikey14':c.inchikey14} for c in cs]


def as_candidates(rows):
    from predict.class3.generate import Candidate
    out=[]
    for r in rows:
        c=Candidate(r['smiles'],r['mass'],r.get('key'),r.get('inchikey14'))
        c.provenance=[(int(p[0]),p[1],tuple(p[2]),int(p[3])) for p in r['provenance']]
        out.append(c)
    return out


def clear_caches():
    from predict.merge import METRIC_KEYS
    from predict.class3.generate import _IK14
    METRIC_KEYS.clear(); _IK14.clear()


def control_one(name):
    from predict.class3.channel import Channel
    start=time.time()
    out=BUILD/'control'/name
    if out.exists():
        return name,read_gz(out)['seconds']
    d=read_gz(BUILD/'inputs'/name)
    channel=Channel(CFG)
    cs=channel.candidates(d['analogues'],d['smiles'].get,d['mass'])
    write_gz(out,{'candidates':candidate_rows(cs),'seconds':time.time()-start})
    clear_caches()
    return name,time.time()-start


def generate_one(task):
    from predict.class3.channel import relatives_of
    from predict.merge import metric_key
    arm,name=task
    start=time.time()
    out=BUILD/arm/'candidates'/name
    if out.exists():
        return name,read_gz(out)['seconds']
    d=read_gz(BUILD/'inputs'/name)
    # The generation boundary carries none of the evaluation parquet's columns.
    q=Query(d['mass'],tuple(relatives_of(d['analogues'],d['smiles'].get,MAX_REFERENCES)),
            tuple(ObservedSpectrum(tuple(s['mz']),tuple(s['weights']),tuple(s['carriers'])) for s in d['spectra']))
    raw,_,stats=generate(arm,q)
    base=read_gz(BUILD/'control'/name)['candidates']
    keys={metric_key(r['smiles']) for r in base}
    new=[p for p in raw if p.candidate.key not in keys]
    capped=new[:EXTRA_CAP]
    cs=sorted(as_candidates(base)+[p.candidate for p in capped],key=lambda c:c.smiles)
    stats.update(raw_novel=len(new),added=len(capped),output_saturated=len(new)>EXTRA_CAP,
                 retained_baseline_rows=len(base),baseline_metric_keys=len(keys-{None}))
    write_gz(out,{'candidates':candidate_rows(cs),'raw_extra':candidate_rows([p.candidate for p in new]),
                  'trace':[{'smiles':p.candidate.smiles,'support':p.support,'traces':p.traces} for p in capped],
                  'stats':stats,'seconds':time.time()-start})
    clear_caches()
    return name,time.time()-start


def run_tasks(stage,arm=None,cost=False):
    index=pd.read_csv(BUILD/'index.csv')
    if stage=='generate':
        index=index[index.condition.eq('class1') if cost else index.condition.ne('class1')]
        updates=Path('/home/dean/mass-spec-dn15-manager/results/dn15/manager/updates/spectra.md')
        print(updates.read_text(),flush=True)
        launch=RESULTS/arm/('cost_launch.json' if cost else 'launch.json')
        record={
            'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'updates_sha256':file_hash(updates),
            'decision_sha256':file_hash(RESULTS/'DECISIONS.md'),'affinity':sorted(os.sched_getaffinity(0)),
            'source':{n:file_hash(Path(__file__).parent/n) for n in ('generate.py','run.py')}}
        if launch.exists():
            previous=json.loads(launch.read_text())
            assert record['source']==previous['source'] and record['decision_sha256']==previous['decision_sha256']
            write_json(launch.with_name(launch.stem+'_resume_'+str(time.time_ns())+'.json'),record)
        else:
            write_json(launch,record)
    names=[f'{r.molecule_id}_{r.condition}.json.gz' for r in index.itertuples(index=False)]
    started=time.time()
    fn=control_one if stage=='control' else generate_one
    tasks=names if stage=='control' else [(arm,n) for n in names]
    done=[]
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0)),mp_context=get_context('spawn')) as pool:
        for i,r in enumerate(pool.map(fn,tasks,chunksize=1)):
            done.append(r)
            if (i+1)%100==0 or i+1==len(names):
                print(f'{stage} {arm or ""} {i+1}/{len(names)}; {time.time()-started:.1f}s',flush=True)
    write_json(RESULTS/(arm or 'control')/('cost_run.json' if cost else 'run.json'),{'jobs':len(done),
        'seconds':time.time()-started,'worker_seconds':sum(t for _,t in done),'processes':len(os.sched_getaffinity(0))})


def correct_labels(cs,answer):
    from rankers.class3_round10.run import heavy_graph
    from benchmark.scorer import key_and_composition
    ag=heavy_graph(answer)
    accepted=key_and_composition(answer)
    labels={r['smiles']:heavy_graph(r['smiles'])==ag and key_and_composition(r['smiles'])==accepted for r in cs}
    return labels


def evaluate(arm=None):
    dest=RESULTS/(arm or 'control')/'paired.csv'
    if dest.exists(): raise FileExistsError(dest)
    jobs=pd.read_parquet(BUILD/'evaluation.parquet')
    baseline=pd.read_csv(OLD/'generation.csv')
    baseline=baseline[baseline.arm.eq('mass_feasible')].set_index(['molecule_id','condition'])
    records=[]
    for j in jobs.to_dict('records'):
        mid,cond=j['molecule_id'],j['condition']
        name=f'{mid}_{cond}.json.gz'
        if arm and cond=='class1':continue
        base=read_gz(BUILD/'control'/name)['candidates']
        expected=baseline.loc[(mid,cond)]
        labels=correct_labels(base,j['answer'])
        reached=any(labels.values())
        assert len(base)==expected.n_candidates and reached==expected.reached,(mid,cond)
        rec={k:j[k] for k in ('molecule_id','condition','group','original_panel','cost_id')}
        rec.update(base_count=len(base),base_reached=reached)
        if arm:
            d=read_gz(BUILD/arm/'candidates'/name)
            labels.update(correct_labels(d['candidates']+d['raw_extra'],j['answer']))
            cap_hit=any(labels[r['smiles']] for r in d['candidates'])
            raw_hit=reached or any(labels[r['smiles']] for r in d['raw_extra'])
            assert not reached or cap_hit
            rec.update(arm=arm,raw_reached=raw_hit,capped_reached=cap_hit,raw_delta=int(raw_hit)-int(reached),
                capped_delta=int(cap_hit)-int(reached),n_candidates=len(d['candidates']),
                raw_candidates=len(base)+len(d['raw_extra']),generation_s=d['seconds'],**d['stats'])
        records.append(rec)
        from rankers.class3_round10.run import heavy_graph
        heavy_graph.cache_clear()
        clear_caches()
    dest.parent.mkdir(parents=True,exist_ok=True)
    table=pd.DataFrame(records)
    if arm:
        novelty=pd.read_csv(OLD/'novelty.csv')[['molecule_id','condition','nn_lib','visible_deep','truncated_20']]
        table=table.merge(novelty,on=['molecule_id','condition'],validate='one_to_one')
    table.to_csv(dest,index=False)
    if arm is None:
        score=pd.read_csv(OLD/'class3_per_molecule.csv')
        score=score[score.arm.eq('mass_feasible')]
        write_json(RESULTS/'control/parity.json',{'jobs':len(records),'candidate_count_disagreements':0,'reach_disagreements':0,
            'counts':pd.DataFrame(records).groupby('condition').base_reached.sum().to_dict(),
            'historical_mrr_not_yet_reranked':score.groupby('condition').rr.mean().to_dict()})
    else:
        write_json(RESULTS/arm/'coverage.json',coverage_report(table))


def paired(v):
    v=np.asarray(v,float)
    rng=np.random.default_rng(20261107)
    boot=v[rng.integers(0,len(v),(4000,len(v)))].mean(axis=1)
    return {'delta':float(v.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist(),'gained':int((v>0).sum()),'lost':int((v<0).sum())}


def coverage_report(d):
    from benchmark.class3_radius.novelty import distribution
    novelty=pd.read_csv(OLD/'novelty.csv')
    report={'adaptive_dev':True,'bootstrap':{'seed':20261107,'replicates':4000,'selection_adjusted':False},
            'radius_limit':'depth1000 post-filter approximation','new_candidate_cap':EXTRA_CAP,'baseline_preserved':True,
            'rank_scoring_required':bool(d.raw_delta.any() or d.capped_delta.any()),'conditions':{}}
    for cond in ('exact','r0.7'):
        report['conditions'][cond]={}
        for group in ('all','would-be A','would-be B','would-be 3'):
            t=d[d.condition.eq(cond)&(True if group=='all' else d.group.eq(group))]
            nv=novelty[novelty.condition.eq(cond)&(True if group=='all' else novelty.group.eq(group))]
            report['conditions'][cond][group]={'n':len(t),'baseline_reach':int(t.base_reached.sum()),
                'raw_reach':int(t.raw_reached.sum()),'capped_reach':int(t.capped_reached.sum()),
                'raw_paired':paired(t.raw_delta),'capped_paired':paired(t.capped_delta),'nn_lib':distribution(nv.nn_lib),
                'mean_candidates':float(t.n_candidates.mean()),'mean_raw_candidates':float(t.raw_candidates.mean()),
                'new_query_coverage':int(t.added.gt(0).sum()),'raw_new_query_coverage':int(t.raw_novel.gt(0).sum()),
                'valid_candidates':int(t.valid_metric_candidates.sum()),'added_candidates':int(t.added.sum()),
                'search_saturated':int(t.search_saturated.sum()),'output_saturated':int(t.output_saturated.sum()),
                'vocabulary_one_saturated':int(t.one_uncapped.gt(2400).sum()),'vocabulary_two_saturated':int(t.two_uncapped.gt(2400).sum()),
                'intermediate_saturated':int(t.intermediate_saturated.sum()),'generation_worker_s':float(t.generation_s.sum()),
                'retained_baseline_answers':int(t.base_reached.sum()),'nn_lib_truncated_20':int(nv.truncated_20.sum()),
                'visible_deep_below_80':int(nv.visible_deep.lt(80).sum())}
    return report


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['prepare','control','evaluate-control','generate','evaluate','features','rank','read','report'])
    ap.add_argument('arm',nargs='?',choices=(*ARMS,'control'))
    ap.add_argument('--cost',action='store_true')
    args=ap.parse_args()
    if args.stage=='prepare':prepare()
    elif args.stage=='control':run_tasks('control')
    elif args.stage=='evaluate-control':evaluate()
    elif args.stage=='generate':run_tasks('generate',args.arm,args.cost)
    elif args.stage=='evaluate':evaluate(args.arm)
    else:
        from rankers.dn15_spectra import scoring
        getattr(scoring,args.stage)(args.arm)
