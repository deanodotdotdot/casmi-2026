"""Recompute every reported rate from committed per-query JSON records."""
import gzip
import json
import os
from pathlib import Path
import sys

os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

HERE=Path(__file__).resolve().parent


def load(name):
    with gzip.open(HERE/name,'rt') as f:
        return [json.loads(x) for x in f]


def save(name,obj):
    (HERE/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def paired(base,cand,clusters):
    b,c=np.array(base,dtype=float),np.array(cand,dtype=float)
    if not len(b):
        return dict(n=0)
    ids,inv=np.unique(clusters,return_inverse=True)
    sums=np.bincount(inv,weights=c-b)
    ns=np.bincount(inv)
    rng=np.random.default_rng(20261207)
    bs=[]
    for _ in range(10):
        draw=rng.integers(0,len(ids),size=(500,len(ids)))
        bs.extend(sums[draw].sum(axis=1)/ns[draw].sum(axis=1))
    return dict(n=len(b),clusters=len(ids),baseline_hits=int(b.sum()),combined_hits=int(c.sum()),
                baseline_recall=float(b.mean()),combined_recall=float(c.mean()),
                delta=float((c-b).mean()),cluster_ci95=np.percentile(bs,[2.5,97.5]).tolist(),
                wins=int(((c-b)>0).sum()),losses=int(((c-b)<0).sum()))


def retrieval_report():
    rows=load('parent_top25.jsonl.gz')
    by={}
    for r in rows:
        by.setdefault(r['molecule_id'],[]).append(r)
    slices={
        'boardsim_ac dev_2_3 Class 3A + Class 3B (strict Tier 3B retrieval)':
            [mid for mid,rs in by.items() if rs[0]['in_dev23']],
        'Enveda natural products (enveda_0_4)':
            [mid for mid,rs in by.items() if rs[0]['dataset']=='enveda_natural_products'],
        'TIMS Bench plant standards (timsbench)':
            [mid for mid,rs in by.items() if rs[0]['dataset']=='timsbench_plant_standards'],
    }
    result={}
    for label,mids in slices.items():
        result[label]={'n':len(mids),'recall':{}}
        for p in (5,10,20,25):
            result[label]['recall'][str(p)]={str(t):{
                'hits':sum(any(r['tanimoto_eval_only']>=t for r in by[mid] if r['parent_rank']<=p) for mid in mids),
                'rate':float(np.mean([any(r['tanimoto_eval_only']>=t for r in by[mid] if r['parent_rank']<=p) for mid in mids]))
                } for t in (.5,.6)}
    save('parent_recall.json',dict(method='W13-C1 H1 Morgan4096 FP cosine; blind Rank1 formula conditioning',
         all_masses=True,delta_filter=False,tau_cluster=.72,returned_parents=len(rows),
         cluster_leaks=sum(r['tanimoto_eval_only']>=.72 for r in rows),slices=result))


def spectral_report():
    import pyarrow.parquet as pq
    rows=pq.read_table(HERE/'spectral_retrieval_top25.parquet',
        filters=[('is_dev04','==',True),('fold','in',['0','1','2','3','4']),('regime','==','tier3b')]).to_pylist()
    result={}
    for ranking in sorted({r['ranking'] for r in rows}):
        sub=[r for r in rows if r['ranking']==ranking]
        by={}
        for r in sub:
            by.setdefault(r['molecule_id'],[]).append(r)
        slices={'boardsim_ac dev_2_3':[m for m,rs in by.items() if rs[0]['in_dev_2_3']],
                'Enveda natural products (enveda_0_4)':[m for m,rs in by.items() if rs[0]['dataset']=='enveda_natural_products'],
                'TIMS Bench plant standards (timsbench)':[m for m,rs in by.items() if rs[0]['dataset']=='timsbench_plant_standards']}
        for label,mids in slices.items():
            result[ranking+' / '+label]={'n':len(mids),'recall':{
                str(p):{str(t):dict(hits=sum(any(r['tanimoto_to_truth_eval_only']>=t for r in by[m] if r['rank']<=p) for m in mids),
                    rate=float(np.mean([any(r['tanimoto_to_truth_eval_only']>=t for r in by[m] if r['rank']<=p) for m in mids])))
                    for t in (.5,.6)} for p in (5,10,20,25)}}
    save('spectral_parent_recall.json',dict(slices=result,tau_cluster=.72,remaining_mass_gate_da=200,protected_clean=True))


def generation_report(arm):
    rows=load(f'generation_{arm}.jsonl.gz')
    slices={
        'boardsim_ac dev_2_3':[r for r in rows if r['in_dev23']],
        'Enveda natural products (enveda_0_4)':[r for r in rows if r['dataset']=='enveda_natural_products'],
        'TIMS Bench plant standards (timsbench)':[r for r in rows if r['dataset']=='timsbench_plant_standards'],
    }
    results={}
    for label,rs in slices.items():
        arms={}
        for nf in ('1','3'):
            for k in ('25','50','100'):
                hits=np.array([r['arms'][nf]['hits'][k] for r in rs],bool)
                ar=dict(n=len(rs),standalone_hits=int(hits.sum()),standalone_recall=float(hits.mean()),
                        h1_only_hits=sum(r['arms'][nf]['h1_hits'][k] for r in rs),
                        generated_any=sum(r['arms'][nf]['generated'] for r in rs))
                for regime in ('3a','3b'):
                    base=np.array([r['baseline_'+regime] for r in rs],bool)
                    gains=hits&~base
                    ar[regime]=paired(base,base|hits,[r['cluster_id'] for r in rs])
                    ar[regime]['net_new_hits']=int(gains.sum())
                    ar[regime]['net_new_pp']=float(gains.mean()*100)
                    ar[regime]['eligible_net_new_hits']=sum(bool(g) and r['eligible'] for g,r in zip(gains,rs))
                    ar[regime]['fraction_net_new_eligible']=float(np.mean([r['eligible'] for g,r in zip(gains,rs) if g])) if gains.any() else None
                    ar[regime]['weak_parent_proxy_net_new_hits']=sum(bool(g) and r.get('weak_parent_proxy_eligible',False) for g,r in zip(gains,rs))
                arms[f'blind_top{nf}_hit{k}']=ar
        results[label]=dict(n=len(rs),eligible=sum(r['eligible'] for r in rs),
            promoted=sum(r['promoted'] for r in rs),n_live_zero=sum(r['n_live']==0 for r in rs),arms=arms)
    gen=np.array([r['gen_seconds'] for r in rows])
    score=np.array([r['score_seconds'] for r in rows])
    retrieval=json.loads((HERE/'retrieval_timing.json').read_text())
    projection={}
    stage2_pairs_per_mol=float(np.mean([min(25,len(r['arms']['3']['top100'])) for r in rows]))
    for n in (400,1200):
        # Worker time was measured with two concurrent generators; project three CPU workers.
        # RDKit/FP work remains on CPU. GPU speedup is an unmeasured planning assumption.
        cpu=n*(float(gen.mean())/3+retrieval['mean_seconds'])
        extra_encoding_sec=n*1.0  # conservative CPU allowance for blind Top3 H1 encodings
        stage2_sec=n*stage2_pairs_per_mol*.045  # historical T20 2xT4 per-pair estimate
        projection[str(n)]=dict(cpu_generation_and_retrieval_sec=cpu,
            score_sec_at_4x_cpu_gpu_speedup=n*float(score.mean())/4,
            score_sec_at_8x_cpu_gpu_speedup=n*float(score.mean())/8,
            total_minutes_at_4x=(cpu+n*float(score.mean())/4)/60,
            total_minutes_at_8x=(cpu+n*float(score.mean())/8)/60,
            blind_top3_h1_encoding_cpu_allowance_sec=extra_encoding_sec,
            historical_full_stage2_top25_sec=stage2_sec,
            historical_full_stage2_seconds_per_pair=.045,
            mean_actual_top25_pairs_per_mol=stage2_pairs_per_mol,
            planning_total_minutes_at_4x=(cpu+extra_encoding_sec+n*float(score.mean())/4+stage2_sec)/60,
            planning_total_minutes_conservative=(2*(cpu+extra_encoding_sec)+n*float(score.mean())+stage2_sec)/60,
            assumed_cpu_workers=3,gpu_projection_measured=False,
            excludes_cold_start_and_baseline=True)
    board=results['boardsim_ac dev_2_3']['arms']['blind_top3_hit100']
    save(f'generation_{arm}_report.json',dict(retrieval_arm=arm,slices=results,
         timing=dict(n=len(rows),mean_generation_cpu_seconds=float(gen.mean()),p90_generation_cpu_seconds=float(np.percentile(gen,90)),
                     mean_h2_score_cpu_seconds=float(score.mean()),projection_2xT4=projection),
         fast_gate=dict(standalone_ge_25pct=board['standalone_recall']>=.25,
                        combined_ge_25pct=board['3b']['combined_recall']>=.25,
                        combined_ge_30pct=board['3b']['combined_recall']>=.30,
                        net_new_ge_10pp=board['3b']['net_new_pp']>=10,
                        standalone_recall=board['standalone_recall'],
                        combined_recall=board['3b']['combined_recall'],
                        net_new_pp=board['3b']['net_new_pp']),
         note='C3A diagnostic compares the same strictly C3B-parent-filtered search against answer-out baseline; no looser-parent arm was run.'))


def arm_comparison():
    h={r['molecule_id']:r for r in load('generation_h1.jsonl.gz')}
    s={r['molecule_id']:r for r in load('generation_spectral.jsonl.gz')}
    assert set(h)==set(s) and len(h)==1242
    result={}
    for label,mids in {
        'boardsim_ac dev_2_3':[m for m,r in s.items() if r['in_dev23']],
        'Enveda natural products (enveda_0_4)':[m for m,r in s.items() if r['dataset']=='enveda_natural_products'],
        'TIMS Bench plant standards (timsbench)':[m for m,r in s.items() if r['dataset']=='timsbench_plant_standards'],
    }.items():
        result[label]={}
        for nf in ('1','3'):
            for k in ('25','50','100'):
                result[label][f'blind_top{nf}_hit{k}']=paired(
                    [h[m]['arms'][nf]['hits'][k] for m in mids],
                    [s[m]['arms'][nf]['hits'][k] for m in mids],[s[m]['cluster_id'] for m in mids])
    save('generation_parent_arm_comparison.json',dict(slices=result,
        note='Same deterministic beam and checkpoints; spectral package retains |deltaMW|<=200; H1 has no mass gate.'))


if __name__=='__main__':
    retrieval_report()
    if (HERE/'spectral_retrieval_top25.parquet').exists():
        spectral_report()
    for arm in ('h1','spectral'):
        if (HERE/f'generation_{arm}.jsonl.gz').exists():
            generation_report(arm)
    if all((HERE/f'generation_{arm}.jsonl.gz').exists() for arm in ('h1','spectral')):
        arm_comparison()
