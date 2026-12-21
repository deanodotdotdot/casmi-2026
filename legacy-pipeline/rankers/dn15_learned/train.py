"""Fit three sparse completion models on private, exclusion-audited COCONUT structures."""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from predict.paths import input_path,file_hash
from rankers.dn15_learned.model import examples,fit
from rankers.dn15_learned.chemistry import parse,canonical,mass
BUILD=ROOT/'build/dn15_learned'
RESULTS=ROOT/'results/dn15/learned'
EXCLUDE=set()


def dump(path,obj):
    if path.exists(): raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def read_ids(path):
    return {line.strip() for line in Path(path).read_text().splitlines() if line.strip() and not line.lstrip().startswith('#')}


def exclusions():
    import pandas as pd
    frozen=set()
    pins={}
    for name in ('exclude_keys.txt','exclude_alias_keys.txt','final_slice_t1.txt','tier1.json','tier2.json'):
        p=ROOT/'benchmark/frozen'/name
        pins[str(p.relative_to(ROOT))]=file_hash(p)
        if name.startswith('exclude_'): frozen.update(read_ids(p))
    finals=read_ids(ROOT/'benchmark/frozen/final_slice_t1.txt')
    tier=json.loads((ROOT/'benchmark/frozen/tier1.json').read_text())['molecules']
    # Final IDs are read exclusively to assert their identities are already excluded.
    finalkeys={tier[mid]['molecule_key'] for mid in finals}
    assert finalkeys<=frozen
    libpath=input_path('build/clean/combined.parquet')
    lib=pd.read_parquet(libpath,columns=['molecule_key','inchikey14'])
    library=set(lib.molecule_key)|set(lib.inchikey14)
    return frozen|library,{'pins':pins,'frozen_keys':len(frozen),'library_keys':len(library),
                           'final_ids_excluded':len(finals),'final_keys_excluded':len(finalkeys),
                           'library_key_sha256':hashlib.sha256('\n'.join(sorted(library)).encode()).hexdigest(),
                           'library_source_sha256':file_hash(libpath)}


def init(exclude):
    global EXCLUDE
    EXCLUDE=set(exclude)
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')


def extract(task):
    from benchmark.scorer import key_and_composition
    path,rows=task
    path=Path(path)
    if path.exists(): return {'part':path.name,'reused':True}
    out=[]
    counts={}
    def reject(reason): counts[reason]=counts.get(reason,0)+1
    for smiles,own,identifier in rows:
        m=parse(smiles)
        if m is None or not (6<=m.GetNumHeavyAtoms()<=80 and 100<=mass(m)<=1200):
            reject('chemistry')
            continue
        s=canonical(m)
        key,comp=key_and_composition(s)
        if not key:
            reject('metric_invalid');continue
        if key in EXCLUDE or own in EXCLUDE:
            reject('excluded_metric_or_own');continue
        ex=examples(s)
        out.append({'key':key,'own':own,'id':identifier,'smiles':s,'examples':ex})
    with gzip.open(path.with_suffix('.tmp'),'wt') as f: json.dump({'records':out,'rejected':counts},f)
    path.with_suffix('.tmp').replace(path)
    return {'part':path.name,'source':len(rows),'kept':len(out),'rejected':counts}


def main():
    import pandas as pd
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--fallback',action='store_true',help='Only after preregistered runtime/provenance failure; 25k fixed-prefix corpus.')
    args=ap.parse_args()
    label='fallback25000' if args.fallback else 'primary100000'
    cap=25000 if args.fallback else 100000
    dest=BUILD/'training'/label
    result=RESULTS/f'training_{label}.json'
    if result.exists(): raise FileExistsError(result)
    t0=time.time()
    exclude,audit=exclusions()
    source=input_path('data/coconut/coconut_csv-10-2026.csv')
    digest=file_hash(source)
    assert digest=='ad4b174454c16dded7cbb40e96dd045b8d4203bc9e96473bb6d0c1c87ea4b46a'
    raw=pd.read_csv(source,usecols=['identifier','canonical_smiles','standard_inchi_key','exact_molecular_weight','heavy_atom_count'])
    raw['own']=raw.standard_inchi_key.str[:14]
    keep=raw.own.notna() & ~raw.own.isin(exclude) & raw.exact_molecular_weight.between(100,1200) & raw.heavy_atom_count.between(6,80)
    raw=raw.loc[keep].copy()
    raw['hash']=raw.own.map(lambda k:hashlib.sha256(('20261107:'+str(k)).encode()).hexdigest())
    selected=raw.sort_values(['hash','canonical_smiles']).drop_duplicates('own').head(cap)
    rows=list(zip(selected.canonical_smiles,selected.own,selected.identifier))
    dest.mkdir(parents=True,exist_ok=True)
    pin={'source':str(source),'source_sha256':digest,'decision_sha256':file_hash(RESULTS/'DECISIONS.md'),
         'cap':cap,'selected_rows':len(rows),'selected_key_sha256':hashlib.sha256('\n'.join(selected.own).encode()).hexdigest(),
         'code':{name:file_hash(Path(__file__).parent/name) for name in ('train.py','model.py','chemistry.py')},'exclusion_audit':audit}
    pinpath=dest/'pin.json'
    if pinpath.exists(): assert json.loads(pinpath.read_text())==pin,'training producer/input changed'
    else: dump(pinpath,pin)
    tasks=[(str(dest/f'part-{i//250:05d}.json.gz'),rows[i:i+250]) for i in range(0,len(rows),250)]
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0)),mp_context=get_context('spawn'),initializer=init,initargs=(exclude,)) as pool:
        for i,r in enumerate(pool.map(extract,tasks,chunksize=1)):
            if (i+1)%10==0 or i+1==len(tasks):print(f'Extracted {i+1}/{len(tasks)} parts; {time.time()-t0:.1f}s',flush=True)
    keys=[]
    seen=set()
    rejected={}
    duplicate=0
    def iterator():
        nonlocal duplicate
        for path,_ in tasks:
            with gzip.open(path,'rt') as f: doc=json.load(f)
            for reason,n in doc['rejected'].items():rejected[reason]=rejected.get(reason,0)+n
            for row in doc['records']:
                if row['key'] in seen:
                    duplicate+=1;continue
                assert row['key'] not in exclude and row['own'] not in exclude
                seen.add(row['key'])
                keys.append({k:row[k] for k in ('key','own','id')})
                yield row['examples']
    model=fit(iterator())
    assert model['stats']['matched_cores']>0 and model['grammar'] and model['ctx2'],'empty fitted mechanism'
    modelpath=dest/'model.json.gz'
    if modelpath.exists():raise FileExistsError(modelpath)
    with gzip.open(modelpath,'wt') as f:json.dump(model,f,sort_keys=True)
    pd.DataFrame(keys).to_parquet(dest/'keys.parquet',index=False)
    result_doc={**pin,'label':label,'training_stats':model['stats'],'kept_unique':len(keys),'metric_duplicates_removed':duplicate,
                'rejected':rejected,'overlap_after_metric_and_plain_exclusion':0,
                'model_path':str(modelpath),'model_sha256':file_hash(modelpath),'keys_sha256':file_hash(dest/'keys.parquet'),
                'seconds':time.time()-t0,'affinity':sorted(os.sched_getaffinity(0)),
                'external_weights':False,'gpu_used':False,'training_source':'structure-only COCONUT October 2026, CC0; every measured-library identity excluded',
                'radius_safety':'No measured-library donors in learned corpus. Query parent masks are evaluator-owned. No whole corpus structures are retrieved at generation time.'}
    dump(result,result_doc)
    print(json.dumps(result_doc,indent=2),flush=True)
if __name__=='__main__':main()
