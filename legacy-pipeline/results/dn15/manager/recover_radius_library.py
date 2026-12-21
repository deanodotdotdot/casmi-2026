"""Rebuild deleted radius-library caches privately and require original hashes."""
import hashlib,json,os,sys,time
from datetime import datetime,timezone
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
ROOT=Path(__file__).resolve().parents[3]
SOURCE=ROOT/'build/dn15_recovery/replay_source'
DEST=ROOT/'build/dn15_recovery/round10/build/radius'
sys.path.insert(0,str(SOURCE))
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def scaffolds(rows):
    from benchmark.class3_radius.structures import _scaffolds
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    return _scaffolds(rows)


def main():
    from predict.paths import input_path
    from benchmark.class3_radius.core import fingerprint
    started=time.monotonic()
    keys=pq.read_table(input_path('build/clean/combined.parquet'),columns=['molecule_key','normalized_smiles']).to_pandas().drop_duplicates('molecule_key')
    pa=pd.read_parquet(input_path('build/ranker/pool_A.parquet'),columns=['molecule_key','smiles'])
    smi=dict(zip(pa.molecule_key,pa.smiles))
    keys['smiles']=[smi.get(k) or s for k,s in zip(keys.molecule_key,keys.normalized_smiles)]
    keys=keys.sort_values('molecule_key').reset_index(drop=True)
    st=pq.read_table(input_path('build/rankers/analogue/kaggle_dataset/analogue_structures.parquet'))
    row={k:i for i,k in enumerate(st.column('molecule_key').to_pylist())}
    fpc=st.column('fp').combine_chunks();sfp=np.frombuffer(fpc.buffers()[1],np.uint8,len(fpc)*256,fpc.offset*256).reshape(len(fpc),256)
    fps=np.zeros((len(keys),256),np.uint8);computed=0
    for i,(k,s) in enumerate(zip(keys.molecule_key,keys.smiles)):
        if k in row:fps[i]=sfp[row[k]]
        else:
            f=fingerprint(s);computed+=1
            if f is not None:fps[i]=f
    values=list(keys.smiles);chunks=[values[i:i+2000] for i in range(0,len(values),2000)];sc=[]
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0)),mp_context=get_context('spawn')) as pool:
        for i,part in enumerate(pool.map(scaffolds,chunks),1):
            sc.extend(part)
            if i%10==0:print('Radius scaffold replay',i,len(chunks),flush=True)
    keys['scaffold']=sc
    parquet=DEST/'library.parquet';npy=DEST/'library_fp.npy'
    assert not parquet.exists() and not npy.exists()
    keys[['molecule_key','smiles','scaffold']].to_parquet(parquet,index=False);np.save(npy,fps)
    expected={'library.parquet':'812135629c711cf2c68f7a73471f4b56b6af8c0d9e97439cae44d0641326ee02','library_fp.npy':'02e2af46832b145a01a7f7ae410c644d140f68c27f05ed42fe07feae844cf403'}
    results={n:{'original':h,'actual':digest(DEST/n),'match':digest(DEST/n)==h} for n,h in expected.items()}
    doc={'utc':datetime.now(timezone.utc).isoformat(),'files':results,'library_molecules':len(keys),'fp_computed':computed,'seconds':time.monotonic()-started,'affinity':sorted(os.sched_getaffinity(0)),'method':'historical deterministic structure-cache algorithm on unchanged existing inputs; no new data or metric read'}
    with (ROOT/'results/dn15/manager/radius_library_recovery.json').open('x') as f:json.dump(doc,f,indent=2);f.write('\n')
    print(json.dumps(doc),flush=True)
    assert all(x['match'] for x in results.values()),'Original cache hash mismatch; never rebless'
if __name__=='__main__':main()
