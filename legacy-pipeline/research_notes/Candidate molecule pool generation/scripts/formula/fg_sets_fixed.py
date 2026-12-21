# Scan build/pool/pool.parquet (read-only) and build distinct-formula sets per pool subset.
# Run: .venv/bin/python -I fg_sets.py OUTDIR [max_row_groups]
import sys, re, json, time, random
sys.path.insert(0, '/home/dean/mass-spec')
import numpy as np
import pyarrow.parquet as pq
import pyarrow.compute as pcm
from multiprocessing import Pool
from predict.formula import composition

PATH = '/home/dean/mass-spec/build/pool/pool.parquet'
M = {'C':12.0,'H':1.00782503207,'N':14.0030740048,'O':15.99491461956,'P':30.97376163,'S':31.972071,
     'F':18.99840322,'Cl':34.96885268,'Br':78.9183371,'I':126.904473}
BITS = [('C',8),('H',9),('N',7),('O',7),('P',5),('S',5),('F',6),('Cl',5),('Br',4),('I',4)]
SHIFT = {}; s=0
for e,b in BITS: SHIFT[e]=s; s+=b
MAXV = {e:(1<<b)-1 for e,b in BITS}
_token = re.compile(r'([A-Z][a-z]?)(\d+)')
_cache = {}

def parse_comp(comp):
    v = _cache.get(comp)
    if v is not None: return v
    pk = 0; hm = 0.0; ok = True
    for el, n in _token.findall(comp):
        n = int(n)
        if el == 'H': continue
        if el not in M or el == 'H' or n > MAXV[el]:
            ok = False; break
        pk |= n << SHIFT[el]
        hm += M[el]*n
    v = (pk, hm) if ok else None
    if v is None: v = (-1, 0.0)
    _cache[comp] = v
    return v

def work(i):
    pf = pq.ParquetFile(PATH)
    t = pf.read_row_group(i, columns=['smiles','exact_mass','tier','cid','in_coconut'])
    smiles = t['smiles'].to_pylist()
    mass = t['exact_mass'].to_numpy(zero_copy_only=False)
    tier = t['tier'].to_pylist()
    cidv = pcm.fill_null(t['cid'], -1).to_numpy(zero_copy_only=False)  # -1 marks library-only rows
    coco = t['in_coconut'].to_numpy(zero_copy_only=False)
    A=[];B=[];C=[];P=[]
    other=0; bad=0; rows=0
    mH = M['H']
    cocomass=[]; corows=[]
    for k in range(len(smiles)):
        rows+=1
        comp = composition(smiles[k])
        if comp is None:
            bad+=1; continue
        v = parse_comp(comp)
        if v[0] < 0:
            other+=1; continue
        pk, hm = v
        h = int(round((mass[k]-hm)/mH))
        if h < 0 or h > MAXV['H'] or abs(mass[k]-hm-h*mH) > 0.003:
            bad+=1; continue
        key = pk | (h << SHIFT['H'])
        tr = tier[k]
        if tr == 'A': A.append(key)
        else: B.append(key)
        if bool(coco[k]) and not coco[k] is None: 
            C.append(key); cocomass.append(float(mass[k])); corows.append(key)
        if cidv[k] > 0: P.append(key)
    f = lambda L: np.unique(np.array(L, dtype=np.int64)) if L else np.empty(0, dtype=np.int64)
    return (f(A), f(B), f(C), f(P), np.array(cocomass, dtype=np.float64), np.array(corows, dtype=np.int64), rows, other, bad)

if __name__ == '__main__':
    out = sys.argv[1]
    t0 = time.time()
    pf = pq.ParquetFile(PATH)
    ng = pf.metadata.num_row_groups
    print('row groups', ng, 'rows', pf.metadata.num_rows, flush=True)
    n = ng if len(sys.argv) < 3 else min(ng, int(sys.argv[2]))
    procs = 24
    AA=[];BB=[];CC=[];PP=[];cm=[];crs=[]
    rows=other=bad=0
    with Pool(procs) as p:
        for j,res in enumerate(p.imap_unordered(work, range(n), chunksize=1)):
            A,B,C,PPi,cmi,cr,r,o,b = res
            AA.append(A);BB.append(B);CC.append(C);PP.append(PPi);cm.append(cmi);crs.append(cr);rows+=r;other+=o;bad+=b
            if j % 10 == 0: print(j, 'groups done', time.time()-t0, flush=True)
    uni = lambda L: np.unique(np.concatenate(L)) if L else np.empty(0, dtype=np.int64)
    Au, Bu, Cu, Pu = uni(AA), uni(BB), uni(CC), uni(PP)
    cm = np.concatenate(cm); crs = np.concatenate(crs)
    np.savez(out + '/sets.npz', A=Au, B=Bu, C=Cu, P=Pu, cocomass=cm, corows=crs)
    meta = dict(rows=rows, other=other, bad=bad, A=len(Au), B=len(Bu), C=len(Cu), P=len(Pu),
                n_cocomass=len(cm), groups=n, seconds=time.time()-t0)
    print(json.dumps(meta), flush=True)
    json.dump(meta, open(out + '/sets_meta.json','w'))
