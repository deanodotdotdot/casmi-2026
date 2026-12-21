# Analysis of the formula sets; run with the repo .venv python -I.
import sys, os, json, re, subprocess, glob
sys.path.insert(0, '/home/dean/mass-spec')
import numpy as np
from predict.formula import composition
OUT = sys.argv[1]; MODE = sys.argv[2]
SEED = 20261108
PPB = int(os.environ.get('QPB', '50'))
mass = {'C':12.0,'H':1.00782503207,'N':14.0030740048,'O':15.99491461956,'P':30.97376163,'S':31.972071,
        'F':18.99840322,'Cl':34.96885268,'Br':78.9183371,'I':126.904473}
ORDER = ['C','H','N','O','P','S','F','Cl','Br','I']
BITS = [8,9,7,7,5,5,6,5,4,4]
SH = np.cumsum([0]+BITS[:-1])
def unpack(a):
    d = {}
    for i,e in enumerate(ORDER):
        d[e] = (a >> SH[i]) & ((1<<BITS[i])-1)
    return d
def fmass(a):
    u = unpack(a)
    return sum(u[e].astype(np.float64)*mass[e] for e in ORDER)
BANDS = [(157,250),(250,350),(350,450),(450,550),(550,700),(700,850),(850,1000),(1000,1159.0001)]
def bandof(m):
    return np.digitize(m, [b[1] for b in BANDS[:-1]])
def caps(m):
    # Kind & Fiehn Table 1 (higher of DNP/Wiley); iodine not in table, cap 8
    small = {'C':39,'H':72,'N':20,'O':20,'P':9,'S':10,'F':16,'Cl':10,'Br':5,'I':8}
    mid =   {'C':78,'H':126,'N':25,'O':27,'P':9,'S':14,'F':34,'Cl':12,'Br':8,'I':8}
    big =   {'C':156,'H':236,'N':32,'O':63,'P':9,'S':14,'F':48,'Cl':12,'Br':10,'I':8}
    return {e: np.where(m<500, small[e], np.where(m<1000, mid[e], big[e])) for e in ORDER}
def stages(a, m):
    u = unpack(a); c = caps(m)
    s1 = np.ones_like(m, bool)
    for e in ORDER: s1 &= u[e] <= c[e]
    V = 4*u['C'] + u['H'] + 3*u['N'] + 2*u['O'] + 5*u['P'] + 6*u['S'] + u['F'] + u['Cl'] + u['Br'] + u['I']
    natoms = sum(u[e] for e in ORDER)
    maxv = np.zeros_like(V)
    for e,v in [('H',1),('F',1),('Cl',1),('Br',1),('I',1),('O',2),('N',3),('C',4),('P',5),('S',6)]:
        maxv = np.where(u[e]>0, np.maximum(maxv, v), maxv)
    s2 = s1 & ((V & 1)==0) & (V >= 2*maxv) & (V >= 2*(natoms-1))
    cc = u['C'].astype(float); cc[cc==0] = np.nan
    with np.errstate(invalid='ignore'):
        hc = u['H']/cc
        s3 = s2 & (hc>=0.2) & (hc<=3.1)
        het = (u['N']/cc<=1.3)&(u['O']/cc<=1.2)&(u['P']/cc<=0.3)&(u['S']/cc<=0.8)&(u['F']/cc<=1.5)&(u['Cl']/cc<=0.8)&(u['Br']/cc<=0.8)
    s4 = s3 & het
    N,O,P,S = u['N'],u['O'],u['P'],u['S']
    ok = np.ones_like(N, bool)
    ok &= ~((N>1)&(O>1)&(P>1)&(S>1)&~((N<10)&(O<20)&(P<4)&(S<3)))
    ok &= ~((N>3)&(O>3)&(P>3)&~((N<11)&(O<22)&(P<6)))
    ok &= ~((O>1)&(P>1)&(S>1)&~((O<14)&(P<3)&(S<3)))
    ok &= ~((P>1)&(S>1)&(N>1)&~((P<3)&(S<3)&(N<4)))
    ok &= ~((N>6)&(O>6)&(S>6)&~((N<19)&(O<14)&(S<8)))
    s5 = s4 & ok
    rdbe = u['C'] - (u['H']+u['F']+u['Cl']+u['Br']+u['I'])/2.0 + (u['N']+u['P'])/2.0 + 1.0
    s6 = s5 & (rdbe>=0)
    return dict(zip(['r1','s2','s3','s4','s5','s6'],[s1,s2,s3,s4,s5,s6]))

def main_prep():
    d = np.load(OUT+'/sets.npz')
    A,B,C,P,cm,cr = d['A'],d['B'],d['C'],d['P'],d['cocomass'],d['corows']
    meta = json.load(open(OUT+'/sets_meta.json'))
    print('sets', {k:len(v) for k,v in [('A',A),('B',B),('C',C),('P',P)]}, meta, flush=True)
    AB = np.unique(np.concatenate([A,B]))
    PC = np.unique(np.concatenate([P,C]))
    # sample masses from COCONUT rows
    rng = np.random.default_rng(SEED)
    b = bandof(cm)
    Q = []
    for k,(lo,hi) in enumerate(BANDS):
        idx = np.where((cm>=lo)&(cm<hi))[0]
        pick = rng.choice(idx, size=min(PPB,len(idx)), replace=False)
        Q += [(float(cm[i]), k) for i in pick]
    with open(OUT+'/queries.txt','w') as f:
        for m,k in Q: f.write(f'{m:.6f} {k}\n')
    np.savez(OUT+'/derived.npz', AB=AB, PC=PC, P=P, C=C, A=A)
    # DB windows
    sets = {'C':C,'P':P,'PC':PC,'AB':AB,'A':A}
    res = {}
    for name,s in sets.items():
        fm = np.sort(fmass(s))
        table = []
        for m,k in Q:
            row = [m,k]
            for ppm in (5,3,2,1):
                t = m*ppm*1e-6
                row.append(int(np.searchsorted(fm, m+t, 'right') - np.searchsorted(fm, m-t, 'left')))
            table.append(row)
        res[name] = table
    json.dump(res, open(OUT+'/db_windows.json','w'))
    print('prepared', len(Q), 'queries', flush=True)

def main_report():
    d = np.load(OUT+'/derived.npz'); PC = np.sort(d['PC']); P=np.sort(d['P']); C=np.sort(d['C']); AB=np.sort(d['AB'])
    meta = json.load(open(OUT+'/sets_meta.json'))
    import pandas as pd
    tab = pd.read_csv(OUT+'/enum_results.tsv', sep='\t')
    tab['band'] = tab['band'].astype(int)
    summary = {}
    # enumeration summary per band
    for k,g in tab.groupby('band'):
        lo,hi = BANDS[k]
        row = {'n': int(len(g)), 'median_mass': float(g.M.median()), 'ms_median': float(g.ms.median()), 'ms_p90': float(g.ms.quantile(.9)), 'ms_max': float(g.ms.max())}
        for col in g.columns:
            if col.startswith('all_') or col.startswith('chnops_'):
                row[col] = float(g[col].median())
        summary[f'{lo}-{hi:.0f}'] = row
    json.dump(summary, open(OUT+'/enum_summary.json','w'), indent=1)
    # occupancy
    occ = []
    for fn in sorted(glob.glob(OUT+'/dump_*.bin')):
        raw = np.fromfile(fn, dtype=np.int64)
        if len(raw)==0: continue
        M = np.frombuffer(raw[:1].tobytes(), dtype=np.float64)[0]
        ids = raw[1:]
        if len(ids)==0: 
            continue
        k = int(bandof(np.array([M]))[0])
        inP = np.isin(ids, P, assume_unique=False); inC = np.isin(ids, C); inPC = inP|inC
        hal = (unpack(ids)['F']+unpack(ids)['Cl']+unpack(ids)['Br']+unpack(ids)['I'])==0
        occ.append(dict(M=float(M), band=k, n=int(len(ids)), n_P=int(inP.sum()), n_C=int(inC.sum()), n_PC=int(inPC.sum()),
                        nchnops=int(hal.sum()), nchnops_P=int((inP&hal).sum())))
    occ = pd.DataFrame(occ)
    occ_s = occ.groupby('band').agg(n=('n','median'), n_P=('n_P','median'), n_C=('n_C','median'), n_PC=('n_PC','median'), nchnops=('nchnops','median'), nchnops_P=('nchnops_P','median')).to_dict('index')
    summary_o = {f'{BANDS[k][0]}-{BANDS[k][1]:.0f}': v for k,v in occ_s.items()}
    json.dump(summary_o, open(OUT+'/occupancy.json','w'), indent=1)
    print('occupancy (median per query, plausible=passing R1,2,4,5,6+RDBE>=0, within 5 ppm):'); print(json.dumps(summary_o, indent=1), flush=True)
    # rule retention on COCONUT and PubChem distinct formulas
    def retention(a, name):
        m = fmass(a)
        keep = (m>=157)&(m<=1159.0001); a = a[keep]; m = m[keep]
        st = stages(a, m); b = bandof(m); rows={}
        for k,(lo,hi) in enumerate(BANDS):
            sel = b==k
            n = int(sel.sum())
            rows[f'{lo}-{hi:.0f}'] = {'n':n, **{s: (float(st[s][sel].mean()) if n else None) for s in st}}
        rows['all'] = {'n': int(len(a)), **{s: float(st[s].mean()) for s in st}}
        return rows
    ret = {'COCONUT_formulas': retention(C,'C'), 'PubChem_formulas': retention(P,'P'), 'PC_formulas': retention(PC,'PC')}
    json.dump(ret, open(OUT+'/retention.json','w'), indent=1)
    print('rule retention on distinct formulas:'); print(json.dumps({k:ret[k]['all'] for k in ret}, indent=1), flush=True)
    # element limits on COCONUT rows (molecule weighted)
    dd = np.load(OUT+'/sets.npz')
    cr = dd['corows']; cm = dd['cocomass']
    u = unpack(cr); mm = fmass(cr)
    keep = (mm>=157)&(mm<=1159.0001)
    bcr = bandof(mm)
    pct = {}
    for k,(lo,hi) in enumerate(BANDS):
        sel = (bcr==k)&keep
        if sel.sum()==0: continue
        rowd = {'n': int(sel.sum())}
        for e in ORDER:
            v = u[e][sel]
            rowd[e] = {'p50':float(np.percentile(v,50)),'p99':float(np.percentile(v,99)),'p99.9':float(np.percentile(v,99.9)),'max':int(v.max())}
        cc = u['C'][sel].astype(float); cc[cc==0]=np.nan
        for name,arr in [('H/C',u['H'][sel]/cc),('N/C',u['N'][sel]/cc),('O/C',u['O'][sel]/cc),('S/C',u['S'][sel]/cc),('P/C',u['P'][sel]/cc)]:
            a2 = arr[np.isfinite(arr)]
            rowd[name] = {'p0.1':float(np.percentile(a2,0.1)),'p1':float(np.percentile(a2,1)),'p50':float(np.percentile(a2,50)),'p99':float(np.percentile(a2,99)),'p99.9':float(np.percentile(a2,99.9)),'max':float(a2.max())}
        rdbe = u['C'][sel]-(u['H'][sel]+u['F'][sel]+u['Cl'][sel]+u['Br'][sel]+u['I'][sel])/2.0+(u['N'][sel]+u['P'][sel])/2.0+1.0
        rowd['RDBE']={'p0.1':float(np.percentile(rdbe,0.1)),'p50':float(np.percentile(rdbe,50)),'p99':float(np.percentile(rdbe,99)),'p99.9':float(np.percentile(rdbe,99.9)),'max':float(rdbe.max()),'neg_frac':float((rdbe<0).mean()),'nonint_frac':float((rdbe%1!=0).mean())}
        pct[f'{lo}-{hi:.0f}'] = rowd
    json.dump(pct, open(OUT+'/coconut_limits.json','w'), indent=1)
    print('coconut limits written', flush=True)
    # counts of sets
    print('distinct formula counts:', {k:int(len(np.load(OUT+'/derived.npz')[k])) for k in ['A','PC','P','C','AB']}, flush=True)
    # class-3 proxy: absent cohort membership
    co = json.load(open('/home/dean/mass-spec/results/evaluation/class3-absent/exp1/cohort.json'))
    cols = co['columns']; rows = co['rows']
    idx = {c:i for i,c in enumerate(cols)}
    final = set(l.strip() for l in open('/home/dean/mass-spec/benchmark/frozen/final_slice_t1.txt') if l.strip())
    mH = mass['H']; res=[]
    for r in rows:
        if r[idx['split']] != 'dev': continue
        key = r[idx['molecule_key']]
        if key in final: continue
        comp = composition(r[idx['smiles']]); em = r[idx['exact_mass']]
        if comp is None or em is None: continue
        toks = re.findall(r'([A-Z][a-z]?)(\d+)', comp); pk = 0; hm = 0.0; good=True
        for el,n in toks:
            if el not in mass: good=False;break
            pos = ORDER.index(el); pk |= int(n) << int(SH[pos]); hm += mass[el]*int(n)
        if not good: res.append((key,None,None,None,em)); continue
        h = int(round((em-hm)/mH))
        if h<0 or abs(em-hm-h*mH)>0.003: res.append((key,None,None,None,em)); continue
        res.append((key, pk|(h<<int(SH[1])), r[idx['in_tier1']], r[idx['stratum']], em))
    ids = np.array([x[1] if x[1] is not None else -1 for x in res], dtype=np.int64)
    valid = ids>=0
    m = fmass(ids[valid]); st = stages(ids[valid], m)
    inP = np.isin(ids[valid], P); inC = np.isin(ids[valid], C); inPC = inP|inC
    rep = {'cohort_dev_rows': len(res), 'valid': int(valid.sum()), 'formula_in_PubChem': float(inP.mean()), 'formula_in_COCONUT': float(inC.mean()), 'formula_in_PubChem_or_COCONUT': float(inPC.mean()),
           'retention': {s: float(st[s].mean()) for s in st}}
    b = bandof(m); intier = np.array([x[2] for x,v in zip(res,valid) if v], bool)
    rep['by_band'] = {f'{lo}-{hi:.0f}': {'n': int((b==k).sum()), 'in_P': float(inP[b==k].mean()) if (b==k).any() else None, 'in_PC': float(inPC[b==k].mean()) if (b==k).any() else None} for k,(lo,hi) in enumerate(BANDS)}
    rep['in_tier1_subset'] = {'n': int(intier.sum()), 'in_P': float(inP[intier].mean()), 'in_PC': float(inPC[intier].mean())}
    json.dump(rep, open(OUT+'/cohort_novelty.json','w'), indent=1)
    print('cohort novelty:', json.dumps(rep, indent=1)[:1500], flush=True)
    print('REPORT DONE', flush=True)

if __name__ == '__main__':
    if MODE == 'prep': main_prep()
    else: main_report()
