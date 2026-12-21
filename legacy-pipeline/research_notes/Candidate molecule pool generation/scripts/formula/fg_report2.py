import sys, os, json, re, glob
sys.path.insert(0, '/home/dean/mass-spec')
sys.path.insert(0, '/tmp/claude-1001/-home-dean-mass-spec/2677d3d2-19ce-4ce3-868b-86cf541dc592/scratchpad/fg_compute')
import numpy as np
from multiprocessing import Pool
sys.argv = [sys.argv[0], "x", "none"]
import fg_analyze as F
OUT = '/tmp/claude-1001/-home-dean-mass-spec/2677d3d2-19ce-4ce3-868b-86cf541dc592/scratchpad/fg_compute'
_d = None
def load():
    global _d
    if _d is None:
        d = np.load(OUT+'/derived.npz')
        _d = {k: np.sort(d[k]) for k in ['P','C','PC']}
    return _d
def member(ids, s):
    idx = np.searchsorted(s, ids); idx[idx>=len(s)] = 0
    return s[idx] == ids
def occ_one(fn):
    S = load()
    raw = np.fromfile(fn, dtype=np.int64)
    M = np.frombuffer(raw[:1].tobytes(), dtype=np.float64)[0]
    ids = raw[1:]
    k = int(F.bandof(np.array([M]))[0])
    if len(ids)==0:
        return dict(M=float(M), band=k, n=0, n_P=0, n_C=0, n_PC=0, nchnops=0, nchnops_P=0)
    u = F.unpack(ids)
    hal = (u['F']+u['Cl']+u['Br']+u['I'])==0
    inP = member(ids, S['P']); inC = member(ids, S['C']); inPC = inP|inC
    return dict(M=float(M), band=k, n=int(len(ids)), n_P=int(inP.sum()), n_C=int(inC.sum()), n_PC=int(inPC.sum()), nchnops=int(hal.sum()), nchnops_P=int((inP&hal).sum()))
if __name__ == '__main__':
    files = sorted(glob.glob(OUT+'/dump_*.bin'))
    with Pool(24) as p:
        rows = p.map(occ_one, files, chunksize=4)
    import pandas as pd
    occ = pd.DataFrame(rows)
    # include all 400 queries: queries with no dump file have zero plausible formulas
    occ.to_csv(OUT+'/occupancy_rows.csv', index=False)
    summ = {}
    for k,g in occ.groupby('band'):
        lo,hi = F.BANDS[k]
        summ[f'{lo}-{hi:.0f}'] = {c: float(g[c].median()) for c in ['n','n_P','n_C','n_PC','nchnops','nchnops_P']}
        summ[f'{lo}-{hi:.0f}']['median_share_P'] = float((g['n_P']/g['n'].where(g['n']>0)).median())
        summ[f'{lo}-{hi:.0f}']['median_share_P_chnops'] = float((g['nchnops_P']/g['nchnops'].where(g['nchnops']>0)).median())
        summ[f'{lo}-{hi:.0f}']['queries'] = int(len(g))
    json.dump(summ, open(OUT+'/occupancy_v2.json','w'), indent=1)
    print('OCC', json.dumps(summ), flush=True)
    S = load(); d = np.load(OUT+'/derived.npz')
    def retention(a):
        m = F.fmass(a); keep = (m>=157)&(m<=1159.0001); a = a[keep]; m = m[keep]
        st = F.stages(a, m); b = F.bandof(m); rows={}
        for k,(lo,hi) in enumerate(F.BANDS):
            sel = b==k; n = int(sel.sum())
            rows[f'{lo}-{hi:.0f}'] = {'n':n, **{s: (float(st[s][sel].mean()) if n else None) for s in st}}
        rows['all'] = {'n': int(len(a)), **{s: float(st[s].mean()) for s in st}}
        return rows
    ret = {'COCONUT_formulas': retention(d['C']), 'PubChem_formulas': retention(d['P'])}
    # molecule-weighted retention on COCONUT rows
    dd = np.load(OUT+'/sets.npz'); cr = dd['corows']
    ret['COCONUT_rows'] = retention(cr)
    json.dump(ret, open(OUT+'/retention_v2.json','w'), indent=1)
    print('RET', json.dumps({k: ret[k]['all'] for k in ret}), flush=True)
    # coconut limits (molecule weighted)
    u = F.unpack(cr); mm = F.fmass(cr); b = F.bandof(mm); keep=(mm>=157)&(mm<=1159.0001)
    pct = {}
    for k,(lo,hi) in enumerate(F.BANDS):
        sel = (b==k)&keep
        rowd = {'n': int(sel.sum())}
        for e in F.ORDER:
            v = u[e][sel]
            rowd[e] = {'p99':float(np.percentile(v,99)),'p99.9':float(np.percentile(v,99.9)),'max':int(v.max())}
        cc = u['C'][sel].astype(float); cc[cc==0]=np.nan
        for name,arr in [('H/C',u['H'][sel]/cc),('N/C',u['N'][sel]/cc),('O/C',u['O'][sel]/cc),('S/C',u['S'][sel]/cc),('P/C',u['P'][sel]/cc),('Cl/C',u['Cl'][sel]/cc),('Br/C',u['Br'][sel]/cc)]:
            a2 = arr[np.isfinite(arr)]
            rowd[name] = {'p0.1':float(np.percentile(a2,0.1)),'p50':float(np.percentile(a2,50)),'p99.9':float(np.percentile(a2,99.9)),'max':float(a2.max())}
        rdbe = u['C'][sel]-(u['H'][sel]+u['F'][sel]+u['Cl'][sel]+u['Br'][sel]+u['I'][sel])/2.0+(u['N'][sel]+u['P'][sel])/2.0+1.0
        rowd['RDBE']={'p0.1':float(np.percentile(rdbe,0.1)),'p50':float(np.percentile(rdbe,50)),'p99.9':float(np.percentile(rdbe,99.9)),'neg_frac':float((rdbe<0).mean()),'nonint_frac':float((rdbe%1!=0).mean())}
        ccr = u['C'][sel].astype(float); mr = mm[sel]
        rowd['RDBE/m^(2/3)'] = {'p0.1': float(np.percentile(rdbe/mr**(2/3),0.1)), 'p50': float(np.percentile(rdbe/mr**(2/3),50)), 'p99.9': float(np.percentile(rdbe/mr**(2/3),99.9))}
        pct[f'{lo}-{hi:.0f}'] = rowd
    json.dump(pct, open(OUT+'/coconut_limits_v2.json','w'), indent=1)
    print('LIMITS done', flush=True)
    # cohort novelty
    from predict.formula import composition
    co = json.load(open('/home/dean/mass-spec/results/evaluation/class3-absent/exp1/cohort.json'))
    cols = co['columns']; idx = {c:i for i,c in enumerate(cols)}
    final = set(l.strip() for l in open('/home/dean/mass-spec/benchmark/frozen/final_slice_t1.txt') if l.strip())
    mH = F.mass['H']; keys=[]; ids=[]; tier1=[]; excl_final=0; n_dev=0; bad=0
    for r in co['rows']:
        if r[idx['split']] != 'dev': continue
        n_dev += 1
        key = r[idx['molecule_key']]
        if key in final: excl_final += 1; continue
        comp = composition(r[idx['smiles']]); em = r[idx['exact_mass']]
        if comp is None or em is None: bad += 1; continue
        pk=0; hm=0.0; good=True
        for el,n in re.findall(r'([A-Z][a-z]?)(\d+)', comp):
            if el not in F.mass or el=='H': 
                if el=='H': continue
                good=False; break
            pos = F.ORDER.index(el); pk |= int(n) << int(F.SH[pos]); hm += F.mass[el]*int(n)
        if not good: bad += 1; continue
        h = int(round((em-hm)/mH))
        if h<0 or abs(em-hm-h*mH)>0.003: bad += 1; continue
        keys.append(key); ids.append(pk|(h<<int(F.SH[1]))); tier1.append(bool(r[idx['in_tier1']]))
    ids = np.array(ids, dtype=np.int64); tier1 = np.array(tier1)
    m = F.fmass(ids); st = F.stages(ids, m); b = F.bandof(m)
    inP = member(ids, S['P']); inC = member(ids, S['C']); inPC = inP|inC
    rep = {'dev_rows': n_dev, 'final_slice_excluded': excl_final, 'unparsed_or_other_elements': bad, 'n': int(len(ids)),
           'in_PubChem': float(inP.mean()), 'in_COCONUT': float(inC.mean()), 'in_PubChem_or_COCONUT': float(inPC.mean()),
           'retention_all_stages': {s: float(st[s].mean()) for s in st},
           'by_band': {f'{lo}-{hi:.0f}': {'n': int((b==k).sum()), 'in_P': (float(inP[b==k].mean()) if (b==k).any() else None), 'in_PC': (float(inPC[b==k].mean()) if (b==k).any() else None), 's6_pass': (float(st['s6'][b==k].mean()) if (b==k).any() else None)} for k,(lo,hi) in enumerate(F.BANDS)},
           'in_tier1': {'n': int(tier1.sum()), 'in_P': float(inP[tier1].mean()), 'in_PC': float(inPC[tier1].mean())},
           'distinct_formulas': int(len(np.unique(ids))), 'distinct_formulas_in_P': float(member(np.unique(ids), S['P']).mean())}
    json.dump(rep, open(OUT+'/cohort_novelty_v2.json','w'), indent=1)
    print('COHORT', json.dumps(rep), flush=True)
