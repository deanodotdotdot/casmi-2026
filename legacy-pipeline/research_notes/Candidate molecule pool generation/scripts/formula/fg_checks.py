import sys, json, re
sys.path.insert(0, '/home/dean/mass-spec'); sys.path.insert(0, '/tmp/claude-1001/-home-dean-mass-spec/2677d3d2-19ce-4ce3-868b-86cf541dc592/scratchpad/fg_compute')
sys.argv = [sys.argv[0], 'x', 'none']
import numpy as np, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
import fg_analyze as F
OUT='/tmp/claude-1001/-home-dean-mass-spec/2677d3d2-19ce-4ce3-868b-86cf541dc592/scratchpad/fg_compute'
# 1) leak check: do cohort keys appear in the pool with a CID?
co = json.load(open('/home/dean/mass-spec/results/evaluation/class3-absent/exp1/cohort.json'))
idx = {c:i for i,c in enumerate(co['columns'])}
dev_keys = [r[idx['molecule_key']] for r in co['rows'] if r[idx['split']]=='dev']
keyset = pa.array(dev_keys)
pf = pq.ParquetFile('/home/dean/mass-spec/build/pool/pool.parquet')
hits = []
for rg in range(pf.metadata.num_row_groups):
    t = pf.read_row_group(rg, columns=['molecule_key','cid','tier','in_library','in_coconut'])
    m = pc.is_in(t['molecule_key'], value_set=keyset)
    sub = t.filter(m)
    if sub.num_rows:
        hits.append(sub.to_pandas())
import pandas as pd
h = pd.concat(hits) if hits else pd.DataFrame()
print('dev cohort keys', len(dev_keys), 'found in pool', len(h), 'with non-null cid', int(h['cid'].notna().sum()) if len(h) else 0, 'in_coconut', int(h['in_coconut'].sum()) if len(h) else 0)
print(h['tier'].value_counts().to_dict() if len(h) else {})
# 2) S2 failure anatomy on COCONUT distinct formulas and rows
d = np.load(OUT+'/sets.npz')
for name, arr in [('COCONUT distinct', d['C']), ('COCONUT rows', d['corows']), ('PubChem distinct', d['P'])]:
    m = F.fmass(arr); keep = (m>=157)&(m<=1159.0001); a = arr[keep]; mm = m[keep]
    u = F.unpack(a)
    V = 4*u['C'] + u['H'] + 3*u['N'] + 2*u['O'] + 5*u['P'] + 6*u['S'] + u['F'] + u['Cl'] + u['Br'] + u['I']
    odd = (V & 1)==1
    natoms = sum(u[e] for e in F.ORDER)
    s3fail = V < 2*(natoms-1)
    rdbe = u['C'] - (u['H']+u['F']+u['Cl']+u['Br']+u['I'])/2.0 + (u['N']+u['P'])/2.0 + 1.0
    st = F.stages(a, mm)
    even = ~odd
    print(name, 'n', len(a), 'odd-parity share', round(float(odd.mean()),4), 'senior(iii) fail share', round(float(s3fail.mean()),4),
          'RDBE<0 share', round(float((rdbe<0).mean()),4), '| among even-parity: pass S6', round(float(st['s6'][even].mean()),4), 'pass S2', round(float(st['s2'][even].mean()),4))
    # by band, even parity only
    b = F.bandof(mm)
    print('   S6 pass among even-parity by band:', [round(float(st['s6'][even&(b==k)].mean()),4) for k in range(8)])
    print('   S4/S5 (ratios+HNOPS) loss among even-parity S2-pass by band:', [round(float(1-st['s5'][even&st['s2']&(b==k)].mean()),4) for k in range(8)])
