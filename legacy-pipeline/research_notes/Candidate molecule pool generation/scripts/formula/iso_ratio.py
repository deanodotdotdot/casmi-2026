import re, json
import numpy as np, pyarrow.parquet as pq
pf = pq.ParquetFile('/home/dean/mass-spec/data/competition/train.parquet')
ng = pf.metadata.num_row_groups
rows = []
delta = 1.00335; tol = 0.01
for rg in range(ng):
    t = pf.read_row_group(rg, columns=['ingest_lib','instrument_type','precursor_mz','ms2_mzs','ms2_normalized_intensities','adduct','molecular_formula','collision_energy_ev'])
    libs = t['ingest_lib'].to_numpy(zero_copy_only=False)
    inst = t['instrument_type'].to_numpy(zero_copy_only=False)
    pm = t['precursor_mz'].to_numpy(zero_copy_only=False)
    fm = t['molecular_formula'].to_pylist()
    ad = t['adduct'].to_pylist()
    mask = np.array([str(a).startswith(('enveda-180','enveda-np')) and str(b).lower().startswith('tims') for a,b in zip(libs, inst)])
    idx = np.nonzero(mask)[0]
    if len(idx)==0: continue
    mzs = t['ms2_mzs'].to_pylist(); ints = t['ms2_normalized_intensities'].to_pylist()
    for i in idx:
        if len(rows) >= 300000: break
        mz = np.asarray(mzs[i], float); it = np.asarray(ints[i], float); p = pm[i]
        if len(mz)==0 or fm[i] is None: continue
        d0 = np.abs(mz-p); j0 = int(np.argmin(d0))
        if d0[j0] > tol or it[j0] <= 0: continue
        d1 = np.abs(mz-(p+delta)); j1 = int(np.argmin(d1))
        if d1[j1] > tol: continue
        cm = re.search(r'C(\d+)', fm[i]); 
        if not cm: continue
        c = int(cm.group(1))
        nm = re.search(r'N(\d*)', fm[i]); n = int(nm.group(1) or 1) if nm else 0
        sm = re.search(r'S(\d*)(?![a-z])', fm[i]); s = int(sm.group(1) or 1) if sm else 0
        rows.append((str(libs[i]), c, n, s, it[j1]/it[j0], float(p), str(ad[i])))
    if len(rows) >= 300000: break
libs = np.array([r[0] for r in rows]); C = np.array([r[1] for r in rows]); N=np.array([r[2] for r in rows]); S=np.array([r[3] for r in rows]); R = np.array([r[4] for r in rows]); P = np.array([r[5] for r in rows])
print('n with both peaks', len(rows))
exp = 0.01082*C + 0.00366*N + 0.0079*S  # 13C/12C 1.08%, 15N 0.37%, 33S 0.79%
ok = (R>0)&(R<2)
from scipy.stats import spearmanr
for name, sel in [('all', ok), ('[M+H]+-like by mass parity skipped', ok)]:
    pass
res = {}
for lib in np.unique(libs):
    sel = ok & (libs==lib)
    rho = spearmanr(C[sel], R[sel]).correlation
    frac = R[sel]/exp[sel]
    # per-carbon-bin medians
    bins = [(8,14),(14,18),(18,22),(22,26),(26,30),(30,40),(40,80)]
    tb = {}
    for lo,hi in bins:
        b = sel & (C>=lo)&(C<hi)
        if b.sum()>=20:
            tb[f'C{lo}-{hi-1}'] = {'n': int(b.sum()), 'median_R': float(np.median(R[b])), 'p10': float(np.percentile(R[b],10)), 'p90': float(np.percentile(R[b],90)), 'median_R/exp': float(np.median(R[b]/exp[b]))}
    res[lib] = {'n': int(sel.sum()), 'spearman_C_vs_ratio': float(rho), 'median_ratio/expected_natural_abundance': float(np.median(frac)), 'p10_p90_ratio/exp': [float(np.percentile(frac,10)), float(np.percentile(frac,90))], 'bins': tb}
print(json.dumps(res, indent=1))
