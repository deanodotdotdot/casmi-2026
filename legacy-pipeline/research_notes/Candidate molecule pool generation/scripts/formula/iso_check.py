import sys, json
import numpy as np, pyarrow.parquet as pq
pf = pq.ParquetFile('/home/dean/mass-spec/data/competition/train.parquet')
ng = pf.metadata.num_row_groups
print('row groups', ng)
# gather timsTOF spectra from a sample of row groups; pick several spread out groups
rows_needed = 200000
res = {}
for lib_prefix in ['enveda-np-examples','enveda-180']:
    cnt = 0; n_prec = 0; n_m1 = 0; n_m2 = 0; ratios1 = []; ratios2 = []; n_abovePrec=0; n_any=0
    rg_order = list(range(ng))
    for rg in rg_order:
        t = pf.read_row_group(rg, columns=['ingest_lib','instrument_type','precursor_mz','ms2_mzs','ms2_normalized_intensities','adduct'])
        libs = t['ingest_lib'].to_numpy(zero_copy_only=False)
        inst = t['instrument_type'].to_numpy(zero_copy_only=False)
        mask = np.array([ (str(a).startswith(lib_prefix)) and str(b).lower().startswith('tims') for a,b in zip(libs, inst)])
        idx = np.nonzero(mask)[0]
        if len(idx)==0: continue
        mzs = t['ms2_mzs'].to_pylist(); ints = t['ms2_normalized_intensities'].to_pylist(); pm = t['precursor_mz'].to_numpy(zero_copy_only=False)
        for i in idx:
            mz = np.asarray(mzs[i], float); it = np.asarray(ints[i], float)
            if len(mz)==0: continue
            n_any += 1
            p = pm[i]
            delta = 1.00335  # 13C - 12C
            tol = 0.01
            # precursor peak
            di = np.abs(mz - p)
            j0 = np.argmin(di)
            has_prec = di[j0] <= tol
            if has_prec:
                n_prec += 1
                a0 = it[j0]
            m1 = np.abs(mz - (p + delta))
            j1 = np.argmin(m1)
            if m1[j1] <= tol:
                n_m1 += 1
                if has_prec and a0 > 0: ratios1.append(it[j1]/a0)
            m2 = np.abs(mz - (p + 2*delta))
            j2 = np.argmin(m2)
            if m2[j2] <= tol:
                n_m2 += 1
                if has_prec and a0 > 0: ratios2.append(it[j2]/a0)
            if np.any(mz > p + 0.5): n_abovePrec += 1
            cnt += 1
            if cnt >= rows_needed: break
        if cnt >= rows_needed: break
    r1 = np.array(ratios1); r2 = np.array(ratios2)
    res[lib_prefix] = {'spectra': cnt, 'with_prec_peak': n_prec/cnt if cnt else None,
                       'has_M+1_peak': n_m1/cnt if cnt else None, 'has_M+2_peak': n_m2/cnt if cnt else None,
                       'any_peak_above_prec+0.5': n_abovePrec/cnt if cnt else None,
                       'M+1/M_ratio_median': float(np.median(r1)) if len(r1) else None, 'M+1/M_p10': float(np.percentile(r1,10)) if len(r1) else None, 'M+1/M_p90': float(np.percentile(r1,90)) if len(r1) else None,
                       'n_ratio1': int(len(r1)), 'M+2/M_ratio_median': float(np.median(r2)) if len(r2) else None}
print(json.dumps(res, indent=1))
