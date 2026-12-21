# Measures bytes per simulated spectrum in compact encodings, using the repo's GLACIER simulation cache as data.
import glob, os, numpy as np, pyarrow as pa, pyarrow.parquet as pq
parts=sorted(glob.glob('/home/dean/mass-spec/build/rankers/glacier/sim_cache/*.parquet'))[:30]
rows=[]
for p in parts:
    t=pq.read_table(p,columns=['smiles','adduct','energy','mz','intensity']).to_pydict()
    for s,a,e,m,i in zip(t['smiles'],t['adduct'],t['energy'],t['mz'],t['intensity']):
        rows.append((s,a,e,np.asarray(m,dtype=float),np.asarray(i,dtype=float)))
    if len(rows)>=120000: break
rows=rows[:120000]
print('sample',len(rows),'median peaks',int(np.median([len(r[3]) for r in rows])),'mean peaks',np.mean([len(r[3]) for r in rows]))
out='/tmp/claude-1001/-home-dean-mass-spec/2677d3d2-19ce-4ce3-868b-86cf541dc592/scratchpad/_compact.parquet'
def enc(k, intens='u16', mzq=None):
    mz_col=[]; int_col=[]
    for s,a,e,m,i in rows:
        order=np.argsort(i)[::-1][:k] if k else np.argsort(i)[::-1]
        mm=m[order]; ii=i[order]
        o2=np.argsort(mm); mm=mm[o2]; ii=ii[o2]
        ii=np.round(ii/ii.max()*65535).astype(np.uint16)
        if mzq=='u32e4': mm=np.round(mm*1e4).astype(np.uint32)
        else: mm=mm.astype(np.float32)
        mz_col.append(mm); int_col.append(ii)
    if mzq=='u32e4':
        mz_arr=pa.array(mz_col,type=pa.list_(pa.uint32()))
    else:
        mz_arr=pa.array(mz_col,type=pa.list_(pa.float32()))
    t=pa.table({'mz':mz_arr,'intensity':pa.array(int_col,type=pa.list_(pa.uint16()))})
    pq.write_table(t,out,compression='zstd',compression_level=9,use_dictionary=False,row_group_size=20000)
    b=os.path.getsize(out)
    return b/len(rows)
for k in (256,100,50,32):
    print('top',k,'float32+u16 zstd9 bytes/spectrum',round(enc(k)),'| u32 at 1e-4 Da', round(enc(k,mzq='u32e4')))
os.remove(out)
