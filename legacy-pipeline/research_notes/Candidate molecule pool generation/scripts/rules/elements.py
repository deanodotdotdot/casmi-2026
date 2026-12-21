import re, sys
import pyarrow.parquet as pq
import numpy as np, pandas as pd
f='/home/dean/mass-spec/data/competition/train.parquet'
t=pq.read_table(f,columns=['inchikey14','molecular_formula','ingest_lib','adduct','precursor_mz']).to_pandas()
print(len(t))
g=t.dropna(subset=['molecular_formula']).groupby('inchikey14').agg(formula=('molecular_formula','first'), libs=('ingest_lib',lambda s: set(s))).reset_index()
print(len(g),'distinct molecules with a formula')
pat=re.compile(r'([A-Z][a-z]?)(\d*)')
def elems(fo):
    return {m[0] for m in pat.findall(fo) if m[0]}
g['elems']=g.formula.map(elems)
base={'C','H','N','O','S','P','F','Cl','Br','I'}
def fam(x):
    other=x-base
    if not other: return 'CHNOPS+halogen'
    return ','.join(sorted(other))[:40]
from collections import Counter
cnt=Counter(); npc=Counter()
for s,libs in zip(g.elems,g.libs):
    other=s-base
    cnt[tuple(sorted(other))]+=1
    if 'enveda-np-examples' in libs: npc[tuple(sorted(other))]+=1
print('all train distinct molecules, element sets outside CHNOPSFClBrI:')
for k,v in cnt.most_common(12): print(k,v)
print('enveda-np-examples:',npc.most_common(8))
tot=sum(cnt.values())
print('CHNOPS+halogen share', cnt[()]/tot, 'n',tot)
# heavy atom counts of np examples from formula: mass range
