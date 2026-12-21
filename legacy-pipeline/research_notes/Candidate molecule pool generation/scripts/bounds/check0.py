import json, time
import numpy as np, pandas as pd, pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt
RDLogger.DisableLog('rdApp.*')
R='/home/dean/mass-spec/'
final=set(l.strip() for l in open(R+'benchmark/frozen/final_slice_t1.txt') if l.strip() and not l.startswith('#'))
t=pd.read_parquet(R+'build/benchmark/tier1_answers.parquet')
print(t['slice'].value_counts().to_dict())
print('final slice ids', len(final), 'in tier1', t.molecule_id.isin(final).sum())
print('by slice final', t[t.molecule_id.isin(final)]['slice'].value_counts().to_dict())
print('smiles with ;', t.smiles.str.contains(';').sum(), ' sample', t[t.smiles.str.contains(';')].smiles.head(2).tolist())
print('key len', t.molecule_key.str.len().value_counts().to_dict())
print(t[['molecule_id','smiles','molecule_key','inchikey14','molecular_formula','exact_mass','slice']].head(2).to_string())
# cohort / panel dev only
d=json.load(open(R+'results/evaluation/class3-absent/exp1/cohort.json'))
ci=d['columns'].index('split')
dev=[r for r in d['rows'] if r[ci]=='dev']; d=None
print('cohort dev', len(dev))
p=json.load(open(R+'results/evaluation/class3-temporal/exp1/panel.json'))
devp=[m for m in p['molecules'] if m['split']=='dev']; p=None
print('panel dev', len(devp), {k:devp[0][k] for k in ['molecule_key','smiles','exact_mass','pool_cid','deposition_cid','np_like','tier1','tier2','source']})
# pool head
f=pq.ParquetFile(R+'build/pool/pool.parquet')
rg0=f.read_row_group(0, columns=['molecule_key','smiles','exact_mass','tier','cid','in_coconut','in_library']).to_pandas()
print(rg0.head(3).to_string()); print('rg0 mass range', rg0.exact_mass.min(), rg0.exact_mass.max())
rgl=f.read_row_group(f.metadata.num_row_groups-1, columns=['molecule_key','smiles','exact_mass','tier','cid']).to_pandas()
print('last rg mass range', rgl.exact_mass.min(), rgl.exact_mass.max(), 'rows', len(rgl), rgl.smiles.head(2).tolist())
print('molecule_key len in rg0', rg0.molecule_key.str.len().value_counts().to_dict())
# timing RDKit parse + features
sm=rg0.smiles.sample(5000, random_state=0).tolist()+rgl.smiles.sample(5000,random_state=0).tolist()
t0=time.time(); ms=[Chem.MolFromSmiles(s) for s in sm]; dt=time.time()-t0
print('parse us/mol', dt/len(sm)*1e6, 'none', sum(m is None for m in ms))
t0=time.time(); mw=[ExactMolWt(m) for m in ms if m is not None]; print('exactmw us', (time.time()-t0)/len(sm)*1e6)
# NP67 shards alignment
S='/home/dean/mass-spec-c3x-np67/build/c3x_np67/np67/'
a=pq.read_table(S+'shards/part-00000.parquet').to_pandas(); b=pq.read_table(S+'parsed/part-00000.parquet').to_pandas()
print(a.head(2).to_string()); print(b.head(2).to_string()); print('idx align', (a.idx.values==b.idx.values).all(), 'unparsed mass nan', b.mass.isna().sum(), 'formula empty', (b.formula.fillna('')=='').sum())
print('np67 mass range', b.mass.min(), b.mass.max(), 'charge values', b.charge.value_counts().to_dict())
import glob
nshard=len(glob.glob(S+'shards/part-*.parquet')); print('shards', nshard, 'last rows', pq.ParquetFile(sorted(glob.glob(S+'shards/part-*.parquet'))[-1]).metadata.num_rows)
