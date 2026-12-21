"""Read-only count: glycosides among the test-like Enveda examples and among the ranker's simulated training structures."""
import sys, multiprocessing as mp
import numpy as np, pandas as pd, pyarrow.dataset as pads, pyarrow.compute as pc
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

def sugar(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    if m is None: return 0
    n = 0
    for ring in m.GetRingInfo().AtomRings():
        if len(ring) not in (5, 6): continue
        atoms = [m.GetAtomWithIdx(i) for i in ring]
        os_ = [a for a in atoms if a.GetSymbol() == 'O']
        cs = [a for a in atoms if a.GetSymbol() == 'C' and a.GetHybridization().name == 'SP3']
        if len(os_) != 1 or len(cs) != len(ring) - 1: continue
        ringset = set(ring)
        if sum(any(b.GetSymbol() in ('O', 'N') and b.GetIdx() not in ringset for b in a.GetNeighbors()) for a in cs) >= 2: n += 1
    return n

def work(part): return [sugar(s) for s in part]

if __name__ == '__main__':
    d = pads.dataset('/home/dean/mass-spec/build/clean/combined.parquet')
    t = d.to_table(columns=['normalized_smiles', 'molecule_key', 'adduct', 'collision_energy_ev'], filter=pc.field('ingest_lib') == 'enveda-np-examples').to_pandas()
    u = t.drop_duplicates('molecule_key')
    sug = dict(zip(u.molecule_key, [sugar(s) for s in u.normalized_smiles]))
    t['gly'] = t.molecule_key.map(sug) > 0
    g = t[t.gly]
    print('Enveda natural-product examples:', t.molecule_key.nunique(), 'molecules;', g.molecule_key.nunique(), 'glycosides with', len(g), 'spectra')
    print('  glycoside spectra by adduct:', g.adduct.value_counts().to_dict())
    print('  all other spectra by adduct:', t[~t.gly].adduct.value_counts().head(6).to_dict())
    per = g.groupby('molecule_key').adduct.agg(lambda x: '[M+H]+' in set(x))
    print('  glycoside molecules with an [M+H]+ spectrum:', int(per.sum()), 'of', len(per))
    st = pd.read_parquet('/home/dean/mass-spec/build/glacier/structures.parquet', columns=['smiles'])
    parts = [st.smiles.iloc[i:i + 5000].tolist() for i in range(0, len(st), 5000)]
    with mp.Pool(4) as pool:
        n = np.array([x for part in pool.imap(work, parts) for x in part])
    print('simulated training structures of the ranker:', len(st), '| glycosides:', int((n > 0).sum()), '| with 2 or more sugar rings:', int((n > 1).sum()))
