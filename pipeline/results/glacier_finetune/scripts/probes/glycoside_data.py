"""Read-only count: glycoside spectra in the cleaned table and in the fine-tune's training table."""
import sys
sys.path.insert(0, '/home/dean/mass-spec-exp-glacier-finetune'); sys.path.insert(0, '/home/dean/mass-spec-exp-glacier-finetune/pipeline/results/glacier_finetune/scripts')
import numpy as np, pandas as pd, pyarrow.dataset as pads
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
from table import excluded

def sugar_rings(m):
    n = bonds = 0
    for ring in m.GetRingInfo().AtomRings():
        if len(ring) not in (5, 6): continue
        atoms = [m.GetAtomWithIdx(i) for i in ring]
        os_ = [a for a in atoms if a.GetSymbol() == 'O']
        cs = [a for a in atoms if a.GetSymbol() == 'C' and a.GetHybridization().name == 'SP3']
        if len(os_) != 1 or len(cs) != len(ring) - 1: continue
        ringset = set(ring)
        if sum(any(b.GetSymbol() in ('O', 'N') and b.GetIdx() not in ringset for b in a.GetNeighbors()) for a in cs) < 2: continue
        n += 1
        for a in os_[0].GetNeighbors():
            for b in a.GetNeighbors():
                if b.GetSymbol() == 'O' and b.GetIdx() not in ringset and b.GetDegree() == 2: bonds += 1
    return n, bonds

d = pads.dataset('/home/dean/mass-spec/build/clean/combined.parquet')
t = d.to_table(columns=['ingest_lib', 'normalized_smiles', 'molecule_key', 'inchikey14', 'adduct', 'instrument_class', 'collision_energy_ev', 'num_peaks']).to_pandas()
t['has_energy'] = [x is not None and len(x) > 0 for x in t.collision_energy_ev]
u = t.drop_duplicates('molecule_key')[['molecule_key', 'normalized_smiles']]
rows = []
for k, s in zip(u.molecule_key, u.normalized_smiles):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    if m is None: rows.append((k, 0, 0, False, 0)); continue
    n, b = sugar_rings(m)
    rows.append((k, n, b, {a.GetSymbol() for a in m.GetAtoms()} <= {'C', 'O'}, m.GetNumHeavyAtoms()))
f = pd.DataFrame(rows, columns=['molecule_key', 'sugar_rings', 'glycoside_bonds', 'cho', 'heavy'])
t = t.merge(f, on='molecule_key')
ex = excluded()
t['left_out'] = t.molecule_key.isin(ex) | t.inchikey14.isin(ex)
g = t[t.sugar_rings > 0]
pd.set_option('display.width', 220)
print('ALL molecules', t.molecule_key.nunique(), '| glycosides (a sugar ring):', g.molecule_key.nunique(), '| glycoside spectra:', len(g))
print('glycosides: C,H,O only', g[g.cho].molecule_key.nunique(), '| left out of training (development molecules):', g[g.left_out].molecule_key.nunique(), '| more than 70 heavy atoms:', g[g.heavy > 70].molecule_key.nunique(), '| more than 100:', g[g.heavy > 100].molecule_key.nunique())
ok = g[~g.left_out]
print('\nglycosides that may be trained on, by instrument class (molecules, spectra, spectra with an energy):')
print(ok.groupby('instrument_class').agg(molecules=('molecule_key', 'nunique'), spectra=('adduct', 'size'), with_energy=('has_energy', 'sum')).sort_values('spectra', ascending=False).to_string())
print('\nby library (top 12):')
print(ok.groupby('ingest_lib').agg(molecules=('molecule_key', 'nunique'), spectra=('adduct', 'size'), with_energy=('has_energy', 'sum'), inst=('instrument_class', lambda x: x.value_counts().index[0])).sort_values('molecules', ascending=False).head(12).to_string())
print('\nby adduct (molecules, spectra; with an energy):')
a = ok.groupby('adduct').agg(molecules=('molecule_key', 'nunique'), spectra=('adduct', 'size'), molecules_with_energy=('molecule_key', lambda x: x[ok.loc[x.index, 'has_energy']].nunique())).sort_values('spectra', ascending=False).head(12)
print(a.to_string())
tt = ok[(ok.instrument_class == 'timsTOF')]
print('\ntimsTOF glycosides that may be trained on:', tt.molecule_key.nunique(), 'molecules,', len(tt), 'spectra; by library', tt.groupby('ingest_lib').molecule_key.nunique().to_dict())
print('sugar rings per trainable glycoside molecule:', ok.drop_duplicates('molecule_key').sugar_rings.clip(upper=4).value_counts().sort_index().to_dict())
lo = g[g.left_out]
print('\nleft-out glycosides by library:', lo.groupby('ingest_lib').molecule_key.nunique().sort_values(ascending=False).head(6).to_dict())
tr = pd.read_parquet('/home/dean/mass-spec-exp-glacier-finetune/build/glacier_finetune/table/spectra.parquet', columns=['molecule_key', 'adduct', 'instrument', 'ingest_lib', 'heavy_atoms'])
tr = tr.merge(f[['molecule_key', 'sugar_rings']], on='molecule_key')
tg = tr[tr.sugar_rings > 0]
print('\nTRAINING TABLE of the fine-tune: glycoside molecules', tg.molecule_key.nunique(), 'of', tr.molecule_key.nunique(), '| spectra', len(tg), 'of', len(tr))
print(' [M+H]+ and at most 70 heavy atoms (what the pilot runs draw from):', tg[(tg.adduct.astype(str) == '[M+H]+') & (tg.heavy_atoms <= 70)].molecule_key.nunique(), 'molecules,', int(((tg.adduct.astype(str) == '[M+H]+') & (tg.heavy_atoms <= 70)).sum()), 'spectra')
print(' by adduct:', tg.groupby(tg.adduct.astype(str)).molecule_key.nunique().sort_values(ascending=False).to_dict())
print(' by instrument token:', tg.groupby(tg.instrument.astype(str)).molecule_key.nunique().to_dict(), '| timsTOF library:', tg[tg.ingest_lib.astype(str) == 'enveda-180'].molecule_key.nunique())
