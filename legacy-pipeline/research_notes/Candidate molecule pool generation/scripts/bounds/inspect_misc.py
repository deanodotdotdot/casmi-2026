"""Examples behind statements in the notes: COCONUT edge entries (no carbon, H/C = 0, charge-adjusted RDBE < 0, O/C > 2,
the phytic-acid example), the dev-cohort chem_class counts, and the NP67 count maxima.  Run: python -I -B inspect_misc.py"""
import sys
sys.path.insert(0, '/tmp/claude-1001/-home-dean-mass-spec/2677d3d2-19ce-4ce3-868b-86cf541dc592/scratchpad/bounds')
from common import *  # noqa
import rules, pandas as pd, numpy as np
pd.set_option('display.width', 220); pd.set_option('display.max_colwidth', 90)
p = pd.read_parquet(FEAT / 'P2.parquet'); m = pd.read_parquet(DATA / 'P2.parquet', columns=['canonical_smiles', 'identifier'])
d = pd.concat([p, rules.derive(p)], axis=1)
d['smiles'] = m.canonical_smiles.values[d.i.values]; d['id'] = m.identifier.values[d.i.values]
for name, sel in (('no carbon', d.C == 0), ('H/C = 0', d.H_C == 0), ('charge-adjusted RDBE < 0', d.rdbe_adj < 0), ('O/C > 2', d.O_C > 2),
                  ('metal-containing', d.n_metal > 0)):
    print(f'COCONUT {name}: {int(sel.sum())}')
    print(d[sel][['formula', 'id', 'smiles', 'netq', 'n_frags']].head(8).to_string())
print('phytic acid C6H18O24P6 in COCONUT:', d[d.formula == 'C6H18O24P6'][['id', 'smiles']].head(2).to_string())
c = pd.read_parquet(DATA / 'P5.parquet', columns=['chem_class'])
print('P5 dev chem_class:', c.chem_class.value_counts().to_dict())
for pop in ('P2', 'P7'):
    f = pd.read_parquet(FEAT / f'{pop}.parquet', columns=['C', 'H', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I'])
    print(pop, 'max counts:', f.max().astype(int).to_dict())
