# Reproduces benchmark/scorer.py key_and_composition on small trusted examples.
from collections import Counter
from rdkit import Chem, RDLogger, __version__
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
TE=rdMolStandardize.TautomerEnumerator()
def kc(s):
    m=Chem.MolFromSmiles(s)
    if m is None: return None,None
    c=Counter(a.GetSymbol() for a in m.GetAtoms() if a.GetAtomicNum()>1)
    comp=''.join(f"{e}{c[e]}" for e in sorted(c))
    Chem.RemoveStereochemistry(m)
    k=Chem.MolToInchiKey(TE.Canonicalize(m))[:14]
    return k,comp
print('rdkit',__version__)
pairs=[('acetic acid vs acetate','CC(=O)O','CC(=O)[O-]'),
('glycine vs zwitterion','NCC(=O)O','[NH3+]CC(=O)[O-]'),
('amine vs ammonium','CCN','CC[NH3+]'),
('free acid vs sodium salt','CC(=O)O','CC(=O)[O-].[Na+]'),
('keto vs enol (acetylacetone)','CC(=O)CC(C)=O','CC(O)=CC(C)=O'),
('L-alanine vs D-alanine','C[C@H](N)C(=O)O','C[C@@H](N)C(=O)O'),
('alanine vs beta-alanine','CC(N)C(=O)O','NCCC(=O)O'),
('toluene vs deuterated','Cc1ccccc1','[2H]C([2H])([2H])c1ccccc1'),
('chloride salt of amine','CCN','CCN.Cl')]
for name,a,b in pairs:
    print(name, kc(a), kc(b), 'same key' if kc(a)[0]==kc(b)[0] else 'DIFF key', 'same comp' if kc(a)[1]==kc(b)[1] else 'DIFF comp')
