from rdkit import Chem, RDLogger
from rdkit.Chem import inchi
RDLogger.DisableLog('rdApp.*')
S={'alpha-D-glucopyranose':'OC[C@H]1O[C@H](O)[C@H](O)[C@@H](O)[C@@H]1O','beta-D-galactopyranose':'OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@H]1O','D-mannopyranose':'OC[C@H]1OC(O)[C@@H](O)[C@@H](O)[C@@H]1O','L-rhamnopyranose':'C[C@@H]1OC(O)[C@H](O)[C@H](O)[C@H]1O','L-fucopyranose':'C[C@@H]1OC(O)[C@@H](O)[C@H](O)[C@@H]1O','D-xylopyranose':'O1C[C@@H](O)[C@H](O)[C@@H](O)C1O','L-arabinopyranose':'O1C[C@H](O)[C@H](O)[C@@H](O)C1O','D-glucuronic acid':'O[C@@H]1OC(C(O)=O)[C@@H](O)[C@H](O)[C@H]1O','D-galacturonic acid':'O[C@H]1OC(C(O)=O)[C@H](O)[C@H](O)[C@H]1O'}
for n,s in S.items():
    m=Chem.MolFromSmiles(s); print(n, inchi.MolToInchiKey(m).split('-')[0], Chem.MolToSmiles(m,isomericSmiles=False))
print('quercetin-3-O-glucoside vs -galactoside first block:')
for n,s in {'isoquercitrin(Glc)':'OC1=CC(O)=C2C(=O)C(O[C@@H]3O[C@H](CO)[C@@H](O)[C@H](O)[C@H]3O)=C(OC2=C1)C1=CC(O)=C(O)C=C1','hyperoside(Gal)':'OC1=CC(O)=C2C(=O)C(O[C@@H]3O[C@H](CO)[C@H](O)[C@H](O)[C@H]3O)=C(OC2=C1)C1=CC(O)=C(O)C=C1'}.items():
    print(n, inchi.MolToInchiKey(Chem.MolFromSmiles(s)))
