# Micro-benchmark: template (glycosylation) assembly with RDKit on this box, single core.
import sys, time, random
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, inchi
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
def main():
    path=sys.argv[1]
    df=pd.read_csv(path,usecols=['canonical_smiles','heavy_atom_count'],nrows=300000,low_memory=False)
    smis=df[(df.heavy_atom_count>=15)&(df.heavy_atom_count<=35)].canonical_smiles.dropna().tolist()
    random.seed(1); random.shuffle(smis)
    mols=[]
    phenol=Chem.MolFromSmarts('[OX2H][c]')
    for s in smis:
        m=Chem.MolFromSmiles(s)
        if m is not None and m.HasSubstructMatch(phenol):
            mols.append(m)
        if len(mols)>=2000: break
    rxn=AllChem.ReactionFromSmarts('[OX2H:1][c:2].[OH]C1OC(CO)C(O)C(O)C1O>>[c:2][O:1]C1OC(CO)C(O)C(O)C1O')
    glc=Chem.MolFromSmiles('OC1OC(CO)C(O)C(O)C1O')
    t0=time.time(); prods=[]
    for m in mols:
        for pset in rxn.RunReactants((m,glc)):
            prods.append(pset[0])
    t1=time.time()
    n=len(prods)
    print('mols',len(mols),'products',n,'RunReactants/s',round(n/(t1-t0),1))
    ok=[]
    t2=time.time()
    for p in prods:
        try:
            Chem.SanitizeMol(p); ok.append(p)
        except Exception: pass
    t3=time.time(); print('sanitize/s',round(len(prods)/(t3-t2),1), 'ok',len(ok))
    t4=time.time()
    sm=[Chem.MolToSmiles(p) for p in ok]
    t5=time.time(); print('MolToSmiles/s',round(len(ok)/(t5-t4),1))
    t6=time.time()
    ik=[inchi.MolToInchiKey(p) for p in ok[:5000]]
    t7=time.time(); print('InChIKey/s',round(len(ik)/(t7-t6),1))
    t8=time.time()
    rm=[Chem.MolFromSmiles(s) for s in sm[:20000]]
    t9=time.time(); print('MolFromSmiles/s',round(min(20000,len(sm))/(t9-t8),1))
if __name__=='__main__':
    main()
