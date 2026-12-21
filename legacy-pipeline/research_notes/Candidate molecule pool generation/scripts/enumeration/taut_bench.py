import sys, time, random
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem import inchi
RDLogger.DisableLog('rdApp.*')
def main():
    path=sys.argv[1]
    df=pd.read_csv(path,usecols=['canonical_smiles','heavy_atom_count'],nrows=400000,low_memory=False)
    smis=df[(df.heavy_atom_count>=18)&(df.heavy_atom_count<=45)].canonical_smiles.dropna().sample(5000,random_state=3).tolist()
    mols=[m for m in (Chem.MolFromSmiles(s) for s in smis) if m is not None]
    te=rdMolStandardize.TautomerEnumerator()
    t0=time.time(); n=0; errs=0
    for m in mols[:2000]:
        try:
            c=te.Canonicalize(m); n+=1
        except Exception: errs+=1
    t1=time.time(); print('tautomer canonicalize/s (with default enumerator)',round(n/(t1-t0),1),'n',n,'errs',errs)
    t2=time.time()
    k=[inchi.MolToInchiKey(m).split('-')[0] for m in mols[:2000]]
    t3=time.time(); print('InChIKey first block/s',round(2000/(t3-t2),1))
if __name__=='__main__':
    main()
