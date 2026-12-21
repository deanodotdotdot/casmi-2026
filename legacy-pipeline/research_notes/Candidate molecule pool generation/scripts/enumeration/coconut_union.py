import sys, pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
def main():
    df=pd.read_csv(sys.argv[1],usecols=['canonical_smiles','exact_molecular_weight','np_likeness'],low_memory=False)
    df['exact_molecular_weight']=pd.to_numeric(df.exact_molecular_weight,errors='coerce')
    d=df[(df.exact_molecular_weight>=157)&(df.exact_molecular_weight<=1159)]
    nl=pd.to_numeric(d.np_likeness,errors='coerce')
    print('np_likeness: frac<-1 %.3f frac<0 %.3f frac<1 %.3f (n=%d)'%((nl<-1).mean(),(nl<0).mean(),(nl<1).mean(),nl.notna().sum()))
    s=d.sample(n=100000,random_state=7)
    P={k:Chem.MolFromSmarts(v) for k,v in dict(
      OO='[OX2,OX1-;!$(O=*)]-[OX2,OX1-;!$(O=*)]',NN='[#7;!a]-[#7;!a]',NO='[#7X3;!a;+0]-[#8X2;+0]',SS='[#16]-[#16]',alkyne='[#6]#[#6]',allene='[#6]=[#6]=[#6]',r3='[r3]',r4='[r4]',r8='[r{8-}]').items()}
    groups={'hetero_hetero(OO,NN,NO,SS)':['OO','NN','NO','SS'],'unsat(alkyne,allene)':['alkyne','allene'],'small_rings(3,4)':['r3','r4'],'large_rings(>=8)':['r8']}
    n=0; any_g=0; c={k:0 for k in groups}
    for smi in s.canonical_smiles:
        m=Chem.MolFromSmiles(str(smi))
        if m is None: continue
        n+=1; hit=False
        for g,ks in groups.items():
            if any(m.HasSubstructMatch(P[k]) for k in ks):
                c[g]+=1; hit=True
        any_g+=hit
    print('n',n,{k:round(v/n,4) for k,v in c.items()},'union_any_group %.4f'%(any_g/n))
if __name__=='__main__':
    main()
