"""Synthetic-only preflight; no data/answer file is read."""
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from rdkit import Chem
from rdkit.Chem import Descriptors
from predict.class3.generate import Relative
from rankers.dn15_spectra.generate import Query,ObservedSpectrum,generate,ARMS,fragment
from rankers.dn15_spectra.run import write_json,RESULTS


def main():
    # Synthetic linear/aryl donors exercise the largest cut and fragment paths.
    rels=tuple(Relative(f'synthetic_{i}', 'C'*(2+i%8)+'Oc1ccc(O'+'C'*(2+(i//8)%5)+')cc1C(=O)N'+'C'*(2+i//40),i+1) for i in range(80))
    m=Chem.MolFromSmiles('CCOC(=O)c1ccccc1')
    mass=Descriptors.ExactMolWt(m)
    spectra=(ObservedSpectrum((30.046401,78.046401,122.036230),(.3,.4,.3),(1.007276,)),)
    results={}
    for arm in ARMS:
        start=time.time()
        raw,cap,stats=generate(arm,Query(mass,rels,spectra))
        results[arm]={'seconds':time.time()-start,'raw':len(raw),'capped':len(cap),'stats':stats}
    write_json(RESULTS/'synthetic_feasibility.json',{'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        'source':'synthetic structures and constructed peaks only; no DEV comparative read','arms':results})
    print(results,flush=True)


if __name__=='__main__':main()
