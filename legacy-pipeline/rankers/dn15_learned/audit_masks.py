"""Validate real fitted-corpus masks without opening any evaluation labels."""
from __future__ import annotations
import sys,os,json,time,gzip
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from rankers.dn15_learned.chemistry import parse,canonical,mass,single_cuts,pair_cuts,join
from rankers.dn15_learned.train import dump
from predict.paths import file_hash


def validate(smiles):
    m=parse(smiles)
    expected=canonical(m)
    cuts=single_cuts(m)
    pairs=pair_cuts(m,cuts)
    for cut in cuts:
        assert join(cut.core,[cut.motif])==expected
        assert abs(cut.core_mass+cut.motif_mass-mass(m))<1e-7
    for pair in pairs:
        assert join(pair.core,pair.motifs)==expected
        assert abs(pair.core_mass+sum(mass(f) for f in pair.motifs)-mass(m))<1e-7
    return len(cuts),len(pairs)


def main():
    t0=time.time()
    base=ROOT/'build/dn15_learned/training/primary100000'
    result=ROOT/'results/dn15/learned/fitted_mask_validation.json'
    if result.exists():raise FileExistsError(result)
    smiles=[];parts=[]
    for i in (0,57,114,171,228,285,342,399):
        path=base/f'part-{i:05d}.json.gz'
        with gzip.open(path,'rt') as f:doc=json.load(f)
        smiles.extend(r['smiles'] for r in doc['records'][:16])
        parts.append({'part':path.name,'sha256':file_hash(path)})
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0)),mp_context=get_context('spawn')) as pool:
        counts=list(pool.map(validate,smiles,chunksize=1))
    dump(result,{'molecules':len(smiles),'single_masks':sum(x[0] for x in counts),'pair_masks':sum(x[1] for x in counts),
                 'exact_graph_reconstruction':True,'mass_tolerance_da':1e-7,'all_passed':True,
                 'part_selection':'Fixed parts 0,57,114,171,228,285,342,399; first16 accepted source records each; no evaluation data read',
                 'source_parts':parts,'seconds':time.time()-t0,'processes':len(os.sched_getaffinity(0))})
    print(result.read_text(),flush=True)
if __name__=='__main__':main()
