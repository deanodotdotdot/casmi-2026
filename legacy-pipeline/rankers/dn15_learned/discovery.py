"""Read-only corpus feasibility audit; never loads evaluation answers or outcomes."""
from __future__ import annotations
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

def inspect_one(row):
    from rdkit import Chem, RDLogger
    from benchmark.scorer import key_and_composition
    RDLogger.DisableLog('rdApp.*')
    s, original_key = row
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        return {'valid': False}
    key, comp = key_and_composition(s)
    cuts = []
    for b in mol.GetBonds():
        if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        fr = Chem.FragmentOnBonds(mol, [b.GetIdx()], dummyLabels=[(0, 0)])
        fs = Chem.GetMolFrags(fr, asMols=True)
        if len(fs) != 2:
            continue
        sizes = [x.GetNumHeavyAtoms() for x in fs]
        for i in range(2):
            if 1 <= sizes[i] <= 18 and sizes[1-i] >= max(6, sizes[i]):
                cuts.append((Chem.MolToSmiles(fs[1-i]), Chem.MolToSmiles(fs[i])))
    return {'valid': bool(key), 'key': key, 'own': original_key, 'heavy': mol.GetNumHeavyAtoms(), 'cuts': cuts}

def main():
    import pandas as pd
    from predict.paths import input_path, file_hash
    out = ROOT/'results/dn15/learned/discovery.json'
    if out.exists(): raise FileExistsError(out)
    t0 = time.time()
    source = input_path('data/coconut/coconut_csv-10-2026.csv')
    assert file_hash(source) == 'ad4b174454c16dded7cbb40e96dd045b8d4203bc9e96473bb6d0c1c87ea4b46a'
    library = pd.read_parquet(input_path('build/clean/combined.parquet'),columns=['molecule_key','inchikey14'])
    library_keys = set(library.molecule_key)|set(library.inchikey14)
    excluded = set()
    for n in ['exclude_keys.txt','exclude_alias_keys.txt']:
        excluded.update((ROOT/'benchmark/frozen'/n).read_text().splitlines())
    raw = pd.read_csv(source,usecols=['canonical_smiles','standard_inchi_key','exact_molecular_weight','heavy_atom_count'])
    raw['own'] = raw.standard_inchi_key.str[:14]
    raw['hash'] = raw.own.map(lambda k:hashlib.sha256(('20261107:'+str(k)).encode()).hexdigest())
    keep = raw.own.notna() & ~raw.own.isin(excluded|library_keys) & raw.exact_molecular_weight.between(100,1200) & raw.heavy_atom_count.between(6,80)
    sample = raw.loc[keep].sort_values(['hash','canonical_smiles']).drop_duplicates('own').head(2048)
    rows = list(zip(sample.canonical_smiles, sample.own))
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0)),mp_context=get_context('spawn')) as pool:
        parsed = list(pool.map(inspect_one, rows, chunksize=16))
    usable = [x for x in parsed if x['valid'] and x['key'] not in excluded|library_keys]
    core = {}
    for x in usable:
        for c,f in x['cuts']: core.setdefault(c,set()).add(f)
    res = {'source_sha256':file_hash(source),'source_rows':len(raw),'library_excluded_key_union':len(library_keys),
           'frozen_excluded_key_union':len(excluded),'raw_prefilter_rows':int(keep.sum()),'sample_size':len(rows),
           'sample_valid':sum(x['valid'] for x in parsed),'sample_clean_metric_key':len(usable),
           'sample_oriented_cuts':sum(len(x['cuts']) for x in usable),'sample_distinct_cores':len(core),
           'sample_multi_fragment_cores':sum(len(v)>1 for v in core.values()),
           'sample_distinct_fragments':len({f for v in core.values() for f in v}),
           'sample_key_differs_from_own':sum(x['key']!=x['own'] for x in usable),
           'processes':len(os.sched_getaffinity(0)),'seconds':time.time()-t0,
           'comparative_dev_read':False,'notes':'No answer, formula, fingerprint or group loaded. Only corpus feasibility.'}
    out.write_text(json.dumps(res,indent=2)+'\n')
    print(json.dumps(res,indent=2),flush=True)
if __name__ == '__main__': main()
