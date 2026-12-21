"""Audit fitted training-key exclusions and immutable model/producer pins."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    worker=Path('/home/dean/mass-spec-dn15-learned')
    result=worker/'results/dn15/learned/training_primary100000.json'
    doc=json.loads(result.read_text())
    for n,h in doc['code'].items():assert digest(worker/'rankers/dn15_learned'/n)==h,n
    assert digest(doc['model_path'])==doc['model_sha256']
    keypath=Path(doc['model_path']).with_name('keys.parquet')
    assert digest(keypath)==doc['keys_sha256']
    keys=pd.read_parquet(keypath)
    exclude=set()
    for name in ('exclude_keys.txt','exclude_alias_keys.txt'):
        path=worker/'benchmark/frozen'/name
        assert digest(path)==doc['exclusion_audit']['pins']['benchmark/frozen/'+name]
        exclude.update(x.strip() for x in path.read_text().splitlines() if x.strip() and not x.lstrip().startswith('#'))
    library_path=Path('/home/dean/mass-spec/build/clean/combined.parquet')
    assert digest(library_path)==doc['exclusion_audit']['library_source_sha256']
    lib=pd.read_parquet(library_path,columns=['molecule_key','inchikey14'])
    exclude.update(lib.molecule_key);exclude.update(lib.inchikey14)
    assert len(keys)==keys.key.nunique()==doc['kept_unique']==97742
    assert not (set(keys.key)|set(keys.own))&exclude
    assert doc['selected_rows']==doc['cap']==100000
    assert doc['selected_rows']==len(keys)+doc['metric_duplicates_removed']+sum(doc['rejected'].values())
    out={'reviewed_utc':datetime.now(timezone.utc).isoformat(),'selection_cap':100000,'kept_unique':len(keys),
         'fitted_metric_and_plain_keys_excluded_overlap':0,'current_training_producer_hashes_match':True,
         'model_and_keys_hashes_match':True,'measured_library_hash_matches':True,'smaller_corpus_fallback_used':False,
         'generic_scaffold_unavailable_pair_examples':doc['training_stats']['generic_scaffold_unavailable_pair_examples'],
         'training_result_sha256':digest(result),'scope':'Exclusion verification of saved fitted keys, not a new DEV or final metric read.'}
    with (ROOT/'results/dn15/manager/learned_training_review.json').open('x') as f:
        json.dump(out,f,indent=2);f.write('\n')
    print(json.dumps(out))


if __name__=='__main__':main()
