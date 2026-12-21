"""Independent official-identity and visible-donor review of completed assembly coverage."""
import csv
from datetime import datetime,timezone
import gzip
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
import pandas as pd
from benchmark.scorer import key_and_composition


def main():
    arm=sys.argv[1]
    assert arm in ('single_cut','brics_linker','scaffold_graft')
    worker=Path('/home/dean/mass-spec-dn15-assembly')
    result=worker/'results/dn15/assembly'/arm
    with (result/'paired_coverage.csv').open() as f:rows=list(csv.DictReader(f))
    jobs=pd.read_parquet(ROOT/'build/dn15_recovery/round10/build/c3_followups/jobs.parquet')
    jobs={(j.molecule_id,j.condition):j for j in jobs.itertuples(index=False)}
    supplied=set(pd.read_parquet(worker/'build/dn15_assembly/visible_smiles.parquet').molecule_key)
    evidence=[]
    for r in rows:
        if r['condition']=='class1' or r['base_reached']=='True' or r['reached']!='True':continue
        name=r['molecule_id']+'_'+r['condition']+'.json.gz'
        path=worker/'build/dn15_assembly'/arm/'jobs'/name
        with gzip.open(path,'rt') as f:d=json.load(f)
        j=jobs[r['molecule_id'],r['condition']]
        accepted=key_and_composition(j.answer)
        matched=[c for c in d['raw_extra'][:1000] if c['key']==accepted[0] and key_and_composition(c['smiles'])==accepted]
        assert matched,name
        visible=[k for k in j.keys if k in supplied][:96 if arm=='scaffold_graft' else 64]
        ranks={k:i+1 for i,k in enumerate(j.keys)}
        for c in matched:
            assert c['sources']
            for s in c['sources']:
                assert s['recipient'] in visible and s['donor'] in visible,name
                assert s['recipient']!=s['donor']
                assert s['recipient_rank']==ranks[s['recipient']] and s['donor_rank']==ranks[s['donor']]
        evidence.append({'molecule_id':r['molecule_id'],'condition':r['condition'],'group':r['group'],
                         'official_key_and_composition_match':True,'declared_first_usable_visible_donors_only':True,
                         'candidate_payload_sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    out={'reviewed_utc':datetime.now(timezone.utc).isoformat(),'arm':arm,'positive_jobs_rejudged':len(evidence),
         'hard_positive_jobs':sum(r['group']=='would-be 3' for r in evidence),
         'coverage_sha256':hashlib.sha256((result/'coverage.json').read_bytes()).hexdigest(),
         'paired_sha256':hashlib.sha256((result/'paired_coverage.csv').read_bytes()).hexdigest(),
         'scope':'independent positive coverage identity and provenance check; ranking/costs reviewed separately','rows':evidence}
    with (ROOT/f'results/dn15/manager/assembly_{arm}_coverage_review.json').open('x') as f:
        json.dump(out,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in out.items() if k!='rows'}))


if __name__=='__main__':main()
