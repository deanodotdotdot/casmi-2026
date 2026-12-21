"""Independent positive-hit rejudging for the completed spectra coverage read."""
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
import pandas as pd
from benchmark.scorer import key_and_composition


def load(p):
    with gzip.open(p,'rt') as f:return json.load(f)


def main():
    arm=sys.argv[1]
    assert arm in ('complement','loss_paths','consensus_core')
    worker=Path('/home/dean/mass-spec-dn15-spectra')
    build=worker/'build/dn15_spectra'
    result=worker/'results/dn15/spectra'/arm
    with (result/'paired.csv').open() as f: rows=list(csv.DictReader(f))
    answers=pd.read_parquet(build/'evaluation.parquet').drop_duplicates('molecule_id').set_index('molecule_id').answer.to_dict()
    evidence=[]
    for r in rows:
        if r['base_reached']=='True' or r['raw_reached']!='True':continue
        name=r['molecule_id']+'_'+r['condition']+'.json.gz'
        path=build/arm/'candidates'/name
        d=load(path)
        accepted=key_and_composition(answers[r['molecule_id']])
        # Stored keys locate candidates; recomputing the official identity judges them.
        matches=[c for c in d['raw_extra'] if c['key']==accepted[0] and key_and_composition(c['smiles'])==accepted]
        assert matches,(name,'claimed positive not reproduced')
        capped=r['capped_reached']=='True'
        if capped:
            assert any(key_and_composition(c['smiles'])==accepted for c in d['candidates'] if c['key']==accepted[0])
        visible=set(load(build/'inputs'/name)['smiles'])
        for c in matches:
            assert c['provenance']
            assert all(pr[1] in visible for pr in c['provenance'])
        matching_smiles={c['smiles'] for c in matches}
        traces=[t for t in d['trace'] if t['smiles'] in matching_smiles]
        if capped:assert traces
        for t in traces:
            for trace in t['traces']:
                assert all(set(keys)<=visible for keys in trace['donor_keys'])
        evidence.append({'molecule_id':r['molecule_id'],'condition':r['condition'],'group':r['group'],
                         'metric_and_composition_rejudged':True,'capped_reached':capped,
                         'visible_anchor_provenance_checked':True,
                         'visible_full_trace_donors_checked':bool(traces),
                         'candidate_payload_sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    out={'reviewed_utc':datetime.now(timezone.utc).isoformat(),'arm':arm,'positive_jobs_rejudged':len(evidence),
         'hard_positive_jobs':sum(r['group']=='would-be 3' for r in evidence),
         'capped_positive_jobs':sum(r['capped_reached'] for r in evidence),
         'raw_only_positive_jobs':sum(not r['capped_reached'] for r in evidence),
         'trace_limit':'Stored full traces cover capped products. Raw-only positives are independently identity/composition rejudged and their stored anchor provenance checked against visible inputs.',
         'coverage_sha256':hashlib.sha256((result/'coverage.json').read_bytes()).hexdigest(),
         'paired_sha256':hashlib.sha256((result/'paired.csv').read_bytes()).hexdigest(),
         'scope':'independent positive coverage identity and provenance check; ranking/costs reviewed separately','rows':evidence}
    with (ROOT/f'results/dn15/manager/spectra_{arm}_coverage_review.json').open('x') as f:
        json.dump(out,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in out.items() if k!='rows'}))


if __name__=='__main__':main()
