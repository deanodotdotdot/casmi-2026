"""Independent positive-hit rejudging for the completed S1 coverage read."""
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
    worker=Path('/home/dean/mass-spec-dn15-spectra')
    build=worker/'build/dn15_spectra'
    result=worker/'results/dn15/spectra/complement'
    with (result/'paired.csv').open() as f: rows=list(csv.DictReader(f))
    answers=pd.read_parquet(build/'evaluation.parquet').drop_duplicates('molecule_id').set_index('molecule_id').answer.to_dict()
    evidence=[]
    for r in rows:
        if r['base_reached']=='True' or r['capped_reached']!='True':continue
        name=r['molecule_id']+'_'+r['condition']+'.json.gz'
        path=build/'complement/candidates'/name
        d=load(path)
        accepted=key_and_composition(answers[r['molecule_id']])
        # Stored keys locate candidates; recomputing the official identity judges them.
        matches=[c for c in d['raw_extra'] if c['key']==accepted[0] and key_and_composition(c['smiles'])==accepted]
        assert matches,(name,'claimed positive not reproduced')
        assert any(key_and_composition(c['smiles'])==accepted for c in d['candidates'] if c['key']==accepted[0])
        visible=set(load(build/'inputs'/name)['smiles'])
        matching_smiles={c['smiles'] for c in matches}
        traces=[t for t in d['trace'] if t['smiles'] in matching_smiles]
        assert traces
        for t in traces:
            for trace in t['traces']:
                assert all(set(keys)<=visible for keys in trace['donor_keys'])
        evidence.append({'molecule_id':r['molecule_id'],'condition':r['condition'],'group':r['group'],
                         'metric_and_composition_rejudged':True,'visible_trace_donors_only':True,
                         'candidate_payload_sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    assert len(evidence)==45
    out={'reviewed_utc':datetime.now(timezone.utc).isoformat(),'arm':'complement','positive_jobs_rejudged':len(evidence),
         'hard_positive_jobs':sum(r['group']=='would-be 3' for r in evidence),
         'coverage_sha256':hashlib.sha256((result/'coverage.json').read_bytes()).hexdigest(),
         'paired_sha256':hashlib.sha256((result/'paired.csv').read_bytes()).hexdigest(),
         'ranking_and_costs':'pending; coverage gain alone is not a score gain','rows':evidence}
    with (ROOT/'results/dn15/manager/spectra_complement_coverage_review.json').open('x') as f:
        json.dump(out,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in out.items() if k!='rows'}))


if __name__=='__main__':main()
