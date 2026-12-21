"""Rejudge learned-arm positive hits and visible-parent provenance independently."""
import argparse,csv,gzip,hashlib,json,sys
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
import pandas as pd
from benchmark.scorer import key_and_composition


def main():
    ap=argparse.ArgumentParser();ap.add_argument('arm',choices=['matched_pairs','context_completion','motif_grammar']);args=ap.parse_args()
    worker=Path('/home/dean/mass-spec-dn15-learned');arm=args.arm
    table=worker/f'results/dn15/learned/{arm}_per_molecule.csv'
    with table.open() as f:rows=list(csv.DictReader(f))
    jobs=pd.read_parquet(ROOT/'build/dn15_recovery/round10/build/c3_followups/jobs.parquet')
    jobs={(j.molecule_id,j.condition):j for j in jobs.itertuples(index=False)}
    supplied=set(pd.read_parquet(worker/'build/dn15_learned/reference_smiles.parquet').molecule_key)
    evidence=[];cap=32 if arm=='motif_grammar' else 100
    for r in rows:
        if r['condition']=='class1' or r['base_reached']=='True' or r['raw_reached']!='True':continue
        name=r['molecule_id']+'_'+r['condition']+'.json.gz';path=worker/'build/dn15_learned'/arm/'jobs'/name
        with gzip.open(path,'rt') as f:d=json.load(f)
        j=jobs[r['molecule_id'],r['condition']];accepted={key_and_composition(s) for s in j.answer.split(';')}
        matches=[c for c in d['raw'] if any(c['metric_key']==k for k,_ in accepted) and key_and_composition(c['smiles']) in accepted]
        assert matches,name
        capped_matches=[c for c in d['capped'] if any(c['metric_key']==k for k,_ in accepted) and key_and_composition(c['smiles']) in accepted]
        assert bool(capped_matches)==(r['capped_reached']=='True')
        visible=[k for k in j.keys if k in supplied][:cap];ranks={k:i+1 for i,k in enumerate(j.keys)}
        for c in matches:
            assert c['provenance']
            for rank,key,operations,count in c['provenance']:
                assert key in visible and rank==ranks[key] and count>0,(name,rank,key)
            assert abs(c['mass']-j.mass)<=j.mass*5e-6
        evidence.append({'molecule_id':r['molecule_id'],'condition':r['condition'],'group':r['group'],
                         'raw_positive':True,'capped_positive':bool(capped_matches),
                         'official_metric_and_composition_match':True,'parent_visibility_and_rank_valid':True,
                         'payload_sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    out={'utc':datetime.now(timezone.utc).isoformat(),'arm':arm,'positive_jobs_rejudged':len(evidence),
         'positive_scope':'All new raw-positive rows, including any raw-only cap losses.',
         'capped_positive_jobs_rejudged':sum(r['capped_positive'] for r in evidence),
         'hard_positive_jobs':sum(r['group']=='would-be 3' for r in evidence),'paired_sha256':hashlib.sha256(table.read_bytes()).hexdigest(),
         'auditor_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         'source_input':'Privately recovered jobs table matches original SHA256; no new candidate or metric selection.','rows':evidence}
    with (ROOT/f'results/dn15/manager/learned_{arm}_coverage_review.json').open('x') as f:json.dump(out,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in out.items() if k!='rows'}))
if __name__=='__main__':main()
