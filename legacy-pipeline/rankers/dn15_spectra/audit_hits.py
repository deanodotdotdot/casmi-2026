"""Post-read correctness/provenance audit; never changes a candidate or setting."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import argparse
import json
import time
import pandas as pd
from predict.paths import file_hash
from rankers.dn15_spectra.run import BUILD,RESULTS,read_gz,write_json,clear_caches
from rankers.dn15_spectra.generate import MAX_REFERENCES,fragment,join


def main(arm, compare_existing=False):
    from benchmark.scorer import key_and_composition
    from predict.merge import metric_key
    from predict.class3.channel import relatives_of
    d=pd.read_csv(RESULTS/arm/'paired.csv')
    positive=d[d.raw_delta.gt(0)]
    answers=pd.read_parquet(BUILD/'evaluation.parquet').drop_duplicates('molecule_id').set_index('molecule_id').answer.to_dict()
    rows=[]
    started=time.time()
    for r in positive.itertuples(index=False):
        name=f'{r.molecule_id}_{r.condition}.json.gz'
        safe=read_gz(BUILD/'inputs'/name)
        out=read_gz(BUILD/arm/'candidates'/name)
        accepted=key_and_composition(answers[r.molecule_id])
        refs=relatives_of(safe['analogues'],safe['smiles'].get,MAX_REFERENCES)
        assert all(metric_key(ref.smiles)!=accepted[0] for ref in refs),'Answer alias present as a whole donor'
        hits=[c for c in out['raw_extra'] if c['key']==accepted[0] and key_and_composition(c['smiles'])==accepted]
        assert hits
        hit_keys={c['key'] for c in hits}
        # The generator already computed these exact metric keys. SMILES only
        # locates the corresponding raw record; it is never the acceptance judge.
        raw_keys={c['smiles']:c['key'] for c in out['raw_extra']}
        assert all(t['smiles'] in raw_keys for t in out['trace'])
        traces=[t for t in out['trace'] if raw_keys[t['smiles']] in hit_keys]
        assert bool(traces)==bool(r.capped_delta),'Capped positive trace missing or cap status disagrees'
        for t in traces:
            for derivation in t['traces']:
                built=join([fragment(s) for s in derivation['fragments']],derivation['links'])
                assert built is not None and key_and_composition(built[0])==accepted
        rows.append({'molecule_id':r.molecule_id,'condition':r.condition,'group':r.group,'metric_key':accepted[0],
                     'visible_donors_checked':len(refs),'whole_answer_donor':False,'raw_hits':len(hits),
                     'capped_positive_trace_count':len(traces)})
        clear_caches()
    result={'positive_jobs':len(rows),'official_identity_and_composition_rejudged':True,
        'whole_answer_alias_in_visible_donors':False,'rows':rows,'purpose':'post-read verification only; no generation or ranking change'}
    previous=RESULTS/arm/'positive_audit.json'
    if compare_existing:
        assert result==json.loads(previous.read_text()),'Audit output changed'
        write_json(RESULTS/arm/'audit_selection_parity.json',{'rows':len(rows),'complete_audit_object_equal':True,
            'existing_audit_sha256':file_hash(previous),'audit_source_sha256':file_hash(__file__),
            'seconds':time.time()-started,'change':'Reuse stored official keys only to locate traces; accepted raw hits and reconstructed products still pass official key plus composition. No candidate or score change.'})
    else:
        write_json(previous,result)
    print(f'{arm}: independently rejudged {len(rows)} added-positive jobs and excluded whole-answer aliases from their donors',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('arm');ap.add_argument('--compare-existing',action='store_true')
    args=ap.parse_args();main(args.arm,args.compare_existing)
