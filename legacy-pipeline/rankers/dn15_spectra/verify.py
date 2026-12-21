"""Verify completed evidence and replay representative actual assembly traces."""
from __future__ import annotations
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from rankers.dn15_spectra.run import BUILD,RESULTS,OLD,ARMS,read_gz,write_json,clear_caches
from rankers.dn15_spectra.generate import fragment,join,EXTRA_CAP,Evidence,ObservedSpectrum,distinct_spectra
from predict.paths import file_hash
from rankers.dn15_spectra.recovery import resolve_pinned


def main():
    from benchmark.scorer import key_and_composition
    from predict.merge import metric_key
    pin=json.loads((RESULTS/'inputs.json').read_text())
    resolved_inputs=[]
    for name,digest in pin['inputs'].items():
        actual=resolve_pinned(name,digest)
        resolved_inputs.append({'original':name,'resolved':str(actual),'sha256':digest})
    panel=OLD/'panel.json'
    panel=resolve_pinned(panel,pin['inputs'][str(panel)])
    crossfit=json.loads(panel.read_text())['cost_sources']
    for name,digest in crossfit.items():
        assert file_hash(name)==digest,name
    ctrl=pd.read_csv(RESULTS/'control/paired.csv')
    assert len(ctrl)==4901 and not ctrl.duplicated(['molecule_id','condition']).any()
    optimization=json.loads((RESULTS/'audit_optimization.json').read_text())
    assert optimization['complete_audit_objects_equal']
    assert optimization['optimized_source_sha256']==file_hash(Path(__file__).parent/'audit_hits.py')
    for arm,receipt in optimization['parity_receipts'].items():
        path=RESULTS/arm/'audit_selection_parity.json'
        assert file_hash(path)==receipt['sha256']
        parity=json.loads(path.read_text())
        assert parity['complete_audit_object_equal']
        assert parity['audit_source_sha256']==optimization['optimized_source_sha256']
        assert parity['existing_audit_sha256']==file_hash(RESULTS/arm/'positive_audit.json')
    answer=pd.read_parquet(BUILD/'evaluation.parquet').drop_duplicates('molecule_id').set_index('molecule_id').answer.to_dict()
    rec={'verifier_source_sha256':file_hash(__file__),
         'input_hashes_verified':len(pin['inputs']),'crossfit_source_hashes_verified':len(crossfit),
         'control_jobs':len(ctrl),'resolved_inputs':resolved_inputs,
         'audit_optimization_complete_object_parity_verified':True,'arms':{}}
    for arm in ARMS:
        d=pd.read_csv(RESULTS/arm/'paired.csv')
        assert len(d)==4292 and not d.duplicated(['molecule_id','condition']).any()
        assert d.nn_lib.notna().all()
        assert not (d.base_reached&~d.capped_reached).any()
        assert (d.raw_reached>=d.capped_reached).all()
        assert (d.added<=EXTRA_CAP).all()
        assert (d.n_candidates==d.base_count+d.added).all()
        assert d[d.group.eq('would-be 3')].molecule_id.nunique()==1010
        launch=json.loads((RESULTS/arm/'launch.json').read_text())
        assert launch['affinity']==[9,10,11]
        assert json.loads((RESULTS/arm/'run.json').read_text())['processes']==3
        assert file_hash(RESULTS/'DECISIONS.md')==launch['decision_sha256']
        for n,h in launch['source'].items():
            assert file_hash(Path(__file__).parent/n)==h
        traced=0; positive=0; generated_total=0
        for row in d.itertuples(index=False):
            name=f'{row.molecule_id}_{row.condition}.json.gz'
            p=read_gz(BUILD/arm/'candidates'/name)
            base=read_gz(BUILD/'control'/name)['candidates']
            actual={c['smiles']:c for c in p['candidates']}
            assert all(actual[c['smiles']]==c for c in base),'Baseline provenance changed'
            assert p['stats']['added']==row.added
            generated_total+=len(p['raw_extra'])
            # Stored keys locate possible hits; the official judge still
            # independently checks each selected structure and composition.
            if row.raw_delta or row.capped_delta:
                acc=key_and_composition(answer[row.molecule_id])
                assert any(c['key']==acc[0] and key_and_composition(c['smiles'])==acc
                           for c in p['raw_extra'])
                positive+=1
            if traced<100 and p['trace']:
                payload=read_gz(BUILD/'inputs'/name)
                visible=set(payload['smiles'])
                spectra=distinct_spectra(tuple(ObservedSpectrum(tuple(s['mz']),tuple(s['weights']),tuple(s['carriers']))
                                               for s in payload['spectra']))
                evidence=Evidence(spectra)
                for trace in p['trace']:
                    for t in trace['traces'][:1]:
                        assert all(set(donors)<=visible for donors in t['donor_keys'])
                        parts=[fragment(s) for s in t['fragments']]
                        value=join(parts,t['links'])
                        assert value is not None
                        assert metric_key(value[0])==metric_key(trace['smiles'])
                        assert abs(value[1]-payload['mass'])<=payload['mass']*5e-6
                        if arm=='loss_paths':
                            lo,hi=t['peaks']
                            assert abs(hi-lo-t['bridge_mass'])<=max(.01,(hi+lo)*1e-5)
                            spectrum=spectra[t['spectrum']]
                            assert lo in spectrum.mz and hi in spectrum.mz
                        if arm=='complement':
                            assert all(evidence.matches(m) for m in t['masses'])
                        if arm=='consensus_core':
                            assert t['supporting_spectra']==evidence.spectra_count(t['core_mass'])>=2
                    traced+=1
                    if traced>=100:break
            clear_caches()
        coverage=json.loads((RESULTS/arm/'coverage.json').read_text())
        if coverage['rank_scoring_required']:
            cost_launch=json.loads((RESULTS/arm/'cost_launch.json').read_text())
            assert cost_launch['source']==launch['source']
            assert cost_launch['decision_sha256']==launch['decision_sha256']
            assert cost_launch['affinity']==[9,10,11]
            cost_run=json.loads((RESULTS/arm/'cost_run.json').read_text())
            assert cost_run['jobs']==609 and cost_run['processes']==3
            rank_meta=json.loads((RESULTS/arm/'ranking_run.json').read_text())
            control_rank=json.loads((RESULTS/'control/ranking_run.json').read_text())
            assert rank_meta['torch_threads']==4 and rank_meta['affinity']==[9,10,11]
            assert rank_meta['scoring_source_sha256']==file_hash(Path(__file__).parent/'scoring.py')
            for key in ('model_sha256','historical_merge_params_sha256'):
                assert rank_meta[key]==control_rank[key]
            selection=json.loads((RESULTS/arm/'selection.json').read_text())
            assert selection['threshold']==.02 and selection['slots']==[2,5,10]
            audit=json.loads((RESULTS/arm/'positive_audit.json').read_text())
            assert audit['positive_jobs']==int(d.raw_delta.gt(0).sum())
            assert not audit['whole_answer_alias_in_visible_donors']
            scores=pd.read_csv(RESULTS/arm/'score_paired.csv')
            costs=pd.read_csv(RESULTS/arm/'cost_paired.csv')
            probs=pd.read_parquet(BUILD/arm/'probabilities.parquet')
            assert len(scores)==4292 and len(costs)==1549 and costs.molecule_id.nunique()==609
            assert not scores.duplicated(['molecule_id','condition']).any()
            assert not costs.duplicated(['molecule_id','group']).any()
            assert np.isfinite(probs.p).all() and probs.p.between(0,1).all()
            assert scores.loc[~scores.reached,'rr'].eq(0).all()
            assert np.allclose(scores.rr-scores.base_rr,scores.delta,atol=1e-14)
            assert np.allclose(costs.with_rr-costs.base_rr,costs.delta,atol=1e-14)
            assert np.allclose(costs.loc[costs.added.eq(0),'delta'],0,atol=1e-14)
            score_status='scored with frozen model and crossfit costs'
        else:
            assert not (RESULTS/arm/'scores.json').exists()
            score_status='not measured; full coverage null'
        rec['arms'][arm]={'jobs':len(d),'raw_novel_candidates':generated_total,'traces_reassembled':traced,
            'positive_added_jobs_rejudged':positive,'baseline_candidates_and_provenance_preserved':True,
            'raw_mechanism_metric_keys_before_baseline_overlap_removal':int(d.valid_metric_candidates.sum()),
            'raw_retained_union_metric_keys':int((d.baseline_metric_keys+d.raw_novel).sum()),
            'capped_retained_union_metric_keys':int((d.baseline_metric_keys+d.added).sum()),
            'raw_retained_union_candidate_rows':int(d.raw_candidates.sum()),
            'capped_retained_union_candidate_rows':int(d.n_candidates.sum()),
            'scoring':score_status,'paired_sha256':file_hash(RESULTS/arm/'paired.csv'),
            'coverage_sha256':file_hash(RESULTS/arm/'coverage.json')}
    rec['all_checks_passed']=True
    write_json(RESULTS/'verification.json',rec)
    print(json.dumps(rec,indent=2))


if __name__=='__main__':main()
