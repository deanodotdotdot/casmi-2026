"""Independent final integrity checks of corpus exclusions, labels, controls and deterministic candidates."""
from __future__ import annotations
import hashlib
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from predict.paths import file_hash
from rankers.dn15_learned.run import BUILD,RESULTS,PREVIOUS,OLD,CONTROL,ARMS,read_gzip,tasks,job_path,candidate_records,as_candidates
from rankers.dn15_learned.model import Model
from rankers.dn15_learned.generate import propose,augment
from rankers.dn15_learned.train import dump,exclusions


def verify_labels(arm,answers):
    from benchmark.scorer import key_and_composition,split_guesses
    positive=set();negative=[]
    paths=sorted((BUILD/arm/'jobs').glob('*.json.gz'))
    # Predetermined sample of job IDs, independent of answers, for negative rejudging.
    sample=set(sorted(paths,key=lambda p:hashlib.sha256(('20261107:'+p.stem).encode()).digest())[:100])
    for path in paths:
        mid=path.name.removesuffix('.json.gz').rsplit('_',1)[0]
        accepted={key_and_composition(s) for s in split_guesses(answers[mid])}
        d=read_gzip(path)
        for row in d['raw']:
            cached=(row['metric_key'],row['composition'])
            if cached in accepted:positive.add((mid,row['smiles'],cached))
        if path in sample:
            rows=sorted(d['capped'],key=lambda r:hashlib.sha256(r['smiles'].encode()).digest())
            for row in rows[:10]:
                if (row['metric_key'],row['composition']) not in accepted:negative.append((mid,row['smiles'],(row['metric_key'],row['composition'])))
    for expected,rows in ((True,positive),(False,negative)):
        for mid,s,cached in rows:
            actual=key_and_composition(s)
            assert actual==cached
            accepted={key_and_composition(a) for a in split_guesses(answers[mid])}
            assert (actual in accepted)==expected
    return {'all_raw_positive_labels_rejudged':len(positive),'fixed_sample_negatives_rejudged':len(negative)}


def deterministic_jobs():
    from predict.class3.channel import relatives_of
    modelpath=Path(json.loads((RESULTS/'training_primary100000.json').read_text())['model_path'])
    model=Model(read_gzip(modelpath))
    table=pd.read_parquet(BUILD/'reference_smiles.parquet')
    smiles=dict(zip(table.molecule_key,table.smiles))
    chosen=sorted(list(tasks()),key=lambda t:hashlib.sha256(('20261107:'+t[0]['molecule_id']+t[0]['condition']).encode()).digest())[:3]
    counts={}
    for arm in ARMS:
        n=0
        for job,an in chosen:
            old=read_gzip(job_path(arm,job['molecule_id'],job['condition']))
            base_rows=read_gzip(job_path(CONTROL,job['molecule_id'],job['condition']))['capped']
            base=as_candidates(base_rows)
            for c,r in zip(base,base_rows):c.key=r['metric_key']
            extra,stats=propose(arm,job['mass'],relatives_of(an,smiles.get,len(an)),model)
            raw,cap,meta=augment(base,extra)
            identities={r['smiles']:(r['metric_key'],r['composition']) for r in base_rows}
            identities.update({p.candidate.smiles:(p.key,p.composition) for p in extra})
            assert json.loads(json.dumps(candidate_records(raw,identities)))==old['raw']
            assert json.loads(json.dumps(candidate_records(cap,identities)))==old['capped']
            for k,v in stats.items():assert old['stats'][k]==v,(arm,k)
            for k,v in meta.items():assert old['stats'][k]==v,(arm,k)
            n+=1
        counts[arm]=n
    return counts


def main():
    output=RESULTS/'verification.json'
    if output.exists():raise FileExistsError(output)
    panel=json.loads((RESULTS/'panel.json').read_text())
    for p,digest in panel['pins'].items():assert file_hash(p)==digest,p
    for p,digest in panel['cost_sources'].items():assert file_hash(p)==digest,p
    assert file_hash(RESULTS/'DECISIONS.md')==panel['decision_sha256']
    assert file_hash(BUILD/'query_inputs.parquet')==panel['query_inputs_sha256']
    assert file_hash(BUILD/'reference_smiles.parquet')==panel['reference_smiles_sha256']
    inputs=pd.read_parquet(BUILD/'query_inputs.parquet')
    assert list(inputs.columns)==['molecule_id','condition','mass','n_spectra','keys']
    train=json.loads((RESULTS/'training_primary100000.json').read_text())
    assert file_hash(train['model_path'])==train['model_sha256']
    assert file_hash(train['source'])==train['source_sha256']
    keypath=Path(train['model_path']).parent/'keys.parquet'
    assert file_hash(keypath)==train['keys_sha256']
    keys=pd.read_parquet(keypath)
    excluded,audit=exclusions()
    assert audit==train['exclusion_audit']
    assert not set(keys.key)&excluded and not set(keys.own)&excluded
    assert keys.key.is_unique and len(keys)==train['kept_unique']
    genbase=pd.read_csv(OLD/'generation.csv')
    genbase=genbase[genbase.arm.eq(CONTROL)][['molecule_id','condition','n_candidates','reached']]
    answers=pd.read_parquet(PREVIOUS/'build/c3_followups/jobs.parquet',columns=['molecule_id','answer']).drop_duplicates('molecule_id').set_index('molecule_id').answer.to_dict()
    arms={}
    for arm in ARMS:
        d=pd.read_csv(RESULTS/f'{arm}_per_molecule.csv')
        assert len(d)==4901 and not d.duplicated(['molecule_id','condition']).any()
        assert (d.groupby('condition').size().to_dict()=={'class1':609,'exact':2146,'r0.7':2146})
        assert d.n_candidates.le(1500).all() and d.added.le(1200).all()
        assert not (d.base_reached&~d.capped_reached).any()
        assert d.baseline_rows_retained.eq(d.base_count).all()
        merged=d.merge(genbase,on=['molecule_id','condition'],validate='one_to_one',suffixes=('','_old'))
        assert np.array_equal(merged.base_count,merged.n_candidates_old)
        assert np.array_equal(merged.base_reached,merged.reached)
        reading=json.loads((RESULTS/f'{arm}_readings.json').read_text())
        trigger=bool(((d.raw_reached|d.capped_reached)&~d.base_reached&d.condition.ne('class1')).any())
        assert trigger==reading['follow_through_trigger']
        if trigger:assert reading['scored']
        if reading['scored']:
            c3=pd.read_csv(RESULTS/f'{arm}_class3_scores.csv')
            cost=pd.read_csv(RESULTS/f'{arm}_cost_scores.csv')
            assert len(c3)==4292 and c3.rr.isin([0.,.1,.2,.5]).all()
            assert c3.loc[~c3.capped_reached,'rr'].eq(0).all()
            assert cost.molecule_id.nunique()==609 and not cost.duplicated(['molecule_id','group']).any()
            assert np.allclose(cost.with_rr-cost.base_rr,cost.delta,atol=1e-14)
            assert np.allclose(cost.with_rr-cost.pool_rr,cost.delta_pool,atol=1e-14)
            from rankers.class3.common import shifted
            assert np.array_equal([shifted(r.base_rank,r.inserted,(2,5,10)) for r in cost.itertuples(index=False)],cost.with_rank)
        arms[arm]={'generation_rows':len(d),'control_parity':len(merged),'scored':reading['scored'],**verify_labels(arm,answers)}
        print(f'Verified labels and row counts: {arm}',flush=True)
    deterministic=deterministic_jobs()
    output_files=[p for p in RESULTS.iterdir() if p.suffix in ('.csv','.json') and p.name!='verification.json']
    result={'all_checks_passed':True,'arms':arms,'deterministic_full_panel_jobs_regenerated':deterministic,
            'verification_source_sha256':file_hash(Path(__file__)),
            'input_hashes_rechecked':len(panel['pins'])+3,'training_unique_keys':len(keys),'training_exclusion_overlap':0,
            'crossfit_cost_source_hashes_rechecked':len(panel['cost_sources']),
            'training_source_model_key_table_and_exclusion_hashes_rechecked':True,
            'generation_inputs_answer_blind':True,'query_reference_masks':'pinned evaluator exact/radius keys; query/twin audit in panel.json',
            'final_slice_metric_read':False,'casmi_read':False,'encoder_exposure_caveat':'Full-panel frozen scores inherit possible alias-negative exposure; fixed 2125-ID subset reported.',
            'output_sha256':{p.name:file_hash(p) for p in sorted(output_files)}}
    dump(output,result)
    print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
