"""Closure audit of immutable source pins and all saved candidate artifacts.

Candidate workers receive no answers. The parent compares evaluator-only records
to the pinned historical table without computing metrics. All new stored keys are
audited for uniqueness and baseline exclusion. One fixed-hash sample per nonempty
arm/view is independently recomputed; this is not an all-key rerun.
"""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from rankers.dn15_formula import run as R, generators as G
from rankers.dn15_formula.recovered import verify as verify_inputs, resolve, ORIGINAL


@lru_cache(maxsize=None)
def git_version(path, digest):
    """Find exact bytes in reachable immutable history; never change a pin."""
    commits=subprocess.check_output(['git','log','--format=%H','HEAD','--',path],cwd=ROOT,text=True).splitlines()
    for commit in commits:
        data=subprocess.check_output(['git','show',f'{commit}:{path}'],cwd=ROOT)
        if hashlib.sha256(data).hexdigest()==digest:
            return {'commit':commit,'git_blob':subprocess.check_output(
                ['git','rev-parse',f'{commit}:{path}'],cwd=ROOT,text=True).strip(),'sha256':digest}
    raise AssertionError(f'Pinned source has no matching immutable Git blob: {path} {digest}')


def source_versions(pins):
    return {p:git_version(p,h) for p,h in pins.items()}


def verify_job(j):
    from predict.merge import metric_key
    from benchmark.scorer import key_and_composition
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    RDLogger.DisableLog('rdApp.*')
    base=R.read_gz(R.path_for(R.CONTROL,j))['base']
    base_key_rows=[metric_key(c['smiles']) for c in base]
    base_keys=set(base_key_rows)
    relatives={key:(smiles,rank) for key,smiles,rank,*_ in j['references']}
    out={}
    for arm in G.ARMS:
        payload=R.read_gz(R.path_for(arm,j))
        raw,m=payload['raw_extra'],payload['meta']
        assert payload['base']==base
        keys=[c['key'] for c in raw]
        assert all(isinstance(k,str) and len(k)==14 for k in keys)
        assert len(keys)==len(set(keys)) and not set(keys)&base_keys
        assert m['raw_new_keys']==len(raw) and m['added']==min(len(raw),G.NEW_CAP)
        assert m['base_count']==len(base) and m['n_candidates']==len(base)+m['added']
        assert m['attempts'] <= (3*G.BEAM_ATTEMPTS if arm=='formula_beam' else G.GRAPH_ATTEMPTS)
        assert m['candidate_saturated']==(len(raw)>G.NEW_CAP)
        ordering=[]
        for c in raw:
            assert abs(c['mass']-j['mass']) <= j['mass']*5e-6
            provenance=c['provenance']
            if arm=='formula_beam':
                assert not provenance
            else:
                assert provenance
                for rank,key,ops,multiplicity in provenance:
                    assert key in relatives and rank==relatives[key][1]
                    assert 1<=len(ops)<=(2 if arm=='edge_swap' else 1)
                    assert set(ops)=={arm} and multiplicity>0
            ordering.append((min((p[0] for p in provenance),default=0),G.stable(c['smiles']),c['smiles']))
        assert ordering==sorted(ordering)
        if raw:
            sample=min(raw,key=lambda c:(G.stable(c['smiles']),c['smiles']))
            key,composition=key_and_composition(sample['smiles'])
            assert key==sample['key'] and composition
            mol=Chem.MolFromSmiles(sample['smiles'])
            assert len(Chem.GetMolFrags(mol))==1
            assert not any(a.GetNumRadicalElectrons() for a in mol.GetAtoms())
            assert abs(Descriptors.ExactMolWt(mol)-sample['mass'])<1e-8
            if arm!='formula_beam':
                for _,parent,_,_ in sample['provenance']:
                    pm=Chem.MolFromSmiles(relatives[parent][0])
                    assert G.formula(pm)==G.formula(mol)
                    assert Chem.GetFormalCharge(pm)==Chem.GetFormalCharge(mol)
                    assert abs(Descriptors.ExactMolWt(pm)-j['mass'])<=j['mass']*5e-6
            else:
                assert m['parents']==0 and len(m['inferred_formulas'])<=G.FORMULA_K
        out[arm]={'views':1,'raw_new_keys':len(raw),'retained_baseline_rows':len(base),
                  'baseline_valid_key_rows':sum(k is not None for k in base_key_rows),
                  'baseline_unique_valid_keys':len(base_keys-{None}),
                  'capped_unique_valid_keys':len(base_keys-{None})+m['added'],
                  'independent_identity_samples':int(bool(raw)),
                  'artifact_sha256':R.file_hash(R.path_for(arm,j))}
    R.clear_caches()
    return out


def main():
    path=R.RESULTS/'verification.json'
    assert not path.exists()
    result={'inputs':verify_inputs(),'sources':{},'stages':{},'artifacts':{},
            'scope':'All artifacts: baseline equality, stored-key uniqueness and no baseline overlap, ordering, mass bounds, budgets, visible-parent provenance. One fixed-hash raw new candidate per nonempty arm/view: independent official key/composition, sanitization, exact mass, formula and charge preservation where applicable.',
            'source_change_note':'F1 original generation manifest is unchanged. F3 cache plumbing and the path-only recovery launcher were added separately; all three chemical generators match the same current immutable bytes. Control generation predates the unused F3 initial-width correction.',
            'answers_loaded_by_candidate_workers':False}
    import pandas as pd
    original=pd.read_parquet(resolve(ORIGINAL/'build/c3_followups/jobs.parquet')).drop(columns=['keys']).to_dict('records')
    assert R.read_gz(R.BUILD/'evaluation_inputs.json.gz')==original
    result['evaluator_inputs']={'equals_original_pinned_job_records':True,
                                'sha256':R.file_hash(R.BUILD/'evaluation_inputs.json.gz')}
    del original
    parity=json.loads((R.RESULTS/R.CONTROL/'probability_parity.json').read_text())
    assert R.file_hash(resolve(ORIGINAL/'build/c3_followups/probabilities.parquet'))==parity['prior_sha256']
    result['control_probability_parity']={**parity,'recovered_original_archive_hash_matches':True}
    for arm in (R.CONTROL,*G.ARMS):
        pins=json.loads((R.BUILD/f'{arm}_generate_source.json').read_text())
        generation=json.loads((R.RESULTS/arm/'generation.json').read_text())
        assert generation['source']==pins
        result['sources'][arm]={'generate':source_versions({f'rankers/dn15_formula/{p}':h for p,h in pins.items()})}
        features=json.loads((R.BUILD/f'{arm}_features_source.json').read_text())
        result['sources'][arm]['features']=source_versions({f'rankers/dn15_formula/{p}':h for p,h in features.items()})
        if arm!=R.CONTROL:
            assert pins['generators.py']==R.file_hash(Path(G.__file__))
            assert features['generators.py']==pins['generators.py']
            result['stages'][arm]={}
            stages=['coverage','features','rank','read']
            if (R.RESULTS/arm/'recovered_generate.json').exists():stages.insert(0,'generate')
            for stage in stages:
                receipt=json.loads((R.RESULTS/arm/f'recovered_{stage}.json').read_text())
                source_versions(receipt['source_sha256'])
                for p,h in receipt['shared_evaluator_sha256'].items():
                    assert R.file_hash(ROOT/p)==h
                    git_version(p,h)
                result['stages'][arm][stage]={'receipt_sha256':R.file_hash(R.RESULTS/arm/f'recovered_{stage}.json'),
                                            'source_and_evaluator_git_versions_match':True}
    jobs=R.read_gz(R.BUILD/'generation_inputs.json.gz')
    jobs=[{**{k:j[k] for k in ('molecule_id','condition','mass')},
           'references':[r[:3] for r in j['references']]} for j in jobs]
    start=time.time()
    totals={arm:{'views':0,'raw_new_keys':0,'retained_baseline_rows':0,'independent_identity_samples':0,
                 'baseline_valid_key_rows':0,'baseline_unique_valid_keys':0,'capped_unique_valid_keys':0} for arm in G.ARMS}
    digests={arm:hashlib.sha256() for arm in G.ARMS}
    validity=[]
    # Narrow, answer-blind worker payloads; query-local caches clear per view.
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0)),mp_context=get_context('spawn')) as pool:
        for i,rows in enumerate(pool.map(verify_job,jobs,chunksize=1),1):
            for arm,row in rows.items():
                digests[arm].update(json.dumps([jobs[i-1]['molecule_id'],jobs[i-1]['condition'],row['artifact_sha256']]).encode())
                for k in totals[arm]:totals[arm][k]+=row[k]
                validity.append({**{k:jobs[i-1][k] for k in ('molecule_id','condition')},'arm':arm,
                                 **{k:row[k] for k in ('baseline_valid_key_rows','baseline_unique_valid_keys','capped_unique_valid_keys')}})
            if i%500==0 or i==len(jobs):
                print(f'Verified {i}/{len(jobs)} views across all three arms; {time.time()-start:.1f}s',flush=True)
    result['artifacts']=totals
    result['artifact_sequence_sha256']={arm:h.hexdigest() for arm,h in digests.items()}
    result['seconds']=time.time()-start
    result['source_sha256']=R.file_hash(Path(__file__))
    result['source_git_version']=git_version(str(Path(__file__).relative_to(ROOT)),result['source_sha256'])
    validity_path=R.RESULTS/'candidate_validity.csv'
    assert not validity_path.exists()
    pd.DataFrame(validity).to_csv(validity_path,index=False)
    result['candidate_validity_sha256']=R.file_hash(validity_path)
    R.write_json(path,result)


if __name__=='__main__':
    main()
