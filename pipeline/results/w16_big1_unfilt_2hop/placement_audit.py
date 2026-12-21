"""Read-only like-for-like MA-1A H2 + formula LLR comparison. No admissions."""
from pathlib import Path
import gzip
import json
import sys
import argparse
import time
from itertools import islice
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from pipeline.results.w16_big1_unfilt_2hop import audit as A, placement
from pipeline.results.w16_big1_unfilt_2hop.search import FORMULA_WEIGHT
from pipeline.results.w15_ma1a_lite.read_guard import ReadGuard
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

KNOWN=Path('/home/dean/mass-spec-6-513da9-ma1a-joint-rxn/build/w15_ma1a_lite/eval/ma1a_dev_scores.parquet')


def run(arm,count=0,condition='3b'):
    with gzip.open(A.HERE/f'generation_{arm}.jsonl.gz','rt') as f:
        generated=[json.loads(s) for s in (islice(f,count) if count else f)]
    mids=[r['molecule_id'] for r in generated]
    assert len(set(mids))==len(mids)
    meta=json.loads((A.SCRATCH/'baseline_meta_v2.json').read_text())
    top={mid:((mi['base_ranked_keys'][0] if mi['base_ranked_keys'] else None) if condition=='A' else
        placement.surviving_known_top1(mi['base_ranked_keys'],mi['deleted_keys'])) for mid,mi in meta.items()}
    with ReadGuard(A.HERE/f'placement_like_for_like_{arm}_read_guard.json',extra_protected=[KNOWN,A.INPUTS/'evaluation_runs']) as guard:
        pq.read_table(A.INPUTS/'dev04_cube/molecules.parquet',filters=[('is_dev04','==',True),('fold','in',A.FOLDS)])
        base=pq.read_table(A.INPUTS/'dev04_cube/base_candidates.parquet',filters=[('molecule_id','in',mids)],
            columns=['dataset','molecule_id','key','smiles','formula_key','formula_llr_fix3']).to_pandas()
        scored=pq.read_table(KNOWN,filters=[('molecule_id','in',mids)]).to_pandas()
        joined=base.merge(scored,on=['dataset','molecule_id','key'],how='inner')
        by={(r.molecule_id,r.key):r for r in joined.itertuples()}
        # Verify the cache against current T07 neutral-formula/adduct-inference CPU scoring.
        scorer=A.SubformulaRankerScorer(A.INPUTS/'w15_ma1a_joint_rxn/w15_ma1a_joint_rxn_ema.pt',device='cpu',use_amp=False)
        parity=[]
        for r in generated[:10]:
            mid=r['molecule_id']
            known_key=top[mid]
            if known_key is None or (mid,known_key) not in by:
                continue
            known=by[(mid,known_key)]
            # Canonical SMILES are read only for these ten development keys.
            sp=pq.read_table(A.DC._spectra_parquet_for(r['dataset']),filters=[('molecule_id','in',[mid])]).to_pandas().to_dict('records')
            smi=pq.read_table(A.INPUTS/'dev04_cube/base_candidates.parquet',
                filters=[('molecule_id','in',[mid]),('key','==',known_key)],columns=['smiles']).to_pylist()[0]['smiles']
            cur=scorer.score_shortlist(mol_short=np.array([0],np.int64),smiles_short=[smi],
                mol_spectra={0:sp},n_mol=1,per_candidate_formula=True,infer_missing_adduct=True)['h2'][0]
            parity.append(dict(molecule_id=mid,cached=float(known.h2),live=float(cur),abs_diff=abs(float(cur-known.h2))))
        maxdiff=max((r['abs_diff'] for r in parity),default=1e9)
        pf='old_known_cache_parity_conda.json' if condition=='A' else 'old_known_cache_parity.json'
        A.dump(A.HERE/pf,dict(parity=parity,max_abs_diff=maxdiff,
                passed=bool(len(parity)>=5 and maxdiff<1e-4),used_for_comparison=False))
        # A failed old-cache parity check cannot authorize a mixed-scale comparison.
        # Score the known side fresh with precisely the current candidate checkpoint/flags.
        lp=A.HERE/('known_top1_live.parquet' if condition=='A' else 'known_surv_top1_live.parquet')
        live=pq.read_table(lp,filters=[('is_dev04','==',True),('fold','in',A.FOLDS)]).to_pandas() if lp.exists() else pd.DataFrame()
        existing=set(live.molecule_id) if len(live) else set()
        missing=[r for r in generated if r['molecule_id'] not in existing and top[r['molecule_id']] is not None]
        bmap={(r.molecule_id,r.key):r for r in base.itertuples()}
        if missing:
            spectra={}
            for ds in sorted({r['dataset'] for r in missing}):
                ids=[r['molecule_id'] for r in missing if r['dataset']==ds]
                sp=pq.read_table(A.DC._spectra_parquet_for(ds),filters=[('molecule_id','in',ids)]).to_pandas()
                spectra.update({mid:g.to_dict('records') for mid,g in sp.groupby('molecule_id')})
            knowns=[bmap[(r['molecule_id'],top[r['molecule_id']])] for r in missing]
            sc=scorer.score_shortlist(mol_short=np.arange(len(missing),dtype=np.int64),
                smiles_short=[r.smiles for r in knowns],mol_spectra={i:spectra[r['molecule_id']] for i,r in enumerate(missing)},
                n_mol=len(missing),per_candidate_formula=True,infer_missing_adduct=True)
            fresh=pd.DataFrame([dict(dataset=r['dataset'],molecule_id=r['molecule_id'],key=k.key,
                h2=float(v),formula_llr_fix3=float(k.formula_llr_fix3),fold=r['fold'],is_dev04=True)
                for r,k,v in zip(missing,knowns,sc['h2'])])
            live=pd.concat([live,fresh],ignore_index=True)
            pq.write_table(pa.Table.from_pandas(live,preserve_index=False),lp)
        by={(r.molecule_id,r.key):r for r in live.itertuples()}
        rows=[]
        for r in generated:
            mid=r['molecule_id']
            known_key=top[mid]
            if known_key is None or (mid,known_key) not in by:
                rows.append(dict(molecule_id=mid,scored=False,reason='missing cached known top1'))
                continue
            known=by[(mid,known_key)]
            candidates=r['arms']['3']['top100']
            if not candidates or not np.isfinite(known.h2):
                rows.append(dict(molecule_id=mid,scored=False,reason='empty new pool or nonfinite known'))
                continue
            best=max(candidates,key=lambda c:placement.comparable_score(c['h2'],c['formula_llr'],FORMULA_WEIGHT))
            nscore=placement.comparable_score(best['h2'],best['formula_llr'],FORMULA_WEIGHT)
            kllr=float(np.nan_to_num(known.formula_llr_fix3,nan=0.))
            kscore=placement.comparable_score(known.h2,kllr,FORMULA_WEIGHT)
            diff=nscore-kscore
            expected=float(best['h2'])-float(known.h2)+FORMULA_WEIGHT*(best['formula_llr']-kllr)
            assert abs(diff-expected)<1e-10
            rows.append(dict(molecule_id=mid,dataset=r['dataset'],in_dev23=r['in_dev23'],scored=True,
                known_key=known_key,new_key=best['key'],known_h2=float(known.h2),new_h2=float(best['h2']),
                known_formula_llr=kllr,new_formula_llr=best['formula_llr'],formula_weight=FORMULA_WEIGHT,
                known_total=kscore,new_total=nscore,like_for_like_margin=diff,
                eligible=r['eligible'],new_is_answer=best['key'] in r['truth_keys'],admitted=False))
        output='placement_conda_diagnostic.json' if condition=='A' else f'placement_like_for_like_{arm}.json'
        A.dump(A.HERE/output,dict(known_condition=condition,old_cache_parity=parity,max_abs_old_cache_live_diff=maxdiff,
            known_scale='fresh CPU, same installed checkpoint and T07 flags as generated candidates',old_cache_used=False,
            rows=rows,scored=sum(r['scored'] for r in rows),admission_enabled=False,
            comparison=f'Condition {condition} known top1 versus new pool: same MA-1A H2 plus identical formula LLR weight',
            note='Diagnostic comparison only; no calibrated novel-versus-inDB posterior and no end-to-end reranking.'))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--arm',choices=['h1','spectral'],default='spectral')
    ap.add_argument('--count',type=int,default=0)
    ap.add_argument('--known-condition',choices=['A','3b'],default='3b')
    a=ap.parse_args()
    run(a.arm,a.count,a.known_condition)
