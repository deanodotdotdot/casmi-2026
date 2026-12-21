"""Summarize fixed DN15 trials; no candidate selection or tuning."""
from __future__ import annotations
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from benchmark.class3_radius.novelty import distribution
from predict.paths import file_hash
from rankers.dn15_formula.run import RESULTS, OLD, CONTROL, write_json
from rankers.dn15_formula.generators import ARMS
from rankers.dn15_formula.recovered import resolve

OLD=resolve(OLD)


def paired(values):
    v=np.asarray(values,float)
    support,n=np.unique(v,return_counts=True)
    draws=np.random.default_rng(20261107).multinomial(len(v),n/len(v),size=4000)
    means=draws@support/len(v)
    return {'delta':float(v.mean()),'ci95':np.quantile(means,[.025,.975]).tolist(),
            'gained':int((v>1e-12).sum()),'lost':int((v < -1e-12).sum())}


def main():
    out=RESULTS/'readings.json'
    if out.exists():
        raise FileExistsError(out)
    panel=json.loads((RESULTS/'panel.json').read_text())
    for path,h in {**panel['inputs'],**panel['reused_results']}.items():
        assert file_hash(resolve(path))==h,path
    assert file_hash(RESULTS/'DECISIONS.md')==panel['decision_sha256']
    novelty=pd.read_csv(OLD/'novelty.csv')
    verification=json.loads((RESULTS/'verification.json').read_text())
    assert file_hash(RESULTS/'candidate_validity.csv')==verification['candidate_validity_sha256']
    validity=pd.read_csv(RESULTS/'candidate_validity.csv')
    clean_ids=set(Path('/home/dean/mass-spec-dn15-manager/results/dn15/manager/encoder_alias_clean_dev_ids.txt').read_text().splitlines())
    # Preserve the full empirical distributions, not just bins/medians.
    novelty.to_csv(RESULTS/'novelty.csv',index=False)
    result={'arms':{},'adaptive_dev':True,'final_slice_metric_read':False,'casmi_read':False,
            'bootstrap':{'replicates':4000,'seed':20261107,'multiple_comparison_adjustment':False,
                         'scope':'descriptive; 15-arm round and prior adaptive DEV selection'},
            'radius_limitation':'depth1000 retrieval, evaluator-owned radius t=.7 post-filter; no exhaustive retrieval claim',
            'control':'frozen round10 mass_feasible, v20 pool-only class3 reach structurally zero',
            'nn_lib':{}}
    for (cond,group),nv in novelty.groupby(['condition','group']):
        result['nn_lib'].setdefault(cond,{})[group]=distribution(nv.nn_lib)
    for cond,nv in novelty.groupby('condition'):
        result['nn_lib'][cond]['all']=distribution(nv.nn_lib)
    summary=[]
    for arm in ARMS:
        gen=pd.read_csv(RESULTS/arm/'paired.csv')
        gen=gen.merge(validity[validity.arm.eq(arm)].drop(columns=['arm']),
                      on=['molecule_id','condition'],how='left',validate='one_to_one')
        assert gen.capped_unique_valid_keys.notna().all()
        scores=pd.read_csv(RESULTS/arm/'class3_scores.csv')
        cost=pd.read_csv(RESULTS/arm/'costs.csv')
        assert len(gen)==4901 and len(scores)==4292
        assert not gen.duplicated(['molecule_id','condition']).any()
        assert (gen.retained_baseline_answer==gen.base_reached).all()
        assert not (gen.base_reached & ~gen.reached).any()
        assert (gen.n_candidates==gen.base_count+gen.added).all()
        assert gen.added.le(768).all()
        assert gen.attempts.le(18000 if arm=='formula_beam' else 4096).all()
        assert np.allclose(scores.rr-scores.base_rr,scores.delta,atol=1e-14)
        assert scores.loc[~scores.reached,'rr'].eq(0).all()
        assert np.allclose(cost.with_rr-cost.base_rr,cost.delta,atol=1e-14)
        per=gen.merge(scores[['molecule_id','condition','rr','base_rr','delta']],on=['molecule_id','condition'],how='left',validate='one_to_one')
        per=per.merge(novelty[['molecule_id','condition','nn_lib']],on=['molecule_id','condition'],how='left',validate='one_to_one')
        assert per.loc[per.condition.ne('class1'),'nn_lib'].notna().all()
        # One paired per-molecule table per arm includes raw/capped coverage and scores.
        per.to_csv(RESULTS/arm/'per_molecule.csv',index=False)
        reading={'coverage':{},'scores':{},'costs':{},'encoder_alias_clean_subset':{'scores':{},'costs':{}},
                 'generation':json.loads((RESULTS/arm/'generation.json').read_text()),
                 'ranking':json.loads((RESULTS/arm/'ranking.json').read_text()),
                 'feature_timing':json.loads((RESULTS/arm/'features.json').read_text())}
        for cond in ('exact','r0.7'):
            reading['coverage'][cond]={}
            reading['scores'][cond]={}
            for group in ('all','would-be A','would-be B','would-be 3'):
                t=per[per.condition.eq(cond)]
                if group!='all':
                    t=t[t.group.eq(group)]
                reading['coverage'][cond][group]={
                    'n':len(t),'base_reach':int(t.base_reached.sum()),'raw_reach':int(t.raw_reached.sum()),
                    'capped_reach':int(t.reached.sum()),'new_raw_reach':int(t.new_raw_reach.sum()),
                    'new_capped_reach':int(t.new_capped_reach.sum()),'retained_baseline_answers':int(t.retained_baseline_answer.sum()),
                    'raw_delta':paired(t.raw_reached.astype(float)-t.base_reached.astype(float)),
                    'capped_delta':paired(t.reached.astype(float)-t.base_reached.astype(float)),
                    'queries_with_candidates':int(t.n_candidates.gt(0).sum()),'queries_with_new_candidates':int(t.added.gt(0).sum()),
                    'queries_with_valid_metric_keys':int(t.capped_unique_valid_keys.gt(0).sum()),
                    'baseline_valid_key_rows':int(t.baseline_valid_key_rows.sum()),
                    'baseline_unique_valid_keys':int(t.baseline_unique_valid_keys.sum()),
                    'baseline_invalid_key_rows':int((t.base_count-t.baseline_valid_key_rows).sum()),
                    'baseline_duplicate_key_rows':int((t.baseline_valid_key_rows-t.baseline_unique_valid_keys).sum()),
                    'total_capped_unique_valid_keys':int(t.capped_unique_valid_keys.sum()),
                    'queries_with_eligible_parents':int(t.parents.gt(0).sum()),
                    'logical_attempted_proposals':int(t.attempts.sum()),
                    'executed_attempted_proposals':int(t.loc[~t.formula_cache_hit,'attempts'].sum()) if 'formula_cache_hit' in t else int(t.attempts.sum()),
                    'raw_valid_smiles':int(t.raw_valid_smiles.sum()),'raw_valid_new_metric_keys':int(t.raw_new_keys.sum()),
                    'new_candidates_kept':int(t.added.sum()),'invalid_keys':int(t.invalid_keys.sum()),
                    'candidate_count_mean':float(t.n_candidates.mean()),'candidate_count_max':int(t.n_candidates.max()),
                    'candidate_cap_exceeded_queries':int(t.candidate_saturated.sum()),
                    'candidate_budget_full_queries':int(t.added.ge(768).sum()),
                    'search_budget_reached_queries':int(t.search_saturated.sum()),
                    'query_only_cache_hits':int(t['formula_cache_hit'].sum()) if 'formula_cache_hit' in t else 0,
                    'formula_available_queries':int(t.formula_reached_evaluation_only.sum()),
                    'formula_metric_note':'Answer formula checked by evaluator only after generation; never used for inference or selection.',
                    'summed_generation_seconds':float(t.generation_s.sum()),
                    'generation_seconds_quantiles':{str(q):float(t.generation_s.quantile(q)) for q in (0,.5,.9,.95,.99,1)},
                    'nn_lib':result['nn_lib'][cond][group]}
                reading['scores'][cond][group]={'n':len(t),'base_mrr':float(t.base_rr.mean()),'mrr':float(t.rr.mean()),
                                                 'comparison':paired(t.delta),
                                                 'conditional_mrr_reached':float(t.loc[t.reached,'rr'].mean()) if t.reached.any() else None}
                clean=t[t.molecule_id.isin(clean_ids)]
                reading['encoder_alias_clean_subset']['scores'].setdefault(cond,{})[group]={
                    'n':len(clean),'base_mrr':float(clean.base_rr.mean()),'mrr':float(clean.rr.mean()),'comparison':paired(clean.delta),
                    'nn_lib':distribution(novelty.loc[novelty.condition.eq(cond) & novelty.molecule_id.isin(set(clean.molecule_id)),'nn_lib'])}
        for group,t in cost.groupby('group'):
            reading['costs'][group]={'n':len(t),'base_mrr':float(t.base_rr.mean()),'mrr':float(t.with_rr.mean()),
                                      'comparison':paired(t.delta),'versus_pool_only':paired(t.delta_pool),
                                      'insertion_share':float(t.inserted.gt(0).mean())}
            clean=t[t.molecule_id.isin(clean_ids)]
            reading['encoder_alias_clean_subset']['costs'][group]={'n':len(clean),'base_mrr':float(clean.base_rr.mean()),
                'mrr':float(clean.with_rr.mean()),'comparison':paired(clean.delta),'versus_pool_only':paired(clean.delta_pool)}
        result['arms'][arm]=reading
        write_json(RESULTS/arm/'result.json',reading)
        e,r=[reading['coverage'][c]['all'] for c in ('exact','r0.7')]
        he,hr=[reading['coverage'][c]['would-be 3'] for c in ('exact','r0.7')]
        se,sr=[reading['scores'][c]['all']['comparison']['delta'] for c in ('exact','r0.7')]
        hse,hsr=[reading['scores'][c]['would-be 3']['comparison']['delta'] for c in ('exact','r0.7')]
        summary.append({'arm':arm,'exact_new_raw':e['new_raw_reach'],'radius_new_raw':r['new_raw_reach'],
                        'exact_new_capped':e['new_capped_reach'],'radius_new_capped':r['new_capped_reach'],
                        'hard_exact_new_raw':he['new_raw_reach'],'hard_radius_new_raw':hr['new_raw_reach'],
                        'hard_exact_new_capped':he['new_capped_reach'],'hard_radius_new_capped':hr['new_capped_reach'],
                        'exact_mrr_delta':se,'radius_mrr_delta':sr,'hard_exact_mrr_delta':hse,'hard_radius_mrr_delta':hsr,
                        'worst_incremental_cost':min(x['comparison']['delta'] for x in reading['costs'].values())})
    write_json(out,result)
    pd.DataFrame(summary).to_csv(RESULTS/'summary.csv',index=False)
    lines=['# DN15 formula/topology reconstruction','','Three fixed trials completed on 2,146 DEV molecules under exact and radius t=.7 masks, including 1,010 harder would-be-3 molecules. All are adaptive DEV evidence.','',
           'See [decisions](DECISIONS.md), [full readings](readings.json), [summary](summary.csv), and [full nn_lib observations](novelty.csv). The round10 control is reproduced before interpretation; v20 full-fit results are not an out-of-sample baseline.','',
           'Arrows show raw answer reach → retained reach after the fixed cap.','',
           '| Arm | New exact / radius reach (raw → retained) | Hard new exact / radius reach (raw → retained) | Δ exact / radius MRR | Worst cost Δ |',
           '|---|---:|---:|---:|---:|']
    for s in summary:
        lines.append(f"| {s['arm']} | {s['exact_new_raw']} → {s['exact_new_capped']} / {s['radius_new_raw']} → {s['radius_new_capped']} | {s['hard_exact_new_raw']} → {s['hard_exact_new_capped']} / {s['hard_radius_new_raw']} → {s['hard_radius_new_capped']} | {s['exact_mrr_delta']:+.6f} / {s['radius_mrr_delta']:+.6f} | {s['worst_incremental_cost']:+.6f} |")
    lines+=['','F1/F2 use the frozen channel. F3 has no parent provenance and uses the preregistered compatible `frag2_weighted` ranking: an uncalibrated explained-intensity score, not a channel probability. Threshold .02 and slots 2/5/10 remain fixed. Coverage gains and score gains are separate.','',
            'All baseline candidates are retained, with 768 separately reserved new metric-key slots. Search is incomplete: F1/F2 restrict visible same-mass seeds and proposals; F3 restricts formula elements, top-3 formulas, primitive vocabulary, beam width/depth/expansions and cannot fuse new rings. Radius uses the historical depth1000 post-filter approximation.','',
            'F3 reuses identical parent-free products across visibility masks using only observed mass and spectra. Reports distinguish logical per-view search attempts from executed cache-miss attempts; recorded generation times include actual cache reuse.','',
            'Costs use 609 held-out crossfit2 molecules across five overlapping groups; do not add their counts. The frozen final30 encoder has an inherited possible benchmark-alias negative-exposure caveat. Generation is independent of it. Full-panel ranking is descriptive; the separately pinned manager alias-clean subset has paired ranking/cost results in each result JSON. This subset addresses that specific audit, not all possible exposure.','',
            'Paired intervals use 4,000 replicates, seed 20261107, and are descriptive and unadjusted for the 15-arm round. No final-slice, CASMI or confirmation-panel metrics were read. No public-board projection is made. The public-board noise floor is .03.','']
    (RESULTS/'README.md').write_text('\n'.join(lines))
    def interval(x):
        return f"{x['delta']:+.6f} [{x['ci95'][0]:+.6f}, {x['ci95'][1]:+.6f}]"
    tables=['# Paired coverage and scores','','4,000 paired bootstrap replicates; descriptive, unadjusted for the 15-arm round. All baseline answers are retained.','',
            '| Arm | Mask | Population | n | Baseline reach | Raw / capped reach | New raw / capped | Capped reach Δ [95% CI] |',
            '|---|---|---|---:|---:|---:|---:|---|']
    for arm,a in result['arms'].items():
        for cond,groups in a['coverage'].items():
            for group,x in groups.items():
                tables.append(f"| {arm} | {cond} | {group} | {x['n']} | {x['base_reach']} | {x['raw_reach']} / {x['capped_reach']} | {x['new_raw_reach']} / {x['new_capped_reach']} | {interval(x['capped_delta'])} |")
    tables+=['','| Arm | Mask | Population | MRR | MRR Δ [95% CI] | Gained / lost |',
             '|---|---|---|---:|---|---:|']
    for arm,a in result['arms'].items():
        for cond,groups in a['scores'].items():
            for group,x in groups.items():
                p=x['comparison']
                tables.append(f"| {arm} | {cond} | {group} | {x['mrr']:.6f} | {interval(p)} | {p['gained']} / {p['lost']} |")
    tables+=['','| Arm | Mask | Population | New candidate queries | Valid new keys (raw / capped) | Cap exceeded / search budget reached | Summed generation seconds |',
             '|---|---|---|---:|---:|---:|---:|']
    for arm,a in result['arms'].items():
        for cond,groups in a['coverage'].items():
            for group,x in groups.items():
                tables.append(f"| {arm} | {cond} | {group} | {x['queries_with_new_candidates']} | {x['raw_valid_new_metric_keys']} / {x['new_candidates_kept']} | {x['candidate_cap_exceeded_queries']} / {x['search_budget_reached_queries']} | {x['summed_generation_seconds']:.1f} |")
    tables+=['','| Arm | Cost group | n | Δ vs mass control [95% CI] | Δ vs pool-only [95% CI] |',
             '|---|---|---:|---|---|']
    for arm,a in result['arms'].items():
        for group,x in a['costs'].items():
            tables.append(f"| {arm} | {group} | {x['n']} | {interval(x['comparison'])} | {interval(x['versus_pool_only'])} |")
    tables+=['','The independently pinned conservative encoder-alias subset has all paired ranking and cost intervals in each arm result JSON. Its 2,125 DEV IDs exclude 21 would-be-A IDs; the hard group is unchanged.','']
    (RESULTS/'tables.md').write_text('\n'.join(tables))
    bins=('[0, 0.3)','[0.3, 0.5)','[0.5, 0.7)','[0.7, 0.85)','[0.85, 1.0]')
    nv=['# Visible-library novelty','','All arms share the same evaluator-owned masks. [Full empirical observations](novelty.csv) preserve each nn_lib value. Radius is the depth1000 post-filter approximation.','',
        '| Mask | Population | n | Median | '+' | '.join(bins)+' |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for cond,groups in result['nn_lib'].items():
        for group,x in groups.items():
            nv.append(f"| {cond} | {group} | {x['n']} | {x['median']:.4f} | "+' | '.join(f'{x[b]:.2%}' for b in bins)+' |')
    (RESULTS/'novelty.md').write_text('\n'.join(nv)+'\n')
    print(pd.DataFrame(summary).to_string(index=False))


if __name__=='__main__':
    main()
