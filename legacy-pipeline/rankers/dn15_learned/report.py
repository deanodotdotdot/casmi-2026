"""Immutable per-arm coverage, conditional ranking and descriptive paired uncertainty."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from benchmark.class3_radius.novelty import distribution
from predict.paths import file_hash
from rankers.dn15_learned.run import RESULTS,OLD,CONTROL,ARMS
from rankers.dn15_learned.train import dump


def paired(values):
    v=np.asarray(values,dtype=float)
    support,counts=np.unique(v,return_counts=True)
    draws=np.random.default_rng(20261107).multinomial(len(v),counts/len(v),size=4000)
    means=draws@support/len(v)
    return {'delta':float(v.mean()),'ci95':np.quantile(means,[.025,.975]).tolist(),
            'gained':int((v>1e-12).sum()),'lost':int((v < -1e-12).sum())}


def arm_report(arm):
    dest=RESULTS/f'{arm}_readings.json'
    if dest.exists():raise FileExistsError(dest)
    d=pd.read_csv(RESULTS/f'{arm}_per_molecule.csv')
    nv=pd.read_csv(RESULTS/'novelty.csv')
    baseline=pd.read_csv(OLD/'class3_per_molecule.csv')
    baseline=baseline[baseline.arm.eq(CONTROL)]
    scores_path=RESULTS/f'{arm}_class3_scores.csv'
    scores=pd.read_csv(scores_path) if scores_path.exists() else None
    trigger=bool(((d.raw_reached|d.capped_reached)&~d.base_reached&d.condition.ne('class1')).any())
    if trigger and scores is None:raise RuntimeError('New reach requires frozen ranking and costs before the final arm report')
    out={'arm':arm,'conditions':{},'costs':{},'scored':scores is not None,'follow_through_trigger':trigger,
         'report_source_sha256':file_hash(Path(__file__)),
         'interpretation':'adaptive DEV evidence; coverage is not score; no confirmation/final/CASMI metric read',
         'bootstrap':{'replicates':4000,'seed':20261107,'method':'paired empirical multinomial','selection_adjusted':False,'round_arms':15},
         'budgets':{'baseline_max_rows':300,'new_metric_keys':1200,'raw_smiles_limit':4800,'attempts':20000},
         'radius_limit':'depth-1000 spectral retrieval post-filter; newly eligible deeper references may be missing',
         'per_molecule_sha256':file_hash(RESULTS/f'{arm}_per_molecule.csv'),
         'score_note':'Frozen channel and published insertion rule measured.' if scores is not None else 'No added reach: score and insertion cost were not measured.'}
    for condition in ('exact','r0.7'):
        out['conditions'][condition]={}
        for group in ('all','would-be A','would-be B','would-be 3'):
            t=d[d.condition.eq(condition)]
            n=nv[nv.condition.eq(condition)]
            b=baseline[baseline.condition.eq(condition)]
            if group!='all':t=t[t.group.eq(group)];n=n[n.group.eq(group)];b=b[b.group.eq(group)]
            assert len(t)==len(n)==len(b)
            raw_delta=t.raw_reached.astype(int)-t.base_reached.astype(int)
            cap_delta=t.capped_reached.astype(int)-t.base_reached.astype(int)
            counts={column:{'total':int(t[column].sum()),'mean':float(t[column].mean()),
                             'median':float(t[column].median()),'p90':float(t[column].quantile(.9)),
                             'p99':float(t[column].quantile(.99)),'max':int(t[column].max())}
                    for column in ('raw_candidates','n_candidates','raw_valid_keys','capped_valid_keys','raw_new','added')}
            g={'n':len(t),'baseline_reach':int(t.base_reached.sum()),'raw_reach':int(t.raw_reached.sum()),
               'capped_reach':int(t.capped_reached.sum()),'raw_paired':paired(raw_delta),'capped_paired':paired(cap_delta),
               'baseline_answers_retained':int((t.base_reached&t.capped_reached).sum()),
               'baseline_rows_retained':int(t.baseline_rows_retained.sum()),'invalid_candidates':int(t.invalid_candidates.sum()),
               'queries_with_candidates':int(t.n_candidates.gt(0).sum()),'queries_with_new_candidates':int(t.added.gt(0).sum()),
               'counts':counts,'cap_saturated_queries':int(t.cap_saturated.sum()),'search_saturated_queries':int(t.search_saturated.sum()),
               'attempt_saturated_queries':int(t.attempt_saturated.sum()),'attempts_total':int(t.attempts.sum()),
               'sanitized_products_total':int(t.sanitized.sum()),'mass_valid_total':int(t.mass_valid.sum()),
               'generation_worker_elapsed_seconds':float(t.seconds.sum()),'generation_median_seconds':float(t.seconds.median()),
               'nn_lib':distribution(n.nn_lib),'nn_lib_quantiles':{str(q):float(n.nn_lib.quantile(q)) for q in (0,.1,.25,.5,.75,.9,1)},
               'postfilter_truncated_20':int(n.truncated_20.sum()),'baseline_mrr':float(b.rr.mean()),'score':None}
            if scores is not None:
                sc=scores[scores.condition.eq(condition)]
                if group!='all':sc=sc[sc.group.eq(group)]
                assert len(sc)==len(t)
                g['score']={'mrr':float(sc.rr.mean()),'paired':paired(sc.rr-sc.base_rr)}
            out['conditions'][condition][group]=g
    if scores is not None:
        costs=pd.read_csv(RESULTS/f'{arm}_cost_scores.csv')
        assert costs.molecule_id.nunique()==609
        for group,t in costs.groupby('group'):
            out['costs'][group]={'n':len(t),'pool_mrr':float(t.pool_rr.mean()),'baseline_mrr':float(t.base_rr.mean()),
                'mrr':float(t.with_rr.mean()),'paired':paired(t.delta),'versus_pool':paired(t.delta_pool),
                'insertion_share':float(t.inserted.gt(0).mean())}
    clean_ids=set((RESULTS/'encoder_alias_clean_dev_ids.txt').read_text().splitlines())
    out['encoder_exposure']={'note':'Frozen final30 ranking may have seen benchmark aliases as negatives; full-panel scores are exposure-affected. Generation is independent of this encoder.',
        'subset_scope':'Conservative alias-negative exposure screen only, not a complete encoder-training audit.',
        'clean_ids_sha256':file_hash(RESULTS/'encoder_alias_clean_dev_ids.txt'),'conditions':{},'costs':{}}
    for condition in ('exact','r0.7'):
        out['encoder_exposure']['conditions'][condition]={}
        for group in ('all','would-be A','would-be B','would-be 3'):
            clean=d[d.condition.eq(condition)&d.molecule_id.isin(clean_ids)]
            novelty_clean=nv[nv.condition.eq(condition)&nv.molecule_id.isin(clean_ids)]
            if group!='all':clean=clean[clean.group.eq(group)];novelty_clean=novelty_clean[novelty_clean.group.eq(group)]
            item={'n':len(clean),'raw_paired':paired(clean.raw_reached.astype(int)-clean.base_reached.astype(int)),
                  'capped_paired':paired(clean.capped_reached.astype(int)-clean.base_reached.astype(int)),
                  'nn_lib':distribution(novelty_clean.nn_lib),'score':None}
            if scores is not None:
                subset=scores[scores.condition.eq(condition)&scores.molecule_id.isin(clean_ids)]
                if group!='all':subset=subset[subset.group.eq(group)]
                item['score']={'mrr':float(subset.rr.mean()),'paired':paired(subset.rr-subset.base_rr)}
            out['encoder_exposure']['conditions'][condition][group]=item
    if scores is not None:
        for group,t in costs[costs.molecule_id.isin(clean_ids)].groupby('group'):
            out['encoder_exposure']['costs'][group]={'n':len(t),'mrr':float(t.with_rr.mean()),
                'paired':paired(t.delta),'versus_pool':paired(t.delta_pool)}
    paired_table=d[d.condition.ne('class1')].copy()
    base_columns=baseline[['molecule_id','condition','rr']].rename(columns={'rr':'baseline_rr'})
    paired_table=paired_table.merge(base_columns,on=['molecule_id','condition'],validate='one_to_one')
    if scores is not None:
        paired_table=paired_table.merge(scores[['molecule_id','condition','rr','slot']],on=['molecule_id','condition'],validate='one_to_one')
        paired_table['rr_delta']=paired_table.rr-paired_table.baseline_rr
    else:
        paired_table['rr']=np.nan;paired_table['slot']=np.nan;paired_table['rr_delta']=np.nan
    paired_table['score_measured']=scores is not None
    paired_path=RESULTS/f'{arm}_paired.csv'
    if paired_path.exists():raise FileExistsError(paired_path)
    paired_table.to_csv(paired_path,index=False)
    out['paired_table_sha256']=file_hash(paired_path)
    dump(dest,out)
    lines=[f'# {arm}', '', 'Adaptive DEV experiment. '+out['score_note'], '',
           'Control: frozen round10 mass_feasible; full 2,146 DEV molecules, hard proxy n=1,010. '
           'All baseline rows preserved, plus a separate 1,200-new-key budget. '
           'Radius .7 retains the depth-1000 post-filter approximation. '
           'Intervals are descriptive, paired, unadjusted for 15-arm selection. Frozen final30 ranking inherits possible alias-negative exposure; the JSON also reports the fixed 2,125-ID alias-clean subset, including all 1,010 hard IDs.', '',
           '| Condition | Group | n | Control reach | Raw / capped reach | New capped [95% reach-rate interval] | New-candidate queries | Δ MRR |',
           '|---|---|---:|---:|---:|---|---:|---:|']
    for condition,groups in out['conditions'].items():
        for group,g in groups.items():
            c=g['capped_paired'];score=g['score']
            interval=f"{c['delta']:+.6f} [{c['ci95'][0]:+.6f}, {c['ci95'][1]:+.6f}]"
            delta=f"{score['paired']['delta']:+.6f}" if score else 'unmeasured'
            lines.append(f"| {condition} | {group} | {g['n']} | {g['baseline_reach']} | {g['raw_reach']} / {g['capped_reach']} | {c['gained']} ({interval}) | {g['queries_with_new_candidates']} | {delta} |")
    lines+=['',f'[Full reading]({arm}_readings.json), [paired per-molecule table]({arm}_paired.csv), [generation coverage]({arm}_per_molecule.csv), '
            '[fixed decisions](DECISIONS.md), [training audit](training_primary100000.json), [novelty rows](novelty.csv).', '',
            'The JSON includes full nn_lib bins/quantiles for every set, valid-key counts, invalid candidates, '
            'candidate-count distributions, search/cap saturation and runtime. Source corpus contains no measured-library identity '
            'and no frozen benchmark/alias identity; per-query parents use the existing visibility masks. '
            'No public-board projection; differences below the 0.03 public noise floor do not establish superiority.','']
    if out['costs']:
        lines+=['| Cost group | n | Δ MRR vs control [95%] |', '|---|---:|---:|']
        for group,cost in out['costs'].items():
            c=cost['paired'];lines.append(f"| {group} | {cost['n']} | {c['delta']:+.6f} [{c['ci95'][0]:+.6f}, {c['ci95'][1]:+.6f}] |")
        lines+=['','Cost groups overlap and must not be added. Costs use held-out crossfit2 predictions, not v20 in-sample outputs.','']
    (RESULTS/f'{arm}.md').write_text('\n'.join(lines))
    print(json.dumps({'arm':arm,'reach_gains':{c:out['conditions'][c]['all']['capped_paired']['gained'] for c in out['conditions']},
                      'hard_gains':{c:out['conditions'][c]['would-be 3']['capped_paired']['gained'] for c in out['conditions']},'scored':out['scored']},indent=2))


def final_report():
    out=[json.loads((RESULTS/f'{arm}_readings.json').read_text()) for arm in ARMS]
    dest=RESULTS/'README.md'
    if dest.exists():raise FileExistsError(dest)
    summary=[]
    for r in out:
        e,v=[r['conditions'][c]['all'] for c in ('exact','r0.7')]
        he,hv=[r['conditions'][c]['would-be 3'] for c in ('exact','r0.7')]
        summary.append({'arm':r['arm'],'new_exact_raw':e['raw_paired']['gained'],'new_radius_raw':v['raw_paired']['gained'],
            'new_exact_capped':e['capped_paired']['gained'],'new_radius_capped':v['capped_paired']['gained'],
            'hard_exact_capped':he['capped_paired']['gained'],'hard_radius_capped':hv['capped_paired']['gained'],
            'exact_mrr_delta':e['score']['paired']['delta'] if e['score'] else None,
            'radius_mrr_delta':v['score']['paired']['delta'] if v['score'] else None,
            'worst_incremental_cost':min(x['paired']['delta'] for x in r['costs'].values()) if r['costs'] else None,
            'scored':r['scored']})
    pd.DataFrame(summary).to_csv(RESULTS/'summary.csv',index=False)
    lines=['# DN15 learned structural completion', '',
           'Three preregistered, executed structure-only learned proposals: matched-pair transfer, attachment-context completion, '
           'and scaffold-conditioned two-site motif composition. [Decisions](DECISIONS.md), [summary](summary.csv), '
           '[corpus audit](training_primary100000.json), [verification](verification.json), '
           '[immutable source audit](source_verification.json), [full test results](full_tests_final.json).', '',
           'Full adaptive DEV panel: 2,146 molecules, including 1,010 harder would-be-3. '
           'Baseline is frozen round10 mass_feasible, exact/radius MRR 0.05079/0.03001. '
           'All control candidates were retained, with up to 1,200 additional keys per arm. '
           'Coverage and score are separate; unmeasured cells reflect the preregistered no-new-reach stopping rule.', '',
           '| Arm | Added exact / radius reach | Added hard exact / radius | Δ exact / radius MRR | Worst insertion-cost Δ |',
           '|---|---:|---:|---:|---:|']
    for r in summary:
        score=f"{r['exact_mrr_delta']:+.6f} / {r['radius_mrr_delta']:+.6f}" if r['scored'] else 'unmeasured'
        cost=f"{r['worst_incremental_cost']:+.6f}" if r['scored'] else 'unmeasured'
        lines.append(f"| [{r['arm']}]({r['arm']}.md) | {r['new_exact_capped']} / {r['new_radius_capped']} | {r['hard_exact_capped']} / {r['hard_radius_capped']} | {score} | {cost} |")
    lines+=['','Each arm has an immutable paired table and full raw/capped reach, validity, count/budget/runtime, A/B/hard '
            'and nn_lib distributions. Radius t=.7 uses depth-1000 post-filtered visible references. '
            'The structure corpus excludes all measured-library identities as well as frozen benchmark/alias/final identities. '
            'It supplies fitted counts, never whole hidden donors. No final-slice, CASMI or confirmation metric was read.', '',
            'Frozen final30 ranking inherits possible alias-negative exposure; each reading additionally reports the fixed 2,125-ID alias-clean subset. Generation is independent of that encoder. The 4,000-replicate intervals are descriptive and unadjusted for 15-arm selection. '
            'The harder synthetic proxy is not representative of all unknown natural products. '
            'No production or Kaggle change is implied; no public-board projection. '
            'The public noise floor is 0.03, and a smaller public-score change does not establish superiority.','']
    training=json.loads((RESULTS/'training_primary100000.json').read_text())
    control_run=json.loads((RESULTS/f'{CONTROL}_generation_run.json').read_text())
    lines += [f"Shared clean corpus fit: {training['kept_unique']:,} unique structures; {training['seconds']:.1f} seconds elapsed. "
              f"Control generation: {control_run['seconds']:.1f} seconds, with counts/reach reproduced for all 4,901 jobs. "
              'All workers ran on CPUs 6,7,8; no GPU or external compute job was used.', '',
              '| Arm | Full-panel generation elapsed seconds |', '|---|---:|']
    for arm in ARMS:
        runtime=json.loads((RESULTS/f'{arm}_generation_run.json').read_text())
        lines.append(f"| {arm} | {runtime['seconds']:.1f} |")
    lines += ['', 'Context-completion elapsed time includes a 443.332-second manager scheduling pause, followed by '
              'resumption of the same processes. Per-query times spanning the pause also include elapsed waiting; these '
              'are not CPU-time measurements. See [runtime disclosure](runtime_notes.md).', '',
              'The raw-search ceiling uses accumulated plus provisional current-parent SMILES counts before merging '
              'their overlap. It therefore can stop below 4,800 distinct SMILES; `search_saturated` does not imply '
              'that 4,800 distinct structures were searched. This is more conservative than the distinct-budget wording '
              'in the original decision. The implementation was retained for all three arms, without tuning. '
              '[Budget accounting](budget_accounting.json) reports early raw stops and new-key cap underfill; '
              '[pre-L2-read disclosure](raw_budget_accounting_note.json) preserves the distinction.', '']
    lines += ['', 'Preserved pre-read failures: [ID-comment preflight](training_preflight_failure.json) and '
              '[unsupported generic scaffold](training_scaffold_failure.json). The latter uses the declared coarse-context backoff; '
              'the 100k corpus was re-extracted under new pins without reusing failed-attempt checkpoints. '
              'Neither failure is counted as one of the three completed experiments; the 25k resource fallback was not invoked.', '',
              'The external historical worktree disappeared during L1 generation. The [failed coverage stage](round10_disappearance_failure.json) '
              'and [path recovery](history_recovery_v1.json) are preserved. Only original-hash-verified private copies are read through '
              'the [read-only resolver](../../../rankers/dn15_learned/recovered.py); the generator/scorer source bytes, logical input pins '
              'and experimental settings were unchanged. Missing historical inputs were not silently replaced or reblessed.', '',
              'The immutable decision retains the scout’s then-active worktree link. After manager integration, '
              'the shared literature record is [results/dn15/literature/README.md](../literature/README.md).', '']
    dest.write_text('\n'.join(lines))
    print(pd.DataFrame(summary).to_string(index=False))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--arm',choices=ARMS)
    args=ap.parse_args()
    if args.arm:arm_report(args.arm)
    else:final_report()
if __name__=='__main__':main()
