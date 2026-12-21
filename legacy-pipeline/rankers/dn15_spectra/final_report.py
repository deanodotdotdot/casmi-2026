"""Summarize the three completed fixed reads without selecting another candidate."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import json
from datetime import datetime
import pandas as pd
from rankers.dn15_spectra.run import RESULTS,ARMS,write_json


def main():
    records=[]; trials=[]
    validation=json.loads((RESULTS/'validation.json').read_text())
    pause=json.loads((RESULTS/'scheduling_pause.json').read_text())
    resume=json.loads((RESULTS/'scheduling_resume.json').read_text())
    paused_seconds=(datetime.fromisoformat(resume['utc'])-datetime.fromisoformat(pause['utc'])).total_seconds()
    assert paused_seconds>0
    for arm in ARMS:
        d=pd.read_csv(RESULTS/arm/'paired.csv')
        coverage=json.loads((RESULTS/arm/'coverage.json').read_text())
        runtime=json.loads((RESULTS/arm/'run.json').read_text())
        scored=coverage['rank_scoring_required']
        scores=json.loads((RESULTS/arm/'scores.json').read_text()) if scored else None
        trials.append({'arm':arm,'coverage':coverage,'scoring':scores,'generation':runtime,
            'manager_scheduling_pause_seconds':paused_seconds if arm=='consensus_core' else 0,
            'elapsed_excluding_manager_pause_seconds':runtime['seconds']-(paused_seconds if arm=='consensus_core' else 0)})
        for condition in ('exact','r0.7'):
            for group in ('all','would-be A','would-be B','would-be 3'):
                t=d[d.condition.eq(condition)&(True if group=='all' else d.group.eq(group))]
                records.append({'arm':arm,'condition':condition,'group':group,'n':len(t),
                    'raw_mechanism_unique_metric_keys_before_overlap_removal':int(t.valid_metric_candidates.sum()),
                    'raw_extra_metric_keys_after_overlap_removal':int(t.raw_novel.sum()),
                    'capped_extra_metric_keys':int(t.added.sum()),
                    'raw_retained_union_metric_keys':int((t.baseline_metric_keys+t.raw_novel).sum()),
                    'capped_retained_union_metric_keys':int((t.baseline_metric_keys+t.added).sum()),
                    'raw_retained_union_candidate_rows':int(t.raw_candidates.sum()),
                    'capped_retained_union_candidate_rows':int(t.n_candidates.sum()),
                    'baseline_queries_with_candidates':int(t.base_count.gt(0).sum()),
                    'raw_retained_union_queries_with_candidates':int(t.raw_candidates.gt(0).sum()),
                    'capped_retained_union_queries_with_candidates':int(t.n_candidates.gt(0).sum()),
                    'raw_new_query_coverage':int(t.raw_novel.gt(0).sum()),
                    'new_query_coverage':int(t.added.gt(0).sum()),
                    'queries_with_two_distinct_spectra':int(t.spectra.ge(2).sum()),
                    'queries_with_supported_fragments':int(t.supported_fragments.gt(0).sum()),
                    'attempts':int(t.attempts.sum()),'valid_assembly_attempts':int(t.valid_assemblies.sum()),
                    'search_truncated_queries':int(t.search_saturated.sum()),
                    'intermediate_truncated_queries':int(t.intermediate_saturated.sum()),
                    'output_truncated_queries':int(t.output_saturated.sum()),
                    'at_1200_extra_keys':int(t.added.eq(1200).sum()),
                    'max_extra_keys':int(t.added.max()),'max_candidate_rows':int(t.n_candidates.max()),
                    'mean_candidate_rows':float(t.n_candidates.mean()),
                    'one_port_vocabulary_truncated_queries':int(t.one_uncapped.gt(2400).sum()),
                    'two_port_vocabulary_truncated_queries':int(t.two_uncapped.gt(2400).sum()),
                    'visible_deep_references_below80':int(t.visible_deep.lt(80).sum()),
                    'generation_worker_wall_seconds':float(t.generation_s.sum()),
                    'per_job_wall_seconds_median':float(t.generation_s.median()),
                    'per_job_wall_seconds_p95':float(t.generation_s.quantile(.95)),
                    'per_job_wall_seconds_max':float(t.generation_s.max())})
    counts=pd.DataFrame(records)
    path=RESULTS/'candidate_counts.csv'
    if path.exists():raise FileExistsError(path)
    counts.to_csv(path,index=False)
    write_json(RESULTS/'summary.json',{'trials':trials,'count_semantics':'Key counts are summed per molecule-condition job, not globally deduplicated across queries.',
        'readings':'adaptive DEV; 4000 molecule bootstrap replicates, seed 20261107; unadjusted for 15-arm selection',
        'champion':'pool-only v20 has structural class3 reach zero; its in-sample fit is not the comparator',
        'control':'frozen round10 mass_feasible; count/reach/feature/probability/selection parity reproduced',
        'gpu_spend_usd':0,'final_or_casmi_read':False})
    lines=['# DN15: spectrum-supported structure assembly','',
        'Three predeclared mechanisms completed on 2,146 DEV molecules under exact class3 and radius 0.7, including 1,010 harder would-be-3 molecules. '+
        'Each preserves the frozen mass-feasible baseline and adds at most 1,200 new metric keys. '+
        'Decisions and settings were committed before the first comparative read ([DECISIONS.md](DECISIONS.md)).','',
        '| Arm | Added reach, exact / radius | Added hard reach, exact / radius | Δ MRR, exact / radius | Hard Δ MRR, exact / radius | Worst incremental cost | Generation elapsed minutes |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for trial in trials:
        arm=trial['arm'];c=trial['coverage']['conditions'];s=trial['scoring']
        reach=[c[x]['all']['capped_paired']['gained'] for x in ('exact','r0.7')]
        hard=[c[x]['would-be 3']['capped_paired']['gained'] for x in ('exact','r0.7')]
        delta=' / '.join(f"{s['class3'][x]['all']['paired']['delta']:+.6f}" for x in ('exact','r0.7')) if s else 'not measured'
        hard_delta=' / '.join(f"{s['class3'][x]['would-be 3']['paired']['delta']:+.6f}" for x in ('exact','r0.7')) if s else 'not measured'
        cost=f"{min(v['incremental']['delta'] for v in s['costs'].values()):+.6f}" if s else 'not measured'
        timing=f"{trial['generation']['seconds']/60:.2f}"
        if trial['manager_scheduling_pause_seconds']:
            timing+=f" ({trial['elapsed_excluding_manager_pause_seconds']/60:.2f} excluding pause)"
        lines.append(f"| [{arm}]({arm}/coverage.json) | {reach[0]} / {reach[1]} | {hard[0]} / {hard[1]} | {delta} | {hard_delta} | {cost} | {timing} |")
    lines += ['',
        'Coverage is official competition metric-key **and** heavy-composition reach, before insertion. A coverage gain is not a score gain. '+
        'The separate paired tables retain raw/capped reach and all baseline answers. Completed coverage-null arms do not run expensive scoring.','',
        'Neutral-loss paths produce the largest hard coverage gain among these three arms, but their full-panel and hard MRR intervals include zero and A scores regress. '+
        'Complementary fragments yield smaller coverage gains and positive MRR point estimates with an insertion-cost tradeoff. '+
        'Consensus cores add coverage while reducing full-panel MRR. None of these outcomes establishes a production improvement.','',
        'Frozen control exact/radius MRR is **0.050792 / 0.030009**. All 4,901 candidate counts/reach, 1,680 feature tables, 154,642 probabilities '+
        '(maximum difference zero), 4,292 class3 ranks and 1,549 overlapping cost rows were reproduced. '+
        '[Control evidence](control/parity.json), [probability parity](control/ranking_run.json), [selection parity](control/selection.json). '+
        '[CSV numerical note](control/cost_numerical_note.json) preserves the original microscopic CSV roundoff; integer ranks and insertion counts are identical. '+
        'Arm cost deltas use reciprocal values of the published integer ranks.','',
        'Costs use the 609 held-out crossfit2 molecules and threshold .02, slots 2/5/10. '+
        'The five cost groups overlap and must not be added. Torch retains the four-thread numerical pin within affinity 9–11. '+
        'The expanded lists recompute candidate-count and within-list rank/z/gap features for retained baseline structures. '+
        'Model weights and the selection rule remain frozen, while individual baseline probabilities can change. '+
        'Positive incremental cost deltas can therefore reflect fewer insertions and smaller penalties relative to mass_feasible '+
        '([S2 diagnostic](loss_paths/scoring_context_diagnostic.json), [field-label clarification](loss_paths/scoring_context_diagnostic_note.json)). '+
        'No new training, weights, source ingestion, GPU job, shared serving change, push or Kaggle submission was made.','',
        '## Counts, budgets and mechanism verification','',
        '[candidate_counts.csv](candidate_counts.csv) separates raw mechanism keys before removing baseline overlaps, novel extra keys, '+
        'raw/capped retained union keys, and candidate rows. Counts are summed across query jobs, not globally unique structures. '+
        '`coverage.json`\'s legacy field `valid_candidates` means raw mechanism metric keys **before** baseline-overlap removal. '+
        'The full baseline is preserved before allocating the independent 1,200-key addition budget; new mechanisms do not fill only spare old capacity.','',
        '[verification.json](verification.json) checks source/input pins, candidate preservation, official identities, budgets and reconstructed actual assembly traces. '+
        'Positive-hit audits additionally rejudge every gain and exclude whole-answer aliases from its visible donors. '+
        'S2 has two raw-only A condition rows and S3 has one raw-only B radius row whose full traces were not retained because trace storage follows the output cap; '+
        'their audit covers official identity/composition and visible donor/anchor provenance, while stored capped-hit traces are reconstructed. '+
        'A later audit-only trace-lookup optimization reproduced the complete immutable S1 and S2 audit objects exactly; '+
        'official identity/composition and donor checks remain unchanged ([source and parity receipts](audit_optimization.json)). '+
        'Runtime is descriptive elapsed wall time within affinity 9–11; earlier stages sometimes shared that affinity. '+
        'S3 elapsed time includes a manager-imposed scheduling pause after its concurrent launch exceeded the three-worker limit. '+
        'The same processes resumed with unchanged budgets and checkpoints. In-flight worker durations also include the pause; these are not CPU-time measurements. '+
        '[Pause record](scheduling_pause.json), [resume record](scheduling_resume.json).','',
        'The external round10 worktree disappeared during S2 generation. Private prepared inputs and completed control/S1 evidence survived. '+
        'Subsequent stages use a separate path resolver that rejects any bytes not matching the original hashes; generation source and candidate settings remain unchanged. '+
        '[Dependency-loss record](round10_dependency_disappearance.json), [recovery preflight](path_recovery_preflight.json), [complete historical input recovery](path_recovery_complete.json), '+
        'and per-stage recovery manifests preserve the path substitution. The final verification lists every resolved input.','',
        '## Paired evidence and novelty','']
    for trial in trials:
        arm=trial['arm']
        lines.append(f"- **{arm}**: [paired coverage rows]({arm}/paired.csv), [coverage and bootstrap intervals]({arm}/coverage.json), [run]({arm}/run.json)."+
                     (f" [score rows]({arm}/score_paired.csv), [cost rows]({arm}/cost_paired.csv), [scores/intervals and alias-screened subset]({arm}/scores.json), [positive audit]({arm}/positive_audit.json)." if trial['scoring'] else ' MRR and insertion cost were not measured.'))
    lines += ['', '| Arm / group | Raw added reach, exact / radius | Capped added reach, exact / radius | Exact Δ MRR [95% interval] | Radius Δ MRR [95% interval] |',
              '|---|---:|---:|---:|---:|']
    for trial in trials:
        for group in ('would-be A','would-be B','would-be 3'):
            c=trial['coverage']['conditions'];s=trial['scoring']
            raw=' / '.join(str(c[x][group]['raw_paired']['gained']) for x in ('exact','r0.7'))
            cap=' / '.join(str(c[x][group]['capped_paired']['gained']) for x in ('exact','r0.7'))
            metrics=[]
            for cond in ('exact','r0.7'):
                if s:
                    p=s['class3'][cond][group]['paired']
                    metrics.append(f"{p['delta']:+.6f} [{p['ci95'][0]:+.6f}, {p['ci95'][1]:+.6f}]")
                else:metrics.append('not measured')
            lines.append(f"| {trial['arm']} / {group} | {raw} | {cap} | {metrics[0]} | {metrics[1]} |")
    lines += ['', '| Condition / group | n | Baseline reach | nn_lib bins [0,.3), [.3,.5), [.5,.7), [.7,.85), [.85,1] | Median nn_lib |',
              '|---|---:|---:|---|---:|']
    cov=trials[0]['coverage']['conditions']
    bins=['[0, 0.3)','[0.3, 0.5)','[0.5, 0.7)','[0.7, 0.85)','[0.85, 1.0]']
    for cond,groups in cov.items():
        for group,g in groups.items():
            n=g['nn_lib'];dist=' / '.join(f'{100*n[b]:.2f}%' for b in bins)
            lines.append(f"| {cond} / {group} | {g['n']} | {g['baseline_reach']} | {dist} | {n['median']:.4f} |")
    lines += ['',
        'These same cohorts and nn_lib distributions apply to every arm. Each paired coverage CSV also carries every molecule\'s exact nn_lib value. '+
        'Radius retrieval retains the documented **depth1000 post-filter approximation**: hiding close references can reveal eligible references that this finite retrieval did not retain. '+
        'Counts of visible lists below 80 references and vocabulary/search/output truncation are reported separately.','',
        '## Validation','',validation['summary'],'',
        '[Validation record](validation.json), [full-suite output](full_tests.log), [targeted output](targeted_recovery_tests.log).','',
        *validation['limitations'],'',
        '## Limits and interpretation','',
        'All results are adaptive DEV evidence. The 4,000-replicate paired intervals are descriptive and unadjusted for the user\'s 15-arm round and prior adaptive work. '+
        'The hard proxy includes synthetic conjugate series and is not a representative set of unknown natural products. '+
        'The construction grammar is limited to neutral visible donors, acyclic single-bond cuts, the declared fragment budgets and simple ion/H-shift assignments; it does not model general rearrangements.','',
        'S3 eligibility is limited on the hard proxy: only 195 of 1,010 molecules have at least two distinct usable spectra. '+
        'Supported cores occur for 122 hard queries in each mask, while only 46 exact / 48 radius jobs receive new candidates. '+
        'These are full-run generation counts, not a selected subset metric or a relaxed consensus experiment.','',
        'Generation is independent of learned encoders. Frozen scoring inherits possible benchmark-alias negative exposure in the historical encoder. '+
        'Scored arms report both the full panel and the predeclared conservative 2,125-ID alias-screened subset (all 1,010 hard molecules remain). '+
        'That screen addresses one known exposure route, not complete training-provenance clearance. New attachment sequences use truthful anchor derivations and the frozen unknown-operation prior; their probability calibration is untested. '+
        '[Model provenance](model_provenance.json), [input audit](inputs.json), [discovery and primary sources](DISCOVERY.md).','',
        'A future serving experiment would need a manager-owned adapter that passes cleaned query spectra and adduct hypotheses into candidate generation: '+
        'the current shared `Channel.candidates` / `Generator.generate` APIs do not carry them. '+
        'It would also need the independent new-key budget and truthful multi-piece provenance preserved through that adapter. '+
        'This work changes no shared interface. Any new calibration or training must use clean grouped exclusions and separate evidence.','',
        'No final-slice, CASMI or confirmation-panel metric was read. No public-board score is projected; under repository policy a public-score difference below 0.03 does not establish superiority. '+
        'Keep the research evidence separate from a production promotion decision. [Final status and commits](STATUS.md).','']
    path=RESULTS/'README.md'
    if path.exists():raise FileExistsError(path)
    path.write_text('\n'.join(lines))


if __name__=='__main__':main()
