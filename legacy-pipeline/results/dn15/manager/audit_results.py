"""Independently aggregate completed DN15 per-molecule evidence; no new metric reads.

Reads completed reports, or a formula arm's completed selection receipt while its
family report is still pending. Final mode requires every descriptive report.
Original reports/CSVs remain immutable. Use --worktrees during supervision.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
GROUPS = {'all': 2146, 'would-be A': 894, 'would-be B': 242, 'would-be 3': 1010}
CAPS = {'assembly': 1000, 'formula': 768, 'learned': 1200, 'spectra': 1200, 'search': 600}
RANKING_METHODS = {
    'assembly': 'Frozen channel with undefined assembly provenance features missing; within-list features recomputed.',
    'formula': 'Frozen channel with real visible-parent provenance and unknown-operation prior; within-list features recomputed.',
    'learned': 'Frozen channel with real visible-parent substitution/completion provenance and unknown-operation prior; within-list features recomputed.',
    'spectra': 'Frozen channel with real visible-anchor assembly provenance; within-list features recomputed.',
    'search': 'Frozen channel with missing-feature routing for search candidates; historical baseline probabilities retained where archived; no new encoder calls.',
}
# Exact tracked copies survive deletion of the historical worktree.
OLD = ROOT/'results/c3_followups'


def read_csv(p):
    with p.open(newline='') as f:
        return list(csv.DictReader(f))


def truth(v):
    assert str(v) in ('True', 'False', 'true', 'false', '0', '1'), repr(v)
    return str(v) in ('True', 'true', '1')


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def mean(rows, field):
    return sum(float(r[field]) for r in rows) / len(rows)


def paths(f, arm):
    if f == 'assembly':
        return (f'{arm}/coverage.json', f'{arm}/paired_coverage.csv', f'{arm}/paired_scores.csv', f'{arm}/paired_costs.csv')
    if f == 'formula':
        return (f'{arm}/result.json', f'{arm}/paired.csv', f'{arm}/class3_scores.csv', f'{arm}/costs.csv')
    if f == 'learned':
        return (f'{arm}_readings.json', f'{arm}_per_molecule.csv', f'{arm}_class3_scores.csv', f'{arm}_cost_scores.csv')
    if f == 'spectra':
        return (f'{arm}/coverage.json', f'{arm}/paired.csv', f'{arm}/score_paired.csv', f'{arm}/cost_paired.csv')
    return (f'{arm}_report.json', f'{arm}_paired.csv', f'{arm}_scored.csv', f'{arm}_cost.csv')


def runtimes(folder, family, arm):
    """Keep original elapsed measurements, without inventing an end-to-end total."""
    specifications = {
        'assembly': [(f'{arm}/generation_run.json', 'generation', 'seconds_this_launch'),
                     (f'{arm}/feature_run.json', 'features', 'seconds'),
                     (f'{arm}/ranking_run.json', 'ranking', 'seconds')],
        'formula': [(f'{arm}/generation.json', 'generation', 'seconds'),
                    (f'{arm}/features.json', 'features', 'seconds'),
                    (f'{arm}/ranking.json', 'ranking', 'seconds')],
        'learned': [(f'{arm}_generation_run.json', 'generation', 'seconds'),
                    (f'{arm}_features_run.json', 'features', 'seconds'),
                    (f'{arm}_ranking_run.json', 'ranking', 'seconds')],
        'spectra': [(f'{arm}/run.json', 'generation', 'seconds'),
                    (f'{arm}/cost_run.json', 'class1_generation', 'seconds'),
                    (f'{arm}/feature_run.json', 'features', 'seconds'),
                    (f'{arm}/ranking_run.json', 'ranking', 'seconds')],
        'search': [(f'{arm}_execution.json', 'generation', 'seconds'),
                   (f'{arm}_ranking.json', 'features_and_ranking', 'seconds')],
    }
    phases, evidence = {}, []
    for relative, stage, field in specifications[family]:
        path = folder / relative
        data = json.loads(path.read_text())
        assert float(data[field]) >= 0
        phases[stage] = {'elapsed_seconds': data[field], 'original_field': field,
                         'source': str(path.relative_to(folder.parents[2]))}
        if stage in ('generation', 'class1_generation'):
            expected = 609 if stage == 'class1_generation' else 4292 if family == 'spectra' else 4901
            assert data['jobs'] == expected
            phases[stage]['jobs'] = expected
            if 'new_jobs' in data:
                phases[stage]['new_jobs_this_launch'] = data['new_jobs']
        evidence.append(path)
    pause = None
    if family == 'learned' and arm == 'context_completion':
        pause = folder / 'context_completion_scheduling_resume.json'
    elif family == 'spectra' and arm == 'consensus_core':
        pause = folder / 'scheduling_resume.json'
    if pause:
        seconds = json.loads(pause.read_text())['pause_seconds']
        assert 0 <= seconds <= phases['generation']['elapsed_seconds']
        phases['generation']['included_scheduling_pause_seconds'] = seconds
        phases['generation']['elapsed_excluding_recorded_pause_seconds'] = phases['generation']['elapsed_seconds'] - seconds
        evidence.append(pause)
    return {'phases': phases, 'scope': 'Original stage wall times, not CPU time or end-to-end cost. '
            'Shared fitting/control preparation, failed attempts, audits and tests are excluded. '
            'Recorded scheduling pauses remain in original generation times and are separately disclosed. '
            'Every worker retained its three-core affinity; numerical model thread settings were unchanged.'}, evidence


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--worktrees', action='store_true')
    ap.add_argument('--output', required=True)
    ap.add_argument('--final', action='store_true', help='Require all fifteen complete; refuse overwriting an existing output.')
    args = ap.parse_args()
    plan = json.loads((ROOT/'results/dn15/manager/experiment_plan.json').read_text())
    assert digest(OLD/'class3_per_molecule.csv') == '5e4380f55268ab31d7138fcb70e201ca057ee7d657ef094b441745913e3fb7d5'
    assert digest(OLD/'cost_per_molecule.csv') == '2b31422a982540cf52676f63fcf84d0cf6137a5ce1206b0c1c4568d15d095b7c'
    baseline = [r for r in read_csv(OLD/'class3_per_molecule.csv') if r['arm'] == 'mass_feasible']
    base = {(r['molecule_id'], r['condition']): r for r in baseline}
    assert len(base) == len(baseline) == 4292
    clean = set((ROOT/'results/dn15/manager/encoder_alias_clean_dev_ids.txt').read_text().split())
    assert len(clean) == 2125
    oldcost = [r for r in read_csv(OLD/'cost_per_molecule.csv') if r['arm'] == 'mass_feasible']
    cost_index = {(r['molecule_id'], r['group']): r for r in oldcost}
    assert len({r['molecule_id'] for r in oldcost}) == 609
    rows = []
    for family in plan['records']:
        f = family['family']
        root = ROOT.with_name('mass-spec-dn15-'+f) if args.worktrees else ROOT
        folder = root/'results/dn15'/f
        assert digest(root/family['decision_path']) == family['decision_sha256_at_review']
        integration = None
        if args.final:
            integration = json.loads((ROOT/f'results/dn15/manager/{f}_integration_review.json').read_text())
            assert integration['receipt_state'] == 'completed' and integration['all_receipt_hashes_match']
        for arm in family['arms']:
            item = {'family': f, 'arm': arm, 'status': 'pending', 'new_key_cap': CAPS[f],
                    'decision_commit': family['decision_commit'], 'metrics': None, 'costs': None,
                    'ranking_method': RANKING_METHODS[f], 'selection_slots': [2, 5, 10],
                    'selection_cutoff': 0.02, 'cutoff_semantics': 'Frozen channel probability; calibration on generated candidates is unvalidated.'}
            if f == 'formula' and arm == 'formula_beam':
                item['ranking_method'] = ('Preregistered frag2_weighted spectral support ranks the retained control plus new beam products '
                                          'where additions exist; unchanged lists reuse control. Generation and ranking change together.')
                item['cutoff_semantics'] = 'Uncalibrated spectral evidence share, not an answer probability.'
            rows.append(item)
            report, genfile, scorefile, costfile = [folder/p for p in paths(f, arm)]
            # Formula writes its descriptive reports together after all three
            # trials, but the completed read receipt already seals each arm's
            # full score and cost tables. Count executed follow-through honestly.
            if f == 'formula' and not args.final and not report.exists() and (folder/arm/'reading.json').exists():
                report = folder/arm/'reading.json'
                item['worker_descriptive_report_pending'] = True
            if not report.exists():
                if genfile.exists(): item['status'] = 'coverage_complete_reading_or_followthrough_pending'
                continue
            data = read_csv(genfile)
            expected = 4292 if f == 'spectra' else 4901
            assert len(data) == expected, (arm, 'generation rows', len(data))
            idx = {(r['molecule_id'], r['condition']): r for r in data}
            assert len(idx) == expected
            c3 = [r for r in data if r['condition'] != 'class1']
            assert {(r['molecule_id'], r['condition']) for r in c3} == set(base)
            capfield = 'capped_reached' if 'capped_reached' in data[0] else 'reached'
            trigger = f in ('formula', 'search')
            for r in data:
                b, raw, capped = (truth(r[k]) for k in ('base_reached', 'raw_reached', capfield))
                assert not (b and not capped) and not (capped and not raw), (arm, r['molecule_id'])
                assert 0 <= int(r['added']) <= CAPS[f]
                if r['condition'] != 'class1':
                    old = base[r['molecule_id'], r['condition']]
                    assert b == truth(old['reached']) and r['group'] == old['group']
                    trigger |= raw and not b
            item['ranking_required'] = bool(trigger)
            if trigger and not (scorefile.exists() and costfile.exists()):
                item['status'] = 'coverage_complete_followthrough_pending'
                continue
            # For scored arms, wait for final score summary, avoiding partial CSV writes.
            if f in ('assembly', 'spectra') and trigger and not (folder/arm/'scores.json').exists():
                item['status'] = 'coverage_complete_followthrough_pending'
                continue
            scores = read_csv(scorefile) if trigger else []
            sc = {(r['molecule_id'], r['condition']): r for r in scores}
            if trigger:
                assert len(scores) == len(sc) == 4292 and set(sc) == set(base)
                for k, s in sc.items():
                    rr = float(s['rr'])
                    assert any(abs(rr-x) < 1e-12 for x in (0., .1, .2, .5))
                    assert abs(float(s['base_rr'])-float(base[k]['rr'])) < 1e-12
                    if not truth(idx[k][capfield]): assert rr == 0.
            metrics = {}
            for condition in ('exact', 'r0.7'):
                metrics[condition] = {}
                for group, n in GROUPS.items():
                    subset = [r for r in c3 if r['condition'] == condition and (group == 'all' or r['group'] == group)]
                    assert len(subset) == n
                    result = {'n': n, 'baseline_reach': sum(truth(r['base_reached']) for r in subset),
                              'raw_reach': sum(truth(r['raw_reached']) for r in subset),
                              'capped_reach': sum(truth(r[capfield]) for r in subset),
                              'queries_with_new_candidates': sum(int(r['added']) > 0 for r in subset),
                              'new_candidates': sum(int(r['added']) for r in subset)}
                    result['new_raw_reach'] = result['raw_reach']-result['baseline_reach']
                    result['new_capped_reach'] = result['capped_reach']-result['baseline_reach']
                    if trigger:
                        s = [sc[r['molecule_id'], condition] for r in subset]
                        alias = [r for r in s if r['molecule_id'] in clean]
                        newly_reached = [sc[r['molecule_id'], condition] for r in subset
                                         if truth(r[capfield]) and not truth(r['base_reached'])]
                        old_reached = [sc[r['molecule_id'], condition] for r in subset if truth(r['base_reached'])]
                        result.update(newly_reached_with_nonzero_rr=sum(float(r['rr']) > 0 for r in newly_reached),
                                      newly_reached_rr_sum=sum(float(r['rr']) for r in newly_reached),
                                      previously_reached_score_gains=sum(float(r['rr']) > float(r['base_rr']) + 1e-12 for r in old_reached),
                                      previously_reached_score_losses=sum(float(r['rr']) < float(r['base_rr']) - 1e-12 for r in old_reached))
                        assert result['newly_reached_with_nonzero_rr'] <= result['new_capped_reach']
                        result.update(baseline_mrr=mean(s, 'base_rr'), mrr=mean(s, 'rr'),
                                      delta_mrr=mean(s, 'rr')-mean(s, 'base_rr'),
                                      alias_subset_n=len(alias), alias_subset_mrr=mean(alias, 'rr'),
                                      alias_subset_delta_mrr=mean(alias, 'rr')-mean(alias, 'base_rr'))
                    metrics[condition][group] = result
            costs = {}
            if trigger:
                cost = read_csv(costfile)
                assert len(cost) == len(cost_index)
                assert {(r['molecule_id'], r['group']) for r in cost} == set(cost_index)
                for r in cost:
                    old = cost_index[r['molecule_id'], r['group']]
                    assert int(r['fold']) == int(old['fold'])
                    assert abs(float(r['base_rr'])-float(old['with_rr'])) < 1e-12
                    assert abs(float(r['delta'])-(float(r['with_rr'])-float(r['base_rr']))) < 1e-12
                    assert float(r['base_rank']) == float(old['base_rank'])
                    assert abs(float(r['pool_rr'])-float(old['base_rr'])) < 1e-12
                    inserted = int(r['inserted'])
                    assert 0 <= inserted <= 3
                    rank = int(r['base_rank'])
                    if rank:
                        for slot in (2, 5, 10)[:inserted]:
                            if rank >= slot:
                                rank += 1
                        if rank > 25:
                            rank = 0
                    assert int(r['with_rank']) == rank
                    expected_rr = 1 / rank if rank else 0.
                    assert abs(float(r['with_rr'])-expected_rr) < 1e-12
                    assert abs(float(r['delta_pool'])-(expected_rr-float(old['base_rr']))) < 1e-12
                for group in sorted({r['group'] for r in cost}):
                    subset = [r for r in cost if r['group'] == group]
                    alias = [r for r in subset if r['molecule_id'] in clean]
                    costs[group] = {'n': len(subset), 'delta_mrr': mean(subset, 'delta'),
                                    'delta_pool_mrr': mean(subset, 'delta_pool'),
                                    'alias_subset_n': len(alias), 'alias_subset_delta_mrr': mean(alias, 'delta')}
                assert len(costs) == 5
            evidence = [report, genfile] + ([scorefile, costfile] if trigger else [])
            if trigger:
                item['runtime'], runtime_files = runtimes(folder, f, arm)
                evidence.extend(runtime_files)
            if integration:
                for p in evidence:
                    blob = subprocess.check_output(['git', '-C', str(ROOT), 'show',
                                                    f"{integration['result_commit']}:{p.relative_to(root)}"])
                    assert hashlib.sha256(blob).hexdigest() == digest(p), (arm, 'immutable worker evidence', p)
                item.update(worker_head=integration['worker_head'], result_commit=integration['result_commit'])
            item.update(status='complete', metrics=metrics, costs=costs or None,
                        ranking='measured' if trigger else 'not measured: declared coverage-null stop',
                        evidence_sha256={str(p.relative_to(root)): digest(p) for p in evidence})
    complete = sum(r['status'] == 'complete' for r in rows)
    if args.final:
        assert complete == 15, [(r['arm'], r['status']) for r in rows]
    out = {'utc': datetime.now(timezone.utc).isoformat(), 'complete': complete, 'total': 15,
           'auditor_sha256': digest(Path(__file__)),
           'experiment_plan_sha256': digest(ROOT/'results/dn15/manager/experiment_plan.json'),
           'alias_subset_sha256': digest(ROOT/'results/dn15/manager/encoder_alias_clean_dev_ids.txt'),
           'baseline_sha256': {n: digest(OLD/n) for n in ('class3_per_molecule.csv', 'cost_per_molecule.csv', 'novelty.csv')},
           'adaptive_dev': True, 'independent_confirmation': False, 'rows': rows}
    out['cost_audit'] = {'unique_held_out_ids': len({r['molecule_id'] for r in oldcost}),
                         'overlapping_groups': len({r['group'] for r in oldcost}),
                         'original_fold_identity_checked': True,
                         'rank_shifts_and_reciprocals_recomputed': True,
                         'groups_summed': False}
    with Path(args.output).open('x' if args.final else 'w') as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps({'complete': complete, 'total': 15, 'states': {r['arm']: r['status'] for r in rows}}))


if __name__ == '__main__':
    main()
