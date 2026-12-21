"""Summarize all 30 fixed readings, including nulls and novelty strata."""
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from benchmark.class3_radius.novelty import distribution
from rankers.class3_novel30.run import RESULTS, OLD, CONTROL
from rankers.class3_novel30.generators import ARMS
from rankers.class3_round10.run import write_json


def paired(values):
    v = np.asarray(values, float)
    support, counts = np.unique(v, return_counts=True)
    # Sampling empirical value counts is the paired bootstrap of the mean;
    # avoids materializing 4000 x n arrays when most deltas are zero.
    rng = np.random.default_rng(20261107)
    draws = rng.multinomial(len(v), counts / len(v), size=4000)
    means = draws @ support / len(v)
    return {'delta': float(v.mean()), 'ci95': np.quantile(means, [.025, .975]).tolist(),
            'gained': int((v > 1e-12).sum()), 'lost': int((v < -1e-12).sum())}


def main():
    if (RESULTS / 'readings.json').exists():
        raise FileExistsError('completed report exists')
    c3 = pd.read_csv(RESULTS / 'class3_per_molecule.csv')
    costs = pd.read_csv(RESULTS / 'cost_per_molecule.csv')
    novelty = pd.read_csv(RESULTS / 'novelty.csv')
    gen = pd.read_csv(RESULTS / 'generation.csv')
    r = {'class3': {}, 'costs': {}, 'adaptive_development': True, 'final_slice_read': False,
         'bootstrap': {'replicates': 4000, 'seed': 20261107, 'method': 'paired empirical multinomial',
                       'multiple_comparison_adjustment': False}, 'baseline': CONTROL,
         'public_board_projection': None, 'experiments_completed': len(ARMS)}
    for cond in ('exact', 'r0.7'):
        r['class3'][cond] = {}
        for group in ('all', 'would-be A', 'would-be B', 'would-be 3'):
            t, nv = c3[c3.condition.eq(cond)], novelty[novelty.condition.eq(cond)]
            if group != 'all':
                t, nv = t[t.group.eq(group)], nv[nv.group.eq(group)]
            b = t[t.arm.eq(ARMS[0])]
            g = {'n': len(b), 'baseline_mrr': float(b.base_rr.mean()), 'baseline_reach': int(b.base_reached.sum()),
                 'nn_lib': distribution(nv.nn_lib), 'arms': {}}
            for arm in ARMS:
                a = t[t.arm.eq(arm)]
                assert len(a) == len(b)
                g['arms'][arm] = {'mrr': float(a.rr.mean()), 'reach': int(a.reached.sum()),
                                  'additional_reach': int((a.reached & ~a.base_reached).sum()),
                                  'changed_lists': int(a.added.gt(0).sum()), 'comparison': paired(a.rr - a.base_rr)}
            r['class3'][cond][group] = g
    for group, t in costs.groupby('group'):
        b = t[t.arm.eq(ARMS[0])]
        g = {'n': len(b), 'pool_only_mrr': float(b.pool_rr.mean()), 'baseline_mrr': float(b.base_rr.mean()), 'arms': {}}
        for arm in ARMS:
            a = t[t.arm.eq(arm)]
            g['arms'][arm] = {'mrr': float(a.with_rr.mean()), 'comparison': paired(a.delta),
                              'versus_pool_only': paired(a.delta_pool),
                              'insertion_share': float(a.inserted.gt(0).mean())}
        r['costs'][group] = g
    write_json(RESULTS / 'readings.json', r)
    summary = []
    for arm in ARMS:
        e, v = [r['class3'][c]['all']['arms'][arm] for c in ('exact', 'r0.7')]
        he, hv = [r['class3'][c]['would-be 3']['arms'][arm] for c in ('exact', 'r0.7')]
        cost = {g: t['arms'][arm]['comparison']['delta'] for g, t in r['costs'].items()}
        both_positive = min(e['comparison']['delta'], v['comparison']['delta']) > 1e-12
        any_positive = max(e['comparison']['delta'], v['comparison']['delta']) > 1e-12
        if both_positive and min(cost.values()) >= -1e-12:
            status = 'Prioritize independent follow-up'
        elif any_positive:
            status = 'Mixed; inspect ranking/cost tradeoff'
        elif e['additional_reach'] + v['additional_reach']:
            status = 'Coverage only; frozen ranking failed'
        else:
            status = 'No observed benefit'
        summary.append({'arm': arm, 'exact_mrr': e['mrr'], 'radius_mrr': v['mrr'],
                        'exact_delta': e['comparison']['delta'], 'radius_delta': v['comparison']['delta'],
                        'exact_new_reach': e['additional_reach'], 'radius_new_reach': v['additional_reach'],
                        'hard_exact_delta': he['comparison']['delta'], 'hard_radius_delta': hv['comparison']['delta'],
                        'worst_cost_delta': min(cost.values()), 'recommendation': status,
                        **{f'cost_{g}': d for g, d in cost.items()}})
    summary = pd.DataFrame(summary).sort_values(['radius_delta', 'exact_delta'], ascending=False)
    summary.to_csv(RESULTS / 'summary.csv', index=False)
    lines = ['# Thirty new class-3 generation experiments', '',
             'All 30 fixed experiments completed. Source: [readings.json](readings.json), '
             '[summary.csv](summary.csv), [decision record](DECISIONS.md). Every arm extends '
             'mass-compatible retrieval independently, preserves its candidates, and uses the '
             'same frozen model and insertion rule. No parameter or chemistry was selected after the read.', '',
             'The 2,146 development molecules were measured under exact class 3 and radius 0.7. '
             'These are adaptive exploratory readings. Intervals in [tables.md](tables.md) are '
             'unadjusted for 30 comparisons and do not establish independent superiority. '
             '[Novelty distributions](novelty.md) apply to every arm. The radius search uses '
             'the prior depth-1000 post-filter approximation.', '',
             f"Baseline exact/radius MRR: **{r['class3']['exact']['all']['baseline_mrr']:.5f} / "
             f"{r['class3']['r0.7']['all']['baseline_mrr']:.5f}**. "
             'The pool-only champion has structurally zero class-3 MRR under these masks. '
             'Costs use the prior 609 held-out cross-fit molecules, not the full v20 fit on its training rows.', '',
             '**Harder class-3 proxy:** none of the 30 arms changes answer coverage or MRR '
             'on the 1,010 would-be-3 molecules. The small gains below occur in would-be A/B. '
             'See the group readings in [tables.md](tables.md). Preserve these as exploratory '
             'leads; keep the submitted method in production.', '',
             '| Experiment | Δ exact MRR | Δ radius MRR | New reach exact / radius | Worst incremental cost | Recommendation |',
             '|---|---:|---:|---:|---:|---|']
    for x in summary.itertuples(index=False):
        lines.append(f'| {x.arm} | {x.exact_delta:+.5f} | {x.radius_delta:+.5f} | {x.exact_new_reach} / {x.radius_new_reach} | {x.worst_cost_delta:+.5f} | {x.recommendation} |')
    lines += ['', 'Incremental costs are relative to the mass-compatible channel; zero does not mean '
              'zero cost relative to pool-only. The five cost groups overlap and must not be added. '
              'Coverage is judged before final selection; an additional generated answer need not '
              'appear in the submitted list. Missing insertion counts on unreachable non-cost '
              'jobs mean inference was unnecessary for their structurally zero MRR.', '',
              'Every mechanism passed synthetic transformation checks. Generation reproduced the '
              'baseline candidate counts and reach on all 4,901 molecule-condition jobs. '
              'See [validation.json](validation.json) and [verification.json](verification.json). '
              'No final-slice or CASMI evaluation was performed. No board projection is made. '
              'The public-board noise floor is 0.03; a smaller public-score difference does not '
              'establish superiority.', '']
    (RESULTS / 'README.md').write_text('\n'.join(lines))
    lines = ['# Paired readings', '', '4,000 paired empirical bootstrap replicates, seed 20261107; '
             '95% intervals are descriptive and unadjusted across the 30 candidates.', '',
             '| Condition | Group | n | Arm | MRR | Δ [95% interval] | Gained / lost | New reach |',
             '|---|---|---:|---|---:|---|---:|---:|']
    def interval(c):
        return f"{c['delta']:+.5f} [{c['ci95'][0]:+.5f}, {c['ci95'][1]:+.5f}]"
    for cond, groups in r['class3'].items():
        for group, g in groups.items():
            for arm, x in g['arms'].items():
                c = x['comparison']
                lines.append(f"| {cond} | {group} | {g['n']} | {arm} | {x['mrr']:.5f} | {interval(c)} | {c['gained']} / {c['lost']} | {x['additional_reach']} |")
    lines += ['', '| Cost group | n | Arm | Δ vs mass [95% interval] | Δ vs pool-only [95% interval] |',
              '|---|---:|---|---|---|']
    for group, g in r['costs'].items():
        for arm, x in g['arms'].items():
            lines.append(f"| {group} | {g['n']} | {arm} | {interval(x['comparison'])} | {interval(x['versus_pool_only'])} |")
    (RESULTS / 'tables.md').write_text('\n'.join(lines)+'\n')
    bins = ('[0, 0.3)', '[0.3, 0.5)', '[0.5, 0.7)', '[0.7, 0.85)', '[0.85, 1.0]')
    lines = ['# Visible-library novelty', '', 'Source: [novelty.csv](novelty.csv), pinned to the previous '
             'follow-up. `nn_lib` is maximum visible-library Morgan Tanimoto after each mask.', '',
             '| Condition | Group | n | Median | ' + ' | '.join(bins) + ' |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for cond, groups in r['class3'].items():
        for group, g in groups.items():
            n = g['nn_lib']
            lines.append(f"| {cond} | {group} | {n['n']} | {n['median']:.4f} | " + ' | '.join(f'{n[b]:.2%}' for b in bins)+' |')
    (RESULTS / 'novelty.md').write_text('\n'.join(lines)+'\n')
    # Each experiment has its own searchable four-part result note within owned paths.
    notes = RESULTS / 'experiments'
    notes.mkdir(exist_ok=True)
    for x in summary.itertuples(index=False):
        (notes / f'{x.arm}.md').write_text(
            f'# {x.arm}\n\n## Hypothesis\n\nThe fixed {x.arm} transformation adds useful class-3 candidates beyond mass-compatible retrieval.\n\n'
            f'## Outcome\n\n{x.recommendation}. Exact/radius MRR deltas {x.exact_delta:+.6f}/{x.radius_delta:+.6f}; '
            f'additional reach {x.exact_new_reach}/{x.radius_new_reach}. Worst incremental cost {x.worst_cost_delta:+.6f}. '
            'Adaptive development evidence; no independent confirmation.\n\n'
            '## Evidence\n\n[Fixed decision](../DECISIONS.md), [readings](../readings.json), '
            '[paired tables](../tables.md), [novelty](../novelty.md).\n\n'
            '## Revisit when\n\nIndependent evaluation or a newly fitted, leakage-clean generated-candidate ranking model '
            'can test the observed coverage/ranking tradeoff; do not repeat the same frozen screen.\n')
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
