"""Render the fixed comparisons and full novelty distributions from readings.json."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rankers.class3_round11.run import RESULTS, ARMS


def interval(x):
    return f"{x['delta']:+.4f} [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}]"


def main():
    r = json.loads((RESULTS / 'readings.json').read_text())
    lines = ['# C3 round 11: paired tables', '', 'Source: [readings.json](readings.json). '
             'Paired bootstrap over molecules: 4,000 resamples, seed 20261107, 95% intervals. '
             'All panels are adaptive development evidence. Radius 0.7 uses the depth-1,000 post-filter approximation. '
             '[Novelty distributions](novelty.md) accompany every population and condition.', '']
    for scope, conditions in r['class3'].items():
        lines += [f'## {scope}', '', '| Condition / group | n | Arm | MRR | Δ vs round10 mass | Δ vs exchange | Δ vs original channel | Reach |',
                  '|---|---:|---|---:|---|---|---|---:|']
        for condition, groups in conditions.items():
            for group, g in groups.items():
                if group not in ('all', 'would-be 3'):
                    continue
                for arm in ARMS:
                    x = g['arms'][arm]
                    c = x['comparisons']
                    lines.append(f"| {condition} / {group} | {g['n']} | {arm} | {x['mrr']:.4f} | {interval(c['mass_feasible'])} | {interval(c['conjugate_exchange'])} | {interval(c['baseline'])} | {x['reach']} |")
        lines.append('')
    lines += ['## Insertion costs on held-out cross-fit predictions', '',
              'These groups overlap. Pool answers remain visible; only their rank shifts are measured. '
              'Zero incremental cost against a channel is not zero total cost against pool-only.', '',
              '| Group | n | Arm | Pool MRR | With channel | Δ vs pool-only | Δ vs mass | Δ vs exchange | Insertion share |',
              '|---|---:|---|---:|---:|---|---|---|---:|']
    for group, g in r['costs'].items():
        for arm in ARMS:
            x = g['arms'][arm]
            lines.append(f"| {group} | {g['n']} | {arm} | {g['pool_only_mrr']:.4f} | {x['with_mrr']:.4f} | {interval(x['versus_pool_only'])} | {interval(x['comparisons']['mass_feasible'])} | {interval(x['comparisons']['conjugate_exchange'])} | {x['insertion_share']:.1%} |")
    lines += ['', 'No board projection. The public-board noise floor is 0.03; a smaller public-score difference does not establish superiority.', '']
    (RESULTS / 'tables.md').write_text('\n'.join(lines))
    bins = ('[0, 0.3)', '[0.3, 0.5)', '[0.5, 0.7)', '[0.7, 0.85)', '[0.85, 1.0]')
    lines = ['# Novelty distributions', '', 'Source: [readings.json](readings.json), '
             'from the hash-matched [novelty.csv](novelty.csv). Every arm shares these masks. '
             'nn_lib is the largest Morgan Tanimoto to a visible library structure, excluding answer keys and aliases.', '',
             '| Scope | Condition | Group | n | Median | ' + ' | '.join(bins) + ' |',
             '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for scope, conditions in r['class3'].items():
        for condition, groups in conditions.items():
            for group, g in groups.items():
                n = g['nn_lib']
                lines.append(f"| {scope} | {condition} | {group} | {n['n']} | {n['median']:.4f} | " + ' | '.join(f'{n[b]:.2%}' for b in bins) + ' |')
    (RESULTS / 'novelty.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
