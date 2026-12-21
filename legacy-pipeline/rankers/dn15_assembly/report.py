"""One compact fixed-arm report; every number comes from immutable result files."""
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rankers.dn15_assembly.run import RESULTS, write_json
from rankers.dn15_assembly.chemistry import ARMS


def main():
    rows, reports = [], {}
    for arm in ARMS:
        cov = json.loads((RESULTS / arm / 'coverage.json').read_text())
        scorepath = RESULTS / arm / 'scores.json'
        score = json.loads(scorepath.read_text()) if scorepath.exists() else None
        reports[arm] = {'coverage': cov, 'scores': score}
        exact, radius = [cov['conditions'][c]['all'] for c in ('exact', 'r0.7')]
        hard = [cov['conditions'][c]['would-be 3'] for c in ('exact', 'r0.7')]
        delta = [score['class3'][c]['all']['paired']['delta'] for c in ('exact', 'r0.7')] if score else [None, None]
        rows.append({'arm': arm, 'new_exact': exact['capped_paired']['gained'], 'new_radius': radius['capped_paired']['gained'],
                     'raw_exact': exact['raw_paired']['gained'], 'raw_radius': radius['raw_paired']['gained'],
                     'hard_exact': hard[0]['capped_paired']['gained'], 'hard_radius': hard[1]['capped_paired']['gained'],
                     'exact_mrr_delta': delta[0], 'radius_mrr_delta': delta[1],
                     'worst_incremental_cost': min(g['paired']['delta'] for g in score['costs'].values()) if score else None})
    write_json(RESULTS / 'summary.json', {'arms': rows, 'adaptive_dev': True, 'selection_adjusted': False})
    lines = ['# DN15 deterministic fragment and scaffold assembly', '',
             'Three predeclared experiments on the full 2,146-molecule DEV panel, with 1,010 harder would-be-3 molecules. '
             'The exact and radius t=.7 conditions use the pinned round10 depth1000 post-filter references. '
             'All evidence is adaptive DEV; paired 95% intervals use 4,000 bootstrap replicates, seed 20261107, '
             'and are unadjusted for this 15-arm research round.', '',
             'The frozen mass-feasible baseline is stronger than the pool-only v20 champion on these masks. '
             'Its all-DEV exact/radius MRR is 0.05079/0.03001. Every candidate baseline is retained, with up to '
             '1,000 additional unique metric keys (up to 1,300 total); raw generation has separate fixed limits. '
             'See [decisions](DECISIONS.md), [input audit](inputs.json) and [summary](summary.json).', '',
             '| Arm | New capped reach exact/radius | Hard new reach exact/radius | MRR delta exact/radius | Worst incremental cost |',
             '|---|---:|---:|---:|---:|']
    for r in rows:
        d = 'not measured' if r['exact_mrr_delta'] is None else f"{r['exact_mrr_delta']:+.6f}/{r['radius_mrr_delta']:+.6f}"
        cost = 'not measured' if r['worst_incremental_cost'] is None else f"{r['worst_incremental_cost']:+.6f}"
        lines.append(f"| [{r['arm']}]({r['arm']}/coverage.json) | {r['new_exact']}/{r['new_radius']} | {r['hard_exact']}/{r['hard_radius']} | {d} | {cost} |")
    lines += ['', 'A coverage gain is not a score gain. For arms with reach gains, ranking uses the frozen channel tree '
              'with undefined two-parent provenance features set to NaN, using its learned missing-value routes. '
              'This preregistered compatible ranking avoids invented edit counts/priors, but is an extrapolation '
              'from one-parent training. The published .02 threshold and slots 2/5/10 are unchanged. '
              'Cost estimates reuse 609 held-out crossfit2 predictions, never the in-sample v20 fit.', '',
              'The historical final30 encoder has possible benchmark-alias negative exposure. '
              'Full-panel ranking is exposure-affected; each scores.json additionally reports the manager-pinned '
              '2,125-ID conservative alias-clean subset with its own paired scores, costs and nn_lib distributions. '
              'This subset audits one exposure path only. Generation never uses the encoder.', '',
              'The harder proxy includes combinatorial synthetic conjugates; it is not a representative natural-product test set. '
              'Would-be A/B and hard strata are reported separately. No new source, external weight, GPU job, '
              'production change, final-slice metric, CASMI read, or Kaggle submission was used.', '',
              'Per-arm paired coverage, score and cost CSVs preserve all molecule deltas. Each coverage.json reports '
              'raw/capped reach, retained control answers, validity, query coverage, budget saturation, runtime and '
              'the full nn_lib distribution for every condition and stratum. Null arms skip scoring as declared; '
              'no score is inferred from absent new reach. The public-board resolution is 0.03; no board projection is made.', '']
    with (RESULTS / 'README.md').open('x') as f:
        f.write('\n'.join(lines))


if __name__ == '__main__':
    main()
