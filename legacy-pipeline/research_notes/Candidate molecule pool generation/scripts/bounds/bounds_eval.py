"""Q6 (the proposed bounds) and Q9: retention of every proposed bound on every population, overall and per mass bin;
pruning of the NP67 sample (P7) and of COCONUT (P2); the single bound that removes the most generated structures while
removing the fewest natural ones.  Bounds: rules.proposed_bounds.  Run: .venv/bin/python -I -B bounds_eval.py
"""
import sys
sys.path.insert(0, '/tmp/claude-1001/-home-dean-mass-spec/2677d3d2-19ce-4ce3-868b-86cf541dc592/scratchpad/bounds')
from common import *  # noqa: F401,F403
import rules
import numpy as np, pandas as pd
from tables import md


def load(pop, tag):
    f = pd.read_parquet(FEAT / f'{pop}.parquet')
    x = rules.derive(f)
    b = rules.proposed_bounds(f, x, tag=tag)
    b['bin'] = bin_index(f['mass'])
    return b


def evaluate(tag):
    B = {p: load(p, tag) for p in POPS if (FEAT / f'{p}.parquet').exists()}
    names = [c for c in B['P2'].columns if c != 'bin']
    rows = []
    for p, b in B.items():
        for g in ['all'] + list(range(4)):
            s = b if g == 'all' else b[b['bin'] == g]
            row = dict(pop=p, bin=g if g == 'all' else BIN_NAMES[g], n=len(s))
            for c in names:
                row[c] = 100 * s[c].mean() if len(s) else np.nan
            rows.append(row)
    ret = pd.DataFrame(rows)
    ret.insert(0, 'tag', tag)
    ret.to_csv(OUT / f'q9_retention_{tag}.csv', index=False)
    # single-bound table: removal share (%) per population; and removal unique to that bound among the hard bounds
    singles = [c for c in names if c not in ('formula_all', 'structure_all', 'all') and not c.startswith('soft_')]
    softs = [c for c in names if c.startswith('soft_')]
    rows = []
    for c in singles + softs:
        row = {'bound': c}
        for p, b in B.items():
            row[f'{p}_removed_pct'] = 100 * (~b[c]).mean()
        others = [o for o in singles if o != c]
        if 'P7' in B:
            b7 = B['P7']
            row['P7_removed_only_by_this_pct'] = 100 * ((~b7[c]) & b7[others].all(axis=1)).mean()
        b2 = B['P2']
        row['P2_removed_only_by_this_pct'] = 100 * ((~b2[c]) & b2[others].all(axis=1)).mean()
        rows.append(row)
    sg = pd.DataFrame(rows)
    if 'P7_removed_pct' in sg:
        sg['P7_minus_P2'] = sg['P7_removed_pct'] - sg['P2_removed_pct']
        sg['P7_over_P2'] = sg['P7_removed_pct'] / sg['P2_removed_pct'].clip(lower=0.001)
        sg = sg.sort_values('P7_minus_P2', ascending=False)
    sg.insert(0, 'tag', tag)
    sg.to_csv(OUT / f'q9_single_bounds_{tag}.csv', index=False)
    print(sg.round(4).to_string())
    print(ret[ret.bin == 'all'][['pop', 'n', 'formula_all', 'structure_all', 'all']].to_string())
    (OUT / f'bounds_{tag}.md').write_text('## retention (% passing)\n\n' + md(ret, '{:.3f}') + '\n\n## single bounds (% removed)\n\n' + md(sg, '{:.3f}') + '\n')
    log(f'wrote out/q9_*_{tag}.csv and out/bounds_{tag}.md')


if __name__ == '__main__':
    for tag in (sys.argv[1:] or ['q9999', 'q999']):
        evaluate(tag)
