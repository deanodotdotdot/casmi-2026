"""Q9 in crowding units: at the mass of every P5/P6 dev molecule, how many NP67 structures new to the pool lie within
+/-5 ppm, before and after the proposed bounds?  Counts in the 2 M uniform sample are scaled by (in-range NP67 rows /
sampled rows) = 65,884,557 / 2,000,000; the median over the targets is reported with quartiles.
Needs out/q8_reverse_detail.parquet (novelty.py) and features/P7.parquet.  Run: .venv/bin/python -I -B crowding.py
"""
import sys
sys.path.insert(0, '/tmp/claude-1001/-home-dean-mass-spec/2677d3d2-19ce-4ce3-868b-86cf541dc592/scratchpad/bounds')
from common import *  # noqa
import rules
import numpy as np, pandas as pd

IN_RANGE, SAMPLED = 65_884_557, 2_000_000

if __name__ == '__main__':
    p7 = pd.read_parquet(FEAT / 'P7.parquet')
    det = pd.read_parquet(OUT / 'q8_reverse_detail.parquet', columns=['i', 'new'])
    assert (det['i'].to_numpy() == p7['i'].to_numpy()).all()
    x = rules.derive(p7)
    bg = rules.proposed_bounds(p7, x, tag='q9999')
    bt = rules.proposed_bounds(p7, x, tag='q999')
    new = det['new'].to_numpy()
    masks = {'new': new, 'new & generous': new & bg['all'].to_numpy(), 'new & tight': new & bt['all'].to_numpy(),
             'new & generous & soft NP (q9999)': new & bg['all'].to_numpy() & bg['soft_np_min'].to_numpy(),
             'new & tight & soft NP+SA (q999)': new & bt['all'].to_numpy() & bt['soft_np_min'].to_numpy() & bt['soft_sa_max'].to_numpy()}
    order = np.argsort(p7['mass'].to_numpy())
    ms = p7['mass'].to_numpy()[order]
    scale = IN_RANGE / SAMPLED
    rows = []
    for pop in ('P5', 'P6'):
        t = pd.read_parquet(FEAT / f'{pop}.parquet', columns=['mass'])['mass'].to_numpy()
        lo = np.searchsorted(ms, t * (1 - 5e-6), side='left')
        hi = np.searchsorted(ms, t * (1 + 5e-6), side='right')
        for name, m in masks.items():
            cm = np.concatenate([[0], np.cumsum(m[order])])
            c = (cm[hi] - cm[lo]) * scale
            rows.append(dict(panel=pop, set=name, n_targets=len(t), median=float(np.median(c)), q25=float(np.quantile(c, 0.25)), q75=float(np.quantile(c, 0.75)),
                             mean=float(c.mean()), pct_targets_zero=100 * float((c == 0).mean())))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / 'q9_crowding.csv', index=False)
    print(out.round(1).to_string())
