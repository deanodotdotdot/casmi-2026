"""Q8 follow-up: the dev-panel molecules (P5, P6) whose formula no other pool molecule carries — what a formula generator
would have to produce — by element profile and by whether the Seven Golden Rules and the proposed formula bounds keep them.
Needs out/q8_forward_detail.parquet.  Run: .venv/bin/python -I -B novelty_misses.py
"""
import sys
sys.path.insert(0, '/tmp/claude-1001/-home-dean-mass-spec/2677d3d2-19ce-4ce3-868b-86cf541dc592/scratchpad/bounds')
from common import *  # noqa
import rules
import numpy as np, pandas as pd

if __name__ == '__main__':
    d = pd.read_parquet(OUT / 'q8_forward_detail.parquet')
    rows = []
    for pop in ('P5', 'P6', 'both'):
        s = d if pop == 'both' else d[d['pop'] == pop]
        for name, m in (('formula elsewhere in pool', s.in_pool), ('formula not in pool', ~s.in_pool)):
            t = s[m.to_numpy()].reset_index(drop=True)
            if not len(t):
                continue
            dd = {k: t[k].to_numpy() for k in rules.ELEM}
            dd['mass'] = t['mass'].to_numpy(); dd['netq'] = np.zeros(len(t)); dd['n_metal'] = np.zeros(len(t)); dd['n_other'] = np.zeros(len(t))
            x = rules.derive(dd)
            k = rules.kf_rules(dd, x)
            g = rules.proposed_bounds(dd, x, tag='q9999')
            ti = rules.proposed_bounds(dd, x, tag='q999')
            rows.append(dict(panel=pop, group=name, n=len(t), distinct_formulas=t.formula.nunique(), median_mass=float(t.mass.median()),
                             pct_has_P=100 * (t.P > 0).mean(), pct_has_S=100 * (t.S > 0).mean(), pct_has_halogen=100 * ((t.F + t.Cl + t.Br + t.I) > 0).mean(),
                             pct_has_As=100 * (t.As > 0).mean(), pct_CHNO_only=100 * ((t[['P', 'S', 'F', 'Cl', 'Br', 'I', 'B', 'Si', 'Se', 'As']].sum(axis=1)) == 0).mean(),
                             pct_pass_kf_common=100 * k.kf_all_common.mean(), pct_pass_generous_formula=100 * g.formula_all.mean(), pct_pass_tight_formula=100 * ti.formula_all.mean()))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / 'q8_forward_misses.csv', index=False)
    print(out.round(2).to_string())
