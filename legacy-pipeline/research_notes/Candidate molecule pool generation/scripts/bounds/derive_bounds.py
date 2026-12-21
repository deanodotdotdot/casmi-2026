"""Derive the proposed bounds from COCONUT (P2) alone, so that every other population is an out-of-sample check.

Rule: per mass bin, upper caps = the 99.99 % (tag q9999) or 99.9 % (tag q999) quantile of COCONUT (empirical, 'inverted_cdf'),
lower H/C and C caps = its 0.01 % (0.1 %) quantile; counts are integers already, ratios are rounded outward to 2 decimals.  Structure bounds: per-molecule counts
capped at COCONUT's 99.99 % quantile over all bins; a functional group is forbidden when COCONUT carries it in fewer than
1 in 10,000 (1 in 1,000) molecules (and the group is in the reactive/synthetic list below).  Soft bounds (reported, not part of
the hard table): NP-likeness >= COCONUT's 0.1 % (1 %) quantile and SA <= its 99.9 % (99 %) quantile.
Writes out/bounds_thresholds_q9999.json and out/bounds_thresholds_q999.json.  Run: .venv/bin/python -I -B derive_bounds.py
"""
import sys
sys.path.insert(0, '/tmp/claude-1001/-home-dean-mass-spec/2677d3d2-19ce-4ce3-868b-86cf541dc592/scratchpad/bounds')
from common import *  # noqa: F401,F403
import rules
import math
import numpy as np, pandas as pd

LEVELS = {'q9999': (0.9999, 0.0001, 1e-4, 0.001, 0.999),   # tag: (upper q, lower q, forbidden-group prevalence, soft NP q, soft SA q)
          'q999': (0.999, 0.001, 1e-3, 0.01, 0.99)}
COUNTS = ['C', 'H', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I']
RATIOS = ['N_C', 'O_C', 'P_C', 'S_C', 'hal_C']
STRUCT_COUNTS = {'n_r3': 'pat', 'n_r4': 'pat', 'pat_OO': 'pat', 'pat_NN_nonarom': 'pat', 'pat_NO_neutral_single': 'pat', 'pat_SS': 'pat',
                 'pat_aminal': 'pat', 'pat_hemiaminal': 'pat', 'pat_orthoester': 'pat'}
CANDIDATE_FORBIDDEN = ['acyl_halide', 'sulfonyl_halide', 'halogen_on_NOS', 'azide', 'diazo', 'isocyanate', 'carbodiimide', 'ketene',
                       'isonitrile', 'nitroso', 'thioketone', 'cyclopropene', 'P_N', 'phosphine', 'gem_dihalide', 'CF3', 'dithioacetal', 'thioaminal',
                       'hydrazine_NN_single', 'azo', 'allene', 'sulfonium', 'phosphonium', 'thiirane', 'aziridine', 'beta_lactam', 'nitro',
                       'sulfonamide', 'sulfone', 'isothiocyanate']


def qv(x, q):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return float(np.quantile(x, q, method='inverted_cdf'))


def derive(tag):
    Q_HI, Q_LO, PREV, Q_NP, Q_SA = LEVELS[tag]
    p2 = pd.read_parquet(FEAT / 'P2.parquet')
    x = rules.derive(p2)
    d = pd.concat([p2, x], axis=1)
    # thresholds come from the COCONUT molecules that already pass the two gate bounds (F1 elements, S1 neutral single-component
    # closed-shell unlabelled) and carry carbon: salts, hydrates, metal complexes and inorganic entries would otherwise set the tails
    gate = ((d[['B', 'Si', 'Se', 'As', 'n_metal', 'n_other']].sum(axis=1) == 0) & (d.netq == 0) & (d.n_frags == 1) & (d.n_rad == 0)
            & (d.n_iso == 0) & (d.C >= 1))
    n_all = len(d)
    d = d[gate].reset_index(drop=True)
    d['bin'] = bin_index(d['mass'])
    th = {'source': f'COCONUT (P2) molecules passing F1 and S1 with C >= 1; per mass bin q{Q_HI * 100:g} upper, q{Q_LO * 100:g} lower', 'q_hi': Q_HI, 'q_lo': Q_LO,
          'n_coconut': int(n_all), 'n_coconut_gated': int(len(d)),
          'elements_allowed': COUNTS, 'count_caps': {}, 'ratio_caps': {}, 'hc_min': {}, 'hc_max': {}, 'rdbe_adj_max': {}, 'c_min': {}}
    for i, b in enumerate(BIN_NAMES):
        s = d[d['bin'] == i]
        th['count_caps'][b] = {k: int(qv(s[k], Q_HI)) for k in COUNTS}
        th['ratio_caps'][b] = {k: math.ceil(qv(s[k], Q_HI) * 100) / 100 for k in RATIOS}
        th['hc_min'][b] = math.floor(qv(s['H_C'], Q_LO) * 100) / 100
        th['hc_max'][b] = math.ceil(qv(s['H_C'], Q_HI) * 100) / 100
        th['rdbe_adj_max'][b] = math.ceil(qv(s['rdbe_adj'], Q_HI))
        th['c_min'][b] = int(qv(s['C'], Q_LO))
    th['rdbe_adj_min'] = 0
    th['struct_caps'] = {k: int(qv(d[k], Q_HI)) for k in STRUCT_COUNTS}
    prev = {g: float((d['pat_' + g] > 0).mean()) for g in CANDIDATE_FORBIDDEN}
    th['group_prevalence_coconut'] = prev
    th['forbidden_groups'] = sorted(g for g, v in prev.items() if v < PREV)
    th['soft'] = {'np_min': round(qv(d['np'], Q_NP), 2), 'sa_max': round(qv(d['sa'], Q_SA), 2)}
    th['tag'] = tag
    (OUT / f'bounds_thresholds_{tag}.json').write_text(json.dumps(th, indent=1))
    return th


if __name__ == '__main__':
    for tag in LEVELS:
        th = derive(tag)
        print(tag, json.dumps({k: th[k] for k in ('count_caps', 'ratio_caps', 'hc_min', 'hc_max', 'rdbe_adj_max', 'c_min', 'struct_caps', 'forbidden_groups', 'soft')}))
