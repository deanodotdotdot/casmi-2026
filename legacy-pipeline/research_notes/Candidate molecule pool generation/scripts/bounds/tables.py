"""Questions 1-6: element shares, formula quantiles, RDBE/valence rules, charge and form, structure, Seven Golden Rules
retention, per population and mass bin, from features/P*.parquet (all rows already in 157-1159 Da, final slice removed).
Writes out/q*.csv and out/tables.md.  Run: .venv/bin/python -I -B tables.py
"""
import sys
sys.path.insert(0, '/tmp/claude-1001/-home-dean-mass-spec/2677d3d2-19ce-4ce3-868b-86cf541dc592/scratchpad/bounds')
from common import *  # noqa: F401,F403
import rules
import numpy as np, pandas as pd

QS = [0.001, 0.01, 0.5, 0.99, 0.999]
STATS = ['C', 'H', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I', 'H_C', 'N_C', 'O_C', 'P_C', 'S_C', 'hal_C']


def q(x, qs):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return [np.nan] * len(qs)
    return list(np.quantile(x, qs, method='inverted_cdf'))


def load_pop(pop):
    p = FEAT / f'{pop}.parquet'
    if not p.exists():
        return None
    f = pd.read_parquet(p)
    x = rules.derive(f)
    k = rules.kf_rules(f, x)
    d = pd.concat([f.reset_index(drop=True), x, k], axis=1)
    d['bin'] = bin_index(d['mass'])
    return d


def md(df, floatfmt='{:.3g}'):
    cols = list(df.columns)
    lines = ['| ' + ' | '.join(str(c) for c in cols) + ' |', '|' + '|'.join('---' for _ in cols) + '|']
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append('' if np.isnan(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def pct(x):
    return 100.0 * float(np.mean(x)) if len(x) else np.nan


def groups(d):
    yield 'all', d
    for i, b in enumerate(BIN_NAMES):
        yield b, d[d['bin'] == i]


if __name__ == '__main__':
    D = {p: load_pop(p) for p in POPS}
    D = {p: d for p, d in D.items() if d is not None}
    log('loaded ' + ', '.join(f'{p} {len(d):,}' for p, d in D.items()))
    md_out = []

    # ---- Q1 elements
    rows = []
    for p, d in D.items():
        other_el = d[['B', 'Si', 'Se', 'As', 'n_metal', 'n_other']].sum(axis=1) > 0
        hal_any = d[['F', 'Cl', 'Br', 'I']].sum(axis=1) > 0
        for g, s in groups(d):
            oe = other_el[s.index]
            rows.append(dict(pop=p, bin=g, n=len(s),
                             CHNOPS_only=pct((s[['F', 'Cl', 'Br', 'I', 'B', 'Si', 'Se', 'As', 'n_metal', 'n_other']].sum(axis=1) == 0)),
                             any_halogen=pct(hal_any[s.index]), F=pct(s.F > 0), Cl=pct(s.Cl > 0), Br=pct(s.Br > 0), I=pct(s.I > 0),
                             B=pct(s.B > 0), Si=pct(s.Si > 0), Se=pct(s.Se > 0), As=pct(s.As > 0), metal=pct(s.n_metal > 0),
                             other_element=pct(s.n_other > 0), any_B_Si_Se_As_metal_other=pct(oe)))
    q1 = pd.DataFrame(rows)
    q1.to_csv(OUT / 'q1_elements.csv', index=False)
    md_out.append('## Q1 element shares (% of molecules)\n\n' + md(q1, '{:.3f}'))

    # ---- Q2 formula quantiles
    rows = []
    for p, d in D.items():
        for g, s in groups(d):
            for st in STATS:
                v = s[st].to_numpy(float)
                v = v[~np.isnan(v)]
                qq = q(v, QS)
                rows.append(dict(pop=p, bin=g, stat=st, n=len(v), q0_1pct=qq[0], q1pct=qq[1], q50=qq[2], q99=qq[3], q99_9=qq[4],
                                 min=float(v.min()) if len(v) else np.nan, max=float(v.max()) if len(v) else np.nan))
    q2 = pd.DataFrame(rows)
    q2.to_csv(OUT / 'q2_formula_quantiles.csv', index=False)
    # compact per-bin view: one cell per stat x population: q0.1% / q1% / q50 / q99 / q99.9% / max
    for g in ['all'] + BIN_NAMES:
        sub = q2[q2['bin'] == g]
        tab = []
        for st in STATS:
            row = {'stat': st}
            for p in D:
                r = sub[(sub['pop'] == p) & (sub['stat'] == st)]
                if not len(r):
                    continue
                r = r.iloc[0]
                fmt = (lambda v: f'{v:.0f}') if st in ('C', 'H', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I') else (lambda v: f'{v:.2f}')
                row[f'{p} (n={int(r.n)})'] = ' / '.join(fmt(r[c]) for c in ['q0_1pct', 'q1pct', 'q50', 'q99', 'q99_9', 'max'])
            tab.append(row)
        md_out.append(f'## Q2 formula quantiles, bin {g}: q0.1% / q1% / q50% / q99% / q99.9% / max\n\n' + md(pd.DataFrame(tab)))
    # H/C minimum
    hc_min = q2[q2.stat == 'H_C'][['pop', 'bin', 'min']]
    hc_min.to_csv(OUT / 'q2_hc_min.csv', index=False)

    # ---- Q3 unsaturation and valence rules
    rows = []
    for p, d in D.items():
        for g, s in groups(d):
            dd = s[s['defined']]
            rr, ra = dd['rdbe_raw'].to_numpy(), dd['rdbe_adj'].to_numpy()
            qr, qa = q(rr, [0.001, 0.5, 0.999]), q(ra, [0.001, 0.5, 0.999])
            rows.append(dict(pop=p, bin=g, n=len(s), n_formula_defined=len(dd),
                             rdbe_raw_min=rr.min() if len(rr) else np.nan, rdbe_raw_q0_1=qr[0], rdbe_raw_q50=qr[1], rdbe_raw_q99_9=qr[2], rdbe_raw_max=rr.max() if len(rr) else np.nan,
                             rdbe_adj_min=ra.min() if len(ra) else np.nan, rdbe_adj_q99_9=qa[2], rdbe_adj_max=ra.max() if len(ra) else np.nan,
                             pct_raw_nonint=pct(rr % 1 != 0), pct_raw_neg=pct(rr < 0), pct_adj_nonint=pct(ra % 1 != 0), pct_adj_neg=pct(ra < 0),
                             pct_lewis=pct(s['lewis']), pct_senior_ground=pct(s['senior_ground']), pct_senior_max=pct(s['senior_max']), pct_nrule=pct(s['nrule']),
                             pct_neutral_nrule=pct(s.loc[s.netq == 0, 'nrule'])))
    q3 = pd.DataFrame(rows)
    q3.to_csv(OUT / 'q3_rdbe_rules.csv', index=False)
    md_out.append('## Q3 RDBE and valence rules\n\n' + md(q3, '{:.4g}'))

    # ---- Q4 charge and form
    rows = []
    for p, d in D.items():
        for g, s in groups(d):
            zw = (s.n_pos > 0) & (s.n_neg > 0) & (s.netq == 0)
            zw_no = zw & (s.n_pos == s.pat_NplusOminus) & (s.n_neg == s.pat_NplusOminus)
            ncs = (s.netq == 0) & (s.n_frags == 1) & (s.n_rad == 0)
            rows.append(dict(pop=p, bin=g, n=len(s), q0=pct(s.netq == 0), q_plus1=pct(s.netq == 1), q_minus1=pct(s.netq == -1),
                             q_other=pct(~s.netq.isin([0, 1, -1])), any_charged_atom=pct((s.n_pos + s.n_neg) > 0),
                             zwitterion=pct(zw), zwitterion_only_NplusOminus=pct(zw_no), zwitterion_other=pct(zw & ~zw_no),
                             multicomponent=pct(s.n_frags > 1), radical=pct(s.n_rad > 0), isotope=pct(s.n_iso > 0),
                             neutral_single_closed=pct(ncs), neutral_single_closed_noiso=pct(ncs & (s.n_iso == 0)),
                             neutral_single_closed_nocharge_or_NO=pct(ncs & (((s.n_pos + s.n_neg) == 0) | zw_no) & (s.n_iso == 0)),
                             quat_ammonium=pct(s.pat_quat_ammonium > 0)))
    q4 = pd.DataFrame(rows)
    q4.to_csv(OUT / 'q4_charge_form.csv', index=False)
    md_out.append('## Q4 charge and form (% of molecules)\n\n' + md(q4, '{:.3f}'))

    # ---- Q5 structure
    rows = []
    for p, d in D.items():
        for g, s in groups(d):
            def qs(c, qq=(0.001, 0.01, 0.5, 0.99, 0.999)):
                return ' / '.join(f'{v:.2f}' if c in ('fsp3', 'np', 'sa') else f'{v:.0f}' for v in q(s[c], qq)) + (f' / max {s[c].max():.2f}' if c in ('np', 'sa') else f' / max {s[c].max():.0f}' if c != 'fsp3' else '')
            rows.append(dict(pop=p, bin=g, n=len(s), heavy=qs('heavy'), rings=qs('n_rings'), largest_ring=qs('largest_ring'),
                             pct_macro12=pct(s.largest_ring >= 12), pct_ring8_11=pct((s.largest_ring >= 8) & (s.largest_ring <= 11)),
                             pct_r3=pct(s.n_r3 > 0), pct_r4=pct(s.n_r4 > 0), pct_acyclic=pct(s.n_rings == 0), fsp3=qs('fsp3'),
                             np=qs('np'), sa=qs('sa'),
                             pct_OO=pct(s.pat_OO > 0), pct_NN_nonarom=pct(s.pat_NN_nonarom > 0), pct_NN_arom=pct(s.pat_NN_arom > 0),
                             pct_NO_neutral_single=pct(s.pat_NO_neutral_single > 0), pct_nitro=pct(s.pat_nitro > 0), pct_Noxide=pct(s.pat_Noxide_nonnitro > 0),
                             pct_NO_arom=pct(s.pat_NO_arom > 0), pct_SS=pct(s.pat_SS > 0),
                             pct_sugar_ring=pct((s.pat_pyranose + s.pat_furanose) > 0), pct_glycoside=pct((s.pat_pyranose_glycosidic + s.pat_furanose_glycosidic) > 0)))
    q5 = pd.DataFrame(rows)
    q5.to_csv(OUT / 'q5_structure.csv', index=False)
    md_out.append('## Q5 structure (quantiles q0.1% / q1% / q50 / q99 / q99.9% / max; shares in %)\n\n' + md(q5, '{:.3f}'))

    # ---- pattern prevalence (all bins), the generated set against the natural ones
    pats = [c for c in D[next(iter(D))].columns if c.startswith('pat_')]
    rows = []
    for c in pats:
        row = {'pattern': c[4:]}
        for p, d in D.items():
            row[p] = pct(d[c] > 0)
        rows.append(row)
    q5p = pd.DataFrame(rows)
    q5p.to_csv(OUT / 'q5_patterns.csv', index=False)
    md_out.append('## Q5 pattern prevalence (% of molecules with at least one match)\n\n' + md(q5p, '{:.3f}'))

    # ---- Q6 Seven Golden Rules retention
    kcols = ['kf_domain', 'kf1_counts', 'kf2_lewis_senior', 'kf4_hc_common', 'kf4_hc_extended', 'kf5_ratio_common', 'kf5_ratio_extended', 'kf6_hnops', 'kf_all_common', 'kf_all_extended']
    rows = []
    for p, d in D.items():
        for g, s in groups(d):
            row = dict(pop=p, bin=g, n=len(s))
            for c in kcols:
                row[c] = pct(s[c])
            rows.append(row)
    q6 = pd.DataFrame(rows)
    q6.to_csv(OUT / 'q6_kf_retention.csv', index=False)
    md_out.append('## Q6 Seven Golden Rules retention (% passing)\n\n' + md(q6, '{:.3f}'))

    (OUT / 'tables.md').write_text('\n\n'.join(md_out) + '\n')
    log('wrote out/tables.md and out/q*.csv')
