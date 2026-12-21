"""Render the measurement tables (out/*.csv) as Markdown for the research notes: out/notes_tables.md.
Nothing is computed here beyond formatting.  Run: .venv/bin/python -I -B render_notes.py
"""
import sys
sys.path.insert(0, '/tmp/claude-1001/-home-dean-mass-spec/2677d3d2-19ce-4ce3-868b-86cf541dc592/scratchpad/bounds')
from common import *  # noqa
import numpy as np, pandas as pd

S = []


def md(df):
    cols = list(df.columns)
    out = ['| ' + ' | '.join(map(str, cols)) + ' |', '|' + '|'.join('---' for _ in cols) + '|']
    for _, r in df.iterrows():
        out.append('| ' + ' | '.join('' if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r.values) + ' |')
    return '\n'.join(out)


def f(v, d=2):
    return '' if v is None or (isinstance(v, float) and np.isnan(v)) else f'{v:.{d}f}'


def sec(title, body):
    S.append(f'#### {title}\n\n{body}\n')


if __name__ == '__main__':
    pops_present = [p for p in POPS if (FEAT / f'{p}.parquet').exists()]
    # Q1
    q1 = pd.read_csv(OUT / 'q1_elements.csv')
    t = pd.DataFrame({'pop': q1['pop'], 'mass bin': q1['bin'], 'n': q1['n'].map('{:,}'.format), 'CHNOPS only': q1.CHNOPS_only.map(f),
                      'any F/Cl/Br/I': q1.any_halogen.map(f), 'F': q1.F.map(f), 'Cl': q1.Cl.map(f), 'Br': q1.Br.map(f), 'I': q1.I.map(f),
                      'B': q1.B.map(lambda v: f(v, 3)), 'Si': q1.Si.map(lambda v: f(v, 3)), 'Se': q1.Se.map(lambda v: f(v, 3)), 'As': q1.As.map(lambda v: f(v, 3)),
                      'metal': q1.metal.map(lambda v: f(v, 3)), 'other element': q1.other_element.map(lambda v: f(v, 3))})
    sec('Q1 table: element shares (% of molecules)', md(t))
    # Q2
    q2 = pd.read_csv(OUT / 'q2_formula_quantiles.csv')
    for b in ['all'] + BIN_NAMES:
        sub = q2[q2['bin'] == b]
        rows = []
        npop = {p: int(sub[(sub['pop'] == p) & (sub['stat'] == 'C')]['n'].iloc[0]) for p in pops_present if len(sub[(sub['pop'] == p) & (sub['stat'] == 'C')])}
        for st in ['C', 'H', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I', 'H_C', 'N_C', 'O_C', 'P_C', 'S_C', 'hal_C']:
            row = {'stat': st.replace('_', '/').replace('hal', 'X')}
            for p in npop:
                r = sub[(sub['pop'] == p) & (sub['stat'] == st)]
                if not len(r):
                    continue
                r = r.iloc[0]
                d = 0 if '_' not in st else 2
                row[f'{p} (n={npop[p]:,})'] = ' / '.join(f(r[c], d) for c in ['q0_1pct', 'q1pct', 'q50', 'q99', 'q99_9', 'max'])
            rows.append(row)
        sec(f'Q2 table, mass bin {b}: q0.1% / q1% / median / q99% / q99.9% / max (X = F+Cl+Br+I; ratios over molecules with C >= 1)', md(pd.DataFrame(rows)))
    # Q3
    q3 = pd.read_csv(OUT / 'q3_rdbe_rules.csv')
    t = pd.DataFrame({'pop': q3['pop'], 'bin': q3['bin'], 'n': q3['n'].map('{:,}'.format),
                      'RDBE raw min / q0.1% / median / q99.9% / max': [' / '.join(f(r[c], 1) for c in ['rdbe_raw_min', 'rdbe_raw_q0_1', 'rdbe_raw_q50', 'rdbe_raw_q99_9', 'rdbe_raw_max']) for _, r in q3.iterrows()],
                      'RDBE adj min / max': [f"{f(r.rdbe_adj_min, 1)} / {f(r.rdbe_adj_max, 1)}" for _, r in q3.iterrows()],
                      '% raw non-integer': q3.pct_raw_nonint.map(lambda v: f(v, 3)), '% raw < 0': q3.pct_raw_neg.map(lambda v: f(v, 3)),
                      '% adj non-integer': q3.pct_adj_nonint.map(lambda v: f(v, 3)), '% adj < 0': q3.pct_adj_neg.map(lambda v: f(v, 3)),
                      '% LEWIS (even electron)': q3.pct_lewis.map(lambda v: f(v, 3)), '% SENIOR ground': q3.pct_senior_ground.map(lambda v: f(v, 3)),
                      '% SENIOR max valence': q3.pct_senior_max.map(lambda v: f(v, 3)), '% nitrogen rule': q3.pct_nrule.map(lambda v: f(v, 3)),
                      '% nitrogen rule, net charge 0': q3.pct_neutral_nrule.map(lambda v: f(v, 3))})
    sec('Q3 table: unsaturation and valence rules', md(t))
    # Q4
    q4 = pd.read_csv(OUT / 'q4_charge_form.csv')
    t = pd.DataFrame({'pop': q4['pop'], 'bin': q4['bin'], 'n': q4['n'].map('{:,}'.format), 'net 0': q4.q0.map(lambda v: f(v, 3)), 'net +1': q4.q_plus1.map(lambda v: f(v, 3)),
                      'net -1': q4.q_minus1.map(lambda v: f(v, 3)), 'net other': q4.q_other.map(lambda v: f(v, 3)), 'any charged atom': q4.any_charged_atom.map(lambda v: f(v, 3)),
                      'zwitterion (+ and -, net 0)': q4.zwitterion.map(lambda v: f(v, 3)), '...only N+-O- pairs (nitro, N-oxide)': q4.zwitterion_only_NplusOminus.map(lambda v: f(v, 3)),
                      '...other zwitterions': q4.zwitterion_other.map(lambda v: f(v, 3)), 'quaternary N+': q4.quat_ammonium.map(lambda v: f(v, 3)),
                      'multi-component': q4.multicomponent.map(lambda v: f(v, 3)), 'radical': q4.radical.map(lambda v: f(v, 3)), 'isotope label': q4.isotope.map(lambda v: f(v, 3)),
                      'neutral + single + closed shell + unlabelled': q4.neutral_single_closed_noiso.map(lambda v: f(v, 3))})
    sec('Q4 table: charge and form (% of molecules)', md(t))
    # Q5
    q5 = pd.read_csv(OUT / 'q5_structure.csv')
    a = q5[q5.bin == 'all']
    cols = ['heavy', 'rings', 'largest_ring', 'fsp3', 'np', 'sa']
    t = a[['pop', 'n'] + cols].copy()
    t['n'] = t['n'].map('{:,}'.format)
    t.columns = ['pop', 'n', 'heavy atoms', 'rings (SSSR)', 'largest ring', 'Fsp3', 'Ertl NP-likeness', 'SA score']
    sec('Q5 table A: structure quantiles (q0.1% / q1% / median / q99% / q99.9% / max), all mass bins', md(t))
    shares = ['pct_acyclic', 'pct_macro12', 'pct_ring8_11', 'pct_r3', 'pct_r4', 'pct_OO', 'pct_NN_nonarom', 'pct_NN_arom', 'pct_NO_neutral_single', 'pct_nitro', 'pct_Noxide', 'pct_NO_arom', 'pct_SS', 'pct_sugar_ring', 'pct_glycoside']
    t = q5[['pop', 'bin', 'n'] + shares].copy()
    t['n'] = t['n'].map('{:,}'.format)
    for c in shares:
        t[c] = t[c].map(lambda v: f(v, 2))
    t.columns = ['pop', 'bin', 'n', 'acyclic', 'largest ring >= 12', 'largest ring 8-11', 'has 3-ring', 'has 4-ring', 'O-O', 'N-N non-aromatic', 'N-N aromatic', 'N-O neutral single', 'nitro', 'N-oxide (non-nitro)', 'N-O aromatic', 'S-S', 'sugar ring', 'glycoside']
    sec('Q5 table B: structure shares (% of molecules)', md(t))
    p = pd.read_csv(OUT / 'q5_patterns.csv')
    if 'P7' in p and 'P2' in p:
        p['P7/P2'] = p['P7'] / p['P2'].clip(lower=1e-3)
        p['P7/P3'] = p['P7'] / p['P3'].clip(lower=1e-3)
        p = p.sort_values('P7/P2', ascending=False)
    for c in p.columns[1:]:
        p[c] = p[c].map(lambda v: f(v, 3))
    sec('Q5 table C: pattern prevalence (% of molecules with at least one match; ratios of P7 to P2 and P3, floored at 0.001 %)', md(p))
    if (OUT / 'q5_pathways.csv').exists():
        pw = pd.read_csv(OUT / 'q5_pathways.csv')
        for c in pw.columns[1:]:
            pw[c] = pw[c].map(lambda v: f(v, 2))
        sec('Q5 table D: NPClassifier pathway (% of molecules)', md(pw))
        sa = pd.read_csv(OUT / 'q5_sugar_agreement.csv')
        for c in sa.columns[1:]:
            sa[c] = sa[c].map(lambda v: f(v, 2))
        sec('Q5 table E: sugar-ring SMARTS against COCONUT\'s own annotations (% of COCONUT molecules)', md(sa))
    # Q6 Seven Golden Rules
    q6 = pd.read_csv(OUT / 'q6_kf_retention.csv')
    t = q6.copy()
    t['n'] = t['n'].map('{:,}'.format)
    for c in t.columns[3:]:
        t[c] = t[c].map(lambda v: f(v, 3))
    t.columns = ['pop', 'bin', 'n', 'in rule element set', 'rule 1 counts', 'rule 2 LEWIS+SENIOR', 'rule 4 H/C common', 'rule 4 H/C extended', 'rule 5 ratios common',
                 'rule 5 ratios extended', 'rule 6 HNOPS', 'rules 1,2,4,5,6 common', 'rules 1,2,4,5,6 extended']
    sec('Q6 table A: Seven Golden Rules retention (% passing)', md(t))
    # proposed thresholds
    for tag in ('q9999', 'q999'):
        th = json.loads((OUT / f'bounds_thresholds_{tag}.json').read_text())
        rows = []
        for b in BIN_NAMES:
            cc = th['count_caps'][b]; rc = th['ratio_caps'][b]
            rows.append({'mass bin': b, 'max C/H/N/O/P/S': '/'.join(str(cc[k]) for k in ['C', 'H', 'N', 'O', 'P', 'S']),
                         'max F/Cl/Br/I': '/'.join(str(cc[k]) for k in ['F', 'Cl', 'Br', 'I']), 'min C': th['c_min'][b],
                         'H/C range': f"{th['hc_min'][b]}-{th['hc_max'][b]}", 'max N/C': rc['N_C'], 'max O/C': rc['O_C'], 'max P/C': rc['P_C'],
                         'max S/C': rc['S_C'], 'max X/C': rc['hal_C'], 'RDBE range': f"0-{th['rdbe_adj_max'][b]}"})
        sec(f'Q6 table B ({tag}): proposed formula bounds derived from COCONUT ({th["source"]}; n = {th["n_coconut_gated"]:,} of {th["n_coconut"]:,})', md(pd.DataFrame(rows))
            + f"\n\nStructure caps (per molecule, all bins): {json.dumps(th['struct_caps'])}; forbidden groups (COCONUT prevalence below the level): {', '.join(th['forbidden_groups'])}; soft: {json.dumps(th['soft'])}")
    for tag in ('q9999', 'q999'):
        path = OUT / f'q9_retention_{tag}.csv'
        if not path.exists():
            continue
        r = pd.read_csv(path)
        keep = ['pop', 'bin', 'n', 'F1_elements_CHNOPS_FClBrI', 'S1_neutral_single_closed_shell', 'formula_all', 'structure_all', 'all', 'soft_np_min', 'soft_sa_max']
        t = r[keep].copy()
        t['n'] = t['n'].map('{:,}'.format)
        for c in keep[3:]:
            t[c] = t[c].map(lambda v: f(v, 3))
        t.columns = ['pop', 'bin', 'n', 'F1 elements', 'S1 neutral single closed-shell', 'all formula bounds', 'all structure bounds', 'all hard bounds', 'soft NP-likeness', 'soft SA']
        sec(f'Q6/Q9 table C ({tag}): retention of the proposed bounds (% passing; for P7 the complement is the pruning)', md(t))
        sg = pd.read_csv(OUT / f'q9_single_bounds_{tag}.csv')
        t = sg.drop(columns=['tag']).copy()
        for c in t.columns[1:]:
            t[c] = t[c].map(lambda v: f(v, 3))
        sec(f'Q9 table D ({tag}): each single bound, % of molecules it removes', md(t))
    # Q7
    q7 = pd.read_csv(OUT / 'q7_formula_space.csv')
    t = q7[['M', 'centre', 'centre_mass', 'tol_mDa', 'i_permissive_maxvalence', 'i_ground_valence_rdbe_ge0', 'i_ground_CHNOPS_only', 'ii_kf_common', 'ii_kf_extended',
            'iii_proposed_generous_q9999', 'iii_generous_CHNOPS_only', 'iii_proposed_tight_q999', 'obs_coconut_formulas', 'obs_tierA_formulas', 'obs_pool_formulas',
            'obs_pool_formulas_in_10_elements', 'obs_pool_formulas_pass_generous', 'obs_pool_formulas_pass_tight', 'obs_pool_rows', 'obs_tierA_rows', 'obs_coconut_rows']].copy()
    t.columns = ['M', 'centre', 'centre (Da)', '+/- mDa', '(i) permissive (SENIOR max valence)', '(i) ground valence, RDBE >= 0', '(i) ground, CHNOPS only', '(ii) KF common',
                 '(ii) KF extended', '(iii) generous', '(iii) generous, CHNOPS only', '(iii) tight', 'COCONUT formulas', 'tier A formulas', 'pool formulas', 'pool formulas in 10 elements',
                 'pool formulas passing generous', 'pool formulas passing tight', 'pool rows', 'tier A rows', 'COCONUT rows']
    sec('Q7 table: candidate formulas within +/-5 ppm (enumerated) and distinct formulas observed (neutral, unlabelled, single-component rows)', md(t))
    # Q8
    fw = pd.read_csv(OUT / 'q8_forward.csv')
    t = fw.copy()
    for c in t.columns[3:]:
        t[c] = t[c].map(lambda v: f(v, 1))
    t.columns = ['pop', 'bin', 'n', '% formula in COCONUT (pool in_coconut rows)', '% formula in COCONUT CSV', '% formula in tier A', '% formula anywhere in pool', 'median pool rows with the formula']
    sec('Q8 table A: formula novelty of the dev panels (other molecules only; every P5/P6 dev molecule\'s own rows removed)', md(t))
    if (OUT / 'q8_reverse.csv').exists():
        rv = pd.read_csv(OUT / 'q8_reverse.csv')
        t = rv.copy()
        for c in ['pct_in_pool_by_key', 'pct_new_formula_not_in_pool', 'pct_new_formula_not_in_tierA', 'pct_new_formula_not_in_coconut']:
            t[c] = t[c].map(lambda v: f(v, 2))
        sec('Q8 table B: NP67 sample, structures new to the pool and their formulas', md(t))
        pl = pd.read_csv(OUT / 'q8_reverse_plausibility.csv')
        for c in pl.columns[1:]:
            if pl[c].dtype != object:
                pl[c] = pl[c].map(lambda v: f(v, 2))
        sec('Q8 table C: plausibility of NP67 structures by formula novelty (%, medians)', md(pl))
        ex = pd.read_csv(OUT / 'q8_reverse_examples.csv')
        sec('Q8 table D: seeded random examples of new NP67 structures whose formula is not in the pool', md(ex))
    if (OUT / 'q8_forward_misses.csv').exists():
        ms = pd.read_csv(OUT / 'q8_forward_misses.csv')
        for c in ms.columns[4:]:
            ms[c] = ms[c].map(lambda v: f(v, 1))
        sec('Q8 table E: dev-panel molecules by whether another pool molecule carries their formula (element profile %, rule passes %)', md(ms))
    # recommended bound table: value at both levels and removal on every population
    TH = {tag: json.loads((OUT / f'bounds_thresholds_{tag}.json').read_text()) for tag in ('q9999', 'q999')}
    SG = {tag: pd.read_csv(OUT / f'q9_single_bounds_{tag}.csv').set_index('bound') for tag in ('q9999', 'q999')}

    def describe(bound, th):
        if bound == 'F1_elements_CHNOPS_FClBrI':
            return 'elements C,H,N,O,P,S,F,Cl,Br,I only'
        if bound == 'F2_even_electron_formula':
            return 'even-electron formula (H+X+N+P even)'
        if bound == 'F3_rdbe_ge_0':
            return 'RDBE (charge-adjusted) >= 0'
        if bound.startswith('F4_count_'):
            el = bound[len('F4_count_'):]
            return f'{el} <= ' + '/'.join(str(th['count_caps'][b][el]) for b in BIN_NAMES)
        if bound == 'F5_HC_range':
            return 'H/C in ' + '/'.join(f"{th['hc_min'][b]}-{th['hc_max'][b]}" for b in BIN_NAMES)
        if bound.startswith('F6_ratio_'):
            k = bound[len('F6_ratio_'):]
            return k.replace('_', '/').replace('hal', 'X') + ' <= ' + '/'.join(str(th['ratio_caps'][b][k]) for b in BIN_NAMES)
        if bound == 'F7_rdbe_max':
            return 'RDBE <= ' + '/'.join(str(th['rdbe_adj_max'][b]) for b in BIN_NAMES)
        if bound == 'F8_C_min':
            return 'C >= ' + '/'.join(str(th['c_min'][b]) for b in BIN_NAMES)
        if bound == 'S1_neutral_single_closed_shell':
            return 'net charge 0, one component, no radical, no isotope label'
        if bound == 'S2_r3_count':
            return f"3-membered rings <= {th['struct_caps']['n_r3']}"
        if bound == 'S3_r4_count':
            return f"4-membered rings <= {th['struct_caps']['n_r4']}"
        if bound.startswith('S4_'):
            k = 'pat_' + bound[3:-len('_count')]
            return f"{bound[3:-len('_count')]} matches <= {th['struct_caps'][k]}"
        if bound == 'S5_no_forbidden_groups':
            return f"none of {len(th['forbidden_groups'])} groups"
        if bound == 'soft_np_min':
            return f"NP-likeness >= {th['soft']['np_min']}"
        if bound == 'soft_sa_max':
            return f"SA <= {th['soft']['sa_max']}"
        return bound

    rows = []
    for bound in SG['q9999'].index:
        g, t_ = SG['q9999'].loc[bound], SG['q999'].loc[bound]
        rows.append({'bound': bound, 'generous value (bins 157-300/300-500/500-800/800-1159)': describe(bound, TH['q9999']),
                     'removed % gen: P2 / P3 / P1 / P5 / P6': ' / '.join(f(g[f'{p}_removed_pct'], 3) for p in ('P2', 'P3', 'P1', 'P5', 'P6')),
                     'removed % gen: P7': f(g['P7_removed_pct'], 3),
                     'tight value': describe(bound, TH['q999']),
                     'removed % tight: P2 / P3 / P1 / P5 / P6': ' / '.join(f(t_[f'{p}_removed_pct'], 3) for p in ('P2', 'P3', 'P1', 'P5', 'P6')),
                     'removed % tight: P7': f(t_['P7_removed_pct'], 3)})
    order = [c for c in SG['q9999'].index]
    rec = pd.DataFrame(rows)
    rec['_k'] = rec['bound'].map(lambda b: (b[0] != 'F', b[0] == 's', b))
    rec = rec.sort_values('_k').drop(columns='_k')
    sec('Recommended bound table: each bound at the generous (COCONUT q99.99) and tight (q99.9) level, with the share of each population it removes on its own', md(rec))
    if (OUT / 'q9_crowding.csv').exists():
        cw = pd.read_csv(OUT / 'q9_crowding.csv')
        for c in ('median', 'q25', 'q75', 'mean', 'pct_targets_zero'):
            cw[c] = cw[c].map(lambda v: f(v, 1))
        sec('Q9 table E: NP67 structures new to the pool within +/-5 ppm of each dev-panel molecule (sample counts x 32.94)', md(cw))
    (OUT / 'notes_tables.md').write_text('\n'.join(S))
    log(f'wrote out/notes_tables.md ({len(S)} tables)')
