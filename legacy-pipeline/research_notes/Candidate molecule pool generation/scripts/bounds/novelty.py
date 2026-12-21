"""Q8 formula novelty.
Forward: for each dev molecule of the absent cohort (P5) and the temporal panel (P6), is its molecular formula (RDKit Hill
formula of its SMILES, H included, charge ignored) carried by another molecule in COCONUT (pool rows flagged in_coconut;
cross-checked against the COCONUT CSV), in tier A, or anywhere in the pool?  The rows of every P5/P6 dev molecule (their
own pool rows, matched by molecule_key) are removed from the reference sets first, so a panel molecule is never its own
precedent nor another panel molecule's.  Final-slice rows were removed in pool_pass.py.
Reverse: for the NP67 sample (P7), which structures are new to the pool (neither the metric key nor the InChIKey block of
the generated SMILES is a pool molecule_key), and which of those carry a formula the pool does not hold?
Run after pool_pass.py and features.py: .venv/bin/python -I -B novelty.py [forward]
"""
import sys
sys.path.insert(0, '/tmp/claude-1001/-home-dean-mass-spec/2677d3d2-19ce-4ce3-868b-86cf541dc592/scratchpad/bounds')
from common import *  # noqa: F401,F403
import rules
import numpy as np, pandas as pd, pyarrow as pa
from pool_pass import key_codes


def codes_of(keys):
    arr = pa.array([k if isinstance(k, str) else '' for k in keys], type=pa.large_string())
    c, _ = key_codes(arr)
    return c


def in_sorted(codes, sorted_codes):
    i = np.searchsorted(sorted_codes, codes)
    i = np.minimum(i, len(sorted_codes) - 1)
    return (sorted_codes[i] == codes) & (codes != 0)


if __name__ == '__main__':
    fc = pd.read_parquet(OUT / 'pool_formula_counts.parquet').set_index('formula')
    pr = pd.read_parquet(OUT / 'pool_panel_rows.parquet')
    sub = pr.assign(tA=(pr.tier == 'A').astype(int), co=pr.in_coconut.astype(int), one=1).groupby('formula')[['one', 'tA', 'co']].sum()
    ref = fc.join(sub, how='left').fillna(0)
    ref['ex_total'] = ref.n_total - ref.one
    ref['ex_tierA'] = ref.n_tierA - ref.tA
    ref['ex_coconut'] = ref.n_coconut - ref.co
    assert (ref[['ex_total', 'ex_tierA', 'ex_coconut']] >= 0).all().all()
    # COCONUT CSV cross-check set (P2 features joined to its metric keys; panel molecules removed)
    p2 = pd.read_parquet(FEAT / 'P2.parquet', columns=['formula', 'i'])
    p2k = pd.read_parquet(DATA / 'P2.parquet', columns=['metric_key'])
    p2['key'] = p2k['metric_key'].to_numpy()[p2['i'].to_numpy()]
    panel_keys = set(open(OUT / 'panel_keys.txt').read().split())
    csv_formulas = set(p2.loc[~p2.key.isin(panel_keys), 'formula'])
    log(f'reference: {len(ref):,} pool formulas; {len(pr):,} panel-own pool rows removed; COCONUT CSV formulas (all masses, panel removed) {len(csv_formulas):,}')

    rows, detail = [], []
    for pop in ('P5', 'P6'):
        f = pd.read_parquet(FEAT / f'{pop}.parquet')
        f['bin'] = bin_index(f['mass'])
        r = ref.reindex(f['formula'])
        f['in_coconut'] = (r['ex_coconut'].fillna(0).to_numpy() > 0)
        f['in_coconut_csv'] = f['formula'].isin(csv_formulas).to_numpy()
        f['in_tierA'] = (r['ex_tierA'].fillna(0).to_numpy() > 0)
        f['in_pool'] = (r['ex_total'].fillna(0).to_numpy() > 0)
        f['pool_rows_same_formula'] = r['ex_total'].fillna(0).to_numpy()
        f['pop'] = pop
        detail.append(f[['pop', 'mass', 'formula', 'bin', 'in_coconut', 'in_coconut_csv', 'in_tierA', 'in_pool', 'pool_rows_same_formula'] + rules.ELEM])
        for g in ['all'] + list(range(4)):
            s = f if g == 'all' else f[f['bin'] == g]
            rows.append(dict(pop=pop, bin=g if g == 'all' else BIN_NAMES[g], n=len(s),
                             pct_formula_in_coconut=100 * s.in_coconut.mean(), pct_formula_in_coconut_csv=100 * s.in_coconut_csv.mean(),
                             pct_formula_in_tierA=100 * s.in_tierA.mean(), pct_formula_in_pool=100 * s.in_pool.mean(),
                             median_pool_rows_same_formula=float(np.median(s.pool_rows_same_formula)) if len(s) else np.nan))
    fwd = pd.DataFrame(rows)
    fwd.to_csv(OUT / 'q8_forward.csv', index=False)
    det = pd.concat(detail, ignore_index=True)
    det.to_parquet(OUT / 'q8_forward_detail.parquet', index=False)
    print(fwd.to_string())
    miss = det[~det.in_pool]
    print('\nformulas absent from the pool (forward):', len(miss))
    print(miss[['pop', 'mass', 'formula']].head(40).to_string())

    if 'forward' in sys.argv[1:]:
        sys.exit(0)
    # ---- reverse: NP67 sample
    p7 = pd.read_parquet(FEAT / 'P7.parquet')
    p7d = pd.read_parquet(DATA / 'P7.parquet', columns=['metric_key', 'block', 'smiles', 'pathway'])
    idx = p7['i'].to_numpy()
    p7['metric_key'] = p7d['metric_key'].to_numpy()[idx]
    p7['block'] = p7d['block'].to_numpy()[idx]
    p7['smiles'] = p7d['smiles'].to_numpy()[idx]
    codes = np.load(OUT / 'pool_key_codes.npy')
    in_pool_key = in_sorted(codes_of(p7['metric_key']), codes) | in_sorted(codes_of(p7['block']), codes)
    p7['new'] = ~in_pool_key
    p7['formula_in_pool'] = p7['formula'].isin(fc.index).to_numpy()
    p7['formula_in_tierA'] = p7['formula'].map(fc['n_tierA']).fillna(0).to_numpy() > 0
    p7['formula_in_coconut'] = p7['formula'].map(fc['n_coconut']).fillna(0).to_numpy() > 0
    p7['bin'] = bin_index(p7['mass'])
    rows = []
    for g in ['all'] + list(range(4)):
        s = p7 if g == 'all' else p7[p7['bin'] == g]
        nw = s[s.new]
        rows.append(dict(bin=g if g == 'all' else BIN_NAMES[g], n=len(s), pct_in_pool_by_key=100 * (~s.new).mean(), n_new=len(nw),
                         pct_new_formula_not_in_pool=100 * (~nw.formula_in_pool).mean(), pct_new_formula_not_in_tierA=100 * (~nw.formula_in_tierA).mean(),
                         pct_new_formula_not_in_coconut=100 * (~nw.formula_in_coconut).mean(),
                         distinct_new_formulas=nw.formula.nunique(), distinct_new_formulas_not_in_pool=nw.formula[~nw.formula_in_pool].nunique()))
    rev = pd.DataFrame(rows)
    rev.to_csv(OUT / 'q8_reverse.csv', index=False)
    print(rev.to_string())
    keep = ['mass', 'formula', 'new', 'formula_in_pool', 'formula_in_tierA', 'formula_in_coconut', 'bin', 'i', 'smiles']
    p7[keep].to_parquet(OUT / 'q8_reverse_detail.parquet', index=False)
    # plausibility of the new structures by whether their formula is known to the pool
    x = rules.derive(p7)
    k = rules.kf_rules(p7, x)
    bg = rules.proposed_bounds(p7, x, tag='q9999')
    bt = rules.proposed_bounds(p7, x, tag='q999')
    groups = {'new, formula in pool': p7.new & p7.formula_in_pool, 'new, formula not in pool': p7.new & ~p7.formula_in_pool,
              'in pool (by key)': ~p7.new}
    rows = []
    for name, m in groups.items():
        m = m.to_numpy()
        s = p7[m]
        rows.append(dict(group=name, n=int(m.sum()), pct_of_sample=100 * m.mean(), median_mass=float(s.mass.median()),
                         pct_pass_kf_common=100 * k.kf_all_common.to_numpy()[m].mean(), pct_pass_generous=100 * bg['all'].to_numpy()[m].mean(),
                         pct_pass_generous_formula=100 * bg['formula_all'].to_numpy()[m].mean(), pct_pass_tight=100 * bt['all'].to_numpy()[m].mean(),
                         pct_has_N=100 * (s.N > 0).mean(), pct_has_S=100 * (s.S > 0).mean(), pct_has_P=100 * (s.P > 0).mean(),
                         pct_has_halogen=100 * ((s.F + s.Cl + s.Br + s.I) > 0).mean(), median_heteroatoms=float((s.N + s.O + s.P + s.S + s.F + s.Cl + s.Br + s.I).median()),
                         median_np=float(s.np.median()), median_sa=float(s.sa.median()), median_rdbe=float(np.nanmedian(x.rdbe_adj.to_numpy()[m])),
                         pct_charged_or_radical=100 * ((s.netq != 0) | (s.n_rad > 0) | (s.n_pos + s.n_neg > 0)).mean()))
    pl = pd.DataFrame(rows)
    pl.to_csv(OUT / 'q8_reverse_plausibility.csv', index=False)
    print(pl.round(3).to_string())
    # the most frequent novel formulas and random examples (seeded)
    nf = p7[p7.new & ~p7.formula_in_pool]
    print('\nmost frequent formulas not in the pool among new NP67 structures:')
    print(nf.formula.value_counts().head(15).to_string())
    ex = nf.sample(min(15, len(nf)), random_state=0)[['mass', 'formula', 'smiles']]
    ex.to_csv(OUT / 'q8_reverse_examples.csv', index=False)
    print(ex.to_string())
    log('wrote out/q8_*')
