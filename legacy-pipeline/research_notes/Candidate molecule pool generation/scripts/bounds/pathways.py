"""Q5 NPClassifier pathway distributions: COCONUT's own np_classifier_pathway (P2), the NP67 file's pathway column (P7),
and P1/P3/P4 molecules joined to COCONUT by metric key (molecule_key == COCONUT metric key).  Also COCONUT's own sugar
annotations against the sugar-ring SMARTS of common.PATTERNS (agreement check).
Run after features.py: .venv/bin/python -I -B pathways.py
"""
import sys
sys.path.insert(0, '/tmp/claude-1001/-home-dean-mass-spec/2677d3d2-19ce-4ce3-868b-86cf541dc592/scratchpad/bounds')
from common import *  # noqa: F401,F403
import numpy as np, pandas as pd


def dist(series, name):
    s = series.fillna('(none)').astype(str)
    s = s.where(s.str.strip() != '', '(none)')
    vc = s.value_counts()
    return pd.DataFrame({'pathway': vc.index, name: 100 * vc.values / len(s)})


if __name__ == '__main__':
    p2 = pd.read_parquet(FEAT / 'P2.parquet', columns=['i', 'pat_pyranose', 'pat_furanose', 'pat_pyranose_glycosidic', 'pat_furanose_glycosidic'])
    meta = pd.read_parquet(DATA / 'P2.parquet')
    m = meta.iloc[p2['i'].to_numpy()].reset_index(drop=True)
    p2 = pd.concat([p2.reset_index(drop=True), m], axis=1)
    out = dist(p2['np_classifier_pathway'], f'P2 COCONUT (n={len(p2):,})')
    key2path = dict(zip(meta['metric_key'], meta['np_classifier_pathway']))
    for pop in ('P1', 'P3', 'P4'):
        f = pd.read_parquet(FEAT / f'{pop}.parquet', columns=['i'])
        d = pd.read_parquet(DATA / f'{pop}.parquet', columns=['molecule_key'])
        keys = d['molecule_key'].to_numpy()[f['i'].to_numpy()]
        path = pd.Series([key2path.get(k, '__absent__') for k in keys])
        inc = path != '__absent__'
        out = out.merge(dist(path[inc], f'{pop} in COCONUT (n={int(inc.sum()):,} of {len(path):,})'), on='pathway', how='outer')
    if (FEAT / 'P7.parquet').exists():
        f = pd.read_parquet(FEAT / 'P7.parquet', columns=['i'])
        d = pd.read_parquet(DATA / 'P7.parquet', columns=['pathway'])
        out = out.merge(dist(pd.Series(d['pathway'].to_numpy()[f['i'].to_numpy()]), f'P7 NP67 file label (n={len(f):,})'), on='pathway', how='outer')
    out = out.fillna(0).sort_values(out.columns[1], ascending=False)
    out.to_csv(OUT / 'q5_pathways.csv', index=False)
    print(out.head(25).to_string())
    # sugar SMARTS against COCONUT's own flags
    sm = (p2.pat_pyranose + p2.pat_furanose) > 0
    gl = (p2.pat_pyranose_glycosidic + p2.pat_furanose_glycosidic) > 0
    rows = []
    for col in ('contains_ring_sugars', 'contains_sugar', 'np_classifier_is_glycoside'):
        flag = p2[col].astype(str).str.lower().eq('true')
        rows.append(dict(coconut_flag=col, pct_flag=100 * flag.mean(), pct_smarts_sugar=100 * sm.mean(), pct_smarts_glycoside=100 * gl.mean(),
                         pct_flag_and_smarts_sugar=100 * (flag & sm).mean(), pct_flag_not_smarts=100 * (flag & ~sm).mean(), pct_smarts_not_flag=100 * (~flag & sm).mean()))
    s = pd.DataFrame(rows)
    s.to_csv(OUT / 'q5_sugar_agreement.csv', index=False)
    print(s.to_string())
