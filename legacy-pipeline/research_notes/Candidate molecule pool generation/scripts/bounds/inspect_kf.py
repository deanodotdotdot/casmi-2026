"""List P1/P5/P6 molecules failing the Seven Golden Rules (common ranges), with the failing rules.  Run: python -I -B inspect_kf.py"""
import sys
sys.path.insert(0, '/tmp/claude-1001/-home-dean-mass-spec/2677d3d2-19ce-4ce3-868b-86cf541dc592/scratchpad/bounds')
from common import *  # noqa
import rules, pandas as pd, numpy as np
cols = ['kf_domain', 'kf1_counts', 'kf2_lewis_senior', 'kf4_hc_common', 'kf5_ratio_common', 'kf6_hnops']
for pop in ('P1', 'P5', 'P6'):
    f = pd.read_parquet(FEAT / f'{pop}.parquet'); dd = pd.read_parquet(DATA / f'{pop}.parquet')
    k = rules.kf_rules(f)
    for i in np.flatnonzero(~k['kf_all_common'].to_numpy()):
        print(pop, f"{f.mass.iloc[i]:.3f}", f.formula.iloc[i], dd.smiles.iloc[int(f.i.iloc[i])][:90], [c for c in cols if not k.iloc[i][c]])
