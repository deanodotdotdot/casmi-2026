"""List the P1/P5/P6 molecules that fail a proposed bound (out-of-sample check).  Run: python -I -B inspect_fail.py TAG"""
import sys
sys.path.insert(0, '/tmp/claude-1001/-home-dean-mass-spec/2677d3d2-19ce-4ce3-868b-86cf541dc592/scratchpad/bounds')
from common import *  # noqa
import rules, pandas as pd, numpy as np
tag = sys.argv[1] if len(sys.argv) > 1 else 'q9999'
for pop in ('P1', 'P5', 'P6'):
    f = pd.read_parquet(FEAT / f'{pop}.parquet'); dd = pd.read_parquet(DATA / f'{pop}.parquet')
    b = rules.proposed_bounds(f, None, tag=tag)
    names = [c for c in b.columns if c[:1] in 'FS' and c not in ('formula_all', 'structure_all')]
    bad = ~b['all']
    for i in np.flatnonzero(bad.to_numpy()):
        fails = [c for c in names if not b.iloc[i][c]]
        print(pop, f"{f.mass.iloc[i]:.3f}", f.formula.iloc[i], dd.smiles.iloc[int(f.i.iloc[i])][:110], fails)
