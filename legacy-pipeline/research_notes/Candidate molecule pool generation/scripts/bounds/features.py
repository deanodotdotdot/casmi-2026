"""Compute the molecule feature table for each population (features/P*.parquet).

Every population row (after the final-slice exclusion done in build_pops.py) gets RDKit features (common.featurize_batch);
rows RDKit cannot parse and rows outside 157-1159 Da by CalcExactMolWt(mol) are counted and dropped.
Run: .venv/bin/python -I -B features.py [P1 P2 ...]
"""
import sys
sys.path.insert(0, '/tmp/claude-1001/-home-dean-mass-spec/2677d3d2-19ce-4ce3-868b-86cf541dc592/scratchpad/bounds')
from common import *  # noqa: F401,F403
import numpy as np, pandas as pd
from multiprocessing import get_context

WORKERS = int(os.environ.get("BOUNDS_WORKERS", "28"))


def chunks(seq, n):
    return [seq[i:i + n] for i in range(0, len(seq), n)]


def run(pop, pool):
    t0 = time.time()
    df = pd.read_parquet(DATA / f'{pop}.parquet')
    col = 'canonical_smiles' if pop == 'P2' else 'smiles'
    smi = df[col].tolist()
    res_X, res_f = [], []
    for X, f in pool.imap(featurize_batch, chunks(smi, 3000), chunksize=1):
        res_X.append(X); res_f.extend(f)
    X = np.vstack(res_X)
    out = pd.DataFrame(X, columns=NUMERIC)
    out['formula'] = res_f
    out['i'] = np.arange(len(out))
    n_all = len(out)
    n_noparse = int(out['mass'].isna().sum())
    in_range = (out['mass'] >= MASS_LO) & (out['mass'] <= MASS_HI)
    out = out[in_range].reset_index(drop=True)
    out.to_parquet(FEAT / f'{pop}.parquet', index=False)
    log(f'{pop}: {n_all} rows; {n_noparse} did not parse; {n_all-n_noparse-len(out)} outside 157-1159 Da; {len(out)} kept; {time.time()-t0:.0f}s')


if __name__ == '__main__':
    want = sys.argv[1:] or POPS
    ctx = get_context('spawn')
    with ctx.Pool(WORKERS) as pool:
        for p in want:
            if (FEAT / f'{p}.parquet').exists():
                log(f'{p} exists, skipping'); continue
            run(p, pool)
