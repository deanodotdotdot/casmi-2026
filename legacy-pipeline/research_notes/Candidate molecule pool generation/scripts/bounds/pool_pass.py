"""Full pass over the 93 M pool rows: per formula, the number of rows overall / in tier A / flagged in_coconut, with the
final-slice keys excluded before anything is computed; plus the rows belonging to the dev panels' own molecules (P5, P6)
so that they can be subtracted (a panel molecule must not count as its own formula precedent), and the sorted set of
64-bit key codes for membership tests.  Reads one row group per task, never holds all SMILES in one list.

Output: out/pool_formula_counts.parquet (formula, n_total, n_tierA, n_coconut),
        out/pool_panel_rows.parquet (molecule_key, formula, tier, in_coconut, mass)
        out/pool_key_codes.npy (sorted uint64 codes of every pool molecule_key).
Run: .venv/bin/python -I -B pool_pass.py
"""
import sys
sys.path.insert(0, '/tmp/claude-1001/-home-dean-mass-spec/2677d3d2-19ce-4ce3-868b-86cf541dc592/scratchpad/bounds')
from common import *  # noqa: F401,F403
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
from collections import defaultdict
from multiprocessing import get_context

WORKERS = int(os.environ.get("BOUNDS_WORKERS", "28"))
_G = {}


def key_codes(arr):
    """uint64 code of 14-letter keys: base 26 with wrap-around; rows whose key is not 14 A-Z letters get code 0 and are reported."""
    arr = arr.combine_chunks() if hasattr(arr, 'combine_chunks') else arr
    off = np.frombuffer(arr.buffers()[1], dtype=np.int64)[arr.offset:arr.offset + len(arr) + 1]
    data = np.frombuffer(arr.buffers()[2], dtype=np.uint8)
    lens = np.diff(off)
    ok = lens == 14
    if ok.all():
        A = data[off[0]:off[-1]].reshape(-1, 14)
    else:
        A = np.zeros((len(arr), 14), dtype=np.uint8)
        s = arr.to_pylist()
        for i, x in enumerate(s):
            if ok[i]:
                A[i] = np.frombuffer(x.encode(), dtype=np.uint8)
    ok2 = ok & ((A >= 65) & (A <= 90)).all(axis=1)
    codes = np.zeros(len(arr), dtype=np.uint64)
    for i in range(14):
        codes = codes * np.uint64(26) + (A[:, i].astype(np.uint64) - np.uint64(65))
    codes[~ok2] = 0
    return codes, int((~ok2).sum())


def task(args):
    rg, excl_path, panel_path = args
    if not _G:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog('rdApp.*')
        _G['excl'] = set(open(excl_path).read().split())
        _G['panel'] = set(open(panel_path).read().split())
    from rdkit import Chem
    f = pq.ParquetFile(POOL)
    t = f.read_row_group(rg, columns=['molecule_key', 'smiles', 'tier', 'in_coconut', 'exact_mass'])
    keyarr = t.column('molecule_key').combine_chunks()
    codes, nbad = key_codes(keyarr)
    keys = keyarr.to_pylist()
    tiers = t.column('tier').to_pylist()
    coco = t.column('in_coconut').to_pylist()
    mass = t.column('exact_mass').to_pylist()
    smiles = t.column('smiles').to_pylist()
    counts = defaultdict(lambda: [0, 0, 0])
    panel_rows = []
    n_excl = n_fail = 0
    excl, panel = _G['excl'], _G['panel']
    for key, smi, tier, inc, m in zip(keys, smiles, tiers, coco, mass):
        if key in excl:
            n_excl += 1
            continue
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None or mol.GetNumAtoms() == 0:
            n_fail += 1
            continue
        fm = mol_formula(mol)
        c = counts[fm]
        c[0] += 1
        if tier == 'A':
            c[1] += 1
        if inc:
            c[2] += 1
        if key in panel:
            panel_rows.append((key, fm, tier, bool(inc), m))
    return rg, dict(counts), panel_rows, n_excl, n_fail, codes, nbad


if __name__ == '__main__':
    t0 = time.time()
    panel_keys = set()
    for p in ('P5', 'P6'):
        panel_keys |= set(pd.read_parquet(DATA / f'{p}.parquet', columns=['molecule_key'])['molecule_key'])
    panel_path = OUT / 'panel_keys.txt'
    panel_path.write_text('\n'.join(sorted(panel_keys)) + '\n')
    excl_path = DATA / 'excl_keys.txt'
    assert excl_path.exists()
    f = pq.ParquetFile(POOL)
    nrg = f.metadata.num_row_groups
    log(f'pool pass over {nrg} row groups; {len(panel_keys)} panel keys')
    total = defaultdict(lambda: [0, 0, 0])
    panel_rows, all_codes = [], []
    n_excl = n_fail = n_bad = 0
    ctx = get_context('spawn')
    done = 0
    with ctx.Pool(WORKERS) as pool:
        for rg, counts, prows, ne, nf, codes, nb in pool.imap_unordered(task, [(i, str(excl_path), str(panel_path)) for i in range(nrg)], chunksize=1):
            for k, v in counts.items():
                c = total[k]
                c[0] += v[0]; c[1] += v[1]; c[2] += v[2]
            panel_rows.extend(prows); n_excl += ne; n_fail += nf; n_bad += nb
            all_codes.append(codes)
            done += 1
            if done % 10 == 0:
                log(f'{done}/{nrg} row groups; {len(total):,} distinct formulas so far; {time.time()-t0:.0f}s')
    out = pd.DataFrame([(k, v[0], v[1], v[2]) for k, v in total.items()], columns=['formula', 'n_total', 'n_tierA', 'n_coconut'])
    out = out.sort_values('formula').reset_index(drop=True)
    out.to_parquet(OUT / 'pool_formula_counts.parquet', index=False)
    pd.DataFrame(panel_rows, columns=['molecule_key', 'formula', 'tier', 'in_coconut', 'mass']).to_parquet(OUT / 'pool_panel_rows.parquet', index=False)
    codes = np.sort(np.concatenate(all_codes))
    np.save(OUT / 'pool_key_codes.npy', codes)
    log(f'done: {len(out):,} distinct formulas; {int(out.n_total.sum()):,} rows counted; {n_excl} final-slice rows excluded; {n_fail} unparsed; {n_bad} non-14-letter keys; {len(codes):,} key codes; {time.time()-t0:.0f}s')
