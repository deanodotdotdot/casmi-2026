"""The development grid of the analogue settings (rankers/analogue/README.md, "Choices, and how they were made"): on a
seeded sample of tier 2's class-2 molecules (the training tier), the analogue search once per molecule, then for each
setting (the minimum of matched peaks, the similarity that picks the analogues, their number, the power p) the MRR@25
and the within-formula MRR of max_j T_cj s_j^p (s_j: the picking similarity) and of the count of analogues with
T >= 0.5, each alone over S4's first 100 (ties by S4's position).

  .venv/bin/python -I rankers/analogue/dev_grid.py 2 500 > results/rankers/analogue/dev_grid.txt
"""
import sys, time, itertools
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent.parent))  # run as a script under python -I
import numpy as np, pandas as pd
import predict.scorers.analogue as A
from benchmark.conditions import library_mask
from predict import LIBRARY
from predict.scorers import Context, MoleculeInput
from predict.search import Library
from rankers.common import raw_rows, candidate_table, key_smiles
from concurrent.futures import ThreadPoolExecutor
tier, n = int(sys.argv[1]), int(sys.argv[2])
lib = Library(LIBRARY)
visible = library_mask(lib.molecule_key, lib.observation_key, tier, 'class2')
sc = A.AnalogueScorer()
sc.prepare(Context("benchmark", library=lib, visible=visible, processes=4, log=print, key=(tier,'class2')))
rows = raw_rows(tier)
df = candidate_table(tier, False, ['condition','molecule_id','candidate_key','position','is_answer','composition'])
df = df[df.condition == 'class2']
mids = sorted(df.molecule_id.unique())
rng = np.random.default_rng(1); mids = sorted(rng.choice(mids, n, replace=False))
df = df[df.molecule_id.isin(set(mids))]
smiles = key_smiles()
t = time.time()
res = {}
with ThreadPoolExecutor(4) as ex:
    for mid in mids:
        specs = A.query_spectra(rows[mid])
        res[mid] = list(ex.map(sc.search, specs))
print(f"search {time.time()-t:.0f}s for {n} molecules", flush=True)
groups = {mid: g.sort_values('position') for mid, g in df.groupby('molecule_id')}
def evaluate(col_vals):
    rr, wf = [], []
    for mid, g in groups.items():
        v = col_vals[mid]; v = np.where(np.isnan(v), -np.inf, v)
        pos = g.position.to_numpy(); ans = g.is_answer.to_numpy()
        o = np.lexsort((pos, -v)); r = np.flatnonzero(ans[o])
        rr.append(1/(r[0]+1) if len(r) and r[0] < 25 else 0)
        if ans.any():
            comp = g.composition.to_numpy()[ans][0]; m = g.composition.to_numpy() == comp
            o = np.lexsort((pos[m], -v[m])); r = np.flatnonzero(ans[m][o]); wf.append(1/(r[0]+1))
    return np.mean(rr), np.mean(wf)
base = {mid: -g.position.to_numpy().astype(float) for mid, g in groups.items()}
print('S4 order', evaluate(base))
for mm, sim, nan in itertools.product((2, 3, 4, 6), ('cos', 'ent'), (30, 100, 300)):
    A.MIN_MATCHED, A.SIM, A.N_ANALOGUES = mm, sim, nan
    out = {p: {} for p in (1, 2, 3, 4, 6)}; n50 = {}; zero = {}
    for mid, g in groups.items():
        an = sc.analogues(res[mid])
        st = sc.structures
        ks = [k for k in an if k in st.row]
        fps = sc.candidate_fps([smiles[k] for k in g.candidate_key])
        okc = np.array([f is not None for f in fps])
        if not ks or not okc.any():
            for p in out: out[p][mid] = np.full(len(g), np.nan)
            n50[mid] = np.full(len(g), np.nan); continue
        s = np.array([an[k][0] for k in ks]); B = st.fp[[st.row[k] for k in ks]]
        T = np.full((len(g), len(ks)), np.nan); T[okc] = A.tanimoto(np.stack([f for f in fps if f is not None]), B)
        for p in out: out[p][mid] = (T * np.clip(s, 0, None) ** p).max(axis=1)
        n50[mid] = (T >= 0.5).sum(axis=1).astype(float)
    line = ' '.join(f"p{p} {evaluate(out[p])[0]:.3f}/{evaluate(out[p])[1]:.3f}" for p in out)
    print(f"min_matched {mm} sim {sim} N {nan}: {line}  n50 {evaluate(n50)[0]:.3f}/{evaluate(n50)[1]:.3f}", flush=True)
