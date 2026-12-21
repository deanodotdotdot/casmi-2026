"""Analogues found in the ranker's embedding space, read beside the default set's terms (17 November 2026).

The analogue term of the default set (`analogue_term.py`) finds library spectra related to the query by a spectral match
under a mass shift. This experiment finds them a second way: the ranker sim67's spectrum tower embeds the reference
spectra (reference_embeddings.py, one spectrum per library molecule), and a molecule's analogues are the library
molecules whose embedding lies nearest to its query spectra's (the cosine caches' query vectors, the same tower). Each
of a molecule's shortlisted candidates then gets

    K(c)      = max over the k nearest library molecules j (cosine s_j >= theta) of s_j^p * Tanimoto(c, j)   ("max")
             or sum over them of softmax(s_j / tau) * Tanimoto(c, j)                                          ("soft")
    emb(c)    = log((EPS + K(c)) / (EPS + the mean of K over the shortlisted candidates of c's formula))
    new score = the default set's score + w * emb(c)     (0 outside the shortlist)

the existing term's form (analogue_term.py: Morgan radius 2, 2,048 bits, Tanimoto 1 for the same key, EPS 0.05, the
equal centring of the default set). The search hides from each molecule every reference spectrum of its own keys (the
`noref` hide file the analogue term of the reading reads), in every condition.

The harness re-orders the default set's library-off run of each evaluation dataset (its ranked.parquet: each molecule's
best 100 with every term), and assembles the library conditions as pipeline_readings.py does (formula-only's promoted
candidates of the condition first), as consensus_term.py of the branch exp-consensus-term does. With w = 0 it gives the
reading's places molecule by molecule. The shortlist is the rows with GLACIER's term (`simulated` not null); the mean of
K over a formula is over the shortlisted rows of that formula among the 100 (the stage's shortlist can hold a few more
rows of the formula, below the 100: a constant per formula, which moves no order inside a formula).

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/embedding_analogues.py neighbours [--datasets ...]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/embedding_analogues.py development
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/embedding_analogues.py choose --variant LABEL --why TEXT
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/embedding_analogues.py stress
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/embedding_analogues.py external
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/embedding_analogues.py page

Writes pipeline/results/isomer_rank/embedding_analogues.json and embedding_analogues.md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.results.isomer_rank.scripts.evaluation_refit import paired  # noqa: E402

TREE = Path(os.environ.get("EMBEDDING_TREE", "/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share"))
VIEW = "up_to_3_spectra"
BASE = "ranker_glacier_fragments_analogues"
DEV = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
EXTERNAL = ("casmi2022_transfer", "casmi2017")
STRESS = "gnps_timstof_stress"
EMB = Path(os.environ.get("EMBEDDING_LIBRARY_MERGE", ROOT / "build" / "isomer_rank" / "reference_embeddings"))  # the merge read (embeddings.npy, spectrum.npy)
WORK = Path(os.environ.get("EMBEDDING_WORK", ROOT / "build" / "isomer_rank" / "embedding_analogues"))
RECORD = Path(os.environ.get("EMBEDDING_RECORD", ROOT / "pipeline" / "results" / "isomer_rank" / "embedding_analogues.json"))
PAGE = ROOT / "pipeline" / "results" / "isomer_rank" / "embedding_analogues.md"
CUT = 25
CONDS = ("nolib", "twins", "noref")
KMAX = 50
EPS = 0.05
L2 = 1e-4
FOLDS = ("0", "1", "2", "3", "4")


def log(m: str) -> None:
    print(time.strftime("%H:%M:%S"), m, flush=True)


# ------------------------------------------------------------------------------------------------ the molecules

def run_dir(ds: str) -> Path:
    return TREE / ds / VIEW / f"isomer_rank_{BASE}_nolib"


def molecules(ds: str) -> pd.DataFrame:
    d = pd.read_parquet(TREE / ds / VIEW / "per_molecule.parquet")
    d["trained_on"] = d.in_cleaned_reference.astype(bool) & ~d.in_legacy_tier1.astype(bool) & ~d.in_legacy_tier2.astype(bool)
    d["reachable"] = d.structure_availability.eq("independently_available")
    d["no_reference_left"] = d.n_target_references_surviving.fillna(0).eq(0)
    d["klass"] = np.where(d.pubchem_only.isna(), "unknown", np.where(d.pubchem_only.fillna(False).astype(bool), "pubchem_only", "annotated"))
    d["fold"] = d.fold.astype(str)
    return d


def population(ds: str) -> set:
    """The molecules a dataset is read on: the development datasets' folds 0 to 4 (Public natural products' never-seen
    only), the stress set's never-seen molecules of folds 0 to 4, every molecule of the external check."""
    d = molecules(ds)
    if ds in EXTERNAL:
        return set(d.index)
    sel = d.fold.isin(FOLDS)
    if ds in ("public_natural_products", STRESS):
        sel &= ~d.trained_on
    return set(d.index[sel])


def ranked(ds: str) -> pd.DataFrame:
    run = run_dir(ds)
    rec = json.loads((run / "record.json").read_text())
    c = rec["config"]
    assert c["weights_set"] == "ranker-glacier-fragments-analogues" and abs(c["q"] - 1 / 3) < 1e-12 and not c.get("annotated_first", False), run
    assert rec["input"].get("reference") is None, f"{run}: not library off"
    r = pq.read_table(run / "ranked.parquet", columns=["molecule_id", "rank", "key", "smiles", "formula_key", "score", "prior", "spectral", "fragment",
                                                       "analogue", "simulated", "promoted"]).to_pandas()
    assert not r.promoted.any()
    return r.sort_values(["molecule_id", "rank"], kind="stable").reset_index(drop=True)


def annotated_of(ds: str, r: pd.DataFrame) -> np.ndarray:
    """Each row's class (the stage's: score.annotated over the isomer stage's flags)."""
    from pipeline.isomer_rank.score import ANNOTATION_FLAGS, annotated
    cand = TREE / ds / VIEW / "formula_to_isomer" / "candidates.parquet"
    cols = [c for c in pq.ParquetFile(cand).schema_arrow.names if c in set(ANNOTATION_FLAGS)]
    t = pq.read_table(cand, columns=["molecule_id", "key", *cols]).to_pandas().drop_duplicates(["molecule_id", "key"])
    t["annotated"] = annotated(t)
    m = r[["molecule_id", "key"]].merge(t[["molecule_id", "key", "annotated"]], on=["molecule_id", "key"], how="left", validate="many_to_one")
    assert m.annotated.notna().all()
    return m.annotated.to_numpy(bool)


def promoted(ds: str, cond: str) -> dict:
    r = pq.read_table(TREE / ds / VIEW / f"isomer_rank_formula_only_{cond}" / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted"]).to_pandas()
    r = r[r.promoted].sort_values(["molecule_id", "rank"])
    return {m: g.key.tolist() for m, g in r.groupby("molecule_id", sort=False)}


# ------------------------------------------------------------------------------------------------ the neighbours

class Library:
    """The reference embeddings (one spectrum per library molecule), with each row's key and polarity."""

    def __init__(self):
        from pipeline.isomer_rank.reference import Reference
        from pipeline.paths import INPUTS
        self.ref = Reference(INPUTS / "isomer_rank" / "reference")
        self.E = np.load(EMB / "embeddings.npy").astype(np.float32)
        self.spec = np.load(EMB / "spectrum.npy")
        self.record = json.loads((EMB / "record.json").read_text())
        kidx = np.asarray(self.ref.spectrum_key, np.int64)[self.spec]
        self.keys = np.array([k.decode() for k in self.ref.keys[kidx]], object)
        add = np.asarray(self.ref.spectrum_adduct, np.int64)[self.spec]
        self.pol = np.array([1 if self.ref.adducts[a].endswith("+") else -1 for a in add], np.int8)
        self.row_of = np.full(self.ref.n, -1, np.int64)
        self.row_of[self.spec] = np.arange(len(self.spec))
        log(f"library: {len(self.spec):,} embedded reference spectra of {len(set(self.keys)):,} keys")


def query_polarity(adducts) -> np.ndarray:
    return np.array([1 if str(a).endswith("+") else -1 for a in adducts], np.int8)


def cmd_neighbours(a) -> None:
    import torch
    from pipeline.isomer_rank.analogue import read_hide
    torch.set_num_threads(a.threads)
    WORK.mkdir(parents=True, exist_ok=True)
    lib = Library()
    E = torch.from_numpy(lib.E)
    lpol = torch.from_numpy(lib.pol.astype(np.int64))
    for ds in a.datasets:
        t0 = time.time()
        rec = json.loads((run_dir(ds) / "record.json").read_text())
        cache = Path(rec["input"]["cosines"])
        sp = pd.read_parquet(cache / "spectra.parquet")
        qv = np.load(cache / "query_vectors.npy", mmap_mode="r")
        pop = population(ds)
        hidden, hinfo = read_hide(TREE / ds / VIEW / "hide_noref.parquet", lib.ref, molecules=pop)
        items = []
        for m, g in sp.groupby("molecule_id", sort=True):
            if m not in pop:
                continue
            q = np.asarray(qv[g.index.to_numpy()], np.float32)
            finite = np.isfinite(q).all(1)
            peaks = g.n_peaks.to_numpy() > 0
            use = finite & peaks if (finite & peaks).any() else finite
            if not use.any():
                continue
            h = lib.row_of[hidden.get(m, np.zeros(0, np.int64))]
            items.append((m, q[use], query_polarity(g.adduct.to_numpy()[use]), h[h >= 0]))
        rows = []
        # batches of molecules: each query spectrum's best KMAX + (the batch's most hidden rows) library rows, under any
        # polarity and under its own; then per molecule its hidden rows dropped, each library row's best over the
        # molecule's spectra, the best KMAX. Exact: a row among a molecule's best KMAX is among the best of the spectrum
        # that gives its best, once that spectrum's hidden rows are dropped.
        for b0 in range(0, len(items), a.batch):
            batch = items[b0:b0 + a.batch]
            Q = torch.from_numpy(np.concatenate([x[1] for x in batch]))
            qp = torch.from_numpy(np.concatenate([x[2] for x in batch]).astype(np.int64))
            S = Q @ E.T  # (the batch's spectra, library rows)
            kk = min(KMAX + max(len(x[3]) for x in batch), S.shape[1])
            tops = {"any": torch.topk(S, kk, dim=1)}
            S.masked_fill_(qp[:, None] != lpol[None, :], -np.inf)
            tops["same"] = torch.topk(S, kk, dim=1)
            # the molecule's query spectra pooled first: their mean embedding, normalised (molecule to molecule)
            M = np.stack([x[1].mean(0) / max(float(np.linalg.norm(x[1].mean(0))), 1e-12) for x in batch]).astype(np.float32)
            tm = torch.topk(torch.from_numpy(M) @ E.T, kk, dim=1)
            tops = {k: (t.values.numpy(), t.indices.numpy()) for k, t in tops.items()}
            off = 0
            for bi, (m, q, _, h) in enumerate(batch):
                n = len(q)
                for mode, (V, I) in [*tops.items(), ("mean", (tm.values.numpy()[bi:bi + 1], tm.indices.numpy()[bi:bi + 1]))]:
                    rng = slice(off, off + n) if mode != "mean" else slice(0, 1)
                    v, i = V[rng].ravel(), I[rng].ravel()
                    keep = np.isfinite(v) & ~np.isin(i, h)
                    v, i = v[keep], i[keep]
                    o = np.argsort(-v, kind="stable")
                    v, i = v[o], i[o]
                    _, first = np.unique(i, return_index=True)
                    first = np.sort(first)[:KMAX]
                    v, i = v[first], i[first]
                    rows.append(pd.DataFrame({"molecule_id": m, "mode": mode, "rank": np.arange(1, len(v) + 1), "key": lib.keys[i], "sim": v}))
                off += n
        out = pd.concat(rows, ignore_index=True)
        out.to_parquet(WORK / f"neighbours_{ds}.parquet", index=False)
        (WORK / f"neighbours_{ds}.json").write_text(json.dumps({"library": lib.record, "hide": hinfo, "molecules": int(out.molecule_id.nunique()),
                                                                 "seconds": round(time.time() - t0, 1)}, indent=1))
        log(f"{ds}: neighbours of {out.molecule_id.nunique():,} molecules ({time.time() - t0:.0f} s); hide {hinfo}")


# ------------------------------------------------------------------------------------------------ the molecules' arrays

class Molecule:
    """One molecule's 100 candidates with what the places and the term need."""

    def __init__(self, mid, g: pd.DataFrame, annotated: np.ndarray, acc: set, prom: dict, neigh: dict, T: dict):
        self.id = mid
        self.score = g.score.to_numpy(np.float64)
        self.fragment = g.fragment.to_numpy(np.float64)
        self.analogue = g.analogue.to_numpy(np.float64)
        self.spectral = g.spectral.to_numpy(np.float64)
        self.simulated = g.simulated.to_numpy(np.float64)
        self.short = g.simulated.notna().to_numpy().copy()
        if not self.short.any():
            self.short[:] = True
        self.fk = g.formula_key.to_numpy()
        self.annotated = annotated
        self.n = len(g)
        keys = g.key.to_numpy(object)
        self.acc = np.array([k in acc for k in keys], bool)
        self.prom = {}
        for c in ("twins", "noref"):
            first = prom[c].get(mid, [])
            pa_ = next((i + 1 for i, k in enumerate(first) if k in acc), None)
            self.prom[c] = (len(first), pa_, np.array([k in set(first) for k in keys], bool))
        self.neigh = neigh  # mode: (sims (k,) desc)
        self.T = T  # mode: (n, k) Tanimoto of every row to the neighbours (0 for rows outside the shortlist)
        self.cache = {}

    def places(self, new: np.ndarray) -> dict:
        out = {}
        idx = np.arange(self.n)
        for cond in CONDS:
            if cond == "nolib":
                P, pa_, mask = 0, None, np.zeros(self.n, bool)
            else:
                P, pa_, mask = self.prom[cond]
            if pa_ is not None:
                out[cond] = float(pa_)
                continue
            cand = np.flatnonzero(self.acc & ~mask)
            if len(cand) == 0:
                out[cond] = np.nan
                continue
            keep = ~mask
            best = np.inf
            for a in cand:
                ahead = keep & ((new > new[a]) | ((new == new[a]) & (idx < a)))
                best = min(best, int(ahead.sum()))
            out[cond] = float(P + 1 + best)
        return out

    def term(self, v: dict) -> np.ndarray:
        key = name_of(v)
        if key in self.cache:
            return self.cache[key]
        out = np.zeros(self.n)
        s = self.neigh.get(v["mode"])
        if s is not None and len(s):
            sel = np.flatnonzero(s >= v["theta"])[: v["k"]]
            if len(sel):
                T = self.T[v["mode"]][:, sel]
                ss = np.clip(s[sel].astype(np.float64), 0, None)
                if v["agg"] == "max":
                    K = (T * ss[None, :] ** v["p"]).max(1)
                else:
                    z = ss / v["tau"]
                    wts = np.exp(z - z.max())
                    K = T @ (wts / wts.sum())
                for f in np.unique(self.fk[self.short]):
                    r = np.flatnonzero(self.short & (self.fk == f))
                    out[r] = np.log(EPS + K[r]) - np.log(EPS + K[r].mean())
        self.cache[key] = out
        return out


class Empty:
    def __init__(self, mid):
        self.id = mid
        self.n = 0

    def places(self, new) -> dict:
        return {c: np.nan for c in CONDS}

    def term(self, v) -> np.ndarray:
        return np.zeros(0)


def load(ds: str, only=None) -> tuple[pd.DataFrame, list]:
    """The dataset's molecules (cached in WORK by the neighbours file's time: the harness's own pickle, never another's)."""
    import pickle
    nbf = WORK / f"neighbours_{ds}.parquet"
    pk = WORK / f"loaded_{ds}_{nbf.stat().st_mtime_ns}.pickle"
    if only is None and pk.exists():
        with open(pk, "rb") as f:
            return pickle.load(f)
    out = _load(ds, only)
    if only is None:
        for old in WORK.glob(f"loaded_{ds}_*.pickle"):
            old.unlink()
        with open(pk, "wb") as f:
            pickle.dump(out, f)
    return out


def _load(ds: str, only=None) -> tuple[pd.DataFrame, list]:
    from pipeline.evaluation import catalog
    from pipeline.isomer_rank import analogue as A
    d = molecules(ds)
    only = population(ds) if only is None else only
    acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
    prom = {c: promoted(ds, c) for c in ("twins", "noref")}
    r = ranked(ds)
    r = r[r.molecule_id.isin(only)].reset_index(drop=True)
    ann = annotated_of(ds, r)
    nb = pd.read_parquet(WORK / f"neighbours_{ds}.parquet")
    st = A.Structures()
    fp_of = {s: A.fingerprint(s) for s in r.smiles.unique()}
    nb_by = {m: {mode: gg.sort_values("rank") for mode, gg in g.groupby("mode")} for m, g in nb.groupby("molecule_id")}
    mols = []
    starts = np.flatnonzero(np.r_[True, r.molecule_id.to_numpy()[1:] != r.molecule_id.to_numpy()[:-1]])
    bounds = np.r_[starts, len(r)]
    for i in range(len(starts)):
        g = r.iloc[bounds[i]:bounds[i + 1]]
        m = g.molecule_id.iat[0]
        short = g.simulated.notna().to_numpy().copy()
        if not short.any():
            short[:] = True
        neigh, T = {}, {}
        keys = g.key.to_numpy(object)
        fps = [fp_of[s] for s in g.smiles]
        valid = np.array([f is not None for f in fps]) & short
        cf = np.stack([f if f is not None else np.zeros(A.N_FP_BYTES, np.uint8) for f in fps])
        for mode, gg in nb_by.get(m, {}).items():
            nk = gg.key.to_numpy(object)
            afp, found = st.of(nk)
            t = A.tanimoto(cf, afp)
            t[:, ~found] = 0.0
            t = np.where(keys[:, None] == nk[None, :], 1.0, t)
            t[~valid] = 0.0
            neigh[mode] = gg.sim.to_numpy(np.float64)
            T[mode] = t
        mols.append(Molecule(m, g, ann[bounds[i]:bounds[i + 1]], acc.get(m, set()), prom, neigh, T))
    seen = set(r.molecule_id)
    for m in sorted(only):
        if m not in seen and m in d.index:
            mols.append(Empty(m))
    return d, mols


# ------------------------------------------------------------------------------------------------ the variants

BASE_VARIANT = {"mode": "any", "k": 20, "agg": "max", "p": 3.0, "tau": 0.05, "theta": -1.0}
VARIANTS = [("max, k 20, p 3 (base)", {}),
            ("max, k 5", {"k": 5}), ("max, k 50", {"k": 50}),
            ("max, k 20, p 10", {"p": 10.0}), ("max, k 20, p 30", {"p": 30.0}),
            ("max, k 20, same mode", {"mode": "same"}),
            ("soft tau 0.02, k 20", {"agg": "soft", "tau": 0.02}), ("soft tau 0.05, k 20", {"agg": "soft", "tau": 0.05}),
            ("soft tau 0.1, k 20", {"agg": "soft", "tau": 0.1}), ("soft tau 0.05, k 5", {"agg": "soft", "tau": 0.05, "k": 5}),
            ("soft tau 0.05, k 50", {"agg": "soft", "tau": 0.05, "k": 50}), ("soft tau 0.05, k 20, same mode", {"agg": "soft", "mode": "same"}),
            ("max, k 50, theta 0.7", {"k": 50, "theta": 0.7}), ("max, k 50, theta 0.8", {"k": 50, "theta": 0.8}),
            ("soft tau 0.05, k 50, theta 0.8", {"agg": "soft", "k": 50, "theta": 0.8}),
            ("max, k 20, p 1", {"p": 1.0}), ("soft tau 0.01, k 20", {"agg": "soft", "tau": 0.01}),
            ("soft tau 0.02, k 50", {"agg": "soft", "tau": 0.02, "k": 50}), ("soft tau 0.02, k 20, same mode", {"agg": "soft", "tau": 0.02, "mode": "same"}),
            ("max, k 20, query mean", {"mode": "mean"}), ("soft tau 0.05, k 20, query mean", {"agg": "soft", "mode": "mean"})]


def name_of(v: dict) -> str:
    return "|".join(f"{k}={v[k]}" for k in BASE_VARIANT)


def rr(place: float) -> float:
    return 0.0 if not (place <= CUT) else 1.0 / place


# ------------------------------------------------------------------------------------------------ the fit

P0 = {"w_alone": [0.0], "joint": [1.0, 1.0, 0.0], "rescale": [1.0, 1.0]}  # the fits: w on the default score; f·l scale, an scale and w; the two scales only


def sets_of(mols: list, v: dict, kind: str):
    """The comparison sets (the shortlisted candidates of the answer's formula and class, at least two): per set the
    offset, the columns and the answer's position."""
    out = []
    for m in mols:
        if not isinstance(m, Molecule) or not m.acc.any():
            continue
        a = np.flatnonzero(m.acc & m.short)
        if not len(a):
            continue
        a = a[0]
        sel = np.flatnonzero(m.short & (m.fk == m.fk[a]) & (m.annotated == m.annotated[a]))
        if len(sel) < 2:
            continue
        if kind == "w_alone":
            off, X = m.score[sel], m.term(v)[sel][:, None]
        else:
            off = (m.score - m.fragment - m.analogue)[sel]
            cols = [m.fragment[sel], m.analogue[sel]] + ([m.term(v)[sel]] if kind == "joint" else [])
            X = np.stack(cols, 1)
        out.append((off, X, int(np.flatnonzero(sel == a)[0])))
    return out


def fit(sets: list, kind: str) -> dict:
    """The conditional log-likelihood of the answer within its set (equal weight per set), an L2 penalty of L2 towards
    the start (the default set's weights)."""
    from scipy.optimize import minimize
    n = len(sets)
    p0 = np.array(P0[kind])

    def f(th):
        val, grad = 0.0, np.zeros_like(th)
        for off, X, a in sets:
            z = off + X @ th
            z = z - z.max()
            p = np.exp(z)
            p /= p.sum()
            val -= np.log(p[a]) / n
            grad -= (X[a] - p @ X) / n
        return val + L2 * ((th - p0) ** 2).sum(), grad + 2 * L2 * (th - p0)

    r = minimize(f, p0, jac=True, method="L-BFGS-B")
    base = f(p0)[0]
    return {"theta": [round(float(x), 4) for x in r.x], "sets": n, "mean_log_probability": round(-float(r.fun), 4), "at_start": round(-float(base), 4)}


# ------------------------------------------------------------------------------------------------ the readings

def new_score(m, v: dict, th) -> np.ndarray:
    if len(th) == 3:
        return m.score - m.fragment - m.analogue + th[0] * m.fragment + th[1] * m.analogue + th[2] * m.term(v)
    if len(th) == 2:
        return m.score - m.fragment - m.analogue + th[0] * m.fragment + th[1] * m.analogue
    return m.score + th[0] * m.term(v)


def reading(data: dict, v: dict, th_of_fold: dict) -> pd.DataFrame:
    """Reciprocal ranks of every molecule under the base (w = 0) and the term at its fold's fitted weights."""
    rows = []
    for ds, (d, mols) in data.items():
        for m in mols:
            reach = bool(d.at[m.id, "reachable"])
            f = d.at[m.id, "fold"]
            if isinstance(m, Molecule):
                b = m.places(m.score)
                nw = m.places(new_score(m, v, th_of_fold.get(f, th_of_fold.get("all"))))
            else:
                b = nw = m.places(None)
            rows.append({"dataset": ds, "molecule_id": m.id, "fold": f, "klass": d.at[m.id, "klass"],
                         **{f"base_{c}": rr(b[c]) if (reach or c == "nolib") else 0.0 for c in CONDS},
                         **{f"new_{c}": rr(nw[c]) if (reach or c == "nolib") else 0.0 for c in CONDS},
                         "place_base_nolib": b["nolib"], "place_new_nolib": nw["nolib"]})
    return pd.DataFrame(rows)


def check_reproduction(d: pd.DataFrame, mols: list) -> dict:
    diff = 0
    for m in mols:
        if not isinstance(m, Molecule):
            continue
        pl = m.places(m.score)
        for c in CONDS:
            ref = d.at[m.id, f"place_{BASE}_{c}"]
            mine = pl[c]
            if not ((np.isnan(mine) and (pd.isna(ref) or ref > 100)) or mine == ref):
                diff += 1
    return {"molecules": len(mols), "places_that_differ": diff}


def summary(t: pd.DataFrame, groups: dict) -> dict:
    out = {}
    for g, sel in groups.items():
        out[g] = {c: paired(t[f"base_{c}"].to_numpy()[sel], t[f"new_{c}"].to_numpy()[sel]) for c in ("noref", "twins")}
    return out


def alone(data: dict, v: dict) -> dict:
    """The term alone inside the answer's formula (the shortlisted candidates of it among the 100): the answer's place
    (ties shared), the share first, and the rank correlation with the other terms among those candidates."""
    from scipy.stats import spearmanr
    res = {}
    for ds in list(data) + ["pooled"]:
        ms = [m for _, (_, mm) in data.items() for m in mm] if ds == "pooled" else data[ds][1]
        pl = {k: [] for k in ("embedding", "analogue", "spectral", "simulated")}
        cor = {k: [] for k in ("analogue", "spectral", "simulated")}
        sizes = []
        for m in ms:
            if not isinstance(m, Molecule) or not (m.acc & m.short).any():
                continue
            a = np.flatnonzero(m.acc & m.short)[0]
            sel = np.flatnonzero(m.short & (m.fk == m.fk[a]))
            if len(sel) < 2:
                continue
            sizes.append(len(sel))
            cols = {"embedding": m.term(v)[sel], "analogue": m.analogue[sel], "spectral": m.spectral[sel], "simulated": np.nan_to_num(m.simulated[sel])}
            ai = int(np.flatnonzero(sel == a)[0])
            for k, x in cols.items():
                pl[k].append(1 + (x > x[ai]).sum() + 0.5 * ((x == x[ai]).sum() - 1))
            for k in cor:
                x, y = cols["embedding"], cols[k]
                if np.ptp(x) > 0 and np.ptp(y) > 0:
                    cor[k].append(spearmanr(x, y).statistic)
        res[ds] = {"molecules": len(sizes), "median_candidates_of_the_formula": float(np.median(sizes)) if sizes else None,
                   "median_place": {k: float(np.median(x)) if x else None for k, x in pl.items()},
                   "share_first": {k: round(float(np.mean(np.array(x) == 1)), 4) if x else None for k, x in pl.items()},
                   "mean_reciprocal_place": {k: round(float(np.mean(1 / np.array(x))), 4) if x else None for k, x in pl.items()},
                   "median_spearman_with_the_embedding_term": {k: round(float(np.median(x)), 3) if x else None for k, x in cor.items()}}
    return res


def dev_data() -> tuple[dict, dict]:
    data, checks = {}, {}
    for ds in DEV:
        d, mols = load(ds)
        checks[ds] = check_reproduction(d, mols)
        data[ds] = (d, mols)
        log(f"{ds}: {len(mols)} molecules, reproduction {checks[ds]}")
    return data, checks


def fit_by_fold(data: dict, v: dict, kind: str) -> dict:
    out = {}
    for f in FOLDS:
        tr = [m for ds, (d, mols) in data.items() for m in mols if d.at[m.id, "fold"] != f]
        out[f] = fit(sets_of(tr, v, kind), kind)
    allm = [m for ds, (d, mols) in data.items() for m in mols]
    out["all"] = fit(sets_of(allm, v, kind), kind)
    return out


def kind_reading(data: dict, v: dict, kind: str, against: pd.DataFrame | None = None) -> tuple[dict, pd.DataFrame]:
    """The cross-fitted reading of one fit (`kind`) of variant `v`, paired against the default set; with `against` (the
    rescale-only reading's table) also paired against that, which isolates the new term in the joint fit."""
    fits = fit_by_fold(data, v, kind)
    th = {f: x["theta"] for f, x in fits.items()}
    t = reading(data, v, th)
    groups = {**{ds: (t.dataset == ds).to_numpy() for ds in data}, "pooled": np.ones(len(t), bool)}
    out = {"fits": fits, "cross_fitted": summary(t, groups), "by_fold_noref": {f: round(float((t.new_noref - t.base_noref)[t.fold == f].mean()), 4) for f in FOLDS}}
    if against is not None:
        assert (against.molecule_id.to_numpy() == t.molecule_id.to_numpy()).all()
        out["against_rescale_only"] = {g: {c: paired(against[f"new_{c}"].to_numpy()[sel], t[f"new_{c}"].to_numpy()[sel]) for c in ("noref", "twins")}
                                       for g, sel in groups.items()}
    return out, t


WS = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)


def mrr_search(data: dict, v: dict) -> dict:
    """A sensitivity reading, not the fit: w chosen by a one-dimensional search of MRR@25 under no reference on four
    folds, read on the fifth (as consensus_term.py chose its w)."""
    rows = []
    for ds, (d, mols) in data.items():
        for m in mols:
            reach = bool(d.at[m.id, "reachable"])
            for w in WS:
                pl = m.places(m.score + w * m.term(v)) if isinstance(m, Molecule) else m.places(None)
                rows.append((ds, m.id, d.at[m.id, "fold"], w, rr(pl["noref"]) if reach else 0.0, rr(pl["twins"]) if reach else 0.0))
    t = pd.DataFrame(rows, columns=["dataset", "molecule_id", "fold", "w", "noref", "twins"])
    chosen, cross = {}, []
    for f in FOLDS:
        wf = float(t[t.fold != f].groupby("w").noref.mean().idxmax())
        chosen[f] = wf
        cross.append(t[(t.fold == f) & (t.w == wf)])
    cross = pd.concat(cross).set_index("molecule_id")
    base = t[t.w == 0].set_index("molecule_id").loc[cross.index]
    return {"w_by_fold": chosen, "pooled": {c: paired(base[c].to_numpy(), cross[c].to_numpy()) for c in ("noref", "twins")}}


def cmd_development(a) -> None:
    data, checks = dev_data()
    rec = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    rec.update({"tree": str(TREE), "view": VIEW, "reproduction": checks, "library": json.loads((EMB / "record.json").read_text()), "variants": {}})
    rec["rescale_only"], t_rescale = kind_reading(data, BASE_VARIANT, "rescale")
    x = rec["rescale_only"]["cross_fitted"]["pooled"]["noref"]
    log(f"the default set's f·l and an rescaled, no new term: {rec['rescale_only']['fits']['all']['theta']} pooled noref {x['difference']} {x['interval']}")
    for lab, ch in VARIANTS:
        if a.only and lab not in a.only:
            continue
        v = {**BASE_VARIANT, **ch}
        t0 = time.time()
        res = {"variant": v, "alone": alone(data, v)}
        res["w_alone"] = kind_reading(data, v, "w_alone")[0]
        res["w_by_mrr_search"] = mrr_search(data, v)
        res["joint"] = kind_reading(data, v, "joint", against=t_rescale)[0]
        rec["variants"][lab] = res
        x = res["w_alone"]["cross_fitted"]["pooled"]["noref"]
        y = res["joint"]["cross_fitted"]["pooled"]["noref"]
        z = res["joint"]["against_rescale_only"]["pooled"]["noref"]
        u = res["w_by_mrr_search"]["pooled"]["noref"]
        log(f"  {lab}: w by MRR search {res['w_by_mrr_search']['w_by_fold']} pooled noref {u['difference']} {u['interval']}")
        log(f"{lab}: w {res['w_alone']['fits']['all']['theta']} pooled noref {x['difference']} {x['interval']}; joint {res['joint']['fits']['all']['theta']} "
            f"{y['difference']} {y['interval']}, against rescale only {z['difference']} {z['interval']}; alone median place "
            f"{res['alone']['pooled']['median_place']} ({time.time() - t0:.0f} s)")
        RECORD.write_text(json.dumps(rec, indent=1, default=float))


def cmd_choose(a) -> None:
    rec = json.loads(RECORD.read_text())
    if "external" in rec:
        raise SystemExit("the external check was read already")
    v = rec["variants"][a.variant]
    fit_kind = "joint" if a.joint else "w_alone"
    rec["chosen"] = {"label": a.variant, "variant": v["variant"], "fit": fit_kind, "theta_all": v[fit_kind]["fits"]["all"]["theta"], "why": a.why}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    log(f"chosen {rec['chosen']}")


def class_groups(t: pd.DataFrame, ds_list) -> dict:
    g = {}
    for ds in ds_list:
        s = (t.dataset == ds).to_numpy()
        g[f"{ds}|every"] = s
        g[f"{ds}|annotated"] = s & (t.klass == "annotated").to_numpy()
        g[f"{ds}|pubchem_only"] = s & (t.klass == "pubchem_only").to_numpy()
    return g


def cmd_stress(a) -> None:
    rec = json.loads(RECORD.read_text())
    ch = rec["chosen"]
    d, mols = load(STRESS)
    chk = check_reproduction(d, mols)
    t = reading({STRESS: (d, mols)}, ch["variant"], {"all": ch["theta_all"]})
    rec["stress_guard"] = {"reproduction": chk, "variant": ch["label"], "theta": ch["theta_all"], **summary(t, class_groups(t, [STRESS]))}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    log(f"stress: {chk}; " + json.dumps({k: {c: (x[c].get('n'), x[c].get('difference'), x[c].get('interval')) for c in x} for k, x in rec['stress_guard'].items()
                                         if isinstance(x, dict) and 'noref' in x}))


def cmd_external(a) -> None:
    rec = json.loads(RECORD.read_text())
    if "external" in rec:
        raise SystemExit("the external check was read already: the first reading counts")
    ch = rec["chosen"]
    rec["external"] = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "variant": ch["label"], "theta": ch["theta_all"]}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    out = {}
    for ds in EXTERNAL:
        d, mols = load(ds)
        chk = check_reproduction(d, mols)
        t = reading({ds: (d, mols)}, ch["variant"], {"all": ch["theta_all"]}).set_index("molecule_id")
        dd = d.loc[t.index]
        never = (~dd.trained_on & dd.reachable & dd.no_reference_left).to_numpy()
        strata = {"whole dataset": np.ones(len(dd), bool)}
        if ds == "casmi2022_transfer":
            strata = {"key row: never seen, no reference spectrum left, annotated answer": never & (dd.klass == "annotated").to_numpy(),
                      "PubChem-only answers of the same stratum": never & (dd.klass == "pubchem_only").to_numpy(),
                      "the whole stratum (never seen, no reference spectrum left)": never, **strata}
        out[ds] = {"reproduction": chk,
                   "board-like (twins hidden)": {s: paired(t.base_twins.to_numpy()[sel], t.new_twins.to_numpy()[sel]) for s, sel in strata.items()},
                   "no reference": {s: paired(t.base_noref.to_numpy()[sel], t.new_noref.to_numpy()[sel]) for s, sel in strata.items()}}
        log(f"{ds}: {chk} {json.dumps(out[ds]['board-like (twins hidden)'])}")
    key = out["casmi2022_transfer"]["board-like (twins hidden)"]["key row: never seen, no reference spectrum left, annotated answer"]
    out["forecast"] = {"rule": "the board has moved by 0.26 to 0.57 of the key row's gain (the protocol)", "board_now": 0.409,
                       "range": [round(0.409 + 0.26 * key["difference"], 4), round(0.409 + 0.57 * key["difference"], 4)]}
    rec["external"].update(out)
    RECORD.write_text(json.dumps(rec, indent=1, default=float))


def fmt(x: dict) -> str:
    if not x or not x.get("n"):
        return "no molecule"
    lo, hi = x["interval"]
    return f"{x['difference']:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def tables(rec: dict) -> dict:
    """The page's tables, as Markdown lines, from the record (the prose of the page is written by hand around them)."""
    out = {}
    L = ["| variant | w (all folds) | pooled, no reference | pooled, board-like | Enveda, no reference | Public NP never seen, no reference | joint fit (f·l scale, an scale, w) | joint, pooled no reference |",
         "|---|---:|---|---|---|---|---|---|"]
    for lab, v in rec["variants"].items():
        w, j = v["w_alone"], v["joint"]
        cf = w["cross_fitted"]
        L.append(f"| {lab} | {w['fits']['all']['theta'][0]:.2f} | {fmt(cf['pooled']['noref'])} | {fmt(cf['pooled']['twins'])} | "
                 f"{fmt(cf['enveda_natural_products']['noref'])} | {fmt(cf['public_natural_products']['noref'])} | "
                 f"{', '.join(f'{x:.2f}' for x in j['fits']['all']['theta'])} | {fmt(j['cross_fitted']['pooled']['noref'])} |")
    out["development"] = L
    L = ["| variant | molecules | median place: embedding term | existing analogue term | ranker's cosine | GLACIER's cosine | share first: embedding / analogue / ranker / GLACIER | median Spearman with analogue / ranker / GLACIER |",
         "|---|---:|---:|---:|---:|---:|---|---|"]
    for lab, v in rec["variants"].items():
        a = v["alone"]["pooled"]
        mp, sf, sc = a["median_place"], a["share_first"], a["median_spearman_with_the_embedding_term"]
        L.append(f"| {lab} | {a['molecules']} | {mp['embedding']} | {mp['analogue']} | {mp['spectral']} | {mp['simulated']} | "
                 f"{sf['embedding']:.3f} / {sf['analogue']:.3f} / {sf['spectral']:.3f} / {sf['simulated']:.3f} | {sc['analogue']} / {sc['spectral']} / {sc['simulated']} |")
    out["alone"] = L
    if "chosen" in rec:
        lab = rec["chosen"]["label"]
        v = rec["variants"][lab][rec["chosen"]["fit"]]["cross_fitted"]
        L = ["| molecules | n | no reference | board-like |", "|---|---:|---|---|"]
        for g in (*DEV, "pooled"):
            L.append(f"| {g} | {v[g]['noref']['n']} | {fmt(v[g]['noref'])} | {fmt(v[g]['twins'])} |")
        out["chosen_development"] = L
    if "stress_guard" in rec:
        st = rec["stress_guard"]
        L = ["| GNPS timsTOF stress, never seen, folds 0 to 4 | n | no reference | board-like |", "|---|---:|---|---|"]
        for k in ("every", "annotated", "pubchem_only"):
            x = st[f"{STRESS}|{k}"]
            L.append(f"| {k} | {x['noref']['n']} | {fmt(x['noref'])} | {fmt(x['twins'])} |")
        out["stress"] = L
    if "external" in rec and "casmi2022_transfer" in rec["external"]:
        ex = rec["external"]
        L = ["| stratum | n | default set | with the term | difference [95 %] | higher / lower |", "|---|---:|---:|---:|---|---|"]
        for ds in EXTERNAL:
            for lab, x in ex[ds]["board-like (twins hidden)"].items():
                L.append(f"| {ds}: {lab} | {x['n']} | {x['base']:.4f} | {x['new']:.4f} | {fmt(x)} | {x['higher']} / {x['lower']} |")
        L.append(f"\nForecast range: {ex['forecast']['range'][0]:.3f} to {ex['forecast']['range'][1]:.3f} (board now 0.409).")
        out["external"] = L
    return out


def cmd_tables(a) -> None:
    rec = json.loads(RECORD.read_text())
    for k, L in tables(rec).items():
        print(f"\n## {k}\n")
        print("\n".join(L))


NEW_SET = "ranker-glacier-fragments-analogues-embedding"
DEFAULT_SET = "ranker-glacier-fragments-analogues"


def cmd_weight_set(a) -> None:
    """The named set NEW_SET: the default set's block as it is, with the chosen variant's weight e and constants, from the
    record (no number typed). The default set's file is read, never written."""
    import datetime
    from pipeline.formula_to_isomer.index import git_commit
    from pipeline.isomer_rank import embedding_term as ET
    from pipeline.isomer_rank.weights import SETS_DIR
    rec = json.loads(RECORD.read_text())
    ch = rec["chosen"]
    v = ch["variant"]
    if ch["fit"] != "w_alone" or v["mode"] != "any" or v["agg"] != "soft" or v["theta"] > -1 or len(ch["theta_all"]) != 1:
        raise SystemExit(f"the stage's scorer (embedding_term.py) is the soft search over any polarity with w fitted alone; the chosen variant is {ch}")
    base = json.loads((SETS_DIR / f"{DEFAULT_SET}.json").read_text())
    block = {k: v_ for k, v_ in base.items() if k != "provenance"}
    block.update({"e": float(ch["theta_all"][0]), "embedding_k": int(v["k"]), "embedding_tau": float(v["tau"]), "embedding_eps": float(EPS)})
    assert (int(v["k"]), float(v["tau"]), float(EPS)) == (ET.K, ET.TAU, ET.EPS), "the scorer's defaults and the chosen variant differ"
    ext = rec.get("external", {})
    key = ext.get("casmi2022_transfer", {}).get("board-like (twins hidden)", {}).get("key row: never seen, no reference spectrum left, annotated answer")
    block["provenance"] = {
        "fitted_by": "pipeline/results/isomer_rank/scripts/embedding_analogues.py (e by the conditional log-likelihood inside the answer's formula and class, "
                     f"every weight of {DEFAULT_SET} held; the variant chosen on the development folds)",
        "written_by": "pipeline/results/isomer_rank/scripts/embedding_analogues.py weight-set (from the record: no number typed)",
        "record": "pipeline/results/isomer_rank/embedding_analogues.json", "date": datetime.date.today().isoformat(), "git_commit": git_commit(),
        "extends_the_default": f"{DEFAULT_SET}'s every weight and constant, as its file holds them (its provenance: that file's)",
        "variant": ch["label"], "why": ch["why"], "w_by_fold": {f: x["theta"][0] for f, x in rec["variants"][ch["label"]]["w_alone"]["fits"].items()},
        "library": rec.get("library"), "external_check_key_row": key,
        "page": "pipeline/results/isomer_rank/embedding_analogues.md"}
    out = SETS_DIR / f"{NEW_SET}.json"
    out.write_text(json.dumps(block, indent=1) + "\n")
    log(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("neighbours")
    s.add_argument("--datasets", nargs="+", default=list(DEV), choices=DEV + EXTERNAL + (STRESS,))
    s.add_argument("--batch", type=int, default=64, help="molecules per matrix product")
    s.add_argument("--threads", type=int, default=1)
    s = sub.add_parser("development")
    s.add_argument("--only", nargs="*", help="these variants only (a debugging run)")
    s = sub.add_parser("choose")
    s.add_argument("--variant", required=True)
    s.add_argument("--joint", action="store_true")
    s.add_argument("--why", required=True)
    sub.add_parser("stress")
    sub.add_parser("external")
    sub.add_parser("tables")
    sub.add_parser("weight-set")
    a = ap.parse_args()
    {"neighbours": cmd_neighbours, "development": cmd_development, "choose": cmd_choose, "stress": cmd_stress, "external": cmd_external,
     "tables": cmd_tables, "weight-set": cmd_weight_set}[a.cmd](a)


if __name__ == "__main__":
    main()
