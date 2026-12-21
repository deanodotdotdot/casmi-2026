"""The embedding-analogue evidence (the set ranker-glacier-fragments-analogues-embedding, 17 November 2026): how much each
shortlisted candidate resembles the library molecules whose spectra the ranker's spectrum tower embeds nearest to the
query's, against the other shortlisted isomers of its formula (pipeline/results/isomer_rank/embedding_analogues.md).

A scorer of the ranking stage beside the analogue term (analogue_term.py), zero outside the shortlist:

    score(c) = the default set's score(c) + e * emb(c)

  library    one reference spectrum per library molecule embedded by the ranker's spectrum tower (the embeddings file:
             pipeline/results/isomer_rank/scripts/reference_embeddings.py; float16 unit rows, each row's competition key
             and observation key).
  neighbours for each molecule, the cosine of each of its query spectra (those the ranker's cosine reads: with peaks and
             a finite embedding; all of them when none has peaks) with every library row it may see; each row's best
             over the molecule's spectra; the K best rows. A dev reading hides the molecule's own reference spectra
             (the analogue term's hide file, by observation key); on the test every row is visible.
  K(c)       sum over the neighbours j of softmax(max(s_j, 0) / TAU) * Tanimoto(c, j) (Morgan, radius 2, 2,048 bits; 1
             when c's key is j's).
  emb(c)     log((EPS + K(c)) / (EPS + Kbar(c))), Kbar the centring-weighted mean of K over the shortlisted candidates
             of c's formula whose SMILES RDKit reads (analogue_term's form and centring).
  zero       outside the shortlist, for a candidate whose SMILES RDKit cannot read, and for every candidate of a molecule
             without a neighbour.

e is fitted by the conditional log-likelihood inside the answer's formula and class with every weight of the default set
held (pipeline/results/isomer_rank/scripts/embedding_analogues.py).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from pipeline.isomer_rank import SHARED

LIBRARY_DIR = SHARED / "embedding_library"  # read (the shared inputs); the builder writes this checkout's build/isomer_rank/embedding_library
EPS = 0.05
K = 20
TAU = 0.05
SEARCH = 50  # rows kept per molecule by the search (K of them are read)
BATCH = 64  # molecules per matrix product
RULE = ("emb = log((EPS + K) / (EPS + the centring-weighted mean of K over c's formula in the shortlist)), K = sum over the molecule's K nearest library "
        "molecules j in the ranker's spectrum embedding (each row's best cosine s over the molecule's query spectra, its own reference spectra hidden in "
        "dev readings) of softmax(max(s, 0) / TAU) * Tanimoto(c, j) (1 for the same key)")
FILES = ("embeddings.npy", "keys.npy", "observation_key.npy", "record.json")


class Library:
    """The embeddings file: (rows, d) unit vectors (float16 on disk, float32 here), each row's key and observation key."""

    def __init__(self, path=LIBRARY_DIR):
        self.path = Path(path)
        if not (self.path / "record.json").exists():
            raise FileNotFoundError(f"{self.path} holds no embeddings file (no record.json); build it with "
                                    "pipeline/results/isomer_rank/scripts/reference_embeddings.py (plan, embed, merge, library)")
        self.record = json.loads((self.path / "record.json").read_text())
        self.E = np.load(self.path / "embeddings.npy").astype(np.float32)
        self.keys = np.array([k.decode() for k in np.load(self.path / "keys.npy")], object)
        self.observation_key = np.load(self.path / "observation_key.npy")
        if not (len(self.E) == len(self.keys) == len(self.observation_key)):
            raise RuntimeError(f"{self.path}: the embeddings, keys and observation keys disagree")
        self._row_of = None

    def rows_of_observation_keys(self, observation_keys) -> np.ndarray:
        """The rows the given observation keys name (those the file holds)."""
        if self._row_of is None:
            self._row_of = {k: i for i, k in enumerate(self.observation_key.tolist())}
        r = [self._row_of.get(k if isinstance(k, bytes) else str(k).encode()) for k in observation_keys]
        return np.array(sorted({x for x in r if x is not None}), np.int64)

    def describe(self) -> dict:
        return {"path": str(self.path), "rows": int(len(self.E)), "built": {k: self.record.get(k) for k in ("what", "rows", "plan_rows", "prefix_of_the_plan")}}


def used_rows(vectors: np.ndarray, has_peaks: np.ndarray) -> np.ndarray:
    """Of one molecule's query spectra, those the search reads (contrastive.used_spectra's rule)."""
    from pipeline.isomer_rank.contrastive import used_spectra
    return used_spectra(has_peaks, np.isfinite(vectors).all(axis=1))


def search(queries: list, E: np.ndarray, hidden: list, k: int = SEARCH, batch: int = BATCH) -> list:
    """Per molecule (`queries`: a list of (n_i, d) float32 arrays of its used query spectra; `hidden`: per molecule the
    library rows it may not see), its best `k` library rows by their best cosine over its spectra: a list of (rows,
    sims), sims descending. Exact: a row among a molecule's best k is among the best k + (hidden rows) of the spectrum
    that gives its best."""
    out = []
    for b0 in range(0, len(queries), batch):
        qs, hs = queries[b0:b0 + batch], hidden[b0:b0 + batch]
        n = [len(q) for q in qs]
        if sum(n) == 0:
            out += [(np.zeros(0, np.int64), np.zeros(0, np.float32))] * len(qs)
            continue
        S = np.concatenate([q for q in qs if len(q)]) @ E.T
        kk = min(k + max(len(h) for h in hs), S.shape[1])
        idx = np.argpartition(-S, kk - 1, axis=1)[:, :kk] if kk < S.shape[1] else np.tile(np.arange(S.shape[1]), (len(S), 1))
        val = np.take_along_axis(S, idx, axis=1)
        off = 0
        for q, h in zip(qs, hs):
            if not len(q):
                out.append((np.zeros(0, np.int64), np.zeros(0, np.float32)))
                continue
            v, i = val[off:off + len(q)].ravel(), idx[off:off + len(q)].ravel()
            off += len(q)
            keep = np.isfinite(v) & ~np.isin(i, h)
            v, i = v[keep], i[keep]
            o = np.lexsort((i, -v))
            v, i = v[o], i[o]
            _, first = np.unique(i, return_index=True)
            first = np.sort(first)[:k]
            out.append((i[first], v[first]))
    return out


def molecule_terms(centre: np.ndarray, formula_key: np.ndarray, keys: np.ndarray, fps: list, n_keys: np.ndarray, n_sims: np.ndarray,
                   n_fps: np.ndarray, n_found: np.ndarray, k: int = K, tau: float = TAU, eps: float = EPS) -> np.ndarray:
    """emb of one molecule's shortlisted candidates: `centre` their centring weights, `keys` their competition keys,
    `fps` their packed fingerprints (None: unreadable); the neighbours' keys, cosines (descending), fingerprints and
    whether each has one (`n_found`)."""
    from pipeline.isomer_rank import analogue as A
    n = len(centre)
    out = np.zeros(n)
    valid = np.array([f is not None for f in fps], bool)
    if n == 0 or len(n_sims) == 0 or not valid.any():
        return out
    sel = slice(0, k)
    s = np.clip(np.asarray(n_sims, np.float64)[sel], 0, None)
    z = s / tau
    w = np.exp(z - z.max())
    w /= w.sum()
    cf = np.stack([f if f is not None else np.zeros(A.N_FP_BYTES, np.uint8) for f in fps])
    T = A.tanimoto(cf, np.asarray(n_fps)[sel])
    T[:, ~np.asarray(n_found, bool)[sel]] = 0.0
    T = np.where(np.asarray(keys, object)[:, None] == np.asarray(n_keys, object)[sel][None, :], 1.0, T)
    T[~valid] = 0.0
    Kc = T @ w
    pi = np.asarray(centre, np.float64)
    fk = np.asarray(formula_key)
    for f in np.unique(fk):
        v = np.flatnonzero((fk == f) & valid)
        if len(v):
            wv = pi[v] / pi[v].sum()
            out[v] = np.log(eps + Kc[v]) - np.log(eps + wv @ Kc[v])
    return out


def terms(mol: np.ndarray, rows: np.ndarray, centre: np.ndarray, formula_key: np.ndarray, keys, smiles_of, queries: dict, molecules: list,
          library: Library, structures, hidden: dict | None = None, k: int = K, tau: float = TAU, eps: float = EPS, log=print) -> tuple[np.ndarray, dict]:
    """The scorer emb: one value per row of `mol` (zero outside the shortlist `rows`, sorted), centred with `centre` (one
    per shortlisted row); `queries` {molecule code: (n, d) float32 used query vectors}; `hidden` {molecule_id:
    observation keys it may not see} (dev readings); `structures` an analogue.Structures."""
    from pipeline.isomer_rank import analogue as A
    t0 = time.time()
    mol = np.asarray(mol, np.int64)
    rows = np.asarray(rows, np.int64)
    m_of = mol[rows]
    codes = [int(c) for c in np.unique(m_of)]
    hid = [library.rows_of_observation_keys(hidden.get(molecules[c], ())) if hidden is not None else np.zeros(0, np.int64) for c in codes]
    found = (dict(zip(codes, search([np.asarray(queries.get(c, np.zeros((0, library.E.shape[1]), np.float32)), np.float32) for c in codes], library.E, hid)))
             if len(codes) else {})
    t1 = time.time()
    smiles = list(smiles_of(rows))
    fp_of = {s: A.fingerprint(s) for s in set(smiles)}
    out = np.zeros(len(mol))
    bounds = np.flatnonzero(np.r_[True, m_of[1:] != m_of[:-1], True]) if len(rows) else np.zeros(1, np.int64)
    keys = np.asarray(keys, object)
    with_neighbours = 0
    for i in range(len(bounds) - 1):
        r = rows[bounds[i]:bounds[i + 1]]
        nr, ns = found.get(int(mol[r[0]]), (np.zeros(0, np.int64), np.zeros(0)))
        with_neighbours += len(nr) > 0
        nk = library.keys[nr[:k]]
        nfp, nfound = structures.of(nk) if len(nk) else (np.zeros((0, A.N_FP_BYTES), np.uint8), np.zeros(0, bool))
        out[r] = molecule_terms(centre[bounds[i]:bounds[i + 1]], np.asarray(formula_key)[r], keys[r], [fp_of[smiles[j]] for j in range(bounds[i], bounds[i + 1])],
                                nk, ns[:k], nfp, nfound, k, tau, eps)
    info = {"rule": RULE, "k": k, "tau": tau, "eps": eps, "library": library.describe(), "molecules": int(len(bounds) - 1),
            "molecules_with_neighbours": int(with_neighbours), "structures": len(fp_of), "unreadable_structures": int(sum(f is None for f in fp_of.values())),
            "hidden": None if hidden is None else {"molecules": len(hidden), "rows_hidden": int(sum(len(h) for h in hid))},
            "seconds": {"search": round(t1 - t0, 1), "terms": round(time.time() - t1, 1)}}
    log(f"  embedding analogues: {with_neighbours:,} of {info['molecules']:,} molecules with neighbours ({info['seconds']['search']} s), "
        f"terms of {len(rows):,} shortlisted candidates ({info['seconds']['terms']} s)")
    return out, info
