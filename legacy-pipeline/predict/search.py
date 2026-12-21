"""The library index and the exact tolerance-matched cosine.

The cosine is the reference measure `cosine_exact`: peaks matched within TOL_DA, each used at most once, strongest
products first, square-root intensities. It is computed fast by a sparse product over 0.001 Da bins (library peaks
as one entry each, query peaks spread over +-SPREAD bins) that sums sqrt(q) * sqrt(r) over a superset of the
matchable pairs and so is an upper bound; rows of a query's window whose bound is below BOUND_MIN cannot matter and
are skipped, and the exact greedy one-to-one matching runs on the rest with a vectorised pair search and a compiled
matching loop (numba when available). benchmark/baselines.py --check verifies the equality on random pairs.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import scipy.sparse as sp

from clean.adducts import ADDUCTS

PPM_LIBRARY, PPM_FORMULA = 10.0, 5.0
TOL_DA = 0.01
FINE_BIN = 0.001
N_BINS = 3_000_000  # m/z up to 3,000 at 0.001 Da
SPREAD = 11  # fine bins on either side of a query peak: covers every pair within TOL_DA, and a little more
BOUND_MIN = 0.05  # window rows whose upper bound is below this are not scored exactly
LIBRARY_COLUMNS = ["molecule_key", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
# The library's numeric arrays, cached as .npy and memory-mapped, so that concurrent processes on one machine share
# one copy (2.6 GB for the cleaned table) through the page cache instead of rebuilding it each. Off on Kaggle and with
# MASS_SPEC_LIBRARY_CACHE=off, and never for a table under the temporary directory (test fixtures). The cache lives in
# the user's cache directory, shared by every worktree on the machine, keyed by the table's path, size and modification
# time and CACHE_VERSION.
LIBRARY_CACHE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "mass-spec" / "library"
CACHE_VERSION = 1
_CACHED = ("precursor", "adduct_code", "off", "fm", "fi", "norm", "X_data", "X_indices", "X_indptr")


def library_cache_dir(path) -> Path | None:
    """Where the arrays of the table at `path` are cached, or None when caching is off."""
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.environ.get("MASS_SPEC_LIBRARY_CACHE", "").lower() == "off":
        return None
    p = Path(path).resolve()
    if p.is_relative_to(Path(tempfile.gettempdir()).resolve()) and os.environ.get("MASS_SPEC_LIBRARY_CACHE", "").lower() != "on":
        return None
    st = p.stat()
    key = hashlib.sha256(f"{p}|{st.st_size}|{st.st_mtime_ns}|{CACHE_VERSION}".encode()).hexdigest()[:20]
    return LIBRARY_CACHE / key


def neutral_mass(mz: float, adduct: str) -> float:
    z, n_m, shift = ADDUCTS[adduct]
    return (mz * abs(z) - shift) / n_m


def cosine_exact(am, ai, bm, bi, tol: float = TOL_DA) -> float:
    """The reference measure: peaks matched within tol, each at most once, strongest products first."""
    if len(am) == 0 or len(bm) == 0:
        return 0.0
    ai, bi = np.sqrt(ai), np.sqrt(bi)
    d = np.abs(am[:, None] - bm[None, :])
    i, j = np.nonzero(d <= tol)
    if len(i) == 0:
        return 0.0
    order = np.argsort(-(ai[i] * bi[j]))
    ua, ub, s = set(), set(), 0.0
    for k in order:
        if i[k] in ua or j[k] in ub:
            continue
        ua.add(i[k]); ub.add(j[k]); s += ai[i[k]] * bi[j[k]]
    return s / (np.linalg.norm(ai) * np.linalg.norm(bi))


def fine_vectors(flat_mz: np.ndarray, flat_it: np.ndarray, offsets: np.ndarray, spread: int = 0) -> sp.csr_matrix:
    """One sparse row per spectrum over 0.001 Da bins with sqrt-intensity weights. spread = 0: one entry per peak,
    rows unit-normalised (the library). spread = h: each peak also fills the h bins on either side, rows not
    normalised (the queries; divide by sqrt(sum of intensities) separately)."""
    n = len(offsets) - 1
    row = np.repeat(np.arange(n), np.diff(offsets))
    col = np.minimum(np.round(flat_mz / FINE_BIN).astype(np.int64), N_BINS - 1)
    val = np.sqrt(flat_it).astype(np.float32)
    if spread:
        shifts = np.arange(-spread, spread + 1)
        row, col, val = np.repeat(row, len(shifts)), (col[:, None] + shifts[None, :]).ravel(), np.repeat(val, len(shifts))
        col = np.clip(col, 0, N_BINS - 1)
    x = sp.csr_matrix((val, (row, col)), shape=(n, N_BINS))
    x.sum_duplicates()
    if not spread:
        norm = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
        norm[norm == 0] = 1.0
        x = sp.diags((1.0 / norm).astype(np.float32)) @ x
    return x.tocsr()


class Library:
    """A cleaned table's rows as fine-bin vectors, indexed by adduct and precursor for ppm windows. Reads
    LIBRARY_COLUMNS, plus observation_key when the file has it (the benchmark's hiding needs it)."""

    def __init__(self, path, cache: bool = True):
        schema = pq.read_schema(path)
        columns = LIBRARY_COLUMNS + (["observation_key"] if "observation_key" in schema.names else [])
        cache_dir = library_cache_dir(path) if cache else None
        if cache_dir is not None and (cache_dir / "meta.json").exists():
            keys = ["molecule_key"] + (["observation_key"] if "observation_key" in columns else [])
            self._keys(pq.read_table(path, columns=keys), columns)
            self._map(cache_dir)
            return
        t = pq.read_table(path, columns=columns)
        self._keys(t, columns)
        self.adduct_code, self.adducts = _factorize(t.column("adduct").to_pylist())
        self.precursor = t.column("precursor_mz").to_numpy()
        mz, it = t.column("ms2_mzs").combine_chunks(), t.column("ms2_normalized_intensities").combine_chunks()
        self.off = mz.offsets.to_numpy()
        self.fm, self.fi = mz.flatten().to_numpy(zero_copy_only=False), it.flatten().to_numpy(zero_copy_only=False)
        self.X = fine_vectors(self.fm, self.fi, self.off)
        lens = np.diff(self.off)
        self.norm = np.zeros(len(lens))
        self.norm[lens > 0] = np.sqrt(np.add.reduceat(self.fi, self.off[:-1][lens > 0]))
        self.n = len(self.precursor)
        if cache_dir is not None:
            del t
            try:
                self._write(cache_dir)
                self._map(cache_dir)  # drop the private copies for the shared mapping
            except OSError:
                pass  # a read-only or full disk only loses the sharing

    def _keys(self, t, columns) -> None:
        self.molecule_key = np.array(t.column("molecule_key").to_pylist(), dtype=object)
        self.observation_key = np.array(t.column("observation_key").to_pylist(), dtype=object) if "observation_key" in columns else None

    def _write(self, cache_dir: Path) -> None:
        """Write the arrays to a private directory, then rename it into place (a concurrent writer's copy is equal)."""
        cache_dir.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=".writing-", dir=cache_dir.parent))
        arrays = {"precursor": self.precursor, "adduct_code": self.adduct_code, "off": self.off, "fm": self.fm, "fi": self.fi,
                  "norm": self.norm, "X_data": self.X.data, "X_indices": self.X.indices, "X_indptr": self.X.indptr}
        for name in _CACHED:
            np.save(tmp / f"{name}.npy", np.ascontiguousarray(arrays[name]))
        (tmp / "meta.json").write_text(json.dumps({"adducts": self.adducts, "shape": list(self.X.shape), "n": int(self.n),
                                                   "version": CACHE_VERSION}))
        try:
            os.rename(tmp, cache_dir)
        except OSError:
            shutil.rmtree(tmp, ignore_errors=True)
            if not (cache_dir / "meta.json").exists():
                raise

    def _map(self, cache_dir: Path) -> None:
        meta = json.loads((cache_dir / "meta.json").read_text())
        a = {name: np.load(cache_dir / f"{name}.npy", mmap_mode="r") for name in _CACHED}
        self.precursor, self.adduct_code, self.off = a["precursor"], a["adduct_code"], a["off"]
        self.fm, self.fi, self.norm = a["fm"], a["fi"], a["norm"]
        self.adducts = meta["adducts"]
        self.X = sp.csr_matrix((a["X_data"], a["X_indices"], a["X_indptr"]), shape=tuple(meta["shape"]), copy=False)
        self.n = meta["n"]

    def peaks(self, i: int):
        return self.fm[self.off[i]:self.off[i + 1]], self.fi[self.off[i]:self.off[i + 1]]

    def index(self, visible: np.ndarray | None = None) -> dict:
        """adduct -> (sorted precursor array, row indices) over the visible rows (default: all)."""
        if visible is None:
            visible = np.ones(self.n, bool)
        out = {}
        for code, a in enumerate(self.adducts):
            rows = np.flatnonzero(visible & (self.adduct_code == code))
            if len(rows):
                order = np.argsort(self.precursor[rows])
                out[a] = (self.precursor[rows][order], rows[order])
        return out

    @staticmethod
    def window(index: dict, adduct: str, mz: float, ppm: float) -> np.ndarray:
        if adduct not in index:
            return np.array([], dtype=int)
        prec, rows = index[adduct]
        lo, hi = np.searchsorted(prec, [mz * (1 - ppm * 1e-6), mz * (1 + ppm * 1e-6)])
        return rows[lo:hi]


def _factorize(values: list) -> tuple[np.ndarray, list]:
    """Codes and the distinct values in order of first appearance (what pandas.factorize does, without pandas)."""
    codes, seen = np.empty(len(values), dtype=np.int64), {}
    for i, v in enumerate(values):
        codes[i] = seen.setdefault(v, len(seen))
    return codes, list(seen)


def queries(molecule_ids, adducts, precursors, mzs: list, its: list) -> dict:
    """molecule_id -> [(adduct, precursor m/z, spread query vector, query norm, (mz, intensity))], one entry per
    cleaned spectrum, in input order. Spectra with no peaks are kept: they contribute no library rows."""
    mzs = [np.asarray(v, float) for v in mzs]
    its = [np.asarray(v, float) for v in its]
    off = np.concatenate([[0], np.cumsum([len(v) for v in mzs])]).astype(np.int64)
    vectors = fine_vectors(np.concatenate(mzs) if mzs else np.array([]), np.concatenate(its) if its else np.array([]), off, spread=SPREAD)
    by_mol = defaultdict(list)
    for i, (mid, a, mz) in enumerate(zip(molecule_ids, adducts, precursors)):
        by_mol[mid].append((a, float(mz), vectors[i], float(np.sqrt(its[i].sum())) or 1.0, (mzs[i], its[i])))
    return by_mol


def queries_from_parquet(path) -> dict:
    """The queries of an already-cleaned table in test.parquet's schema (the benchmark's query sets)."""
    q = pq.read_table(path, columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]).to_pandas()
    return queries(q.molecule_id, q.adduct, q.precursor_mz, list(q.ms2_mzs), list(q.ms2_normalized_intensities))


def similarities(lib: Library, rows: np.ndarray, qv, qnorm: float, qm: np.ndarray, qi: np.ndarray) -> np.ndarray:
    """Exact cosine of a query against the window rows: the sparse upper bound first, then the greedy one-to-one
    matching (peaks within TOL_DA, each used once, strongest products first) on the rows that can matter."""
    bound = np.asarray((lib.X[rows] @ qv.T).todense()).ravel() / qnorm
    out = np.zeros(len(rows))
    keep = np.flatnonzero(bound >= BOUND_MIN)
    if len(keep) == 0 or len(qm) == 0:
        return out
    sub = rows[keep]
    starts, lens = lib.off[sub], lib.off[sub + 1] - lib.off[sub]
    total = int(lens.sum())
    if total == 0:
        return out
    local = np.repeat(np.arange(len(sub)), lens)
    idx = np.repeat(starts - (np.cumsum(lens) - lens), lens) + np.arange(total)
    rm, rw = lib.fm[idx], np.sqrt(lib.fi[idx])
    order = np.argsort(rm, kind="stable")
    rm, rw, local = rm[order], rw[order], local[order]
    qw = np.sqrt(qi)
    lo, hi = np.searchsorted(rm, qm - TOL_DA), np.searchsorted(rm, qm + TOL_DA, side="right")
    counts = hi - lo
    if counts.sum() == 0:
        return out
    q_idx = np.repeat(np.arange(len(qm)), counts)
    r_pos = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi) if b > a])
    pair_row, pair_w = local[r_pos], qw[q_idx] * rw[r_pos]
    o = np.lexsort((-pair_w, pair_row))
    score = greedy_scores(pair_row[o], q_idx[o].astype(np.int64), r_pos[o].astype(np.int64), pair_w[o], len(sub), len(qm), total)
    out[keep] = score / (qnorm * lib.norm[sub])
    return out


def _greedy_scores(pair_row, pair_q, pair_r, pair_w, n_rows, n_q, n_r):
    """The greedy one-to-one matching over pairs sorted by (row, descending weight): each query peak and each
    reference peak is used at most once per row; returns the matched weight sum per row."""
    score = np.zeros(n_rows)
    used_q = np.full(n_q, -1, np.int64)  # the row that last used each query peak
    used_r = np.zeros(n_r, np.bool_)  # reference peak positions are unique to their row
    for k in range(len(pair_row)):
        row, q, r = pair_row[k], pair_q[k], pair_r[k]
        if used_q[q] == row or used_r[r]:
            continue
        used_q[q] = row
        used_r[r] = True
        score[row] += pair_w[k]
    return score


try:
    from numba import njit
    greedy_scores = njit(cache=True)(_greedy_scores)
    COMPILED = True
except ImportError:  # the same loop in Python: correct, slower
    greedy_scores = _greedy_scores
    COMPILED = False
