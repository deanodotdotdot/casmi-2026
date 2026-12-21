"""The library cosine: the legacy pipeline's reference measure (legacy-pipeline/predict/search.py, `cosine_exact`),
re-written for numba so that it runs over millions of (query spectrum, reference spectrum) pairs.

  cosine(am, ai, bm, bi)   square-rooted intensities; every pair of peaks within TOL_DA (|a - b| <= TOL_DA, the
                           archive's comparison exactly) is a candidate match; the pairs are taken strongest product
                           first, each peak used at most once; the sum of the matched products over the product of the
                           two spectra's norms. 0 when either spectrum is empty or nothing matches.
  pair_cosines(...)        the same for many pairs of rows of two flat peak tables, in parallel.

Ties among equal products are taken in pair order (the query's peak, then the reference's, both by m/z): a stable
sort. The archive sorted with numpy's default quicksort, whose order among exact ties differs on large pair lists;
pipeline/tests/test_isomer_rank.py checks the two agree on spectra without exact ties. Both spectra must be sorted by
m/z: the reference file's are (reference.py checks it at build time) and the stage sorts the query spectra.

Not the archive's fast path: that one skipped reference rows whose binned upper bound was below 0.05 and scored them
0. Here every pair is computed exactly.
"""
from __future__ import annotations

import numpy as np

TOL_DA = 0.01
BELOW_PRECURSOR = 1.5  # strip peaks above precursor_mz - BELOW_PRECURSOR Da so intact precursor peaks cannot inflate cosines
LN4 = float(np.log(4.0))
SLACK = 1e-9  # the two-pointer window is this much wider than TOL_DA; the test inside it is the archive's own

try:
    from numba import njit, prange
    COMPILED = True
except ImportError:  # pragma: no cover - Kaggle's image and the venv have numba
    COMPILED = False
    prange = range

    def njit(*a, **k):
        return (lambda f: f) if not (a and callable(a[0])) else a[0]


@njit(cache=True)
def _cosine(am, ai, bm, bi, tol):
    na, nb = am.shape[0], bm.shape[0]
    if na == 0 or nb == 0:
        return 0.0
    n = 0
    j0 = 0
    for i in range(na):
        while j0 < nb and bm[j0] < am[i] - tol - SLACK:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= am[i] + tol + SLACK:
            if abs(am[i] - bm[j]) <= tol:
                n += 1
            j += 1
    if n == 0:
        return 0.0
    sa = np.sqrt(ai)
    sb = np.sqrt(bi)
    pi = np.empty(n, np.int64)
    pj = np.empty(n, np.int64)
    w = np.empty(n, np.float64)
    k = 0
    j0 = 0
    for i in range(na):
        while j0 < nb and bm[j0] < am[i] - tol - SLACK:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= am[i] + tol + SLACK:
            if abs(am[i] - bm[j]) <= tol:
                pi[k] = i
                pj[k] = j
                w[k] = sa[i] * sb[j]
                k += 1
            j += 1
    order = np.argsort(-w, kind="mergesort")
    used_a = np.zeros(na, np.bool_)
    used_b = np.zeros(nb, np.bool_)
    s = 0.0
    for t in range(n):
        p = order[t]
        if used_a[pi[p]] or used_b[pj[p]]:
            continue
        used_a[pi[p]] = True
        used_b[pj[p]] = True
        s += w[p]
    denom = np.sqrt(np.sum(sa * sa)) * np.sqrt(np.sum(sb * sb))
    if not np.isfinite(denom) or denom <= 0.0:
        return 0.0
    return s / denom


@njit(parallel=True, cache=True)
def _pair_cosines(q, r, qmz, qit, qoff, rmz, rit, roff, tol):
    out = np.empty(q.shape[0], np.float64)
    for p in prange(q.shape[0]):
        a, b = q[p], r[p]
        out[p] = _cosine(qmz[qoff[a]:qoff[a + 1]], qit[qoff[a]:qoff[a + 1]], rmz[roff[b]:roff[b + 1]], rit[roff[b]:roff[b + 1]], tol)
    return out


def cosine(am, ai, bm, bi, tol: float = TOL_DA) -> float:
    """The cosine of two spectra (m/z, intensity); sorts each by m/z first."""
    am, ai, bm, bi = (np.ascontiguousarray(x, np.float64) for x in (am, ai, bm, bi))
    oa, ob = np.argsort(am, kind="stable"), np.argsort(bm, kind="stable")
    return float(_cosine(am[oa], ai[oa], bm[ob], bi[ob], float(tol)))


def pair_cosines(q, r, qmz, qit, qoff, rmz, rit, roff, tol: float = TOL_DA) -> np.ndarray:
    """(n,) float64: the cosine of query spectrum q[k] (rows of the flat table qmz, qit with row offsets qoff) and
    reference spectrum r[k] (rmz, rit, roff), each spectrum sorted by m/z."""
    if len(q) == 0:
        return np.zeros(0, np.float64)
    args = [np.asarray(q, np.int64), np.asarray(r, np.int64)]
    args += [np.asarray(x) for x in (qmz, qit, qoff, rmz, rit, roff)]  # a memory map as a plain array view, no copy
    return _pair_cosines(*args, float(tol))


@njit(cache=True)
def _prefix_below(mz, prec, below_precursor):
    """Number of leading peaks in sorted `mz` at or below `prec - below_precursor` (all peaks when `prec` is non-positive
    or non-finite, or `below_precursor` is non-finite or `<= 0`)."""
    n = mz.shape[0]
    if n == 0 or not np.isfinite(below_precursor) or below_precursor <= 0.0 or not np.isfinite(prec) or prec <= 0.0:
        return n
    cut = prec - below_precursor
    lo = 0
    hi = n
    while lo < hi:
        mid = (lo + hi) >> 1
        if mz[mid] <= cut:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True)
def _effective_precursors(ap, bp, min_precursor):
    if min_precursor and np.isfinite(ap) and ap > 0.0 and np.isfinite(bp) and bp > 0.0:
        c = ap if ap < bp else bp
        return c, c
    return ap, bp


@njit(cache=True)
def _fragment_cosine(am, ai, ap, bm, bi, bp, tol, below_precursor):
    na = _prefix_below(am, ap, below_precursor)
    nb = _prefix_below(bm, bp, below_precursor)
    if na == 0 or nb == 0:
        return 0.0
    # Sanitize non-positive / non-finite intensities for direct callers without copying on clean spectra
    clean = True
    for i in range(na):
        if not np.isfinite(ai[i]) or ai[i] < 0.0:
            clean = False
            break
    if clean:
        for j in range(nb):
            if not np.isfinite(bi[j]) or bi[j] < 0.0:
                clean = False
                break
    if clean:
        return _cosine(am[:na], ai[:na], bm[:nb], bi[:nb], tol)
    ai_c = np.empty(na, np.float64)
    for i in range(na):
        ai_c[i] = ai[i] if (np.isfinite(ai[i]) and ai[i] > 0.0) else 0.0
    bi_c = np.empty(nb, np.float64)
    for j in range(nb):
        bi_c[j] = bi[j] if (np.isfinite(bi[j]) and bi[j] > 0.0) else 0.0
    return _cosine(am[:na], ai_c, bm[:nb], bi_c, tol)


@njit(parallel=True, cache=True)
def _fragment_pair_cosines(q, r, qmz, qit, qoff, qprec, rmz, rit, roff, rprec, tol, below_precursor, min_precursor):
    out = np.empty(q.shape[0], np.float64)
    for p in prange(q.shape[0]):
        a, b = q[p], r[p]
        ap, bp = _effective_precursors(qprec[a], rprec[b], min_precursor)
        out[p] = _fragment_cosine(qmz[qoff[a]:qoff[a + 1]], qit[qoff[a]:qoff[a + 1]], ap,
                                  rmz[roff[b]:roff[b + 1]], rit[roff[b]:roff[b + 1]], bp, tol, below_precursor)
    return out


@njit(cache=True)
def _entropy_weights(it):
    """Li et al. (Nature Methods 2021) adaptive weighted intensities: normalize finite positive intensities to
    probabilities p, compute Shannon entropy S = -sum(p * ln p); when S < 3, reweight p_i <- p_i^(0.25 + 0.25 * S)
    and renormalize."""
    n = it.shape[0]
    p = np.empty(n, np.float64)
    total = 0.0
    for i in range(n):
        v = it[i]
        if np.isfinite(v) and v > 0.0:
            total += v
    if not np.isfinite(total) or total <= 0.0:
        for i in range(n):
            p[i] = 0.0
        return p, False
    s = 0.0
    for i in range(n):
        v = it[i]
        if np.isfinite(v) and v > 0.0:
            pi = v / total
            p[i] = pi
            if pi > 0.0:
                s -= pi * np.log(pi)
        else:
            p[i] = 0.0
    if not np.isfinite(s):
        return p, False
    if s < 3.0:
        w = 0.25 + 0.25 * s
        wtot = 0.0
        for i in range(n):
            if p[i] > 0.0:
                pw = p[i] ** w
                p[i] = pw
                wtot += pw
        if not np.isfinite(wtot) or wtot <= 0.0:
            return p, False
        for i in range(n):
            p[i] /= wtot
    return p, True


@njit(cache=True)
def _entropy_similarity(am, ai, ap, bm, bi, bp, tol, below_precursor):
    """Li et al. (Nature Methods 2021) weighted spectral entropy similarity (precursor-stripped):
      Sim(A, B) = 1 - (2 * S((A + B)/2) - S(A) - S(B)) / ln(4)
                = (1 / ln(4)) * sum_{matched (a, b)} [(a + b) ln(a + b) - a ln(a) - b ln(b)]
    with greedy one-to-one matching within `tol` Da taking the largest contribution first (stable mergesort)."""
    na = _prefix_below(am, ap, below_precursor)
    nb = _prefix_below(bm, bp, below_precursor)
    if na == 0 or nb == 0:
        return 0.0
    am = am[:na]
    bm = bm[:nb]
    n = 0
    j0 = 0
    for i in range(na):
        while j0 < nb and bm[j0] < am[i] - tol - SLACK:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= am[i] + tol + SLACK:
            if abs(am[i] - bm[j]) <= tol:
                n += 1
            j += 1
    if n == 0:
        return 0.0
    pa, ok_a = _entropy_weights(ai[:na])
    pb, ok_b = _entropy_weights(bi[:nb])
    if not ok_a or not ok_b:
        return 0.0
    pi = np.empty(n, np.int64)
    pj = np.empty(n, np.int64)
    w = np.empty(n, np.float64)
    k = 0
    j0 = 0
    for i in range(na):
        while j0 < nb and bm[j0] < am[i] - tol - SLACK:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= am[i] + tol + SLACK:
            if abs(am[i] - bm[j]) <= tol:
                av = pa[i]
                bv = pb[j]
                pi[k] = i
                pj[k] = j
                if av > 0.0 and bv > 0.0:
                    ab = av + bv
                    w[k] = ab * np.log(ab) - av * np.log(av) - bv * np.log(bv)
                else:
                    w[k] = 0.0
                k += 1
            j += 1
    order = np.argsort(-w, kind="mergesort")
    used_a = np.zeros(na, np.bool_)
    used_b = np.zeros(nb, np.bool_)
    s = 0.0
    for t in range(n):
        p = order[t]
        if used_a[pi[p]] or used_b[pj[p]]:
            continue
        used_a[pi[p]] = True
        used_b[pj[p]] = True
        s += w[p]
    sim = s / LN4
    if sim < 0.0:
        return 0.0
    if sim > 1.0:
        return 1.0
    return sim


@njit(parallel=True, cache=True)
def _pair_entropy_similarities(q, r, qmz, qit, qoff, qprec, rmz, rit, roff, rprec, tol, below_precursor, min_precursor):
    out = np.empty(q.shape[0], np.float64)
    for p in prange(q.shape[0]):
        a, b = q[p], r[p]
        ap, bp = _effective_precursors(qprec[a], rprec[b], min_precursor)
        out[p] = _entropy_similarity(qmz[qoff[a]:qoff[a + 1]], qit[qoff[a]:qoff[a + 1]], ap,
                                     rmz[roff[b]:roff[b + 1]], rit[roff[b]:roff[b + 1]], bp, tol, below_precursor)
    return out


@njit(cache=True)
def _matched_peaks(am, ai, ap, bm, bi, bp, tol, below_precursor):
    """Number of one-to-one matched fragment peaks (both positive intensity) within `tol` below precursor."""
    na = _prefix_below(am, ap, below_precursor)
    nb = _prefix_below(bm, bp, below_precursor)
    if na == 0 or nb == 0:
        return 0
    am = am[:na]
    bm = bm[:nb]
    n = 0
    j0 = 0
    for i in range(na):
        while j0 < nb and bm[j0] < am[i] - tol - SLACK:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= am[i] + tol + SLACK:
            if abs(am[i] - bm[j]) <= tol and np.isfinite(ai[i]) and ai[i] > 0.0 and np.isfinite(bi[j]) and bi[j] > 0.0:
                n += 1
            j += 1
    if n == 0:
        return 0
    pi = np.empty(n, np.int64)
    pj = np.empty(n, np.int64)
    w = np.empty(n, np.float64)
    k = 0
    j0 = 0
    for i in range(na):
        while j0 < nb and bm[j0] < am[i] - tol - SLACK:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= am[i] + tol + SLACK:
            if abs(am[i] - bm[j]) <= tol and np.isfinite(ai[i]) and ai[i] > 0.0 and np.isfinite(bi[j]) and bi[j] > 0.0:
                pi[k] = i
                pj[k] = j
                w[k] = np.sqrt(ai[i]) * np.sqrt(bi[j])
                k += 1
            j += 1
    order = np.argsort(-w, kind="mergesort")
    used_a = np.zeros(na, np.bool_)
    used_b = np.zeros(nb, np.bool_)
    matched = 0
    for t in range(n):
        p = order[t]
        if used_a[pi[p]] or used_b[pj[p]]:
            continue
        used_a[pi[p]] = True
        used_b[pj[p]] = True
        matched += 1
    return matched


@njit(parallel=True, cache=True)
def _pair_matched_peaks(q, r, qmz, qit, qoff, qprec, rmz, rit, roff, rprec, tol, below_precursor, min_precursor):
    out = np.empty(q.shape[0], np.int32)
    for p in prange(q.shape[0]):
        a, b = q[p], r[p]
        ap, bp = _effective_precursors(qprec[a], rprec[b], min_precursor)
        out[p] = _matched_peaks(qmz[qoff[a]:qoff[a + 1]], qit[qoff[a]:qoff[a + 1]], ap,
                                rmz[roff[b]:roff[b + 1]], rit[roff[b]:roff[b + 1]], bp, tol, below_precursor)
    return out


def fragment_cosine(am, ai, ap: float, bm, bi, bp: float, tol: float = TOL_DA, below_precursor: float = BELOW_PRECURSOR) -> float:
    """Precursor-stripped fragment cosine of two spectra (peaks above precursor_mz - below_precursor removed)."""
    am, ai, bm, bi = (np.ascontiguousarray(x, np.float64) for x in (am, ai, bm, bi))
    oa, ob = np.argsort(am, kind="stable"), np.argsort(bm, kind="stable")
    return float(_fragment_cosine(am[oa], ai[oa], float(ap), bm[ob], bi[ob], float(bp), float(tol), float(below_precursor)))


def fragment_pair_cosines(q, r, qmz, qit, qoff, qprec, rmz, rit, roff, rprec, tol: float = TOL_DA,
                          below_precursor: float = BELOW_PRECURSOR, min_precursor: bool = False) -> np.ndarray:
    """(n,) float64: precursor-stripped fragment cosines for pairs `(q[k], r[k])` of two flat sorted peak tables."""
    if len(q) == 0:
        return np.zeros(0, np.float64)
    return _fragment_pair_cosines(np.asarray(q, np.int64), np.asarray(r, np.int64),
                                  np.asarray(qmz), np.asarray(qit), np.asarray(qoff), np.asarray(qprec, np.float64),
                                  np.asarray(rmz), np.asarray(rit), np.asarray(roff), np.asarray(rprec, np.float64),
                                  float(tol), float(below_precursor), bool(min_precursor))


def entropy_similarity(am, ai, ap: float, bm, bi, bp: float, tol: float = TOL_DA, below_precursor: float = BELOW_PRECURSOR) -> float:
    """Li et al. (Nature Methods 2021) weighted spectral entropy similarity of two spectra (precursor-stripped)."""
    am, ai, bm, bi = (np.ascontiguousarray(x, np.float64) for x in (am, ai, bm, bi))
    oa, ob = np.argsort(am, kind="stable"), np.argsort(bm, kind="stable")
    return float(_entropy_similarity(am[oa], ai[oa], float(ap), bm[ob], bi[ob], float(bp), float(tol), float(below_precursor)))


def pair_entropy_similarities(q, r, qmz, qit, qoff, qprec, rmz, rit, roff, rprec, tol: float = TOL_DA,
                              below_precursor: float = BELOW_PRECURSOR, min_precursor: bool = False) -> np.ndarray:
    """(n,) float64: Li et al. (Nature Methods 2021) precursor-stripped weighted spectral entropy similarities."""
    if len(q) == 0:
        return np.zeros(0, np.float64)
    return _pair_entropy_similarities(np.asarray(q, np.int64), np.asarray(r, np.int64),
                                      np.asarray(qmz), np.asarray(qit), np.asarray(qoff), np.asarray(qprec, np.float64),
                                      np.asarray(rmz), np.asarray(rit), np.asarray(roff), np.asarray(rprec, np.float64),
                                      float(tol), float(below_precursor), bool(min_precursor))


def pair_matched_peaks(q, r, qmz, qit, qoff, qprec, rmz, rit, roff, rprec, tol: float = TOL_DA,
                       below_precursor: float = BELOW_PRECURSOR, min_precursor: bool = False) -> np.ndarray:
    """(n,) int32: number of one-to-one matched fragment peaks within `tol` below precursor for each pair."""
    if len(q) == 0:
        return np.zeros(0, np.int32)
    return _pair_matched_peaks(np.asarray(q, np.int64), np.asarray(r, np.int64),
                               np.asarray(qmz), np.asarray(qit), np.asarray(qoff), np.asarray(qprec, np.float64),
                               np.asarray(rmz), np.asarray(rit), np.asarray(roff), np.asarray(rprec, np.float64),
                               float(tol), float(below_precursor), bool(min_precursor))
