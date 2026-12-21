"""Analogue propagation (rankers/README.md; docs/merges/merge_next_steps.md, item 3): library spectra similar to the query under
a mass shift point to structural relatives of the unknown, and a candidate structurally similar to those relatives is
more likely right. The scorer turns the library into evidence for candidates that have no reference spectra.

Per molecule:
  1. the query spectra   the rows as the harness gives them, already cleaned the way the library was (clean.peaks and
                         the adduct vocabulary; predict.scorers' contract: version 1 cleaned them a second time, which
                         changed 48 of 6,913 tier-1 spectra); rows of a dimer or multiply charged adduct are left out,
                         as are library rows of those adducts
  2. the analogue search per spectrum, against the visible library rows of the same polarity whose neutral mass is within
                         WINDOW_DA of the query's, both spectra read below their precursor m/z minus LOSS_MIN (the
                         precursor peak would otherwise match any reference through the shift): a prefilter (the dot
                         product of sqrt-intensity fragment vectors plus that of neutral-loss vectors over 0.01 Da bins,
                         the shift-invariant halves of the modified cosine; each library row's PREFILTER_PEAKS strongest
                         peaks) picks the EXACT_K best rows, then the exact modified cosine (`modified_cosine`: peaks
                         matched within TOL_DA directly or shifted by the precursor m/z difference, each peak used once,
                         strongest sqrt-intensity products first) and the entropy similarity over the same matching
  3. the analogues       per library molecule its best row over the molecule's spectra by the entropy similarity (SIM),
                         rows with at least MIN_MATCHED matched peaks; the N_ANALOGUES best molecules
  4. structures          each analogue's Morgan fingerprint (radius 2, 2,048 bits) from the shipped table
                         analogue_structures.parquet (rankers/analogue/build_structures.py: the pool's in_library rows),
                         each candidate's computed from its SMILES with the same generator; Tanimoto between them

The columns (per candidate c; over the analogues j, with c_j their modified cosine, e_j their entropy similarity and T_cj
the Tanimoto of c and analogue j):
  analogue_ap         max_j T_cj * c_j^P (P = 3)
  analogue_a1         max_j T_cj * c_j
  analogue_ap_ent     max_j T_cj * e_j^P
  analogue_tan_max    max_j T_cj
  analogue_tan_top    T with the first analogue (the best by SIM)
  analogue_tan_wmean  sum_j c_j^P T_cj / sum_j c_j^P
  analogue_rank       the rank of analogue_ap among the molecule's candidates (1 = best, ties share the better rank)
  analogue_gap        analogue_ap minus the best analogue_ap of the molecule's other candidates
  analogue_n50        the analogues with T_cj >= 0.5
  analogue_zero       max_j T_cj * c_j^P over the zero-shift analogues (|neutral mass difference| <= ZERO_DA: the
                      molecule's isomers, or the molecule itself when its own references are visible)
  analogue_top_sim    the first analogue's SIM (per molecule)
  analogue_n          the analogues found (per molecule)
NaN where the value does not exist: no analogue (or no zero-shift analogue for analogue_zero), a candidate whose SMILES
RDKit cannot read, a rank or gap without another candidate to compare with.

Only the library rows in ctx.visible are searched; the index over the whole library is built once per Library object and
the condition's mask is applied per query. The kernels are compiled with numba (nogil) and run on ctx.processes threads.
"""
from __future__ import annotations
from predict.paths import input_path


import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from predict.scorers import Context, MoleculeInput, Scorer, find_input

ROOT = Path(__file__).resolve().parent.parent.parent
STRUCTURES = "analogue_structures.parquet"
LOCAL_STRUCTURES = input_path("build/rankers/analogue/kaggle_dataset") / STRUCTURES
FP_RADIUS, FP_BITS = 2, 2048
TOL_DA = 0.01  # peak matching tolerance (the library search's)
BIN_DA = 0.01  # prefilter bins: a peak within TOL_DA is at most one bin away
WINDOW_DA = 200.0  # analogue neutral masses within this of the query's
PREFILTER_PEAKS = 40  # each library row's strongest peaks in the prefilter index
QUERY_PEAKS = 60  # the query's strongest peaks in the prefilter
EXACT_K = 10_000  # rows per query spectrum scored exactly (the prefilter's best)
MIN_PREFILTER = 0.05  # rows below this prefilter score are not scored exactly
LOSS_MIN = 17.0  # peaks closer than this to the precursor m/z (the precursor, its isotopes, losses below NH3) are left out
MIN_MATCHED = 4  # an analogue row needs this many matched peaks
N_ANALOGUES = 100  # analogue molecules kept per query molecule
P = 3  # the similarity's power in analogue_ap
ZERO_DA = 0.02  # zero-shift analogues
SIM = "ent"  # the similarity that ranks the analogues: "ent" (entropy) or "cos" (modified cosine)
N_FP_BYTES = FP_BITS // 8


# --------------------------------------------------------------------------------------------------------- the kernels

def _modified_cosine(qm, qw, qp, qe, rm, rw, rp, re, tol, pi, pj, pw, used_q, used_r):
    """The modified cosine and the entropy similarity of one query and one reference spectrum. qm, rm: m/z ascending;
    qw, rw: sqrt intensities divided by the spectrum's sqrt-intensity norm; qe, re: entropy-weighted intensities summing
    to 1; qp, rp: precursor m/z. Pairs within tol directly or shifted by qp - rp (only when the shift exceeds tol); each
    peak used once, strongest qw*rw first. Returns (cosine, entropy similarity, matched peaks). pi, pj, pw, used_q,
    used_r are scratch buffers (pairs: at least 2 * len(qm) * len(rm))."""
    nq, nr = len(qm), len(rm)
    n = 0
    j0 = 0
    for i in range(nq):
        while j0 < nr and rm[j0] < qm[i] - tol:
            j0 += 1
        j = j0
        while j < nr and rm[j] <= qm[i] + tol:
            pi[n] = i
            pj[n] = j
            pw[n] = qw[i] * rw[j]
            n += 1
            j += 1
    shift = qp - rp
    if abs(shift) > tol:
        j0 = 0
        for i in range(nq):
            t = qm[i] - shift
            while j0 < nr and rm[j0] < t - tol:
                j0 += 1
            j = j0
            while j < nr and rm[j] <= t + tol:
                pi[n] = i
                pj[n] = j
                pw[n] = qw[i] * rw[j]
                n += 1
                j += 1
    if n == 0:
        return 0.0, 0.0, 0
    order = np.argsort(-pw[:n], kind="mergesort")
    for i in range(nq):
        used_q[i] = False
    for j in range(nr):
        used_r[j] = False
    cos, ent, matched = 0.0, 0.0, 0
    for k in order:
        i, j = pi[k], pj[k]
        if used_q[i] or used_r[j]:
            continue
        used_q[i] = True
        used_r[j] = True
        cos += pw[k]
        a, b = qe[i], re[j]
        ent += (a + b) * np.log(a + b) - a * np.log(a) - b * np.log(b)
        matched += 1
    return cos, ent / np.log(4.0), matched


def _entropy_weights(it):
    """Entropy-weighted intensities summing to 1 (Li et al. 2021: an intensity power of 0.25 + 0.25 S below an entropy
    S of 3)."""
    p = it / it.sum()
    s = 0.0
    for v in p:
        if v > 0:
            s -= v * np.log(v)
    if s < 3.0:
        p = p ** (0.25 + 0.25 * s)
        p = p / p.sum()
    return p


def _stable_top(v, k):
    """Indices of the k largest finite prefilter scores, in the full stable sort's exact order.

    Partition only finds the cutoff. Scan in input order to keep the first ties at that cutoff, then sort
    just the selected rows. The caller has already removed NaNs with its minimum-score test.
    """
    if k == 0:
        return np.empty(0, np.int64)
    if len(v) < 2 * k:  # a near-full selection gains nothing from the extra partition and scans
        return np.argsort(-v, kind="mergesort")[:k]
    threshold = np.partition(v, len(v) - k)[len(v) - k]
    greater = 0
    for value in v:
        if value > threshold:
            greater += 1
    ties_left = k - greater
    idx = np.empty(k, np.int64)
    n = 0
    for i in range(len(v)):
        if v[i] > threshold or (v[i] == threshold and ties_left > 0):
            idx[n] = i
            n += 1
            if v[i] == threshold:
                ties_left -= 1
    return idx[np.argsort(-v[idx], kind="mergesort")]


def _search(qm, qi, qp, qbins_f, qw_f, qbins_n, qw_n, lo, hi, visible, f_off, f_pos, f_w, n_off, n_pos, n_w,
            pos_row, prec, lib_off, lib_fm, lib_fi, k_exact, min_pre, tol, loss_min):
    """One query spectrum against the rows [lo, hi) of one polarity's mass-sorted rows: the prefilter over the fragment
    and neutral-loss bins, then the exact similarities on the k_exact best visible rows. Both spectra are read below their
    precursor m/z minus loss_min (qm must already be cut). Returns (positions, cosine, entropy, matched)."""
    m = hi - lo
    acc = np.zeros(m, np.float32)
    for b in range(len(qbins_f)):
        s, e = f_off[qbins_f[b]], f_off[qbins_f[b] + 1]
        a = s + np.searchsorted(f_pos[s:e], lo)
        z = s + np.searchsorted(f_pos[s:e], hi)
        w = qw_f[b]
        for k in range(a, z):
            acc[f_pos[k] - lo] += w * f_w[k]
    for b in range(len(qbins_n)):
        s, e = n_off[qbins_n[b]], n_off[qbins_n[b] + 1]
        a = s + np.searchsorted(n_pos[s:e], lo)
        z = s + np.searchsorted(n_pos[s:e], hi)
        w = qw_n[b]
        for k in range(a, z):
            acc[n_pos[k] - lo] += w * n_w[k]
    cnt = 0
    for t in range(m):
        if acc[t] >= min_pre and visible[lo + t]:
            cnt += 1
    cand = np.empty(cnt, np.int64)
    c = 0
    for t in range(m):
        if acc[t] >= min_pre and visible[lo + t]:
            cand[c] = t
            c += 1
    if cnt > k_exact:
        o = _stable_top(acc[cand], k_exact)
        cand = cand[o]
    nq = len(qm)
    qw = np.sqrt(qi)
    qw = qw / np.sqrt(qw @ qw)
    qe = _entropy_weights(qi)
    maxr = 1
    for t in cand:
        r = pos_row[lo + t]
        maxr = max(maxr, np.searchsorted(lib_fm[lib_off[r]:lib_off[r + 1]], prec[lo + t] - loss_min))
    pi = np.empty(2 * nq * maxr, np.int64)
    pj = np.empty(2 * nq * maxr, np.int64)
    pw = np.empty(2 * nq * maxr, np.float64)
    used_q = np.zeros(nq, np.bool_)
    used_r = np.zeros(maxr, np.bool_)
    n = len(cand)
    out_pos = np.empty(n, np.int64)
    out_cos = np.empty(n, np.float64)
    out_ent = np.empty(n, np.float64)
    out_m = np.empty(n, np.int64)
    for u in range(n):
        p = lo + cand[u]
        r = pos_row[p]
        a = lib_off[r]
        b = a + np.searchsorted(lib_fm[a:lib_off[r + 1]], prec[p] - loss_min)
        out_pos[u] = p
        if b == a:
            out_cos[u] = 0.0
            out_ent[u] = 0.0
            out_m[u] = 0
            continue
        rm = lib_fm[a:b]
        ri = lib_fi[a:b]
        rw = np.sqrt(ri)
        rw = rw / np.sqrt(rw @ rw)
        re = _entropy_weights(ri)
        cs, en, mt = _modified_cosine(qm, qw, qp, qe, rm, rw, prec[p], re, tol, pi, pj, pw, used_q, used_r)
        out_cos[u] = cs
        out_ent[u] = en
        out_m[u] = mt
    return out_pos, out_cos, out_ent, out_m


def _prefilter_entries(rows, prec, lib_off, lib_fm, lib_fi, k, bin_da, loss_min):
    """The prefilter's entries of the rows (in their order): per row its k strongest peaks below its precursor m/z minus
    loss_min, each as (position, fragment bin, neutral-loss bin, weight = sqrt intensity over the sqrt-intensity norm of
    those peaks)."""
    total = 0
    for p in range(len(rows)):
        r = rows[p]
        total += min(k, np.searchsorted(lib_fm[lib_off[r]:lib_off[r + 1]], prec[p] - loss_min))
    pos = np.empty(total, np.int32)
    fb = np.empty(total, np.int32)
    nb = np.empty(total, np.int32)
    w = np.empty(total, np.float32)
    c = 0
    for p in range(len(rows)):
        r = rows[p]
        a = lib_off[r]
        b = a + np.searchsorted(lib_fm[a:lib_off[r + 1]], prec[p] - loss_min)
        if b == a:
            continue
        it = lib_fi[a:b]
        norm = np.sqrt(it.sum())
        if b - a > k:
            idx = np.sort(np.argsort(-it, kind="mergesort")[:k])
        else:
            idx = np.arange(b - a)
        for j in idx:
            mz = lib_fm[a + j]
            pos[c] = p
            fb[c] = int(np.floor(mz / bin_da + 0.5))
            nb[c] = int(np.floor((prec[p] - mz) / bin_da + 0.5))
            w[c] = np.sqrt(it[j]) / norm
            c += 1
    return pos, fb, nb, w


def _by_bin(bins, pos, w, n_bins):
    """Counting sort of the entries by bin (entries with bin -1 dropped), stable, so positions stay ascending within a
    bin. Returns (offsets (n_bins + 1), positions, weights)."""
    counts = np.zeros(n_bins + 1, np.int64)
    for b in bins:
        if b >= 0:
            counts[b + 1] += 1
    off = np.cumsum(counts)
    fill = off[:-1].copy()
    out_pos = np.empty(off[-1], np.int32)
    out_w = np.empty(off[-1], np.float32)
    for e in range(len(bins)):
        b = bins[e]
        if b < 0:
            continue
        out_pos[fill[b]] = pos[e]
        out_w[fill[b]] = w[e]
        fill[b] += 1
    return off, out_pos, out_w


try:
    from numba import njit
    _modified_cosine = njit(nogil=True, cache=True)(_modified_cosine)
    _entropy_weights = njit(nogil=True, cache=True)(_entropy_weights)
    _stable_top = njit(nogil=True, cache=True)(_stable_top)
    _search = njit(nogil=True, cache=True)(_search)
    _prefilter_entries = njit(nogil=True, cache=True)(_prefilter_entries)
    _by_bin = njit(nogil=True, cache=True)(_by_bin)
    COMPILED = True
except ImportError:  # pragma: no cover - the same code in Python: correct, very slow
    COMPILED = False


def modified_cosine(qm, qi, qp, rm, ri, rp, tol: float = TOL_DA, loss_min: float = LOSS_MIN) -> tuple[float, float, int]:
    """The reference measure on two peak lists (m/z ascending, raw intensities), each read below its precursor m/z minus
    loss_min: (modified cosine over sqrt intensities, entropy similarity over the same matching, matched peaks)."""
    qm, qi, rm, ri = (np.asarray(v, np.float64) for v in (qm, qi, rm, ri))
    q, r = qm < qp - loss_min, rm < rp - loss_min
    qm, qi, rm, ri = qm[q], qi[q], rm[r], ri[r]
    if len(qm) == 0 or len(rm) == 0:
        return 0.0, 0.0, 0
    qw, rw = np.sqrt(qi), np.sqrt(ri)
    qw, rw = qw / np.sqrt(qw @ qw), rw / np.sqrt(rw @ rw)
    n = 2 * len(qm) * len(rm)
    c, e, m = _modified_cosine(qm, qw, float(qp), _entropy_weights(qi), rm, rw, float(rp), _entropy_weights(ri), tol, np.empty(n, np.int64),
                               np.empty(n, np.int64), np.empty(n, np.float64), np.zeros(len(qm), np.bool_), np.zeros(len(rm), np.bool_))
    return float(c), float(e), int(m)


# ----------------------------------------------------------------------------------------------------------- the index

def _monomer_adducts(adducts: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per adduct of the list: (usable: n_M 1 and charge +-1, polarity sign, the neutral-mass shift)."""
    from clean.adducts import ADDUCTS
    ok, sign, shift = np.zeros(len(adducts), bool), np.zeros(len(adducts), np.int64), np.zeros(len(adducts))
    for i, a in enumerate(adducts):
        z, n_m, s = ADDUCTS.get(a, (0, 0, 0.0))
        ok[i] = n_m == 1 and abs(z) == 1
        sign[i], shift[i] = int(np.sign(z)), s
    return ok, sign, shift


class Polarity:
    """One polarity's usable library rows sorted by neutral mass, with the prefilter's bin indexes."""

    def __init__(self, lib, rows: np.ndarray, mass: np.ndarray):
        o = np.argsort(mass, kind="stable")
        self.rows, self.mass = rows[o].astype(np.int64), mass[o]
        self.prec = lib.precursor[self.rows].astype(np.float64)
        pos, fb, nb, w = _prefilter_entries(self.rows, self.prec, lib.off, lib.fm, lib.fi, PREFILTER_PEAKS, BIN_DA, LOSS_MIN)
        self.n_bins = int(max(fb.max(initial=0), nb.max(initial=0))) + 2
        self.f = _by_bin(fb, pos, w, self.n_bins)
        self.nl = _by_bin(nb, pos, w, self.n_bins)
        self.entries = len(pos)

    def window(self, mass: float) -> tuple[int, int]:
        lo, hi = np.searchsorted(self.mass, [mass - WINDOW_DA, mass + WINDOW_DA])
        return int(lo), int(hi)


class AnalogueIndex:
    """The library's usable rows (monomer, singly charged adducts, at least one peak) per polarity."""

    def __init__(self, lib, log=print):
        t = time.time()
        ok, sign, shift = _monomer_adducts(lib.adducts)
        code = lib.adduct_code
        has_peaks = np.diff(lib.off) > 0
        mass = lib.precursor - shift[code]  # charge 1, one molecule: M = m/z - shift
        self.pol = {}
        for s in (1, -1):
            rows = np.flatnonzero(ok[code] & (sign[code] == s) & has_peaks)
            self.pol[s] = Polarity(lib, rows, mass[rows])
        self.lib = lib
        import pandas as pd
        codes, uniques = pd.factorize(pd.Series(lib.molecule_key, dtype=object))
        self.mol_code, self.mol_keys = codes.astype(np.int64), np.asarray(uniques, dtype=object)  # library row -> molecule code -> key
        parts = [f"{len(p.rows):,} {'positive' if s > 0 else 'negative'} rows ({p.entries:,} prefilter entries)" for s, p in self.pol.items()]
        log(f"analogue index: {', '.join(parts)} ({time.time() - t:.0f} s)")

    def visible(self, mask: np.ndarray | None) -> dict:
        return {s: (np.ones(len(p.rows), np.bool_) if mask is None else np.asarray(mask, bool)[p.rows]) for s, p in self.pol.items()}


# ------------------------------------------------------------------------------------------------------ the structures

def fingerprint(smiles: str) -> np.ndarray | None:
    """(N_FP_BYTES,) uint8: the packed Morgan fingerprint (radius 2, 2,048 bits) of a SMILES, or None when RDKit cannot
    read it."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smiles) if smiles else None
    if m is None:
        return None
    return np.packbits(_generator().GetFingerprintAsNumPy(m).astype(np.uint8))


_GEN = None


def _generator():
    global _GEN
    if _GEN is None:
        from rdkit.Chem import rdFingerprintGenerator
        _GEN = rdFingerprintGenerator.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_BITS)
    return _GEN


_POP8 = np.array([bin(i).count("1") for i in range(256)], np.uint8)


def popcount(a: np.ndarray) -> np.ndarray:
    """Bits set along the last axis of a uint8 array."""
    return _POP8[a].sum(axis=-1, dtype=np.int64)


def _intersections(a: np.ndarray, b: np.ndarray, pop8: np.ndarray) -> np.ndarray:
    """Integer intersection counts without the candidates x analogues x fingerprint-bytes temporary arrays."""
    out = np.empty((len(a), len(b)), np.int64)
    for i in range(len(a)):
        for j in range(len(b)):
            count = 0
            for k in range(a.shape[1]):
                count += pop8[a[i, k] & b[j, k]]
            out[i, j] = count
    return out


if COMPILED:
    _intersections = njit(nogil=True, cache=True)(_intersections)


def tanimoto(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(len(a), len(b)) Tanimoto of packed fingerprints (uint8 rows); 0 for two empty fingerprints."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    inter = _intersections(a, b, _POP8) if COMPILED else popcount(a[:, None, :] & b[None, :, :])
    union = popcount(a)[:, None] + popcount(b)[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1), 0.0)


class Structures:
    """The library molecules' fingerprints (analogue_structures.parquet: molecule_key, fp)."""

    def __init__(self, path):
        import pyarrow.parquet as pq
        t = pq.read_table(path, columns=["molecule_key", "fp"])
        self.row = {k: i for i, k in enumerate(t.column("molecule_key").to_pylist())}
        fp = t.column("fp").combine_chunks()
        self.fp = np.frombuffer(fp.buffers()[1], np.uint8, len(fp) * N_FP_BYTES, fp.offset * N_FP_BYTES).reshape(len(fp), N_FP_BYTES)


# ------------------------------------------------------------------------------------------------------------ the scorer

COLUMNS = ("analogue_ap", "analogue_a1", "analogue_ap_ent", "analogue_tan_max", "analogue_tan_top", "analogue_tan_wmean", "analogue_rank",
           "analogue_gap", "analogue_n50", "analogue_zero", "analogue_top_sim", "analogue_n")


def query_spectra(rows) -> list[tuple]:
    """The usable spectra of a molecule's rows (already cleaned, adducts in the vocabulary: predict.scorers' contract):
    (m/z, intensities, precursor m/z, neutral mass, polarity sign), read below the precursor m/z minus LOSS_MIN;
    monomer singly charged adducts only; a spectrum without a peak there is left out."""
    from clean.adducts import ADDUCTS
    out = []
    if rows is None or len(rows) == 0:
        return out
    for mz, it, prec, a in zip(rows["ms2_mzs"], rows["ms2_normalized_intensities"], rows["precursor_mz"], rows["adduct"]):
        if a not in ADDUCTS:
            continue
        z, n_m, shift = ADDUCTS[a]
        if n_m != 1 or abs(z) != 1 or prec is None or not np.isfinite(prec) or mz is None or len(mz) == 0:
            continue
        mz, it = np.asarray(mz, float), np.asarray(it, float)
        keep = mz < float(prec) - LOSS_MIN
        if not keep.any():
            continue
        out.append((np.ascontiguousarray(mz[keep], np.float64), np.ascontiguousarray(it[keep], np.float64), float(prec), float(prec) - shift,
                    int(np.sign(z))))
    return out


def query_bins(mz: np.ndarray, it: np.ndarray, prec: float) -> tuple:
    """The prefilter's query side (peaks already cut below the precursor m/z minus LOSS_MIN): the QUERY_PEAKS strongest
    peaks spread over their bin and the two neighbours, for the fragments and the neutral losses; weights sqrt intensity
    over the sqrt-intensity norm of all the peaks."""
    w = np.sqrt(it) / np.sqrt(it.sum())
    keep = np.argsort(-it, kind="stable")[:QUERY_PEAKS]
    mz, w = mz[keep], w[keep]
    spread = np.array([-1, 0, 1])
    fb = (np.floor(mz / BIN_DA + 0.5).astype(np.int64)[:, None] + spread).ravel()
    fw = np.repeat(w, 3)
    nb = (np.floor((prec - mz) / BIN_DA + 0.5).astype(np.int64)[:, None] + spread).ravel()
    return fb, fw, nb, fw.copy()


class AnalogueScorer(Scorer):
    name = "analogue"
    columns = COLUMNS
    uses_library = True
    version = "2"  # 2: the rows are taken as cleaned (version 1 cleaned them again)

    def __init__(self):
        self.index: AnalogueIndex | None = None
        self.vis_key, self.vis = None, None
        self.structures: Structures | None = None
        self.cand_fp: dict[str, np.ndarray | None] = {}
        self.timing = {"search_s": 0.0, "features_s": 0.0, "spectra": 0, "molecules": 0}
        self.found: dict = {}  # (ctx.key, molecule_id) -> the molecule's analogues, the last context's only (predict/class3 reuses them)
        self.found_depth: dict = {}  # (ctx.key, explicit depth, molecule_id); never replaces the default scorer's cache

    def prepare(self, ctx: Context) -> None:
        if ctx.library is None:
            raise ValueError("the analogue scorer needs the library")
        if self.index is None or self.index.lib is not ctx.library:
            self.index = AnalogueIndex(ctx.library, log=ctx.log)
            self.vis_key = None
            self.found.clear()
            self.found_depth.clear()
        if self.vis_key is None or self.vis_key != ctx.key:
            self.vis = self.index.visible(ctx.visible)
            self.vis_key = ctx.key
        if self.structures is None:
            path = find_input(STRUCTURES, local=LOCAL_STRUCTURES)
            if path is None:
                raise FileNotFoundError(f"{STRUCTURES}: build it with rankers/analogue/build_structures.py")
            t = time.time()
            self.structures = Structures(path)
            ctx.log(f"analogue structures: {len(self.structures.row):,} library molecules ({time.time() - t:.0f} s)")

    # ---------------------------------------------------------------------------------------------------- the search

    def search(self, spec: tuple) -> tuple:
        """One query spectrum: (library rows, cosine, entropy, matched, neutral mass difference) of its scored rows."""
        mz, it, prec, mass, sign = spec
        pol, vis = self.index.pol[sign], self.vis[sign]
        lo, hi = pol.window(mass)
        if hi <= lo:
            e = np.zeros(0)
            return np.zeros(0, np.int64), e, e, np.zeros(0, np.int64), e
        fb, fw, nb, nw = query_bins(mz, it, prec)
        fb_ok, nb_ok = (fb >= 0) & (fb < pol.n_bins - 1), (nb >= 0) & (nb < pol.n_bins - 1)
        lib = self.index.lib
        pos, cos, ent, m = _search(mz, it, prec, fb[fb_ok], fw[fb_ok].astype(np.float32), nb[nb_ok], nw[nb_ok].astype(np.float32), lo, hi, vis,
                                   *pol.f, *pol.nl, pol.rows, pol.prec, lib.off, lib.fm, lib.fi, EXACT_K, MIN_PREFILTER, TOL_DA, LOSS_MIN)
        return pol.rows[pos], cos, ent, m, mass - pol.mass[pos]

    def analogues(self, results: list[tuple], depth: int | None = None) -> dict:
        """The molecule's analogues: per library molecule its best row over the spectra (by SIM, ties by the smaller mass
        difference; rows with at least MIN_MATCHED matched peaks) as (similarity, cosine, entropy, mass difference); the
        N_ANALOGUES best, best first (ties by molecule code: the order of first appearance in the library)."""
        depth = N_ANALOGUES if depth is None else int(depth)
        if depth < 1:
            raise ValueError("analogue depth must be positive")
        if not results:
            return {}
        rows, cos, ent, m, dm = (np.concatenate(v) for v in zip(*results))
        ok = m >= MIN_MATCHED
        rows, cos, ent, dm = rows[ok], cos[ok], ent[ok], dm[ok]
        if len(rows) == 0:
            return {}
        sim = cos if SIM == "cos" else ent
        codes = self.index.mol_code[rows]
        o = np.lexsort((codes, np.abs(dm), -sim))
        _, first = np.unique(codes[o], return_index=True)
        sel = o[np.sort(first)[:depth]]
        keys = self.index.mol_keys[codes[sel]]
        return {k: (float(sim[i]), float(cos[i]), float(ent[i]), float(dm[i])) for k, i in zip(keys, sel)}

    # ------------------------------------------------------------------------------------------------------ the columns

    def candidate_fps(self, smiles: list[str]) -> list[np.ndarray | None]:
        out = []
        for s in smiles:
            if s not in self.cand_fp:
                self.cand_fp[s] = fingerprint(s)
            out.append(self.cand_fp[s])
        return out

    def features(self, m: MoleculeInput, analogues: dict) -> np.ndarray:
        n = len(m.keys)
        X = np.full((n, len(COLUMNS)), np.nan)
        col = {c: i for i, c in enumerate(COLUMNS)}
        st = self.structures
        akeys = [k for k in analogues if k in st.row]
        X[:, col["analogue_n"]] = len(akeys)
        if n == 0 or not akeys:
            if n:
                X[:, col["analogue_n50"]] = 0.0
            return X
        sim = np.array([analogues[k][0] for k in akeys])  # SIM: the order of the analogues
        cos = np.array([analogues[k][1] for k in akeys])
        ent = np.array([analogues[k][2] for k in akeys])
        dm = np.array([analogues[k][3] for k in akeys])
        B = st.fp[[st.row[k] for k in akeys]]
        fps = self.candidate_fps(m.smiles)
        ok = np.array([f is not None for f in fps])
        X[:, col["analogue_top_sim"]] = sim.max()
        if not ok.any():
            return X
        A = np.stack([f for f in fps if f is not None])
        T = tanimoto(A, B)
        sp, ep = np.clip(cos, 0, None) ** P, np.clip(ent, 0, None) ** P
        top = 0  # the analogues are in descending SIM
        ap = (T * sp).max(axis=1)
        vals = {"analogue_ap": ap, "analogue_a1": (T * cos).max(axis=1), "analogue_ap_ent": (T * ep).max(axis=1), "analogue_tan_max": T.max(axis=1),
                "analogue_tan_top": T[:, top], "analogue_tan_wmean": (T @ sp) / sp.sum() if sp.sum() > 0 else np.full(len(A), np.nan),
                "analogue_n50": (T >= 0.5).sum(axis=1).astype(float)}
        zero = np.abs(dm) <= ZERO_DA
        vals["analogue_zero"] = (T[:, zero] * sp[zero]).max(axis=1) if zero.any() else np.full(len(A), np.nan)
        if len(ap) > 1:
            vals["analogue_rank"] = 1.0 + (ap[None, :] > ap[:, None]).sum(axis=1)
            o = np.sort(ap)[::-1]
            vals["analogue_gap"] = ap - np.where(ap == o[0], o[1], o[0])
        for c, v in vals.items():
            X[ok, col[c]] = v
        return X

    def find(self, molecules: list[MoleculeInput], ctx: Context, *, depth: int | None = None) -> dict[str, dict]:
        """{molecule_id: its analogues (self.analogues: library molecule key -> (SIM, cosine, entropy, neutral mass
        difference), best first)} from the search of its spectra in ctx's visible library; kept in self.found under
        (ctx.key, molecule_id) for the last context only, so that predict/class3 reads the same analogues.
        An explicit depth uses a separate cache and leaves the default scorer's scores/cache unchanged."""
        if depth is not None and int(depth) < 1:
            raise ValueError("analogue depth must be positive")
        self.prepare(ctx)
        t0 = time.time()
        specs = {m.molecule_id: query_spectra(m.rows) for m in molecules}
        flat = [(mid, s) for mid, ss in specs.items() for s in ss]
        threads = max(1, int(ctx.processes or 1))
        if threads > 1 and len(flat) > 1:
            with ThreadPoolExecutor(threads) as ex:
                res = list(ex.map(self.search, [s for _, s in flat]))
        else:
            res = [self.search(s) for _, s in flat]
        by_mol: dict[str, list] = {mid: [] for mid in specs}
        for (mid, _), r in zip(flat, res):
            by_mol[mid].append(r)
        out = {mid: self.analogues(by_mol[mid], depth) for mid in specs}
        if any(k[0] != ctx.key for k in self.found):
            self.found = {}
        if any(k[0] != ctx.key for k in self.found_depth):
            self.found_depth = {}
        if depth is None:
            self.found.update({(ctx.key, mid): a for mid, a in out.items()})
        else:
            self.found_depth.update({(ctx.key, int(depth), mid): a for mid, a in out.items()})
        self.timing["search_s"] += time.time() - t0
        self.timing["spectra"] += len(flat)
        return out

    def score(self, molecules: list[MoleculeInput], ctx: Context) -> dict[str, np.ndarray]:
        found = self.find(molecules, ctx)
        t1 = time.time()
        out = {m.molecule_id: self.features(m, found[m.molecule_id]) for m in molecules}
        self.timing["features_s"] += time.time() - t1
        self.timing["molecules"] += len(molecules)
        return out


SCORER = AnalogueScorer()
