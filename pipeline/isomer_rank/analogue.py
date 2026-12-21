"""The analogue search: reference spectra that resemble a query spectrum under a mass shift point to structural
relatives of the unknown, and a candidate structurally similar to those relatives is more likely right. Ported from the
archive's analogue scorer (legacy-pipeline/predict/scorers/analogue.py; its design, choices and readings:
legacy-pipeline/results/rankers/analogue/README.md) without its 12 feature columns, so that the isomer stage can build
its own score term from the list of analogues. Every constant and rule is the archive's; pipeline/tests/test_analogue.py
holds this module to the archive's functions with exact equality.

  .venv/bin/python -I pipeline/isomer_rank/analogue.py structures --library build/clean/combined.parquet \\
        --reference build/isomer_rank/reference --out build/isomer_rank/analogue/structures.parquet [--processes 4]
  .venv/bin/python -I pipeline/isomer_rank/analogue.py measure --spectra <spectra.parquet> --reference <dir>
        [--hide <hide.parquet>] [--spectra-count 50] [--processes 4] [--out <file.json>]

Per query molecule (its spectra together):
  1. the query spectra   the rows as given, already cleaned (the pipeline's spectra step cleaned them once, as every
                         reference spectrum was; they are never cleaned again here). Only an adduct of
                         clean.adducts.ADDUCTS that is an ion of one molecule with charge +-1 is used (the monomer-adduct
                         rule: a dimer or a multiply charged ion is left out, on both sides), with a finite precursor m/z.
                         Both spectra are read below their precursor m/z minus LOSS_MIN: with the precursor peak kept,
                         the shifted matching pairs any two precursor peaks. A spectrum without a peak there is left out.
  2. the search          per query spectrum, against the visible reference spectra of the same polarity (the adduct's
                         charge sign) whose neutral mass (precursor m/z minus the adduct's shift) is within WINDOW_DA of
                         the query's. A prefilter (the dot product of sqrt-intensity fragment vectors plus that of
                         neutral-loss vectors over BIN_DA bins: the shift-invariant halves of the modified cosine; each
                         reference spectrum's PREFILTER_PEAKS strongest peaks, the query's QUERY_PEAKS strongest spread
                         over their bin and its two neighbours) keeps the spectra scoring at least MIN_PREFILTER, the
                         EXACT_K best of them (ties: the earlier in the index's neutral-mass order). On those, the exact
                         modified cosine (`modified_cosine`: peaks matched within TOL_DA directly or shifted by the
                         precursor m/z difference when it exceeds TOL_DA, each peak used once, strongest sqrt-intensity
                         products first, stable) and the entropy similarity over the same matching (Li et al. 2021's
                         weighting, `_entropy_weights`).
  3. the analogues       per library molecule (reference key) its best spectrum over the query molecule's spectra by the
                         entropy similarity (SIM), then the smaller |neutral-mass shift|; spectra with at least
                         MIN_MATCHED matched peaks only; the N_ANALOGUES best molecules, best first (ties: the smaller key
                         position, as keys.npy sorts them). Each with its key, its spectrum, the modified cosine, the
                         entropy similarity, the matched peaks, the shift (the query's neutral mass minus that
                         spectrum's) and whether it is a zero-shift analogue (|shift| <= ZERO_DA: an isomer of the query,
                         or the molecule itself when its own reference spectra are visible).
  4. the structures      each library molecule's packed Morgan fingerprint (radius 2, 2,048 bits; `fingerprint`), from
                         the table `build_structures` writes: per reference key, the first SMILES of the cleaned table's
                         rows under that molecule_key, in the table's order. A candidate's fingerprint comes from the same
                         generator; `tanimoto` compares the two sets.

Visibility is per query molecule: `find` takes, per molecule, the reference spectra it may not see (positions in the
reference file; `read_hide` reads them from a hide file of (molecule_id, observation_key), the stage's format). The
evaluation hides a molecule's own reference spectra this way; without it, the molecule would be its own best analogue.
The index over the whole reference file is built once; a molecule's mask is applied per query spectrum.

The API: `AnalogueIndex(reference)` (`visible`, `search`, `analogues`, `find`) and `Analogues` (one molecule's list, best
first); the query side `query_spectra`, `molecule_spectra`, `query_bins`; `read_hide`; `modified_cosine`; the
structures `fingerprint`, `popcount`, `tanimoto`, `Structures` (the table's reader) and `build_structures` (the offline
builder); `measure` (the real-data check below).

Where it differs from the archive:
  - The index is built from the pipeline's reference file (reference.py: memory-mapped, rows sorted by key, adduct and
    observation key), not from the archive's Library (the cleaned table's rows in the table's order). The arithmetic of
    every pair of spectra is the same (both hold the table's float64 peaks as they are). Two tie-breaks follow the row
    order and so can differ on real data: among reference spectra of exactly equal neutral mass (replicates under one
    precursor m/z are common), the index's order is the reference file's, which decides which of the spectra tied at
    the EXACT_K cut are scored; and among library molecules tied on the entropy similarity and |shift|, the order (and
    so the N_ANALOGUES cut) follows the key's position in keys.npy (sorted), where the archive's followed the molecule's
    first row in the table. On spectra laid out in the same order the two are equal to the bit
    (pipeline/tests/test_analogue.py).
  - Visibility is per molecule, where the archive's was one mask per benchmark condition.
  - The thread pool runs over molecules, where the archive's ran over spectra; each spectrum's search is independent,
    so the results are the same.
  - The structures come from the cleaned table's SMILES under each reference key; the archive's came from the
    candidate pool's in_library rows (build/rankers/analogue/kaggle_dataset/analogue_structures.parquet, 274,634
    molecules).
  - Not ported: the 12 columns (with their power P = 3), the AnalogueScorer and its harness (Context, MoleculeInput,
    find_input), the archive's caches of found analogues and candidate fingerprints.

Measured on 13 November 2026 at 00:21 on the shared 32-CPU box, under a load average of 34.5, 34.3 and 36.3
(`uptime`), with `measure` (record: build/isomer_rank/analogue/measure_public_natural_products.json):
  - The index over the reference file: 1,389,374 positive and 517,019 negative spectra, 49,583,447 prefilter entries
    (the archive's own counts on its library), 0.82 GiB of its own arrays, built in 9.8 s (7 s in a second run). The
    process held 2.8 GiB after the build: 1.0 GiB of its own, 1.8 GiB of memory-mapped peaks (file pages, shared and
    reclaimable); 3.2 GiB at its peak.
  - The search, on 50 query spectra of 21 molecules of Public natural products (the evaluation's up_to_3_spectra file,
    molecules drawn with seed 0, each with its own reference spectra hidden by the evaluation's noref hide file: 1,683
    spectra): 38.5 ms a spectrum on one thread (median 35.4 ms, at most 125 ms; a median of 0.46 M reference spectra
    in the window), 10.5 ms a spectrum on four threads. The archive measured 48 ms and 12.4 ms on its laptop. The first
    call compiles the kernels unless numba's cache (pipeline/isomer_rank/__pycache__) already holds them.
  - What it found: 20 of the 21 molecules had analogues, each the full 100; the best analogue's entropy similarity had
    a median of 0.84 (quartiles 0.68 and 0.92, range 0.32 to 0.98); 0.95 zero-shift analogues a molecule on average
    (isomers: the molecule's own spectra were hidden). No hidden spectrum came back.
  - Against the archive's code on the same 50 spectra (a scratch check, not tracked): the archive's index over the
    reference file's arrays in its order gave the same index and the same search results and analogue lists to the
    bit; over the same spectra in the cleaned table's order (the archive's Library), every search scored the same
    spectra with the same values, and 20 of the 21 lists were identical; in the 21st, two molecules tied on every value
    at position 57 swapped places.

The structure table built from build/clean/combined.parquet (build/isomer_rank/analogue/structures.json): 274,785
keys, none unreadable; 3,197 keys (1.2 %) carry more than one distinct SMILES in the table (stereoisomers, tautomers),
and the first in the table's order is taken. Against the archive's table (274,634 keys, all of them here): 271,887
fingerprints identical, 2,747 different. The archive took the candidate pool's SMILES, which for some keys is the
competition key's canonical tautomer (phenol as cyclohexa-2,4-dienone, O=C1C=CC=CC1; Tanimoto 0.08 against phenol's
fingerprint); 687 of the 2,747 share less than half their bits. The isomer index's candidates carry the pool's SMILES,
so a candidate whose key is an analogue's key can get a Tanimoto below 1 against it: a score term may want to set
T = 1 when the keys are equal.

numpy, pyarrow and numba at run time; RDKit for the fingerprints only (imported inside `fingerprint`).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script under `python -I`

import numpy as np  # noqa: E402

from pipeline.isomer_rank import BUILD, CLEANED_TABLE, REFERENCE_DIR, SHARED  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402

ANALOGUE_DIR = SHARED / "analogue"  # read (the shared inputs)
STRUCTURES_FILE = ANALOGUE_DIR / "structures.parquet"
STRUCTURES_OUT = BUILD / "analogue" / "structures.parquet"  # where build_structures writes: this checkout's build/
STRUCTURES_VERSION = "1"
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
ZERO_DA = 0.02  # zero-shift analogues
SIM = "ent"  # the similarity that ranks the analogues: "ent" (entropy) or "cos" (modified cosine)
N_FP_BYTES = FP_BITS // 8
PROCESSES = min(4, os.cpu_count() or 1)


# --------------------------------------------------------------------------------------------------------- the kernels
# The archive's kernels, line for line (legacy-pipeline/predict/scorers/analogue.py).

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


# ----------------------------------------------------------------------------------------------------- the query side

def monomer_adducts(adducts: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per adduct of the list: (usable: n_M 1 and charge +-1, polarity sign, the neutral-mass shift). The archive's
    `_monomer_adducts`."""
    from clean.adducts import ADDUCTS
    ok, sign, shift = np.zeros(len(adducts), bool), np.zeros(len(adducts), np.int64), np.zeros(len(adducts))
    for i, a in enumerate(adducts):
        z, n_m, s = ADDUCTS.get(a, (0, 0, 0.0))
        ok[i] = n_m == 1 and abs(z) == 1
        sign[i], shift[i] = int(np.sign(z)), s
    return ok, sign, shift


def query_spectra(rows) -> list[tuple]:
    """The usable spectra of a molecule's rows (a pandas DataFrame, or a mapping of column to sequence, with ms2_mzs,
    ms2_normalized_intensities, precursor_mz and adduct; already cleaned, adducts under their canonical names):
    (m/z, intensities, precursor m/z, neutral mass, polarity sign) per spectrum, read below the precursor m/z minus
    LOSS_MIN; monomer singly charged adducts only; a spectrum without a peak there is left out. The archive's
    `query_spectra`."""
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


def molecule_spectra(rows) -> dict[str, list[tuple]]:
    """{molecule_id: query_spectra of its rows} of a spectra table (pandas, test.parquet's schema), molecules in the
    order of their first row; a molecule without a usable spectrum gets an empty list."""
    return {str(mid): query_spectra(g) for mid, g in rows.groupby("molecule_id", sort=False)}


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


# ----------------------------------------------------------------------------------------------------------- the index

class Polarity:
    """One polarity's usable reference spectra sorted by neutral mass (stable: equal masses keep the reference file's
    order), with the prefilter's bin indexes. `rows` are positions in the reference file."""

    def __init__(self, rows: np.ndarray, mass: np.ndarray, precursor: np.ndarray, off: np.ndarray, fm: np.ndarray, fi: np.ndarray):
        o = np.argsort(mass, kind="stable")
        self.rows, self.mass = rows[o].astype(np.int64), mass[o]
        self.prec = precursor[self.rows].astype(np.float64)
        pos, fb, nb, w = _prefilter_entries(self.rows, self.prec, off, fm, fi, PREFILTER_PEAKS, BIN_DA, LOSS_MIN)
        self.n_bins = int(max(fb.max(initial=0), nb.max(initial=0))) + 2
        self.f = _by_bin(fb, pos, w, self.n_bins)
        self.nl = _by_bin(nb, pos, w, self.n_bins)
        self.entries = len(pos)

    def window(self, mass: float) -> tuple[int, int]:
        lo, hi = np.searchsorted(self.mass, [mass - WINDOW_DA, mass + WINDOW_DA])
        return int(lo), int(hi)

    def nbytes(self) -> int:
        return int(sum(a.nbytes for a in (self.rows, self.mass, self.prec, *self.f, *self.nl)))


@dataclass(frozen=True, eq=False)
class Analogues:
    """A query molecule's analogues, best first (by SIM, then the smaller |shift|, then the key position). Per analogue
    (one library molecule): `key` its competition key (str), `key_index` the key's position in the reference file's
    keys.npy, `spectrum` its best reference spectrum's position in the reference file, `sim` the similarity that ranks
    them (SIM: the entropy similarity), `cos` the modified cosine, `ent` the entropy similarity, `matched` the matched
    peaks, `shift` the query spectrum's neutral mass minus that reference spectrum's, `zero` |shift| <= ZERO_DA."""
    key: np.ndarray
    key_index: np.ndarray
    spectrum: np.ndarray
    sim: np.ndarray
    cos: np.ndarray
    ent: np.ndarray
    matched: np.ndarray
    shift: np.ndarray
    zero: np.ndarray

    def __len__(self) -> int:
        return len(self.key)

    def as_dict(self) -> dict[str, tuple[float, float, float, float]]:
        """{key: (SIM, cosine, entropy, shift)} in order: the archive's form (AnalogueScorer.analogues)."""
        return {str(k): (float(s), float(c), float(e), float(d)) for k, s, c, e, d in zip(self.key, self.sim, self.cos, self.ent, self.shift)}

    @staticmethod
    def empty() -> "Analogues":
        f, i = np.zeros(0, np.float64), np.zeros(0, np.int64)
        return Analogues(np.zeros(0, object), i, i.copy(), f, f.copy(), f.copy(), i.copy(), f.copy(), np.zeros(0, bool))


class AnalogueIndex:
    """The reference file's usable spectra (monomer, singly charged adducts, at least one peak) per polarity (1, -1).
    `reference` is a Reference or its directory."""

    def __init__(self, reference=REFERENCE_DIR, log=print):
        t = time.time()
        ref = reference if isinstance(reference, Reference) else Reference(reference)
        self.reference = ref
        ok, sign, shift = monomer_adducts(ref.adducts)
        code = np.asarray(ref.spectrum_adduct, np.int64)
        self.off = np.asarray(ref.spectrum_peak_starts)  # memory-mapped, read-only
        self.fm, self.fi = np.asarray(ref.peak_mz), np.asarray(ref.peak_intensity)
        precursor = np.asarray(ref.spectrum_precursor_mz, np.float64)
        has_peaks = np.diff(self.off) > 0
        mass = precursor - shift[code]  # charge 1, one molecule: M = m/z - shift
        self.pol: dict[int, Polarity] = {}
        self.where = np.full(ref.n, -1, np.int64)  # reference spectrum -> its position among its polarity's rows
        self.sign_of = np.zeros(ref.n, np.int8)  # reference spectrum -> its polarity, 0 when unusable
        for s in (1, -1):
            rows = np.flatnonzero(ok[code] & (sign[code] == s) & has_peaks)
            p = Polarity(rows, mass[rows], precursor, self.off, self.fm, self.fi)
            self.pol[s] = p
            self.where[p.rows] = np.arange(len(p.rows))
            self.sign_of[p.rows] = s
        self.mol_code = np.asarray(ref.spectrum_key, np.int64)  # reference spectrum -> key position
        self.mol_keys = np.array([k.decode() for k in ref.keys], dtype=object)
        self._all = {s: np.ones(len(p.rows), np.bool_) for s, p in self.pol.items()}
        self.seconds = round(time.time() - t, 2)
        parts = [f"{len(p.rows):,} {'positive' if s > 0 else 'negative'} rows ({p.entries:,} prefilter entries)" for s, p in self.pol.items()]
        log(f"analogue index: {', '.join(parts)}, {self.nbytes() / 2**30:.2f} GiB ({self.seconds:.0f} s)")

    def nbytes(self) -> int:
        """The index's own arrays (the reference file's peaks are memory-mapped, not counted)."""
        return int(sum(p.nbytes() for p in self.pol.values()) + self.where.nbytes + self.sign_of.nbytes + self.mol_code.nbytes)

    def visible(self, hidden=None) -> dict[int, np.ndarray]:
        """Per polarity, the mask of its rows a query molecule may see: every row but the reference spectra `hidden`
        (positions in the reference file; None or empty: every row, the shared masks, which must not be written)."""
        if hidden is None or len(hidden) == 0:
            return self._all
        h = np.asarray(hidden, np.int64)
        if h.min() < 0 or h.max() >= len(self.where):
            raise ValueError("a hidden reference spectrum outside the reference file")
        out = {}
        for s, p in self.pol.items():
            m = np.ones(len(p.rows), np.bool_)
            m[self.where[h[self.sign_of[h] == s]]] = False
            out[s] = m
        return out

    def search(self, spec: tuple, vis: dict[int, np.ndarray] | None = None) -> tuple:
        """One query spectrum (an item of query_spectra): (reference spectra, cosine, entropy, matched, neutral mass
        shift) of its scored spectra, in the prefilter's order. `vis`: visible(...) of its molecule (default all)."""
        mz, it, prec, mass, sign = spec
        pol, v = self.pol[sign], (self._all if vis is None else vis)[sign]
        lo, hi = pol.window(mass)
        if hi <= lo:
            e = np.zeros(0)
            return np.zeros(0, np.int64), e, e, np.zeros(0, np.int64), e
        fb, fw, nb, nw = query_bins(mz, it, prec)
        fb_ok, nb_ok = (fb >= 0) & (fb < pol.n_bins - 1), (nb >= 0) & (nb < pol.n_bins - 1)
        pos, cos, ent, m = _search(mz, it, prec, fb[fb_ok], fw[fb_ok].astype(np.float32), nb[nb_ok], nw[nb_ok].astype(np.float32), lo, hi, v,
                                   *pol.f, *pol.nl, pol.rows, pol.prec, self.off, self.fm, self.fi, EXACT_K, MIN_PREFILTER, TOL_DA, LOSS_MIN)
        return pol.rows[pos], cos, ent, m, mass - pol.mass[pos]

    def analogues(self, results: list[tuple], depth: int | None = None) -> Analogues:
        """A molecule's analogues from the search results of its spectra: per library molecule its best spectrum (by
        SIM, ties by the smaller |shift|; spectra with at least MIN_MATCHED matched peaks), the `depth` (N_ANALOGUES)
        best, best first (ties by key position). The archive's AnalogueScorer.analogues."""
        depth = N_ANALOGUES if depth is None else int(depth)
        if depth < 1:
            raise ValueError("analogue depth must be positive")
        if not results:
            return Analogues.empty()
        rows, cos, ent, m, dm = (np.concatenate(v) for v in zip(*results))
        ok = m >= MIN_MATCHED
        rows, cos, ent, m, dm = rows[ok], cos[ok], ent[ok], m[ok], dm[ok]
        if len(rows) == 0:
            return Analogues.empty()
        sim = cos if SIM == "cos" else ent
        codes = self.mol_code[rows]
        o = np.lexsort((codes, np.abs(dm), -sim))
        _, first = np.unique(codes[o], return_index=True)
        sel = o[np.sort(first)[:depth]]
        return Analogues(self.mol_keys[codes[sel]], codes[sel], rows[sel], sim[sel], cos[sel], ent[sel], m[sel], dm[sel], np.abs(dm[sel]) <= ZERO_DA)

    def find(self, spectra: dict[str, list[tuple]], hidden: dict[str, np.ndarray] | None = None, processes: int = 1,
             depth: int | None = None, by_polarity: bool = False) -> dict[str, Analogues]:
        """{molecule_id: its Analogues} from the search of its spectra (query_spectra items), each molecule seeing every
        reference spectrum but its own `hidden` ones (positions in the reference file; read_hide). `processes` threads
        (the kernels release the GIL), one molecule at a time each. `by_polarity`: {molecule_id: (its Analogues,
        {polarity: the Analogues of its spectra of that polarity alone})} (analogue_term's modes `mean`)."""
        def one(mid):
            vis = self.visible(None if hidden is None else hidden.get(mid))
            results = [self.search(s, vis) for s in spectra[mid]]
            if not by_polarity:
                return self.analogues(results, depth)
            return (self.analogues(results, depth),
                    {p: self.analogues([r for r, s in zip(results, spectra[mid]) if s[4] == p], depth) for p in (1, -1)})

        ids = list(spectra)
        if processes > 1 and len(ids) > 1:
            with ThreadPoolExecutor(processes) as ex:
                res = list(ex.map(one, ids))
        else:
            res = [one(mid) for mid in ids]
        return dict(zip(ids, res))


def read_hide(path, reference: Reference, molecules=None) -> tuple[dict[str, np.ndarray], dict]:
    """A hide file (parquet of molecule_id, observation_key: the reference spectra a molecule may not see, as the stage
    reads them) as {molecule_id: sorted positions in the reference file}, and its counts. `molecules`: keep only these."""
    import pyarrow.parquet as pq
    h = pq.read_table(path, columns=["molecule_id", "observation_key"]).to_pandas()
    rows_in = len(h)
    if molecules is not None:
        h = h[h.molecule_id.isin(set(molecules))]
    pos = reference.spectra_of_observation_keys(h.observation_key.tolist())
    found = pos >= 0
    out = {}
    for mid, p in zip(h.molecule_id.to_numpy()[found], pos[found]):
        out.setdefault(str(mid), []).append(int(p))
    out = {m: np.unique(np.asarray(v, np.int64)) for m, v in out.items()}
    return out, {"path": str(path), "rows": int(rows_in), "rows_kept": int(len(h)), "molecules": int(len(out)),
                 "observation_keys_not_in_the_reference": int((~found).sum()), "spectra_hidden": int(sum(len(v) for v in out.values()))}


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
    """The library molecules' fingerprints (build_structures' table: molecule_key, fp, ...)."""

    def __init__(self, path=STRUCTURES_FILE):
        import pyarrow.parquet as pq
        self.path = path
        self._smiles = None
        t = pq.read_table(path, columns=["molecule_key", "fp"])
        self.keys = np.array(t.column("molecule_key").to_pylist(), dtype=object)
        self.row = {k: i for i, k in enumerate(self.keys)}
        fp = t.column("fp").combine_chunks()
        self.fp = np.frombuffer(fp.buffers()[1], np.uint8, len(fp) * N_FP_BYTES, fp.offset * N_FP_BYTES).reshape(len(fp), N_FP_BYTES)

    def of(self, keys) -> tuple[np.ndarray, np.ndarray]:
        """(fingerprints (n, N_FP_BYTES) uint8, found (n,) bool) of the keys; a key without one gets zeros."""
        i = np.array([self.row.get(str(k), -1) for k in keys], np.int64)
        found = i >= 0
        out = np.zeros((len(i), N_FP_BYTES), np.uint8)
        out[found] = self.fp[i[found]]
        return out, found

    def smiles_of(self, keys) -> list:
        """The SMILES the fingerprints were made from (the table's column `smiles`, read at the first call), None for a
        key without one."""
        if self._smiles is None:
            import pyarrow.parquet as pq
            self._smiles = pq.read_table(self.path, columns=["smiles"]).column("smiles").to_pylist()
        return [self._smiles[self.row[str(k)]] if str(k) in self.row else None for k in keys]


def _fingerprints(smiles: list[str]) -> list[bytes | None]:
    out = []
    for s in smiles:
        f = fingerprint(s)
        out.append(None if f is None else f.tobytes())
    return out


def build_structures(library=CLEANED_TABLE, reference=REFERENCE_DIR, out=STRUCTURES_OUT, processes: int = PROCESSES, log=print) -> dict:
    """The structure table: per key of the reference file, the first SMILES of the cleaned table's rows under that
    molecule_key (the table's order) and its packed fingerprint; a key whose SMILES RDKit cannot read is left out.
    Writes `out` (parquet, sorted by key: molecule_key, smiles, distinct_smiles, fp) and a record beside it
    (<out>.json); returns the record."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from pipeline.formula_rank.stage import sha256
    from pipeline.formula_to_isomer.index import git_commit
    t0 = time.time()
    library, out = Path(library), Path(out)
    ref = reference if isinstance(reference, Reference) else Reference(reference)
    keys = np.array([k.decode() for k in ref.keys], dtype=object)
    t = pq.read_table(library, columns=["molecule_key", "normalized_smiles"])
    n_rows = t.num_rows
    log(f"read {n_rows:,} rows of {library} ({time.time() - t0:.0f} s)")
    t = t.append_column("row", pa.array(np.arange(n_rows, dtype=np.int64)))
    usable = pc.and_(pc.is_valid(t.column("normalized_smiles")), pc.not_equal(pc.utf8_length(t.column("normalized_smiles")), 0))
    usable = pc.and_(usable, pc.is_valid(t.column("molecule_key")))
    without = int(n_rows - pc.sum(pc.cast(usable, pa.int64())).as_py())
    t = t.filter(usable)
    g = t.group_by("molecule_key").aggregate([("row", "min"), ("normalized_smiles", "count_distinct")])
    kept_rows = t.column("row").to_numpy()  # ascending: the filter keeps the table's order
    first_smiles = pc.take(t.column("normalized_smiles"), pa.array(np.searchsorted(kept_rows, g.column("row_min").to_numpy())))
    table_keys = np.array(g.column("molecule_key").to_pylist(), dtype=object)
    distinct = g.column("normalized_smiles_count_distinct").to_numpy().astype(np.int64)
    del t
    at = {k: i for i, k in enumerate(table_keys)}
    missing = [k for k in keys if k not in at]
    if missing:
        raise RuntimeError(f"{len(missing)} keys of the reference file have no SMILES in {library} (e.g. {missing[:3]}): not the table it was built from")
    pick = np.array([at[k] for k in keys], np.int64)
    smiles = np.array(first_smiles.to_pylist(), dtype=object)[pick]
    distinct = distinct[pick]
    log(f"{len(keys):,} reference keys, {int((distinct > 1).sum()):,} with more than one distinct SMILES; fingerprinting on {processes} processes")
    t1 = time.time()
    todo = smiles.tolist()
    chunks = [todo[i:i + 5000] for i in range(0, len(todo), 5000)]
    if processes > 1 and len(chunks) > 1:
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context
        with ProcessPoolExecutor(processes, mp_context=get_context("spawn")) as ex:
            fps = [f for part in ex.map(_fingerprints, chunks) for f in part]
    else:
        fps = [f for part in map(_fingerprints, chunks) for f in part]
    fp_seconds = round(time.time() - t1, 1)
    ok = np.array([f is not None for f in fps])
    table = pa.table({"molecule_key": pa.array(keys[ok].tolist(), pa.string()), "smiles": pa.array(smiles[ok].tolist(), pa.string()),
                      "distinct_smiles": pa.array(distinct[ok].astype(np.int32)),
                      "fp": pa.array([f for f in fps if f is not None], pa.binary(N_FP_BYTES))})
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(out)
    packed = np.frombuffer(b"".join(f for f in fps if f is not None), np.uint8).reshape(-1, N_FP_BYTES)
    bits = popcount(packed) if len(packed) else np.zeros(1, np.int64)
    multi = np.flatnonzero(distinct > 1)
    st = library.stat()
    ref_record = ref.path / "record.json"
    library_sha = sha256(library)
    record = {
        "what": "the library molecules' packed Morgan fingerprints, keyed by the reference file's keys (pipeline/isomer_rank/analogue.py, build_structures)",
        "version": STRUCTURES_VERSION,
        "inputs": {"library": {"path": str(library), "bytes": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": library_sha, "rows": n_rows},
                   "reference": {"path": str(ref.path), "record_sha256": sha256(ref_record), "source_sha256": ref.record["source"]["sha256"],
                                 "keys": int(len(keys))},
                   "reference_built_from_this_library": ref.record["source"]["sha256"] == library_sha},
        "smiles": "per reference key, the normalized_smiles of the table's first row under that molecule_key (the table's order)",
        "counts": {"reference_keys": int(len(keys)), "table_keys": int(len(table_keys)), "table_rows_without_smiles": without,
                   "keys_with_more_than_one_distinct_smiles": int(len(multi)),
                   "distinct_smiles_per_key": {"max": int(distinct.max(initial=0)),
                                               "keys_by_count": {str(c): int(n) for c, n in zip(*np.unique(distinct, return_counts=True))}},
                   "written": int(ok.sum()), "unreadable": int((~ok).sum())},
        "unreadable_examples": [{"molecule_key": str(keys[i]), "smiles": str(smiles[i])} for i in np.flatnonzero(~ok)[:10]],
        "more_than_one_smiles_examples": [{"molecule_key": str(keys[i]), "distinct_smiles": int(distinct[i]), "first": str(smiles[i])} for i in multi[:5]],
        "fingerprint": {"type": "Morgan (RDKit rdFingerprintGenerator.GetMorganGenerator)", "radius": FP_RADIUS, "bits": FP_BITS,
                        "packing": "numpy.packbits of the bit vector"},
        "bits_set": {"mean": round(float(bits.mean()), 2), "min": int(bits.min()), "max": int(bits.max())},
        "output": {"path": str(out), "bytes": out.stat().st_size, "sha256": sha256(out)},
        "timing_s": {"total": round(time.time() - t0, 1), "fingerprints": fp_seconds, "processes": processes},
        "versions": _versions(), "git_commit": git_commit()}
    out.with_suffix(".json").write_text(json.dumps(record, indent=1) + "\n")
    log(f"wrote {out}: {record['counts']['written']:,} keys, {record['counts']['unreadable']} unreadable, "
        f"{record['output']['bytes'] / 1e6:.1f} MB ({record['timing_s']['total']} s)")
    return record


def _versions() -> dict:
    import numba
    import pyarrow as pa
    out = {"numpy": np.__version__, "pyarrow": pa.__version__, "numba": numba.__version__}
    try:
        import rdkit
        out["rdkit"] = rdkit.__version__
    except ImportError:  # pragma: no cover
        pass
    return out


# ------------------------------------------------------------------------------------------------------ the measure

def _rss_gib() -> dict:
    """This process's resident memory now and at its peak (GiB), from /proc/self/status."""
    out = {}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(("VmRSS:", "VmHWM:", "RssAnon:", "RssFile:")):
                name, kb = line.split()[:2]
                out[name.rstrip(":")] = round(int(kb) / 2**20, 3)
    except OSError:  # pragma: no cover
        pass
    return out


def _quantiles(v) -> dict:
    v = np.asarray(v, float)
    if len(v) == 0:
        return {"n": 0}
    q = np.percentile(v, [0, 10, 25, 50, 75, 90, 100])
    return {"n": int(len(v)), "min": round(float(q[0]), 4), "p10": round(float(q[1]), 4), "p25": round(float(q[2]), 4), "median": round(float(q[3]), 4),
            "p75": round(float(q[4]), 4), "p90": round(float(q[5]), 4), "max": round(float(q[6]), 4), "mean": round(float(v.mean()), 4)}


def measure(spectra, reference=REFERENCE_DIR, hide=None, n_spectra: int = 50, processes: int = PROCESSES, seed: int = 0, log=print) -> dict:
    """The search on a seeded sample of whole molecules of a cleaned spectra file (test.parquet's schema), n_spectra
    usable spectra in all, each molecule with its hidden reference spectra (a hide file) out of sight: the index's
    build time and size, the time per spectrum on one thread and on `processes`, the analogues per molecule and the
    best similarity."""
    import pyarrow.parquet as pq
    t0 = time.time()
    rss0 = _rss_gib()
    ref = Reference(reference)
    index = AnalogueIndex(ref, log=log)
    rss1 = _rss_gib()
    rows = pq.read_table(spectra, columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct"]).to_pandas()
    by_mol = molecule_spectra(rows)
    rng = np.random.default_rng(seed)
    ids = list(by_mol)
    chosen, total = [], 0
    for i in rng.permutation(len(ids)):
        k = len(by_mol[ids[i]])
        if k and total + k <= n_spectra:
            chosen.append(ids[i])
            total += k
        if total == n_spectra:
            break
    sample = {m: by_mol[m] for m in chosen}
    if not sample:
        raise ValueError(f"{spectra}: no molecule with a usable spectrum")
    hidden, hide_info = (read_hide(hide, ref, chosen) if hide is not None else ({}, None))
    # compile (or load the compiled kernels) on one spectrum, untimed
    tc = time.time()
    first = next(iter(sample))
    index.search(sample[first][0], index.visible(hidden.get(first)))
    compile_s = round(time.time() - tc, 2)
    # one thread, per spectrum
    per_spectrum, window = [], []
    results = {}
    for m, specs in sample.items():
        vis = index.visible(hidden.get(m))
        res = []
        for s in specs:
            pol = index.pol[s[4]]
            lo, hi = pol.window(s[3])
            window.append(int(hi - lo))
            t = time.perf_counter()
            res.append(index.search(s, vis))
            per_spectrum.append(time.perf_counter() - t)
        results[m] = index.analogues(res)
    t = time.perf_counter()
    threaded = index.find(sample, hidden, processes=processes)
    threaded_s = time.perf_counter() - t
    same = all(threaded[m].as_dict() == results[m].as_dict() for m in sample)
    # the hidden spectra never come back
    leaked = 0
    for m, a in results.items():
        if m in hidden:
            leaked += int(np.isin(a.spectrum, hidden[m]).sum())
    n_found = [len(a) for a in results.values()]
    best = [float(a.sim[0]) for a in results.values() if len(a)]
    best_cos = [float(a.cos[0]) for a in results.values() if len(a)]
    zero = [int(a.zero.sum()) for a in results.values()]
    try:
        load = os.getloadavg()
    except OSError:  # pragma: no cover
        load = None
    out = {"what": "the analogue search on a seeded sample of a spectra file (pipeline/isomer_rank/analogue.py, measure)",
           "date": time.strftime("%Y-%m-%d %H:%M:%S"), "load_average": load, "cpus": os.cpu_count(),
           "spectra_file": str(spectra), "reference": str(ref.path), "hide": hide_info,
           "sample": {"seed": seed, "molecules": len(sample), "spectra": total},
           "index": {"seconds": index.seconds, "bytes": index.nbytes(),
                     "rows": {("positive" if s > 0 else "negative"): int(len(p.rows)) for s, p in index.pol.items()},
                     "prefilter_entries": {("positive" if s > 0 else "negative"): int(p.entries) for s, p in index.pol.items()},
                     "rss_gib_before": rss0, "rss_gib_after": rss1},
           "first_search_s_with_compile": compile_s,
           "window_rows": _quantiles(window),
           "search_ms_per_spectrum": {"one_thread": _quantiles(np.array(per_spectrum) * 1000),
                                      f"{processes}_threads_mean": round(threaded_s / max(total, 1) * 1000, 2)},
           "threads_give_the_same_analogues": bool(same),
           "hidden_spectra_returned": leaked,
           "analogues_per_molecule": _quantiles(n_found), "molecules_without_an_analogue": int(sum(1 for v in n_found if v == 0)),
           "zero_shift_analogues_per_molecule": _quantiles(zero),
           "best_similarity_entropy": _quantiles(best), "best_analogue_cosine": _quantiles(best_cos),
           "rss_gib_end": _rss_gib(), "seconds": round(time.time() - t0, 1)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="The analogue search (pipeline/isomer_rank/analogue.py): the structure table, and a measure on real spectra.")
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("structures", help="the library molecules' fingerprints (build_structures)")
    s.add_argument("--library", default=str(CLEANED_TABLE), help="the cleaned table (default %(default)s)")
    s.add_argument("--reference", default=str(REFERENCE_DIR), help="the reference file (default %(default)s)")
    s.add_argument("--out", default=str(STRUCTURES_OUT), help="the output parquet; its record goes beside it (default %(default)s)")
    s.add_argument("--processes", type=int, default=PROCESSES, help="fingerprinting processes (default %(default)s)")
    m = sub.add_parser("measure", help="the search's speed and output on a sample of a spectra file")
    m.add_argument("--spectra", required=True, help="a cleaned spectra file (test.parquet's schema)")
    m.add_argument("--reference", default=str(REFERENCE_DIR), help="the reference file (default %(default)s)")
    m.add_argument("--hide", default=None, help="a hide file (molecule_id, observation_key)")
    m.add_argument("--spectra-count", type=int, default=50, help="usable spectra in the sample (whole molecules; default %(default)s)")
    m.add_argument("--processes", type=int, default=PROCESSES, help="threads for the threaded pass (default %(default)s)")
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--out", default=None, help="write the record here as JSON")
    a = ap.parse_args()
    if a.command == "structures":
        build_structures(a.library, a.reference, a.out, a.processes)
    else:
        rec = measure(a.spectra, a.reference, a.hide, a.spectra_count, a.processes, a.seed)
        text = json.dumps(rec, indent=1)
        print(text)
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
