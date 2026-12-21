"""Every molecular formula over the ten elements whose monoisotopic mass lies in a half-open window [lo, hi), under the
physical rules of pipeline/formula/rules.py (at least one carbon, even-electron parity, RDBE >= 0) and optional per-element
count limits (0 excludes an element). The result is complete by construction inside the window: nothing is ranked,
capped or filtered beyond the rules and the limits, and the rows come in a fixed enumeration order (a pure function of
the window and the limits), not sorted.

The kernel: nested loops over I, Br, Cl, S, P, F and N, heaviest first, each cut as soon as the partial mass passes
the window's top; the C, H and O counts are then not searched but looked up. CHO_TABLE holds every (C >= 1, H, O)
combination under TABLE_MAX Da sorted by mass (about 1.7 million rows, built once at import in a fraction of a
second), so the residual window [lo - r, hi - r) is a contiguous slice found through a milli-Dalton index into the table
(CHO_INDEX: a lookup and a scan of a few rows), and each row of the slice is kept when it passes the limits, the parity
and RDBE together with the outer counts. Against the plain
search tree this skips the carbon loop whose steps almost never land in the window, which is where that tree spent
its time (pipeline/results/formula/README.md). Two passes through one kernel, a count and a fill; compiled by numba when
it is available (cached next to this file), the same Python otherwise (tests and small masses).

  enumerate_window(lo, hi, limits=None) -> (n, 10) int32 counts in rules.ELEMENTS order
  enumerate_window_masses(lo, hi, limits=None) -> (counts, masses): the masses as the kernel summed them
  enumerate_mass(mass, ppm, limits=None)  the window [mass (1 - ppm 1e-6), mass (1 + ppm 1e-6)) (legacy-pipeline/pool/windows.py's arithmetic)
  count_window(lo, hi, limits=None)       the number of formulas, without materialising them
  limits_for(spec)                        per-element maxima from an element-set string ("CHNOPS", "CHNOPSFClBrI") or a
                                          {element: max} dict; an element left out gets 0, one named without a maximum
                                          is unbounded (bounded by the mass alone)

Measured (pipeline/tests/test_formula_stage.py): the formulas equal an independent brute-force search exactly on small windows
and the earlier search-tree kernel (`reference_loops`, kept for the tests) on windows up to 900 Da, and the counts agree
with the committed research counts of legacy-pipeline/research_notes/Candidate molecule pool generation/out/q7_formula_space.csv
(column i_ground_valence_rdbe_ge0: the same rules) at every centre of that table to within what the table's rounding
allows: it records each window's centre to four decimals while the research kernel ran on the unrounded COCONUT median,
and a 50 micro-Dalton shift of a 1.7 mDa half-window moves about 3 % of the formulas at its edges. pipeline/formula/enum.c is
the earlier counter behind the design note; it applies the research report's generous bounds and is not this module's
reference.
"""
from __future__ import annotations

import math
import re

import numpy as np

from pipeline.formula import MASS_RANGE
from pipeline.formula.rules import ELEMENTS, INDEX, MASSES

VERSION = "2"  # 2: the C, H, O lookup table in place of the carbon loop; rows in enumeration order
UNBOUNDED = 1 << 30
TABLE_MAX = float(MASS_RANGE[1]) + 60.0  # the largest window top the table serves: the pool's 1,200 Da plus a margin
_ELEMENT = re.compile(r"[A-Z][a-z]?")

try:
    from numba import njit
    COMPILED = True
except ImportError:  # pragma: no cover
    COMPILED = False

    def njit(*a, **k):  # noqa: D401
        return (lambda f: f) if (a and callable(a[0]) and len(a) == 1 and not k) and False else (lambda f: f)


def limits_for(spec=None) -> np.ndarray:
    """int64[10] maxima in ELEMENTS order: None means every element unbounded; a string names the allowed elements
    ("CHNOPS": the halogens excluded); a dict gives maxima ({"C": 40, "Cl": 2}: only those elements, at those caps;
    a value of None is unbounded)."""
    if spec is None:
        return np.full(len(ELEMENTS), UNBOUNDED, np.int64)
    if isinstance(spec, str):
        names = _ELEMENT.findall(spec)
        if "".join(names) != spec or any(n not in INDEX for n in names):
            raise ValueError(f"element set {spec!r}: a string of element symbols among {ELEMENTS}")
        spec = {n: None for n in names}
    out = np.zeros(len(ELEMENTS), np.int64)
    for e, v in dict(spec).items():
        if e not in INDEX:
            raise ValueError(f"element {e!r}: one of {ELEMENTS}")
        out[INDEX[e]] = UNBOUNDED if v is None else int(v)
    if out[INDEX["C"]] < 1:
        raise ValueError("the limits must allow at least one carbon")
    return out


# ------------------------------------------------------------------------------------------------------ the CHO table

def _cho_table_py(max_mass, mC, mH, mO):
    """Every (C >= 1, H, O) with 12 C + 1.008 H + 15.995 O < max_mass, as (masses, C, H, O) arrays, unsorted."""
    nC_max = int(max_mass / mC)
    cs, hs, os_, ms = [], [], [], []
    for c in range(1, nC_max + 1):
        rc = c * mC
        for o in range(int((max_mass - rc) / mO) + 1):
            ro = rc + o * mO
            for h in range(int((max_mass - ro) / mH) + 1):
                m = ro + h * mH
                if m < max_mass:
                    cs.append(c); hs.append(h); os_.append(o); ms.append(m)
    return np.array(ms, np.float64), np.array(cs, np.int16), np.array(hs, np.int16), np.array(os_, np.int16)


def _build_cho_table(max_mass: float = TABLE_MAX):
    mass, c, h, o = (_cho_table_numba if COMPILED else _cho_table_py)(max_mass, MASSES[INDEX["C"]], MASSES[INDEX["H"]], MASSES[INDEX["O"]])
    order = np.argsort(mass, kind="stable")
    return mass[order], c[order], h[order], o[order]


if COMPILED:
    @njit(cache=True)
    def _cho_table_numba(max_mass, mC, mH, mO):
        nC_max = int(max_mass / mC)
        n = 0
        for c in range(1, nC_max + 1):
            rc = c * mC
            for o in range(int((max_mass - rc) / mO) + 1):
                ro = rc + o * mO
                n += int((max_mass - ro) / mH) + 1
        mass = np.empty(n, np.float64)
        cc = np.empty(n, np.int16)
        hh = np.empty(n, np.int16)
        oo = np.empty(n, np.int16)
        k = 0
        for c in range(1, nC_max + 1):
            rc = c * mC
            for o in range(int((max_mass - rc) / mO) + 1):
                ro = rc + o * mO
                for h in range(int((max_mass - ro) / mH) + 1):
                    mass[k] = ro + h * mH
                    cc[k] = c
                    hh[k] = h
                    oo[k] = o
                    k += 1
        return mass[:k], cc[:k], hh[:k], oo[:k]

CHO_MASS, CHO_C, CHO_H, CHO_O = _build_cho_table()
INDEX_STEP = 1000.0  # the table's coarse index: one entry per milli-Dalton
# CHO_INDEX[k] is the first table position whose mass is at least k / INDEX_STEP, so a slice bound is a lookup and a
# scan of the few rows in that milli-Dalton instead of a binary search over 1.7 million rows
CHO_INDEX = np.searchsorted(CHO_MASS, np.arange(0, int(TABLE_MAX * INDEX_STEP) + 2) / INDEX_STEP, side="left").astype(np.int64)


# ----------------------------------------------------------------------------------------------------------- the kernel

def _bisect_left(a, x):
    lo, hi = 0, len(a)
    while lo < hi:
        mid = (lo + hi) >> 1
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _first_at_least(t_mass, index, step, x):
    """The first table position with mass >= x: the index entry of x's milli-Dalton, then a short scan."""
    if x <= 0.0:
        return 0
    k = int(x * step)
    if k >= len(index):
        return len(t_mass)
    j = index[k]
    while j < len(t_mass) and t_mass[j] < x:
        j += 1
    return j


def _table_loops(lo, hi, m, lim, t_mass, t_c, t_h, t_o, index, step, out, out_mass, fill):
    """The kernel: counts the formulas in [lo, hi) and, with `fill`, writes their counts into `out` and their masses
    into `out_mass`. `m` the masses and `lim` the maxima in ELEMENTS order; the table arrays sorted by mass with their
    milli-Dalton index. Loops over I, Br, Cl, S, P, F, N, then the table slice of the residual window."""
    mN, mP, mS, mF, mCl, mBr, mI = m[2], m[4], m[5], m[6], m[7], m[8], m[9]
    limC, limH, limO = lim[0], lim[1], lim[3]
    n = 0
    for nI in range(min(lim[9], int(hi / mI)) + 1):
        r7 = nI * mI
        for nBr in range(min(lim[8], int((hi - r7) / mBr)) + 1):
            r6 = r7 + nBr * mBr
            for nCl in range(min(lim[7], int((hi - r6) / mCl)) + 1):
                r5 = r6 + nCl * mCl
                for nS in range(min(lim[5], int((hi - r5) / mS)) + 1):
                    r4 = r5 + nS * mS
                    for nP in range(min(lim[4], int((hi - r4) / mP)) + 1):
                        r3 = r4 + nP * mP
                        for nF in range(min(lim[6], int((hi - r3) / mF)) + 1):
                            r2 = r3 + nF * mF
                            X = nF + nCl + nBr + nI
                            for nN in range(min(lim[2], int((hi - r2) / mN)) + 1):
                                r1 = r2 + nN * mN
                                odd = (X + nN + nP) & 1
                                slack = nN + nP - X + 2  # RDBE >= 0 <=> 2 C - H + slack >= 0
                                x0 = lo - r1
                                x1 = hi - r1
                                # the emptiness test on the index alone: no table row in the residual window's bins
                                k0 = int(x0 * step) if x0 > 0.0 else 0
                                k1 = int(x1 * step) + 1
                                if k1 >= len(index):
                                    k1 = len(index) - 1
                                if index[k1] == index[k0]:
                                    continue
                                a = _first_at_least(t_mass, index, step, x0)
                                b = _first_at_least(t_mass, index, step, x1)
                                for j in range(a, b):
                                    nC = t_c[j]
                                    nH = t_h[j]
                                    nO = t_o[j]
                                    if nC > limC or nH > limH or nO > limO:
                                        continue
                                    if (nH + odd) & 1:
                                        continue
                                    if 2 * nC - nH + slack < 0:
                                        continue
                                    if fill:
                                        out[n, 0] = nC; out[n, 1] = nH; out[n, 2] = nN; out[n, 3] = nO; out[n, 4] = nP
                                        out[n, 5] = nS; out[n, 6] = nF; out[n, 7] = nCl; out[n, 8] = nBr; out[n, 9] = nI
                                        out_mass[n] = r1 + t_mass[j]
                                    n += 1
    return n


def reference_loops(lo, hi, m, lim, out, fill):
    """The earlier search-tree kernel (the loops over every element with hydrogen solved from the residual), kept as the
    tests' cross-check of the table kernel; Python only."""
    mC, mH, mN, mO, mP, mS, mF, mCl, mBr, mI = m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9]
    n = 0
    for nI in range(min(lim[9], int(hi / mI)) + 1):
        r9 = nI * mI
        for nBr in range(min(lim[8], int((hi - r9) / mBr)) + 1):
            r8 = r9 + nBr * mBr
            for nCl in range(min(lim[7], int((hi - r8) / mCl)) + 1):
                r7 = r8 + nCl * mCl
                for nS in range(min(lim[5], int((hi - r7) / mS)) + 1):
                    r6 = r7 + nS * mS
                    for nP in range(min(lim[4], int((hi - r6) / mP)) + 1):
                        r5 = r6 + nP * mP
                        for nF in range(min(lim[6], int((hi - r5) / mF)) + 1):
                            r4 = r5 + nF * mF
                            X = nF + nCl + nBr + nI
                            for nO in range(min(lim[3], int((hi - r4) / mO)) + 1):
                                r3 = r4 + nO * mO
                                for nN in range(min(lim[2], int((hi - r3) / mN)) + 1):
                                    r2 = r3 + nN * mN
                                    for nC in range(1, min(lim[0], int((hi - r2) / mC)) + 1):
                                        r1 = r2 + nC * mC
                                        h0 = int(math.ceil((lo - r1) / mH - 1e-9))
                                        if h0 < 0:
                                            h0 = 0
                                        h1 = int(math.floor((hi - r1) / mH + 1e-9))
                                        if h1 > lim[1]:
                                            h1 = lim[1]
                                        for nH in range(h0, h1 + 1):
                                            mass = r1 + nH * mH
                                            if mass < lo or mass >= hi:
                                                continue
                                            if (nH + X + nN + nP) % 2 != 0:
                                                continue
                                            if 2 * nC - nH - X + nN + nP + 2 < 0:
                                                continue
                                            if fill:
                                                out[n, 0] = nC; out[n, 1] = nH; out[n, 2] = nN; out[n, 3] = nO; out[n, 4] = nP
                                                out[n, 5] = nS; out[n, 6] = nF; out[n, 7] = nCl; out[n, 8] = nBr; out[n, 9] = nI
                                            n += 1
    return n


if COMPILED:
    _bisect_left = njit(cache=True)(_bisect_left)
    _first_at_least = njit(cache=True)(_first_at_least)
    _kernel = njit(cache=True)(_table_loops)
    _reference_kernel = njit(cache=True)(reference_loops)
else:  # pragma: no cover
    _kernel = _table_loops
    _reference_kernel = reference_loops

_DUMMY = np.zeros((1, len(ELEMENTS)), np.int32)
_DUMMY_MASS = np.zeros(1, np.float64)


def _check(lo: float, hi: float) -> tuple[float, float]:
    lo, hi = float(lo), float(hi)
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo <= 0 or hi <= lo:
        raise ValueError(f"window [{lo}, {hi}): 0 < lo < hi")
    if hi > TABLE_MAX:
        raise ValueError(f"window top {hi} beyond the table's {TABLE_MAX} Da (pool.MASS_RANGE plus a margin)")
    return lo, hi


def _lim(limits) -> np.ndarray:
    return limits if isinstance(limits, np.ndarray) else limits_for(limits)


def count_window(lo: float, hi: float, limits=None) -> int:
    lo, hi = _check(lo, hi)
    return int(_kernel(lo, hi, MASSES, _lim(limits), CHO_MASS, CHO_C, CHO_H, CHO_O, CHO_INDEX, INDEX_STEP, _DUMMY, _DUMMY_MASS, False))


def enumerate_window_masses(lo: float, hi: float, limits=None) -> tuple[np.ndarray, np.ndarray]:
    """((n, 10) int32 counts, (n,) float64 masses) of every formula in [lo, hi) under the rules and `limits`, in
    enumeration order."""
    lo, hi = _check(lo, hi)
    lim = _lim(limits)
    n = int(_kernel(lo, hi, MASSES, lim, CHO_MASS, CHO_C, CHO_H, CHO_O, CHO_INDEX, INDEX_STEP, _DUMMY, _DUMMY_MASS, False))
    out = np.zeros((n, len(ELEMENTS)), np.int32)
    mass = np.zeros(n, np.float64)
    if n:
        filled = int(_kernel(lo, hi, MASSES, lim, CHO_MASS, CHO_C, CHO_H, CHO_O, CHO_INDEX, INDEX_STEP, out, mass, True))
        if filled != n:  # cannot happen: the two passes run the same loops
            raise RuntimeError(f"the fill pass wrote {filled} formulas, the count pass found {n}")
    return out, mass


def enumerate_window(lo: float, hi: float, limits=None) -> np.ndarray:
    """(n, 10) int32 counts of every formula in [lo, hi) under the rules and `limits` (limits_for), in enumeration order."""
    return enumerate_window_masses(lo, hi, limits)[0]


def reference_window(lo: float, hi: float, limits=None) -> np.ndarray:
    """The search-tree kernel's formulas (tests only)."""
    lo, hi = _check(lo, hi)
    lim = _lim(limits)
    n = int(_reference_kernel(lo, hi, MASSES, lim, _DUMMY, False))
    out = np.zeros((n, len(ELEMENTS)), np.int32)
    if n:
        _reference_kernel(lo, hi, MASSES, lim, out, True)
    return out


def window_of(mass: float, ppm: float) -> tuple[float, float]:
    """[mass (1 - ppm 1e-6), mass (1 + ppm 1e-6)): pool.windows's window arithmetic."""
    mass, ppm = float(mass), float(ppm)
    if not (math.isfinite(mass) and mass > 0 and math.isfinite(ppm) and ppm > 0):
        raise ValueError(f"mass {mass}, ppm {ppm}: positive and finite")
    return mass * (1 - ppm * 1e-6), mass * (1 + ppm * 1e-6)


def enumerate_mass(mass: float, ppm: float, limits=None) -> np.ndarray:
    lo, hi = window_of(mass, ppm)
    return enumerate_window(lo, hi, limits)
