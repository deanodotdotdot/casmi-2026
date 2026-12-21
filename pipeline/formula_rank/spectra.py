"""A molecule's usable spectra, as the formula scorer reads them.

The conventions are frag2's, the legacy fragment scorer's (legacy-pipeline/predict/scorers/frag2.py, `spectrum_of`), as
the legacy formula scorer wraps them (legacy-pipeline/predict/formula.py: `spectrum`, `spectra_of_specs`, `Targets`),
copied so that this package imports nothing from the legacy pipeline; pipeline/tests/test_formula_rank.py checks that
the two give the same spectra and targets.

  a usable spectrum  a singly charged ion of one molecule; its peaks at least FLOOR of the base peak and at most the
                     precursor minus BELOW_PRECURSOR, the MAX_PEAKS strongest of them, weights sqrt(intensity) normalised
                     to 1; its charge carriers (a proton for positive, minus one for negative, Na+ or K+ kept on the
                     fragment for [M+Na]+ and [M+K]+). A row is already cleaned and is never cleaned again here.
  tolerance          a peak is matched within max(TOL_DA, TOL_PPM m/z): 5 mDa or 10 ppm.
  PI                 the chance that a peak is explained by the true formula (frag2's 0.6).
"""
from __future__ import annotations

import numpy as np

from clean.adducts import ADDUCTS, K, NA, PROTON

TOL_DA, TOL_PPM = 0.005, 10.0
FLOOR, MAX_PEAKS, BELOW_PRECURSOR = 0.01, 40, 1.5
PI = 0.6


def spectrum(mz, it, precursor_mz, adduct):
    """One usable spectrum of a cleaned row: (m/z ascending, weights summing to 1, carriers, lowest peak, top of the
    fragment region), or None."""
    a = ADDUCTS.get(adduct) if isinstance(adduct, str) else None
    if a is None or abs(a[0]) != 1 or a[1] != 1 or precursor_mz is None or not np.isfinite(precursor_mz):
        return None
    mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    mz, it = mz[ok], it[ok]
    if len(mz) == 0:
        return None
    o = np.argsort(mz, kind="stable")  # a cleaned row is sorted already
    mz, it = mz[o], it[o]
    lo = float(mz.min())
    hi = float(precursor_mz) - BELOW_PRECURSOR
    keep = (it >= FLOOR * it.max()) & (mz <= hi)
    mz, it = mz[keep], it[keep]
    if len(mz) == 0:
        return None
    if len(mz) > MAX_PEAKS:
        top = np.sort(np.argsort(-it, kind="stable")[:MAX_PEAKS])
        mz, it = mz[top], it[top]
    s = np.sqrt(it)
    carriers = [PROTON] if a[0] > 0 else [-PROTON]
    if adduct == "[M+Na]+":
        carriers.append(NA)
    elif adduct == "[M+K]+":
        carriers.append(K)
    return mz, s / s.sum(), tuple(carriers), lo, hi


def spectra_of_specs(specs) -> list:
    """The usable spectra of a molecule's (mz, it, precursor_mz, adduct) tuples, in order."""
    out = []
    for mz, it, p, a in specs:
        s = spectrum(mz if mz is not None else [], it if it is not None else [], p, a)
        if s is not None:
            out.append(s)
    return out


def tolerance(mz):
    return np.maximum(TOL_DA, TOL_PPM * 1e-6 * np.asarray(mz, np.float64))


class Targets:
    """A molecule's usable spectra flattened for one pass per formula: every (spectrum, carrier, peak) as a target m/z
    minus the carrier with its tolerance, grouped by (spectrum, carrier) with each group's fragment region (from the
    spectrum's lowest peak to the top of its fragment region, minus the carrier) and each spectrum's chance terms."""

    def __init__(self, spectra: list):
        self.n_spectra = len(spectra)
        t, tol, grp, spec, peak, r0, r1, w, widths = [], [], [], [], [], [], [], [], []
        g = 0
        offset = 0
        for i, (mz, wt, carriers, lo, hi) in enumerate(spectra):
            tl = tolerance(mz)
            for c in carriers:
                t.append(mz - c)
                tol.append(tl)
                grp.append(np.full(len(mz), g, np.int64))
                peak.append(offset + np.arange(len(mz)))
                r0.append(lo - c - 1e-9)
                r1.append(hi - c)
                spec.append(i)
                g += 1
            w.append(wt)
            widths.append((float(tolerance(0.5 * (lo + hi))), max(hi - lo, 1.0)))
            offset += len(mz)
        self.t = np.concatenate(t) if t else np.zeros(0)
        self.tol = np.concatenate(tol) if tol else np.zeros(0)
        self.group = np.concatenate(grp) if grp else np.zeros(0, np.int64)
        self.peak = np.concatenate(peak) if peak else np.zeros(0, np.int64)
        self.r0, self.r1 = np.asarray(r0, np.float64), np.asarray(r1, np.float64)
        self.group_spectrum = np.asarray(spec, np.int64)
        self.w = np.concatenate(w) if w else np.zeros(0)
        self.peak_spectrum = np.repeat(np.arange(len(spectra)), [len(x[0]) for x in spectra]) if spectra else np.zeros(0, np.int64)
        self.tol_mid = np.array([x[0] for x in widths]) if widths else np.zeros(0)
        self.width = np.array([x[1] for x in widths]) if widths else np.zeros(0)
        self.n_groups = g
