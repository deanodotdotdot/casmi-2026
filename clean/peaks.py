"""Peak-list cleaning, applied identically to every reference spectrum and to the competition's test spectra.

Order: sort by m/z; drop non-finite and non-positive points; drop peaks above precursor + 2 Da (the organisers'
rule on the test); merge runs of points closer than 20 ppm into their local maxima (a no-op on centroided data,
centroiding on profile traces); drop peaks below 0.1 % of the base peak; keep at most 300 peaks by intensity;
divide by the base peak so the maximum is exactly 1.0. The discarded share of the raw total intensity and the raw
point count are returned as the quality record. Parameters and the measurements behind them:
results/clean/README.md. Depends on numpy only.
"""
from __future__ import annotations

import hashlib

import numpy as np

PARAMS = {"above_precursor_da": 2.0, "merge_ppm": 20.0, "floor": 0.001, "cap": 300}


def merge_close(mz: np.ndarray, it: np.ndarray, ppm: float) -> tuple[np.ndarray, np.ndarray]:
    """Merge runs of consecutive points closer than `ppm` into their local maxima (intensity-weighted m/z, summed
    intensity); a run is split at a local minimum below half of the maximum seen so far, so two resolved peaks that
    happen to be close stay separate. Input must be sorted by m/z."""
    n = len(mz)
    if n < 2:
        return mz, it
    close = np.diff(mz) <= mz[:-1] * ppm * 1e-6
    if not close.any():
        return mz, it
    out_mz, out_it = [], []
    i = 0
    while i < n:
        j = i
        while j < n - 1 and close[j]:
            j += 1
        if j == i:
            out_mz.append(mz[i]); out_it.append(it[i])
        else:
            seg_mz, seg_it = mz[i:j + 1], it[i:j + 1]
            k0, peak = 0, seg_it[0]
            for k in range(1, len(seg_it) - 1):
                peak = max(peak, seg_it[k - 1])
                if seg_it[k] < seg_it[k - 1] and seg_it[k] <= seg_it[k + 1] and seg_it[k] < 0.5 * peak:
                    sm, si = seg_mz[k0:k], seg_it[k0:k]
                    out_mz.append(float((sm * si).sum() / si.sum())); out_it.append(float(si.sum()))
                    k0, peak = k, seg_it[k]
            sm, si = seg_mz[k0:], seg_it[k0:]
            out_mz.append(float((sm * si).sum() / si.sum())); out_it.append(float(si.sum()))
        i = j + 1
    return np.asarray(out_mz, float), np.asarray(out_it, float)


def clean_peaks(mz, intensity, precursor_mz: float | None = None, params: dict = PARAMS):
    """(mz ascending, intensities with max exactly 1.0, raw point count, discarded intensity share), or None when
    nothing survives."""
    mz = np.asarray(mz, dtype=float)
    it = np.asarray(intensity, dtype=float)
    n_raw = int(len(mz))
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz > 0)
    mz, it = mz[ok], it[ok]
    if len(mz) == 0:
        return None
    total = float(it.sum())
    order = np.argsort(mz, kind="stable")
    mz, it = mz[order], it[order]
    if precursor_mz is not None and np.isfinite(precursor_mz):
        keep = mz <= precursor_mz + params["above_precursor_da"]
        mz, it = mz[keep], it[keep]
    if params["merge_ppm"]:
        mz, it = merge_close(mz, it, params["merge_ppm"])
    if len(mz) == 0:
        return None
    keep = it >= params["floor"] * it.max()
    mz, it = mz[keep], it[keep]
    if params["cap"] and len(mz) > params["cap"]:
        top = np.sort(np.argsort(-it, kind="stable")[: params["cap"]])
        mz, it = mz[top], it[top]
    discarded = 1.0 - float(it.sum()) / total if total > 0 else 0.0
    return mz, it / it.max(), n_raw, max(0.0, min(1.0, discarded))


def fingerprint(mz: np.ndarray, it: np.ndarray, top: int = 20) -> str:
    """Hash of the strongest `top` peaks (m/z to 0.01 Da, intensity to 0.01), the peak part of the observation key."""
    idx = np.sort(np.argsort(-it, kind="stable")[:top])
    text = ";".join(f"{m:.2f}:{i:.2f}" for m, i in zip(mz[idx], it[idx]))
    return hashlib.sha1(text.encode()).hexdigest()[:16]
