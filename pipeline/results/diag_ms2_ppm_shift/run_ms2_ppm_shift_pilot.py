"""Astra CPU-Only Pilot: MS2-to-MS2 Coherent Signed Fragment-Mass ppm Offset Calibration
in Measured Library Matching (`exp-w14-diag-ms2-ppm-shift`).

Strict rules:
- CPU only (0 CU), dev folds 0-4 ONLY (0 CASMI reads, 0 sealed_1_3 reads, 0 external_check rows).
- 0 production code edits; self-contained under pipeline/results/diag_ms2_ppm_shift/.
- Ground-truth is_answer / IK14 labels used ONLY for evaluation/stratification, NEVER for
  peak selection, shift estimation, or pair filtering.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge
from pipeline.isomer_rank import library_match as LM
from pipeline.isomer_rank import stage as rank_stage
from pipeline.isomer_rank.cosine import (
    BELOW_PRECURSOR,
    LN4,
    SLACK,
    TOL_DA,
    _effective_precursors,
    _entropy_weights,
    _prefix_below,
    njit,
    prange,
)
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import DEV04_CUBE, INPUTS

OUT_DIR = Path(__file__).resolve().parent

TOL_FLOOR_DA = 0.002

# Shipped wave_d_s4_t1a_v2_t1c library matching settings (identical to T18)
SHIPPED_CFG = {
    "metric": "entropy",
    "cross_adduct": True,
    "min_matched_peaks": 4,
    "e180_high_gate_min_matched": 4,
    "lib_cutoff": 0.75,
    "light_lib_cutoff": 0.80,
    "e180_high_gate_cutoff": 0.90,
    "polarity_blend": 0.75,
    "min_linear_cosine": 0.50,
    "lib_floor": 0.55,
}

# Prespecified Stage 1B parameters (fixed before looking at labels)
PRESPECIFIED_1B = {
    "discovery_window_da": TOL_DA,  # 0.01 Da (shipped library matcher discovery window)
    "secondary_discovery_ppm": 50.0,  # sensitivity check for high-m/z peaks
    "unambiguous_rule": "strict_1to1_degree1_both_sides_within_window_below_precursor_pos_intensity",
    "k_min": 4,  # >= 2 peaks in A and >= 2 peaks in B
    "primary_split": "sorted_mz_r_alternating_even_odd",
    "secondary_split": "sorted_mz_r_low_half_vs_high_half",
    "estimator": "median_signed_ppm_residual",
    "n_shuffles": 1000,
    "n_boot": 2000,
    "seed": 20261206,
}


# ---------------------------------------------------------------------------
# Numba kernels for relative-ppm matching (reproducing T18 bit-exact)
# ---------------------------------------------------------------------------

@njit(cache=True)
def _tol_at(mz_a: float, mz_b: float, tol_ppm: float, tol_floor_da: float) -> float:
    m = mz_a if mz_a >= mz_b else mz_b
    t = tol_ppm * 1e-6 * m
    return t if t >= tol_floor_da else tol_floor_da


@njit(cache=True)
def _entropy_similarity_ppm(am, ai, ap, bm, bi, bp, tol_ppm, tol_floor_da, below_precursor, shift_ppm):
    """Weighted spectral entropy similarity with max(tol_ppm, tol_floor_da) and optional query shift:
    calibrated query mz_q_cal = mz_q / (1.0 + shift_ppm * 1e-6).
    """
    na = _prefix_below(am, ap, below_precursor)
    nb = _prefix_below(bm, bp, below_precursor)
    if na == 0 or nb == 0:
        return 0.0
    am = am[:na]
    bm = bm[:nb]
    scale = 1.0 / (1.0 + shift_ppm * 1e-6)
    max_tol = _tol_at(am[na - 1] * scale, bm[nb - 1], tol_ppm, tol_floor_da)
    n = 0
    j0 = 0
    for i in range(na):
        qa = am[i] * scale
        while j0 < nb and bm[j0] < qa - max_tol - SLACK:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= qa + max_tol + SLACK:
            if abs(qa - bm[j]) <= _tol_at(qa, bm[j], tol_ppm, tol_floor_da):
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
        qa = am[i] * scale
        while j0 < nb and bm[j0] < qa - max_tol - SLACK:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= qa + max_tol + SLACK:
            if abs(qa - bm[j]) <= _tol_at(qa, bm[j], tol_ppm, tol_floor_da):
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


@njit(cache=True)
def _matched_peaks_ppm(am, ai, ap, bm, bi, bp, tol_ppm, tol_floor_da, below_precursor, shift_ppm):
    na = _prefix_below(am, ap, below_precursor)
    nb = _prefix_below(bm, bp, below_precursor)
    if na == 0 or nb == 0:
        return 0
    am = am[:na]
    bm = bm[:nb]
    scale = 1.0 / (1.0 + shift_ppm * 1e-6)
    max_tol = _tol_at(am[na - 1] * scale, bm[nb - 1], tol_ppm, tol_floor_da)
    n = 0
    j0 = 0
    for i in range(na):
        qa = am[i] * scale
        while j0 < nb and bm[j0] < qa - max_tol - SLACK:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= qa + max_tol + SLACK:
            if abs(qa - bm[j]) <= _tol_at(qa, bm[j], tol_ppm, tol_floor_da) and np.isfinite(ai[i]) and ai[i] > 0.0 and np.isfinite(bi[j]) and bi[j] > 0.0:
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
        qa = am[i] * scale
        while j0 < nb and bm[j0] < qa - max_tol - SLACK:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= qa + max_tol + SLACK:
            if abs(qa - bm[j]) <= _tol_at(qa, bm[j], tol_ppm, tol_floor_da) and np.isfinite(ai[i]) and ai[i] > 0.0 and np.isfinite(bi[j]) and bi[j] > 0.0:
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


@njit(cache=True)
def _linear_fragment_cosine_ppm(am, ai, ap, bm, bi, bp, tol_ppm, tol_floor_da, below_precursor, shift_ppm):
    na = _prefix_below(am, ap, below_precursor)
    nb = _prefix_below(bm, bp, below_precursor)
    if na == 0 or nb == 0:
        return 0.0
    am = am[:na]
    bm = bm[:nb]
    a_sq = 0.0
    for i in range(na):
        v = ai[i]
        if np.isfinite(v) and v > 0.0:
            a_sq += v * v
    b_sq = 0.0
    for j in range(nb):
        v = bi[j]
        if np.isfinite(v) and v > 0.0:
            b_sq += v * v
    denom = np.sqrt(a_sq) * np.sqrt(b_sq)
    if not np.isfinite(denom) or denom <= 0.0:
        return 0.0
    scale = 1.0 / (1.0 + shift_ppm * 1e-6)
    max_tol = _tol_at(am[na - 1] * scale, bm[nb - 1], tol_ppm, tol_floor_da)
    n = 0
    j0 = 0
    for i in range(na):
        qa = am[i] * scale
        while j0 < nb and bm[j0] < qa - max_tol - SLACK:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= qa + max_tol + SLACK:
            if abs(qa - bm[j]) <= _tol_at(qa, bm[j], tol_ppm, tol_floor_da) and np.isfinite(ai[i]) and ai[i] > 0.0 and np.isfinite(bi[j]) and bi[j] > 0.0:
                n += 1
            j += 1
    if n == 0:
        return 0.0
    pi = np.empty(n, np.int64)
    pj = np.empty(n, np.int64)
    w = np.empty(n, np.float64)
    k = 0
    j0 = 0
    for i in range(na):
        qa = am[i] * scale
        while j0 < nb and bm[j0] < qa - max_tol - SLACK:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= qa + max_tol + SLACK:
            if abs(qa - bm[j]) <= _tol_at(qa, bm[j], tol_ppm, tol_floor_da) and np.isfinite(ai[i]) and ai[i] > 0.0 and np.isfinite(bi[j]) and bi[j] > 0.0:
                pi[k] = i
                pj[k] = j
                w[k] = ai[i] * bi[j]
                k += 1
            j += 1
    order = np.argsort(-w, kind="mergesort")
    used_a = np.zeros(na, np.bool_)
    used_b = np.zeros(nb, np.bool_)
    dot = 0.0
    for t in range(n):
        p = order[t]
        if used_a[pi[p]] or used_b[pj[p]]:
            continue
        used_a[pi[p]] = True
        used_b[pj[p]] = True
        dot += w[p]
    val = dot / denom
    if val < 0.0:
        return 0.0
    if val > 1.0:
        return 1.0
    return val


@njit(parallel=True, cache=True)
def _pair_metrics_ppm(q, r, qmz, qit, qoff, qprec, rmz, rit, roff, rprec, tol_ppm, tol_floor_da, below_precursor, min_precursor, shifts_ppm):
    n = q.shape[0]
    ent = np.empty(n, np.float64)
    mp = np.empty(n, np.int32)
    lcos = np.empty(n, np.float64)
    for p in prange(n):
        a, b = q[p], r[p]
        ap, bp = _effective_precursors(qprec[a], rprec[b], min_precursor)
        sh = shifts_ppm[p]
        am = qmz[qoff[a]:qoff[a + 1]]
        ai = qit[qoff[a]:qoff[a + 1]]
        bm = rmz[roff[b]:roff[b + 1]]
        bi = rit[roff[b]:roff[b + 1]]
        ent[p] = _entropy_similarity_ppm(am, ai, ap, bm, bi, bp, tol_ppm, tol_floor_da, below_precursor, sh)
        mp[p] = _matched_peaks_ppm(am, ai, ap, bm, bi, bp, tol_ppm, tol_floor_da, below_precursor, sh)
        lcos[p] = _linear_fragment_cosine_ppm(am, ai, ap, bm, bi, bp, tol_ppm, tol_floor_da, below_precursor, sh)
    return ent, mp, lcos


# ---------------------------------------------------------------------------
# Numba kernel for Stage 1B unambiguous 1-to-1 peak residuals
# ---------------------------------------------------------------------------

@njit(cache=True)
def _unambiguous_residuals_one(am, ai, ap, bm, bi, bp, tol_da, tol_ppm_win, below_precursor):
    """Find strict 1-to-1 unambiguous peak matches (degree 1 on both query and ref)
    within discovery window (`tol_da` if `tol_ppm_win <= 0` else `max(tol_ppm_win*1e-6*max(a,b), 0.002)`).
    Returns sorted-by-mz_r arrays of (mz_q, mz_r, r_ppm).
    """
    na = _prefix_below(am, ap, below_precursor)
    nb = _prefix_below(bm, bp, below_precursor)
    if na == 0 or nb == 0:
        return np.empty(0, np.float64), np.empty(0, np.float64), np.empty(0, np.float64)
    am = am[:na]
    ai = ai[:na]
    bm = bm[:nb]
    bi = bi[:nb]
    deg_a = np.zeros(na, np.int32)
    deg_b = np.zeros(nb, np.int32)
    match_b_for_a = np.full(na, -1, np.int64)

    use_ppm = tol_ppm_win > 0.0
    max_tol = tol_da
    if use_ppm:
        m_hi = am[na - 1] if am[na - 1] >= bm[nb - 1] else bm[nb - 1]
        t_hi = tol_ppm_win * 1e-6 * m_hi
        max_tol = t_hi if t_hi >= TOL_FLOOR_DA else TOL_FLOOR_DA

    j0 = 0
    for i in range(na):
        if not (np.isfinite(ai[i]) and ai[i] > 0.0):
            continue
        while j0 < nb and bm[j0] < am[i] - max_tol - SLACK:
            j0 += 1
        j = j0
        while j < nb and bm[j] <= am[i] + max_tol + SLACK:
            if np.isfinite(bi[j]) and bi[j] > 0.0:
                if use_ppm:
                    w = _tol_at(am[i], bm[j], tol_ppm_win, TOL_FLOOR_DA)
                else:
                    w = tol_da
                if abs(am[i] - bm[j]) <= w:
                    deg_a[i] += 1
                    deg_b[j] += 1
                    match_b_for_a[i] = j
            j += 1

    cnt = 0
    for i in range(na):
        if deg_a[i] == 1:
            j = match_b_for_a[i]
            if j >= 0 and deg_b[j] == 1:
                cnt += 1

    out_q = np.empty(cnt, np.float64)
    out_r = np.empty(cnt, np.float64)
    out_ppm = np.empty(cnt, np.float64)
    k = 0
    for i in range(na):
        if deg_a[i] == 1:
            j = match_b_for_a[i]
            if j >= 0 and deg_b[j] == 1:
                out_q[k] = am[i]
                out_r[k] = bm[j]
                out_ppm[k] = 1e6 * (am[i] - bm[j]) / bm[j]
                k += 1

    # Ensure strictly sorted by mz_r (already monotonic since 1-to-1 on sorted arrays, but sort to be certain)
    if cnt > 1:
        order = np.argsort(out_r, kind="mergesort")
        out_q = out_q[order]
        out_r = out_r[order]
        out_ppm = out_ppm[order]
    return out_q, out_r, out_ppm


@njit(cache=True)
def _median_1d(arr):
    n = arr.shape[0]
    if n == 0:
        return np.nan
    s = np.sort(arr)
    mid = n // 2
    if n % 2 == 1:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


@njit(parallel=True, cache=True)
def _extract_pair_cv_stats(q, r, is_cross, qmz, qit, qoff, qprec, rmz, rit, roff, rprec, tol_da, tol_ppm_win, below_precursor, k_min):
    """For each pair p, compute unambiguous matches and exact A/B cross-validation stats
    for BOTH alternating (even/odd) and low/high-m/z disjoint splits.
    Also returns flat residual arrays via a second pass or directly for shuffled control.
    """
    n = q.shape[0]
    k_cnt = np.empty(n, np.int32)
    delta_all = np.full(n, np.nan, np.float64)

    # Alternating split (A=even, B=odd)
    alt_dA = np.full(n, np.nan, np.float64)
    alt_dB = np.full(n, np.nan, np.float64)
    alt_mae_B_sh = np.full(n, np.nan, np.float64)
    alt_mae_B_0 = np.full(n, np.nan, np.float64)
    alt_med_B_sh = np.full(n, np.nan, np.float64)
    alt_med_B_0 = np.full(n, np.nan, np.float64)
    alt_w10_B_sh = np.full(n, np.nan, np.float64)
    alt_w10_B_0 = np.full(n, np.nan, np.float64)
    alt_w15_B_sh = np.full(n, np.nan, np.float64)
    alt_w15_B_0 = np.full(n, np.nan, np.float64)
    alt_mae_A_sh = np.full(n, np.nan, np.float64)
    alt_mae_A_0 = np.full(n, np.nan, np.float64)
    alt_w10_A_sh = np.full(n, np.nan, np.float64)
    alt_w10_A_0 = np.full(n, np.nan, np.float64)

    # Low/High m/z half split (A=low half, B=high half)
    hlf_dA = np.full(n, np.nan, np.float64)
    hlf_dB = np.full(n, np.nan, np.float64)
    hlf_mae_B_sh = np.full(n, np.nan, np.float64)
    hlf_mae_B_0 = np.full(n, np.nan, np.float64)
    hlf_med_B_sh = np.full(n, np.nan, np.float64)
    hlf_med_B_0 = np.full(n, np.nan, np.float64)
    hlf_w10_B_sh = np.full(n, np.nan, np.float64)
    hlf_w10_B_0 = np.full(n, np.nan, np.float64)
    hlf_w15_B_sh = np.full(n, np.nan, np.float64)
    hlf_w15_B_0 = np.full(n, np.nan, np.float64)
    hlf_mae_A_sh = np.full(n, np.nan, np.float64)
    hlf_mae_A_0 = np.full(n, np.nan, np.float64)
    hlf_w10_A_sh = np.full(n, np.nan, np.float64)
    hlf_w10_A_0 = np.full(n, np.nan, np.float64)

    for p in prange(n):
        a, b = q[p], r[p]
        ap, bp = _effective_precursors(qprec[a], rprec[b], is_cross[p])
        _, _, res = _unambiguous_residuals_one(
            qmz[qoff[a]:qoff[a + 1]], qit[qoff[a]:qoff[a + 1]], ap,
            rmz[roff[b]:roff[b + 1]], rit[roff[b]:roff[b + 1]], bp,
            tol_da, tol_ppm_win, below_precursor,
        )
        k = res.shape[0]
        k_cnt[p] = k
        if k > 0:
            delta_all[p] = _median_1d(res)
        if k < k_min:
            continue

        # 1) Alternating split
        rA = res[0::2]
        rB = res[1::2]
        dA = _median_1d(rA)
        dB = _median_1d(rB)
        alt_dA[p] = dA
        alt_dB[p] = dB

        eB_sh = np.abs(rB - dA)
        eB_0 = np.abs(rB)
        alt_mae_B_sh[p] = np.mean(eB_sh)
        alt_mae_B_0[p] = np.mean(eB_0)
        alt_med_B_sh[p] = _median_1d(eB_sh)
        alt_med_B_0[p] = _median_1d(eB_0)
        alt_w10_B_sh[p] = np.mean(eB_sh <= 10.0)
        alt_w10_B_0[p] = np.mean(eB_0 <= 10.0)
        alt_w15_B_sh[p] = np.mean(eB_sh <= 15.0)
        alt_w15_B_0[p] = np.mean(eB_0 <= 15.0)

        eA_sh = np.abs(rA - dB)
        eA_0 = np.abs(rA)
        alt_mae_A_sh[p] = np.mean(eA_sh)
        alt_mae_A_0[p] = np.mean(eA_0)
        alt_w10_A_sh[p] = np.mean(eA_sh <= 10.0)
        alt_w10_A_0[p] = np.mean(eA_0 <= 10.0)

        # 2) Low/High m/z half split
        mid = k // 2
        hA = res[:mid]
        hB = res[mid:]
        hdA = _median_1d(hA)
        hdB = _median_1d(hB)
        hlf_dA[p] = hdA
        hlf_dB[p] = hdB

        heB_sh = np.abs(hB - hdA)
        heB_0 = np.abs(hB)
        hlf_mae_B_sh[p] = np.mean(heB_sh)
        hlf_mae_B_0[p] = np.mean(heB_0)
        hlf_med_B_sh[p] = _median_1d(heB_sh)
        hlf_med_B_0[p] = _median_1d(heB_0)
        hlf_w10_B_sh[p] = np.mean(heB_sh <= 10.0)
        hlf_w10_B_0[p] = np.mean(heB_0 <= 10.0)
        hlf_w15_B_sh[p] = np.mean(heB_sh <= 15.0)
        hlf_w15_B_0[p] = np.mean(heB_0 <= 15.0)

        heA_sh = np.abs(hA - hdB)
        heA_0 = np.abs(hA)
        hlf_mae_A_sh[p] = np.mean(heA_sh)
        hlf_mae_A_0[p] = np.mean(heA_0)
        hlf_w10_A_sh[p] = np.mean(heA_sh <= 10.0)
        hlf_w10_A_0[p] = np.mean(heA_0 <= 10.0)

    return (
        k_cnt, delta_all,
        alt_dA, alt_dB, alt_mae_B_sh, alt_mae_B_0, alt_med_B_sh, alt_med_B_0,
        alt_w10_B_sh, alt_w10_B_0, alt_w15_B_sh, alt_w15_B_0,
        alt_mae_A_sh, alt_mae_A_0, alt_w10_A_sh, alt_w10_A_0,
        hlf_dA, hlf_dB, hlf_mae_B_sh, hlf_mae_B_0, hlf_med_B_sh, hlf_med_B_0,
        hlf_w10_B_sh, hlf_w10_B_0, hlf_w15_B_sh, hlf_w15_B_0,
        hlf_mae_A_sh, hlf_mae_A_0, hlf_w10_A_sh, hlf_w10_A_0,
    )


# ---------------------------------------------------------------------------
# Pair enumeration matching shipped LM.library_matches exactly
# ---------------------------------------------------------------------------

def expand_library_pairs(
    ref: Reference,
    mol: np.ndarray,
    key_index: np.ndarray,
    spectra: dict,
    hidden: np.ndarray | None,
    *,
    cross_adduct: bool = True,
) -> dict[str, np.ndarray]:
    """Return exact (cand_idx, qspec_idx, rspec_idx, is_cross) pair arrays evaluated by LM.library_matches."""
    n = len(mol)
    cand = np.flatnonzero(key_index >= 0)
    smol = spectra["mol"]
    n_qspec = len(smol)
    order = np.argsort(smol, kind="stable")
    n_mol = int(max(mol.max() if n else -1, smol.max() if n_qspec else -1)) + 1
    per = np.bincount(smol, minlength=n_mol)
    first = np.r_[0, np.cumsum(per)][:-1]
    acode = np.array([ref.adduct_code.get(a, -1) for a in spectra["adduct"]], np.int64)
    k = per[mol[cand]]
    base_cand = np.repeat(cand, k)
    base_spec = order[np.repeat(first[mol[cand]], k) + (np.arange(int(k.sum())) - np.repeat(np.cumsum(k) - k, k))]

    def _expand(ic, ispec, ref_acodes):
        start, stop = ref.groups(key_index[ic], ref_acodes)
        has = stop > start
        ic, ispec, start, stop = ic[has], ispec[has], start[has], stop[has]
        m = stop - start
        if len(m) == 0:
            return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64)
        pi = np.repeat(np.arange(len(ic)), m)
        pr = np.repeat(start, m) + (np.arange(int(m.sum())) - np.repeat(np.cumsum(m) - m, m))
        pc_arr, ps_arr = ic[pi], ispec[pi]
        if hidden is not None and len(pr):
            shown = ~np.isin(mol[pc_arr] * ref.n + pr, hidden)
            pc_arr, ps_arr, pr = pc_arr[shown], ps_arr[shown], pr[shown]
        return pc_arr, ps_arr, pr

    ec, es, er = _expand(base_cand, base_spec, acode[base_spec])
    if cross_adduct and len(base_spec):
        compat = np.array([ref.adduct_code.get(LM.COMPATIBLE_ADDUCTS.get(a, ""), -1) for a in spectra["adduct"]], np.int64)
        cc, cs, cr = _expand(base_cand, base_spec, compat[base_spec])
    else:
        cc, cs, cr = np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64)

    all_c = np.concatenate([ec, cc]) if len(cr) else ec
    all_s = np.concatenate([es, cs]) if len(cr) else es
    all_r = np.concatenate([er, cr]) if len(cr) else er
    is_cross = np.concatenate([np.zeros(len(er), dtype=np.bool_), np.ones(len(cr), dtype=np.bool_)]) if len(cr) else np.zeros(len(er), dtype=np.bool_)
    return {"cand": all_c, "q": all_s, "r": all_r, "is_cross": is_cross}


def score_pairs_to_candidate_lib(
    n_cands: int,
    pairs: dict[str, np.ndarray],
    pair_sim: np.ndarray,
    spectra: dict,
    *,
    polarity_blend: float = 0.75,
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce per-pair similarities to per-candidate `lib` score (matching LM.library_matches)
    and also return `best_pair_idx` per candidate (-1 if none).
    """
    lib = np.full(n_cands, np.nan, dtype=np.float64)
    best_pair = np.full(n_cands, -1, dtype=np.int64)
    all_c = pairs["cand"]
    all_s = pairs["q"]
    if len(pair_sim) == 0:
        return lib, best_pair

    top = np.full(n_cands, -np.inf, dtype=np.float64)
    np.fmax.at(top, all_c, pair_sim)

    # Track argmax pair index per candidate (highest pair_sim)
    # Deterministic tie-break: first index achieving max
    order = np.argsort(-pair_sim, kind="mergesort")
    for idx in order:
        c = all_c[idx]
        if best_pair[c] == -1:
            best_pair[c] = idx

    pb = float(polarity_blend)
    if pb < 1.0:
        q_pol = LM._adduct_polarities(spectra["adduct"])
        p_pol = q_pol[all_s]
        pos_m = p_pol == 1
        neg_m = p_pol == -1
        unk_m = p_pol == 0
        top_pos = np.full(n_cands, -np.inf, dtype=np.float64)
        top_neg = np.full(n_cands, -np.inf, dtype=np.float64)
        top_unk = np.full(n_cands, -np.inf, dtype=np.float64)
        if pos_m.any():
            np.fmax.at(top_pos, all_c[pos_m], pair_sim[pos_m])
        if neg_m.any():
            np.fmax.at(top_neg, all_c[neg_m], pair_sim[neg_m])
        if unk_m.any():
            np.fmax.at(top_unk, all_c[unk_m], pair_sim[unk_m])
        has_both = np.isfinite(top_pos) & np.isfinite(top_neg)
        if has_both.any():
            sp = np.where(has_both, top_pos, 0.0)
            sn = np.where(has_both, top_neg, 0.0)
            blended = pb * np.maximum(sp, sn) + (1.0 - pb) * np.minimum(sp, sn)
            top = np.where(has_both, np.fmax(blended, top_unk), top)

    got = np.isfinite(top)
    lib[got] = top[got]
    return lib, best_pair


def compute_pair_sims(
    ref: Reference,
    spectra: dict,
    pairs: dict[str, np.ndarray],
    per_cand_mm: np.ndarray,
    *,
    tol_ppm: float,
    shifts_ppm: np.ndarray | None = None,
) -> np.ndarray:
    """Compute per-pair similarities (matching LM._pair_metric exactly for tol_ppm==0 or tol_ppm>0)."""
    q = pairs["q"]
    r = pairs["r"]
    is_cross = pairs["is_cross"]
    if len(q) == 0:
        return np.zeros(0, np.float64)
    qprec = np.asarray(spectra["precursor_mz"], np.float64)
    mm = per_cand_mm[pairs["cand"]]
    mlc = SHIPPED_CFG["min_linear_cosine"]

    if tol_ppm <= 0.0 and shifts_ppm is None:
        # Exact shipped flat 10 mDa path
        sim = np.empty(len(q), np.float64)
        for cross_flag in (False, True):
            m = (is_cross == cross_flag)
            if not m.any():
                continue
            sim[m] = LM._pair_metric(
                q[m], r[m],
                spectra["mz"], spectra["it"], spectra["off"], qprec,
                ref.peak_mz, ref.peak_intensity, ref.spectrum_peak_starts, ref.spectrum_precursor_mz,
                SHIPPED_CFG["metric"], BELOW_PRECURSOR, cross_flag, mm[m],
                min_linear_cosine=mlc,
            )
        return sim

    sh = np.zeros(len(q), np.float64) if shifts_ppm is None else np.asarray(shifts_ppm, np.float64)
    sim = np.empty(len(q), np.float64)
    for cross_flag in (False, True):
        m = (is_cross == cross_flag)
        if not m.any():
            continue
        ent, mp, lcos = _pair_metrics_ppm(
            q[m], r[m],
            spectra["mz"], spectra["it"], spectra["off"], qprec,
            ref.peak_mz, ref.peak_intensity, ref.spectrum_peak_starts, ref.spectrum_precursor_mz,
            float(tol_ppm), TOL_FLOOR_DA, BELOW_PRECURSOR, cross_flag, sh[m],
        )
        mm_sub = mm[m]
        s = np.where((mm_sub <= 1) | (mp >= mm_sub), ent, ent * (mp / np.maximum(mm_sub.astype(np.float64), 1.0)))
        if mlc > 0.0:
            s = np.where(lcos >= mlc, s, 0.0)
        sim[m] = s
    return sim


# ---------------------------------------------------------------------------
# Bootstrap & Shuffled Control Helpers
# ---------------------------------------------------------------------------

def paired_boot_ci(a: np.ndarray, b: np.ndarray, *, n_boot: int = 2000, seed: int = 20261206) -> dict[str, Any]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n = len(a)
    if n == 0:
        return {"n": 0, "mean_a": None, "mean_b": None, "delta": None, "ci_lo": None, "ci_hi": None, "wins": 0, "losses": 0}
    diff = a - b
    delta = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "n": int(n),
        "mean_a": round(float(np.mean(a)), 6),
        "mean_b": round(float(np.mean(b)), 6),
        "delta": round(delta, 6),
        "ci_lo": round(float(lo), 6),
        "ci_hi": round(float(hi), 6),
        "wins": int((diff > 1e-12).sum()),
        "losses": int((diff < -1e-12).sum()),
    }


def cluster_boot_paired_ci(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 20261206,
) -> dict[str, Any]:
    """Molecule-clustered paired bootstrap CI for pair-weighted mean(vals_a - vals_b)."""
    vals_a = np.asarray(vals_a, dtype=np.float64)
    vals_b = np.asarray(vals_b, dtype=np.float64)
    ok = np.isfinite(vals_a) & np.isfinite(vals_b)
    vals_a = vals_a[ok]
    vals_b = vals_b[ok]
    cids = np.asarray(cluster_ids)[ok]
    n_pairs = len(vals_a)
    if n_pairs == 0:
        return {
            "n_pairs": 0, "n_clusters": 0,
            "mean_a": None, "mean_b": None, "delta": None, "ci_lo": None, "ci_hi": None,
        }
    uniq_c, inv = np.unique(cids, return_inverse=True)
    n_c = len(uniq_c)
    diff = vals_a - vals_b
    sum_diff_c = np.bincount(inv, weights=diff, minlength=n_c)
    cnt_c = np.bincount(inv, minlength=n_c).astype(np.float64)
    delta = float(np.mean(diff))
    if n_c == 1:
        return {
            "n_pairs": int(n_pairs), "n_clusters": 1,
            "mean_a": round(float(np.mean(vals_a)), 4),
            "mean_b": round(float(np.mean(vals_b)), 4),
            "delta": round(delta, 4),
            "ci_lo": round(delta, 4),
            "ci_hi": round(delta, 4),
        }
    rng = np.random.default_rng(seed)
    boot_deltas = np.empty(n_boot, dtype=np.float64)
    # Chunked vectorized cluster resampling
    chunk = 500
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        idx = rng.integers(0, n_c, size=(m, n_c))
        num = sum_diff_c[idx].sum(axis=1)
        den = cnt_c[idx].sum(axis=1)
        boot_deltas[start:start + m] = num / den
    lo, hi = np.quantile(boot_deltas, [0.025, 0.975])
    return {
        "n_pairs": int(n_pairs),
        "n_clusters": int(n_c),
        "mean_a": round(float(np.mean(vals_a)), 4),
        "mean_b": round(float(np.mean(vals_b)), 4),
        "delta": round(delta, 4),
        "ci_lo": round(float(lo), 4),
        "ci_hi": round(float(hi), 4),
    }


def compute_shuffled_control_for_group(
    res_list_B: list[np.ndarray],
    delta_A: np.ndarray,
    *,
    n_shuffles: int = 1000,
    seed: int = 20261206,
) -> tuple[np.ndarray, np.ndarray]:
    """For a group of cross-validatable pairs, permute `delta_A` across pairs `n_shuffles` times
    and return per-pair expected shuffled `MAE_B` and `within_10ppm_B`.
    """
    n = len(res_list_B)
    if n <= 1:
        return np.full(n, np.nan, np.float64), np.full(n, np.nan, np.float64)
    rng = np.random.default_rng(seed)
    # Draw n_shuffles random permutations of delta_A
    # For each pair i, draw a random donor j != i across n_shuffles trials (exact permutation distribution marginal)
    # Even better: actual full permutations of 0..n-1
    shuf_mae = np.zeros(n, dtype=np.float64)
    shuf_w10 = np.zeros(n, dtype=np.float64)
    # Build matrix of permuted shifts (n, n_shuffles)
    perm_deltas = np.empty((n, n_shuffles), dtype=np.float64)
    for s in range(n_shuffles):
        p = rng.permutation(n)
        perm_deltas[:, s] = delta_A[p]
    for i in range(n):
        rB = res_list_B[i][:, None]  # (m_i, 1)
        errs = np.abs(rB - perm_deltas[i][None, :])  # (m_i, n_shuffles)
        shuf_mae[i] = float(np.mean(errs))
        shuf_w10[i] = float(np.mean(errs <= 10.0))
    return shuf_mae, shuf_w10


def summarize_delta_dist(vals: np.ndarray) -> dict[str, Any]:
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"n": 0}
    q25, q50, q75 = np.quantile(v, [0.25, 0.50, 0.75])
    av = np.abs(v)
    return {
        "n": int(len(v)),
        "mean_ppm": round(float(np.mean(v)), 3),
        "median_ppm": round(float(q50), 3),
        "q25_ppm": round(float(q25), 3),
        "q75_ppm": round(float(q75), 3),
        "iqr_ppm": round(float(q75 - q25), 3),
        "median_abs_ppm": round(float(np.median(av)), 3),
        "frac_abs_gt_10ppm": round(float(np.mean(av > 10.0)), 4),
        "frac_abs_gt_15ppm": round(float(np.mean(av > 15.0)), 4),
        "frac_abs_gt_20ppm": round(float(np.mean(av > 20.0)), 4),
    }


def evaluate_stratum_cv(
    name: str,
    pair_indices: np.ndarray,
    pairs: dict[str, np.ndarray],
    mol_ids_per_cand: np.ndarray,
    cv_stats: tuple,
    spectra: dict,
    ref: Reference,
    *,
    tol_da: float,
    tol_ppm_win: float,
    k_min: int,
    n_shuffles: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Full Stage 1B cross-validation summary for a stratum of pairs."""
    (
        k_cnt, delta_all,
        alt_dA, alt_dB, alt_mae_B_sh, alt_mae_B_0, alt_med_B_sh, alt_med_B_0,
        alt_w10_B_sh, alt_w10_B_0, alt_w15_B_sh, alt_w15_B_0,
        alt_mae_A_sh, alt_mae_A_0, alt_w10_A_sh, alt_w10_A_0,
        hlf_dA, hlf_dB, hlf_mae_B_sh, hlf_mae_B_0, hlf_med_B_sh, hlf_med_B_0,
        hlf_w10_B_sh, hlf_w10_B_0, hlf_w15_B_sh, hlf_w15_B_0,
        hlf_mae_A_sh, hlf_mae_A_0, hlf_w10_A_sh, hlf_w10_A_0,
    ) = cv_stats

    n_total = int(len(pair_indices))
    if n_total == 0:
        return {"name": name, "n_pairs_total": 0}

    k_sub = k_cnt[pair_indices]
    cv_mask = k_sub >= k_min
    cv_idx = pair_indices[cv_mask]
    n_cv = int(len(cv_idx))
    cids_all = mol_ids_per_cand[pairs["cand"][pair_indices]]
    cids_cv = mol_ids_per_cand[pairs["cand"][cv_idx]]

    out: dict[str, Any] = {
        "name": name,
        "n_pairs_total": n_total,
        "n_molecules_total": int(len(np.unique(cids_all))),
        "n_pairs_cv": n_cv,
        "n_molecules_cv": int(len(np.unique(cids_cv))) if n_cv > 0 else 0,
        "coverage_frac": round(n_cv / n_total, 4),
        "k_unambiguous_median": round(float(np.median(k_sub)), 2),
        "k_unambiguous_mean": round(float(np.mean(k_sub)), 2),
        "delta_all_dist_cv": summarize_delta_dist(delta_all[cv_idx]),
    }
    if n_cv == 0:
        return out

    # Extract actual residual arrays for shuffled control (only on cv_idx)
    qprec = np.asarray(spectra["precursor_mz"], np.float64)
    alt_res_B: list[np.ndarray] = []
    hlf_res_B: list[np.ndarray] = []
    for p in cv_idx:
        a = int(pairs["q"][p])
        b = int(pairs["r"][p])
        is_c = bool(pairs["is_cross"][p])
        ap, bp = _effective_precursors(qprec[a], ref.spectrum_precursor_mz[b], is_c)
        _, _, res = _unambiguous_residuals_one(
            spectra["mz"][spectra["off"][a]:spectra["off"][a + 1]],
            spectra["it"][spectra["off"][a]:spectra["off"][a + 1]],
            ap,
            ref.peak_mz[ref.spectrum_peak_starts[b]:ref.spectrum_peak_starts[b + 1]],
            ref.peak_intensity[ref.spectrum_peak_starts[b]:ref.spectrum_peak_starts[b + 1]],
            bp,
            tol_da, tol_ppm_win, BELOW_PRECURSOR,
        )
        alt_res_B.append(res[1::2])
        hlf_res_B.append(res[len(res) // 2:])

    # Cap shuffled control at max 5,000 pairs if huge stratum (deterministic subsample for shuffled only)
    # Actually let's check size: for enveda+timsbench, cv pairs are small enough for exact shuffled control!
    alt_shuf_mae, alt_shuf_w10 = compute_shuffled_control_for_group(
        alt_res_B, alt_dA[cv_idx], n_shuffles=n_shuffles, seed=seed,
    )
    hlf_shuf_mae, hlf_shuf_w10 = compute_shuffled_control_for_group(
        hlf_res_B, hlf_dA[cv_idx], n_shuffles=n_shuffles, seed=seed + 1,
    )

    def _split_block(dA, dB, mae_B_sh, mae_B_0, med_B_sh, med_B_0, w10_B_sh, w10_B_0, w15_B_sh, w15_B_0, mae_A_sh, mae_A_0, w10_A_sh, w10_A_0, shuf_mae, shuf_w10, s_seed):
        sym_mae_sh = 0.5 * (mae_B_sh[cv_idx] + mae_A_sh[cv_idx])
        sym_mae_0 = 0.5 * (mae_B_0[cv_idx] + mae_A_0[cv_idx])
        sym_w10_sh = 0.5 * (w10_B_sh[cv_idx] + w10_A_sh[cv_idx])
        sym_w10_0 = 0.5 * (w10_B_0[cv_idx] + w10_A_0[cv_idx])
        return {
            "delta_A_B_corr": round(float(np.corrcoef(dA[cv_idx], dB[cv_idx])[0, 1]), 4) if n_cv >= 3 and np.std(dA[cv_idx]) > 0 and np.std(dB[cv_idx]) > 0 else None,
            "mae_B_shifted_vs_zero": cluster_boot_paired_ci(mae_B_sh[cv_idx], mae_B_0[cv_idx], cids_cv, n_boot=n_boot, seed=s_seed),
            "mae_B_shifted_vs_shuffled": cluster_boot_paired_ci(mae_B_sh[cv_idx], shuf_mae, cids_cv, n_boot=n_boot, seed=s_seed + 10),
            "medae_B_shifted_vs_zero": cluster_boot_paired_ci(med_B_sh[cv_idx], med_B_0[cv_idx], cids_cv, n_boot=n_boot, seed=s_seed + 20),
            "within_10ppm_B_shifted_vs_zero": cluster_boot_paired_ci(w10_B_sh[cv_idx], w10_B_0[cv_idx], cids_cv, n_boot=n_boot, seed=s_seed + 30),
            "within_10ppm_B_shifted_vs_shuffled": cluster_boot_paired_ci(w10_B_sh[cv_idx], shuf_w10, cids_cv, n_boot=n_boot, seed=s_seed + 40),
            "within_15ppm_B_shifted_vs_zero": cluster_boot_paired_ci(w15_B_sh[cv_idx], w15_B_0[cv_idx], cids_cv, n_boot=n_boot, seed=s_seed + 50),
            "sym_mae_shifted_vs_zero": cluster_boot_paired_ci(sym_mae_sh, sym_mae_0, cids_cv, n_boot=n_boot, seed=s_seed + 60),
            "sym_within_10ppm_shifted_vs_zero": cluster_boot_paired_ci(sym_w10_sh, sym_w10_0, cids_cv, n_boot=n_boot, seed=s_seed + 70),
        }

    out["alternating_split"] = _split_block(
        alt_dA, alt_dB, alt_mae_B_sh, alt_mae_B_0, alt_med_B_sh, alt_med_B_0,
        alt_w10_B_sh, alt_w10_B_0, alt_w15_B_sh, alt_w15_B_0,
        alt_mae_A_sh, alt_mae_A_0, alt_w10_A_sh, alt_w10_A_0,
        alt_shuf_mae, alt_shuf_w10, seed + 100,
    )
    out["low_high_mz_split"] = _split_block(
        hlf_dA, hlf_dB, hlf_mae_B_sh, hlf_mae_B_0, hlf_med_B_sh, hlf_med_B_0,
        hlf_w10_B_sh, hlf_w10_B_0, hlf_w15_B_sh, hlf_w15_B_0,
        hlf_mae_A_sh, hlf_mae_A_0, hlf_w10_A_sh, hlf_w10_A_0,
        hlf_shuf_mae, hlf_shuf_w10, seed + 200,
    )
    return out


# ---------------------------------------------------------------------------
# Main Driver (Stage 1A + Stage 1B)
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.perf_counter()
    cdir = DC.resolve_cube_dir(DEV04_CUBE)
    molecules = pq.read_table(cdir / "molecules.parquet").to_pandas()
    DC.assert_no_casmi(molecules["dataset"].unique().tolist())

    # Strictly folds 0..4 only (ZERO external_check rows!)
    molecules["molecule_id"] = molecules["molecule_id"].astype(str)
    molecules["dataset"] = molecules["dataset"].astype(str)
    molecules["fold"] = molecules["fold"].astype(str)
    dev_mol_mask = molecules["fold"].isin(["0", "1", "2", "3", "4"]).to_numpy()
    mol_dev = molecules.loc[dev_mol_mask].reset_index(drop=True)
    dev_mol_set = set(mol_dev["molecule_id"].tolist())
    assert not (mol_dev["fold"] == "external_check").any(), "external_check must be excluded"

    base = pq.read_table(
        cdir / "base_candidates.parquet",
        columns=[*DC.KEY_COLS, "formula_key", "e180_mask", "is_answer"],
    ).to_pandas()
    DC.assert_no_casmi(base["dataset"].unique().tolist())

    # Load full cube for judge evaluation
    _manifest, cube_mols, cube_base, cube_chans = DC.load_cube(
        cdir,
        channels=["ranker_ens4", "glacier_v2", "iceberg_backfill", "flare_v1_v2", "lib_t1a"],
    )
    ref = Reference(INPUTS / "isomer_rank" / "reference")

    # Target NP datasets (enveda_natural_products, timsbench_plant_standards, public_natural_products)
    target_datasets = ["enveda_natural_products", "timsbench_plant_standards", "public_natural_products"]
    ds_col = base["dataset"].astype(str).to_numpy()
    ds_cache: dict[str, dict[str, Any]] = {}
    min_m = SHIPPED_CFG["min_matched_peaks"]
    e180_mm = SHIPPED_CFG["e180_high_gate_min_matched"]

    for ds in target_datasets:
        ds_idx = np.flatnonzero(ds_col == ds)
        sub = base.iloc[ds_idx]
        mols = sorted(sub["molecule_id"].astype(str).unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = sub["molecule_id"].astype(str).map(mp).to_numpy(np.int64)
        keys = sub["key"].astype(str).tolist()
        e180_mask = sub["e180_mask"].to_numpy(dtype=bool)
        is_answer = sub["is_answer"].to_numpy(dtype=bool)
        fkeys = sub["formula_key"].to_numpy(dtype=np.uint64)
        is_dev04_cand = sub["molecule_id"].astype(str).isin(dev_mol_set).to_numpy(dtype=bool)
        key_index = ref.key_index(keys)
        per_cand_mm = np.where(e180_mask, max(e180_mm, min_m), min_m).astype(np.int64)

        # Map each molecule to its true answer formula_key (for evaluation stratification ONLY!)
        ans_fkeys = {}
        for m_id, fk, ans in zip(sub["molecule_id"].astype(str), fkeys, is_answer):
            if ans:
                ans_fkeys[m_id] = int(fk)
        same_formula_as_ans = np.array(
            [int(fk) == ans_fkeys.get(m_id, -1) for m_id, fk in zip(sub["molecule_id"].astype(str), fkeys)],
            dtype=bool,
        )

        run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        spec = rank_stage.read_spectra(rank_stage.resolve(run_dir / "spectra"), mols)
        hid_nr, _ = LM.read_hide(run_dir / "hide_noref.parquet", mols, ref)
        hid_tw, _ = LM.read_hide(run_dir / "hide_twins.parquet", mols, ref)

        eff_cut = LM.effective_library_cutoff(
            SHIPPED_CFG["lib_cutoff"],
            mol_arr,
            spec,
            e180_mask=e180_mask,
            e180_high_gate_cutoff=SHIPPED_CFG["e180_high_gate_cutoff"],
            light_cutoff=SHIPPED_CFG["light_lib_cutoff"],
        )

        ds_cache[ds] = {
            "ds_idx": ds_idx,
            "mols": mols,
            "mol_arr": mol_arr,
            "mol_ids_per_cand": sub["molecule_id"].astype(str).to_numpy(),
            "keys": np.array(keys, dtype=object),
            "key_index": key_index,
            "per_cand_mm": per_cand_mm,
            "e180_mask": e180_mask,
            "is_answer": is_answer,
            "same_formula_as_ans": same_formula_as_ans,
            "is_dev04_cand": is_dev04_cand,
            "eff_cut": eff_cut,
            "spec": spec,
            "hidden_noref": hid_nr,
            "hidden_twins": hid_tw,
        }
        print(f"[preload] {ds}: {len(mols)} mols ({int(sum(m in dev_mol_set for m in mols))} dev04), {len(ds_idx)} cands", flush=True)

    # -----------------------------------------------------------------------
    # STAGE 1A: Reproduce T18 baseline (10 mDa) vs ppm10_m2off
    # -----------------------------------------------------------------------
    t_1a = time.perf_counter()
    base_spec = judge.preset_arrangement("wave_d_s4_t1a", cube_dir=cdir)
    base_spec["light_lib_cutoff"] = SHIPPED_CFG["light_lib_cutoff"]
    base_spec["lib_cutoff"] = SHIPPED_CFG["lib_cutoff"]

    n_rows = len(base)
    lib_cache: dict[str, dict[str, np.ndarray]] = {}
    pair_cache: dict[str, dict[str, dict[str, Any]]] = {ds: {} for ds in target_datasets}

    for arm_name, tol_ppm in (("baseline_10mDa", 0.0), ("ppm10_m2off", 10.0)):
        lib_nr = np.full(n_rows, np.nan, dtype=np.float64)
        lib_tw = np.full(n_rows, np.nan, dtype=np.float64)
        for ds in target_datasets:
            ctx = ds_cache[ds]
            for mode, out_arr in (("noref", lib_nr), ("twins", lib_tw)):
                if mode not in pair_cache[ds]:
                    pair_cache[ds][mode] = {
                        "pairs": expand_library_pairs(
                            ref, ctx["mol_arr"], ctx["key_index"], ctx["spec"], ctx[f"hidden_{mode}"],
                            cross_adduct=SHIPPED_CFG["cross_adduct"],
                        )
                    }
                pairs = pair_cache[ds][mode]["pairs"]
                psim = compute_pair_sims(ref, ctx["spec"], pairs, ctx["per_cand_mm"], tol_ppm=tol_ppm)
                vals, best_p = score_pairs_to_candidate_lib(
                    len(ctx["mol_arr"]), pairs, psim, ctx["spec"],
                    polarity_blend=SHIPPED_CFG["polarity_blend"],
                )
                pair_cache[ds][mode][f"psim_{arm_name}"] = psim
                pair_cache[ds][mode][f"lib_{arm_name}"] = vals
                pair_cache[ds][mode][f"best_pair_{arm_name}"] = best_p
                out_arr[ctx["ds_idx"]] = vals
        lib_cache[arm_name] = {"noref": lib_nr, "twins": lib_tw}

    # Score both arms via judge on dev04
    ds_slices = {ds: ds_cache[ds]["ds_idx"] for ds in target_datasets}
    arm_dfs: dict[str, pd.DataFrame] = {}
    for arm_name in ("baseline_10mDa", "ppm10_m2off"):
        nr_arr = lib_cache[arm_name]["noref"]
        tw_arr = lib_cache[arm_name]["twins"]

        def _make_hook(a_nr, a_tw):
            def _hook(ds_name, ctx):
                if ds_name not in ds_slices:
                    return ctx["tot"], ctx["lib_sim"], ctx["lib_cut"]
                idx = ds_slices[ds_name]
                if ctx["mode"] == "noref":
                    return ctx["tot"], a_nr[idx], ctx["lib_cut"]
                if ctx["mode"] == "twins":
                    return ctx["tot"], a_tw[idx], ctx["lib_cut"]
                return ctx["tot"], ctx["lib_sim"], ctx["lib_cut"]
            return _hook

        arm_dfs[arm_name] = judge.score_arrangement_on_cube(
            cube_mols, cube_base, cube_chans, base_spec,
            tier="dev04", modes=("noref", "twins"),
            hook=_make_hook(nr_arr, tw_arr), cube_dir=cdir,
        )

    dev_mids = mol_dev["molecule_id"].tolist()
    ds_dev = mol_dev["dataset"].to_numpy()
    slice_masks = {
        "enveda_0_4": ds_dev == "enveda_natural_products",
        "timsbench": ds_dev == "timsbench_plant_standards",
        "public_np_0_4": ds_dev == "public_natural_products",
        "np_0_4": np.isin(ds_dev, target_datasets),
    }

    def get_rr(arm_name: str, mode: str) -> np.ndarray:
        df = arm_dfs[arm_name].set_index("molecule_id")
        return np.nan_to_num(df.loc[dev_mids, f"rr_{mode}"].to_numpy(dtype=np.float64), nan=0.0)

    rr_base_nr = get_rr("baseline_10mDa", "noref")
    rr_base_tw = get_rr("baseline_10mDa", "twins")
    rr_p10_nr = get_rr("ppm10_m2off", "noref")
    rr_p10_tw = get_rr("ppm10_m2off", "twins")

    stage1a_repro: dict[str, Any] = {"noref": {}, "twins": {}}
    for sname, smask in slice_masks.items():
        stage1a_repro["noref"][sname] = paired_boot_ci(rr_p10_nr[smask], rr_base_nr[smask])
        stage1a_repro["twins"][sname] = paired_boot_ci(rr_p10_tw[smask], rr_base_tw[smask])

    print("\n=== STAGE 1A: T18 REPRODUCTION CHECK (ppm10_m2off vs baseline_10mDa) ===")
    for mode in ("noref", "twins"):
        for sname in ("enveda_0_4", "timsbench", "public_np_0_4", "np_0_4"):
            d = stage1a_repro[mode][sname]
            print(f"  {mode:<5} {sname:<14}: delta={d['delta']:+.6f} (W={d['wins']}, L={d['losses']}, base={d['mean_b']:.6f}, ppm10={d['mean_a']:.6f})")

    # Enumerate T18 lost twins and T18-eliminated false promotions per dataset (strictly folds 0..4!)
    lost_twin_mols: dict[str, set[str]] = {ds: set() for ds in target_datasets}
    elim_fp_mols: dict[str, set[str]] = {ds: set() for ds in target_datasets}
    lost_twin_records: list[dict[str, Any]] = []
    elim_fp_records: list[dict[str, Any]] = []

    for i, mid in enumerate(dev_mids):
        ds = str(ds_dev[i])
        if ds not in target_datasets:
            continue
        if rr_p10_tw[i] < rr_base_tw[i] - 1e-12:
            lost_twin_mols[ds].add(mid)
            lost_twin_records.append({
                "dataset": ds, "molecule_id": mid,
                "rr_twins_10mDa": round(float(rr_base_tw[i]), 6),
                "rr_twins_10ppm": round(float(rr_p10_tw[i]), 6),
                "delta_rr": round(float(rr_p10_tw[i] - rr_base_tw[i]), 6),
            })
        if rr_p10_nr[i] > rr_base_nr[i] + 1e-12:
            elim_fp_mols[ds].add(mid)
            elim_fp_records.append({
                "dataset": ds, "molecule_id": mid,
                "rr_noref_10mDa": round(float(rr_base_nr[i]), 6),
                "rr_noref_10ppm": round(float(rr_p10_nr[i]), 6),
                "delta_rr": round(float(rr_p10_nr[i] - rr_base_nr[i]), 6),
            })

    t_1a_s = round(time.perf_counter() - t_1a, 2)
    print(f"\n[Stage 1A] Lost twins: enveda={len(lost_twin_mols['enveda_natural_products'])}, timsbench={len(lost_twin_mols['timsbench_plant_standards'])}, public_np={len(lost_twin_mols['public_natural_products'])}")
    print(f"[Stage 1A] Eliminated FPs (noref wins): enveda={len(elim_fp_mols['enveda_natural_products'])}, timsbench={len(elim_fp_mols['timsbench_plant_standards'])}, public_np={len(elim_fp_mols['public_natural_products'])} ({t_1a_s}s)")

    # -----------------------------------------------------------------------
    # STAGE 1B: Disjoint-Peak Signed ppm Shift Cross-Validation
    # -----------------------------------------------------------------------
    t_1b = time.perf_counter()
    stage1b_results: dict[str, Any] = {}
    case_details: dict[str, list[dict[str, Any]]] = {"lost_twins": [], "elim_false_promotions": []}

    # Run Stage 1B on enveda_natural_products and timsbench_plant_standards (primary timsTOF sets),
    # plus pooled enveda+timsbench, AND public_natural_products as secondary check.
    for ds in target_datasets:
        ctx = ds_cache[ds]
        spec = ctx["spec"]
        qprec = np.asarray(spec["precursor_mz"], np.float64)
        ds_res: dict[str, Any] = {}

        for win_name, tol_da, tol_ppm_win in (
            ("win_10mDa", TOL_DA, 0.0),
            ("win_50ppm", 0.0, 50.0),
        ):
            # Only run win_50ppm on enveda & timsbench to keep runtime lean
            if win_name == "win_50ppm" and ds == "public_natural_products":
                continue

            win_res: dict[str, Any] = {}
            # Compute CV stats for twins pairs and noref pairs
            for mode in ("twins", "noref"):
                pc = pair_cache[ds][mode]
                pairs = pc["pairs"]
                cv_stats = _extract_pair_cv_stats(
                    pairs["q"], pairs["r"], pairs["is_cross"],
                    spec["mz"], spec["it"], spec["off"], qprec,
                    ref.peak_mz, ref.peak_intensity, ref.spectrum_peak_starts, ref.spectrum_precursor_mz,
                    tol_da, tol_ppm_win, BELOW_PRECURSOR, PRESPECIFIED_1B["k_min"],
                )
                cand_arr = pairs["cand"]
                is_dev_p = ctx["is_dev04_cand"][cand_arr]
                is_ans_p = ctx["is_answer"][cand_arr]
                is_sf_p = ctx["same_formula_as_ans"][cand_arr]
                mids_p = ctx["mol_ids_per_cand"][cand_arr]
                psim_10m = pc["psim_baseline_10mDa"]
                psim_10p = pc["psim_ppm10_m2off"]
                best_p_10m = pc["best_pair_baseline_10mDa"]
                eff_cut_c = ctx["eff_cut"]

                # Best-pair mask (pair is the winning 10mDa pair for its candidate)
                is_best_p = np.zeros(len(cand_arr), dtype=bool)
                valid_bp = best_p_10m[best_p_10m >= 0]
                is_best_p[valid_bp] = True

                strata: dict[str, np.ndarray] = {}
                if mode == "twins":
                    # (i) True references (same IK14 in twins, folds 0-4)
                    strata["true_ref_all_pairs"] = np.flatnonzero(is_dev_p & is_ans_p)
                    strata["true_ref_best_10mDa_pair"] = np.flatnonzero(is_dev_p & is_ans_p & is_best_p)
                    # (iii) T18 lost twins (is_answer in lost_twin_mols)
                    in_lt = np.array([m in lost_twin_mols[ds] for m in mids_p], dtype=bool)
                    strata["t18_lost_twins_all_pairs"] = np.flatnonzero(is_dev_p & is_ans_p & in_lt)
                    strata["t18_lost_twins_best_10mDa_pair"] = np.flatnonzero(is_dev_p & is_ans_p & in_lt & is_best_p)

                    # Record detailed diagnostics for each T18 lost twin (primary window only)
                    if win_name == "win_10mDa":
                        for p in strata["t18_lost_twins_best_10mDa_pair"]:
                            c = int(cand_arr[p])
                            q_i = int(pairs["q"][p])
                            r_i = int(pairs["r"][p])
                            case_details["lost_twins"].append({
                                "dataset": ds,
                                "molecule_id": str(ctx["mol_ids_per_cand"][c]),
                                "key": str(ctx["keys"][c]),
                                "q_adduct": str(spec["adduct"][q_i]),
                                "r_adduct": str(ref.adducts[ref.spectrum_adduct[r_i]]) if hasattr(ref, "adducts") else str(ref.spectrum_adduct[r_i]),
                                "is_cross_adduct": bool(pairs["is_cross"][p]),
                                "q_prec_mz": round(float(qprec[q_i]), 4),
                                "eff_cut": round(float(eff_cut_c[c]), 3),
                                "pair_sim_10mDa": round(float(psim_10m[p]), 4),
                                "pair_sim_10ppm": round(float(psim_10p[p]), 4),
                                "cand_lib_10mDa": round(float(pc["lib_baseline_10mDa"][c]), 4),
                                "cand_lib_10ppm": round(float(pc["lib_ppm10_m2off"][c]), 4),
                                "k_unambiguous": int(cv_stats[0][p]),
                                "delta_all_ppm": None if not np.isfinite(cv_stats[1][p]) else round(float(cv_stats[1][p]), 2),
                                "alt_delta_A_ppm": None if not np.isfinite(cv_stats[2][p]) else round(float(cv_stats[2][p]), 2),
                                "alt_delta_B_ppm": None if not np.isfinite(cv_stats[3][p]) else round(float(cv_stats[3][p]), 2),
                                "alt_mae_B_0": None if not np.isfinite(cv_stats[5][p]) else round(float(cv_stats[5][p]), 2),
                                "alt_mae_B_shifted": None if not np.isfinite(cv_stats[4][p]) else round(float(cv_stats[4][p]), 2),
                                "alt_w10_B_0": None if not np.isfinite(cv_stats[9][p]) else round(float(cv_stats[9][p]), 3),
                                "alt_w10_B_shifted": None if not np.isfinite(cv_stats[8][p]) else round(float(cv_stats[8][p]), 3),
                                "hlf_delta_A_ppm": None if not np.isfinite(cv_stats[16][p]) else round(float(cv_stats[16][p]), 2),
                                "hlf_delta_B_ppm": None if not np.isfinite(cv_stats[17][p]) else round(float(cv_stats[17][p]), 2),
                                "hlf_mae_B_0": None if not np.isfinite(cv_stats[19][p]) else round(float(cv_stats[19][p]), 2),
                                "hlf_mae_B_shifted": None if not np.isfinite(cv_stats[18][p]) else round(float(cv_stats[18][p]), 2),
                            })
                else:
                    # (ii) Wrong same-formula rivals (different IK14, same neutral formula, folds 0-4)
                    strata["wrong_same_formula_all_pairs"] = np.flatnonzero(is_dev_p & (~is_ans_p) & is_sf_p)
                    strata["wrong_same_formula_best_10mDa_pair"] = np.flatnonzero(is_dev_p & (~is_ans_p) & is_sf_p & is_best_p)
                    # All false-promotion pairs under flat 10 mDa (wrong candidate promoted: lib_10mDa >= eff_cut)
                    cand_fp_10m = (~ctx["is_answer"]) & np.isfinite(pc["lib_baseline_10mDa"]) & (pc["lib_baseline_10mDa"] >= eff_cut_c)
                    is_fp_10m_p = cand_fp_10m[cand_arr]
                    strata["all_10mDa_fp_best_pair"] = np.flatnonzero(is_dev_p & is_fp_10m_p & is_best_p)
                    # (iv) T18-eliminated false-promotion pairs
                    in_efp = np.array([m in elim_fp_mols[ds] for m in mids_p], dtype=bool)
                    strata["t18_elim_fp_best_pair"] = np.flatnonzero(is_dev_p & is_fp_10m_p & in_efp & is_best_p)

                    if win_name == "win_10mDa":
                        for p in strata["t18_elim_fp_best_pair"]:
                            c = int(cand_arr[p])
                            q_i = int(pairs["q"][p])
                            r_i = int(pairs["r"][p])
                            case_details["elim_false_promotions"].append({
                                "dataset": ds,
                                "molecule_id": str(ctx["mol_ids_per_cand"][c]),
                                "key": str(ctx["keys"][c]),
                                "same_formula_as_ans": bool(ctx["same_formula_as_ans"][c]),
                                "q_adduct": str(spec["adduct"][q_i]),
                                "r_adduct": str(ref.adducts[ref.spectrum_adduct[r_i]]) if hasattr(ref, "adducts") else str(ref.spectrum_adduct[r_i]),
                                "is_cross_adduct": bool(pairs["is_cross"][p]),
                                "q_prec_mz": round(float(qprec[q_i]), 4),
                                "eff_cut": round(float(eff_cut_c[c]), 3),
                                "pair_sim_10mDa": round(float(psim_10m[p]), 4),
                                "pair_sim_10ppm": round(float(psim_10p[p]), 4),
                                "cand_lib_10mDa": round(float(pc["lib_baseline_10mDa"][c]), 4),
                                "cand_lib_10ppm": round(float(pc["lib_ppm10_m2off"][c]), 4),
                                "k_unambiguous": int(cv_stats[0][p]),
                                "delta_all_ppm": None if not np.isfinite(cv_stats[1][p]) else round(float(cv_stats[1][p]), 2),
                                "alt_delta_A_ppm": None if not np.isfinite(cv_stats[2][p]) else round(float(cv_stats[2][p]), 2),
                                "alt_delta_B_ppm": None if not np.isfinite(cv_stats[3][p]) else round(float(cv_stats[3][p]), 2),
                                "alt_mae_B_0": None if not np.isfinite(cv_stats[5][p]) else round(float(cv_stats[5][p]), 2),
                                "alt_mae_B_shifted": None if not np.isfinite(cv_stats[4][p]) else round(float(cv_stats[4][p]), 2),
                                "alt_w10_B_0": None if not np.isfinite(cv_stats[9][p]) else round(float(cv_stats[9][p]), 3),
                                "alt_w10_B_shifted": None if not np.isfinite(cv_stats[8][p]) else round(float(cv_stats[8][p]), 3),
                                "hlf_delta_A_ppm": None if not np.isfinite(cv_stats[16][p]) else round(float(cv_stats[16][p]), 2),
                                "hlf_delta_B_ppm": None if not np.isfinite(cv_stats[17][p]) else round(float(cv_stats[17][p]), 2),
                                "hlf_mae_B_0": None if not np.isfinite(cv_stats[19][p]) else round(float(cv_stats[19][p]), 2),
                                "hlf_mae_B_shifted": None if not np.isfinite(cv_stats[18][p]) else round(float(cv_stats[18][p]), 2),
                            })

                for sname, sidx in strata.items():
                    # For very large wrong_same_formula_all_pairs on public_np, cap shuffled to 500 permutations or skip all_pairs on public_np
                    n_sh = PRESPECIFIED_1B["n_shuffles"]
                    if ds == "public_natural_products" and sname == "wrong_same_formula_all_pairs" and len(sidx) > 20000:
                        # Still compute exact CV on best_10mDa_pair, subsample 20k for all_pairs shuffled speed
                        rng_s = np.random.default_rng(PRESPECIFIED_1B["seed"])
                        sidx_eval = np.sort(rng_s.choice(sidx, size=20000, replace=False))
                    else:
                        sidx_eval = sidx
                    win_res[sname] = evaluate_stratum_cv(
                        sname, sidx_eval, pairs, ctx["mol_ids_per_cand"], cv_stats, spec, ref,
                        tol_da=tol_da, tol_ppm_win=tol_ppm_win,
                        k_min=PRESPECIFIED_1B["k_min"],
                        n_shuffles=n_sh,
                        n_boot=PRESPECIFIED_1B["n_boot"],
                        seed=PRESPECIFIED_1B["seed"],
                    )
            ds_res[win_name] = win_res
        stage1b_results[ds] = ds_res

    t_1b_s = round(time.perf_counter() - t_1b, 2)

    # Evaluate Stage 1B -> Stage 2 gate programmatically from measured Stage 1B numbers
    env_10m = stage1b_results["enveda_natural_products"]["win_10mDa"]
    tb_10m = stage1b_results["timsbench_plant_standards"]["win_10mDa"]
    pub_10m = stage1b_results["public_natural_products"]["win_10mDa"]

    env_lt_alt_d0 = env_10m["t18_lost_twins_best_10mDa_pair"]["alternating_split"]["mae_B_shifted_vs_zero"]
    env_tr_hlf_d0 = env_10m["true_ref_best_10mDa_pair"]["low_high_mz_split"]["mae_B_shifted_vs_zero"]
    tb_tr_hlf_d0 = tb_10m["true_ref_best_10mDa_pair"]["low_high_mz_split"]["mae_B_shifted_vs_zero"]
    env_fp_alt_d0 = env_10m["all_10mDa_fp_best_pair"]["alternating_split"]["mae_B_shifted_vs_zero"]
    env_efp_alt_d0 = env_10m["t18_elim_fp_best_pair"]["alternating_split"]["mae_B_shifted_vs_zero"]

    lt_ci_excl_zero = (env_lt_alt_d0["ci_hi"] is not None) and (env_lt_alt_d0["ci_hi"] < 0.0)
    hlf_beats_zero = (
        (env_tr_hlf_d0["delta"] is not None and env_tr_hlf_d0["delta"] < 0.0)
        and (tb_tr_hlf_d0["delta"] is not None and tb_tr_hlf_d0["delta"] < 0.0)
    )
    separates_lt_from_fp = (
        (env_lt_alt_d0["delta"] is not None and env_efp_alt_d0["delta"] is not None)
        and (env_lt_alt_d0["delta"] < env_efp_alt_d0["delta"] - 0.5)
        and (env_lt_alt_d0["delta"] < env_fp_alt_d0["delta"] - 0.5)
    )
    gate_passed = bool(lt_ci_excl_zero and hlf_beats_zero and separates_lt_from_fp)

    stage1b_gate = {
        "gate_passed": gate_passed,
        "stage2_executed": False,
        "checks": {
            "enveda_t18_lost_twins_alt_mae_ci_excludes_zero": lt_ci_excl_zero,
            "true_ref_low_high_mz_split_beats_zero_on_enveda_and_timsbench": hlf_beats_zero,
            "enveda_t18_lost_twins_more_coherent_than_false_promotions": separates_lt_from_fp,
        },
        "measured_gate_values": {
            "enveda_t18_lost_twins_frac_abs_gt_10ppm": env_10m["t18_lost_twins_best_10mDa_pair"]["delta_all_dist_cv"]["frac_abs_gt_10ppm"],
            "enveda_t18_lost_twins_alt_mae_d0": env_lt_alt_d0,
            "enveda_t18_lost_twins_alt_w10_d0": env_10m["t18_lost_twins_best_10mDa_pair"]["alternating_split"]["within_10ppm_B_shifted_vs_zero"],
            "enveda_true_ref_hlf_mae_d0": env_tr_hlf_d0,
            "timsbench_true_ref_hlf_mae_d0": tb_tr_hlf_d0,
            "public_np_true_ref_hlf_mae_d0": pub_10m["true_ref_best_10mDa_pair"]["low_high_mz_split"]["mae_B_shifted_vs_zero"],
            "enveda_all_10mDa_fp_alt_mae_d0": env_fp_alt_d0,
            "enveda_t18_elim_fp_alt_mae_d0": env_efp_alt_d0,
            "enveda_t18_elim_fp_alt_w10_d0": env_10m["t18_elim_fp_best_pair"]["alternating_split"]["within_10ppm_B_shifted_vs_zero"],
        },
        "decision": "STOP_AT_STAGE_1B_FALSIFIED" if not gate_passed else "PROCEED_TO_STAGE_2",
    }

    out = {
        "schema_version": "diag_ms2_ppm_shift/v1",
        "prespecified_1b": PRESPECIFIED_1B,
        "shipped_cfg": SHIPPED_CFG,
        "stage1a_reproduction": stage1a_repro,
        "stage1a_lost_twins": lost_twin_records,
        "stage1a_elim_false_promotions": elim_fp_records,
        "stage1b_cv": stage1b_results,
        "stage1b_gate": stage1b_gate,
        "case_details_win_10mDa": case_details,
        "timings_s": {
            "stage1a_s": t_1a_s,
            "stage1b_s": t_1b_s,
            "total_s": round(time.perf_counter() - t0, 2),
        },
    }

    out_path = OUT_DIR / "ms2_ppm_shift_pilot.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    def _fmt(v: Any, spec: str = "+.2f") -> str:
        return "None" if v is None else format(v, spec)

    # Print clear summary of Stage 1B
    print(f"\n=== STAGE 1B SUMMARY (win_10mDa, elapsed {t_1b_s}s) ===")
    for ds in ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products"):
        print(f"\n--- {ds} ---")
        wr = stage1b_results[ds]["win_10mDa"]
        for sname in (
            "true_ref_all_pairs",
            "true_ref_best_10mDa_pair",
            "t18_lost_twins_best_10mDa_pair",
            "wrong_same_formula_all_pairs",
            "wrong_same_formula_best_10mDa_pair",
            "all_10mDa_fp_best_pair",
            "t18_elim_fp_best_pair",
        ):
            r = wr.get(sname)
            if not r or r.get("n_pairs_cv", 0) == 0:
                print(f"  {sname:<34}: n_total={r.get('n_pairs_total', 0) if r else 0}, n_cv=0")
                continue
            alt = r["alternating_split"]
            hlf = r["low_high_mz_split"]
            m0 = alt["mae_B_shifted_vs_zero"]
            ms = alt["mae_B_shifted_vs_shuffled"]
            w0 = alt["within_10ppm_B_shifted_vs_zero"]
            hm0 = hlf["mae_B_shifted_vs_zero"]
            hms = hlf["mae_B_shifted_vs_shuffled"]
            dd = r["delta_all_dist_cv"]
            print(
                f"  {sname:<34}: n_cv={r['n_pairs_cv']}/{r['n_pairs_total']} ({r['coverage_frac']:.2f}, mols={r['n_molecules_cv']}) "
                f"| med|d|={dd['median_abs_ppm']:.1f}ppm (>10:{dd['frac_abs_gt_10ppm']:.2f}) "
                f"| ALT r={alt['delta_A_B_corr']} MAE_B: {_fmt(m0['mean_b'], '.2f')}->{_fmt(m0['mean_a'], '.2f')} "
                f"(d0={_fmt(m0['delta'])} [{_fmt(m0['ci_lo'])},{_fmt(m0['ci_hi'])}], "
                f"dSh={_fmt(ms['delta'])} [{_fmt(ms['ci_lo'])},{_fmt(ms['ci_hi'])}]) "
                f"w10:{_fmt(w0['mean_b'], '.3f')}->{_fmt(w0['mean_a'], '.3f')} "
                f"| HLF r={hlf['delta_A_B_corr']} d0={_fmt(hm0['delta'])} [{_fmt(hm0['ci_lo'])},{_fmt(hm0['ci_hi'])}] dSh={_fmt(hms['delta'])}"
            )

    print("\n=== STAGE 1B GATE DECISION ===")
    print(json.dumps(stage1b_gate["checks"], indent=2))
    print("Decision:", stage1b_gate["decision"])
    print(f"\nWrote {out_path} in {out['timings_s']['total_s']}s")


if __name__ == "__main__":
    main()
