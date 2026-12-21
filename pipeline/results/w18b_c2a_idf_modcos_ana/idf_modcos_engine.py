#!/usr/bin/env python3
"""Fast Numba IDF-Weighted Modified-Cosine & Neutral-Loss Analogue Retrieval Engine
for Wave 18B Class 2A Experiment 3 (`IDF-ModCos-Ana`).

Unified reference corpus:
  - Pool A: `build/isomer_rank/reference/` (all usable monomer spectra from `combined.parquet`)
  - Pool B1: `build/track1_w9g_metasci_timstof/metasci_clean.parquet` (all 846 CC0 timsTOF Pro 2 spectra)
  - Pool B2: `build/w14_t27_extlib_gapfill/extlib_gapfill_0iso.parquet` (all 41,798 external spectra)

Key innovations over `pipeline/isomer_rank/analogue.py`:
  1. Corpus-wide leak-free smoothed IDF weighting per polarity (`pos`/`neg`) separately for
     direct fragment ions (`IDF_frag(mz)^p`) and shifted/neutral-loss ions (`IDF_nl(prec - mz)^p`).
  2. Configurable intensity/mass weighting: `sqrt(I)` vs `I^0.35 * mz^0.5` vs IDF-weighted Li-2021 entropy.
  3. Exact adaptive mass tolerance `tol(mz) = max(10 mDa, 15 ppm * mz)` for high-MW natural products.
  4. Single-pass inverted index serving BOTH:
       - Arm A: `+-200 Da` mass window (`IDF-ModCos +-200 Da`)
       - Arm B: Unrestricted / wide mass window (`IDF-ModCos Wide`, capturing glycosides/conjugates
         matching their aglycones/cores via diagnostic fragment + neutral-loss ions AND direct
         fragment containment/Tversky similarity!)
  5. Strictly leak-free per-molecule visibility masking (`hide_noref` / `hide_twins` by BOTH Pool A
     `ref_pos` AND hidden keys/IK14s for Pool B) + per-scan Top-K deduplicated by molecule key.

Zero neural weights, zero GPU, zero CASMI / sealed_1_3 reads.
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clean.adducts import ADDUCTS, norm_adduct  # noqa: E402
from pipeline.isomer_rank import analogue as A  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

WORK_DIR = OUT / "w18b_c2a_idf_modcos_ana"
LOSS_MIN = float(A.LOSS_MIN)  # 17.0 Da
BIN_DA = 0.01
PREFILTER_PEAKS = 40
QUERY_PEAKS = 60
TOL_DA = 0.010
TOL_PPM = 15e-6

try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    HAS_NUMBA = False
    def njit(*args, **kwargs):
        def _dec(fn):
            return fn
        return _dec


# --------------------------------------------------------------------------- Numba Kernels

@njit(nogil=True, cache=True)
def _lookup_idf_pow(val: float, idf_arr: np.ndarray, bin_da: float, idf_p: float, idf_max_pow: float) -> float:
    if idf_p == 0.0:
        return 1.0
    b = int(np.floor(val / bin_da + 0.5))
    n = len(idf_arr)
    if b < 0:
        return 1.0
    if b >= n:
        return idf_max_pow
    v = float(idf_arr[b])
    if v <= 0.0:
        return 1.0
    if idf_p == 1.0:
        return v
    if idf_p == 0.5:
        return np.sqrt(v)
    return v ** idf_p


@njit(nogil=True, cache=True)
def _entropy_weights(it: np.ndarray) -> np.ndarray:
    s_it = 0.0
    n = len(it)
    for i in range(n):
        s_it += it[i]
    p = np.empty(n, dtype=np.float64)
    if s_it <= 0.0:
        for i in range(n):
            p[i] = 0.0
        return p
    ent = 0.0
    for i in range(n):
        v = it[i] / s_it
        p[i] = v
        if v > 0.0:
            ent -= v * np.log(v)
    if ent < 3.0:
        pw = 0.25 + 0.25 * ent
        tot = 0.0
        for i in range(n):
            v = p[i] ** pw
            p[i] = v
            tot += v
        if tot > 0.0:
            for i in range(n):
                p[i] /= tot
    return p


@njit(nogil=True, cache=True)
def _peak_base_weight(it: np.ndarray, mz: np.ndarray, mode_code: int) -> np.ndarray:
    """mode_code: 0 = sqrt(I), 1 = I^0.35 * (mz/100)^0.5."""
    n = len(it)
    out = np.empty(n, dtype=np.float64)
    if mode_code == 0:
        for i in range(n):
            out[i] = np.sqrt(it[i])
    else:
        for i in range(n):
            out[i] = (it[i] ** 0.35) * np.sqrt(mz[i] * 0.01)
    return out


@njit(nogil=True, cache=True)
def _build_idf_prefilter_entries(
    rows: np.ndarray,
    prec: np.ndarray,
    lib_off: np.ndarray,
    lib_fm: np.ndarray,
    lib_fi: np.ndarray,
    idf_f: np.ndarray,
    idf_n: np.ndarray,
    idf_bin_da: float,
    idf_p: float,
    mode_code: int,
    k_peaks: int,
    bin_da: float,
    loss_min: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build IDF-weighted prefilter postings for one polarity's mass-sorted rows.
    Returns (pos, fb, nb, fw, nw) where fw uses IDF_frag^p and nw uses IDF_nl^p, both
    normalized by the spectrum's unified joint norm Z = sqrt(sum max(u_f, u_n)^2)."""
    idf_max_f = float(idf_f[-1]) ** idf_p if idf_p > 0.0 else 1.0
    idf_max_n = float(idf_n[-1]) ** idf_p if idf_p > 0.0 else 1.0

    total = 0
    for p in range(len(rows)):
        r = rows[p]
        a = lib_off[r]
        b = lib_off[r + 1]
        cut = prec[p] - loss_min
        end = a
        while end < b and lib_fm[end] < cut:
            end += 1
        cnt = end - a
        total += k_peaks if cnt > k_peaks else cnt

    out_pos = np.empty(total, dtype=np.int32)
    out_fb = np.empty(total, dtype=np.int32)
    out_nb = np.empty(total, dtype=np.int32)
    out_fw = np.empty(total, dtype=np.float32)
    out_nw = np.empty(total, dtype=np.float32)

    c = 0
    for p in range(len(rows)):
        r = rows[p]
        a = lib_off[r]
        b = lib_off[r + 1]
        pr = prec[p]
        cut = pr - loss_min
        end = a
        while end < b and lib_fm[end] < cut:
            end += 1
        m = end - a
        if m == 0:
            continue

        uf = np.empty(m, dtype=np.float64)
        un = np.empty(m, dtype=np.float64)
        z2 = 0.0
        for j in range(m):
            mz = lib_fm[a + j]
            it = lib_fi[a + j]
            bw = np.sqrt(it) if mode_code == 0 else ((it ** 0.35) * np.sqrt(mz * 0.01))
            gf = _lookup_idf_pow(mz, idf_f, idf_bin_da, idf_p, idf_max_f)
            gn = _lookup_idf_pow(pr - mz, idf_n, idf_bin_da, idf_p, idf_max_n)
            vf = bw * gf
            g_min = gf if gf <= gn else gn
            vn = bw * g_min
            uf[j] = vf
            un[j] = vn
            z2 += vf * vf
        if z2 <= 0.0:
            continue
        inv_z = 1.0 / np.sqrt(z2)

        if m > k_peaks:
            # Select top-k_peaks by diagnostic fragment weight uf (never inflated by df_nl=0!)
            idx = np.argsort(-uf, kind="mergesort")[:k_peaks]
            idx.sort()
        else:
            idx = np.arange(m)

        for t in range(len(idx)):
            j = idx[t]
            mz = lib_fm[a + j]
            out_pos[c] = p
            out_fb[c] = int(np.floor(mz / bin_da + 0.5))
            out_nb[c] = int(np.floor((pr - mz) / bin_da + 0.5))
            out_fw[c] = np.float32(uf[j] * inv_z)
            out_nw[c] = np.float32(un[j] * inv_z)
            c += 1

    return out_pos[:c], out_fb[:c], out_nb[:c], out_fw[:c], out_nw[:c]


@njit(nogil=True, cache=True)
def _by_bin_f32(bins: np.ndarray, pos: np.ndarray, w: np.ndarray, n_bins: int):
    counts = np.zeros(n_bins + 1, dtype=np.int64)
    for i in range(len(bins)):
        b = bins[i]
        if 0 <= b < n_bins:
            counts[b + 1] += 1
    off = np.cumsum(counts)
    fill = off[:-1].copy()
    out_pos = np.empty(off[-1], dtype=np.int32)
    out_w = np.empty(off[-1], dtype=np.float32)
    for i in range(len(bins)):
        b = bins[i]
        if 0 <= b < n_bins:
            d = fill[b]
            out_pos[d] = pos[i]
            out_w[d] = w[i]
            fill[b] = d + 1
    return off, out_pos, out_w


@njit(nogil=True, cache=True)
def _stable_top_f32(v: np.ndarray, k: int) -> np.ndarray:
    n = len(v)
    if k <= 0 or n == 0:
        return np.empty(0, dtype=np.int64)
    if k >= n:
        return np.argsort(-v, kind="mergesort")
    if n < 2 * k:
        return np.argsort(-v, kind="mergesort")[:k]
    thresh = np.partition(v, n - k)[n - k]
    greater = 0
    for i in range(n):
        if v[i] > thresh:
            greater += 1
    ties_left = k - greater
    idx = np.empty(k, dtype=np.int64)
    c = 0
    for i in range(n):
        if v[i] > thresh or (v[i] == thresh and ties_left > 0):
            idx[c] = i
            c += 1
            if v[i] == thresh:
                ties_left -= 1
    sub = v[idx]
    return idx[np.argsort(-sub, kind="mergesort")]


@njit(nogil=True, cache=True)
def _idf_pair_scores(
    qm: np.ndarray,
    quf: np.ndarray,
    qun: np.ndarray,
    qef: np.ndarray,
    qen: np.ndarray,
    quf_pure: np.ndarray,
    q_zf_sq: float,
    qp: float,
    rm: np.ndarray,
    ri: np.ndarray,
    rp: float,
    idf_f: np.ndarray,
    idf_n: np.ndarray,
    idf_bin_da: float,
    idf_p: float,
    idf_max_f: float,
    idf_max_n: float,
    mode_code: int,
    tol_da: float,
    tol_ppm: float,
    pi: np.ndarray,
    pj: np.ndarray,
    pw: np.ndarray,
    p_kind: np.ndarray,
    used_q: np.ndarray,
    used_r: np.ndarray,
) -> tuple[float, float, float, float, int]:
    """Compute exact IDF-weighted similarities between query spectrum q and reference spectrum r:
      1. idf_modcos: 1-to-1 greedy IDF-weighted modified cosine (direct uses IDF_frag^p, shifted uses IDF_nl^p,
         bounded in [0, 1] by joint norm Z = sqrt(sum max(uf, un)^2)).
      2. idf_ent: IDF-weighted Li-2021 spectral entropy similarity over the same 1-to-1 matching (in [0, 1]).
      3. idf_frag_cos: pure direct-fragment IDF-cosine (using pure fragment-only norms, in [0, 1]).
      4. idf_frag_tversky: asymmetric direct-fragment containment similarity (sum u_q_f * u_r_f / min(||u_q_f||^2, ||u_r_f||^2),
         capped at 1.0 — ideal for large glycoside matching its smaller aglycone!).
      5. matched: number of 1-to-1 matched peaks.
    """
    nq = len(qm)
    nr = len(rm)
    if nq == 0 or nr == 0:
        return 0.0, 0.0, 0.0, 0.0, 0

    ruf = np.empty(nr, dtype=np.float64)
    run = np.empty(nr, dtype=np.float64)
    rg = np.empty(nr, dtype=np.float64)
    r_gmin = np.empty(nr, dtype=np.float64)
    rz2 = 0.0
    for j in range(nr):
        mz = rm[j]
        it = ri[j]
        bw = np.sqrt(it) if mode_code == 0 else ((it ** 0.35) * np.sqrt(mz * 0.01))
        gf = _lookup_idf_pow(mz, idf_f, idf_bin_da, idf_p, idf_max_f)
        gn = _lookup_idf_pow(rp - mz, idf_n, idf_bin_da, idf_p, idf_max_n)
        g_min = gf if gf <= gn else gn
        rg[j] = gf
        r_gmin[j] = g_min
        vf = bw * gf
        vn = bw * g_min
        ruf[j] = vf
        run[j] = vn
        rz2 += vf * vf
    if rz2 <= 0.0:
        return 0.0, 0.0, 0.0, 0.0, 0
    inv_rz = 1.0 / np.sqrt(rz2)

    # Fragment-anchored IDF-weighted entropy probabilities (strictly sum to 1, zero df_nl=0 inflation!)
    re_raw = _entropy_weights(ri)
    ze_r = 0.0
    for j in range(nr):
        ze_r += re_raw[j] * rg[j]
    inv_zer = 1.0 / ze_r if ze_r > 0.0 else 0.0

    # Collect candidate pairs: kind=0 direct fragment, kind=1 shifted/NL
    n = 0
    j0 = 0
    for i in range(nq):
        mqi = qm[i]
        tol = tol_da
        pt = tol_ppm * mqi
        if pt > tol:
            tol = pt
        while j0 < nr and rm[j0] < mqi - tol:
            j0 += 1
        j = j0
        while j < nr and rm[j] <= mqi + tol:
            pi[n] = i
            pj[n] = j
            pw[n] = quf[i] * (ruf[j] * inv_rz)
            p_kind[n] = 0
            n += 1
            j += 1

    shift = qp - rp
    if abs(shift) > tol_da:
        j0 = 0
        for i in range(nq):
            mqi = qm[i]
            tol = tol_da
            pt = tol_ppm * mqi
            if pt > tol:
                tol = pt
            t = mqi - shift
            while j0 < nr and rm[j0] < t - tol:
                j0 += 1
            j = j0
            while j < nr and rm[j] <= t + tol:
                pi[n] = i
                pj[n] = j
                pw[n] = qun[i] * (run[j] * inv_rz)
                p_kind[n] = 1
                n += 1
                j += 1

    if n == 0:
        return 0.0, 0.0, 0.0, 0.0, 0

    order = np.argsort(-pw[:n], kind="mergesort")
    for i in range(nq):
        used_q[i] = False
    for j in range(nr):
        used_r[j] = False

    cos = 0.0
    ent = 0.0
    matched = 0
    frag_dot_raw = 0.0
    frag_cos_sum = 0.0

    for k_i in range(n):
        k = order[k_i]
        i = pi[k]
        j = pj[k]
        if used_q[i] or used_r[j]:
            continue
        used_q[i] = True
        used_r[j] = True
        cos += pw[k]
        if p_kind[k] == 0:
            a = qef[i]
            b = re_raw[j] * rg[j] * inv_zer
            frag_cos_sum += pw[k]
            frag_dot_raw += (quf_pure[i] * np.sqrt(q_zf_sq)) * ruf[j]
        else:
            a = qen[i]
            b = re_raw[j] * r_gmin[j] * inv_zer
        if a > 0.0 and b > 0.0:
            ent += (a + b) * np.log(a + b) - a * np.log(a) - b * np.log(b)
        matched += 1

    tversky = 0.0
    if frag_dot_raw > 0.0 and q_zf_sq > 0.0 and rz2 > 0.0:
        mn = q_zf_sq if q_zf_sq < rz2 else rz2
        mx = rz2 if q_zf_sq < rz2 else q_zf_sq
        denom = np.sqrt(mn * (0.25 * mx + 0.75 * mn))
        if denom > 0.0:
            tversky = frag_dot_raw / denom
            if tversky > 1.0:
                tversky = 1.0

    return cos, ent / np.log(4.0), frag_cos_sum, tversky, matched


@njit(nogil=True, cache=True)
def _search_dual_window(
    qm: np.ndarray,
    qi: np.ndarray,
    qp: float,
    qbins_f: np.ndarray,
    qw_f: np.ndarray,
    qbins_n: np.ndarray,
    qw_n: np.ndarray,
    lo_win: int,
    hi_win: int,
    visible: np.ndarray,
    f_off: np.ndarray,
    f_pos: np.ndarray,
    f_w: np.ndarray,
    n_off: np.ndarray,
    n_pos: np.ndarray,
    n_w: np.ndarray,
    pos_row: np.ndarray,
    prec: np.ndarray,
    lib_off: np.ndarray,
    lib_fm: np.ndarray,
    lib_fi: np.ndarray,
    idf_f: np.ndarray,
    idf_n: np.ndarray,
    idf_bin_da: float,
    idf_p: float,
    mode_code: int,
    k_exact_win: int,
    k_exact_wide: int,
    min_pre: float,
    tol_da: float,
    tol_ppm: float,
    loss_min: float,
):
    """Single inverted-index accumulation over ALL rows [0, N) of this polarity, then selects:
      - Top k_exact_win visible rows inside [lo_win, hi_win) (Arm A +-200 Da)
      - Top k_exact_wide visible rows across [0, N) (Arm B unrestricted)
    Takes their deduplicated union and runs exact IDF pair scoring ONCE!
    Returns (pos_arr, cos, ent, frag_cos, tversky, matched, in_win)."""
    n_all = len(pos_row)
    acc = np.zeros(n_all, dtype=np.float32)

    for b in range(len(qbins_f)):
        qb = qbins_f[b]
        s = f_off[qb]
        e = f_off[qb + 1]
        w = qw_f[b]
        for k in range(s, e):
            acc[f_pos[k]] += w * f_w[k]

    for b in range(len(qbins_n)):
        qb = qbins_n[b]
        s = n_off[qb]
        e = n_off[qb + 1]
        w = qw_n[b]
        for k in range(s, e):
            acc[n_pos[k]] += w * n_w[k]

    # Collect candidates above min_pre in [lo_win, hi_win) and across [0, n_all)
    cnt_w = 0
    cnt_a = 0
    for p in range(n_all):
        if acc[p] >= min_pre and visible[p]:
            cnt_a += 1
            if lo_win <= p < hi_win:
                cnt_w += 1

    if cnt_a == 0:
        e_i = np.empty(0, dtype=np.int64)
        e_f = np.empty(0, dtype=np.float32)
        e_m = np.empty(0, dtype=np.int16)
        e_b = np.empty(0, dtype=np.bool_)
        return e_i, e_f, e_f, e_f, e_f, e_m, e_b

    cand_a = np.empty(cnt_a, dtype=np.int64)
    val_a = np.empty(cnt_a, dtype=np.float32)
    cand_w = np.empty(cnt_w, dtype=np.int64)
    val_w = np.empty(cnt_w, dtype=np.float32)
    ca = 0
    cw = 0
    for p in range(n_all):
        v = acc[p]
        if v >= min_pre and visible[p]:
            cand_a[ca] = p
            val_a[ca] = v
            ca += 1
            if lo_win <= p < hi_win:
                cand_w[cw] = p
                val_w[cw] = v
                cw += 1

    if cnt_w > k_exact_win:
        ow = _stable_top_f32(val_w, k_exact_win)
        cand_w = cand_w[ow]
    if cnt_a > k_exact_wide:
        oa = _stable_top_f32(val_a, k_exact_wide)
        cand_a = cand_a[oa]

    # Deduplicated union of cand_w and cand_a using acc sign-flip trick (fast, O(len))
    # We mark chosen positions in a small boolean reuse? No, acc is already allocated! Set acc[p] = -1.0!
    n_u_max = len(cand_w) + len(cand_a)
    cand_u = np.empty(n_u_max, dtype=np.int64)
    nu = 0
    for i in range(len(cand_w)):
        p = cand_w[i]
        if acc[p] >= 0.0:
            acc[p] = -1.0
            cand_u[nu] = p
            nu += 1
    for i in range(len(cand_a)):
        p = cand_a[i]
        if acc[p] >= 0.0:
            acc[p] = -1.0
            cand_u[nu] = p
            nu += 1
    cand_u = cand_u[:nu]

    # Precompute query IDF vectors once
    nq = len(qm)
    idf_max_f = float(idf_f[-1]) ** idf_p if idf_p > 0.0 else 1.0
    idf_max_n = float(idf_n[-1]) ** idf_p if idf_p > 0.0 else 1.0

    quf = np.empty(nq, dtype=np.float64)
    qun = np.empty(nq, dtype=np.float64)
    qg = np.empty(nq, dtype=np.float64)
    q_gmin = np.empty(nq, dtype=np.float64)
    qz2 = 0.0
    for i in range(nq):
        mz = qm[i]
        it = qi[i]
        bw = np.sqrt(it) if mode_code == 0 else ((it ** 0.35) * np.sqrt(mz * 0.01))
        gf = _lookup_idf_pow(mz, idf_f, idf_bin_da, idf_p, idf_max_f)
        gn = _lookup_idf_pow(qp - mz, idf_n, idf_bin_da, idf_p, idf_max_n)
        g_min = gf if gf <= gn else gn
        qg[i] = gf
        q_gmin[i] = g_min
        vf = bw * gf
        vn = bw * g_min
        quf[i] = vf
        qun[i] = vn
        qz2 += vf * vf

    inv_qz = 1.0 / np.sqrt(qz2) if qz2 > 0.0 else 0.0
    qzf2 = qz2
    quf_pure = np.empty(nq, dtype=np.float64)
    for i in range(nq):
        quf[i] *= inv_qz
        qun[i] *= inv_qz
        quf_pure[i] = quf[i]

    qe_raw = _entropy_weights(qi)
    ze_q = 0.0
    for i in range(nq):
        ze_q += qe_raw[i] * qg[i]
    inv_zeq = 1.0 / ze_q if ze_q > 0.0 else 0.0
    qef = np.empty(nq, dtype=np.float64)
    qen = np.empty(nq, dtype=np.float64)
    for i in range(nq):
        qef[i] = qe_raw[i] * qg[i] * inv_zeq
        qen[i] = qe_raw[i] * q_gmin[i] * inv_zeq

    # Allocate scratch buffers sized to max candidate peak count
    maxr = 1
    for u in range(nu):
        p = cand_u[u]
        r = pos_row[p]
        a = lib_off[r]
        b = lib_off[r + 1]
        cut = prec[p] - loss_min
        end = a
        while end < b and lib_fm[end] < cut:
            end += 1
        cnt = end - a
        if cnt > maxr:
            maxr = cnt

    buf_len = 2 * nq * maxr + 1
    pi = np.empty(buf_len, dtype=np.int64)
    pj = np.empty(buf_len, dtype=np.int64)
    pw = np.empty(buf_len, dtype=np.float64)
    p_kind = np.empty(buf_len, dtype=np.int8)
    used_q = np.zeros(nq, dtype=np.bool_)
    used_r = np.zeros(maxr, dtype=np.bool_)

    out_cos = np.empty(nu, dtype=np.float32)
    out_ent = np.empty(nu, dtype=np.float32)
    out_fcos = np.empty(nu, dtype=np.float32)
    out_tv = np.empty(nu, dtype=np.float32)
    out_m = np.empty(nu, dtype=np.int16)
    out_inwin = np.empty(nu, dtype=np.bool_)

    for u in range(nu):
        p = cand_u[u]
        r = pos_row[p]
        a = lib_off[r]
        b = lib_off[r + 1]
        cut = prec[p] - loss_min
        end = a
        while end < b and lib_fm[end] < cut:
            end += 1
        out_inwin[u] = (lo_win <= p < hi_win)
        if end <= a:
            out_cos[u] = 0.0
            out_ent[u] = 0.0
            out_fcos[u] = 0.0
            out_tv[u] = 0.0
            out_m[u] = 0
            continue
        cs, en, fc, tv, mt = _idf_pair_scores(
            qm, quf, qun, qef, qen, quf_pure, qzf2, qp,
            lib_fm[a:end], lib_fi[a:end], prec[p],
            idf_f, idf_n, idf_bin_da, idf_p, idf_max_f, idf_max_n,
            mode_code, tol_da, tol_ppm,
            pi, pj, pw, p_kind, used_q, used_r,
        )
        out_cos[u] = np.float32(cs)
        out_ent[u] = np.float32(en)
        out_fcos[u] = np.float32(fc)
        out_tv[u] = np.float32(tv)
        out_m[u] = np.int16(mt)

    return cand_u, out_cos, out_ent, out_fcos, out_tv, out_m, out_inwin


# --------------------------------------------------------------------------- Unified Reference Corpus

class UnifiedRefCorpus:
    """Loads Pool A (`Reference` from combined.parquet) + Pool B (`metasci_clean` + `extlib_gapfill_0iso`)
    into one unified contiguous peak store with exact molecule_key, ik14, pool_id, and orig_ref_pos."""

    def __init__(self, *, include_pool_b: bool = True, log=print) -> None:
        t0 = time.time()
        ref = Reference(INPUTS / "isomer_rank" / "reference")
        self.ref = ref

        # Map Pool A ref keys -> ik14 via ref_structs_v1.parquet
        rs = pq.read_table(INPUTS / "orth_anacross" / "ref_structs_v1.parquet", columns=["key", "ik14", "smiles"]).to_pandas()
        key_to_ik14 = dict(zip(rs["key"].astype(str), rs["ik14"].fillna("").astype(str)))
        key_to_smi = dict(zip(rs["key"].astype(str), rs["smiles"].fillna("").astype(str)))

        e180_only = set(
            np.load(INPUTS / "isomer_rank" / "e180_only_keys.npy", allow_pickle=True).astype(str).tolist()
        )

        # Build unified key table (Pool A keys first, then any new Pool B keys)
        mol_keys: list[str] = [k.decode() for k in ref.keys]
        mol_ik14: list[str] = [key_to_ik14.get(k, k[:14]) for k in mol_keys]
        mol_smiles: list[str] = [key_to_smi.get(k, "") for k in mol_keys]
        mol_is_e180: list[bool] = [k in e180_only for k in mol_keys]
        key_to_code: dict[str, int] = {k: i for i, k in enumerate(mol_keys)}

        # Pool A usable monomer spectra
        ok_a, sign_a, shift_a = A.monomer_adducts(ref.adducts)
        code_a = np.asarray(ref.spectrum_adduct, dtype=np.int64)
        starts_a = np.asarray(ref.spectrum_peak_starts, dtype=np.int64)
        prec_a = np.asarray(ref.spectrum_precursor_mz, dtype=np.float64)
        sk_a = np.asarray(ref.spectrum_key, dtype=np.int32)
        has_pk_a = np.diff(starts_a) > 0
        usable_a = ok_a[code_a] & (sign_a[code_a] != 0) & has_pk_a & np.isfinite(prec_a) & (prec_a > 0.0)
        idx_a = np.flatnonzero(usable_a)

        # Keep Pool A raw arrays (zero-copy mmap!) and only concatenate Pool B spectra at the end!
        # Wait: Pool A usable rows are a subset of ref.n (~1.906M of 2.236M).
        # To avoid copying 1.8 GB of Pool A peaks, we keep ref.peak_mz + Pool B peaks concatenated ONLY if include_pool_b,
        # OR simply use ref's 112M peaks + 2M Pool B peaks as float64 (1.83 GB) or float32 (0.91 GB)!
        # Let's use float64 for exact parity with analogue.py (only 1.83 GB out of 44 GB RAM, takes ~0.7s).
        fm_a = np.asarray(ref.peak_mz, dtype=np.float64)
        fi_a = np.asarray(ref.peak_intensity, dtype=np.float64)

        # All Pool A rows (including unusable kept at original index so lib_off == starts_a!)
        n_a = int(ref.n)
        spec_pol_list = [np.where(usable_a, sign_a[code_a], 0).astype(np.int8)]
        spec_prec_list = [prec_a]
        spec_mass_list = [(prec_a - shift_a[code_a]).astype(np.float64)]
        spec_mol_list = [sk_a]
        spec_pool_list = [np.zeros(n_a, dtype=np.int8)]  # 0 = Pool A (combined)
        spec_refpos_list = [np.arange(n_a, dtype=np.int64)]

        extra_mzs: list[np.ndarray] = []
        extra_its: list[np.ndarray] = []
        extra_lens: list[int] = []

        if include_pool_b:
            for pool_id, p_path in (
                (1, INPUTS / "track1_w9g_metasci_timstof" / "metasci_clean.parquet"),
                (2, INPUTS / "w14_t27_extlib_gapfill" / "extlib_gapfill_0iso.parquet"),
            ):
                df_b = pq.read_table(
                    p_path,
                    columns=[
                        "molecule_key", "inchikey14", "normalized_smiles",
                        "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities",
                    ],
                ).to_pandas()
                b_pol = []
                b_prec = []
                b_mass = []
                b_mol = []
                for row in df_b.itertuples(index=False):
                    ad = norm_adduct(str(row.adduct or "")) or str(row.adduct or "").strip()
                    z, nm, sh = ADDUCTS.get(ad, (0, 0, 0.0))
                    pr = float(row.precursor_mz) if row.precursor_mz is not None else float("nan")
                    if nm != 1 or abs(z) != 1 or not np.isfinite(pr) or pr <= 0.0:
                        continue
                    if row.ms2_mzs is None or len(row.ms2_mzs) == 0:
                        continue
                    m = np.asarray(row.ms2_mzs, dtype=np.float64)
                    it = np.asarray(row.ms2_normalized_intensities, dtype=np.float64)
                    ok = np.isfinite(m) & np.isfinite(it) & (m > 0.0) & (it > 0.0)
                    m, it = m[ok], it[ok]
                    if len(m) == 0:
                        continue
                    if len(m) > 1 and np.any(m[1:] < m[:-1]):
                        o = np.argsort(m, kind="mergesort")
                        m, it = m[o], it[o]
                    mx = float(it.max())
                    if mx > 0.0:
                        it = it / mx
                    mk = str(row.molecule_key or "")
                    ik = str(row.inchikey14 or mk)[:14]
                    smi = str(row.normalized_smiles or "")
                    if not mk or not smi:
                        continue
                    mc = key_to_code.get(mk)
                    if mc is None:
                        mc = len(mol_keys)
                        key_to_code[mk] = mc
                        mol_keys.append(mk)
                        mol_ik14.append(ik)
                        mol_smiles.append(smi)
                        mol_is_e180.append(False)
                    b_pol.append(1 if z > 0 else -1)
                    b_prec.append(pr)
                    b_mass.append(pr - sh)
                    b_mol.append(mc)
                    extra_mzs.append(m)
                    extra_its.append(it)
                    extra_lens.append(len(m))
                nb = len(b_pol)
                spec_pol_list.append(np.asarray(b_pol, dtype=np.int8))
                spec_prec_list.append(np.asarray(b_prec, dtype=np.float64))
                spec_mass_list.append(np.asarray(b_mass, dtype=np.float64))
                spec_mol_list.append(np.asarray(b_mol, dtype=np.int32))
                spec_pool_list.append(np.full(nb, pool_id, dtype=np.int8))
                spec_refpos_list.append(np.full(nb, -1, dtype=np.int64))

        self.spec_pol = np.concatenate(spec_pol_list)
        self.spec_prec = np.concatenate(spec_prec_list)
        self.spec_mass = np.concatenate(spec_mass_list)
        self.spec_mol = np.concatenate(spec_mol_list)
        self.spec_pool = np.concatenate(spec_pool_list)
        self.spec_refpos = np.concatenate(spec_refpos_list)

        if extra_lens:
            b_starts = starts_a[-1] + np.cumsum(np.asarray(extra_lens, dtype=np.int64))
            self.lib_off = np.concatenate([starts_a, b_starts])
            self.lib_fm = np.concatenate([fm_a, np.concatenate(extra_mzs)])
            self.lib_fi = np.concatenate([fi_a, np.concatenate(extra_its)])
        else:
            self.lib_off = starts_a
            self.lib_fm = fm_a
            self.lib_fi = fi_a

        self.mol_keys = np.array(mol_keys, dtype=object)
        self.mol_ik14 = np.array(mol_ik14, dtype=object)
        self.mol_smiles = np.array(mol_smiles, dtype=object)
        self.mol_is_e180 = np.array(mol_is_e180, dtype=bool)
        self.key_to_code = key_to_code
        # Map ik14 -> list of mol_codes (for airtight hide_keys masking on Pool B!)
        self.ik14_to_codes: dict[str, list[int]] = {}
        for i, ik in enumerate(mol_ik14):
            if ik:
                self.ik14_to_codes.setdefault(ik, []).append(i)

        log(
            f"[corpus] total_specs={len(self.spec_pol):,} "
            f"(usable_pos={(self.spec_pol>0).sum():,}, usable_neg={(self.spec_pol<0).sum():,}, "
            f"poolA={(self.spec_pool==0).sum():,}, metasci={(self.spec_pool==1).sum():,}, extlib={(self.spec_pool==2).sum():,}), "
            f"unique_keys={len(self.mol_keys):,}, peaks={len(self.lib_fm):,} in {time.time()-t0:.1f}s"
        )


# --------------------------------------------------------------------------- IDF-ModCos Polarity Index

class IDFModCosIndex:
    """Fast dual-window (+-200 Da AND unrestricted) IDF-weighted Modified-Cosine & Entropy index."""

    def __init__(
        self,
        corpus: UnifiedRefCorpus,
        idf_pos_f: np.ndarray,
        idf_pos_n: np.ndarray,
        idf_neg_f: np.ndarray,
        idf_neg_n: np.ndarray,
        *,
        idf_bin_da: float = 0.01,
        idf_p: float = 1.0,
        intensity_mode: str = "sqrt",
        window_da: float = 200.0,
        k_exact_win: int = 3000,
        k_exact_wide: int = 3000,
        min_pre: float = 0.04,
        log=print,
    ) -> None:
        t0 = time.time()
        self.corpus = corpus
        self.idf_bin_da = float(idf_bin_da)
        self.idf_p = float(idf_p)
        self.intensity_mode = intensity_mode
        self.mode_code = 0 if intensity_mode == "sqrt" else 1
        self.window_da = float(window_da)
        self.k_exact_win = int(k_exact_win)
        self.k_exact_wide = int(k_exact_wide)
        self.min_pre = float(min_pre)

        self.idf = {
            1: (np.ascontiguousarray(idf_pos_f, dtype=np.float32), np.ascontiguousarray(idf_pos_n, dtype=np.float32)),
            -1: (np.ascontiguousarray(idf_neg_f, dtype=np.float32), np.ascontiguousarray(idf_neg_n, dtype=np.float32)),
        }

        self.pol: dict[int, dict[str, Any]] = {}
        self.refpos_to_polpos = np.full(corpus.ref.n, -1, dtype=np.int64)
        self.refpos_to_sign = np.zeros(corpus.ref.n, dtype=np.int8)

        for sign in (1, -1):
            rows = np.flatnonzero(corpus.spec_pol == sign)
            mass = corpus.spec_mass[rows]
            o = np.argsort(mass, kind="stable")
            rows = rows[o].astype(np.int64)
            mass = mass[o].astype(np.float64)
            prec = corpus.spec_prec[rows].astype(np.float64)
            idf_f, idf_n = self.idf[sign]

            pos, fb, nb, fw, nw = _build_idf_prefilter_entries(
                rows, prec, corpus.lib_off, corpus.lib_fm, corpus.lib_fi,
                idf_f, idf_n, self.idf_bin_da, self.idf_p, self.mode_code,
                PREFILTER_PEAKS, BIN_DA, LOSS_MIN,
            )
            n_bins = int(max(fb.max(initial=0), nb.max(initial=0))) + 3
            f_off, f_pos, f_w = _by_bin_f32(fb, pos, fw, n_bins)
            n_off, n_pos, n_w = _by_bin_f32(nb, pos, nw, n_bins)

            # Map Pool A ref_pos -> polarity position
            rpos = corpus.spec_refpos[rows]
            is_a = rpos >= 0
            self.refpos_to_polpos[rpos[is_a]] = np.flatnonzero(is_a)
            self.refpos_to_sign[rpos[is_a]] = sign

            # Map mol_code -> Pool B positions (for fast Pool B hidden-key masking!)
            is_b = corpus.spec_pool[rows] > 0
            b_pos = np.flatnonzero(is_b)
            b_mols = corpus.spec_mol[rows[b_pos]]
            b_mol_to_pos: dict[int, list[int]] = {}
            for p_i, mc in zip(b_pos.tolist(), b_mols.tolist()):
                b_mol_to_pos.setdefault(mc, []).append(p_i)

            self.pol[sign] = {
                "rows": rows,
                "mass": mass,
                "prec": prec,
                "mol": corpus.spec_mol[rows],
                "pool": corpus.spec_pool[rows],
                "n_bins": n_bins,
                "f": (f_off, f_pos, f_w),
                "nl": (n_off, n_pos, n_w),
                "all_vis": np.ones(len(rows), dtype=np.bool_),
                "b_mol_to_pos": b_mol_to_pos,
            }

        log(
            f"[IDFIndex p={idf_p:.1f} mode={intensity_mode}] "
            f"pos={len(self.pol[1]['rows']):,}, neg={len(self.pol[-1]['rows']):,}, "
            f"built in {time.time()-t0:.1f}s"
        )

    def make_visible(
        self,
        hidden_refpos: np.ndarray | Sequence[int] | None = None,
        hidden_keys: Sequence[str] | set[str] | frozenset[str] | None = None,
    ) -> dict[int, np.ndarray]:
        """Exact leak-free visibility mask per polarity:
        - Hides exact Pool A `ref_pos` in `hidden_refpos`
        - Hides ALL Pool B spectra whose `molecule_key` or `ik14` is in `hidden_keys`."""
        has_rp = hidden_refpos is not None and len(hidden_refpos) > 0
        has_hk = hidden_keys is not None and len(hidden_keys) > 0
        if not has_rp and not has_hk:
            return {1: self.pol[1]["all_vis"], -1: self.pol[-1]["all_vis"]}

        out: dict[int, np.ndarray] = {}
        rp_arr = np.asarray(list(hidden_refpos), dtype=np.int64) if has_rp else np.empty(0, dtype=np.int64)

        hidden_codes: set[int] = set()
        if has_hk:
            for k in hidden_keys:
                c = self.corpus.key_to_code.get(k)
                if c is not None:
                    hidden_codes.add(c)
                for c2 in self.corpus.ik14_to_codes.get(k, ()):
                    hidden_codes.add(c2)

        for sign in (1, -1):
            p = self.pol[sign]
            m = np.ones(len(p["rows"]), dtype=np.bool_)
            if has_rp:
                sel = rp_arr[self.refpos_to_sign[rp_arr] == sign]
                if len(sel):
                    m[self.refpos_to_polpos[sel]] = False
            if hidden_codes:
                bm = p["b_mol_to_pos"]
                for mc in hidden_codes:
                    plist = bm.get(mc)
                    if plist:
                        m[plist] = False
            out[sign] = m
        return out

    def _query_bins(self, mz: np.ndarray, it: np.ndarray, prec: float, sign: int):
        idf_f, idf_n = self.idf[sign]
        idf_max_f = float(idf_f[-1]) ** self.idf_p if self.idf_p > 0.0 else 1.0
        idf_max_n = float(idf_n[-1]) ** self.idf_p if self.idf_p > 0.0 else 1.0

        bw = np.sqrt(it) if self.mode_code == 0 else ((it ** 0.35) * np.sqrt(mz * 0.01))
        if self.idf_p == 0.0:
            gf = np.ones_like(mz)
            gn = np.ones_like(mz)
        else:
            bf_i = np.floor(mz / self.idf_bin_da + 0.5).astype(np.int64)
            bn_i = np.floor((prec - mz) / self.idf_bin_da + 0.5).astype(np.int64)
            nf = len(idf_f)
            gf = np.where(bf_i < 0, 1.0, np.where(bf_i >= nf, idf_max_f, idf_f[np.clip(bf_i, 0, nf - 1)] ** self.idf_p))
            gn = np.where(bn_i < 0, 1.0, np.where(bn_i >= nf, idf_max_n, idf_n[np.clip(bn_i, 0, nf - 1)] ** self.idf_p))

        uf = bw * gf
        un = bw * np.minimum(gf, gn)
        z = float(np.sqrt(np.sum(uf * uf)))
        if z <= 0.0:
            e_i = np.empty(0, dtype=np.int64)
            e_f = np.empty(0, dtype=np.float32)
            return e_i, e_f, e_i, e_f

        keep = np.argsort(-uf, kind="stable")[:QUERY_PEAKS]
        mz_k = mz[keep]
        wf_k = (uf[keep] / z).astype(np.float32)
        wn_k = (un[keep] / z).astype(np.float32)

        spread = np.array([-1, 0, 1], dtype=np.int64)
        fb = (np.floor(mz_k / BIN_DA + 0.5).astype(np.int64)[:, None] + spread).ravel()
        fw = np.repeat(wf_k, 3)
        nb = (np.floor((prec - mz_k) / BIN_DA + 0.5).astype(np.int64)[:, None] + spread).ravel()
        nw = np.repeat(wn_k, 3)
        return fb, fw, nb, nw

    def search_one_spectrum(
        self,
        mz: np.ndarray,
        it: np.ndarray,
        prec: float,
        mass: float,
        sign: int,
        vis: dict[int, np.ndarray] | None = None,
        *,
        k_keep_win: int = 128,
        k_keep_wide: int = 128,
        min_matched: int = 2,
        rank_by: str = "cos",
    ) -> dict[str, np.ndarray]:
        """Search one query spectrum and return deduplicated top-K unique molecule keys for BOTH:
          - win (`+-window_da`, Arm A)
          - wide (unrestricted, Arm B)
        Each entry carries: mol_code, pool_id, cos, ent, frag_cos, tversky, matched, dm (q_mass - r_mass)."""
        keep_pk = mz < (prec - LOSS_MIN)
        if not keep_pk.any():
            return _empty_scan_result()
        qm = np.ascontiguousarray(mz[keep_pk], dtype=np.float64)
        qi = np.ascontiguousarray(it[keep_pk], dtype=np.float64)

        p = self.pol[sign]
        v = p["all_vis"] if vis is None else vis[sign]
        lo_win, hi_win = np.searchsorted(p["mass"], [mass - self.window_da, mass + self.window_da])
        fb, fw, nb, nw = self._query_bins(qm, qi, prec, sign)
        n_bins = p["n_bins"]
        fb_ok = (fb >= 0) & (fb < n_bins - 1)
        nb_ok = (nb >= 0) & (nb < n_bins - 1)
        idf_f, idf_n = self.idf[sign]

        pos, cos, ent, fcos, tv, matched, in_win = _search_dual_window(
            qm, qi, float(prec),
            fb[fb_ok], fw[fb_ok], nb[nb_ok], nw[nb_ok],
            int(lo_win), int(hi_win), v,
            *p["f"], *p["nl"],
            p["rows"], p["prec"],
            self.corpus.lib_off, self.corpus.lib_fm, self.corpus.lib_fi,
            idf_f, idf_n, self.idf_bin_da, self.idf_p, self.mode_code,
            self.k_exact_win, self.k_exact_wide, self.min_pre,
            TOL_DA, TOL_PPM, LOSS_MIN,
        )
        ok = matched >= min_matched
        if not ok.any():
            return _empty_scan_result()

        pos = pos[ok]
        cos = cos[ok]
        ent = ent[ok]
        fcos = fcos[ok]
        tv = tv[ok]
        matched = matched[ok]
        in_win = in_win[ok]

        mols = p["mol"][pos]
        pools = p["pool"][pos]
        dm = (float(mass) - p["mass"][pos]).astype(np.float32)

        def _dedup(mask: np.ndarray, score_vec: np.ndarray, k_keep: int):
            if not mask.any():
                return (
                    np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int8),
                    np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32),
                    np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32),
                    np.empty(0, dtype=np.int16), np.empty(0, dtype=np.float32),
                )
            ms = mols[mask]
            ps = pools[mask]
            cs = cos[mask]
            es = ent[mask]
            fs = fcos[mask]
            ts = tv[mask]
            mt = matched[mask]
            dms = dm[mask]
            sc = score_vec[mask]
            o = np.lexsort((ms, np.abs(dms), -sc))
            _, first = np.unique(ms[o], return_index=True)
            sel = o[np.sort(first)[:k_keep]]
            return ms[sel], ps[sel], cs[sel], es[sel], fs[sel], ts[sel], mt[sel], dms[sel]

        all_m = np.ones(len(pos), dtype=bool)
        tv_m = (matched >= 3) & (tv > 0.05)

        return {
            "win_cos": _dedup(in_win, cos, k_keep_win),
            "win_ent": _dedup(in_win, ent, k_keep_win),
            "wide_cos": _dedup(all_m, cos, k_keep_wide),
            "wide_ent": _dedup(all_m, ent, k_keep_wide),
            "wide_tv": _dedup(tv_m, tv, 64),
        }


def _empty_scan_result() -> dict[str, tuple]:
    e = (
        np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int8),
        np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32),
        np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32),
        np.empty(0, dtype=np.int16), np.empty(0, dtype=np.float32),
    )
    return {"win_cos": e, "win_ent": e, "wide_cos": e, "wide_ent": e, "wide_tv": e}


def pack_scan_results(
    q_indices: np.ndarray,
    results: list[dict[str, tuple]],
    out_path: Path | None = None,
) -> dict[str, np.ndarray]:
    """Pack per-scan retrieval results into compact CSR numpy arrays (and optionally save .npz)."""
    packed: dict[str, np.ndarray] = {"q_idx": np.asarray(q_indices, dtype=np.int32)}
    fields = ("mol", "pool", "cos", "ent", "fcos", "tv", "matched", "dm")
    dtypes = (np.int32, np.int8, np.float32, np.float32, np.float32, np.float32, np.int16, np.float32)
    for branch in ("win_cos", "win_ent", "wide_cos", "wide_ent", "wide_tv"):
        lens = np.array([len(r[branch][0]) for r in results], dtype=np.int64)
        ptr = np.empty(len(lens) + 1, dtype=np.int64)
        ptr[0] = 0
        np.cumsum(lens, out=ptr[1:])
        packed[f"{branch}__ptr"] = ptr
        total = int(ptr[-1])
        for fi, (fname, dt) in enumerate(zip(fields, dtypes)):
            if total > 0:
                packed[f"{branch}__{fname}"] = np.concatenate([r[branch][fi] for r in results]).astype(dt, copy=False)
            else:
                packed[f"{branch}__{fname}"] = np.empty(0, dtype=dt)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path, **packed)
    return packed


def retrieve_for_queries(
    index: IDFModCosIndex,
    q_meta: pd.DataFrame,
    mz_list: list[np.ndarray],
    it_list: list[np.ndarray],
    q_indices: np.ndarray,
    hides_pos: Mapping[tuple[str, str], Sequence[int] | np.ndarray],
    hides_keys: Mapping[tuple[str, str], frozenset[str] | set[str]],
    *,
    k_keep_win: int = 96,
    k_keep_wide: int = 96,
    min_matched: int = 2,
    threads: int = 6,
) -> dict[str, np.ndarray]:
    """Run leak-free parallel retrieval for all specified query scan indices (grouped by molecule
    so visibility masks are built ONCE per molecule!)."""
    # Group q_indices by (dataset, molecule_id)
    ds_col = q_meta["dataset"].astype(str).to_numpy()
    mid_col = q_meta["molecule_id"].astype(str).to_numpy()
    prec_col = q_meta["precursor_mz"].to_numpy(dtype=np.float64)
    mass_col = q_meta["neutral_mass"].to_numpy(dtype=np.float64)
    pol_col = q_meta["polarity"].to_numpy(dtype=np.int8)

    mol_to_positions: dict[tuple[str, str], list[int]] = {}
    for pos_in_batch, qi in enumerate(q_indices.tolist()):
        dm = (ds_col[qi], mid_col[qi])
        mol_to_positions.setdefault(dm, []).append(pos_in_batch)

    # Warm up Numba JIT on 1 scan before threading
    if len(q_indices) > 0:
        q0 = int(q_indices[0])
        index.search_one_spectrum(
            mz_list[q0], it_list[q0], float(prec_col[q0]), float(mass_col[q0]), int(pol_col[q0]),
            k_keep_win=k_keep_win, k_keep_wide=k_keep_wide, min_matched=min_matched,
        )

    out_results: list[dict[str, tuple] | None] = [None] * len(q_indices)
    mol_items = list(mol_to_positions.items())

    def _run_mol(item: tuple[tuple[str, str], list[int]]) -> list[tuple[int, dict[str, tuple]]]:
        dm, pos_list = item
        vis = index.make_visible(hides_pos.get(dm), hides_keys.get(dm))
        res_m = []
        for pos_b in pos_list:
            qi = int(q_indices[pos_b])
            r = index.search_one_spectrum(
                mz_list[qi], it_list[qi],
                float(prec_col[qi]), float(mass_col[qi]), int(pol_col[qi]),
                vis=vis, k_keep_win=k_keep_win, k_keep_wide=k_keep_wide, min_matched=min_matched,
            )
            res_m.append((pos_b, r))
        return res_m

    if threads > 1 and len(mol_items) > 1:
        with ThreadPoolExecutor(max_workers=threads) as ex:
            for chunk in ex.map(_run_mol, mol_items):
                for pos_b, r in chunk:
                    out_results[pos_b] = r
    else:
        for item in mol_items:
            for pos_b, r in _run_mol(item):
                out_results[pos_b] = r

    return pack_scan_results(q_indices, out_results)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- Query Loader (dev04 only, 0 CASMI!)

DEV_DATASET_HASHES: dict[str, str] = {
    "enveda_natural_products": "3a087f5cd97bb869",
    "timsbench_plant_standards": "8b1bbda511116c24",
    "public_natural_products": "f242d50756e10c63",
    "gnps_timstof_stress": "39e5eb4ccb6b1cca",
}


def load_dev04_queries(log=print) -> tuple[pd.DataFrame, list[np.ndarray], list[np.ndarray]]:
    """Load ALL usable dev04 query spectra (`up_to_3` AND `up_to_16`, with repaired timsbench up_to_16
    adducts via acquisitions.parquet!). Strictly DEV_DATASETS folds 0-4 only; ZERO CASMI / sealed_1_3."""
    from pipeline.evaluation import dev04_cube as DC

    t0 = time.time()
    mols = pq.read_table(INPUTS / "dev04_cube" / "molecules.parquet").to_pandas()
    DC.assert_no_casmi(mols["dataset"].unique().tolist())
    dev = mols[mols["is_dev04"].astype(bool)].copy()

    # Load timsbench acquisitions repair map
    tb_dir = INPUTS / "evaluation" / "timsbench_plant_standards" / DEV_DATASET_HASHES["timsbench_plant_standards"]
    tb_acq = pq.read_table(tb_dir / "acquisitions.parquet", columns=["spectrum_id", "query_adduct"]).to_pandas()
    tb_sid_to_ad = dict(zip(tb_acq["spectrum_id"].astype(str), tb_acq["query_adduct"].astype(str)))

    meta_rows: list[dict[str, Any]] = []
    mz_list: list[np.ndarray] = []
    it_list: list[np.ndarray] = []

    for tier in ("up_to_3", "up_to_16"):
        for ds in DC.DEV_DATASETS:
            DC.assert_no_casmi([ds])
            mids = set(dev.loc[dev["dataset"] == ds, "molecule_id"].astype(str).tolist())
            if tier == "up_to_3":
                sp_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
                cols = ["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
            else:
                sp_path = INPUTS / "evaluation" / ds / DEV_DATASET_HASHES[ds] / "queries" / "up_to_16_spectra.parquet"
                cols = ["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
                if ds == "timsbench_plant_standards":
                    cols = ["molecule_id", "spectrum_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
            tbl = pq.read_table(sp_path, columns=cols, filters=[("molecule_id", "in", sorted(mids))]).to_pandas()

            for idx_in_ds, row in enumerate(tbl.itertuples(index=False)):
                mid = str(row.molecule_id)
                if mid not in mids:
                    continue
                if tier == "up_to_16" and ds == "timsbench_plant_standards":
                    ad_raw = tb_sid_to_ad.get(str(row.spectrum_id), str(row.adduct or ""))
                else:
                    ad_raw = str(row.adduct) if row.adduct is not None else ""
                ad = norm_adduct(ad_raw) or ad_raw.strip()
                z, n_m, shift = ADDUCTS.get(ad, (0, 0, 0.0))
                usable_mono = (n_m == 1) and (abs(z) == 1)
                pol = int(np.sign(z)) if z != 0 else 0
                prec = float(row.precursor_mz) if row.precursor_mz is not None else float("nan")
                nmass = (prec - shift) if (usable_mono and np.isfinite(prec)) else float("nan")

                mzs = np.asarray(row.ms2_mzs if row.ms2_mzs is not None else [], dtype=np.float64)
                its = np.asarray(row.ms2_normalized_intensities if row.ms2_normalized_intensities is not None else [], dtype=np.float64)
                ok = np.isfinite(mzs) & np.isfinite(its) & (mzs > 0.0) & (its > 0.0)
                mzs, its = mzs[ok], its[ok]
                if len(mzs) > 1 and np.any(mzs[1:] < mzs[:-1]):
                    o = np.argsort(mzs, kind="mergesort")
                    mzs, its = mzs[o], its[o]
                if len(mzs) > 0:
                    mx = float(its.max())
                    if mx > 0.0:
                        its = its / mx

                meta_rows.append(
                    {
                        "query_idx": len(meta_rows),
                        "tier": tier,
                        "dataset": ds,
                        "molecule_id": mid,
                        "adduct": ad,
                        "polarity": np.int8(pol),
                        "precursor_mz": float(prec),
                        "neutral_mass": float(nmass),
                        "n_peaks": int(len(mzs)),
                        "usable_monomer": bool(usable_mono and np.isfinite(prec) and len(mzs) > 0),
                    }
                )
                mz_list.append(mzs)
                it_list.append(its)

    q_meta = pd.DataFrame(meta_rows)
    log(
        f"[queries] loaded {len(q_meta):,} dev04 scans "
        f"(usable u3={int(((q_meta['tier']=='up_to_3') & q_meta['usable_monomer']).sum()):,}, "
        f"u16={int(((q_meta['tier']=='up_to_16') & q_meta['usable_monomer']).sum()):,}) in {time.time()-t0:.1f}s"
    )
    return q_meta, mz_list, it_list


def benchmark_200() -> None:
    """Quick speed & chemistry sanity test on 200 Enveda up_to_3 scans."""
    t0 = time.time()
    idf_z = np.load(WORK_DIR / "idf_tables.npz")
    corpus = UnifiedRefCorpus(include_pool_b=True)
    idx = IDFModCosIndex(
        corpus,
        idf_z["pos_frag_idf_01"], idf_z["pos_nl_idf_01"],
        idf_z["neg_frag_idf_01"], idf_z["neg_nl_idf_01"],
        idf_bin_da=0.01, idf_p=1.0, intensity_mode="sqrt",
        k_exact_win=2500, k_exact_wide=2500, min_pre=0.04,
    )
    q_meta, mz_list, it_list = load_dev04_queries()
    env_u3 = np.flatnonzero((q_meta["tier"] == "up_to_3") & (q_meta["dataset"] == "enveda_natural_products") & q_meta["usable_monomer"])[:200]

    # Warm up Numba JIT on 1 spectrum
    q0 = int(env_u3[0])
    idx.search_one_spectrum(mz_list[q0], it_list[q0], float(q_meta["precursor_mz"].iloc[q0]), float(q_meta["neutral_mass"].iloc[q0]), int(q_meta["polarity"].iloc[q0]))

    def _run_q(qi: int):
        return idx.search_one_spectrum(
            mz_list[qi], it_list[qi],
            float(q_meta["precursor_mz"].iloc[qi]),
            float(q_meta["neutral_mass"].iloc[qi]),
            int(q_meta["polarity"].iloc[qi]),
        )

    t1 = time.time()
    with ThreadPoolExecutor(max_workers=6) as ex:
        outs = list(ex.map(_run_q, [int(x) for x in env_u3]))
    dt = time.time() - t1
    n_win = [len(o["win_cos"][0]) for o in outs]
    n_wide = [len(o["wide_cos"][0]) for o in outs]
    top_cos_w = [float(o["win_cos"][2][0]) for o in outs if len(o["win_cos"][2]) > 0]
    top_cos_a = [float(o["wide_cos"][2][0]) for o in outs if len(o["wide_cos"][2]) > 0]
    n_pool_b_hits = sum(int((o["win_cos"][1] > 0).sum()) for o in outs)
    n_wide_far = sum(int((np.abs(o["wide_cos"][7][:16]) > 200.0).sum()) for o in outs)
    print(
        f"[bench 200 env scans, 6 threads] {dt:.2f}s ({dt/len(env_u3)*1000:.1f} ms/scan -> est 4,440 S_sel u3 = {dt/len(env_u3)*4440:.0f}s, "
        f"19,659 all u3+u16 = {dt/len(env_u3)*19659:.0f}s)\n"
        f"  median_win_mols={np.median(n_win):.0f}, median_wide_mols={np.median(n_wide):.0f}, "
        f"median_top_cos(win)={np.median(top_cos_w):.3f}, median_top_cos(wide)={np.median(top_cos_a):.3f}, "
        f"PoolB_hits={n_pool_b_hits}, wide_top16_beyond_200Da={n_wide_far}",
        flush=True,
    )


if __name__ == "__main__":
    benchmark_200()
