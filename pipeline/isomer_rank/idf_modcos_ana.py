"""Default-OFF production scorer for Wave 18B Class 2A Experiment 3 (`IDF-ModCos-Ana`).

Zero-GPU, zero-neural-weight diagnostic-peak IDF-weighted Modified-Cosine & Modified-Entropy
analogue retrieval paired with stereo-free Count-Morgan r=3 + binary Morgan r=3 +
TopologicalTorsion affinity (`U2`), exact 1-/2-step biosynthetic `ΔFormula` shift verification
(`U3`), and weighted `LogSumExp` multi-scan pooling (`U4`), blended under the exact per-molecule
variance lock (`stdR == 1.0`, `0%` prior shrinkage, `raw` mode, singleton formula groups
abstaining).

`apply_mode_idf_modcos_ana` is called by `pipeline/isomer_rank/fusion.py:finalize_and_write_mode`
after `F7-AnaCross` and before `batch_delta_net` and final ordering, ONLY when
`idf_modcos_tables` is set, `idf_modcos_weight > 0.0`, and `mode_reference is not None`
(strictly OFF in `nolib` mode).

Strict invariants:
  - Zero imports from `pipeline.results.*` and zero `torch` dependency (safe for offline Kaggle).
  - Exact `P3 blind == 0.0` (0 usable peaks -> exact 0.0 abstention).
  - Exact `P3 stereo == 0.0` (all fingerprints, formulas, and IK14 exclusion keys computed strictly
    after `Chem.RemoveStereochemistry`).
  - Molecule-independent fixed calibration constants (`GSTD_SQRT`, `GSTD_MZ05`, `GSTD_HYB`), so
    a molecule's potential never depends on batch size or sibling molecules.
  - Strict cross-set exclusion: no shortlisted candidate key or stereo-free IK14 of a molecule can
    ever serve as its own retrieved analogue.
"""
from __future__ import annotations

import hashlib
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pyarrow.parquet as pq

from clean.adducts import ADDUCTS, norm_adduct
from pipeline.formula import rules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.isomer_rank import analogue as A

VERSION = "idf_modcos_ana_prod/v1"
CACHE_KEY = "idf_modcos_ana"

# Locked physical & scoring hyperparameters (selected strictly on S_sel)
IDF_POWER = 0.50
IDF_FRAG_CAP = 5.5
IDF_NL_UBIQ_CUTOFF = 2.2
WINDOW_DA = 200.0
LOSS_MIN = float(A.LOSS_MIN)  # 17.0 Da
BIN_DA = 0.01
PREFILTER_PEAKS = 40
QUERY_PEAKS = 60
K_EXACT_WIN = 2500
MIN_PREFILTER = 0.04
TOL_DA = 0.010
TOL_PPM = 15e-6
MIN_MATCHED = 4
K_ANALOGUES = 12
SOFT_TAU = 0.08
SCAN_LSE_TAU = 0.05
BETA_DF = (0.0, 1.5, 0.4)  # (deltaF=0, 1-step biosyn, 2-step biosyn)
FP_WEIGHTS = (0.25, 0.55, 0.20)  # (binary m3, count cm3, count ctt)

# Frozen global within-formula spread constants (label-free unconditional spread on dev04 noref)
# Ensures 100% molecule-independent scoring (zero batch-size coupling!)
GSTD_SQRT = 0.07254
GSTD_MZ05 = 0.07350
GSTD_HYB = 0.99773

VALID_MODES = ("armC_sqrt_mz", "sqrt", "mz05", "armC_sqrt_mz_keep1")


def apply_keep1_projection(
    score_base: np.ndarray,
    score_cand: np.ndarray,
    formula_rank: np.ndarray,
    row_order: np.ndarray | None = None,
    eps: float = 1e-4,
) -> tuple[np.ndarray, bool]:
    """Lock Rank 1 of `score_base` while strictly preserving `score_cand` ordering across Ranks 2..N.

    Tie-breaks match `pipeline.isomer_rank.score.order`: descending score, ascending `formula_rank`,
    ascending original row order. Rank 1 keeps its exact `score_base` value; non-leader rows below
    `s_lead - eff_eps` keep their exact `score_cand` value; any non-leader row exceeding
    `s_lead - eff_eps` is strictly monotonically compressed into `(s_lead - eff_eps, s_lead)`.
    Returns `(projected_scores, was_capped)`.
    """
    sb = np.asarray(score_base, dtype=np.float64)
    sc = np.asarray(score_cand, dtype=np.float64)
    n = len(sb)
    if n < 2:
        return sb.copy(), False
    fr = np.asarray(formula_rank, dtype=np.int64)
    ro = np.arange(n, dtype=np.int64) if row_order is None else np.asarray(row_order, dtype=np.int64)
    sb_sort = np.where(np.isfinite(sb), sb, -np.inf)
    i0 = int(np.lexsort((ro, fr, -sb_sort))[0])
    s_lead = float(sb[i0])
    out = sc.copy()
    out[i0] = s_lead
    if not np.isfinite(s_lead):
        return out, False
    eff_eps = max(float(eps), 1e-7 * abs(s_lead))
    ceiling = s_lead - eff_eps
    other = np.ones(n, dtype=bool)
    other[i0] = False
    over = other & (~np.isnan(out)) & (out > ceiling)
    over_idx = np.flatnonzero(over)
    capped = len(over_idx) > 0
    if capped:
        # Rank-spaced placement inside (ceiling, s_lead) preserves exact candidate tie-broken ordering
        # even when challengers differ by ~1e-15 or exceed s_lead by >1e6 / +inf.
        ord_ov = np.lexsort((ro[over_idx], fr[over_idx], -out[over_idx]))
        m = len(over_idx)
        span = eff_eps * (1.0 - 1e-3)
        ranks = np.arange(m, dtype=np.float64)
        out[over_idx[ord_ov]] = ceiling + span * ((m - ranks) / (m + 1.0))
    return out, capped

_POP16 = np.array([bin(i).count("1") for i in range(65536)], dtype=np.uint8)
_ATOMIC_NUM_TO_ELEM_IDX = {6: 0, 1: 1, 7: 2, 8: 3, 15: 4, 16: 5, 9: 6, 17: 7, 35: 8, 53: 9}

try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    HAS_NUMBA = False
    def njit(*args, **kwargs):
        def _dec(fn):
            return fn
        return _dec


# --------------------------------------------------------------------------- Exact ΔFormula Tables

_EXTRA_BIOCHEM_1STEP: tuple[tuple[int, ...], ...] = (
    VNG._delta(N=1, H=1), VNG._delta(N=-1, H=-1),
    VNG._delta(N=1, H=3), VNG._delta(N=-1, H=-3),
    VNG._delta(C=1, H=3, N=1), VNG._delta(C=-1, H=-3, N=-1),
    VNG._delta(H=1, O=3, P=1), VNG._delta(H=-1, O=-3, P=-1),
    VNG._delta(C=2, H=3, N=1, O=1), VNG._delta(C=-2, H=-3, N=-1, O=-1),
    VNG._delta(O=2), VNG._delta(O=-2),
    VNG._delta(C=1, H=2, O=2), VNG._delta(C=-1, H=-2, O=-2),
)

_CORE_2STEP_BASIS: tuple[tuple[int, ...], ...] = (
    VNG._delta(C=1, H=2), VNG._delta(C=-1, H=-2),
    VNG._delta(O=1), VNG._delta(O=-1),
    VNG._delta(H=2), VNG._delta(H=-2),
    VNG._delta(H=2, O=1), VNG._delta(H=-2, O=-1),
    VNG._delta(C=1, H=2, O=1), VNG._delta(C=-1, H=-2, O=-1),
    VNG._delta(C=2, H=2, O=1), VNG._delta(C=-2, H=-2, O=-1),
    VNG._delta(C=1, O=1), VNG._delta(C=-1, O=-1),
    VNG._delta(C=1, O=2), VNG._delta(C=-1, O=-2),
    VNG._delta(C=5, H=8), VNG._delta(C=-5, H=-8),
    VNG._delta(C=6, H=10, O=5), VNG._delta(C=-6, H=-10, O=-5),
    VNG._delta(C=6, H=10, O=4), VNG._delta(C=-6, H=-10, O=-4),
    VNG._delta(C=5, H=8, O=4), VNG._delta(C=-5, H=-8, O=-4),
    VNG._delta(C=6, H=8, O=6), VNG._delta(C=-6, H=-8, O=-6),
    VNG._delta(O=3, S=1), VNG._delta(O=-3, S=-1),
    VNG._delta(N=1, H=1), VNG._delta(N=-1, H=-1),
    VNG._delta(C=2, H=4), VNG._delta(C=-2, H=-4),
    VNG._delta(C=3, H=2, O=3), VNG._delta(C=-3, H=-2, O=-3),
)


def _pack_delta10(vec: Sequence[int]) -> int:
    key = 0
    for i in range(10):
        v = int(vec[i]) + 32
        if v < 0 or v > 63:
            return -1
        key = (key << 6) | v
    return key


def _build_delta_tables() -> tuple[int, np.ndarray, np.ndarray]:
    zero_vec = (0,) * 10
    zero_key = _pack_delta10(zero_vec)
    s1 = set(VNG.UNIQUE_DELTAS) | set(_EXTRA_BIOCHEM_1STEP)
    s1.discard(zero_vec)
    s1_keys = sorted({_pack_delta10(d) for d in s1 if _pack_delta10(d) >= 0})
    s2: set[tuple[int, ...]] = set()
    for a in _CORE_2STEP_BASIS:
        for b in _CORE_2STEP_BASIS:
            comb = tuple(a[i] + b[i] for i in range(10))
            if comb != zero_vec and comb not in s1:
                s2.add(comb)
    s2_keys = sorted({_pack_delta10(d) for d in s2 if _pack_delta10(d) >= 0})
    return zero_key, np.asarray(s1_keys, dtype=np.int64), np.asarray(s2_keys, dtype=np.int64)


DELTA_ZERO_KEY, DELTA_STEP1_KEYS, DELTA_STEP2_KEYS = _build_delta_tables()


# --------------------------------------------------------------------------- Numba Retrieval & Affinity Kernels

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
    if idf_p == 0.5:
        return np.sqrt(v)
    if idf_p == 1.0:
        return v
    return v ** idf_p


@njit(nogil=True, cache=True)
def _entropy_weights(it: np.ndarray) -> np.ndarray:
    n = len(it)
    s_it = 0.0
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
def _build_prefilter_entries(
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
):
    idf_max_f = float(idf_f[-1]) ** idf_p if idf_p > 0.0 else 1.0
    idf_max_n = float(idf_n[-1]) ** idf_p if idf_p > 0.0 else 1.0

    total = 0
    for p in range(len(rows)):
        r = rows[p]
        a, b = lib_off[r], lib_off[r + 1]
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
        a, b = lib_off[r], lib_off[r + 1]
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
            g_min = gf if gf <= gn else gn
            vf = bw * gf
            uf[j] = vf
            un[j] = bw * g_min
            z2 += vf * vf
        if z2 <= 0.0:
            continue
        inv_z = 1.0 / np.sqrt(z2)
        if m > k_peaks:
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
    return idx[np.argsort(-v[idx], kind="mergesort")]


@njit(nogil=True, cache=True)
def _idf_pair_cos_ent(
    qm: np.ndarray,
    quf: np.ndarray,
    qun: np.ndarray,
    qef: np.ndarray,
    qen: np.ndarray,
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
    min_matched: int,
    pi: np.ndarray,
    pj: np.ndarray,
    pw: np.ndarray,
    p_kind: np.ndarray,
    used_q: np.ndarray,
    used_r: np.ndarray,
) -> tuple[float, float, int]:
    nq, nr = len(qm), len(rm)
    if nq == 0 or nr == 0:
        return 0.0, 0.0, 0

    # Fast pre-check: collect candidate fragment + shifted matches BEFORE entropy weights or sorting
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
                p_kind[n] = 1
                n += 1
                j += 1

    if n < min_matched:
        return 0.0, 0.0, 0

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
        ruf[j] = vf
        run[j] = bw * g_min
        rz2 += vf * vf
    if rz2 <= 0.0:
        return 0.0, 0.0, 0
    inv_rz = 1.0 / np.sqrt(rz2)

    for k in range(n):
        i, j = pi[k], pj[k]
        if p_kind[k] == 0:
            pw[k] = quf[i] * (ruf[j] * inv_rz)
        else:
            pw[k] = qun[i] * (run[j] * inv_rz)

    re_raw = _entropy_weights(ri)
    ze_r = 0.0
    for j in range(nr):
        ze_r += re_raw[j] * rg[j]
    inv_zer = 1.0 / ze_r if ze_r > 0.0 else 0.0

    order = np.argsort(-pw[:n], kind="mergesort")
    for i in range(nq):
        used_q[i] = False
    for j in range(nr):
        used_r[j] = False

    cos = 0.0
    ent = 0.0
    matched = 0
    for k_i in range(n):
        k = order[k_i]
        i, j = pi[k], pj[k]
        if used_q[i] or used_r[j]:
            continue
        used_q[i] = True
        used_r[j] = True
        cos += pw[k]
        if p_kind[k] == 0:
            a = qef[i]
            b = re_raw[j] * rg[j] * inv_zer
        else:
            a = qen[i]
            b = re_raw[j] * r_gmin[j] * inv_zer
        if a > 0.0 and b > 0.0:
            ent += (a + b) * np.log(a + b) - a * np.log(a) - b * np.log(b)
        matched += 1

    return cos, ent / np.log(4.0), matched


@njit(nogil=True, cache=True)
def _search_window(
    qm: np.ndarray,
    qi: np.ndarray,
    qp: float,
    qbins_f: np.ndarray,
    qw_f: np.ndarray,
    qbins_n: np.ndarray,
    qw_n: np.ndarray,
    lo: int,
    hi: int,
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
    k_exact: int,
    min_pre: float,
    tol_da: float,
    tol_ppm: float,
    loss_min: float,
    min_matched: int,
):
    """Window-sliced [lo, hi) prefilter + exact IDF-ModCos & IDF-Entropy scoring."""
    m = hi - lo
    if m <= 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int16)

    acc = np.zeros(m, dtype=np.float32)
    for b in range(len(qbins_f)):
        qb = qbins_f[b]
        s, e = f_off[qb], f_off[qb + 1]
        a = s + np.searchsorted(f_pos[s:e], lo)
        z = s + np.searchsorted(f_pos[s:e], hi)
        w = qw_f[b]
        for k in range(a, z):
            acc[f_pos[k] - lo] += w * f_w[k]

    for b in range(len(qbins_n)):
        qb = qbins_n[b]
        s, e = n_off[qb], n_off[qb + 1]
        a = s + np.searchsorted(n_pos[s:e], lo)
        z = s + np.searchsorted(n_pos[s:e], hi)
        w = qw_n[b]
        for k in range(a, z):
            acc[n_pos[k] - lo] += w * n_w[k]

    cnt = 0
    for t in range(m):
        if acc[t] >= min_pre and visible[lo + t]:
            cnt += 1
    if cnt == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int16)

    cand = np.empty(cnt, dtype=np.int64)
    vals = np.empty(cnt, dtype=np.float32)
    c = 0
    for t in range(m):
        v = acc[t]
        if v >= min_pre and visible[lo + t]:
            cand[c] = lo + t
            vals[c] = v
            c += 1
    if cnt > k_exact:
        o = _stable_top_f32(vals, k_exact)
        cand = cand[o]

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
        quf[i] = vf
        qun[i] = bw * g_min
        qz2 += vf * vf
    inv_qz = 1.0 / np.sqrt(qz2) if qz2 > 0.0 else 0.0
    for i in range(nq):
        quf[i] *= inv_qz
        qun[i] *= inv_qz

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

    nu = len(cand)
    maxr = 1
    for u in range(nu):
        p = cand[u]
        r = pos_row[p]
        a, b = lib_off[r], lib_off[r + 1]
        cut = prec[p] - loss_min
        end = a
        while end < b and lib_fm[end] < cut:
            end += 1
        if end - a > maxr:
            maxr = end - a

    buf_len = 2 * nq * maxr + 1
    pi = np.empty(buf_len, dtype=np.int64)
    pj = np.empty(buf_len, dtype=np.int64)
    pw = np.empty(buf_len, dtype=np.float64)
    p_kind = np.empty(buf_len, dtype=np.int8)
    used_q = np.zeros(nq, dtype=np.bool_)
    used_r = np.zeros(maxr, dtype=np.bool_)

    out_cos = np.empty(nu, dtype=np.float32)
    out_ent = np.empty(nu, dtype=np.float32)
    out_m = np.empty(nu, dtype=np.int16)
    for u in range(nu):
        p = cand[u]
        r = pos_row[p]
        a, b = lib_off[r], lib_off[r + 1]
        cut = prec[p] - loss_min
        end = a
        while end < b and lib_fm[end] < cut:
            end += 1
        if end <= a:
            out_cos[u] = 0.0
            out_ent[u] = 0.0
            out_m[u] = 0
            continue
        cs, en, mt = _idf_pair_cos_ent(
            qm, quf, qun, qef, qen, qp,
            lib_fm[a:end], lib_fi[a:end], prec[p],
            idf_f, idf_n, idf_bin_da, idf_p, idf_max_f, idf_max_n,
            mode_code, tol_da, tol_ppm, min_matched,
            pi, pj, pw, p_kind, used_q, used_r,
        )
        out_cos[u] = np.float32(cs)
        out_ent[u] = np.float32(en)
        out_m[u] = np.int16(mt)
    return cand, out_cos, out_ent, out_m


@njit(nogil=True, cache=True)
def _tanimoto_u16(a_u16: np.ndarray, b_u16: np.ndarray, pop16: np.ndarray) -> np.ndarray:
    na, nb = a_u16.shape[0], b_u16.shape[0]
    w = a_u16.shape[1]
    out = np.zeros((na, nb), dtype=np.float64)
    if na == 0 or nb == 0:
        return out
    pa = np.empty(na, dtype=np.int32)
    for i in range(na):
        c = 0
        for k in range(w):
            c += pop16[a_u16[i, k]]
        pa[i] = c
    pb = np.empty(nb, dtype=np.int32)
    for j in range(nb):
        c = 0
        for k in range(w):
            c += pop16[b_u16[j, k]]
        pb[j] = c
    for i in range(na):
        ai = pa[i]
        if ai == 0:
            continue
        for j in range(nb):
            bj = pb[j]
            if bj == 0:
                continue
            inter = 0
            for k in range(w):
                inter += pop16[a_u16[i, k] & b_u16[j, k]]
            union = ai + bj - inter
            if union > 0:
                out[i, j] = inter / union
    return out


@njit(nogil=True, cache=True)
def _sparse_ruzicka(
    a_ptr: np.ndarray, a_id: np.ndarray, a_cnt: np.ndarray, a_sum: np.ndarray,
    b_ptr: np.ndarray, b_id: np.ndarray, b_cnt: np.ndarray, b_sum: np.ndarray,
) -> np.ndarray:
    na, nb = len(a_sum), len(b_sum)
    out = np.zeros((na, nb), dtype=np.float64)
    for i in range(na):
        sa0, sa1 = a_ptr[i], a_ptr[i + 1]
        sum_a = int(a_sum[i])
        if sa1 <= sa0 or sum_a <= 0:
            continue
        for j in range(nb):
            sb0, sb1 = b_ptr[j], b_ptr[j + 1]
            sum_b = int(b_sum[j])
            if sb1 <= sb0 or sum_b <= 0:
                continue
            pa, pb = sa0, sb0
            inter = 0
            while pa < sa1 and pb < sb1:
                ka, kb = a_id[pa], b_id[pb]
                if ka == kb:
                    ca, cb = int(a_cnt[pa]), int(b_cnt[pb])
                    inter += ca if ca < cb else cb
                    pa += 1
                    pb += 1
                elif ka < kb:
                    pa += 1
                else:
                    pb += 1
            denom = sum_a + sum_b - inter
            if denom > 0:
                out[i, j] = inter / denom
    return out


@njit(nogil=True, cache=True)
def _bsearch_i64(arr: np.ndarray, target: int) -> bool:
    lo, hi = 0, len(arr) - 1
    while lo <= hi:
        mid = (lo + hi) >> 1
        v = arr[mid]
        if v == target:
            return True
        if v < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return False


@njit(nogil=True, cache=True)
def _delta_formula_tiers(
    c_fvec: np.ndarray, c_other: np.ndarray, c_mass: np.ndarray,
    r_fvec: np.ndarray, r_other: np.ndarray, r_mass: np.ndarray,
    ref_dms: np.ndarray, q_neutral_mass: float,
    zero_key: int, step1_keys: np.ndarray, step2_keys: np.ndarray,
) -> np.ndarray:
    na, nb = len(c_mass), len(r_mass)
    out = np.full((na, nb), 3, dtype=np.int8)
    if na == 0 or nb == 0 or not np.isfinite(q_neutral_mass) or q_neutral_mass <= 0.0:
        return out
    tol_q = 0.010
    pt_q = 15e-6 * q_neutral_mass
    if pt_q > tol_q:
        tol_q = pt_q
    for i in range(na):
        if c_other[i]:
            continue
        mc = c_mass[i]
        if not np.isfinite(mc) or abs(q_neutral_mass - mc) > tol_q:
            continue
        for j in range(nb):
            if r_other[j]:
                continue
            mr = r_mass[j]
            if not np.isfinite(mr):
                continue
            tol_dm = 0.015
            pt_dm = 20e-6 * (mc if mc > mr else mr)
            if pt_dm > tol_dm:
                tol_dm = pt_dm
            if abs(float(ref_dms[j]) - (mc - mr)) > tol_dm:
                continue
            key = 0
            ok = True
            for e in range(10):
                d = int(c_fvec[i, e]) - int(r_fvec[j, e]) + 32
                if d < 0 or d > 63:
                    ok = False
                    break
                key = (key << 6) | d
            if not ok:
                continue
            if key == zero_key:
                out[i, j] = 0
            elif _bsearch_i64(step1_keys, key):
                out[i, j] = 1
            elif _bsearch_i64(step2_keys, key):
                out[i, j] = 2
    return out


# --------------------------------------------------------------------------- Stereo-Free Chemistry Cache

def _fold_u64_to_u32(val: int) -> int:
    return ((val & 0xFFFFFFFF) ^ ((val >> 32) & 0xFFFFFFFF)) & 0xFFFFFFFF


def _sparse_sorted_u32(nz: dict[int, int]) -> tuple[np.ndarray, np.ndarray, int]:
    if not nz:
        return np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.uint8), 0
    folded: dict[int, int] = {}
    for k, v in nz.items():
        k32 = _fold_u64_to_u32(int(k))
        folded[k32] = folded.get(k32, 0) + int(v)
    items = sorted(folded.items())
    ids = np.fromiter((k for k, _ in items), dtype=np.uint32, count=len(items))
    cnts = np.fromiter((min(v, 255) for _, v in items), dtype=np.uint8, count=len(items))
    return ids, cnts, int(cnts.astype(np.int64).sum())


def _compute_stereo_free_chem_chunk(args: tuple[list[str], bool]) -> dict[str, dict[str, Any] | None]:
    """Worker computing stereo-free, SMILES-order-invariant chemistry for a chunk of unique SMILES."""
    smiles_chunk, need_ik14 = args
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    g_m3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=1024, includeChirality=False)
    g_tt = rdFingerprintGenerator.GetTopologicalTorsionGenerator(includeChirality=False)

    out: dict[str, dict[str, Any] | None] = {}
    for s in smiles_chunk:
        if not s:
            out[s] = None
            continue
        m0 = Chem.MolFromSmiles(s)
        if m0 is None:
            out[s] = None
            continue
        Chem.RemoveStereochemistry(m0)
        # Canonicalize atom order without stereochemistry so TopologicalTorsion is 0.0 bit-exact invariant
        # to BOTH stereoisomerism and SMILES traversal order (no MolToSmiles/MolFromSmiles round-trip cost).
        ranks = list(Chem.CanonicalRankAtoms(m0, breakTies=True, includeChirality=False))
        order = [0] * len(ranks)
        for old_i, r in enumerate(ranks):
            order[r] = old_i
        m = Chem.RenumberAtoms(m0, order)

        fvec = np.zeros(10, dtype=np.int16)
        other = False
        for atom in m.GetAtoms():
            idx = _ATOMIC_NUM_TO_ELEM_IDX.get(atom.GetAtomicNum(), -1)
            if idx >= 0:
                fvec[idx] += 1
            else:
                other = True
            h = atom.GetTotalNumHs(includeNeighbors=False)
            if h > 0:
                fvec[1] += h
        mass = float("nan") if other else float(fvec.astype(np.float64) @ rules.MASSES)
        m3_u8 = np.packbits(g_m3.GetFingerprintAsNumPy(m))
        cm3_id, cm3_cnt, cm3_sum = _sparse_sorted_u32(g_m3.GetSparseCountFingerprint(m).GetNonzeroElements())
        ctt_id, ctt_cnt, ctt_sum = _sparse_sorted_u32(g_tt.GetSparseCountFingerprint(m).GetNonzeroElements())
        ik14 = ""
        if need_ik14:
            try:
                ik = Chem.MolToInchiKey(m)
                ik14 = ik[:14] if ik else ""
            except Exception:  # noqa: BLE001
                ik14 = ""
        out[s] = {
            "m3_u16": np.ascontiguousarray(m3_u8).view(np.uint16),
            "cm3": (cm3_id, cm3_cnt, cm3_sum),
            "ctt": (ctt_id, ctt_cnt, ctt_sum),
            "fvec": fvec,
            "other": other,
            "mass": mass,
            "ik14": ik14,
        }
    return out


def compute_stereo_free_chem(
    smiles_list: Sequence[str],
    *,
    need_ik14: bool = False,
    processes: int = 1,
) -> dict[str, dict[str, Any] | None]:
    """Compute strictly stereo-free, SMILES-order-invariant (m3, cm3, ctt, fvec, other_el, exact_mass[, ik14]).

    Uses CUDA-safe `spawn` worker processes when `processes > 1` and `len(smiles_list) >= 2000`.
    """
    items = list(smiles_list)
    n_proc = max(1, min(int(processes or 1), 6))
    if n_proc <= 1 or len(items) < 2000:
        return _compute_stereo_free_chem_chunk((items, need_ik14))
    chunk_sz = (len(items) + n_proc - 1) // n_proc
    chunks = [(items[i : i + chunk_sz], need_ik14) for i in range(0, len(items), chunk_sz)]
    ctx = multiprocessing.get_context("spawn")
    out: dict[str, dict[str, Any] | None] = {}
    with ProcessPoolExecutor(max_workers=len(chunks), mp_context=ctx) as ex:
        for part in ex.map(_compute_stereo_free_chem_chunk, chunks):
            out.update(part)
    return out


def _pack_chem_batch(recs: list[dict[str, Any] | None]) -> dict[str, np.ndarray]:
    n = len(recs)
    m3 = np.zeros((n, 64), dtype=np.uint16)
    fvec = np.zeros((n, 10), dtype=np.int16)
    other = np.ones(n, dtype=bool)
    mass = np.full(n, np.nan, dtype=np.float64)

    empty_u32 = np.empty(0, dtype=np.uint32)
    empty_u8 = np.empty(0, dtype=np.uint8)
    cm3_ids, cm3_cnts, cm3_lens, cm3_sums = [], [], np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int32)
    ctt_ids, ctt_cnts, ctt_lens, ctt_sums = [], [], np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int32)

    for i, r in enumerate(recs):
        if r is None:
            cm3_ids.append(empty_u32); cm3_cnts.append(empty_u8)
            ctt_ids.append(empty_u32); ctt_cnts.append(empty_u8)
            continue
        m3[i] = r["m3_u16"]
        fvec[i] = r["fvec"]
        other[i] = r["other"]
        mass[i] = r["mass"]
        i3, c3, s3 = r["cm3"]
        cm3_ids.append(i3); cm3_cnts.append(c3); cm3_lens[i] = len(i3); cm3_sums[i] = s3
        it, ct, st = r["ctt"]
        ctt_ids.append(it); ctt_cnts.append(ct); ctt_lens[i] = len(it); ctt_sums[i] = st

    cm3_ptr = np.r_[0, np.cumsum(cm3_lens)].astype(np.int64)
    ctt_ptr = np.r_[0, np.cumsum(ctt_lens)].astype(np.int64)
    return {
        "m3": m3, "fvec": fvec, "other": other, "mass": mass,
        "cm3_ptr": cm3_ptr, "cm3_id": np.concatenate(cm3_ids) if cm3_ptr[-1] else empty_u32,
        "cm3_cnt": np.concatenate(cm3_cnts) if cm3_ptr[-1] else empty_u8, "cm3_sum": cm3_sums,
        "ctt_ptr": ctt_ptr, "ctt_id": np.concatenate(ctt_ids) if ctt_ptr[-1] else empty_u32,
        "ctt_cnt": np.concatenate(ctt_cnts) if ctt_ptr[-1] else empty_u8, "ctt_sum": ctt_sums,
    }


# --------------------------------------------------------------------------- Production Index & Scorer

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_idf_tables(path: str | Path) -> dict[str, Any]:
    """Load `idf_tables.npz` and construct exact F4_cap55_ubiqNL arrays."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"idf_modcos_tables not found: {p}")
    z = np.load(p, allow_pickle=False)
    pf = np.minimum(z["pos_frag_idf_01"].astype(np.float32), IDF_FRAG_CAP)
    nf = np.minimum(z["neg_frag_idf_01"].astype(np.float32), IDF_FRAG_CAP)
    pn_raw = z["pos_nl_idf_01"].astype(np.float32)
    nn_raw = z["neg_nl_idf_01"].astype(np.float32)
    pn = np.where(pn_raw < IDF_NL_UBIQ_CUTOFF, pn_raw, 99.0).astype(np.float32)
    nn = np.where(nn_raw < IDF_NL_UBIQ_CUTOFF, nn_raw, 99.0).astype(np.float32)
    bin_da = float(z["bin_da_01"]) if "bin_da_01" in z.files else 0.01
    z.close()
    return {
        "path": str(p), "bytes": int(p.stat().st_size), "sha256": _sha256_file(p),
        "bin_da": bin_da,
        "idf": {
            1: (np.ascontiguousarray(pf, dtype=np.float32), np.ascontiguousarray(pn, dtype=np.float32)),
            -1: (np.ascontiguousarray(nf, dtype=np.float32), np.ascontiguousarray(nn, dtype=np.float32)),
        },
    }


def _load_ref_smiles_map(ref_structs_path: str | Path | None, extra_parquets: Sequence[str | Path]) -> tuple[dict[str, str], dict[str, str]]:
    """Return ({molecule_key: smiles}, {molecule_key: ik14}) from ref_structs / structures.parquet + extra parquets."""
    k2smi: dict[str, str] = {}
    k2ik: dict[str, str] = {}
    cand_paths = []
    if ref_structs_path is not None and Path(ref_structs_path).is_file():
        cand_paths.append(Path(ref_structs_path))
    elif A.STRUCTURES_FILE.is_file():
        cand_paths.append(A.STRUCTURES_FILE)

    for p in cand_paths:
        names = set(pq.ParquetFile(p).schema_arrow.names)
        cols = [c for c in ("key", "molecule_key", "smiles", "normalized_smiles", "ik14", "inchikey14") if c in names]
        df = pq.read_table(p, columns=cols).to_pandas()
        kcol = "key" if "key" in df.columns else "molecule_key"
        scol = "smiles" if "smiles" in df.columns else "normalized_smiles"
        icol = "ik14" if "ik14" in df.columns else ("inchikey14" if "inchikey14" in df.columns else None)
        for idx, (k, s) in enumerate(zip(df[kcol].astype(str), df[scol].fillna("").astype(str))):
            if k and s and k not in k2smi:
                k2smi[k] = s
                if icol is not None:
                    ik = str(df[icol].iloc[idx] or "")
                    k2ik[k] = ik[:14] if ik else k[:14]
                else:
                    k2ik[k] = k[:14]

    for ep in extra_parquets:
        if ep is None or not Path(ep).is_file():
            continue
        names = set(pq.ParquetFile(ep).schema_arrow.names)
        cols = [c for c in ("molecule_key", "normalized_smiles", "inchikey14") if c in names]
        if "molecule_key" not in cols or "normalized_smiles" not in cols:
            continue
        df = pq.read_table(ep, columns=cols).to_pandas()
        has_ik = "inchikey14" in df.columns
        for idx, (k, s) in enumerate(zip(df["molecule_key"].astype(str), df["normalized_smiles"].fillna("").astype(str))):
            if k and s and k not in k2smi:
                k2smi[k] = s
                k2ik[k] = (str(df["inchikey14"].iloc[idx] or "")[:14] if has_ik else k[:14]) or k[:14]
    return k2smi, k2ik


class ProdIDFModCosIndex:
    """Compact production window-sliced IDF-ModCos index over `mode_reference` + optional extra parquet."""

    def __init__(
        self,
        reference,
        idf_bundle: dict[str, Any],
        k2smi: Mapping[str, str],
        k2ik: Mapping[str, str],
        *,
        extra_parquet: str | Path | None = None,
        modes: Sequence[int] = (0, 1),
        log: Callable[[str], None] = print,
    ) -> None:
        t0 = time.time()
        self.reference = reference
        self.idf_bundle = idf_bundle
        self.idf = idf_bundle["idf"]
        self.idf_bin_da = float(idf_bundle["bin_da"])

        mol_keys: list[str] = [k.decode() if isinstance(k, (bytes, bytearray)) else str(k) for k in reference.keys]
        mol_ik14: list[str] = [k2ik.get(k, k[:14]) for k in mol_keys]
        mol_smiles: list[str] = [k2smi.get(k, "") for k in mol_keys]
        key_to_code: dict[str, int] = {k: i for i, k in enumerate(mol_keys)}

        ok_a, sign_a, shift_a = A.monomer_adducts(reference.adducts)
        code_a = np.asarray(reference.spectrum_adduct, dtype=np.int64)
        starts_a = np.asarray(reference.spectrum_peak_starts, dtype=np.int64)
        prec_a = np.asarray(reference.spectrum_precursor_mz, dtype=np.float64)
        sk_a = np.asarray(reference.spectrum_key, dtype=np.int32)
        usable_a = ok_a[code_a] & (sign_a[code_a] != 0) & (np.diff(starts_a) > 0) & np.isfinite(prec_a) & (prec_a > 0.0)

        n_a = int(reference.n)
        spec_pol_l = [np.where(usable_a, sign_a[code_a], 0).astype(np.int8)]
        spec_prec_l = [prec_a]
        spec_mass_l = [(prec_a - shift_a[code_a]).astype(np.float64)]
        spec_mol_l = [sk_a]
        spec_refpos_l = [np.arange(n_a, dtype=np.int64)]
        spec_is_extra_l = [np.zeros(n_a, dtype=bool)]

        extra_mzs, extra_its, extra_lens = [], [], []
        if extra_parquet is not None and Path(extra_parquet).is_file():
            df_e = pq.read_table(
                extra_parquet,
                columns=["molecule_key", "inchikey14", "normalized_smiles", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"],
            ).to_pandas()
            ep, epr, em, emol = [], [], [], []
            for row in df_e.itertuples(index=False):
                ad = norm_adduct(str(row.adduct or "")) or str(row.adduct or "").strip()
                z, nm, sh = ADDUCTS.get(ad, (0, 0, 0.0))
                pr = float(row.precursor_mz) if row.precursor_mz is not None else float("nan")
                if nm != 1 or abs(z) != 1 or not np.isfinite(pr) or pr <= 0.0 or row.ms2_mzs is None or len(row.ms2_mzs) == 0:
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
                smi = str(row.normalized_smiles or "")
                ik = str(row.inchikey14 or mk)[:14]
                if not mk or not smi:
                    continue
                mc = key_to_code.get(mk)
                if mc is None:
                    mc = len(mol_keys)
                    key_to_code[mk] = mc
                    mol_keys.append(mk)
                    mol_ik14.append(ik)
                    mol_smiles.append(smi)
                ep.append(1 if z > 0 else -1)
                epr.append(pr)
                em.append(pr - sh)
                emol.append(mc)
                extra_mzs.append(m)
                extra_its.append(it)
                extra_lens.append(len(m))
            if ep:
                ne = len(ep)
                spec_pol_l.append(np.asarray(ep, dtype=np.int8))
                spec_prec_l.append(np.asarray(epr, dtype=np.float64))
                spec_mass_l.append(np.asarray(em, dtype=np.float64))
                spec_mol_l.append(np.asarray(emol, dtype=np.int32))
                spec_refpos_l.append(np.full(ne, -1, dtype=np.int64))
                spec_is_extra_l.append(np.ones(ne, dtype=bool))

        self.spec_pol = np.concatenate(spec_pol_l)
        self.spec_prec = np.concatenate(spec_prec_l)
        self.spec_mass = np.concatenate(spec_mass_l)
        self.spec_mol = np.concatenate(spec_mol_l)
        self.spec_refpos = np.concatenate(spec_refpos_l)
        self.spec_is_extra = np.concatenate(spec_is_extra_l)

        fm_a = np.asarray(reference.peak_mz, dtype=np.float64)
        fi_a = np.asarray(reference.peak_intensity, dtype=np.float64)
        if extra_lens:
            e_starts = starts_a[-1] + np.cumsum(np.asarray(extra_lens, dtype=np.int64))
            self.lib_off = np.concatenate([starts_a, e_starts])
            self.lib_fm = np.concatenate([fm_a, np.concatenate(extra_mzs)])
            self.lib_fi = np.concatenate([fi_a, np.concatenate(extra_its)])
        else:
            self.lib_off = starts_a
            self.lib_fm = fm_a
            self.lib_fi = fi_a

        self.mol_keys = np.array(mol_keys, dtype=object)
        self.mol_ik14 = np.array(mol_ik14, dtype=object)
        self.mol_smiles = np.array(mol_smiles, dtype=object)
        self.key_to_code = key_to_code
        self.ik14_to_codes: dict[str, list[int]] = {}
        for i, ik in enumerate(mol_ik14):
            if ik:
                self.ik14_to_codes.setdefault(ik, []).append(i)

        # Build shared polarity mass-sorted layouts, then per-mode prefilter tables
        self.pol_base: dict[int, dict[str, Any]] = {}
        self.refpos_to_polpos = np.full(n_a, -1, dtype=np.int64)
        self.refpos_to_sign = np.zeros(n_a, dtype=np.int8)

        for sign in (1, -1):
            rows = np.flatnonzero(self.spec_pol == sign)
            mass = self.spec_mass[rows]
            o = np.argsort(mass, kind="stable")
            rows = rows[o].astype(np.int64)
            mass = mass[o].astype(np.float64)
            prec = self.spec_prec[rows].astype(np.float64)
            rpos = self.spec_refpos[rows]
            is_a = rpos >= 0
            self.refpos_to_polpos[rpos[is_a]] = np.flatnonzero(is_a)
            self.refpos_to_sign[rpos[is_a]] = sign

            # Map mol_code -> extra-parquet positions (and also all positions for hidden-key safety)
            is_ex = self.spec_is_extra[rows]
            ex_pos = np.flatnonzero(is_ex)
            ex_mol_to_pos: dict[int, list[int]] = {}
            for p_i, mc in zip(ex_pos.tolist(), self.spec_mol[rows[ex_pos]].tolist()):
                ex_mol_to_pos.setdefault(mc, []).append(p_i)

            self.pol_base[sign] = {
                "rows": rows, "mass": mass, "prec": prec,
                "mol": self.spec_mol[rows],
                "all_vis": np.ones(len(rows), dtype=np.bool_),
                "ex_mol_to_pos": ex_mol_to_pos,
            }

        # Build prefilter postings per (mode_code, sign) in parallel (Numba releases GIL!)
        self.mode_postings: dict[tuple[int, int], dict[str, Any]] = {}
        tasks = [(mc, s) for mc in modes for s in (1, -1)]

        def _build_one(item: tuple[int, int]):
            mc, sign = item
            pb = self.pol_base[sign]
            idf_f, idf_n = self.idf[sign]
            pos, fb, nb, fw, nw = _build_prefilter_entries(
                pb["rows"], pb["prec"], self.lib_off, self.lib_fm, self.lib_fi,
                idf_f, idf_n, self.idf_bin_da, IDF_POWER, mc,
                PREFILTER_PEAKS, BIN_DA, LOSS_MIN,
            )
            n_bins = int(max(fb.max(initial=0), nb.max(initial=0))) + 3
            return item, {"n_bins": n_bins, "f": _by_bin_f32(fb, pos, fw, n_bins), "nl": _by_bin_f32(nb, pos, nw, n_bins)}

        if len(tasks) > 1:
            with ThreadPoolExecutor(max_workers=min(4, len(tasks))) as ex:
                for item, val in ex.map(_build_one, tasks):
                    self.mode_postings[item] = val
        else:
            for item in tasks:
                k, val = _build_one(item)
                self.mode_postings[k] = val

        self.build_seconds = round(time.time() - t0, 2)
        log(
            f"  idf_modcos_ana: index {len(self.pol_base[1]['rows']):,} pos / {len(self.pol_base[-1]['rows']):,} neg "
            f"(modes={list(modes)}, extra={int(self.spec_is_extra.sum()):,}, {self.build_seconds} s)"
        )

    def make_visible(self, hidden_refpos: np.ndarray | None, hidden_keys: frozenset[str] | None = None) -> dict[int, np.ndarray]:
        has_rp = hidden_refpos is not None and len(hidden_refpos) > 0
        has_hk = hidden_keys is not None and len(hidden_keys) > 0
        if not has_rp and not has_hk:
            return {1: self.pol_base[1]["all_vis"], -1: self.pol_base[-1]["all_vis"]}

        hidden_codes: set[int] = set()
        if has_hk:
            for k in hidden_keys:
                c = self.key_to_code.get(k)
                if c is not None:
                    hidden_codes.add(c)
                for c2 in self.ik14_to_codes.get(k, ()):
                    hidden_codes.add(c2)

        out: dict[int, np.ndarray] = {}
        rp_arr = np.asarray(hidden_refpos, dtype=np.int64) if has_rp else np.empty(0, dtype=np.int64)
        for sign in (1, -1):
            pb = self.pol_base[sign]
            m = np.ones(len(pb["rows"]), dtype=np.bool_)
            if has_rp:
                sel = rp_arr[(rp_arr >= 0) & (rp_arr < len(self.refpos_to_sign))]
                sel = sel[self.refpos_to_sign[sel] == sign]
                if len(sel):
                    m[self.refpos_to_polpos[sel]] = False
            if hidden_codes:
                bm = pb["ex_mol_to_pos"]
                for mc in hidden_codes:
                    pl = bm.get(mc)
                    if pl:
                        m[pl] = False
            out[sign] = m
        return out

    def _query_bins(self, mz: np.ndarray, it: np.ndarray, prec: float, sign: int, mode_code: int):
        idf_f, idf_n = self.idf[sign]
        idf_max_f = float(idf_f[-1]) ** IDF_POWER
        idf_max_n = float(idf_n[-1]) ** IDF_POWER
        bw = np.sqrt(it) if mode_code == 0 else ((it ** 0.35) * np.sqrt(mz * 0.01))
        bf_i = np.floor(mz / self.idf_bin_da + 0.5).astype(np.int64)
        bn_i = np.floor((prec - mz) / self.idf_bin_da + 0.5).astype(np.int64)
        nf = len(idf_f)
        gf = np.where(bf_i < 0, 1.0, np.where(bf_i >= nf, idf_max_f, np.sqrt(idf_f[np.clip(bf_i, 0, nf - 1)])))
        gn = np.where(bn_i < 0, 1.0, np.where(bn_i >= nf, idf_max_n, np.sqrt(idf_n[np.clip(bn_i, 0, nf - 1)])))
        uf = bw * gf
        un = bw * np.minimum(gf, gn)
        z = float(np.sqrt(np.sum(uf * uf)))
        if z <= 0.0:
            e_i, e_f = np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
            return e_i, e_f, e_i, e_f
        keep = np.argsort(-uf, kind="stable")[:QUERY_PEAKS]
        mz_k = mz[keep]
        wf_k = (uf[keep] / z).astype(np.float32)
        wn_k = (un[keep] / z).astype(np.float32)
        spread = np.array([-1, 0, 1], dtype=np.int64)
        fb = (np.floor(mz_k / BIN_DA + 0.5).astype(np.int64)[:, None] + spread).ravel()
        nb = (np.floor((prec - mz_k) / BIN_DA + 0.5).astype(np.int64)[:, None] + spread).ravel()
        return fb, np.repeat(wf_k, 3), nb, np.repeat(wn_k, 3)

    def retrieve_scan_top_k(
        self,
        mz: np.ndarray,
        it: np.ndarray,
        prec: float,
        mass: float,
        sign: int,
        mode_code: int,
        vis: dict[int, np.ndarray],
        excl_keys: frozenset[str],
        k_max: int = K_ANALOGUES,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (mol_codes, cos_ent_sims, dms) of top-k_max cross-set-excluded analogues for one scan."""
        keep_pk = mz < (prec - LOSS_MIN)
        if not keep_pk.any():
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
        qm = np.ascontiguousarray(mz[keep_pk], dtype=np.float64)
        qi = np.ascontiguousarray(it[keep_pk], dtype=np.float64)
        pb = self.pol_base[sign]
        mp = self.mode_postings[(mode_code, sign)]
        lo, hi = np.searchsorted(pb["mass"], [mass - WINDOW_DA, mass + WINDOW_DA])
        if hi <= lo:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)

        fb, fw, nb, nw = self._query_bins(qm, qi, prec, sign, mode_code)
        n_bins = mp["n_bins"]
        fb_ok = (fb >= 0) & (fb < n_bins - 1)
        nb_ok = (nb >= 0) & (nb < n_bins - 1)
        idf_f, idf_n = self.idf[sign]

        pos, cos, ent, matched = _search_window(
            qm, qi, float(prec),
            fb[fb_ok], fw[fb_ok], nb[nb_ok], nw[nb_ok],
            int(lo), int(hi), vis[sign],
            *mp["f"], *mp["nl"],
            pb["rows"], pb["prec"], self.lib_off, self.lib_fm, self.lib_fi,
            idf_f, idf_n, self.idf_bin_da, IDF_POWER, mode_code,
            K_EXACT_WIN, MIN_PREFILTER, TOL_DA, TOL_PPM, LOSS_MIN, MIN_MATCHED,
        )
        ok = matched >= MIN_MATCHED
        if not ok.any():
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)

        pos = pos[ok]
        cos = cos[ok]
        ent = ent[ok]
        mols = pb["mol"][pos]
        dm = (float(mass) - pb["mass"][pos]).astype(np.float32)

        # Match offline exact union of top-96 by cos and top-96 by ent, scored by 0.5*(cos + ent)
        best_by_mol: dict[int, tuple[float, float]] = {}  # mc -> (ce_sim, dm)
        for score_vec in (cos, ent):
            o = np.lexsort((mols, np.abs(dm), -score_vec))
            _, first = np.unique(mols[o], return_index=True)
            sel = o[np.sort(first)[:96]]
            for idx_s in sel.tolist():
                mc = int(mols[idx_s])
                smi = self.mol_smiles[mc]
                if not smi:
                    continue
                mk = self.mol_keys[mc]
                ik = self.mol_ik14[mc]
                if mk in excl_keys or (ik and ik in excl_keys):
                    continue
                ce = 0.5 * (float(cos[idx_s]) + float(ent[idx_s]))
                prev = best_by_mol.get(mc)
                if prev is None or ce > prev[0]:
                    best_by_mol[mc] = (ce, float(dm[idx_s]))

        if not best_by_mol:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
        items = sorted(best_by_mol.items(), key=lambda x: (-x[1][0], x[0]))[:k_max]
        return (
            np.array([x[0] for x in items], dtype=np.int32),
            np.array([x[1][0] for x in items], dtype=np.float32),
            np.array([x[1][1] for x in items], dtype=np.float32),
        )


def _center_within_formula(
    vals: np.ndarray,
    fks: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(vals)
    out = np.zeros(n, dtype=np.float64)
    ok = np.zeros(n, dtype=bool)
    if n < 2:
        return out, ok
    groups: dict[Any, list[int]] = {}
    for i in range(n):
        if valid_mask is not None and not bool(valid_mask[i]):
            continue
        if not np.isfinite(vals[i]):
            continue
        fk = fks[i]
        if isinstance(fk, np.generic):
            fk = fk.item()
        groups.setdefault(fk, []).append(i)
    for idxs in groups.values():
        if len(idxs) < 2:
            continue
        sel = np.asarray(idxs, dtype=np.int64)
        v = vals[sel]
        out[sel] = v - float(v.mean())
        ok[sel] = True
    return out, ok


def _lse_1d(mat: np.ndarray, tau: float = SCAN_LSE_TAU) -> np.ndarray:
    if mat.shape[0] == 1:
        return mat[0].copy()
    scaled = mat / float(tau)
    mx = np.max(scaled, axis=0, keepdims=True)
    return float(tau) * (mx[0] + np.log(np.maximum(np.mean(np.exp(np.clip(scaled - mx, -60.0, 0.0)), axis=0), 1e-300)))


def _score_molecule_branch(
    scan_hits: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]],
    cand_pack: dict[str, np.ndarray],
    fks: np.ndarray,
    ref_chem_cache: Mapping[str, dict[str, Any] | None],
    mol_smiles: np.ndarray,
    gstd: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Score one molecule for one branch (sqrt or mz05): per-scan affinity + ΔFormula boost -> lse_aff -> wf center / gstd."""
    n_c = len(fks)
    scan_vecs: list[np.ndarray] = []
    w_m3, w_cm3, w_ctt = FP_WEIGHTS
    b0, b1, b2 = BETA_DF

    for ref_codes, spec_sims, ref_dms, q_mass in scan_hits:
        if len(ref_codes) == 0:
            continue
        r_recs = [ref_chem_cache.get(str(mol_smiles[int(c)])) for c in ref_codes]
        r_pack = _pack_chem_batch(r_recs)
        s_m3 = _tanimoto_u16(cand_pack["m3"], r_pack["m3"], _POP16)
        s_cm3 = _sparse_ruzicka(
            cand_pack["cm3_ptr"], cand_pack["cm3_id"], cand_pack["cm3_cnt"], cand_pack["cm3_sum"],
            r_pack["cm3_ptr"], r_pack["cm3_id"], r_pack["cm3_cnt"], r_pack["cm3_sum"],
        )
        s_ctt = _sparse_ruzicka(
            cand_pack["ctt_ptr"], cand_pack["ctt_id"], cand_pack["ctt_cnt"], cand_pack["ctt_sum"],
            r_pack["ctt_ptr"], r_pack["ctt_id"], r_pack["ctt_cnt"], r_pack["ctt_sum"],
        )
        sim_mat = w_m3 * s_m3 + w_cm3 * s_cm3 + w_ctt * s_ctt

        df_tiers = _delta_formula_tiers(
            cand_pack["fvec"], cand_pack["other"], cand_pack["mass"],
            r_pack["fvec"], r_pack["other"], r_pack["mass"],
            ref_dms, float(q_mass),
            DELTA_ZERO_KEY, DELTA_STEP1_KEYS, DELTA_STEP2_KEYS,
        )
        z = (spec_sims.astype(np.float64) - float(spec_sims.max())) / SOFT_TAU
        w_base = np.exp(np.clip(z, -60.0, 0.0))
        boost = np.ones_like(sim_mat)
        if b0 > 0.0:
            boost[df_tiers == 0] += b0
        if b1 > 0.0:
            boost[df_tiers == 1] += b1
        if b2 > 0.0:
            boost[df_tiers == 2] += b2
        W = boost * w_base[None, :]
        W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
        scan_vecs.append(np.sum(W * sim_mat, axis=1))

    if not scan_vecs:
        return np.zeros(n_c, dtype=np.float64), np.zeros(n_c, dtype=bool)
    agg = _lse_1d(np.stack(scan_vecs, axis=0), tau=SCAN_LSE_TAU)
    wf_val, wf_ok = _center_within_formula(agg, fks)
    return wf_val / float(gstd), wf_ok


def read_query_spectra_for_stage(spectra_path: str | Path, molecules: Sequence[str]) -> dict[str, list[tuple[np.ndarray, np.ndarray, float, float, int]]]:
    """Read cleaned usable monomer query spectra from the stage's spectra.parquet (deterministic order)."""
    want = set(str(m) for m in molecules)
    if not want:
        return {}
    names = set(pq.read_schema(spectra_path).names)
    cols = ["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct"]
    has_qa = "query_adduct" in names
    has_sid = "spectrum_id" in names
    if has_qa:
        cols.append("query_adduct")
    if has_sid:
        cols.append("spectrum_id")
    tbl = pq.read_table(
        spectra_path,
        columns=cols,
        filters=[("molecule_id", "in", sorted(want))],
    )
    d = {c: tbl.column(c).to_pylist() for c in cols}
    n = tbl.num_rows
    order = list(range(n))
    if has_sid:
        order.sort(key=lambda i: (str(d["molecule_id"][i]), str(d["spectrum_id"][i]), i))
    out: dict[str, list[tuple[np.ndarray, np.ndarray, float, float, int]]] = {}
    for i in order:
        mid = str(d["molecule_id"][i])
        if mid not in want:
            continue
        raw_ad = d["adduct"][i]
        ad_str = "" if (raw_ad is None or (isinstance(raw_ad, float) and np.isnan(raw_ad))) else str(raw_ad).strip()
        if (not ad_str or ad_str.lower() == "nan") and has_qa:
            raw_qa = d["query_adduct"][i]
            ad_str = "" if (raw_qa is None or (isinstance(raw_qa, float) and np.isnan(raw_qa))) else str(raw_qa).strip()
        ad = norm_adduct(ad_str) or ad_str
        z, nm, sh = ADDUCTS.get(ad, (0, 0, 0.0))
        p_raw = d["precursor_mz"][i]
        prec = float(p_raw) if p_raw is not None else float("nan")
        m_raw = d["ms2_mzs"][i]
        it_raw = d["ms2_normalized_intensities"][i]
        if nm != 1 or abs(z) != 1 or not np.isfinite(prec) or prec <= 0.0 or m_raw is None or it_raw is None or len(m_raw) == 0:
            continue
        m = np.asarray(m_raw, dtype=np.float64)
        it = np.asarray(it_raw, dtype=np.float64)
        if len(m) != len(it):
            continue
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
        out.setdefault(mid, []).append((m, it, prec, prec - sh, 1 if z > 0 else -1))
    return out


# --------------------------------------------------------------------------- Stage Hook

def _variance_locked_raw_blend(
    sp_base: np.ndarray,
    pot: np.ndarray,
    mol_short: np.ndarray,
    weight: float,
    covered: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Exact per-molecule variance-locked raw blend (bit-exact with `orth_anacross.prod_scorer.blend(..., mode='raw')`).

    Abstaining rows (`~covered`) keep `sp_base` bit-exact; covered rows keep their exact mean and std,
    so the full molecule preserves `stdR == 1.0` and `0%` prior shrinkage. Pure NumPy (zero torch import).
    """
    std_eps = 1e-12
    w = float(weight)
    if w < 0.0:
        raise ValueError("idf_modcos_weight must be >= 0")
    sb_all = np.asarray(sp_base, dtype=np.float64)
    out = sb_all.copy()
    cov_all = np.asarray(covered, dtype=bool)
    st: dict[str, Any] = {
        "molecules": 0, "molecules_blended": 0, "molecules_kept": 0,
        "rows_covered": int(cov_all.sum()), "mean_std_ratio": 1.0,
        "max_abs_std_ratio_err": 0.0, "max_abs_mean_shift": 0.0, "rows_changed": 0,
    }
    if w == 0.0 or not len(out):
        return out, st
    ratios: list[float] = []
    shifts: list[float] = []
    ms = np.asarray(mol_short)
    order = np.argsort(ms, kind="stable")
    cuts = np.flatnonzero(ms[order][1:] != ms[order][:-1]) + 1
    for idx in np.split(order, cuts):
        st["molecules"] += 1
        ic = idx[cov_all[idx]]
        if len(ic) < 2:
            st["molecules_kept"] += 1
            continue
        sb = sb_all[ic]
        rp = np.asarray(pot[ic], dtype=np.float64)
        sd_b, sd_r = float(np.std(sb)), float(np.std(rp))
        if sd_r <= std_eps or sd_b <= std_eps:
            st["molecules_kept"] += 1
            continue
        mix = sb + w * rp
        sd_m = float(np.std(mix))
        if sd_m <= std_eps:
            st["molecules_kept"] += 1
            continue
        out[ic] = float(np.mean(sb)) + (mix - float(np.mean(mix))) * (sd_b / sd_m)
        st["molecules_blended"] += 1
        sd_full = float(np.std(sb_all[idx]))
        ratios.append(float(np.std(out[idx])) / sd_full)
        shifts.append(abs(float(np.mean(out[idx])) - float(np.mean(sb_all[idx]))))
    if ratios:
        st["mean_std_ratio"] = float(np.mean(ratios))
        st["max_abs_std_ratio_err"] = float(np.max(np.abs(np.asarray(ratios) - 1.0)))
        st["max_abs_mean_shift"] = float(np.max(shifts))
    st["rows_changed"] = int((out != sb_all).sum())
    return out, st


def apply_mode_idf_modcos_ana(
    *,
    opts: Mapping[str, Any],
    mode_reference,
    mode_hide,
    score: np.ndarray,
    prior: np.ndarray,
    mol: np.ndarray,
    rows: np.ndarray,
    keys,
    col: Mapping[str, np.ndarray],
    short: np.ndarray | None,
    molecules: Sequence[str],
    candidates: str | Path,
    spectra: str | Path,
    smiles_loader: Callable,
    cache: dict | None = None,
    threads: int | None = None,
    processes: int | None = None,
    log: Callable[[str], None] = print,
) -> tuple[np.ndarray, dict[str, Any], float]:
    """Compute IDF-ModCos-Ana within-formula potentials and blend into `score[short]` under exact stdR==1.0.

    When `idf_modcos_mode` ends with `_keep1`, `apply_keep1_projection` runs immediately after the
    variance-locked raw blend; `info["blend"]` reports the pre-projection `stdR==1.0` blend statistics.
    """
    t0 = time.time()
    score_arr = np.asarray(score, dtype=np.float64)
    weight = float(opts.get("idf_modcos_weight") or 0.0)
    tables_path = opts.get("idf_modcos_tables")
    mode = str(opts.get("idf_modcos_mode") or "armC_sqrt_mz")
    if mode not in VALID_MODES:
        raise ValueError(f"idf_modcos_mode {mode!r}: one of {VALID_MODES}")
    short_a = np.arange(len(mol), dtype=np.int64) if short is None else np.asarray(short, dtype=np.int64)
    if weight <= 0.0 or not tables_path or mode_reference is None or len(short_a) == 0:
        return score_arr.copy(), {"active": False}, 0.0

    from pipeline.isomer_rank.reference import Reference
    reference = mode_reference if hasattr(mode_reference, "spectrum_key") else Reference(mode_reference)

    sub_cache = cache.setdefault(CACHE_KEY, {}) if cache is not None else {}
    extra_pq = opts.get("idf_modcos_extra_parquet")
    ref_structs_p = opts.get("anacross_ref_structs")

    # 1. Load / cache IDF tables & unified index
    idf_bundle = sub_cache.get("idf_bundle")
    if idf_bundle is None or idf_bundle["path"] != str(Path(tables_path)):
        idf_bundle = load_idf_tables(tables_path)
        sub_cache["idf_bundle"] = idf_bundle

    keep1 = mode.endswith("_keep1")
    base_mode = mode[:-6] if keep1 else mode
    want_modes = (0, 1) if base_mode == "armC_sqrt_mz" else ((0,) if base_mode == "sqrt" else (1,))
    idx_sig = (id(reference), idf_bundle["sha256"], str(extra_pq), str(ref_structs_p), want_modes)
    index: ProdIDFModCosIndex | None = sub_cache.get("index")
    if index is None or sub_cache.get("idx_sig") != idx_sig:
        extra_meta_pqs = [opts.get("extra_reference_parquet"), extra_pq]
        k2smi, k2ik = _load_ref_smiles_map(ref_structs_p, extra_meta_pqs)
        index = ProdIDFModCosIndex(reference, idf_bundle, k2smi, k2ik, extra_parquet=extra_pq, modes=want_modes, log=log)
        sub_cache["index"] = index
        sub_cache["idx_sig"] = idx_sig

    # 2. Load / cache query spectra
    q_sig = (str(spectra), tuple(str(m) for m in molecules))
    if sub_cache.get("q_sig") != q_sig:
        sub_cache["qspecs"] = read_query_spectra_for_stage(spectra, molecules)
        sub_cache["q_sig"] = q_sig
    qspecs_of: dict[str, list] = sub_cache["qspecs"]

    # 3. Read hide file for this mode (None on live Kaggle)
    hides_pos: dict[str, np.ndarray] = {}
    hides_keys: dict[str, frozenset[str]] = {}
    if mode_hide is not None:
        h_raw, _ = A.read_hide(mode_hide, reference, molecules=set(str(m) for m in molecules))
        ref_sk = np.asarray(reference.spectrum_key, dtype=np.int64)
        for mid, arr in h_raw.items():
            hides_pos[str(mid)] = arr
            hk = {index.mol_keys[int(ref_sk[int(p)])] for p in arr.tolist() if int(p) < len(ref_sk)}
            hik = {index.mol_ik14[int(ref_sk[int(p)])] for p in arr.tolist() if int(p) < len(ref_sk)}
            hides_keys[str(mid)] = frozenset(hk | hik)

    # 4. Load shortlisted SMILES (matching apply_mode_anacross convention) & compute stereo-free chemistry
    src_rows = np.asarray(rows, dtype=np.int64)[short_a]
    o_src = np.argsort(src_rows, kind="stable")
    smi_cache: dict[tuple[str, int], str] = sub_cache.setdefault("smiles", {})
    cand_key = str(candidates)
    need_rows = [int(x) for x in np.unique(src_rows) if (cand_key, int(x)) not in smi_cache]
    if need_rows:
        got_smis = smiles_loader(Path(candidates) / "candidates.parquet", np.asarray(need_rows, dtype=np.int64))
        smi_cache.update({(cand_key, r): (str(s) if s is not None else "") for r, s in zip(need_rows, got_smis)})
    smiles_short_arr = np.empty(len(short_a), dtype=object)
    smiles_short_arr[o_src] = [smi_cache[(cand_key, int(x))] for x in src_rows[o_src]]
    smiles_short = smiles_short_arr.tolist()

    eff_threads = max(1, min(int(threads or processes or 4), 6))
    n_proc = max(1, min(int(processes if processes is not None else eff_threads), 6))
    t_cand_chem = time.time()
    chem_cache: dict[str, dict[str, Any] | None] = sub_cache.setdefault("chem_cache", {})
    todo_c = sorted({s for s in smiles_short if s and (s not in chem_cache or not (chem_cache[s] or {}).get("ik14"))})
    if todo_c:
        chem_cache.update(compute_stereo_free_chem(todo_c, need_ik14=True, processes=n_proc))
    cand_chem_secs = round(time.time() - t_cand_chem, 2)

    mol_short = np.asarray(mol, dtype=np.int64)[short_a]
    keys_np = keys.to_numpy(zero_copy_only=False) if hasattr(keys, "to_numpy") else np.asarray(keys, dtype=object)
    keys_short = np.asarray(keys_np, dtype=object)[short_a]
    fk_short = np.asarray(col["formula_key"])[short_a]

    # Group shortlisted rows by molecule
    order = np.argsort(mol_short, kind="stable")
    ms_ord = mol_short[order]
    cuts = np.flatnonzero(np.r_[True, ms_ord[1:] != ms_ord[:-1], True]) if len(ms_ord) else np.zeros(1, np.int64)
    mol_groups: list[tuple[int, str, np.ndarray, frozenset[str]]] = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        loc = order[a:b]
        m_i = int(mol_short[loc[0]])
        mid = str(molecules[m_i])
        if not qspecs_of.get(mid):
            continue
        ks = {str(k) for k in keys_short[loc] if k}
        iks = {(chem_cache.get(smiles_short[j]) or {}).get("ik14", "") for j in loc.tolist()}
        iks.discard("")
        mol_groups.append((m_i, mid, loc, frozenset(ks | iks)))

    # 5. Parallel retrieval across molecules (Numba releases GIL!)
    t_ret = time.time()

    def _retrieve_mol(item: tuple[int, str, np.ndarray, frozenset[str]]):
        _, mid, _, excl = item
        specs = qspecs_of[mid]
        vis = index.make_visible(hides_pos.get(mid), hides_keys.get(mid))
        hits_by_mode: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray, float]]] = {mc: [] for mc in want_modes}
        for mz, it, prec, mass, sign in specs:
            for mc in want_modes:
                rcs, sims, dms = index.retrieve_scan_top_k(mz, it, prec, mass, sign, mc, vis, excl, k_max=K_ANALOGUES)
                hits_by_mode[mc].append((rcs, sims, dms, mass))
        return hits_by_mode

    n_workers = max(1, min(eff_threads, len(mol_groups))) if mol_groups else 1
    if n_workers > 1 and len(mol_groups) > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            retrieved_all = list(ex.map(_retrieve_mol, mol_groups))
    else:
        retrieved_all = [_retrieve_mol(g) for g in mol_groups]
    ret_secs = round(time.time() - t_ret, 2)

    # 6. Compute stereo-free chemistry ONLY for retrieved unique reference analogues!
    t_chem = time.time()
    ref_smis_needed: set[str] = set()
    for hits_by_mode in retrieved_all:
        for hlist in hits_by_mode.values():
            for rcs, _, _, _ in hlist:
                for c in rcs.tolist():
                    s = str(index.mol_smiles[int(c)])
                    if s and s not in chem_cache:
                        ref_smis_needed.add(s)
    if ref_smis_needed:
        chem_cache.update(compute_stereo_free_chem(sorted(ref_smis_needed), need_ik14=False, processes=n_proc))
    chem_secs = round(time.time() - t_chem, 2)

    # 7. Score each molecule in parallel (Numba kernels release GIL; disjoint per-mol `loc` slices)
    t_sc = time.time()
    pot = np.zeros(len(short_a), dtype=np.float64)
    cov = np.zeros(len(short_a), dtype=bool)

    def _score_one(pair: tuple[tuple[int, str, np.ndarray, frozenset[str]], dict[int, list]]):
        (_, _, loc, _), hits_by_mode = pair
        c_recs = [chem_cache.get(smiles_short[j]) for j in loc.tolist()]
        cand_pack = _pack_chem_batch(c_recs)
        fks = fk_short[loc]
        if base_mode == "sqrt":
            v, ok = _score_molecule_branch(hits_by_mode[0], cand_pack, fks, chem_cache, index.mol_smiles, GSTD_SQRT)
        elif base_mode == "mz05":
            v, ok = _score_molecule_branch(hits_by_mode[1], cand_pack, fks, chem_cache, index.mol_smiles, GSTD_MZ05)
        else:
            v0, ok0 = _score_molecule_branch(hits_by_mode[0], cand_pack, fks, chem_cache, index.mol_smiles, GSTD_SQRT)
            v1, ok1 = _score_molecule_branch(hits_by_mode[1], cand_pack, fks, chem_cache, index.mol_smiles, GSTD_MZ05)
            ok_u = ok0 | ok1
            if ok_u.any():
                raw_h = 0.5 * v0 + 0.5 * v1
                v_wf, ok = _center_within_formula(raw_h, fks, valid_mask=ok_u)
                v = v_wf / GSTD_HYB
            else:
                v, ok = np.zeros(len(loc), dtype=np.float64), np.zeros(len(loc), dtype=bool)
        return loc, v, ok

    pairs = list(zip(mol_groups, retrieved_all))
    if n_workers > 1 and len(pairs) > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            scored_all = list(ex.map(_score_one, pairs))
    else:
        scored_all = [_score_one(p) for p in pairs]

    n_cov_mols = 0
    for loc, v, ok in scored_all:
        if ok.any():
            pot[loc] = v
            cov[loc] = ok
            n_cov_mols += 1
    sc_secs = round(time.time() - t_sc, 2)

    # 8. Exact per-molecule variance-locked raw blend (stdR == 1.0, 0% prior shrinkage!)
    prior_s = np.nan_to_num(np.asarray(prior, dtype=np.float64)[short_a], nan=0.0)
    sp_base = np.nan_to_num(score_arr[short_a], nan=0.0) - prior_s
    sp_new, blend_stats = _variance_locked_raw_blend(sp_base, pot, mol_short, weight, covered=cov)
    out_score = score_arr.copy()
    out_score[short_a] = score_arr[short_a] + (sp_new - sp_base)

    keep1_info: dict[str, Any] = {"active": False}
    if keep1:
        frank_all = (
            np.asarray(col["formula_rank"], dtype=np.int64)
            if "formula_rank" in col
            else np.zeros(len(score_arr), dtype=np.int64)
        )
        frank_short = frank_all[short_a]
        n_locked = 0
        n_capped = 0
        for a, b in zip(cuts[:-1], cuts[1:]):
            loc = order[a:b]
            if len(loc) < 2 or not cov[loc].any():
                continue
            g_idx = short_a[loc]
            proj, was_capped = apply_keep1_projection(
                score_arr[g_idx], out_score[g_idx], frank_short[loc], row_order=g_idx
            )
            out_score[g_idx] = proj
            n_locked += 1
            if was_capped:
                n_capped += 1
        keep1_info = {"active": True, "molecules_locked": n_locked, "molecules_capped": n_capped}

    total_secs = round(time.time() - t0, 2)
    info = {
        "version": VERSION,
        "active": True,
        "mode": mode,
        "weight": weight,
        "idf_tables": {"path": idf_bundle["path"], "bytes": idf_bundle["bytes"], "sha256": idf_bundle["sha256"]},
        "extra_parquet": str(extra_pq) if extra_pq else None,
        "molecules_queried": len(mol_groups),
        "molecules_covered": n_cov_mols,
        "rows_covered": int(cov.sum()),
        "blend": blend_stats,
        "keep1": keep1_info,
        "seconds": {"cand_chem": cand_chem_secs, "retrieve": ret_secs, "ref_chem": chem_secs, "score": sc_secs, "total": total_secs},
    }
    log(
        f"  idf_modcos_ana ({mode}, w={weight:.3f}): covered {n_cov_mols:,}/{len(mol_groups):,} mols "
        f"({int(cov.sum()):,} rows, stdR_err={blend_stats['max_abs_std_ratio_err']:.2e}, {total_secs} s)"
    )
    return out_score, info, total_secs
