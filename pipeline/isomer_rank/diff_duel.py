"""Top-K Differential Peak Duel for MS/MS isomer reranking.

Compares top-K candidate structures head-to-head on a molecule's measured query spectra
(positive and/or negative, routed to matching simulated spectra) using only peaks where
finalists disagree, combining:

1. Positive differential evidence on observed query peaks (linear sqrt-intensity contrast
   or Li et al. spectral-entropy contrast, where shared peaks cancel identically).
2. Negative differential evidence on simulated peaks absent from the query (penalizing
   hallucinated peaks with L1 or L2-squared mass, while never rewarding empty simulations).
3. Optional hard disagreement stripping (zeroing peak bins with |I_A - I_B| < tau).
4. Zero-parameter inverse-isomer-frequency (IDF) peak weighting across the top-K finalists
   (discrete log(K / df) or continuous intensity rarity 1 - mean(I) / max(I)).
5. Tournament aggregation over all top-K opponents and over same-formula opponents only
   (mean net margin, pairwise-disagreement-normalized margin, and Copeland win rate), plus
   reusable per-candidate peak coverage / IDF diagnostics.

Every pairwise duel matrix M satisfies exact anti-symmetry: M(A, B) == -M(B, A) and
M(A, A) == 0, and peak clustering is strictly invariant to candidate ordering.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from pipeline.isomer_rank.simulated import (
    BELOW_PRECURSOR,
    FLOOR,
    ION_LOSS,
    MEASURED_TOP,
    SIMULATED_TOP,
    TOL_DA,
    TOL_PPM,
    _entropy_weights_glacier,
    merge_energy_spectra,
)

LN4 = float(np.log(4.0))
NORM_MODES = ("sqrt_l2", "entropy", "l1", "max_sqrt", "unnorm")
CONTRAST_MODES = ("linear", "entropy")
MISS_MODES = ("none", "l1", "l2")
IDF_MODES = ("none", "log_df", "smooth_log_df", "inv_mean")

try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*a, **k):
        return (lambda f: f) if not (a and callable(a[0])) else a[0]


@dataclass(frozen=True)
class DuelConfig:
    """Configuration for a zero-parameter or hard-threshold Differential Peak Duel."""

    norm: str = "entropy"
    contrast: str = "entropy"
    miss_mode: str = "l1"
    neg_weight: float = 0.5
    idf_mode: str = "none"
    tau: float = 0.0
    tol_da: float = TOL_DA
    tol_ppm: float = TOL_PPM
    below_precursor: float = BELOW_PRECURSOR
    sim_top: int = SIMULATED_TOP

    def __post_init__(self) -> None:
        if self.norm not in NORM_MODES:
            raise ValueError(f"norm {self.norm!r}: must be one of {NORM_MODES}")
        if self.contrast not in CONTRAST_MODES:
            raise ValueError(f"contrast {self.contrast!r}: must be one of {CONTRAST_MODES}")
        if self.contrast == "entropy" and self.norm != "entropy":
            raise ValueError("contrast='entropy' requires norm='entropy'")
        if self.miss_mode not in MISS_MODES:
            raise ValueError(f"miss_mode {self.miss_mode!r}: must be one of {MISS_MODES}")
        if self.idf_mode not in IDF_MODES:
            raise ValueError(f"idf_mode {self.idf_mode!r}: must be one of {IDF_MODES}")
        if self.tau < 0.0 or not np.isfinite(self.tau):
            raise ValueError(f"tau must be finite and >= 0, got {self.tau}")
        if self.neg_weight < 0.0 or not np.isfinite(self.neg_weight):
            raise ValueError(f"neg_weight must be finite and >= 0, got {self.neg_weight}")


@njit(cache=True)
def _norm_peaks(it: np.ndarray, norm_code: int) -> tuple[np.ndarray, bool]:
    """Normalize positive linear peak intensities.

    norm_code:
      0 = sqrt_l2:  sqrt(it) / ||sqrt(it)||_2
      1 = entropy:  Li et al. adaptive entropy-weighted L1 probabilities
      2 = l1:       it / sum(it)
      3 = max_sqrt: sqrt(it / max(it))
      4 = unnorm:   raw positive intensities unchanged (for shared-scaffold invariance tests)
    """
    n = it.shape[0]
    if n == 0:
        return np.zeros(0, np.float64), False
    if norm_code == 1:
        return _entropy_weights_glacier(it)
    out = np.empty(n, np.float64)
    if norm_code == 0:
        s = 0.0
        for i in range(n):
            v = it[i]
            if np.isfinite(v) and v > 0.0:
                s += v
                out[i] = np.sqrt(v)
            else:
                out[i] = 0.0
        if not np.isfinite(s) or s <= 0.0:
            return out, False
        inv = 1.0 / np.sqrt(s)
        for i in range(n):
            out[i] *= inv
        return out, True
    if norm_code == 2:
        s = 0.0
        for i in range(n):
            v = it[i]
            if np.isfinite(v) and v > 0.0:
                s += v
                out[i] = v
            else:
                out[i] = 0.0
        if not np.isfinite(s) or s <= 0.0:
            return out, False
        inv = 1.0 / s
        for i in range(n):
            out[i] *= inv
        return out, True
    if norm_code == 3:
        mx = 0.0
        for i in range(n):
            v = it[i]
            if np.isfinite(v) and v > mx:
                mx = v
        if not np.isfinite(mx) or mx <= 0.0:
            for i in range(n):
                out[i] = 0.0
            return out, False
        inv = 1.0 / mx
        for i in range(n):
            v = it[i]
            out[i] = np.sqrt(v * inv) if (np.isfinite(v) and v > 0.0) else 0.0
        return out, True
    # norm_code == 4: unnorm
    any_pos = False
    for i in range(n):
        v = it[i]
        if np.isfinite(v) and v > 0.0:
            out[i] = v
            any_pos = True
        else:
            out[i] = 0.0
    return out, any_pos


@njit(cache=True)
def _entropy_contrib(a: float, b: float) -> float:
    if a <= 0.0 or b <= 0.0:
        return 0.0
    ab = a + b
    return (ab * np.log(ab) - a * np.log(a) - b * np.log(b)) / LN4


@njit(cache=True)
def _match_query_sim(
    qmz: np.ndarray,
    qw: np.ndarray,
    smz: np.ndarray,
    sw: np.ndarray,
    tol_da: float,
    tol_ppm: float,
    use_entropy_weight: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Greedy 1-to-1 matching between sorted query peaks and sorted simulated peaks within
    max(tol_da, tol_ppm * 1e-6 * qmz[i]), strongest match contribution first (exact match
    to pipeline.isomer_rank.simulated).

    Returns:
      q_to_s: (nq,) int64 index of matched simulated peak, or -1 if unmatched
      s_used: (ns,) bool whether each simulated peak matched a query peak
    """
    nq, ns = qmz.shape[0], smz.shape[0]
    q_to_s = np.full(nq, -1, np.int64)
    s_used = np.zeros(ns, np.bool_)
    if nq == 0 or ns == 0:
        return q_to_s, s_used

    n = 0
    j0 = 0
    for i in range(nq):
        tol = tol_ppm * 1e-6 * qmz[i]
        if tol < tol_da:
            tol = tol_da
        lo = qmz[i] - tol
        hi = qmz[i] + tol
        while j0 < ns and smz[j0] < lo - 1e-9:
            j0 += 1
        j = j0
        while j < ns and smz[j] <= hi + 1e-9:
            if abs(qmz[i] - smz[j]) <= tol:
                n += 1
            j += 1
    if n == 0:
        return q_to_s, s_used

    pi = np.empty(n, np.int64)
    pj = np.empty(n, np.int64)
    w = np.empty(n, np.float64)
    k = 0
    j0 = 0
    for i in range(nq):
        tol = tol_ppm * 1e-6 * qmz[i]
        if tol < tol_da:
            tol = tol_da
        lo = qmz[i] - tol
        hi = qmz[i] + tol
        while j0 < ns and smz[j0] < lo - 1e-9:
            j0 += 1
        j = j0
        while j < ns and smz[j] <= hi + 1e-9:
            if abs(qmz[i] - smz[j]) <= tol:
                pi[k] = i
                pj[k] = j
                av = qw[i]
                bv = sw[j]
                if use_entropy_weight:
                    w[k] = _entropy_contrib(av, bv)
                else:
                    w[k] = av * bv
                k += 1
            j += 1

    order = np.argsort(-w, kind="mergesort")
    used_q = np.zeros(nq, np.bool_)
    for t in range(n):
        p = order[t]
        qi = pi[p]
        sj = pj[p]
        if used_q[qi] or s_used[sj]:
            continue
        if w[p] <= 0.0:
            continue
        used_q[qi] = True
        s_used[sj] = True
        q_to_s[qi] = sj
    return q_to_s, s_used


@njit(cache=True)
def _cluster_unmatched_peaks(
    all_mz: np.ndarray,
    all_val: np.ndarray,
    all_lin: np.ndarray,
    all_cand: np.ndarray,
    n_cand: int,
    tol_da: float,
    tol_ppm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strongest-peak-seeded symmetric clustering of unmatched simulated peaks across K candidates.

    Strictly invariant to candidate permutation: seed selection orders peaks by
    (-val, mz) so the cluster centers and memberships depend only on the multiset
    of (mz, val) values, never on candidate indices.
    """
    m = all_mz.shape[0]
    if m == 0:
        return (
            np.zeros(0, np.float64),
            np.zeros((n_cand, 0), np.float64),
            np.zeros((n_cand, 0), np.float64),
        )

    # Sort by mz ascending for binary search, and build seed order (-val, mz)
    mz_ord = np.argsort(all_mz, kind="mergesort")
    smz = all_mz[mz_ord]
    sval = all_val[mz_ord]
    slin = all_lin[mz_ord]
    scand = all_cand[mz_ord]

    # Stable sort on -sval preserves smz ascending order for equal sval!
    seed_ord = np.argsort(-sval, kind="mergesort")
    assigned = np.zeros(m, np.bool_)
    bin_id = np.empty(m, np.int64)
    seed_mzs = np.empty(m, np.float64)
    n_bins = 0

    for t in range(m):
        idx = seed_ord[t]
        if assigned[idx]:
            continue
        center = smz[idx]
        tol = tol_ppm * 1e-6 * center
        if tol < tol_da:
            tol = tol_da
        lo_mz = center - tol
        hi_mz = center + tol
        # Binary search left bound in smz
        lo = 0
        hi = m
        while lo < hi:
            mid = (lo + hi) >> 1
            if smz[mid] < lo_mz - 1e-9:
                lo = mid + 1
            else:
                hi = mid
        j = lo
        while j < m and smz[j] <= hi_mz + 1e-9:
            if not assigned[j] and abs(smz[j] - center) <= tol:
                assigned[j] = True
                bin_id[j] = n_bins
            j += 1
        seed_mzs[n_bins] = center
        n_bins += 1

    # Reorder bins by ascending m/z for clean, deterministic output
    out_mz = seed_mzs[:n_bins]
    bin_sort = np.argsort(out_mz, kind="mergesort")
    inv_bin = np.empty(n_bins, np.int64)
    for new_b in range(n_bins):
        inv_bin[bin_sort[new_b]] = new_b
    out_mz = out_mz[bin_sort]

    x_u = np.zeros((n_cand, n_bins), np.float64)
    x_u_lin = np.zeros((n_cand, n_bins), np.float64)
    for j in range(m):
        b = inv_bin[bin_id[j]]
        c = scand[j]
        x_u[c, b] += sval[j]
        x_u_lin[c, b] += slin[j]
    return out_mz, x_u, x_u_lin


@njit(cache=True)
def _compute_idf_weights(x_mat: np.ndarray, has_sim: np.ndarray, idf_code: int) -> np.ndarray:
    """Zero-parameter per-bin IDF weight across the K finalists with valid simulations.

    idf_code:
      0 = none:          1.0 everywhere
      1 = log_df:        log(K_valid / df(b)) where df counts candidates with x[k,b] > 0.01*max_k x[k,b]
      2 = smooth_log_df: log((K_valid + 1) / (df(b) + 1))
      3 = inv_mean:      1 - mean_{valid k}(x[k,b]) / max_{valid k}(x[k,b])
    """
    n_cand, n_bins = x_mat.shape
    w = np.ones(n_bins, np.float64)
    if idf_code == 0 or n_bins == 0:
        return w
    k_valid = 0
    for k in range(n_cand):
        if has_sim[k]:
            k_valid += 1
    if k_valid <= 1:
        return w
    for b in range(n_bins):
        mx = 0.0
        sm = 0.0
        for k in range(n_cand):
            if has_sim[k]:
                v = x_mat[k, b]
                sm += v
                if v > mx:
                    mx = v
        if mx <= 0.0:
            w[b] = 0.0
            continue
        if idf_code == 3:
            val = 1.0 - (sm / float(k_valid)) / mx
            w[b] = val if val > 0.0 else 0.0
        else:
            thr = 0.01 * mx
            df = 0
            for k in range(n_cand):
                if has_sim[k] and x_mat[k, b] > thr:
                    df += 1
            if df < 1:
                df = 1
            if idf_code == 1:
                w[b] = np.log(float(k_valid) / float(df))
            else:
                w[b] = np.log(float(k_valid + 1) / float(df + 1))
    return w


@njit(cache=True)
def _pairwise_duel_core(
    q_vec: np.ndarray,
    x_q: np.ndarray,
    x_u: np.ndarray,
    has_sim: np.ndarray,
    w_q: np.ndarray,
    w_u: np.ndarray,
    contrast_code: int,
    miss_code: int,
    tau: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly anti-symmetric (K, K) pairwise positive margin, negative margin,
    and symmetric total disagreement mass matrices for a single aligned spectrum."""
    k_cnt = x_q.shape[0]
    nq = x_q.shape[1]
    nu = x_u.shape[1]
    m_pos = np.zeros((k_cnt, k_cnt), np.float64)
    m_neg = np.zeros((k_cnt, k_cnt), np.float64)
    d_tot = np.zeros((k_cnt, k_cnt), np.float64)

    # Precompute entropy match contribution matrix when contrast_code == 1
    if contrast_code == 1:
        ent_q = np.zeros((k_cnt, nq), np.float64)
        for k in range(k_cnt):
            if not has_sim[k]:
                continue
            for i in range(nq):
                if x_q[k, i] > 0.0 and q_vec[i] > 0.0:
                    ent_q[k, i] = _entropy_contrib(q_vec[i], x_q[k, i])
    else:
        ent_q = np.zeros((1, 1), np.float64)

    for a in range(k_cnt):
        for b in range(a + 1, k_cnt):
            p_sum = 0.0
            n_sum = 0.0
            d_sum = 0.0
            for i in range(nq):
                va = x_q[a, i]
                vb = x_q[b, i]
                diff = va - vb
                adiff = abs(diff)
                if adiff >= tau and adiff > 0.0:
                    wi = w_q[i]
                    if wi > 0.0:
                        if contrast_code == 0:
                            p_sum += wi * q_vec[i] * diff
                        else:
                            p_sum += wi * (ent_q[a, i] - ent_q[b, i])
                        d_sum += wi * adiff
            if miss_code != 0 and has_sim[a] and has_sim[b]:
                for u in range(nu):
                    va = x_u[a, u]
                    vb = x_u[b, u]
                    diff = va - vb
                    adiff = abs(diff)
                    if adiff >= tau and adiff > 0.0:
                        wu = w_u[u]
                        if wu > 0.0:
                            if miss_code == 1:
                                n_sum -= wu * diff
                            else:
                                n_sum -= wu * (va * va - vb * vb)
                            d_sum += wu * adiff
            m_pos[a, b] = p_sum
            m_pos[b, a] = -p_sum
            m_neg[a, b] = n_sum
            m_neg[b, a] = -n_sum
            d_tot[a, b] = d_sum
            d_tot[b, a] = d_sum
    return m_pos, m_neg, d_tot


def prepare_query_peaks(
    mz: np.ndarray,
    it: np.ndarray,
    precursor_mz: float | None = None,
    adduct: str | None = None,
    below_precursor: float = BELOW_PRECURSOR,
    floor: float = FLOOR,
    measured_top: int = MEASURED_TOP,
    apply_filter: bool = True,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Filter, precursor-mask, and sort a raw query spectrum, returning (cut, mz, linear_it)."""
    mz_a = np.asarray(mz, np.float64)
    it_a = np.asarray(it, np.float64)
    if len(mz_a) == 0:
        return float("inf"), np.zeros(0, np.float64), np.zeros(0, np.float64)
    ok = np.isfinite(mz_a) & np.isfinite(it_a) & (it_a > 0.0)
    mz_a, it_a = mz_a[ok], it_a[ok]
    if len(mz_a) == 0:
        return float("inf"), np.zeros(0, np.float64), np.zeros(0, np.float64)
    ord_m = np.argsort(mz_a, kind="stable")
    mz_a, it_a = mz_a[ord_m], it_a[ord_m]
    if precursor_mz is not None and np.isfinite(precursor_mz) and precursor_mz > 0.0 and below_precursor > 0.0:
        ion_loss = ION_LOSS.get(adduct, 0.0) if adduct is not None else 0.0
        cut = float(precursor_mz) - ion_loss - float(below_precursor)
    else:
        cut = float("inf")
    if apply_filter:
        it_rel = it_a / it_a.max()
        keep = (it_rel >= floor) & (mz_a <= cut)
        mz_a, it_a = mz_a[keep], it_rel[keep]
        if len(mz_a) > measured_top:
            top_o = np.sort(np.argsort(-it_a, kind="stable")[:measured_top])
            mz_a, it_a = mz_a[top_o], it_a[top_o]
    else:
        keep = mz_a <= cut
        mz_a, it_a = mz_a[keep], it_a[keep]
    return cut, np.ascontiguousarray(mz_a, np.float64), np.ascontiguousarray(it_a, np.float64)


def prepare_sim_peaks(
    smz: np.ndarray,
    sit: np.ndarray,
    cut: float = float("inf"),
    sim_top: int = SIMULATED_TOP,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter simulated peaks below `cut`, keep positive finite top `sim_top`, sorted by m/z."""
    mz_a = np.asarray(smz, np.float64)
    it_a = np.asarray(sit, np.float64)
    if len(mz_a) == 0:
        return np.zeros(0, np.float64), np.zeros(0, np.float64)
    keep = np.isfinite(mz_a) & np.isfinite(it_a) & (it_a > 0.0) & (mz_a <= cut)
    mz_a, it_a = mz_a[keep], it_a[keep]
    if len(mz_a) == 0:
        return np.zeros(0, np.float64), np.zeros(0, np.float64)
    # Ensure sorted by m/z ascending
    if len(mz_a) > 1 and np.any(np.diff(mz_a) < 0.0):
        o = np.argsort(mz_a, kind="stable")
        mz_a, it_a = mz_a[o], it_a[o]
    if sim_top > 0 and len(mz_a) > sim_top:
        top_o = np.sort(np.argsort(-it_a, kind="stable")[:sim_top])
        mz_a, it_a = mz_a[top_o], it_a[top_o]
    return np.ascontiguousarray(mz_a, np.float64), np.ascontiguousarray(it_a, np.float64)


@dataclass
class AlignedSpectrum:
    """Unified (K+1)-way peak alignment of one query spectrum and K candidate simulations."""

    mz_q: np.ndarray       # (nq,) query peak m/z
    q_lin: np.ndarray      # (nq,) query linear intensities (sum = 1 if non-empty, or raw if unnorm)
    q_vec: np.ndarray      # (nq,) query normalized intensities under `norm`
    x_q: np.ndarray        # (K, nq) candidate normalized intensities matched to query peaks
    x_q_lin: np.ndarray    # (K, nq) candidate raw linear intensities matched to query peaks
    mz_u: np.ndarray       # (nu,) unmatched simulated peak cluster m/z
    x_u: np.ndarray        # (K, nu) candidate normalized intensities on unmatched bins
    x_u_lin: np.ndarray    # (K, nu) candidate raw linear intensities on unmatched bins
    has_sim: np.ndarray    # (K,) bool whether candidate had a non-empty simulation below cut
    sim_lin_sum: np.ndarray  # (K,) total simulated linear intensity below cut
    sim_norm_sum: np.ndarray  # (K,) total simulated normalized intensity below cut
    sim_n_strong_miss: np.ndarray  # (K,) count of unmatched sim peaks >= 5% of base peak
    norm: str


def align_spectrum_candidates(
    qmz: np.ndarray,
    qit_lin: np.ndarray,
    sims: Sequence[tuple[np.ndarray, np.ndarray]],
    cut: float = float("inf"),
    norm: str = "entropy",
    tol_da: float = TOL_DA,
    tol_ppm: float = TOL_PPM,
    sim_top: int = SIMULATED_TOP,
) -> AlignedSpectrum:
    """Align 1 query spectrum with K candidate simulated spectra under `norm`."""
    norm_code = NORM_MODES.index(norm)
    use_ent_match = (norm_code == 1)
    k_cnt = len(sims)
    qmz_c = np.ascontiguousarray(qmz, np.float64)
    qit_c = np.ascontiguousarray(qit_lin, np.float64)
    nq = len(qmz_c)
    q_vec, q_ok = _norm_peaks(qit_c, norm_code)
    if not q_ok:
        q_vec = np.zeros(nq, np.float64)
    q_lin_sum = float(np.sum(qit_c)) if nq > 0 else 0.0
    q_lin_frac = (qit_c / q_lin_sum) if q_lin_sum > 0.0 else np.zeros(nq, np.float64)

    x_q = np.zeros((k_cnt, nq), np.float64)
    x_q_lin = np.zeros((k_cnt, nq), np.float64)
    has_sim = np.zeros(k_cnt, np.bool_)
    sim_lin_sum = np.zeros(k_cnt, np.float64)
    sim_norm_sum = np.zeros(k_cnt, np.float64)
    sim_n_strong_miss = np.zeros(k_cnt, np.float64)

    u_mzs = []
    u_vals = []
    u_lins = []
    u_cands = []

    for k in range(k_cnt):
        smz_raw, sit_raw = sims[k]
        smz, sit = prepare_sim_peaks(smz_raw, sit_raw, cut=cut, sim_top=sim_top)
        if len(smz) == 0:
            continue
        s_vec, s_ok = _norm_peaks(sit, norm_code)
        if not s_ok:
            continue
        has_sim[k] = True
        sim_lin_sum[k] = float(np.sum(sit))
        sim_norm_sum[k] = float(np.sum(s_vec))
        s_max = float(np.max(sit))

        q_to_s, s_used = _match_query_sim(qmz_c, q_vec, smz, s_vec, float(tol_da), float(tol_ppm), use_ent_match)
        for i in range(nq):
            sj = q_to_s[i]
            if sj >= 0:
                x_q[k, i] = s_vec[sj]
                x_q_lin[k, i] = sit[sj]
        unmatched = np.flatnonzero(~s_used)
        if len(unmatched) > 0:
            u_mzs.append(smz[unmatched])
            u_vals.append(s_vec[unmatched])
            u_lins.append(sit[unmatched])
            u_cands.append(np.full(len(unmatched), k, np.int64))
            sim_n_strong_miss[k] = float(np.sum(sit[unmatched] >= 0.05 * s_max))

    if u_mzs:
        all_mz = np.concatenate(u_mzs)
        all_val = np.concatenate(u_vals)
        all_lin = np.concatenate(u_lins)
        all_cand = np.concatenate(u_cands)
        mz_u, x_u, x_u_lin = _cluster_unmatched_peaks(
            all_mz, all_val, all_lin, all_cand, k_cnt, float(tol_da), float(tol_ppm),
        )
    else:
        mz_u = np.zeros(0, np.float64)
        x_u = np.zeros((k_cnt, 0), np.float64)
        x_u_lin = np.zeros((k_cnt, 0), np.float64)

    return AlignedSpectrum(
        mz_q=qmz_c,
        q_lin=q_lin_frac,
        q_vec=q_vec,
        x_q=x_q,
        x_q_lin=x_q_lin,
        mz_u=mz_u,
        x_u=x_u,
        x_u_lin=x_u_lin,
        has_sim=has_sim,
        sim_lin_sum=sim_lin_sum,
        sim_norm_sum=sim_norm_sum,
        sim_n_strong_miss=sim_n_strong_miss,
        norm=norm,
    )


def duel_matrices_for_aligned(
    aligned: AlignedSpectrum,
    cfg: DuelConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (M_pos, M_neg, D_tot) pairwise (K, K) matrices for one aligned spectrum."""
    if aligned.norm != cfg.norm:
        raise ValueError(f"AlignedSpectrum norm {aligned.norm!r} != DuelConfig norm {cfg.norm!r}")
    idf_code = IDF_MODES.index(cfg.idf_mode)
    contrast_code = CONTRAST_MODES.index(cfg.contrast)
    miss_code = MISS_MODES.index(cfg.miss_mode)
    w_q = _compute_idf_weights(aligned.x_q, aligned.has_sim, idf_code)
    w_u = _compute_idf_weights(aligned.x_u, aligned.has_sim, idf_code)
    return _pairwise_duel_core(
        aligned.q_vec, aligned.x_q, aligned.x_u, aligned.has_sim,
        w_q, w_u, contrast_code, miss_code, float(cfg.tau),
    )


def aggregate_tournament(
    m_pos: np.ndarray,
    m_neg: np.ndarray,
    d_tot: np.ndarray,
    neg_weight: float = 0.5,
    formula_keys: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Aggregate (K, K) anti-symmetric pairwise duel matrices into per-candidate scores.

    Computes both all-finalist tournament scores and same-formula-only tournament scores.
    """
    k_cnt = m_pos.shape[0]
    m_net = m_pos + float(neg_weight) * m_neg
    with np.errstate(divide="ignore", invalid="ignore"):
        m_norm = np.where(d_tot > 1e-12, m_net / np.where(d_tot > 1e-12, d_tot, 1.0), 0.0)
    # Enforce exact zero diagonal
    np.fill_diagonal(m_norm, 0.0)

    def _agg(mask: np.ndarray) -> dict[str, np.ndarray]:
        deg = mask.sum(axis=1)
        pos_m = np.zeros(k_cnt, np.float64)
        neg_m = np.zeros(k_cnt, np.float64)
        net_m = np.zeros(k_cnt, np.float64)
        nrm_m = np.zeros(k_cnt, np.float64)
        win_r = np.full(k_cnt, 0.5, np.float64)
        wins = np.where(m_net > 1e-15, 1.0, np.where(m_net < -1e-15, 0.0, 0.5))
        for i in range(k_cnt):
            di = int(deg[i])
            if di > 0:
                mi = mask[i]
                pos_m[i] = float(m_pos[i, mi].sum()) / di
                neg_m[i] = float(m_neg[i, mi].sum()) / di
                net_m[i] = float(m_net[i, mi].sum()) / di
                nrm_m[i] = float(m_norm[i, mi].sum()) / di
                win_r[i] = float(wins[i, mi].sum()) / di
        return {
            "pos_diff_margin": pos_m,
            "neg_diff_margin": neg_m,
            "net_duel_margin": net_m,
            "norm_duel_margin": nrm_m,
            "win_rate": win_r,
            "n_opponents": deg.astype(np.int32),
        }

    all_mask = ~np.eye(k_cnt, dtype=bool)
    res = _agg(all_mask)
    if formula_keys is not None:
        fk = np.asarray(formula_keys)
        sf_mask = (fk[:, None] == fk[None, :]) & all_mask
        sf = _agg(sf_mask)
        res["same_formula_pos_margin"] = sf["pos_diff_margin"]
        res["same_formula_neg_margin"] = sf["neg_diff_margin"]
        res["same_formula_net_margin"] = sf["net_duel_margin"]
        res["same_formula_norm_margin"] = sf["norm_duel_margin"]
        res["same_formula_win_rate"] = sf["win_rate"]
        res["same_formula_opponents"] = sf["n_opponents"]
    return res


def candidate_peak_diagnostics(
    aligned_list: Sequence[AlignedSpectrum],
    aligned_l2_list: Sequence[AlignedSpectrum] | None = None,
) -> dict[str, np.ndarray]:
    """Reusable per-candidate peak coverage, unexplained-peak, and IDF-weighted diagnostics
    averaged across a molecule's routed spectra (suitable for Structure 3 SetRank).

    `aligned_list` should be entropy-normalized alignments; if `aligned_l2_list` (sqrt_l2)
    is also supplied, exact GLACIER cosine and hybrid scores are computed alongside entropy.
    """
    if not aligned_list:
        return {}
    k_cnt = aligned_list[0].x_q.shape[0]
    n_spec = len(aligned_list)

    fwd_lin = np.zeros(k_cnt, np.float64)
    fwd_ent = np.zeros(k_cnt, np.float64)
    rev_miss_lin = np.zeros(k_cnt, np.float64)
    rev_miss_ent = np.zeros(k_cnt, np.float64)
    matched_frac = np.zeros(k_cnt, np.float64)
    strong_miss_cnt = np.zeros(k_cnt, np.float64)
    idf_ent_logdf = np.zeros(k_cnt, np.float64)
    idf_ent_invmean = np.zeros(k_cnt, np.float64)
    idf_miss_invmean = np.zeros(k_cnt, np.float64)
    glacier_ent = np.zeros(k_cnt, np.float64)
    glacier_cos = np.zeros(k_cnt, np.float64)
    idf_cos_invmean = np.zeros(k_cnt, np.float64)
    rev_miss_l2 = np.zeros(k_cnt, np.float64)

    for idx_s, al in enumerate(aligned_list):
        nq = len(al.mz_q)
        w_q_log = _compute_idf_weights(al.x_q, al.has_sim, IDF_MODES.index("log_df"))
        w_q_inv = _compute_idf_weights(al.x_q, al.has_sim, IDF_MODES.index("inv_mean"))
        w_u_inv = _compute_idf_weights(al.x_u, al.has_sim, IDF_MODES.index("inv_mean"))

        for k in range(k_cnt):
            if not al.has_sim[k]:
                rev_miss_lin[k] += 1.0
                rev_miss_ent[k] += 1.0
                continue
            matched_mask = al.x_q[k] > 0.0
            if nq > 0:
                matched_frac[k] += float(matched_mask.sum()) / nq
                fwd_lin[k] += float(al.q_lin[matched_mask].sum())
                fwd_ent[k] += float(al.q_vec[matched_mask].sum())
            if al.sim_lin_sum[k] > 0.0:
                matched_sim_lin = float(al.x_q_lin[k].sum())
                rev_miss_lin[k] += max(0.0, 1.0 - matched_sim_lin / al.sim_lin_sum[k])
            else:
                rev_miss_lin[k] += 1.0
            rev_miss_ent[k] += float(al.x_u[k].sum())
            strong_miss_cnt[k] += al.sim_n_strong_miss[k]

            # Exact entropy similarity and IDF-weighted entropy matches
            es = 0.0
            es_log = 0.0
            es_inv = 0.0
            for i in range(nq):
                xk = al.x_q[k, i]
                qi = al.q_vec[i]
                if xk > 0.0 and qi > 0.0:
                    ec = _entropy_contrib(qi, xk)
                    es += ec
                    es_log += w_q_log[i] * ec
                    es_inv += w_q_inv[i] * ec
            glacier_ent[k] += min(1.0, max(0.0, es))
            idf_ent_logdf[k] += es_log
            idf_ent_invmean[k] += es_inv
            if len(w_u_inv) > 0:
                idf_miss_invmean[k] += float(np.dot(w_u_inv, al.x_u[k]))

        if aligned_l2_list is not None:
            al2 = aligned_l2_list[idx_s]
            w_q_inv2 = _compute_idf_weights(al2.x_q, al2.has_sim, IDF_MODES.index("inv_mean"))
            for k in range(k_cnt):
                if not al2.has_sim[k]:
                    rev_miss_l2[k] += 1.0
                    continue
                glacier_cos[k] += float(np.dot(al2.q_vec, al2.x_q[k]))
                idf_cos_invmean[k] += float(np.dot(w_q_inv2 * al2.q_vec, al2.x_q[k]))
                rev_miss_l2[k] += float(np.sum(al2.x_u[k] * al2.x_u[k]))

    inv_n = 1.0 / float(n_spec)
    out = {
        "fwd_explained_intensity": fwd_lin * inv_n,
        "fwd_explained_entropy_mass": fwd_ent * inv_n,
        "rev_missing_intensity": rev_miss_lin * inv_n,
        "rev_missing_entropy_mass": rev_miss_ent * inv_n,
        "matched_peak_frac": matched_frac * inv_n,
        "strong_missing_peaks": strong_miss_cnt * inv_n,
        "idf_matched_score": idf_ent_logdf * inv_n,
        "idf_invmean_entropy_score": idf_ent_invmean * inv_n,
        "idf_missing_penalty": idf_miss_invmean * inv_n,
        "glacier_entropy": glacier_ent * inv_n,
    }
    if aligned_l2_list is not None:
        out["glacier_cosine"] = glacier_cos * inv_n
        out["glacier_hybrid"] = 0.5 * (glacier_cos + glacier_ent) * inv_n
        out["idf_invmean_cosine_score"] = idf_cos_invmean * inv_n
        out["rev_missing_l2"] = rev_miss_l2 * inv_n
    return out


def resolve_candidate_sim_for_spectrum(
    entry: tuple,
    smiles: str,
    pos_sims_by_energy: dict[float, dict],
    neg_sims_by_key: dict[tuple[str, float, str], dict] | None = None,
    neg_sims_fallback: dict | None = None,
    merged_cache: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve candidate `smiles`'s simulated (mz, intensity) for one routed query spectrum entry
    from `simulated.query_spectra_routed` (matching Wave 1 `s3_arm3` / `s2_neg` routing)."""
    shift, fam, plan = entry[3], entry[4], entry[5]
    empty = (np.zeros(0, np.float64), np.zeros(0, np.float64))
    if fam == "N":
        if neg_sims_by_key is not None:
            neg_ad = entry[6] if len(entry) >= 7 and entry[6] is not None else "[M-H]-"
            neg_inst = entry[7] if len(entry) >= 8 and entry[7] is not None else "timsTOF"
            if len(plan) == 1:
                ev = plan[0][0]
                return neg_sims_by_key.get((neg_ad, ev, neg_inst), {}).get(smiles, empty)
            mkey = ("N", smiles, neg_ad, neg_inst, plan)
            if merged_cache is not None and mkey in merged_cache:
                return merged_cache[mkey]
            parts = [
                (*neg_sims_by_key.get((neg_ad, ev, neg_inst), {}).get(smiles, empty), wt)
                for ev, wt in plan
            ]
            merged = merge_energy_spectra(parts)
            if merged_cache is not None:
                merged_cache[mkey] = merged
            return merged
        if neg_sims_fallback is not None and smiles in neg_sims_fallback:
            smz, sit = neg_sims_fallback[smiles]
            return np.asarray(smz, np.float64) + float(shift), np.asarray(sit, np.float64)
        return empty
    # Positive family ("H")
    if len(plan) == 1:
        ev = plan[0][0]
        return pos_sims_by_energy.get(ev, {}).get(smiles, empty)
    mkey = ("H", smiles, plan)
    if merged_cache is not None and mkey in merged_cache:
        return merged_cache[mkey]
    parts = [
        (*pos_sims_by_energy.get(ev, {}).get(smiles, empty), wt)
        for ev, wt in plan
    ]
    merged = merge_energy_spectra(parts)
    if merged_cache is not None:
        merged_cache[mkey] = merged
    return merged


def score_molecule_duels(
    routed_spectra: Sequence[tuple],
    candidate_smiles: Sequence[str],
    pos_sims_by_energy: dict[float, dict],
    configs: dict[str, DuelConfig],
    neg_sims_by_key: dict[tuple[str, float, str], dict] | None = None,
    neg_sims_fallback: dict | None = None,
    formula_keys: np.ndarray | None = None,
    compute_diagnostics: bool = True,
) -> dict[str, dict[str, np.ndarray]]:
    """Run one or more DuelConfigs + optional diagnostics for a molecule's K finalists.

    Aligns each query spectrum once per unique `norm` mode in `configs` (plus `entropy`
    and `sqrt_l2` when `compute_diagnostics=True`), then evaluates all configs cleanly
    on the exact same aligned peak matrices.
    """
    k_cnt = len(candidate_smiles)
    if k_cnt == 0 or not routed_spectra:
        empty_res: dict[str, dict[str, np.ndarray]] = {}
        zeros = np.zeros(k_cnt, np.float64)
        for cname in configs:
            d = {
                "pos_diff_margin": zeros.copy(),
                "neg_diff_margin": zeros.copy(),
                "net_duel_margin": zeros.copy(),
                "norm_duel_margin": zeros.copy(),
                "win_rate": np.full(k_cnt, 0.5, np.float64),
                "n_opponents": np.zeros(k_cnt, np.int32),
            }
            if formula_keys is not None:
                d["same_formula_pos_margin"] = zeros.copy()
                d["same_formula_neg_margin"] = zeros.copy()
                d["same_formula_net_margin"] = zeros.copy()
                d["same_formula_norm_margin"] = zeros.copy()
                d["same_formula_win_rate"] = np.full(k_cnt, 0.5, np.float64)
                d["same_formula_opponents"] = np.zeros(k_cnt, np.int32)
            empty_res[cname] = d
        if compute_diagnostics:
            empty_res["_diagnostics"] = {
                k: zeros.copy()
                for k in (
                    "fwd_explained_intensity", "fwd_explained_entropy_mass",
                    "rev_missing_intensity", "rev_missing_entropy_mass",
                    "matched_peak_frac", "strong_missing_peaks",
                    "idf_matched_score", "idf_invmean_entropy_score",
                    "idf_missing_penalty", "glacier_entropy",
                    "glacier_cosine", "glacier_hybrid",
                    "idf_invmean_cosine_score", "rev_missing_l2",
                )
            }
        return empty_res

    need_norms = sorted({cfg.norm for cfg in configs.values()} | ({"entropy", "sqrt_l2"} if compute_diagnostics else set()))
    merged_cache: dict = {}
    aligned_by_norm: dict[str, list[AlignedSpectrum]] = {nm: [] for nm in need_norms}

    # Resolve each spectrum's K simulated spectra once
    for entry in routed_spectra:
        cut, qmz, q_sqrt_w = entry[0], entry[1], entry[2]
        q_lin = np.ascontiguousarray(q_sqrt_w * q_sqrt_w, np.float64)
        sims_k = [
            resolve_candidate_sim_for_spectrum(
                entry, smi, pos_sims_by_energy,
                neg_sims_by_key=neg_sims_by_key,
                neg_sims_fallback=neg_sims_fallback,
                merged_cache=merged_cache,
            )
            for smi in candidate_smiles
        ]
        for nm in need_norms:
            # Use first matching config tolerances if present, else defaults
            tol_da, tol_ppm, sim_top = TOL_DA, TOL_PPM, SIMULATED_TOP
            for cfg in configs.values():
                if cfg.norm == nm:
                    tol_da, tol_ppm, sim_top = cfg.tol_da, cfg.tol_ppm, cfg.sim_top
                    break
            aligned_by_norm[nm].append(
                align_spectrum_candidates(qmz, q_lin, sims_k, cut=cut, norm=nm, tol_da=tol_da, tol_ppm=tol_ppm, sim_top=sim_top)
            )

    n_spec = float(len(routed_spectra))
    out: dict[str, dict[str, np.ndarray]] = {}
    for cname, cfg in configs.items():
        m_pos_sum = np.zeros((k_cnt, k_cnt), np.float64)
        m_neg_sum = np.zeros((k_cnt, k_cnt), np.float64)
        d_tot_sum = np.zeros((k_cnt, k_cnt), np.float64)
        for al in aligned_by_norm[cfg.norm]:
            mp, mn, dt = duel_matrices_for_aligned(al, cfg)
            m_pos_sum += mp
            m_neg_sum += mn
            d_tot_sum += dt
        m_pos_mean = m_pos_sum / n_spec
        m_neg_mean = m_neg_sum / n_spec
        d_tot_mean = d_tot_sum / n_spec
        out[cname] = aggregate_tournament(
            m_pos_mean, m_neg_mean, d_tot_mean,
            neg_weight=cfg.neg_weight, formula_keys=formula_keys,
        )

    if compute_diagnostics:
        out["_diagnostics"] = candidate_peak_diagnostics(
            aligned_by_norm["entropy"], aligned_by_norm["sqrt_l2"],
        )
    return out


def pairwise_duel(
    qmz: np.ndarray,
    qit: np.ndarray,
    sim_a_mz: np.ndarray,
    sim_a_it: np.ndarray,
    sim_b_mz: np.ndarray,
    sim_b_it: np.ndarray,
    cfg: DuelConfig | None = None,
    precursor_mz: float | None = None,
    adduct: str | None = None,
    apply_query_filter: bool = True,
) -> dict[str, float]:
    """Direct single-spectrum pairwise duel between two candidates A and B."""
    cfg = cfg or DuelConfig()
    cut, qm, ql = prepare_query_peaks(
        qmz, qit, precursor_mz=precursor_mz, adduct=adduct,
        below_precursor=cfg.below_precursor, apply_filter=apply_query_filter,
    )
    if len(qm) == 0:
        return {"pos_margin": 0.0, "neg_margin": 0.0, "net_margin": 0.0, "norm_margin": 0.0, "disagreement": 0.0}
    al = align_spectrum_candidates(
        qm, ql, [(sim_a_mz, sim_a_it), (sim_b_mz, sim_b_it)],
        cut=cut, norm=cfg.norm, tol_da=cfg.tol_da, tol_ppm=cfg.tol_ppm, sim_top=cfg.sim_top,
    )
    m_pos, m_neg, d_tot = duel_matrices_for_aligned(al, cfg)
    pm = float(m_pos[0, 1])
    nm = float(m_neg[0, 1])
    net = pm + float(cfg.neg_weight) * nm
    dis = float(d_tot[0, 1])
    nrm = (net / dis) if dis > 1e-12 else 0.0
    return {"pos_margin": pm, "neg_margin": nm, "net_margin": net, "norm_margin": nrm, "disagreement": dis}


def explain_pair_duel(
    aligned: AlignedSpectrum,
    idx_a: int,
    idx_b: int,
    cfg: DuelConfig,
    top_n: int = 8,
) -> list[dict]:
    """Return the top disagreeing peak bins driving the duel between candidate `idx_a` and `idx_b`."""
    idf_code = IDF_MODES.index(cfg.idf_mode)
    contrast_code = CONTRAST_MODES.index(cfg.contrast)
    miss_code = MISS_MODES.index(cfg.miss_mode)
    w_q = _compute_idf_weights(aligned.x_q, aligned.has_sim, idf_code)
    w_u = _compute_idf_weights(aligned.x_u, aligned.has_sim, idf_code)

    peaks: list[dict] = []
    for i in range(len(aligned.mz_q)):
        va = float(aligned.x_q[idx_a, i])
        vb = float(aligned.x_q[idx_b, i])
        diff = va - vb
        if abs(diff) < cfg.tau or abs(diff) == 0.0:
            continue
        wi = float(w_q[i])
        qi = float(aligned.q_vec[i])
        if contrast_code == 0:
            contrib = wi * qi * diff
        else:
            contrib = wi * (_entropy_contrib(qi, va) - _entropy_contrib(qi, vb))
        if abs(contrib) > 0.0:
            peaks.append({
                "mz": round(float(aligned.mz_q[i]), 4),
                "kind": "query_present",
                "q_norm": round(qi, 4),
                "q_lin": round(float(aligned.q_lin[i]), 4),
                "a_norm": round(va, 4),
                "b_norm": round(vb, 4),
                "idf_w": round(wi, 4),
                "contrib": round(float(contrib), 5),
            })
    if miss_code != 0 and aligned.has_sim[idx_a] and aligned.has_sim[idx_b]:
        for u in range(len(aligned.mz_u)):
            va = float(aligned.x_u[idx_a, u])
            vb = float(aligned.x_u[idx_b, u])
            diff = va - vb
            if abs(diff) < cfg.tau or abs(diff) == 0.0:
                continue
            wu = float(w_u[u])
            raw = -wu * diff if miss_code == 1 else -wu * (va * va - vb * vb)
            contrib = float(cfg.neg_weight) * raw
            if abs(contrib) > 0.0:
                peaks.append({
                    "mz": round(float(aligned.mz_u[u]), 4),
                    "kind": "sim_missing",
                    "q_norm": 0.0,
                    "q_lin": 0.0,
                    "a_norm": round(va, 4),
                    "b_norm": round(vb, 4),
                    "idf_w": round(wu, 4),
                    "contrib": round(float(contrib), 5),
                })
    peaks.sort(key=lambda d: abs(d["contrib"]), reverse=True)
    return peaks[:top_n]
