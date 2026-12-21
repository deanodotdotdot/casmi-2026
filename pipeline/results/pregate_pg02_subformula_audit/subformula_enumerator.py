"""Fast Numba parent-constrained subformula enumerator across all 10 adducts and 10 elements.

Supports:
  - Elements: C, H, N, O, P, S, F, Cl, Br, I (in pipeline.formula.rules.ELEMENTS order)
  - All 10 test adducts:
      [M+H]+, [M+Na]+, [M+K]+, [M+NH4]+, [M-H2O+H]+, [M-2H2O+H]+,
      [M-H]-, [M+CH2O2-H]-, [M+Cl]-, [M-H2O-H]-
  - Three grammar modes:
      M0 (0): strict even-electron subformula retaining the adduct carrier
      M1 (1): M0 + adduct-carrier loss (e.g., [F+H]+ from [M+Na]+/[M+K]+/[M+NH4]+,
              [F-H]- from [M+CH2O2-H]-/[M+Cl]-)
      M2 (2): M1 + +-1..2 H. radical / H-transfer shifts (odd-electron ions allowed,
              RDBE_ion >= -0.5, including homolytic carrier loss [M].- from Cl-/formate)

Core algorithmic insight:
  Because C has exact monoisotopic mass 12.0 Da and H has 1.00782503207 Da (dH = 0.00782503207),
  for any fixed heteroatom tuple (N, O, P, S, F, Cl, Br, I) and mass window [rem_lo, rem_hi],
  the integer nominal mass K = 12*c + h takes at most ceil(H_max * dH) + 1 (~2-3) values,
  and for each K, h is pinned to a tiny interval with (K - h) % 12 == 0 (at most 0-1 hits).
  Thus (C, H) are solved in O(1) per heteroatom tuple with zero inner C/H loops.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from numba import njit

from pipeline.formula.elements import MASS
from pipeline.formula.rules import ELEMENTS, INDEX, MASSES, parse_formula

ADDUCT_LIST: tuple[str, ...] = (
    "[M+H]+",
    "[M+Na]+",
    "[M+K]+",
    "[M+NH4]+",
    "[M-H2O+H]+",
    "[M-2H2O+H]+",
    "[M-H]-",
    "[M+CH2O2-H]-",
    "[M+Cl]-",
    "[M-H2O-H]-",
)
ADDUCT_TO_ID: dict[str, int] = {a: i for i, a in enumerate(ADDUCT_LIST)}

ELECTRON: float = 0.000548579909
M_C: float = float(MASS["C"])  # 12.0
M_H: float = float(MASS["H"])  # 1.00782503207
D_H: float = M_H - 1.0         # 0.00782503207
M_N: float = float(MASS["N"])
M_O: float = float(MASS["O"])
M_P: float = float(MASS["P"])
M_S: float = float(MASS["S"])
M_F: float = float(MASS["F"])
M_CL: float = float(MASS["Cl"])
M_BR: float = float(MASS["Br"])
M_I: float = float(MASS["I"])

PROTON: float = M_H - ELECTRON                        # 1.007276452
NA_ION: float = float(MASS["Na"]) - ELECTRON          # 22.989220701
K_ION: float = float(MASS["K"]) - ELECTRON            # 38.963158100
NH4_ION: float = M_N + 4.0 * M_H - ELECTRON           # 18.033825553
HCOO_ION: float = M_C + M_H + 2.0 * M_O + ELECTRON    # 44.998202851  (= HCOOH - PROTON)
CL_ION: float = M_CL + ELECTRON                       # 34.969401260

# Bit packing for canonical ion key deduplication:
# 10 elements (C, H_ion, N, O, P, S, F, Cl, Br, I) + 2-bit metal tag (0=none, 1=Na, 2=K)
# Bit widths: C:7, H:10, N:6, O:7, P:5, S:5, F:6, Cl:6, Br:5, I:5, metal:2 -> total 64 bits
_SHIFTS = np.array([57, 47, 41, 34, 29, 24, 18, 12, 7, 2, 0], dtype=np.uint64)

MAX_CANDS_PER_PEAK: int = 2048


@njit(cache=False)
def _pack_ion_key(
    c: int,
    h_ion: int,
    n: int,
    o: int,
    p: int,
    s: int,
    f: int,
    cl: int,
    br: int,
    i_cnt: int,
    metal: int,
) -> np.uint64:
    return (
        (np.uint64(c) << np.uint64(57))
        | (np.uint64(h_ion) << np.uint64(47))
        | (np.uint64(n) << np.uint64(41))
        | (np.uint64(o) << np.uint64(34))
        | (np.uint64(p) << np.uint64(29))
        | (np.uint64(s) << np.uint64(24))
        | (np.uint64(f) << np.uint64(18))
        | (np.uint64(cl) << np.uint64(12))
        | (np.uint64(br) << np.uint64(7))
        | (np.uint64(i_cnt) << np.uint64(2))
        | np.uint64(metal)
    )


@njit(cache=False)
def _enum_channel_into_buf(
    target_mz: float,
    tol_da: float,
    carrier_shift: float,
    p_c: int,
    p_h: int,
    p_n: int,
    p_o: int,
    p_p: int,
    p_s: int,
    p_f: int,
    p_cl: int,
    p_br: int,
    p_i: int,
    add_c: int,
    add_h: int,
    add_n: int,
    add_o: int,
    add_cl: int,
    metal_tag: int,
    min_h_neutral: int,
    require_nonempty: int,
    even_mode: int,
    odd_mode: int,
    rdbe2_min_even: int,
    rdbe2_min_odd: int,
    out_keys: np.ndarray,
    out_modes: np.ndarray,
    out_err_da: np.ndarray,
    n_found: int,
) -> int:
    """Enumerate all neutral subformulas F <= P in [target_mz - carrier_shift +- tol_da].

    Appends/deduplicates into out_keys/out_modes/out_err_da (keeping strictest mode if duplicate).
    rdbe2 = 2*c - (h + x) + (n + p) + 2  (exact integer = 2 * RDBE(F)).
    """
    base_target = target_mz - carrier_shift
    lo_all = base_target - tol_da
    hi_all = base_target + tol_da
    if hi_all < -1e-9:
        return n_found

    max_h_dh = float(p_h) * D_H

    # Nested loops over heteroatoms heaviest first: I, Br, Cl, S, P, F, O, N
    for ic in range(p_i + 1):
        m_i = ic * M_I
        if m_i > hi_all:
            break
        for brc in range(p_br + 1):
            m_br = m_i + brc * M_BR
            if m_br > hi_all:
                break
            for clc in range(p_cl + 1):
                m_cl = m_br + clc * M_CL
                if m_cl > hi_all:
                    break
                for sc in range(p_s + 1):
                    m_s = m_cl + sc * M_S
                    if m_s > hi_all:
                        break
                    for pc in range(p_p + 1):
                        m_p = m_s + pc * M_P
                        if m_p > hi_all:
                            break
                        for fc in range(p_f + 1):
                            m_f = m_p + fc * M_F
                            if m_f > hi_all:
                                break
                            x_cnt = fc + clc + brc + ic
                            for oc in range(p_o + 1):
                                m_o = m_f + oc * M_O
                                if m_o > hi_all:
                                    break
                                for nc in range(p_n + 1):
                                    m_het = m_o + nc * M_N
                                    if m_het > hi_all:
                                        break
                                    rem_lo = lo_all - m_het
                                    rem_hi = hi_all - m_het
                                    if rem_hi < -1e-9:
                                        continue

                                    k_min = int(math.floor(rem_lo - max_h_dh))
                                    if k_min < 0:
                                        k_min = 0
                                    k_max = int(math.floor(rem_hi)) + 1
                                    if k_max < 0:
                                        continue

                                    np_cnt = nc + pc
                                    het_atoms = nc + oc + pc + sc + x_cnt

                                    for k_val in range(k_min, k_max + 1):
                                        h_lo = int(math.floor((rem_lo - float(k_val)) / D_H)) - 1
                                        if h_lo < min_h_neutral:
                                            h_lo = min_h_neutral
                                        h_hi = int(math.ceil((rem_hi - float(k_val)) / D_H)) + 1
                                        if h_hi > p_h:
                                            h_hi = p_h
                                        if h_hi > k_val:
                                            h_hi = k_val
                                        if h_lo > h_hi:
                                            continue

                                        # First h >= h_lo such that (k_val - h) % 12 == 0
                                        rem12 = (k_val - h_lo) % 12
                                        h_start = h_lo + rem12
                                        for hc in range(h_start, h_hi + 1, 12):
                                            cc = (k_val - hc) // 12
                                            if cc < 0 or cc > p_c:
                                                continue
                                            if require_nonempty != 0 and (cc + hc + het_atoms) == 0:
                                                continue

                                            m_ch = float(cc) * M_C + float(hc) * M_H
                                            if m_ch < rem_lo or m_ch > rem_hi:
                                                continue

                                            # Parity and RDBE check
                                            # rdbe2 = 2*c - (h + x) + (n + p) + 2
                                            par = (hc + np_cnt + x_cnt) & 1
                                            rdbe2 = 2 * cc - (hc + x_cnt) + np_cnt + 2
                                            if par == 0:
                                                if rdbe2 < rdbe2_min_even:
                                                    continue
                                                mode_val = even_mode
                                            else:
                                                if rdbe2 < rdbe2_min_odd:
                                                    continue
                                                mode_val = odd_mode

                                            h_ion = hc + add_h
                                            if h_ion < 0:
                                                continue
                                            c_ion = cc + add_c
                                            n_ion = nc + add_n
                                            o_ion = oc + add_o
                                            cl_ion = clc + add_cl

                                            key = _pack_ion_key(
                                                c_ion, h_ion, n_ion, o_ion, pc, sc, fc, cl_ion, brc, ic, metal_tag
                                            )
                                            err_da = abs((m_het + m_ch) - base_target)

                                            # Deduplicate against existing entries for this peak
                                            dup_idx = -1
                                            for j in range(n_found):
                                                if out_keys[j] == key:
                                                    dup_idx = j
                                                    break
                                            if dup_idx >= 0:
                                                if mode_val < out_modes[dup_idx]:
                                                    out_modes[dup_idx] = mode_val
                                                if err_da < out_err_da[dup_idx]:
                                                    out_err_da[dup_idx] = err_da
                                            elif n_found < MAX_CANDS_PER_PEAK:
                                                out_keys[n_found] = key
                                                out_modes[n_found] = mode_val
                                                out_err_da[n_found] = err_da
                                                n_found += 1
    return n_found


@njit(cache=False)
def enumerate_peak_candidates_jit(
    target_mz: float,
    max_tol_da: float,
    parent_counts: np.ndarray,
    adduct_id: int,
    out_keys: np.ndarray,
    out_modes: np.ndarray,
    out_err_da: np.ndarray,
) -> int:
    """Enumerate all M2-valid canonical ion subformulas for one peak within max_tol_da.

    Returns n_found (capped at MAX_CANDS_PER_PEAK).
    Each candidate has out_modes[i] in {0 (M0), 1 (M1), 2 (M2)} and out_err_da[i] >= 0.
    """
    p_c = int(parent_counts[0])
    p_h = int(parent_counts[1])
    p_n = int(parent_counts[2])
    p_o = int(parent_counts[3])
    p_p = int(parent_counts[4])
    p_s = int(parent_counts[5])
    p_f = int(parent_counts[6])
    p_cl = int(parent_counts[7])
    p_br = int(parent_counts[8])
    p_i = int(parent_counts[9])

    n_found = 0

    if adduct_id == 0:  # [M+H]+
        n_found = _enum_channel_into_buf(
            target_mz, max_tol_da, PROTON,
            p_c, p_h, p_n, p_o, p_p, p_s, p_f, p_cl, p_br, p_i,
            0, 1, 0, 0, 0, 0,
            0, 1, 0, 2, 0, 0,
            out_keys, out_modes, out_err_da, n_found,
        )
    elif adduct_id == 1:  # [M+Na]+
        # M0: [F+Na]+
        n_found = _enum_channel_into_buf(
            target_mz, max_tol_da, NA_ION,
            p_c, p_h, p_n, p_o, p_p, p_s, p_f, p_cl, p_br, p_i,
            0, 0, 0, 0, 0, 1,
            0, 0, 0, 2, 0, 0,
            out_keys, out_modes, out_err_da, n_found,
        )
        # M1: [F+H]+
        n_found = _enum_channel_into_buf(
            target_mz, max_tol_da, PROTON,
            p_c, p_h, p_n, p_o, p_p, p_s, p_f, p_cl, p_br, p_i,
            0, 1, 0, 0, 0, 0,
            0, 1, 1, 2, 0, 0,
            out_keys, out_modes, out_err_da, n_found,
        )
    elif adduct_id == 2:  # [M+K]+
        # M0: [F+K]+
        n_found = _enum_channel_into_buf(
            target_mz, max_tol_da, K_ION,
            p_c, p_h, p_n, p_o, p_p, p_s, p_f, p_cl, p_br, p_i,
            0, 0, 0, 0, 0, 2,
            0, 0, 0, 2, 0, 0,
            out_keys, out_modes, out_err_da, n_found,
        )
        # M1: [F+H]+
        n_found = _enum_channel_into_buf(
            target_mz, max_tol_da, PROTON,
            p_c, p_h, p_n, p_o, p_p, p_s, p_f, p_cl, p_br, p_i,
            0, 1, 0, 0, 0, 0,
            0, 1, 1, 2, 0, 0,
            out_keys, out_modes, out_err_da, n_found,
        )
    elif adduct_id == 3:  # [M+NH4]+
        # M0: [F+NH4]+
        n_found = _enum_channel_into_buf(
            target_mz, max_tol_da, NH4_ION,
            p_c, p_h, p_n, p_o, p_p, p_s, p_f, p_cl, p_br, p_i,
            0, 4, 1, 0, 0, 0,
            0, 0, 0, 2, 0, 0,
            out_keys, out_modes, out_err_da, n_found,
        )
        # M1: [F+H]+ (NH3 loss)
        n_found = _enum_channel_into_buf(
            target_mz, max_tol_da, PROTON,
            p_c, p_h, p_n, p_o, p_p, p_s, p_f, p_cl, p_br, p_i,
            0, 1, 0, 0, 0, 0,
            0, 1, 1, 2, 0, 0,
            out_keys, out_modes, out_err_da, n_found,
        )
    elif adduct_id == 4:  # [M-H2O+H]+
        dh = p_h - 2 if p_h >= 2 else 0
        do = p_o - 1 if p_o >= 1 else 0
        n_found = _enum_channel_into_buf(
            target_mz, max_tol_da, PROTON,
            p_c, dh, p_n, do, p_p, p_s, p_f, p_cl, p_br, p_i,
            0, 1, 0, 0, 0, 0,
            0, 1, 0, 2, 0, 0,
            out_keys, out_modes, out_err_da, n_found,
        )
    elif adduct_id == 5:  # [M-2H2O+H]+
        dh = p_h - 4 if p_h >= 4 else 0
        do = p_o - 2 if p_o >= 2 else 0
        n_found = _enum_channel_into_buf(
            target_mz, max_tol_da, PROTON,
            p_c, dh, p_n, do, p_p, p_s, p_f, p_cl, p_br, p_i,
            0, 1, 0, 0, 0, 0,
            0, 1, 0, 2, 0, 0,
            out_keys, out_modes, out_err_da, n_found,
        )
    elif adduct_id == 6:  # [M-H]-
        n_found = _enum_channel_into_buf(
            target_mz, max_tol_da, -PROTON,
            p_c, p_h, p_n, p_o, p_p, p_s, p_f, p_cl, p_br, p_i,
            0, -1, 0, 0, 0, 0,
            1, 1, 0, 2, 0, -1,
            out_keys, out_modes, out_err_da, n_found,
        )
    elif adduct_id == 7:  # [M+CH2O2-H]-
        # M0: [F+CH2O2-H]-
        n_found = _enum_channel_into_buf(
            target_mz, max_tol_da, HCOO_ION,
            p_c, p_h, p_n, p_o, p_p, p_s, p_f, p_cl, p_br, p_i,
            1, 1, 0, 2, 0, 0,
            0, 0, 0, 2, 0, 0,
            out_keys, out_modes, out_err_da, n_found,
        )
        # M1: [F-H]- (formate HCOOH loss); M2 also allows homolytic HCOO. loss -> [M].- (h_ion = p_h -> hc = p_h + 1)
        n_found = _enum_channel_into_buf(
            target_mz, max_tol_da, -PROTON,
            p_c, p_h, p_n, p_o, p_p, p_s, p_f, p_cl, p_br, p_i,
            0, -1, 0, 0, 0, 0,
            1, 1, 1, 2, 0, -1,
            out_keys, out_modes, out_err_da, n_found,
        )
        # Extra H = p_h + 1 strictly for M2 radical anion [F].- (e.g. [M].- from HCOO. loss)
        # Only hc == p_h + 1 is new; if p_h + 1 gives even parity it would exceed P[H] for even-electron,
        # so restrict to odd parity only (even_mode=99 skipped by setting rdbe2_min_even=999999).
        n_found = _enum_channel_into_buf(
            target_mz, max_tol_da, -PROTON,
            p_c, p_h + 1, p_n, p_o, p_p, p_s, p_f, p_cl, p_br, p_i,
            0, -1, 0, 0, 0, 0,
            p_h + 1, 1, 99, 2, 999999, -1,
            out_keys, out_modes, out_err_da, n_found,
        )
    elif adduct_id == 8:  # [M+Cl]-
        # M0: [F+Cl]-
        n_found = _enum_channel_into_buf(
            target_mz, max_tol_da, CL_ION,
            p_c, p_h, p_n, p_o, p_p, p_s, p_f, p_cl, p_br, p_i,
            0, 0, 0, 0, 1, 0,
            0, 0, 0, 2, 0, 0,
            out_keys, out_modes, out_err_da, n_found,
        )
        # M1: [F-H]- (HCl loss)
        n_found = _enum_channel_into_buf(
            target_mz, max_tol_da, -PROTON,
            p_c, p_h, p_n, p_o, p_p, p_s, p_f, p_cl, p_br, p_i,
            0, -1, 0, 0, 0, 0,
            1, 1, 1, 2, 0, -1,
            out_keys, out_modes, out_err_da, n_found,
        )
        # M2: homolytic Cl. loss -> [M].- (hc = p_h + 1, odd parity only)
        n_found = _enum_channel_into_buf(
            target_mz, max_tol_da, -PROTON,
            p_c, p_h + 1, p_n, p_o, p_p, p_s, p_f, p_cl, p_br, p_i,
            0, -1, 0, 0, 0, 0,
            p_h + 1, 1, 99, 2, 999999, -1,
            out_keys, out_modes, out_err_da, n_found,
        )
    elif adduct_id == 9:  # [M-H2O-H]-
        dh = p_h - 2 if p_h >= 2 else 0
        do = p_o - 1 if p_o >= 1 else 0
        n_found = _enum_channel_into_buf(
            target_mz, max_tol_da, -PROTON,
            p_c, dh, p_n, do, p_p, p_s, p_f, p_cl, p_br, p_i,
            0, -1, 0, 0, 0, 0,
            1, 1, 0, 2, 0, -1,
            out_keys, out_modes, out_err_da, n_found,
        )
    return n_found


@njit(cache=False)
def audit_peaks_grid_jit(
    mzs: np.ndarray,
    parent_counts: np.ndarray,
    adduct_id: int,
    ppm_grid: np.ndarray,
    mz_floor_da: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Audit an array of peak m/z values across 3 modes (M0, M1, M2) and len(ppm_grid) tolerances.

    Returns:
      counts: int32[n_peaks, 3, n_ppm]  — number of distinct valid ion subformulas
      min_err_da: float64[n_peaks, 3]   — smallest mass error (Da) at max ppm tolerance (NaN if 0 hits)
    """
    n_peaks = mzs.shape[0]
    n_ppm = ppm_grid.shape[0]
    counts = np.zeros((n_peaks, 3, n_ppm), dtype=np.int32)
    min_err_da = np.full((n_peaks, 3), np.nan, dtype=np.float64)

    max_ppm = 0.0
    for t in range(n_ppm):
        if ppm_grid[t] > max_ppm:
            max_ppm = ppm_grid[t]

    buf_keys = np.empty(MAX_CANDS_PER_PEAK, dtype=np.uint64)
    buf_modes = np.empty(MAX_CANDS_PER_PEAK, dtype=np.int8)
    buf_err = np.empty(MAX_CANDS_PER_PEAK, dtype=np.float64)

    for idx in range(n_peaks):
        mz = float(mzs[idx])
        if mz <= 0.0 or not math.isfinite(mz):
            continue
        max_tol = mz * max_ppm * 1e-6
        if max_tol < mz_floor_da:
            max_tol = mz_floor_da

        n_found = enumerate_peak_candidates_jit(
            mz, max_tol, parent_counts, adduct_id, buf_keys, buf_modes, buf_err
        )
        if n_found == 0:
            continue

        # Precompute per-tolerance Da windows
        tol_das = np.empty(n_ppm, dtype=np.float64)
        for t in range(n_ppm):
            td = mz * ppm_grid[t] * 1e-6
            if td < mz_floor_da:
                td = mz_floor_da
            tol_das[t] = td

        for j in range(n_found):
            m_val = int(buf_modes[j])
            err = float(buf_err[j])
            if m_val > 2:
                continue
            for mode_idx in range(m_val, 3):
                cur_min = min_err_da[idx, mode_idx]
                if math.isnan(cur_min) or err < cur_min:
                    min_err_da[idx, mode_idx] = err
                for t in range(n_ppm):
                    if err <= tol_das[t]:
                        counts[idx, mode_idx, t] += 1

    return counts, min_err_da


@njit(cache=False)
def audit_peaks_dual_floor_jit(
    mzs: np.ndarray,
    parent_counts: np.ndarray,
    adduct_id: int,
    ppm_grid: np.ndarray,
    mz_floor_da: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single-pass audit returning counts for BOTH pure-ppm (floor=0) and floored (max(ppm, mz_floor_da)).

    Returns:
      counts_pure:    int32[n_peaks, 3, n_ppm]
      counts_floored: int32[n_peaks, 3, n_ppm]
      min_err_da:     float64[n_peaks, 3]
    """
    n_peaks = mzs.shape[0]
    n_ppm = ppm_grid.shape[0]
    counts_pure = np.zeros((n_peaks, 3, n_ppm), dtype=np.int32)
    counts_floored = np.zeros((n_peaks, 3, n_ppm), dtype=np.int32)
    min_err_da = np.full((n_peaks, 3), np.nan, dtype=np.float64)

    max_ppm = 0.0
    for t in range(n_ppm):
        if ppm_grid[t] > max_ppm:
            max_ppm = ppm_grid[t]

    buf_keys = np.empty(MAX_CANDS_PER_PEAK, dtype=np.uint64)
    buf_modes = np.empty(MAX_CANDS_PER_PEAK, dtype=np.int8)
    buf_err = np.empty(MAX_CANDS_PER_PEAK, dtype=np.float64)
    tol_pure = np.empty(n_ppm, dtype=np.float64)
    tol_flr = np.empty(n_ppm, dtype=np.float64)

    for idx in range(n_peaks):
        mz = float(mzs[idx])
        if mz <= 0.0 or not math.isfinite(mz):
            continue
        max_tol = mz * max_ppm * 1e-6
        if max_tol < mz_floor_da:
            max_tol = mz_floor_da

        n_found = enumerate_peak_candidates_jit(
            mz, max_tol, parent_counts, adduct_id, buf_keys, buf_modes, buf_err
        )
        if n_found == 0:
            continue

        for t in range(n_ppm):
            tp = mz * ppm_grid[t] * 1e-6
            tol_pure[t] = tp
            tol_flr[t] = tp if tp >= mz_floor_da else mz_floor_da

        for j in range(n_found):
            m_val = int(buf_modes[j])
            err = float(buf_err[j])
            if m_val > 2:
                continue
            for mode_idx in range(m_val, 3):
                cur_min = min_err_da[idx, mode_idx]
                if math.isnan(cur_min) or err < cur_min:
                    min_err_da[idx, mode_idx] = err
                for t in range(n_ppm):
                    if err <= tol_pure[t]:
                        counts_pure[idx, mode_idx, t] += 1
                    if err <= tol_flr[t]:
                        counts_floored[idx, mode_idx, t] += 1

    return counts_pure, counts_floored, min_err_da


def enumerate_peak_python_ref(
    target_mz: float,
    tol_da: float,
    parent_counts: np.ndarray,
    adduct: str,
    mode: str,
) -> set[tuple[int, ...]]:
    """Pure-Python brute-force reference enumerator for unit testing small formulas.

    Returns a set of canonical ion tuples (c, h_ion, n, o, p, s, f, cl, br, i, metal_tag).
    """
    assert adduct in ADDUCT_TO_ID
    assert mode in ("M0", "M1", "M2")
    mode_id = {"M0": 0, "M1": 1, "M2": 2}[mode]
    p = [int(x) for x in parent_counts]

    def _run_chan(
        shift: float,
        p_lim: list[int],
        add_vec: tuple[int, int, int, int, int, int],
        min_h: int,
        req_nonempty: bool,
        allow_even: bool,
        allow_odd: bool,
        rdbe2_min_even: int,
        rdbe2_min_odd: int,
    ) -> set[tuple[int, ...]]:
        res: set[tuple[int, ...]] = set()
        base = target_mz - shift
        lo = base - tol_da
        hi = base + tol_da
        add_c, add_h, add_n, add_o, add_cl, metal = add_vec

        def rec(elem_idx: int, cur_mass: float, cur: list[int]) -> None:
            if elem_idx == 10:
                if cur_mass < lo or cur_mass > hi:
                    return
                if req_nonempty and sum(cur) == 0:
                    return
                c, h, n, o, pv, s, f, cl, br, iv = cur
                x = f + cl + br + iv
                par = (h + n + pv + x) % 2
                rdbe2 = 2 * c - (h + x) + (n + pv) + 2
                if par == 0:
                    if not allow_even or rdbe2 < rdbe2_min_even:
                        return
                else:
                    if not allow_odd or rdbe2 < rdbe2_min_odd:
                        return
                h_ion = h + add_h
                if h_ion < 0:
                    return
                res.add((c + add_c, h_ion, n + add_n, o + add_o, pv, s, f, cl + add_cl, br, iv, metal))
                return
            lo_cnt = min_h if elem_idx == 1 else 0
            m_e = float(MASSES[elem_idx])
            for cnt in range(lo_cnt, p_lim[elem_idx] + 1):
                nm = cur_mass + cnt * m_e
                if nm > hi + 1e-9:
                    break
                cur[elem_idx] = cnt
                rec(elem_idx + 1, nm, cur)
            cur[elem_idx] = 0

        rec(0, 0.0, [0] * 10)
        return res

    out: set[tuple[int, ...]] = set()
    p_dehyd1 = list(p)
    p_dehyd1[1] = max(0, p[1] - 2)
    p_dehyd1[3] = max(0, p[3] - 1)
    p_dehyd2 = list(p)
    p_dehyd2[1] = max(0, p[1] - 4)
    p_dehyd2[3] = max(0, p[3] - 2)

    allow_odd = mode_id >= 2
    if adduct == "[M+H]+":
        out |= _run_chan(PROTON, p, (0, 1, 0, 0, 0, 0), 0, True, True, allow_odd, 0, 0)
    elif adduct == "[M+Na]+":
        out |= _run_chan(NA_ION, p, (0, 0, 0, 0, 0, 1), 0, False, True, allow_odd, 0, 0)
        if mode_id >= 1:
            out |= _run_chan(PROTON, p, (0, 1, 0, 0, 0, 0), 0, True, True, allow_odd, 0, 0)
    elif adduct == "[M+K]+":
        out |= _run_chan(K_ION, p, (0, 0, 0, 0, 0, 2), 0, False, True, allow_odd, 0, 0)
        if mode_id >= 1:
            out |= _run_chan(PROTON, p, (0, 1, 0, 0, 0, 0), 0, True, True, allow_odd, 0, 0)
    elif adduct == "[M+NH4]+":
        out |= _run_chan(NH4_ION, p, (0, 4, 1, 0, 0, 0), 0, False, True, allow_odd, 0, 0)
        if mode_id >= 1:
            out |= _run_chan(PROTON, p, (0, 1, 0, 0, 0, 0), 0, True, True, allow_odd, 0, 0)
    elif adduct == "[M-H2O+H]+":
        out |= _run_chan(PROTON, p_dehyd1, (0, 1, 0, 0, 0, 0), 0, True, True, allow_odd, 0, 0)
    elif adduct == "[M-2H2O+H]+":
        out |= _run_chan(PROTON, p_dehyd2, (0, 1, 0, 0, 0, 0), 0, True, True, allow_odd, 0, 0)
    elif adduct == "[M-H]-":
        out |= _run_chan(-PROTON, p, (0, -1, 0, 0, 0, 0), 1, True, True, allow_odd, 0, -1)
    elif adduct == "[M-H2O-H]-":
        out |= _run_chan(-PROTON, p_dehyd1, (0, -1, 0, 0, 0, 0), 1, True, True, allow_odd, 0, -1)
    elif adduct == "[M+CH2O2-H]-":
        out |= _run_chan(HCOO_ION, p, (1, 1, 0, 2, 0, 0), 0, False, True, allow_odd, 0, 0)
        if mode_id >= 1:
            out |= _run_chan(-PROTON, p, (0, -1, 0, 0, 0, 0), 1, True, True, allow_odd, 0, -1)
        if mode_id >= 2:
            p_plus1 = list(p)
            p_plus1[1] = p[1] + 1
            out |= _run_chan(-PROTON, p_plus1, (0, -1, 0, 0, 0, 0), p[1] + 1, True, False, True, 999999, -1)
    elif adduct == "[M+Cl]-":
        out |= _run_chan(CL_ION, p, (0, 0, 0, 0, 1, 0), 0, False, True, allow_odd, 0, 0)
        if mode_id >= 1:
            out |= _run_chan(-PROTON, p, (0, -1, 0, 0, 0, 0), 1, True, True, allow_odd, 0, -1)
        if mode_id >= 2:
            p_plus1 = list(p)
            p_plus1[1] = p[1] + 1
            out |= _run_chan(-PROTON, p_plus1, (0, -1, 0, 0, 0, 0), p[1] + 1, True, False, True, 999999, -1)
    return out


def unpack_ion_key(key: int) -> tuple[int, ...]:
    """Unpack a uint64 ion key produced by _pack_ion_key into (c, h_ion, n, o, p, s, f, cl, br, i, metal)."""
    k = int(key)
    c = (k >> 57) & 0x7F
    h = (k >> 47) & 0x3FF
    n = (k >> 41) & 0x3F
    o = (k >> 34) & 0x7F
    p = (k >> 29) & 0x1F
    s = (k >> 24) & 0x1F
    f = (k >> 18) & 0x3F
    cl = (k >> 12) & 0x3F
    br = (k >> 7) & 0x1F
    iv = (k >> 2) & 0x1F
    metal = k & 0x3
    return (c, h, n, o, p, s, f, cl, br, iv, metal)
