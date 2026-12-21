"""Fast Numba parent-constrained M2 subformula tokenizer for W13-C1 (PG-02 locked spec).

Locked PG-02 specification:
  - Grammar: `M2` (`M0` carrier-retained + `M1` carrier-loss + `M2` +-1..2 H. radical / H-transfer shifts)
  - Mass tolerance: `max(15 ppm, 2 mDa)` (`ppm=15.0, mz_floor_da=0.002`)
  - Candidate retention: `top_k = 4` per peak, ranked by `(grammar_tier asc, abs_ppm_err asc)`
  - Dual-polarity across all 10 test adducts:
      [M+H]+, [M+Na]+, [M+K]+, [M+NH4]+, [M-H2O+H]+, [M-2H2O+H]+,
      [M-H]-, [M+CH2O2-H]-, [M+Cl]-, [M-H2O-H]-
  - Candidate feature vector (15 dims):
      `(C, H, O, N, P, S, F, Cl, Br, I, RDBE, mass_err_ppm, log_intensity, rel_intensity, assigned_flag)`
  - Sim shortcut guard (`apply_sim_subformula_dropout`):
      Stochastically masks `15–25%` (default `20%`) of assigned subformula tokens on `sim_spectra`
      to `<UNASSIGNED>` (zeroing subformula counts & setting `assigned_flag = 0`) while strictly
      preserving continuous `m/z`, neutral-loss `m/z`, and peak intensities for the mandatory
      continuous Fourier `m/z` residual embedding.

Zero imports from `pipeline.results.*` or `legacy-pipeline/`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

from pipeline.formula.elements import MASS
from pipeline.formula.rules import ELEMENTS, parse_formula

try:
    from numba import njit as _njit

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover - pure-Python fallback
    def _njit(*_args, **_kwargs):
        def _dec(fn):
            return fn
        return _dec

    _HAS_NUMBA = False

# Exact 10-element order encoded in W13-C1 subformula vectors: (C, H, O, N, P, S, F, Cl, Br, I)
SUBFORMULA_ELEMENT_ORDER: tuple[str, ...] = ("C", "H", "O", "N", "P", "S", "F", "Cl", "Br", "I")
N_ELEMENTS: int = len(SUBFORMULA_ELEMENT_ORDER)
# 10 elements + RDBE + mass_err_ppm + log_intensity + rel_intensity + assigned_flag = 15
CAND_FEAT_DIM: int = 15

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
POSITIVE_ADDUCTS: frozenset[str] = frozenset(a for a in ADDUCT_LIST if a.endswith("+"))
NEGATIVE_ADDUCTS: frozenset[str] = frozenset(a for a in ADDUCT_LIST if a.endswith("-"))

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

M_H2O: float = 2.0 * M_H + M_O
PROTON: float = M_H - ELECTRON
NA_ION: float = float(MASS["Na"]) - ELECTRON
K_ION: float = float(MASS["K"]) - ELECTRON
NH4_ION: float = M_N + 4.0 * M_H - ELECTRON
HCOO_ION: float = M_C + M_H + 2.0 * M_O + ELECTRON
CL_ION: float = M_CL + ELECTRON

# Exact monoisotopic precursor m/z shift (precursor_mz - neutral_exact_mass) for all 10 ADDUCT_LIST entries.
ADDUCT_MASS_SHIFTS: dict[str, float] = {
    "[M+H]+": PROTON,
    "[M+Na]+": NA_ION,
    "[M+K]+": K_ION,
    "[M+NH4]+": NH4_ION,
    "[M-H2O+H]+": -M_H2O + PROTON,
    "[M-2H2O+H]+": -2.0 * M_H2O + PROTON,
    "[M-H]-": -PROTON,
    "[M+CH2O2-H]-": HCOO_ION,
    "[M+Cl]-": CL_ION,
    "[M-H2O-H]-": -M_H2O - PROTON,
}

_ELEMENTS_MASS_VEC: np.ndarray = np.array([float(MASS[el]) for el in ELEMENTS], dtype=np.float64)
# Column `j` of a `SUBFORMULA_ELEMENT_ORDER` vector is column `_RULES_TO_SUBFORMULA_IDX[j]` of an `ELEMENTS` vector.
_RULES_TO_SUBFORMULA_IDX: np.ndarray = np.array([list(ELEMENTS).index(el) for el in SUBFORMULA_ELEMENT_ORDER], dtype=np.int64)

MAX_CANDS_PER_PEAK: int = 512


@dataclass(frozen=True)
class TokenizerConfig:
    """Locked PG-02 tokenizer hyperparameters."""

    grammar: str = "M2"
    ppm: float = 15.0
    mz_floor_da: float = 0.002
    top_k: int = 4
    max_peaks: int = 64
    sim_subformula_dropout: float = 0.20

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TokenizerConfig":
        valid = set(cls.__dataclass_fields__.keys())
        return cls(**{k: v for k, v in data.items() if k in valid})


@_njit(cache=False)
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


@_njit(cache=False)
def _unpack_ion_key_into(key: np.uint64, out_row: np.ndarray) -> int:
    """Unpack 64-bit key into `out_row[0..9]` in `(C, H, O, N, P, S, F, Cl, Br, I)` order; return metal tag."""
    c = int((key >> np.uint64(57)) & np.uint64(0x7F))
    h_ion = int((key >> np.uint64(47)) & np.uint64(0x3FF))
    n = int((key >> np.uint64(41)) & np.uint64(0x3F))
    o = int((key >> np.uint64(34)) & np.uint64(0x7F))
    p = int((key >> np.uint64(29)) & np.uint64(0x1F))
    s = int((key >> np.uint64(24)) & np.uint64(0x1F))
    f = int((key >> np.uint64(18)) & np.uint64(0x3F))
    cl = int((key >> np.uint64(12)) & np.uint64(0x3F))
    br = int((key >> np.uint64(7)) & np.uint64(0x1F))
    i_cnt = int((key >> np.uint64(2)) & np.uint64(0x1F))
    metal = int(key & np.uint64(0x3))
    # Order: (C, H, O, N, P, S, F, Cl, Br, I)
    out_row[0] = c
    out_row[1] = h_ion
    out_row[2] = o
    out_row[3] = n
    out_row[4] = p
    out_row[5] = s
    out_row[6] = f
    out_row[7] = cl
    out_row[8] = br
    out_row[9] = i_cnt
    return metal


@_njit(cache=False)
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
    out_signed_err_da: np.ndarray,
    out_rdbe2: np.ndarray,
    n_found: int,
) -> int:
    """Enumerate all neutral subformulas F <= P in `[target_mz - carrier_shift +- tol_da]`."""
    base_target = target_mz - carrier_shift
    lo_all = base_target - tol_da
    hi_all = base_target + tol_da
    if hi_all < -1e-9:
        return n_found

    max_h_dh = float(p_h) * D_H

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
                                            signed_err = (m_het + m_ch) - base_target

                                            dup_idx = -1
                                            for j in range(n_found):
                                                if out_keys[j] == key:
                                                    dup_idx = j
                                                    break
                                            if dup_idx >= 0:
                                                if mode_val < out_modes[dup_idx]:
                                                    out_modes[dup_idx] = mode_val
                                                if abs(signed_err) < abs(out_signed_err_da[dup_idx]):
                                                    out_signed_err_da[dup_idx] = signed_err
                                                    out_rdbe2[dup_idx] = rdbe2
                                            elif n_found < MAX_CANDS_PER_PEAK:
                                                out_keys[n_found] = key
                                                out_modes[n_found] = mode_val
                                                out_signed_err_da[n_found] = signed_err
                                                out_rdbe2[n_found] = rdbe2
                                                n_found += 1
    return n_found


@_njit(cache=False)
def _enumerate_peak_m2_jit(
    target_mz: float,
    tol_da: float,
    parent_counts: np.ndarray,
    adduct_id: int,
    out_keys: np.ndarray,
    out_modes: np.ndarray,
    out_signed_err_da: np.ndarray,
    out_rdbe2: np.ndarray,
) -> int:
    """Enumerate all M2-valid canonical ion subformulas for one peak within `tol_da`."""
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
            target_mz, tol_da, PROTON,
            p_c, p_h, p_n, p_o, p_p, p_s, p_f, p_cl, p_br, p_i,
            0, 1, 0, 0, 0, 0,
            0, 1, 0, 2, 0, 0,
            out_keys, out_modes, out_signed_err_da, out_rdbe2, n_found,
        )
    elif adduct_id == 1:  # [M+Na]+
        n_found = _enum_channel_into_buf(
            target_mz, tol_da, NA_ION,
            p_c, p_h, p_n, p_o, p_p, p_s, p_f, p_cl, p_br, p_i,
            0, 0, 0, 0, 0, 1,
            0, 0, 0, 2, 0, 0,
            out_keys, out_modes, out_signed_err_da, out_rdbe2, n_found,
        )
        n_found = _enum_channel_into_buf(
            target_mz, tol_da, PROTON,
            p_c, p_h, p_n, p_o, p_p, p_s, p_f, p_cl, p_br, p_i,
            0, 1, 0, 0, 0, 0,
            0, 1, 1, 2, 0, 0,
            out_keys, out_modes, out_signed_err_da, out_rdbe2, n_found,
        )
    elif adduct_id == 2:  # [M+K]+
        n_found = _enum_channel_into_buf(
            target_mz, tol_da, K_ION,
            p_c, p_h, p_n, p_o, p_p, p_s, p_f, p_cl, p_br, p_i,
            0, 0, 0, 0, 0, 2,
            0, 0, 0, 2, 0, 0,
            out_keys, out_modes, out_signed_err_da, out_rdbe2, n_found,
        )
        n_found = _enum_channel_into_buf(
            target_mz, tol_da, PROTON,
            p_c, p_h, p_n, p_o, p_p, p_s, p_f, p_cl, p_br, p_i,
            0, 1, 0, 0, 0, 0,
            0, 1, 1, 2, 0, 0,
            out_keys, out_modes, out_signed_err_da, out_rdbe2, n_found,
        )
    elif adduct_id == 3:  # [M+NH4]+
        n_found = _enum_channel_into_buf(
            target_mz, tol_da, NH4_ION,
            p_c, p_h, p_n, p_o, p_p, p_s, p_f, p_cl, p_br, p_i,
            0, 4, 1, 0, 0, 0,
            0, 0, 0, 2, 0, 0,
            out_keys, out_modes, out_signed_err_da, out_rdbe2, n_found,
        )
        n_found = _enum_channel_into_buf(
            target_mz, tol_da, PROTON,
            p_c, p_h, p_n, p_o, p_p, p_s, p_f, p_cl, p_br, p_i,
            0, 1, 0, 0, 0, 0,
            0, 1, 1, 2, 0, 0,
            out_keys, out_modes, out_signed_err_da, out_rdbe2, n_found,
        )
    elif adduct_id == 4:  # [M-H2O+H]+
        dh = p_h - 2 if p_h >= 2 else 0
        do = p_o - 1 if p_o >= 1 else 0
        n_found = _enum_channel_into_buf(
            target_mz, tol_da, PROTON,
            p_c, dh, p_n, do, p_p, p_s, p_f, p_cl, p_br, p_i,
            0, 1, 0, 0, 0, 0,
            0, 1, 0, 2, 0, 0,
            out_keys, out_modes, out_signed_err_da, out_rdbe2, n_found,
        )
    elif adduct_id == 5:  # [M-2H2O+H]+
        dh = p_h - 4 if p_h >= 4 else 0
        do = p_o - 2 if p_o >= 2 else 0
        n_found = _enum_channel_into_buf(
            target_mz, tol_da, PROTON,
            p_c, dh, p_n, do, p_p, p_s, p_f, p_cl, p_br, p_i,
            0, 1, 0, 0, 0, 0,
            0, 1, 0, 2, 0, 0,
            out_keys, out_modes, out_signed_err_da, out_rdbe2, n_found,
        )
    elif adduct_id == 6:  # [M-H]-
        n_found = _enum_channel_into_buf(
            target_mz, tol_da, -PROTON,
            p_c, p_h, p_n, p_o, p_p, p_s, p_f, p_cl, p_br, p_i,
            0, -1, 0, 0, 0, 0,
            1, 1, 0, 2, 0, -1,
            out_keys, out_modes, out_signed_err_da, out_rdbe2, n_found,
        )
    elif adduct_id == 7:  # [M+CH2O2-H]-
        n_found = _enum_channel_into_buf(
            target_mz, tol_da, HCOO_ION,
            p_c, p_h, p_n, p_o, p_p, p_s, p_f, p_cl, p_br, p_i,
            1, 1, 0, 2, 0, 0,
            0, 0, 0, 2, 0, 0,
            out_keys, out_modes, out_signed_err_da, out_rdbe2, n_found,
        )
        n_found = _enum_channel_into_buf(
            target_mz, tol_da, -PROTON,
            p_c, p_h, p_n, p_o, p_p, p_s, p_f, p_cl, p_br, p_i,
            0, -1, 0, 0, 0, 0,
            1, 1, 1, 2, 0, -1,
            out_keys, out_modes, out_signed_err_da, out_rdbe2, n_found,
        )
        n_found = _enum_channel_into_buf(
            target_mz, tol_da, -PROTON,
            p_c, p_h + 1, p_n, p_o, p_p, p_s, p_f, p_cl, p_br, p_i,
            0, -1, 0, 0, 0, 0,
            p_h + 1, 1, 99, 2, 999999, -1,
            out_keys, out_modes, out_signed_err_da, out_rdbe2, n_found,
        )
    elif adduct_id == 8:  # [M+Cl]-
        n_found = _enum_channel_into_buf(
            target_mz, tol_da, CL_ION,
            p_c, p_h, p_n, p_o, p_p, p_s, p_f, p_cl, p_br, p_i,
            0, 0, 0, 0, 1, 0,
            0, 0, 0, 2, 0, 0,
            out_keys, out_modes, out_signed_err_da, out_rdbe2, n_found,
        )
        n_found = _enum_channel_into_buf(
            target_mz, tol_da, -PROTON,
            p_c, p_h, p_n, p_o, p_p, p_s, p_f, p_cl, p_br, p_i,
            0, -1, 0, 0, 0, 0,
            1, 1, 1, 2, 0, -1,
            out_keys, out_modes, out_signed_err_da, out_rdbe2, n_found,
        )
        n_found = _enum_channel_into_buf(
            target_mz, tol_da, -PROTON,
            p_c, p_h + 1, p_n, p_o, p_p, p_s, p_f, p_cl, p_br, p_i,
            0, -1, 0, 0, 0, 0,
            p_h + 1, 1, 99, 2, 999999, -1,
            out_keys, out_modes, out_signed_err_da, out_rdbe2, n_found,
        )
    elif adduct_id == 9:  # [M-H2O-H]-
        dh = p_h - 2 if p_h >= 2 else 0
        do = p_o - 1 if p_o >= 1 else 0
        n_found = _enum_channel_into_buf(
            target_mz, tol_da, -PROTON,
            p_c, dh, p_n, do, p_p, p_s, p_f, p_cl, p_br, p_i,
            0, -1, 0, 0, 0, 0,
            1, 1, 0, 2, 0, -1,
            out_keys, out_modes, out_signed_err_da, out_rdbe2, n_found,
        )
    return n_found


@_njit(cache=False)
def _tokenize_peaks_jit(
    mzs: np.ndarray,
    rel_intens: np.ndarray,
    parent_counts: np.ndarray,
    adduct_id: int,
    ppm: float,
    mz_floor_da: float,
    top_k: int,
    max_mode: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Tokenize `(N_p,)` peaks into top-k M2 subformula tensors.

    Returns:
      cand_counts: float32[N_p, top_k, 10]  in `(C, H, O, N, P, S, F, Cl, Br, I)` order
      cand_feats:  float32[N_p, top_k, 15]  `(10 elem, RDBE, signed_ppm, log_i, rel_i, assigned)`
      cand_valid:  bool_[N_p, top_k]
      cand_ppm:    float32[N_p, top_k]      absolute ppm error (for softmax weighting)
      cand_tier:   int8[N_p, top_k]         0=M0, 1=M1, 2=M2, -1=invalid
      assigned:    bool_[N_p]
    """
    n_p = mzs.shape[0]
    cand_counts = np.zeros((n_p, top_k, 10), dtype=np.float32)
    cand_feats = np.zeros((n_p, top_k, 15), dtype=np.float32)
    cand_valid = np.zeros((n_p, top_k), dtype=np.bool_)
    cand_ppm = np.zeros((n_p, top_k), dtype=np.float32)
    cand_tier = np.full((n_p, top_k), -1, dtype=np.int8)
    assigned = np.zeros(n_p, dtype=np.bool_)

    buf_keys = np.empty(MAX_CANDS_PER_PEAK, dtype=np.uint64)
    buf_modes = np.empty(MAX_CANDS_PER_PEAK, dtype=np.int8)
    buf_serr = np.empty(MAX_CANDS_PER_PEAK, dtype=np.float64)
    buf_rdbe2 = np.empty(MAX_CANDS_PER_PEAK, dtype=np.int32)
    row_tmp = np.empty(10, dtype=np.int32)

    for i in range(n_p):
        mz = float(mzs[i])
        ri = float(rel_intens[i])
        li = math.log(max(ri, 1e-6))
        if mz <= 0.0 or not math.isfinite(mz) or adduct_id < 0:
            continue

        tol_da = mz * ppm * 1e-6
        if tol_da < mz_floor_da:
            tol_da = mz_floor_da

        n_found = _enumerate_peak_m2_jit(
            mz, tol_da, parent_counts, adduct_id, buf_keys, buf_modes, buf_serr, buf_rdbe2
        )
        if n_found == 0:
            continue

        # Filter by max_mode and select top_k ranked by (mode asc, |err_da| asc)
        # Insertion sort into top_k slots (top_k == 4 -> O(n_found * 4))
        best_idx = np.full(top_k, -1, dtype=np.int32)
        best_mode = np.full(top_k, 99, dtype=np.int32)
        best_aerr = np.full(top_k, 1e9, dtype=np.float64)
        n_sel = 0

        for j in range(n_found):
            m_val = int(buf_modes[j])
            if m_val > max_mode:
                continue
            aerr = abs(float(buf_serr[j]))
            pos = -1
            for s in range(top_k):
                if m_val < best_mode[s] or (m_val == best_mode[s] and aerr < best_aerr[s]):
                    pos = s
                    break
            if pos >= 0:
                for s in range(top_k - 1, pos, -1):
                    best_idx[s] = best_idx[s - 1]
                    best_mode[s] = best_mode[s - 1]
                    best_aerr[s] = best_aerr[s - 1]
                best_idx[pos] = j
                best_mode[pos] = m_val
                best_aerr[pos] = aerr
                if n_sel < top_k:
                    n_sel += 1

        if n_sel > 0:
            assigned[i] = True
            for s in range(n_sel):
                j = int(best_idx[s])
                _unpack_ion_key_into(buf_keys[j], row_tmp)
                signed_ppm = float(buf_serr[j]) / max(mz, 1.0) * 1e6
                rdbe = 0.5 * float(buf_rdbe2[j])
                for e in range(10):
                    val = float(row_tmp[e])
                    cand_counts[i, s, e] = val
                    cand_feats[i, s, e] = val
                cand_feats[i, s, 10] = rdbe
                cand_feats[i, s, 11] = signed_ppm
                cand_feats[i, s, 12] = li
                cand_feats[i, s, 13] = ri
                cand_feats[i, s, 14] = 1.0
                cand_valid[i, s] = True
                cand_ppm[i, s] = abs(signed_ppm)
                cand_tier[i, s] = buf_modes[j]

    return cand_counts, cand_feats, cand_valid, cand_ppm, cand_tier, assigned


def formula_to_parent_counts(formula_str: str) -> np.ndarray:
    """Parse a neutral molecular formula into `int32[10]` in `pipeline.formula.rules.ELEMENTS` order."""
    arr = np.zeros(len(ELEMENTS), dtype=np.int32)
    if not isinstance(formula_str, str) or not formula_str.strip():
        return arr
    parsed = parse_formula(formula_str.strip())
    if parsed is None:
        return arr
    if isinstance(parsed, np.ndarray):
        n = min(len(ELEMENTS), parsed.shape[0])
        arr[:n] = parsed[:n].astype(np.int32, copy=False)
        return arr
    for idx, el in enumerate(ELEMENTS):
        arr[idx] = int(parsed.get(el, 0))
    return arr


def exact_mass_from_formula(formula_str: str) -> float:
    """Return exact monoisotopic neutral mass for `formula_str` (0.0 if empty/unparseable)."""
    counts = formula_to_parent_counts(formula_str)
    if int(counts.sum()) <= 0:
        return 0.0
    return float(np.dot(counts.astype(np.float64), _ELEMENTS_MASS_VEC))


def _normalize_polarity(polarity: Any) -> str | None:
    if polarity is None:
        return None
    if isinstance(polarity, (int, np.integer)):
        if int(polarity) == 1:
            return "pos"
        if int(polarity) == 0:
            return "neg"
        return None
    p = str(polarity).strip().lower()
    if p in ("+", "pos", "positive", "1"):
        return "pos"
    if p in ("-", "neg", "negative", "0"):
        return "neg"
    return None


def infer_adduct_from_precursor(
    precursor_mz: float,
    formula_str: str,
    *,
    polarity: Any = None,
    ppm: float = 15.0,
    mz_floor_da: float = 0.005,
) -> str | None:
    """Infer one of the 10 `ADDUCT_LIST` adducts from `precursor_mz - exact_mass(formula_str)`.

    Matches against `ADDUCT_MASS_SHIFTS` within `max(ppm * 1e-6 * precursor_mz, mz_floor_da)`
    (default `max(15 ppm, 5 mDa)`). When `polarity` is provided, restricts the mass-shift search
    to that polarity and falls back to `"[M+H]+"` / `"[M-H]-"` if no shift matches within tolerance.
    """
    pol = _normalize_polarity(polarity)
    pmz = float(precursor_mz) if precursor_mz is not None else 0.0
    if math.isfinite(pmz) and pmz > 0.0:
        m_exact = exact_mass_from_formula(formula_str)
        if m_exact > 0.0:
            delta = pmz - m_exact
            tol_da = max(pmz * float(ppm) * 1e-6, float(mz_floor_da))
            best_adduct: str | None = None
            best_err = float("inf")
            for a in ADDUCT_LIST:
                if pol == "pos" and a not in POSITIVE_ADDUCTS:
                    continue
                if pol == "neg" and a not in NEGATIVE_ADDUCTS:
                    continue
                err = abs(delta - ADDUCT_MASS_SHIFTS[a])
                if err < best_err:
                    best_err = err
                    best_adduct = a
            if best_adduct is not None and best_err <= tol_da:
                return best_adduct

    if pol == "pos":
        return "[M+H]+"
    if pol == "neg":
        return "[M-H]-"
    return None


def _grammar_to_max_mode(grammar: str) -> int:
    g = str(grammar).upper()
    if g == "M0":
        return 0
    if g == "M1":
        return 1
    if g == "M2":
        return 2
    raise ValueError(f"Unknown grammar {grammar!r}; expected one of ('M0', 'M1', 'M2')")


def tokenize_spectrum(
    mz: np.ndarray | Sequence[float],
    inten: np.ndarray | Sequence[float],
    precursor_mz: float,
    formula_str: str,
    adduct: str,
    *,
    cfg: TokenizerConfig = TokenizerConfig(),
    infer_missing_adduct: bool = False,
    polarity: Any = None,
) -> dict[str, np.ndarray]:
    """Tokenize one MS/MS spectrum into fixed-shape `PG-02` M2 subformula + continuous m/z arrays.

    Peaks are filtered to finite positive `(mz, inten)`, base-peak normalized, capped to top
    `cfg.max_peaks` by intensity, and sorted ascending by `m/z`.
    """
    m = np.asarray(mz, dtype=np.float64)
    it = np.asarray(inten, dtype=np.float64)
    valid = np.isfinite(m) & np.isfinite(it) & (m > 0.0) & (it > 0.0)
    m, it = m[valid], it[valid]

    max_p = int(cfg.max_peaks)
    top_k = int(cfg.top_k)

    if len(m) > max_p:
        keep = np.argsort(it)[-max_p:]
        m, it = m[keep], it[keep]
    if len(m) > 0:
        order = np.argsort(m)
        m, it = m[order], it[order]
        mx = float(it.max())
        if mx > 0.0:
            it = it / mx

    n_valid = len(m)
    pmz = float(precursor_mz) if np.isfinite(precursor_mz) and precursor_mz > 0.0 else 0.0
    parent_counts = formula_to_parent_counts(formula_str)
    adduct_id = ADDUCT_TO_ID.get(str(adduct), -1)
    if infer_missing_adduct and adduct_id < 0:
        inferred = infer_adduct_from_precursor(pmz, formula_str, polarity=polarity)
        if inferred is not None:
            adduct_id = ADDUCT_TO_ID.get(inferred, -1)
    max_mode = _grammar_to_max_mode(cfg.grammar)

    cand_counts_out = np.zeros((max_p, top_k, N_ELEMENTS), dtype=np.float32)
    cand_feats_out = np.zeros((max_p, top_k, CAND_FEAT_DIM), dtype=np.float32)
    cand_valid_out = np.zeros((max_p, top_k), dtype=np.bool_)
    cand_ppm_out = np.zeros((max_p, top_k), dtype=np.float32)
    cand_tier_out = np.full((max_p, top_k), -1, dtype=np.int8)
    assigned_out = np.zeros(max_p, dtype=np.float32)
    peak_mz_out = np.zeros(max_p, dtype=np.float32)
    peak_nl_mz_out = np.zeros(max_p, dtype=np.float32)
    peak_rel_i_out = np.zeros(max_p, dtype=np.float32)
    peak_log_i_out = np.zeros(max_p, dtype=np.float32)
    peak_mask_out = np.zeros(max_p, dtype=np.bool_)

    if n_valid > 0:
        cc, cf, cv, cppm, ctier, asgn = _tokenize_peaks_jit(
            m, it, parent_counts, adduct_id, float(cfg.ppm), float(cfg.mz_floor_da), top_k, max_mode
        )
        cand_counts_out[:n_valid] = cc
        cand_feats_out[:n_valid] = cf
        cand_valid_out[:n_valid] = cv
        cand_ppm_out[:n_valid] = cppm
        cand_tier_out[:n_valid] = ctier
        assigned_out[:n_valid] = asgn.astype(np.float32)
        peak_mz_out[:n_valid] = m.astype(np.float32)
        peak_nl_mz_out[:n_valid] = (pmz - m).astype(np.float32)
        peak_rel_i_out[:n_valid] = it.astype(np.float32)
        peak_log_i_out[:n_valid] = np.log(np.clip(it, 1e-6, 1.0)).astype(np.float32)
        peak_mask_out[:n_valid] = True

    return {
        "cand_counts": cand_counts_out,
        "cand_feats": cand_feats_out,
        "cand_valid": cand_valid_out,
        "cand_ppm": cand_ppm_out,
        "cand_tier": cand_tier_out,
        "assigned_flag": assigned_out,
        "peak_mz": peak_mz_out,
        "peak_nl_mz": peak_nl_mz_out,
        "peak_rel_inten": peak_rel_i_out,
        "peak_log_inten": peak_log_i_out,
        "peak_mask": peak_mask_out,
        "precursor_mz": np.float32(pmz),
        "num_peaks": np.int32(n_valid),
        # MA-1A-Joint-Rxn: the neutral parent formula in `SUBFORMULA_ELEMENT_ORDER` (C, H, O, N, ...), i.e. the order of
        # `cand_counts`; `formula_to_parent_counts` itself uses `pipeline.formula.rules.ELEMENTS` (C, H, N, O, ...).
        "parent_counts": parent_counts[_RULES_TO_SUBFORMULA_IDX].astype(np.float32),
    }


def apply_sim_subformula_dropout(
    tokenized: dict[str, np.ndarray],
    *,
    drop_prob: float = 0.20,
    rng: np.random.Generator | None = None,
    inplace: bool = False,
) -> dict[str, np.ndarray]:
    """PG-02 Sim Shortcut Guard: stochastically drop assigned subformula tokens on `sim_spectra`.

    Zeroes out `cand_counts`, `cand_feats` (subformula/RDBE/ppm/assigned fields), `cand_valid`,
    `cand_ppm`, `cand_tier`, and sets `assigned_flag = 0.0` for dropped peaks, while STRICTLY
    preserving `peak_mz`, `peak_nl_mz`, `peak_rel_inten`, `peak_log_inten`, and `peak_mask` so
    the continuous Fourier `m/z` residual embedding still represents every dropped peak.
    """
    p = float(drop_prob)
    if p < 0.0 or p > 1.0:
        raise ValueError(f"drop_prob must be in [0, 1], got {drop_prob}")

    out = tokenized if inplace else {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in tokenized.items()}
    if p == 0.0:
        return out

    gen = rng if rng is not None else np.random.default_rng()
    asgn_mask = (out["assigned_flag"] > 0.5) & out["peak_mask"]
    n_p = int(asgn_mask.shape[0])
    drop_mask = asgn_mask & (gen.random(n_p) < p)
    if np.any(drop_mask):
        out["cand_counts"][drop_mask] = 0.0
        out["cand_feats"][drop_mask] = 0.0
        out["cand_valid"][drop_mask] = False
        out["cand_ppm"][drop_mask] = 0.0
        out["cand_tier"][drop_mask] = -1
        out["assigned_flag"][drop_mask] = 0.0
    return out
