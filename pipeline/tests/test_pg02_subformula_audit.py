"""Unit tests for PG-02 parent-constrained 10-adduct subformula enumerator and audit outputs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pipeline.formula.rules import MASSES, parse_formula
from pipeline.results.pregate_pg02_subformula_audit.subformula_enumerator import (
    ADDUCT_LIST,
    ADDUCT_TO_ID,
    CL_ION,
    ELECTRON,
    HCOO_ION,
    K_ION,
    MAX_CANDS_PER_PEAK,
    NA_ION,
    NH4_ION,
    PROTON,
    audit_peaks_grid_jit,
    enumerate_peak_candidates_jit,
    enumerate_peak_python_ref,
    unpack_ion_key,
)

pytestmark = pytest.mark.slow


def _jit_set(mz: float, tol_da: float, parent: np.ndarray, adduct: str, mode: str) -> set[tuple[int, ...]]:
    mode_id = {"M0": 0, "M1": 1, "M2": 2}[mode]
    keys = np.empty(MAX_CANDS_PER_PEAK, dtype=np.uint64)
    modes = np.empty(MAX_CANDS_PER_PEAK, dtype=np.int8)
    errs = np.empty(MAX_CANDS_PER_PEAK, dtype=np.float64)
    n = enumerate_peak_candidates_jit(mz, tol_da, parent.astype(np.int64), ADDUCT_TO_ID[adduct], keys, modes, errs)
    out: set[tuple[int, ...]] = set()
    for i in range(n):
        if int(modes[i]) <= mode_id and float(errs[i]) <= tol_da + 1e-12:
            out.add(unpack_ion_key(int(keys[i])))
    return out


@pytest.mark.parametrize("adduct", ADDUCT_LIST)
def test_jit_matches_bruteforce_all_10_adducts(adduct: str) -> None:
    """Numba O(1) (C, H) enumerator matches brute-force Python reference bit-for-bit across all 10 adducts."""
    # Multi-heteroatom test parent with enough H and O for -2H2O adducts
    parent = parse_formula("C8H14N2O4SCl")
    assert parent is not None
    # Pick representative fragment m/z values spanning low, mid, near-precursor, and carrier peaks
    m_parent = float(parent.astype(np.float64) @ MASSES)
    test_mzs = [
        34.9694,            # Cl-
        44.9982,            # HCOO-
        60.0444,            # C2H5NO + H+
        101.0709,           # mid fragment
        151.0500,           # mid fragment with Cl/S possibilities
        m_parent - 18.0106 + PROTON,
        m_parent + PROTON,
        m_parent - PROTON,
        m_parent + NA_ION,
        m_parent + K_ION,
        m_parent + NH4_ION,
        m_parent + HCOO_ION,
        m_parent + CL_ION,
        m_parent - ELECTRON,  # [M].+
        m_parent + ELECTRON,  # [M].-
    ]
    tol_da = 0.005  # 5 mDa
    for mz in test_mzs:
        for mode in ("M0", "M1", "M2"):
            ref = enumerate_peak_python_ref(mz, tol_da, parent, adduct, mode)
            got = _jit_set(mz, tol_da, parent, adduct, mode)
            assert got == ref, f"Mismatch for adduct={adduct} mode={mode} mz={mz}: got={got} ref={ref}"


def test_all_10_elements_and_36mda_split() -> None:
    """All 10 elements (C, H, N, O, P, S, F, Cl, Br, I) and 36.4 mDa CO vs C2H4 resolution."""
    # Parent containing all 10 elements
    parent = parse_formula("C10H16N2O4PSFClBrI")
    assert parent is not None
    # Exact subformula C2H2O (even-electron, RDBE=2) + H+ vs C3H6 (even-electron, RDBE=1) + H+
    f_co = parse_formula("C2H2O")
    f_c2h4 = parse_formula("C3H6")
    assert f_co is not None and f_c2h4 is not None
    mz_co = float(f_co @ MASSES) + PROTON
    mz_c2h4 = float(f_c2h4 @ MASSES) + PROTON
    assert abs(mz_c2h4 - mz_co) > 0.035  # 36.4 mDa

    # At 10 ppm (~0.43 mDa at m/z 43), both resolve cleanly with 100% separation
    set_co = _jit_set(mz_co, mz_co * 10e-6, parent, "[M+H]+", "M0")
    set_c2h4 = _jit_set(mz_c2h4, mz_c2h4 * 10e-6, parent, "[M+H]+", "M0")
    assert set_co == enumerate_peak_python_ref(mz_co, mz_co * 10e-6, parent, "[M+H]+", "M0")
    assert set_c2h4 == enumerate_peak_python_ref(mz_c2h4, mz_c2h4 * 10e-6, parent, "[M+H]+", "M0")
    assert set_co.isdisjoint(set_c2h4)

    # Check Br + I + P + F subformula is found
    f_heavy = parse_formula("C2H4PFBrI")
    assert f_heavy is not None
    mz_heavy = float(f_heavy @ MASSES) + PROTON
    got_heavy = _jit_set(mz_heavy, 0.002, parent, "[M+H]+", "M0")
    assert (2, 5, 0, 0, 1, 0, 1, 0, 1, 1, 0) in got_heavy


def test_grammar_physics_m0_m1_m2() -> None:
    """Verify M0 vs M1 carrier loss and M2 radical ion behavior on key adducts."""
    parent = parse_formula("C15H10O7")  # Quercetin
    assert parent is not None
    frag = parse_formula("C7H4O4")     # Even-electron RDA fragment
    assert frag is not None
    m_frag = float(frag @ MASSES)
    m_parent = float(parent @ MASSES)

    # 1. [M+Na]+: [frag+Na]+ in M0; [frag+H]+ only in M1/M2
    mz_na = m_frag + NA_ION
    mz_h = m_frag + PROTON
    assert len(_jit_set(mz_na, 0.001, parent, "[M+Na]+", "M0")) >= 1
    assert len(_jit_set(mz_h, 0.001, parent, "[M+Na]+", "M0")) == 0
    assert len(_jit_set(mz_h, 0.001, parent, "[M+Na]+", "M1")) >= 1

    # 2. [M+CH2O2-H]-: [frag_o1 - H]- (O=1 < 2, so cannot retain HCOO-) only in M1/M2; [M].- (HCOO. loss) only in M2
    frag_o1 = parse_formula("C7H6O")
    assert frag_o1 is not None
    mz_deprot = float(frag_o1 @ MASSES) - PROTON
    mz_rad_neg = m_parent + ELECTRON
    assert len(_jit_set(mz_deprot, 0.001, parent, "[M+CH2O2-H]-", "M0")) == 0
    assert len(_jit_set(mz_deprot, 0.001, parent, "[M+CH2O2-H]-", "M1")) >= 1
    assert len(_jit_set(mz_rad_neg, 0.001, parent, "[M+CH2O2-H]-", "M1")) == 0
    assert len(_jit_set(mz_rad_neg, 0.001, parent, "[M+CH2O2-H]-", "M2")) >= 1

    # 3. [M+H]+: radical cation [M].+ absent in M0/M1, present in M2
    mz_rad_pos = m_parent - ELECTRON
    assert len(_jit_set(mz_rad_pos, 0.001, parent, "[M+H]+", "M0")) == 0
    assert len(_jit_set(mz_rad_pos, 0.001, parent, "[M+H]+", "M1")) == 0
    assert len(_jit_set(mz_rad_pos, 0.001, parent, "[M+H]+", "M2")) >= 1

    # 4. [M-H2O+H]+: intact [M+H]+ exceeds dehydrated parent and must NOT match
    mz_intact = m_parent + PROTON
    assert len(_jit_set(mz_intact, 0.002, parent, "[M-H2O+H]+", "M2")) == 0


def test_grid_monotonicity_modes_and_tolerances() -> None:
    """Counts must be monotonically non-decreasing in mode (M0 <= M1 <= M2) and ppm (5 <= 10 <= 15 <= 20)."""
    parent = parse_formula("C27H30O16")  # Rutin (610 Da)
    assert parent is not None
    mzs = np.array([153.0182, 303.0499, 302.0421, 465.1028, 611.1607, 633.1426], dtype=np.float64)
    ppm_grid = np.array([5.0, 10.0, 15.0, 20.0], dtype=np.float64)
    for adduct in ADDUCT_LIST:
        counts, min_err = audit_peaks_grid_jit(mzs, parent.astype(np.int64), ADDUCT_TO_ID[adduct], ppm_grid, 0.0)
        assert counts.shape == (len(mzs), 3, 4)
        assert min_err.shape == (len(mzs), 3)
        assert np.all(counts[:, 0, :] <= counts[:, 1, :])
        assert np.all(counts[:, 1, :] <= counts[:, 2, :])
        for t in range(3):
            assert np.all(counts[:, :, t] <= counts[:, :, t + 1])


def test_tokenizer_spec_and_audit_artifacts_if_present() -> None:
    """Validate tokenizer_spec.json and audit_report.json invariants once generated."""
    res_dir = Path(__file__).resolve().parents[1] / "results" / "pregate_pg02_subformula_audit"
    spec_path = res_dir / "tokenizer_spec.json"
    if not spec_path.exists():
        pytest.skip("tokenizer_spec.json not yet generated")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    assert spec["schema_version"] == "pg02_tokenizer_spec/v1"
    assert spec["casmi_files_read"] == 0
    assert spec["recommended_ppm"] in (5, 10, 15, 20)
    assert spec["recommended_grammar"] in ("M0", "M1", "M2")
    assert spec["recommended_top_k"] >= 1
    assert spec["continuous_fourier_mz_residual_verdict"] in ("REQUIRED", "OPTIONAL")
    assert isinstance(spec["mandatory_continuous_fourier_mz_residual"], bool)
    assert len(spec["adducts_covered"]) == 10
    # Gate rule check: if max unassigned TIC > 0.10 on any adduct or >500 Da bin, MUST be REQUIRED
    if spec["gate_evidence"]["max_unassigned_tic_any_adduct_or_gt500"] > 0.10:
        assert spec["mandatory_continuous_fourier_mz_residual"] is True
        assert spec["continuous_fourier_mz_residual_verdict"] == "REQUIRED"
