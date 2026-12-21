"""Unit and regression tests for Track 1A Phase 2 (`wave_d_s4_t1a_v2`) library matching rules:
  - `linear_fragment_pair_cosines` (precursor-stripped unweighted linear fragment cosine)
  - `min_linear_cosine` dual-metric base-peak agreement guard in `library_matches`
  - `effective_library_cutoff` light-precursor cutoff helper (`light_cutoff` / `light_precursor_mz`)
  - Strict backward compatibility for legacy / `wave_d_s4` / `wave_d_s4_t1a` callers
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import config as CFG
from pipeline.isomer_rank import library_match as LM
from pipeline.isomer_rank import score
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR, TOL_DA
from pipeline.tests.test_library_safe_rule import _FakeRef, _make_query_spectra


def test_linear_fragment_pair_cosines_exact_and_precursor_stripped() -> None:
    # Query has 3 fragment peaks + 1 intact precursor peak at 299.5 (stripped since 300.0 - 1.5 = 298.5)
    qmz = np.array([100.0, 150.0, 200.0, 299.5], dtype=np.float64)
    qit = np.array([10.0, 100.0, 10.0, 9999.0], dtype=np.float64)
    qoff = np.array([0, 4], dtype=np.int64)
    qprec = np.array([300.0], dtype=np.float64)

    # Reference 0: identical fragment intensities (linear cosine == 1.0 despite different precursor peak)
    # Reference 1: base peak swapped to 100.0 instead of 150.0 (same peaks, very low linear cosine)
    rmz = np.array([100.0, 150.0, 200.0, 299.5, 100.0, 150.0, 200.0], dtype=np.float64)
    rit = np.array([10.0, 100.0, 10.0, 1.0, 100.0, 10.0, 10.0], dtype=np.float64)
    roff = np.array([0, 4, 7], dtype=np.int64)
    rprec = np.array([300.0, 300.0], dtype=np.float64)

    out = LM.linear_fragment_pair_cosines(
        np.array([0, 0]), np.array([0, 1]),
        qmz, qit, qoff, qprec,
        rmz, rit, roff, rprec,
        TOL_DA, BELOW_PRECURSOR, False,
    )
    assert out.shape == (2,)
    assert np.isclose(out[0], 1.0, atol=1e-12)
    # Hand-computed for ref 1: (10*100 + 100*10 + 10*10) / (10^2 + 100^2 + 10^2) = 2100 / 10200
    expected_1 = (10.0 * 100.0 + 100.0 * 10.0 + 10.0 * 10.0) / (10.0**2 + 100.0**2 + 10.0**2)
    assert np.isclose(out[1], expected_1, atol=1e-12)


def test_linear_fragment_pair_cosines_edge_cases() -> None:
    # Empty pair list
    empty = LM.linear_fragment_pair_cosines(
        np.zeros(0, np.int64), np.zeros(0, np.int64),
        np.zeros(0), np.zeros(0), np.array([0]), np.zeros(0),
        np.zeros(0), np.zeros(0), np.array([0]), np.zeros(0),
    )
    assert len(empty) == 0

    # Non-finite and non-positive intensities are ignored safely (no NaN)
    qmz = np.array([100.0, 150.0], dtype=np.float64)
    qit = np.array([np.nan, -5.0], dtype=np.float64)
    qoff = np.array([0, 2], dtype=np.int64)
    qprec = np.array([300.0], dtype=np.float64)
    rmz = np.array([100.0, 150.0], dtype=np.float64)
    rit = np.array([10.0, 20.0], dtype=np.float64)
    roff = np.array([0, 2], dtype=np.int64)
    rprec = np.array([300.0], dtype=np.float64)
    out = LM.linear_fragment_pair_cosines(
        np.array([0]), np.array([0]), qmz, qit, qoff, qprec, rmz, rit, roff, rprec
    )
    assert out[0] == 0.0


def test_min_linear_cosine_rejects_base_peak_mismatch_and_keeps_legacy_parity() -> None:
    # Candidate 0: 5 matching peaks with base peak swapped -> high weighted entropy, low linear cosine (~0.22)
    # Candidate 1: 5 matching peaks with matching base peak -> high weighted entropy AND high linear cosine (~1.0)
    mzs = [100.0, 120.0, 140.0, 160.0, 180.0]
    q_int = [100.0, 10.0, 10.0, 10.0, 10.0]
    r0_int = [10.0, 100.0, 10.0, 10.0, 10.0]  # base peak disagrees!
    r1_int = [100.0, 10.0, 10.0, 10.0, 10.0]  # base peak agrees!

    ref = _FakeRef([
        (0, "[M+H]+", 300.0, mzs, r0_int),
        (1, "[M+H]+", 300.0, mzs, r1_int),
    ])
    spec = _make_query_spectra([(0, "[M+H]+", 300.0, mzs, q_int)])
    mol = np.array([0, 0], dtype=np.int64)
    key_index = np.array([0, 1], dtype=np.int64)

    # Default min_linear_cosine=0.0 matches explicit 0.0 bit-for-bit
    lib_def, ns_def, na_def, info_def = LM.library_matches(
        ref, mol, key_index, spec, None, log=lambda *a: None,
        metric="entropy", min_matched_peaks=4, polarity_blend=0.75,
    )
    lib_z, ns_z, na_z, _ = LM.library_matches(
        ref, mol, key_index, spec, None, log=lambda *a: None,
        metric="entropy", min_matched_peaks=4, polarity_blend=0.75, min_linear_cosine=0.0,
    )
    np.testing.assert_array_equal(lib_def, lib_z)
    np.testing.assert_array_equal(ns_def, ns_z)
    np.testing.assert_array_equal(na_def, na_z)
    assert "min_linear_cosine" not in info_def["counts"]
    assert lib_def[0] > 0.70  # Entropy alone is high despite base-peak swap
    assert lib_def[1] > 0.99

    # With min_linear_cosine=0.50: candidate 0 is zeroed out, candidate 1 is untouched
    lib_v2, _, _, info_v2 = LM.library_matches(
        ref, mol, key_index, spec, None, log=lambda *a: None,
        metric="entropy", min_matched_peaks=4, polarity_blend=0.75, min_linear_cosine=0.50,
    )
    assert info_v2["counts"]["min_linear_cosine"] == 0.50
    assert lib_v2[0] == 0.0
    assert np.isclose(lib_v2[1], lib_def[1], atol=1e-12)


def test_min_linear_cosine_interacts_with_polarity_blend() -> None:
    # Candidate 0 has strong + match (ent=1.0, lcos=1.0) and contradictory - match (ent~0.76, lcos~0.22)
    mzs = [100.0, 120.0, 140.0, 160.0, 180.0]
    q_int = [100.0, 10.0, 10.0, 10.0, 10.0]
    r_bad = [10.0, 100.0, 10.0, 10.0, 10.0]

    ref = _FakeRef([
        (0, "[M+H]+", 400.0, mzs, q_int),
        (0, "[M-H]-", 398.0, mzs, r_bad),
    ])
    spec = _make_query_spectra([
        (0, "[M+H]+", 400.0, mzs, q_int),
        (0, "[M-H]-", 398.0, mzs, q_int),
    ])
    mol = np.array([0], dtype=np.int64)
    key_index = np.array([0], dtype=np.int64)

    lib_t1a, _, _, _ = LM.library_matches(
        ref, mol, key_index, spec, None, log=lambda *a: None,
        metric="entropy", min_matched_peaks=4, polarity_blend=0.75,
    )
    lib_v2, _, _, _ = LM.library_matches(
        ref, mol, key_index, spec, None, log=lambda *a: None,
        metric="entropy", min_matched_peaks=4, polarity_blend=0.75, min_linear_cosine=0.50,
    )
    # Without lcos floor, neg match is ~0.76 -> blended ~0.94
    assert lib_t1a[0] > 0.90
    # With lcos floor=0.50, neg match becomes 0.0 -> blended = 0.75 * 1.0 + 0.25 * 0.0 = 0.75
    assert np.isclose(lib_v2[0], 0.75, atol=1e-12)


def test_effective_library_cutoff_light_heavy_and_e180() -> None:
    spec = {
        "mol": np.array([0, 0, 1, 2], dtype=np.int64),
        "precursor_mz": np.array([340.1, 360.2, 420.5, np.nan], dtype=np.float64),
    }
    # 4 candidates: mol 0 (light: min_prec=340.1<=350), mol 0 e180, mol 1 (heavy: 420.5>350), mol 2 (NaN prec)
    mol = np.array([0, 0, 1, 2], dtype=np.int64)
    e180 = np.array([False, True, False, False], dtype=bool)

    # Default (light_cutoff=None): uniform 0.75 except e180=0.90
    cut_t1a = LM.effective_library_cutoff(0.75, mol, spec, e180_mask=e180, e180_high_gate_cutoff=0.90)
    np.testing.assert_allclose(cut_t1a, [0.75, 0.90, 0.75, 0.75])

    # Opt-in light_cutoff=0.80 at <=350 Da: mol 0 non-e180 gets 0.80, e180 stays 0.90, heavy and NaN stay 0.75
    cut_v2 = LM.effective_library_cutoff(
        0.75, mol, spec, e180_mask=e180, e180_high_gate_cutoff=0.90,
        light_cutoff=0.80, light_precursor_mz=350.0,
    )
    np.testing.assert_allclose(cut_v2, [0.80, 0.90, 0.75, 0.75])


def test_validate_and_record_v2_options() -> None:
    base_kw = dict(
        reference=Path("/fake"),
        hide=None,
        library_mode="fragment_max",
        library_metric="entropy",
        library_min_matched=4,
        library_cutoff=0.75,
        library_polarity_blend=0.75,
        library_tie_band=0.0,
        lib_weight=score.LIB_WEIGHT,
        lib_floor=score.LIB_FLOOR,
        multi_adduct_bonus=score.MULTI_ADDUCT_BONUS,
        e180_exclude_keys=None,
        e180_library_policy="off",
        e180_high_gate_cutoff=0.90,
        e180_high_gate_min_matched=4,
    )
    # Default backward compatibility
    v_def = LM.validate_library_options(**base_kw)
    assert v_def["library_light_cutoff"] is None
    assert v_def["library_min_linear_cosine"] == 0.0
    rec_def = LM.library_record_block(
        reference=Path("/fake"), library_mode="fragment_max", library_metric="entropy",
        library_cross_adduct=True, library_min_matched=4, library_cutoff=0.75,
        library_polarity_blend=0.75, library_tie_band=0.0, lib_weight=0.0,
        lib_floor=0.5, multi_adduct_bonus=0.0, listnet_info=None, ln_meta=None,
    )
    assert "library_light_cutoff" not in rec_def
    assert "library_min_linear_cosine" not in rec_def

    # Opt-in v2 options
    v_v2 = LM.validate_library_options(
        **base_kw, library_light_cutoff=0.80, library_light_precursor_mz=350.0, library_min_linear_cosine=0.50
    )
    assert v_v2["library_light_cutoff"] == 0.80
    assert v_v2["library_light_precursor_mz"] == 350.0
    assert v_v2["library_min_linear_cosine"] == 0.50
    rec_v2 = LM.library_record_block(
        reference=Path("/fake"), library_mode="fragment_max", library_metric="entropy",
        library_cross_adduct=True, library_min_matched=4, library_cutoff=0.75,
        library_light_cutoff=0.80, library_light_precursor_mz=350.0,
        library_polarity_blend=0.75, library_min_linear_cosine=0.50,
        library_tie_band=0.0, lib_weight=0.0, lib_floor=0.5, multi_adduct_bonus=0.0,
        listnet_info=None, ln_meta=None,
    )
    assert rec_v2["library_light_cutoff"] == 0.80
    assert rec_v2["library_light_precursor_mz"] == 350.0
    assert rec_v2["library_min_linear_cosine"] == 0.50

    # Invalid inputs rejected
    with pytest.raises(ValueError):
        LM.validate_library_options(**base_kw, library_min_linear_cosine=1.5)
    with pytest.raises(ValueError):
        LM.validate_library_options(**base_kw, library_min_linear_cosine=True)
    with pytest.raises(ValueError):
        LM.validate_library_options(**base_kw, library_light_cutoff=-0.1)
    with pytest.raises(ValueError):
        LM.validate_library_options(**base_kw, library_light_precursor_mz=0.0)
    with pytest.raises(ValueError):
        LM.validate_library_options(**{**base_kw, "library_mode": "legacy", "library_polarity_blend": 1.0}, library_min_linear_cosine=0.5)


def test_config_v2_options_profile_and_kaggle_stack() -> None:
    for key, default in (
        ("library_light_cutoff", None),
        ("library_light_precursor_mz", 350.0),
        ("library_min_linear_cosine", 0.0),
    ):
        assert key in CFG.SPEC_BY_KEY
        assert CFG.SPEC_BY_KEY[key].default == default

    # --set override parsing (local + kaggle)
    assert CFG.parse_set_override("library_light_cutoff=0.80") == ("library_light_cutoff", 0.80)
    assert CFG.parse_set_override("library_light_cutoff=null") == ("library_light_cutoff", None)
    assert CFG.parse_set_override("library_light_precursor_mz=350.0") == ("library_light_precursor_mz", 350.0)
    assert CFG.parse_set_override("library_min_linear_cosine=0.50") == ("library_min_linear_cosine", 0.50)
    assert CFG.parse_set_override("library_light_cutoff=0.80", kaggle_mode=True) == ("library_light_cutoff", 0.80)
    assert CFG.parse_set_override("library_min_linear_cosine=0.50", kaggle_mode=True) == ("library_min_linear_cosine", 0.50)

    # wave_d_s4_t1a defaults unchanged; wave_d_s4_t1a_v2 enables only the v2 knobs
    t1a = CFG.PipelineConfig.from_profile("wave_d_s4_t1a", kaggle_mode=False)
    v2 = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2", kaggle_mode=False)
    v2_kag = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2", kaggle_mode=True)
    assert t1a.library_light_cutoff is None
    assert t1a.library_min_linear_cosine == 0.0
    assert v2.library_cutoff == 0.75
    assert v2.library_light_cutoff == 0.80
    assert v2.library_light_precursor_mz == 350.0
    assert v2.library_polarity_blend == 0.75
    assert v2.library_min_linear_cosine == 0.50
    sopts = v2_kag.to_stack_options()
    assert sopts["library_light_cutoff"] == 0.80
    assert sopts["library_min_linear_cosine"] == 0.50
    # Default 350.0 is omitted from minimal stack options; non-default value is preserved
    assert "library_light_precursor_mz" not in sopts
    from dataclasses import replace as dc_replace
    v2_kag_325 = dc_replace(v2_kag, library_light_precursor_mz=325.0)
    assert v2_kag_325.to_stack_options()["library_light_precursor_mz"] == 325.0

    # Cross-option validation
    with pytest.raises(ValueError, match="library_min_linear_cosine"):
        CFG.PipelineConfig(library_mode="legacy", library_min_linear_cosine=0.50).validate()
    with pytest.raises(ValueError, match="library-light-cutoff"):
        CFG.PipelineConfig(library_mode="continuous", library_light_cutoff=0.80).validate()
    with pytest.raises(ValueError, match="library-light-precursor-mz"):
        CFG.PipelineConfig(library_mode="fragment_max", library_light_precursor_mz=300.0).validate()


def test_effective_library_cutoff_mixed_adducts_and_missing_precursors() -> None:
    # Mol 0: mixed [M+H]+ (351.2 > 350) and [M-H]- (349.2 <= 350) -> min is 349.2 <= 350 (light)
    # Mol 1: one NaN precursor and one valid light precursor (320.0 <= 350) -> min finite is 320.0 (light)
    # Mol 2: zero and negative invalid precursors -> ignored, treated as heavy (base_cutoff)
    # Mol 3: no spectra at all -> treated as heavy (base_cutoff)
    spec = {
        "mol": np.array([0, 0, 1, 1, 2, 2], dtype=np.int64),
        "precursor_mz": np.array([351.2, 349.2, np.nan, 320.0, 0.0, -10.0], dtype=np.float64),
    }
    mol = np.array([0, 1, 2, 3], dtype=np.int64)
    cut = LM.effective_library_cutoff(0.75, mol, spec, light_cutoff=0.80, light_precursor_mz=350.0)
    np.testing.assert_allclose(cut, [0.80, 0.80, 0.75, 0.75])

    # Empty spectra dict falls back cleanly to base_cutoff
    cut_empty = LM.effective_library_cutoff(0.75, mol, {}, light_cutoff=0.80, light_precursor_mz=350.0)
    np.testing.assert_allclose(cut_empty, [0.75, 0.75, 0.75, 0.75])

    # light_cutoff < base_cutoff can never lower the cutoff below base_cutoff
    cut_no_lower = LM.effective_library_cutoff(0.75, mol, spec, light_cutoff=0.60, light_precursor_mz=350.0)
    np.testing.assert_allclose(cut_no_lower, [0.75, 0.75, 0.75, 0.75])
