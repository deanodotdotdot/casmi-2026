"""Unit & report-integrity tests for PG-05 (Paired Orbitrap/QTOF <-> timsTOF Peak-Survival Bridge)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from pipeline.results.pregate_pg05_crossinst_bridge import bridge_model as BM

pytestmark = pytest.mark.slow

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "pregate_pg05_crossinst_bridge"


def test_is_cho_formula() -> None:
    assert BM.is_cho_formula("C15H10O6") is True
    assert BM.is_cho_formula("C10H16") is True
    assert BM.is_cho_formula("C15H11NO5") is False
    assert BM.is_cho_formula("C12H18O4S") is False
    assert BM.is_cho_formula("") is False
    assert BM.is_cho_formula(None) is False


def test_parse_ce() -> None:
    ce, st = BM.parse_ce([20.0, 40.0, 60.0])
    assert math.isclose(ce, 40.0)
    assert st == 1.0

    ce1, st1 = BM.parse_ce([35.0])
    assert math.isclose(ce1, 35.0)
    assert st1 == 0.0

    ce0, st0 = BM.parse_ce([])
    assert math.isnan(ce0)
    assert st0 == 0.0


def test_stereo_stripped_descriptors_invariant() -> None:
    d_r = BM.compute_stereo_stripped_descriptors("C[C@H](O)c1ccccc1")
    d_s = BM.compute_stereo_stripped_descriptors("C[C@@H](O)c1ccccc1")
    d_flat = BM.compute_stereo_stripped_descriptors("CC(O)c1ccccc1")
    assert len(d_r) == 5
    assert all(math.isfinite(x) for x in d_r)
    assert d_r == d_s == d_flat
    assert d_r[4] == 1.0  # 1 ring


def test_normalize_and_match_peaks() -> None:
    mz, it = BM.normalize_spectrum([200.0, 100.0, 150.0, 50.0], [50.0, 100.0, 0.0, -1.0])
    assert np.allclose(mz, [100.0, 200.0])
    assert np.allclose(it, [1.0, 0.5])

    src = np.array([100.0, 150.0, 200.0])
    tgt_mz = np.array([100.005, 150.02, 199.995, 200.002])
    tgt_it = np.array([0.8, 0.9, 0.3, 0.7])
    matched = BM.match_peak_intensities(src, tgt_mz, tgt_it, tol=0.01)
    assert np.allclose(matched, [0.8, 0.0, 0.7])


def test_peak_presence_f1_exact() -> None:
    pm = np.array([100.0, 150.0, 200.0, 300.0])
    pi = np.array([1.0, 0.05, 0.005, 0.8])
    tm = np.array([100.004, 175.0, 300.002])
    ti = np.array([0.9, 0.2, 0.5])

    # At >= 1%: pred has {100, 150, 300} (3), true has {100, 175, 300} (3), matched=2 -> F1=2/3
    f1, prec, rec = BM.peak_presence_f1(pm, pi, tm, ti, thresh=0.01)
    assert math.isclose(f1, 2.0 / 3.0, rel_tol=1e-6)
    assert math.isclose(prec, 2.0 / 3.0, rel_tol=1e-6)
    assert math.isclose(rec, 2.0 / 3.0, rel_tol=1e-6)

    # Fragment-only below precursor=300.0 (cutoff 298.5): pred has {100, 150}, true has {100, 175}, matched=1 -> F1=0.5
    f1_f, _, _ = BM.peak_presence_f1(pm, pi, tm, ti, thresh=0.01, prec_mz=300.0, below_precursor=1.5)
    assert math.isclose(f1_f, 0.5, rel_tol=1e-6)


def test_extract_features_and_translate_spectrum() -> None:
    omz = np.array([100.0, 150.0, 200.0, 299.5])
    oint = np.array([0.2, 1.0, 0.001, 0.5])
    desc = (298.1, 3.0, 4.0, 0.4, 2.0)
    X, keep, x_prec = BM.extract_spectrum_peak_features(
        omz, oint, 299.5, "[M+H]+", "positive", "Orbitrap", 35.0, 0.0, desc,
    )
    assert X.shape == (3, len(BM.PEAK_FEATURE_NAMES))
    assert x_prec.shape == (len(BM.PREC_FEATURE_NAMES),)
    assert np.array_equal(keep, np.array([0, 1, 3]))
    assert X[2, 5] == 1.0  # precursor region flag

    # Fallback when all p_surv < tau still returns valid non-empty normalized spectrum
    tr_mz, tr_int = BM.translate_spectrum(
        omz, keep, np.array([0.1, 0.2, 0.05]), np.array([-1.0, -0.2, -0.5]),
        prec_mz=299.5, p_prec_surv=0.1, pred_prec_logi=-1.0, tau=0.8,
    )
    assert len(tr_mz) == 3
    assert np.all(np.diff(tr_mz) >= 0)
    assert math.isclose(float(np.max(tr_int)), 1.0, rel_tol=1e-6)


def test_pg05_artifacts_and_zero_leak_invariants() -> None:
    # Zero .joblib files anywhere in results dir
    joblibs = list(RESULTS_DIR.rglob("*.joblib"))
    assert len(joblibs) == 0, f"Unexpected .joblib artifacts: {joblibs}"

    report_path = RESULTS_DIR / "bridge_gate_report.json"
    summary_path = RESULTS_DIR / "summary.json"
    assert report_path.exists(), "bridge_gate_report.json missing"
    assert summary_path.exists(), "summary.json missing"

    rep = json.loads(report_path.read_text(encoding="utf-8"))
    summ = json.loads(summary_path.read_text(encoding="utf-8"))

    # Strict zero-CASMI & zero-leak assertions
    assert rep["casmi_files_read"] == 0
    assert rep["banned_stats"]["casmi_files_read"] == 0
    assert rep["corpus_stats"]["clean_vs_banned_all_ik14_overlap"] == 0
    assert rep["corpus_stats"]["zs_vs_banned_nodev_ik14_overlap"] == 0
    assert rep["corpus_stats"]["clean_vs_zs_ik14_overlap"] == 0
    assert rep["eval2_track1a_library_likelihood"]["casmi_files_read"] == 0

    # Gate consistency
    gd = rep["gate_decisions"]
    assert gd["glacier_v3_133k_cho_bridge_gate"] in ("GO", "NO_GO")
    assert gd["track1a_crossinst_library_gate"] in ("GO", "NO_GO")
    if gd["glacier_v3_133k_cho_bridge_gate"] == "NO_GO":
        kd = gd["glacier_v3_key_deltas"]
        assert min(
            kd["clean_oof_non_e180_f1_1pct_delta"],
            kd["clean_oof_cho_f1_1pct_delta"],
            kd["zeroshot_non_e180_f1_1pct_delta"],
            kd["zeroshot_cho_f1_1pct_delta"],
        ) < gd["glacier_v3_f1_gate_threshold"]

    assert summ["metrics"]["casmi_files_read"] == 0
    assert summ["id"] == "pregate_pg05_crossinst_bridge"
