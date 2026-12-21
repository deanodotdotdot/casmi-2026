"""Unit tests for Wave 14 T08 (`pipeline/subformula_ranker/conditional_blend.py`)."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from pipeline.subformula_ranker.conditional_blend import (
    apply_conditional_variance_locked_blend,
    blend_from_raw_w13c1,
    compute_molecule_weight,
    compute_shortlist_zscores,
    zscore_1d,
)
from pipeline.subformula_ranker.scorer import _zscore_1d, apply_variance_locked_blend

pytestmark = pytest.mark.slow


def _make_synthetic_batch(seed: int = 42):
    rng = np.random.default_rng(seed)
    mol_sizes = [8, 12, 2, 1, 15, 6]
    mol_short = np.concatenate([np.full(k, i, dtype=np.int64) for i, k in enumerate(mol_sizes)])
    n = len(mol_short)
    sp_base = rng.normal(loc=10.0, scale=3.5, size=n)
    prior = rng.normal(loc=-1.0, scale=1.5, size=n)
    base_score = sp_base + prior
    h2 = rng.normal(loc=0.5, scale=2.0, size=n)
    h1_bce = rng.normal(loc=-2.0, scale=5.0, size=n)
    is_pub = rng.random(n) < 0.5
    return sp_base, base_score, h2, h1_bce, is_pub, mol_short, len(mol_sizes)


def test_uniform_mode_is_bit_exact_with_shipped_apply_variance_locked_blend() -> None:
    sp_base, _, h2, h1_bce, _, mol_short, n_mol = _make_synthetic_batch(101)
    z_h2, z_h1, _ = compute_shortlist_zscores(h2, h1_bce, mol_short, n_mol, h1_frac=0.25)

    for w in (0.0, 0.015, 0.15, 0.25):
        for hf in (0.0, 0.25, 0.5, 1.0):
            sp_ref, _ = apply_variance_locked_blend(
                sp_base, z_h2, z_h1, mol_short, n_mol, weight=w, h1_frac=hf
            )
            sp_new, info = apply_conditional_variance_locked_blend(
                sp_base, z_h2, z_h1, mol_short, n_mol, mode="uniform", w_base=w, h1_frac=hf
            )
            assert np.array_equal(sp_new, sp_ref), f"Not bit-exact for w={w}, h1_frac={hf}"
            assert info["max_abs_std_ratio_err"] < 1e-12


def test_variance_lock_exact_across_all_modes() -> None:
    sp_base, base_score, h2, h1_bce, is_pub, mol_short, n_mol = _make_synthetic_batch(202)
    for mode in ("uniform", "mol_top1_pubchem", "mol_top3_pubchem_frac"):
        sp_new, info = blend_from_raw_w13c1(
            sp_base,
            h2,
            h1_bce,
            mol_short,
            n_mol,
            base_score=base_score if mode != "uniform" else None,
            is_pubchem_only=is_pub if mode != "uniform" else None,
            mode=mode,
            w_base=0.015,
            w_pub=0.25,
            h1_frac=0.25,
        )
        assert info["max_abs_std_ratio_err"] < 1e-12
        assert np.all(np.isfinite(sp_new))
        # Verify exact mean and std preservation per molecule
        for mi in range(n_mol):
            idx = np.flatnonzero(mol_short == mi)
            if len(idx) < 2:
                assert np.array_equal(sp_new[idx], sp_base[idx])
                continue
            std_b = float(np.std(sp_base[idx]))
            std_n = float(np.std(sp_new[idx]))
            mean_b = float(np.mean(sp_base[idx]))
            mean_n = float(np.mean(sp_new[idx]))
            assert abs(std_n / std_b - 1.0) < 1e-12
            assert abs(mean_n - mean_b) < 1e-11


def test_zero_candidate_level_prior_distortion() -> None:
    """Every candidate in molecule m gets the exact same scalar weight w_m (matches uniform w_m)."""
    sp_base, base_score, h2, h1_bce, is_pub, mol_short, n_mol = _make_synthetic_batch(303)
    z_h2, z_h1, _ = compute_shortlist_zscores(h2, h1_bce, mol_short, n_mol, h1_frac=0.25)

    for mode in ("mol_top1_pubchem", "mol_top3_pubchem_frac"):
        sp_cond, _ = apply_conditional_variance_locked_blend(
            sp_base,
            z_h2,
            z_h1,
            mol_short,
            n_mol,
            base_score=base_score,
            is_pubchem_only=is_pub,
            mode=mode,
            w_base=0.015,
            w_pub=0.25,
            h1_frac=0.25,
        )
        for mi in range(n_mol):
            idx = np.flatnonzero(mol_short == mi)
            w_m = compute_molecule_weight(
                base_score[idx], is_pub[idx], mode=mode, w_base=0.015, w_pub=0.25
            )
            sp_scalar, _ = apply_variance_locked_blend(
                sp_base[idx],
                z_h2[idx],
                z_h1[idx],
                np.zeros(len(idx), dtype=np.int64),
                1,
                weight=w_m,
                h1_frac=0.25,
            )
            assert np.array_equal(sp_cond[idx], sp_scalar)


def test_mol_top1_pubchem_edge_cases() -> None:
    # Single molecule with 5 candidates: top1 is index 2
    sp_base = np.array([1.0, 2.0, 5.0, 3.0, 4.0], dtype=np.float64)
    base_score = np.array([1.0, 2.0, 9.5, 3.0, 4.0], dtype=np.float64)
    z_h2 = zscore_1d(np.array([0.2, -0.5, 0.8, 1.5, -0.1]))
    z_h1 = zscore_1d(np.array([-0.1, 0.4, 0.3, 0.9, -0.6]))
    mol_short = np.zeros(5, dtype=np.int64)

    # Case 1: top1 annotated, all others PubChem-only -> must use w_base
    is_pub_ann_top1 = np.array([True, True, False, True, True], dtype=bool)
    sp_ann, info_ann = apply_conditional_variance_locked_blend(
        sp_base, z_h2, z_h1, mol_short, 1,
        base_score=base_score, is_pubchem_only=is_pub_ann_top1,
        mode="mol_top1_pubchem", w_base=0.015, w_pub=0.25, h1_frac=0.25,
    )
    sp_ref_base, _ = apply_variance_locked_blend(
        sp_base, z_h2, z_h1, mol_short, 1, weight=0.015, h1_frac=0.25
    )
    assert np.array_equal(sp_ann, sp_ref_base)
    assert info_ann["molecules_elevated"] == 0

    # Flipping non-top1 flags does not change output at all
    is_pub_ann_top1_alt = np.array([False, False, False, False, False], dtype=bool)
    sp_ann_alt, _ = apply_conditional_variance_locked_blend(
        sp_base, z_h2, z_h1, mol_short, 1,
        base_score=base_score, is_pubchem_only=is_pub_ann_top1_alt,
        mode="mol_top1_pubchem", w_base=0.015, w_pub=0.25, h1_frac=0.25,
    )
    assert np.array_equal(sp_ann, sp_ann_alt)

    # Case 2: top1 PubChem-only, all others annotated -> must use w_pub
    is_pub_top1 = np.array([False, False, True, False, False], dtype=bool)
    sp_pub, info_pub = apply_conditional_variance_locked_blend(
        sp_base, z_h2, z_h1, mol_short, 1,
        base_score=base_score, is_pubchem_only=is_pub_top1,
        mode="mol_top1_pubchem", w_base=0.015, w_pub=0.25, h1_frac=0.25,
    )
    sp_ref_pub, _ = apply_variance_locked_blend(
        sp_base, z_h2, z_h1, mol_short, 1, weight=0.25, h1_frac=0.25
    )
    assert np.array_equal(sp_pub, sp_ref_pub)
    assert info_pub["molecules_elevated"] == 1

    # Case 3: NaN in base_score is ignored (does not win argmax)
    base_with_nan = np.array([np.nan, 2.0, 9.5, 3.0, 4.0], dtype=np.float64)
    w_nan = compute_molecule_weight(
        base_with_nan, is_pub_top1, mode="mol_top1_pubchem", w_base=0.015, w_pub=0.25
    )
    assert w_nan == pytest.approx(0.25)

    # Case 4: w_base == 0.0 with annotated top1 -> exact no-op
    sp_noop, _ = apply_conditional_variance_locked_blend(
        sp_base, z_h2, z_h1, mol_short, 1,
        base_score=base_score, is_pubchem_only=is_pub_ann_top1,
        mode="mol_top1_pubchem", w_base=0.0, w_pub=0.25, h1_frac=0.25,
    )
    assert np.array_equal(sp_noop, sp_base)


def test_mol_top3_pubchem_frac_edge_cases() -> None:
    # 5 candidates; sorted by base_score descending: indices [2, 4, 3, 1, 0]
    base_score = np.array([1.0, 2.0, 9.5, 3.0, 4.0], dtype=np.float64)
    wb, wp = 0.015, 0.255

    # 0/3, 1/3, 2/3, 3/3 PubChem-only among top 3 ([2, 4, 3])
    cases = [
        ([True, True, False, False, False], 0.0),
        ([False, False, True, False, False], 1.0 / 3.0),
        ([False, False, True, False, True], 2.0 / 3.0),
        ([False, False, True, True, True], 1.0),
    ]
    for flags, expected_frac in cases:
        w_m = compute_molecule_weight(
            base_score, np.array(flags, dtype=bool),
            mode="mol_top3_pubchem_frac", w_base=wb, w_pub=wp,
        )
        assert w_m == pytest.approx(wb + expected_frac * (wp - wb), abs=1e-15)

    # Only 2 candidates (n < 3) -> denominator is 2
    w_two = compute_molecule_weight(
        np.array([5.0, 3.0]), np.array([True, False]),
        mode="mol_top3_pubchem_frac", w_base=wb, w_pub=wp,
    )
    assert w_two == pytest.approx(wb + 0.5 * (wp - wb), abs=1e-15)

    # NaN in base_score pushed out of top 3
    w_nan = compute_molecule_weight(
        np.array([np.nan, 2.0, 9.5, 3.0, 4.0]),
        np.array([True, False, False, False, False]),
        mode="mol_top3_pubchem_frac", w_base=wb, w_pub=wp,
    )
    assert w_nan == pytest.approx(wb, abs=1e-15)


def test_compute_shortlist_zscores_parity_and_t05_regression() -> None:
    # Parity with scorer._zscore_1d + NaN/Inf safety
    raw_h2 = np.array([1.0, 2.0, np.nan, 5.0, np.inf, -np.inf, 3.0, 3.0, 3.0])
    raw_h1 = np.array([-2.0, 0.0, 4.0, 6.0, 1.0, 2.0, 1.0, 5.0, 9.0])
    mol_short = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1], dtype=np.int64)

    z_h2, z_h1, z_blend = compute_shortlist_zscores(raw_h2, raw_h1, mol_short, 2, h1_frac=0.25)
    assert np.all(np.isfinite(z_h2))
    assert np.all(np.isfinite(z_h1))
    assert np.all(np.isfinite(z_blend))
    assert np.array_equal(z_h2[:6], _zscore_1d(raw_h2[:6]))
    assert np.array_equal(z_h1[:6], _zscore_1d(raw_h1[:6]))
    assert np.array_equal(z_h2[6:], np.zeros(3))  # constant h2 -> 0.0
    assert np.array_equal(z_blend, 0.75 * z_h2 + 0.25 * z_h1)

    # T05 regression check: shortlist-only z-score != all-candidate z-score when tail differs
    all_h2 = np.array([10.0, 12.0, 14.0, -50.0, -60.0])
    sl_h2 = all_h2[:3]
    z_all = _zscore_1d(all_h2)[:3]
    z_sl, _, _ = compute_shortlist_zscores(sl_h2, sl_h2, np.zeros(3, dtype=np.int64), 1)
    assert not np.allclose(z_all, z_sl)
    assert abs(float(np.mean(z_sl))) < 1e-12
    assert abs(float(np.std(z_sl)) - 1.0) < 1e-12


def test_validation_errors_and_pure_numpy_imports() -> None:
    sp = np.array([1.0, 2.0, 3.0])
    z = np.array([-1.0, 0.0, 1.0])
    m = np.zeros(3, dtype=np.int64)

    with pytest.raises(ValueError):
        apply_conditional_variance_locked_blend(sp, z, z, m, 1, mode="invalid_mode")
    with pytest.raises(ValueError):
        apply_conditional_variance_locked_blend(sp, z, z, m, 1, w_base=-0.01)
    with pytest.raises(ValueError):
        apply_conditional_variance_locked_blend(sp, z, z, m, 1, w_pub=-0.1)
    with pytest.raises(ValueError):
        apply_conditional_variance_locked_blend(sp, z, z, m, 1, h1_frac=1.5)
    with pytest.raises(ValueError):
        apply_conditional_variance_locked_blend(sp, z, z, m, 1, mode="mol_top1_pubchem")

    # Verify conditional_blend.py is pure NumPy + stdlib (no torch, rdkit, or pipeline.results)
    src = Path(__file__).resolve().parents[1] / "subformula_ranker" / "conditional_blend.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    for forbidden in ("torch", "rdkit", "pipeline.results"):
        assert not any(mod == forbidden or mod.startswith(f"{forbidden}.") for mod in imported)
