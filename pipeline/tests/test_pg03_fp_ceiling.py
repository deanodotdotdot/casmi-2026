"""Unit tests for PG-03 (Frozen-Backbone Fingerprint Ceiling & Bit-Collision Probe)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pipeline.results.pregate_pg03_fp_ceiling import fp_features as FF
from pipeline.results.pregate_pg03_fp_ceiling.extract_embeddings import (
    assign_scaffold_disjoint_folds,
)
from pipeline.results.pregate_pg03_fp_ceiling.train_and_eval_probes import (
    binary_tanimoto,
    compute_ece,
    fit_temperature_platt,
    run_ridge_oof,
    soft_tanimoto,
)

pytestmark = pytest.mark.slow

PG03_DIR = Path(__file__).resolve().parents[1] / "results" / "pregate_pg03_fp_ceiling"


def test_fp_features_shapes_and_prefix_parity() -> None:
    smiles = [
        "CC(=O)Oc1ccccc1C(=O)O",  # aspirin
        "COc1ccc2cc(C(C)C(=O)O)ccc2c1",  # naproxen
        "O=C1CC(c2ccc(O)cc2)Oc2cc(O)cc(O)c21",  # naringenin
    ]
    for smi in smiles:
        mol = FF.mol_from_smiles_stereo_free(smi)
        assert mol is not None
        fp4262 = FF.compute_standard_4262(mol)
        fp6144 = FF.compute_augmented_6144(mol)
        assert fp4262.shape == (4262,)
        assert fp6144.shape == (6144,)
        assert fp4262.dtype == np.uint8 and fp6144.dtype == np.uint8
        assert set(np.unique(fp6144)).issubset({0, 1})
        assert np.array_equal(fp4262, fp6144[:4262])


def test_fp_features_stereo_invariance() -> None:
    pairs = [
        ("C[C@H](O)C(=O)O", "C[C@@H](O)C(=O)O"),
        ("C/C=C/C(=O)O", "C/C=C\\C(=O)O"),
        ("O=C1C[C@H](c2ccc(O)cc2)Oc2cc(O)cc(O)c21", "O=C1C[C@@H](c2ccc(O)cc2)Oc2cc(O)cc(O)c21"),
    ]
    for s1, s2 in pairs:
        m1 = FF.mol_from_smiles_stereo_free(s1)
        m2 = FF.mol_from_smiles_stereo_free(s2)
        assert m1 is not None and m2 is not None
        assert FF.canonical_stereo_free_smiles(s1) == FF.canonical_stereo_free_smiles(s2)
        assert np.array_equal(FF.compute_augmented_6144(m1), FF.compute_augmented_6144(m2))


def test_unpack_pack_4262_roundtrip() -> None:
    rng = np.random.default_rng(42)
    m_bits = rng.integers(0, 2, size=(5, 4096), dtype=np.uint8)
    mc_bits = rng.integers(0, 2, size=(5, 166), dtype=np.uint8)
    m_pack = np.packbits(m_bits, axis=1, bitorder="big")
    mc_pack = np.packbits(mc_bits, axis=1, bitorder="big")
    assert m_pack.shape == (5, 512)
    assert mc_pack.shape == (5, 21)
    unpacked = FF.unpack_pack_4262(m_pack, mc_pack)
    assert unpacked.shape == (5, 4262)
    assert np.array_equal(unpacked[:, :4096], m_bits)
    assert np.array_equal(unpacked[:, 4096:], mc_bits)


def test_assign_scaffold_disjoint_folds_zero_leak() -> None:
    ik14s = [f"IK{i:012d}" for i in range(50)]
    # 10 shared scaffolds (4 mols each) + 10 acyclic mols
    scaffolds = [f"SCAF_{i // 4}" for i in range(40)] + [""] * 10
    folds = assign_scaffold_disjoint_folds(ik14s, scaffolds, n_folds=5, seed=123)
    assert folds.shape == (50,)
    assert set(folds.tolist()) == {0, 1, 2, 3, 4}
    for f in range(5):
        in_sc = {sc for sc, fl in zip(scaffolds, folds) if fl == f and sc}
        out_sc = {sc for sc, fl in zip(scaffolds, folds) if fl != f and sc}
        assert len(in_sc & out_sc) == 0


def test_tanimoto_ece_and_ridge_oof() -> None:
    rng = np.random.default_rng(7)
    Y = rng.integers(0, 2, size=(60, 32)).astype(np.float32)
    assert np.allclose(soft_tanimoto(Y, Y), 1.0)
    assert np.allclose(binary_tanimoto(Y, Y, 0.5), 1.0)
    assert compute_ece(Y, Y, n_bins=10) == pytest.approx(0.0, abs=1e-6)

    # Synthetic linear signal + noise
    X = rng.normal(size=(60, 16)).astype(np.float32)
    W_true = rng.normal(scale=0.8, size=(16, 32)).astype(np.float32)
    Y_syn = (X @ W_true > 0).astype(np.float32)
    folds = np.arange(60, dtype=np.int32) % 5
    X_dev = rng.normal(size=(10, 16)).astype(np.float32)

    oof_p, dev_p, info = run_ridge_oof(X, Y_syn, folds, X_dev, lambdas=(1.0, 10.0))
    assert oof_p.shape == (60, 32) and dev_p.shape == (10, 32)
    assert np.isfinite(oof_p).all() and np.isfinite(dev_p).all()
    assert (oof_p > 0.0).all() and (oof_p < 1.0).all()
    assert soft_tanimoto(oof_p, Y_syn).mean() > 0.55
    assert "platt_a" in info and "best_lambda" in info

    # Platt calibration improves over-confident logits
    logits = (Y_syn * 2.0 - 1.0) * 6.0
    a, b = fit_temperature_platt(logits, Y_syn)
    assert 0.05 <= a <= 20.0 and -5.0 <= b <= 5.0


def test_pg03_scripts_zero_casmi_references() -> None:
    for fname in ("extract_embeddings.py", "train_and_eval_probes.py", "bit_collision_audit.py", "fp_features.py"):
        src = (PG03_DIR / fname).read_text().lower()
        assert "casmi2017" not in src
        assert "casmi2022" not in src
        assert "--casmi-locked" not in src
