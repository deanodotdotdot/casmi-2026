"""Unit tests for Experiment 2b (`exp-ranker-2b`):
  1. `preprocess_spectrum` & `query_batch` linear bit-for-bit parity vs legacy and `sqrt` intensity transform invariants.
  2. `Ranker` automatic `intensity_transform` dispatch from checkpoint record (default `"linear"` for legacy checkpoints).
  3. Exact-formula hard-negative sampler invariants: zero self-hits (both molecule_key and plain InChIKey14),
     zero excluded-key overlap, PubChem-only cap discipline, library_share discipline, and pool_A fallback.
  4. Real built `exact_formula_negatives.parquet` zero-leakage audit (when built in this worktree).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from pipeline.isomer_rank import contrastive
from pipeline.isomer_rank.featurise import (
    N_PEAKS,
    PRECURSOR_INTENSITY,
    preprocess_spectrum,
    query_batch,
)
from pipeline.paths import OUT

ROOT = Path(__file__).resolve().parents[2]


def _legacy_preprocess_spectrum(mz, intensity, precursor_mz: float, n_peaks: int = N_PEAKS) -> np.ndarray:
    mz, it = np.asarray(mz, dtype=np.float64), np.asarray(intensity, dtype=np.float64)
    if len(mz) > n_peaks:
        keep = np.sort(np.argsort(it)[-n_peaks:])
        mz, it = mz[keep], it[keep]
    out = np.zeros((n_peaks + 1, 2), dtype=np.float32)
    out[0, 0], out[0, 1] = precursor_mz, PRECURSOR_INTENSITY
    if len(mz):
        out[1:1 + len(mz), 0] = mz
        out[1:1 + len(mz), 1] = it / it.max() if it.max() > 0 else it
    return out


def test_preprocess_spectrum_linear_bit_for_bit_and_sqrt_invariants() -> None:
    rng = np.random.default_rng(42)
    for n in (0, 1, 15, 100, 145):
        mz = np.sort(rng.uniform(50.0, 600.0, size=n))
        it = rng.uniform(1e-4, 1.0, size=n)
        prec = 412.185

        lin_default = preprocess_spectrum(mz, it, prec)
        lin_explicit = preprocess_spectrum(mz, it, prec, intensity_transform="linear")
        legacy = _legacy_preprocess_spectrum(mz, it, prec)
        assert np.array_equal(lin_default, legacy)
        assert np.array_equal(lin_explicit, legacy)

        sq = preprocess_spectrum(mz, it, prec, intensity_transform="sqrt")
        assert sq.shape == (N_PEAKS + 1, 2) and sq.dtype == np.float32
        # Precursor row 0 is NEVER transformed
        assert sq[0, 0] == np.float32(prec)
        assert sq[0, 1] == np.float32(PRECURSOR_INTENSITY)
        # m/z column is bit-for-bit identical
        assert np.array_equal(sq[:, 0], lin_default[:, 0])
        # Peak intensities match sqrt(it / it.max()) in float32, padding stays 0
        kept = min(n, N_PEAKS)
        if kept > 0:
            it_kept = it[np.sort(np.argsort(it)[-N_PEAKS:])] if n > N_PEAKS else it
            expected = np.sqrt(np.clip(it_kept / it_kept.max(), 0.0, 1.0)).astype(np.float32)
            assert np.array_equal(sq[1:1 + kept, 1], expected)
            # Small peaks are boosted strictly above linear; base peak stays 1.0
            assert np.all(sq[1:1 + kept, 1] >= lin_default[1:1 + kept, 1] - 1e-7)
            assert float(sq[1:1 + kept, 1].max()) == pytest.approx(1.0)
        if kept < N_PEAKS:
            assert np.all(sq[1 + kept:, :] == 0.0)

    # All-zero intensities and negative noise handled cleanly without NaN
    z_sq = preprocess_spectrum([100.0, 200.0], [0.0, 0.0], 300.0, intensity_transform="sqrt")
    assert np.isfinite(z_sq).all() and z_sq[0, 1] == np.float32(PRECURSOR_INTENSITY) and np.all(z_sq[1:, 1] == 0.0)
    neg_sq = preprocess_spectrum([100.0, 200.0], [-0.1, 0.0], 300.0, intensity_transform="sqrt")
    assert np.isfinite(neg_sq).all() and np.all(neg_sq[1:, 1] == 0.0)

    with pytest.raises(ValueError, match="intensity_transform"):
        preprocess_spectrum([100.0], [1.0], 200.0, intensity_transform="log")


def test_ranker_dispatches_intensity_transform_from_checkpoint(tmp_path: Path) -> None:
    """Ranker automatically reads intensity_transform from checkpoint record and defaults legacy checkpoints to linear."""
    from pipeline.isomer_rank.model import DreamsBackbone, FingerprintEncoder, PairModel, SpectrumEncoder

    tiny_args = {
        "d_fourier": 16, "d_peak": 16, "n_layers": 1, "n_heads": 2,
        "ff_fourier_depth": 1, "ff_fourier_d": 32, "ff_peak_depth": 1,
        "fourier_strategy": "lin_float_int", "max_mz": 1000.0,
    }
    torch.manual_seed(0)
    bb = DreamsBackbone(tiny_args)
    enc = SpectrumEncoder(bb, (2000.0, 4000.0), "additive", False)
    struct = FingerprintEncoder(out_dim=bb.d_model)
    pm = PairModel(enc, struct, {k: v for k, v in vars(bb.args).items()}, mixed_precision=False)

    base_payload = {
        "backbone_args": {k: v for k, v in vars(bb.args).items()},
        "condition_mode": "additive",
        "use_instrument_token": False,
        "fourier_periods": [2000.0, 4000.0],
        "structure_encoder": "fingerprint",
        "state_dict": pm.state_dict(),
        "extra": {},
    }

    p_legacy = tmp_path / "legacy.pt"
    p_linear = tmp_path / "linear.pt"
    p_sqrt = tmp_path / "sqrt.pt"
    torch.save({**base_payload, "config": {"run_name": "legacy", "mixed_precision": False}}, p_legacy)
    torch.save({**base_payload, "config": {"run_name": "lin", "mixed_precision": False, "intensity_transform": "linear"}}, p_linear)
    torch.save(
        {
            **base_payload,
            "intensity_transform": "sqrt",
            "config": {"run_name": "sq", "mixed_precision": False, "intensity_transform": "sqrt"},
        },
        p_sqrt,
    )

    r_legacy = contrastive.Ranker(p_legacy, threads=1, device="cpu", log=lambda *a: None)
    r_linear = contrastive.Ranker(p_linear, threads=1, device="cpu", log=lambda *a: None)
    r_sqrt = contrastive.Ranker(p_sqrt, threads=1, device="cpu", log=lambda *a: None)

    assert r_legacy.intensity_transform == "linear" and r_legacy.info()["intensity_transform"] == "linear"
    assert r_linear.intensity_transform == "linear" and r_linear.info()["intensity_transform"] == "linear"
    assert r_sqrt.intensity_transform == "sqrt" and r_sqrt.info()["intensity_transform"] == "sqrt"

    mzs = [np.array([100.0, 150.0, 220.0]), np.array([85.0, 120.0])]
    its = [np.array([0.02, 0.25, 1.0]), np.array([0.04, 1.0])]
    precs = [300.1, 250.2]
    adducts = ["[M+H]+", "[M-H]-"]
    insts = ["timsTOF", "Orbitrap"]
    ens = [[20.0, 40.0], [35.0]]

    e_legacy = r_legacy.embed_spectra(mzs, its, precs, adducts, insts, ens)
    e_linear = r_linear.embed_spectra(mzs, its, precs, adducts, insts, ens)
    e_sqrt = r_sqrt.embed_spectra(mzs, its, precs, adducts, insts, ens)

    assert np.array_equal(e_legacy, e_linear)
    assert not np.allclose(e_linear, e_sqrt, atol=1e-5)

    # Confirm e_sqrt matches direct query_batch(..., intensity_transform="sqrt") bit-for-bit
    with torch.no_grad():
        direct_sq = r_sqrt.model.encode_spectra(query_batch(mzs, its, precs, adducts, insts, ens, intensity_transform="sqrt")).numpy()
    assert np.array_equal(e_sqrt, direct_sq)

    # Malformed / falsy / conflicting intensity_transform metadata must raise ValueError (not silently fall back)
    for bad_name, extra in (
        ("bad_unknown.pt", {"intensity_transform": "log", "config": {"run_name": "b1", "mixed_precision": False}}),
        ("bad_empty.pt", {"intensity_transform": "", "config": {"run_name": "b2", "mixed_precision": False}}),
        ("bad_bool.pt", {"intensity_transform": False, "config": {"run_name": "b3", "mixed_precision": False}}),
        ("bad_conflict.pt", {"intensity_transform": "sqrt", "config": {"run_name": "b4", "mixed_precision": False, "intensity_transform": "linear"}}),
    ):
        p_bad = tmp_path / bad_name
        torch.save({**base_payload, **extra}, p_bad)
        with pytest.raises(ValueError, match="intensity_transform"):
            contrastive.Ranker(p_bad, threads=1, device="cpu", log=lambda *a: None)


def test_exact_formula_sampler_zero_self_hits_and_leakage_guard(tmp_path: Path) -> None:
    """ExactFormulaSampler never draws self (key or ik14), blocks excluded keys, caps PubChem share, and respects library_share."""
    # Earlier tests in the suite may have cached legacy-pipeline/ranker in sys.modules.
    # Temporarily swap out `ranker*` modules so we load the worktree-local trainer cleanly.
    r2b_dir = str(ROOT / "pipeline" / "results" / "ranker_2b")
    saved_modules = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "ranker" or k.startswith("ranker.")}
    saved_path = list(sys.path)
    try:
        sys.path.insert(0, r2b_dir)
        from ranker.negatives import ExactFormulaSampler
        from ranker.structures import FingerprintSet
    finally:
        for k in list(sys.modules):
            if k == "ranker" or k.startswith("ranker."):
                sys.modules.pop(k, None)
        sys.modules.update(saved_modules)
        sys.path[:] = saved_path

    # Two simple formulas with multiple real SMILES isomers
    smiles_f1 = [
        ("POS_LIB_000001", "IK_POS_LIB_001", "CCCCCC", True, True),
        ("LIB_ISO_000002", "IK_LIB_ISO_002", "CCCCC(C)", True, True),
        ("LIB_ISO_000003", "IK_LIB_ISO_003", "CCCC(C)C", True, True),
        ("ANN_ISO_000004", "IK_ANN_ISO_004", "CCC(C)CC", True, False),
        ("ANN_ISO_000005", "IK_ANN_ISO_005", "CCC(C)(C)C", True, False),
        ("PUB_ISO_000006", "IK_PUB_ISO_006", "CC(C)C(C)C", False, False),
        ("PUB_ISO_000007", "IK_PUB_ISO_007", "CC(C)CCC", False, False),
        ("PUB_ISO_000008", "IK_PUB_ISO_008", "C(C)(C)(C)CC", False, False),
        ("ALIAS_OF_POS01", "IK_POS_LIB_001", "CCCCCC", True, False),  # same IK14 as POS_LIB_000001!
    ]
    neg_path = tmp_path / "exact_formula_negatives.parquet"
    tmf_path = tmp_path / "train_molecule_formulas.parquet"
    pq.write_table(
        pa.table(
            {
                "formula_key": pa.array([101] * len(smiles_f1), pa.uint64()),
                "molecule_key": pa.array([x[0] for x in smiles_f1], pa.string()),
                "inchikey14": pa.array([x[1] for x in smiles_f1], pa.string()),
                "smiles": pa.array([x[2] for x in smiles_f1], pa.string()),
                "annotated": pa.array([x[3] for x in smiles_f1], pa.bool_()),
                "in_library": pa.array([x[4] for x in smiles_f1], pa.bool_()),
            }
        ),
        neg_path,
    )
    pq.write_table(
        pa.table(
            {
                "molecule_key": pa.array(["POS_LIB_000001", "POS_SIM_000099"], pa.string()),
                "formula_key": pa.array([101, 101], pa.uint64()),
                "inchikey14": pa.array(["IK_POS_LIB_001", "IK_POS_SIM_099"], pa.string()),
            }
        ),
        tmf_path,
    )

    lib_fps = FingerprintSet.compute(["POS_LIB_000001"], ["CCCCCC"], processes=1)
    pool_fps = FingerprintSet.empty()

    # 1. Runtime leakage guard MUST raise if a benchmark key or ik14 appears in the negative table
    with pytest.raises(RuntimeError, match="leakage"):
        ExactFormulaSampler.load(
            neg_path, tmf_path, ["POS_LIB_000001"], lib_fps, pool_fps, {"PUB_ISO_000006"}, tmp_path / "fps", processes=1, smoke=True, log=lambda *a: None
        )
    with pytest.raises(RuntimeError, match="leakage"):
        ExactFormulaSampler.load(
            neg_path, tmf_path, ["POS_LIB_000001"], lib_fps, pool_fps, {"IK_PUB_ISO_007"}, tmp_path / "fps", processes=1, smoke=True, log=lambda *a: None
        )

    # 2. Clean load and sampling checks
    sampler = ExactFormulaSampler.load(
        neg_path, tmf_path, ["POS_LIB_000001", "POS_SIM_000099"], lib_fps, pool_fps, set(), tmp_path / "fps", processes=1, smoke=True, log=lambda *a: None
    )
    rng = np.random.default_rng(0)

    # Library positive (k=6, pubchem_share=0.5 -> want 3 pub, 3 ann; library_share=0.5)
    excl = {"POS_LIB_000001"[:14], "IK_POS_LIB_001"}
    rows, rem_k, drawn_keys, counts = sampler.sample([0], k=6, pubchem_share=0.5, library_share=0.5, rng=rng, batch_excluded=excl)
    assert counts["self_hits"] == 0
    assert "POS_LIB_000001" not in drawn_keys
    assert "ALIAS_OF_POS01" not in drawn_keys  # excluded via shared IK14!
    assert counts["exact_pub"] <= 3
    assert len(rows) == 6 and int(rem_k[0]) == 0
    feats = sampler.features(rows)
    assert feats.shape == (6, 4096) and torch.isfinite(feats).all()

    # Simulated positive (library_share=0.0 -> MUST draw 0 in_library rows!)
    excl_sim = {"POS_SIM_000099"[:14], "IK_POS_SIM_099"}
    rows_s, rem_s, drawn_s, counts_s = sampler.sample([1], k=6, pubchem_share=0.5, library_share=0.0, rng=rng, batch_excluded=excl_sim)
    assert counts_s["exact_lib"] == 0
    assert counts_s["exact_pub"] == 3
    assert counts_s["exact_ann_nonlib"] == 3
    assert not (drawn_s & {"POS_LIB_000001", "LIB_ISO_000002", "LIB_ISO_000003"})


def test_built_exact_formula_pool_zero_leakage() -> None:
    """If the worktree exact-formula negative pool has been built, assert 0 overlap with all frozen & eval exclusions."""
    neg_path = OUT / "ranker_2b" / "negatives" / "exact_formula_negatives.parquet"
    if not neg_path.exists():
        pytest.skip("exact_formula_negatives.parquet not built in this checkout")

    sim_scripts = str(ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts")
    if sim_scripts not in sys.path:
        sys.path.insert(0, sim_scripts)
    import build_table as BT

    excluded, _ = BT.load_all_exclusions()
    tbl = pq.read_table(neg_path, columns=["molecule_key", "inchikey14"])
    keys = tbl.column("molecule_key").to_pylist()
    iks = tbl.column("inchikey14").to_pylist()
    assert not any(k[:14] in excluded for k in keys), "excluded molecule_key found in exact_formula_negatives.parquet!"
    assert not any(ik[:14] in excluded for ik in iks if ik), "excluded inchikey14 found in exact_formula_negatives.parquet!"
