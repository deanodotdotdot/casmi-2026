"""Unit tests for timsTOF GLACIER ranking-stage integration and downstream simulation utilities."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pipeline.formula_rank.stage import sha256
from pipeline.glacier import CHECKPOINT as RELEASE_CKPT
from pipeline.glacier.timstof import TrainableGLACIER, is_timstof_checkpoint
from pipeline.isomer_rank import simulated, stage


def _write_fake_store(store_dir: Path, smiles: list[str], ckpt_sha: str, instrument: str, mz_val: float) -> None:
    store_dir.mkdir(parents=True, exist_ok=True)
    t = pa.table(
        {
            "molecule_key": pa.array([f"KEY{i}" for i in range(len(smiles))], pa.string()),
            "smiles": pa.array(smiles, pa.string()),
            "glacier_smiles": pa.array(smiles, pa.string()),
            "adduct": pa.array(["[M+H]+"] * len(smiles), pa.string()),
            "energy": pa.array([35.0] * len(smiles), pa.float64()),
            "instrument": pa.array([instrument] * len(smiles), pa.string()),
            "mz": pa.array([np.array([mz_val], dtype=np.float32) for _ in smiles], pa.list_(pa.float32())),
            "intensity": pa.array([np.array([1.0], dtype=np.float32) for _ in smiles], pa.list_(pa.float32())),
            "peaks_merged": pa.array([1] * len(smiles), pa.int32()),
            "error": pa.array([""] * len(smiles), pa.string()),
        }
    ).replace_schema_metadata(
        {
            "glacier_sha256": ckpt_sha,
            "adduct": "[M+H]+",
            "energy": "35.0",
            "instrument": instrument,
            "written": "2026-11-23 00:00:00",
        }
    )
    pq.write_table(t, store_dir / "part-00000.parquet", compression="zstd")
    (store_dir / "record.json").write_text(
        json.dumps(
            {
                "contract": "simulations/v1",
                "checkpoint_sha256": ckpt_sha,
                "adduct": "[M+H]+",
                "energy_ev": 35.0,
                "instrument": instrument,
            }
        )
    )


def test_store_lookup_isolates_instrument_and_sha256(tmp_path: Path) -> None:
    """store_lookup must never cross-read a store of another instrument or checkpoint SHA-256."""
    sha_a = "a" * 64
    sha_b = "b" * 64
    s_tims = tmp_path / "timsTOF"
    s_orb = tmp_path / "Orbitrap"
    s_qtof = tmp_path / "QTOF"
    _write_fake_store(s_tims, ["CCO"], sha_a, "timsTOF", 101.0)
    _write_fake_store(s_orb, ["CCO"], sha_a, "Orbitrap", 202.0)
    _write_fake_store(s_qtof, ["CCO"], sha_b, "QTOF", 303.0)

    got_tims = simulated.store_lookup([s_orb, s_qtof, s_tims], {"CCO"}, glacier_sha256=sha_a, instrument="timsTOF")
    assert len(got_tims) == 1 and float(got_tims["CCO"][0][0]) == pytest.approx(101.0)

    got_orb = simulated.store_lookup([s_tims, s_qtof, s_orb], {"CCO"}, glacier_sha256=sha_a, instrument="Orbitrap")
    assert len(got_orb) == 1 and float(got_orb["CCO"][0][0]) == pytest.approx(202.0)

    # Wrong SHA-256 must return empty even if instrument matches
    got_miss = simulated.store_lookup([s_tims], {"CCO"}, glacier_sha256=sha_b, instrument="timsTOF")
    assert got_miss == {}

    # Default instrument (QTOF) must not read timsTOF or Orbitrap stores
    got_qtof = simulated.store_lookup([s_tims, s_orb, s_qtof], {"CCO"}, glacier_sha256=sha_b)
    assert len(got_qtof) == 1 and float(got_qtof["CCO"][0][0]) == pytest.approx(303.0)


def test_append_to_store_preserves_custom_instrument(tmp_path: Path) -> None:
    sha_a = "c" * 64
    rows = [("CCO", "CCO", np.array([111.0]), np.array([0.8]), 1, "")]
    part = simulated.append_to_store(
        tmp_path, rows, keys={"CCO": "K1"}, glacier_sha256=sha_a, adduct="[M+H]+", energy=35.0, instrument="timsTOF"
    )
    assert part is not None and part.exists()
    # Must match timsTOF and skip QTOF
    hit = simulated.store_lookup([tmp_path], {"CCO"}, glacier_sha256=sha_a, instrument="timsTOF")
    miss = simulated.store_lookup([tmp_path], {"CCO"}, glacier_sha256=sha_a, instrument="QTOF")
    assert "CCO" in hit and "CCO" not in miss


@pytest.mark.skipif(not RELEASE_CKPT.exists(), reason="release glacier_msg.ckpt not installed")
def test_is_timstof_checkpoint_distinguishes_release_and_trainable(tmp_path: Path) -> None:
    assert not is_timstof_checkpoint(RELEASE_CKPT)
    net = TrainableGLACIER.from_release(RELEASE_CKPT, losses=("H2O", "2H2O"), own_encoder=False)
    dst = tmp_path / "trainable.pt"
    net.save(dst)
    assert is_timstof_checkpoint(dst)

    # Even Arm-1 style (no extra losses, no own_encoder, only inten_instruments) must be detected!
    net_arm1 = TrainableGLACIER.from_release(RELEASE_CKPT, losses=(), own_encoder=False)
    dst1 = tmp_path / "trainable_arm1.pt"
    net_arm1.save(dst1)
    assert is_timstof_checkpoint(dst1)

    # Simulate one molecule through simulated.simulate_missing on CPU
    made, counts = simulated.simulate_missing(
        ["CC(=O)Oc1ccccc1C(=O)O"], dst, expected_sha256=sha256(dst), processes=1, threads=2,
        log=lambda *a: None, instrument="timsTOF",
    )
    assert counts["simulated_here"] == 1 and counts["raised"] == 0
    mz, it = made["CC(=O)Oc1ccccc1C(=O)O"]
    assert len(mz) > 0 and len(mz) == len(it)


def test_stage_custom_override_guards(tmp_path: Path) -> None:
    """Dev overrides in stage.run must reject invalid combinations cleanly before doing work."""
    cand_dir = tmp_path / "cand"
    cand_dir.mkdir()
    spec_path = tmp_path / "spec.parquet"
    pq.write_table(
        pa.table(
            {
                "molecule_id": pa.array(["m1"], pa.string()),
                "adduct": pa.array(["[M+H]+"], pa.string()),
                "precursor_mz": pa.array([181.05], pa.float64()),
                "ms2_mzs": pa.array([[100.0]], pa.list_(pa.float64())),
                "ms2_normalized_intensities": pa.array([[1.0]], pa.list_(pa.float64())),
            }
        ),
        spec_path,
    )
    pq.write_table(pa.table({"molecule_id": pa.array(["m1"], pa.string()), "status": pa.array(["ok"], pa.string())}), cand_dir / "molecules.parquet")
    (cand_dir / "record.json").write_text(json.dumps({"contract": "candidates/v1", "input": {}, "config": {}}))

    with pytest.raises(ValueError, match="custom GLACIER override requires"):
        stage.run(cand_dir, spec_path, tmp_path / "out1", reference=None, weights="formula-only", allow_custom_glacier=True)
    with pytest.raises(ValueError, match="allow_custom_glacier requires"):
        stage.run(cand_dir, spec_path, tmp_path / "out2", reference=None, weights="ranker-glacier", allow_custom_glacier=True)
    with pytest.raises(ValueError, match="allow_custom_ranker requires"):
        stage.run(cand_dir, spec_path, tmp_path / "out3", reference=None, weights="formula-only", allow_custom_ranker=True)
