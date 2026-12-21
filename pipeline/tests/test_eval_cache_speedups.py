"""Comprehensive CPU-only unit & parity tests for the local evaluation caching & speedup optimizations:

1. Optimization 1 — Auto-discovery of verified read-only `GLACIER v2` (pos/neg) and `ICEBERG 2.1`
   simulation stores under `INPUTS`, explicit `[]` opt-out, strict SHA-256 mismatch & missing-SHA-256
   rejection, `KAGGLE_KERNEL_RUN_TYPE` / `PIPELINE_LOCAL_SIMULATIONS=off` no-op, and zero writes to `INPUTS`.
2. Optimization 2A — SHA-256-keyed disk score cache for `FLARE v1+v2` (`pipeline/flare/cache.py`):
   cold -> warm hit exact parity (`0.0` diff, zero checkpoint loads / zero featurization), partial-hit
   exact parity (`<= 1e-6`), cache invalidation on EVERY key dimension (`checkpoint_sha256`,
   `spectra_sha256`, `flare_mode`, `adduct_weights`, `instrument`, `pooling`), `KAGGLE_KERNEL_RUN_TYPE`
   auto-disable, read-only `INPUTS` + append-only `OUT` separation, `pipeline/config.py` single-source
   option wiring, and end-to-end `stage.run` parity.
3. Optimization 2B — Single-pass multi-library-mode (`stage.run(..., extra_hides=...)`):
   bit-for-bit (`0.0` diff) equality of `ranked.parquet` and `molecules.parquet` against separate
   `stage.run` calls across `noref` / `twins` / `nolib` / `full` (including `e180` high-gating,
   library promotion, continuous mode, `analogue` term invariance, directory locking, and validation).
4. Optimization 3 — `changed_seed_molecules(dir_a, dir_b, top_k=5)`:
   exact detection of unchanged vs reordered vs substituted Top-`K` seeds, SMILES changes,
   rank `> K` invariance, and 0-candidate fallback molecules.
"""
from __future__ import annotations

import fcntl
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from pipeline import config as CFG
from pipeline import paths
from pipeline.flare import cache as FLC
from pipeline.flare import scorer as FLS
from pipeline.flare.model import FlareMaxSimModel
from pipeline.formula_rank.stage import sha256
from pipeline.formula_to_isomer import structures as ST
from pipeline.iceberg import _model as IM
from pipeline.iceberg import scorer as ICS
from pipeline.isomer_rank import analogue as ANA
from pipeline.isomer_rank import combiner as CB
from pipeline.isomer_rank import fusion
from pipeline.isomer_rank import reference as REF
from pipeline.isomer_rank import score as SC
from pipeline.isomer_rank import scorers as SR
from pipeline.isomer_rank import simulated as SIM
from pipeline.isomer_rank import stage as IR

QUIET = {"log": lambda *a, **k: None}


# --------------------------------------------------------------------------------------------- helpers


def _tiny_flare_checkpoint(tmp_path: Path, name: str, seed: int = 0, *, mol_conditioned: bool = False) -> Path:
    torch.manual_seed(seed)
    model = FlareMaxSimModel.build(
        d_int=32,
        dreams_args={"d_fourier": 48, "d_peak": 16, "n_layers": 2, "n_heads": 4, "ff_fourier_depth": 2, "ff_fourier_d": 32},
        graphormer_args={
            "num_atom_features": 89,
            "num_degree": 8,
            "num_edge_features": 30,
            "num_spatial": 1025,
            "num_edge_dis": 10,
            "edge_type": "multi_hop",
            "multi_hop_max_dist": 10,
            "num_encoder_layers": 2,
            "embedding_dim": 32,
            "ffn_embedding_dim": 64,
            "num_attention_heads": 4,
            "dropout": 0.0,
            "attention_dropout": 0.0,
            "activation_dropout": 0.0,
        },
        mixed_precision=False,
        chunk_m=4,
        condition_molecule=mol_conditioned,
        mol_cond_dim=32,
    ).eval()
    ckpt = tmp_path / name
    model.save(ckpt, extra={"stage": "unit_test", "intensity_transform": "linear"})
    return ckpt


def _tiny_iceberg_checkpoint(tmp_path: Path, name: str = "tiny_iceberg.pt", seed: int = 0) -> Path:
    torch.manual_seed(seed)
    gen = IM.IcebergGen(
        hidden_size=32, layers=2, dropout=0.0, pe_embed_k=14, max_broken=6,
        embed_adduct=True, embed_collision=True, embed_instrument=True,
        embed_elem_group=True, encode_forms=True, add_hs=True, timstof_conditioning=True,
    )
    inten = IM.IcebergInten(
        hidden_size=32, gnn_layers=2, mlp_layers=1, frag_set_layers=1, dropout=0.0,
        pe_embed_k=0, embed_adduct=True, embed_collision=True, embed_instrument=True,
        embed_elem_group=True, encode_forms=True, add_hs=True,
        include_unshifted_mz=True, timstof_conditioning=True, allow_root_adduct_loss=True,
    )
    ckpt = tmp_path / name
    IM.IcebergJoint(gen, inten).eval().save(ckpt, extra={"stage": "unit_test"})
    return ckpt


def _write_glacier_shard(
    directory: Path,
    smiles_to_peaks: dict[str, tuple[list[float], list[float]]],
    *,
    glacier_sha256: str | None,
    adduct: str,
    energy: float,
    instrument: str,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    smis = list(smiles_to_peaks)
    t = pa.table({
        "molecule_key": pa.array([ST.competition_key(s) for s in smis], pa.string()),
        "smiles": pa.array(smis, pa.string()),
        "glacier_smiles": pa.array(smis, pa.string()),
        "adduct": pa.array([adduct] * len(smis), pa.string()),
        "energy": pa.array([float(energy)] * len(smis), pa.float64()),
        "instrument": pa.array([instrument] * len(smis), pa.string()),
        "mz": pa.array([np.array(smiles_to_peaks[s][0], np.float64) for s in smis], pa.list_(pa.float64())),
        "intensity": pa.array([np.array(smiles_to_peaks[s][1], np.float64) for s in smis], pa.list_(pa.float64())),
        "peaks_merged": pa.array([len(smiles_to_peaks[s][0]) for s in smis], pa.int32()),
        "error": pa.array([""] * len(smis), pa.string()),
    })
    if glacier_sha256 is not None:
        t = t.replace_schema_metadata({
            "glacier_sha256": glacier_sha256,
            "adduct": adduct,
            "energy": str(float(energy)),
            "instrument": instrument,
        })
    p = directory / "part-c000001.parquet"
    pq.write_table(t, p, compression="zstd")
    return p


def _write_iceberg_shard(
    directory: Path,
    smiles_to_peaks: dict[str, tuple[list[float], list[float]]],
    *,
    iceberg_sha256: str | None,
    adduct: str = "[M+Na]+",
    energy: float = 35.0,
    instrument: str = "timsTOF",
    max_nodes: int = 100,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    smis = list(smiles_to_peaks)
    t = pa.table({
        "smiles": pa.array(smis, pa.string()),
        "iceberg_smiles": pa.array(smis, pa.string()),
        "adduct": pa.array([adduct] * len(smis), pa.string()),
        "energy": pa.array([float(energy)] * len(smis), pa.float64()),
        "instrument": pa.array([instrument] * len(smis), pa.string()),
        "mz": pa.array([np.array(smiles_to_peaks[s][0], np.float64) for s in smis], pa.list_(pa.float64())),
        "intensity": pa.array([np.array(smiles_to_peaks[s][1], np.float64) for s in smis], pa.list_(pa.float64())),
        "peaks_merged": pa.array([len(smiles_to_peaks[s][0]) for s in smis], pa.int32()),
        "error": pa.array([""] * len(smis), pa.string()),
    })
    if iceberg_sha256 is not None:
        t = t.replace_schema_metadata({
            "iceberg_sha256": iceberg_sha256,
            "adduct": adduct,
            "energy": str(float(energy)),
            "instrument": instrument,
            "max_nodes": str(int(max_nodes)),
            "share_dag": "0",
        })
    p = directory / "part-i000001.parquet"
    pq.write_table(t, p, compression="zstd")
    return p


def _make_routed_eval_fixture(tmp_path: Path):
    """Build tiny synthetic candidates + spectra with positive [M+H]+, negative [M-H]-, and [M+Na]+ molecules."""
    cand_dir = tmp_path / "cand"
    cand_dir.mkdir()
    smis = ["CC(=O)Oc1ccccc1C(=O)O", "O=C(O)c1ccccc1O"]
    keys = [ST.competition_key(s) for s in smis]
    spec_path = tmp_path / "spectra.parquet"
    pd.DataFrame([
        {
            "molecule_id": "m_na", "spectrum_id": "s_na", "adduct": "[M+Na]+", "precursor_mz": 203.03,
            "collision_energy_ev": [35.0], "instrument_type": "timsTOF",
            "ms2_mzs": [121.03, 163.04], "ms2_normalized_intensities": [1.0, 0.6],
        },
        {
            "molecule_id": "m_neg", "spectrum_id": "s_neg", "adduct": "[M-H]-", "precursor_mz": 179.03,
            "collision_energy_ev": [35.0], "instrument_type": "timsTOF",
            "ms2_mzs": [93.03, 137.02], "ms2_normalized_intensities": [0.7, 1.0],
        },
        {
            "molecule_id": "m_pos", "spectrum_id": "s_pos", "adduct": "[M+H]+", "precursor_mz": 181.05,
            "collision_energy_ev": [40.0], "instrument_type": "timsTOF",
            "ms2_mzs": [121.03, 138.03], "ms2_normalized_intensities": [1.0, 0.5],
        },
    ]).to_parquet(spec_path, index=False)

    cand_rows = []
    for mid in ("m_na", "m_neg", "m_pos"):
        for i, (k, s) in enumerate(zip(keys, smis)):
            row = {
                "molecule_id": mid, "formula_key": np.uint64(1), "formula_rank": np.int32(i + 1),
                "formula_llr": 0.0, "key": k, "smiles": s, "pmid_count": np.int32(5 - i),
                "patent_count": np.int32(1), "n_taxa": np.int32(1),
                **{f: (f == "in_coconut") for f in SC.ANNOTATION_FLAGS},
            }
            cand_rows.append(row)
    pd.DataFrame(cand_rows).to_parquet(cand_dir / "candidates.parquet", index=False)
    pd.DataFrame([{"molecule_id": m, "status": "ok"} for m in ("m_na", "m_neg", "m_pos")]).to_parquet(
        cand_dir / "molecules.parquet", index=False
    )
    (cand_dir / "record.json").write_text(json.dumps({
        "contract": "candidates/v1",
        "config": {"top": 100},
        "input": {"spectra": str(spec_path), "spectra_sha256": sha256(spec_path)},
    }))
    return cand_dir, spec_path, smis, keys


def _assert_parquet_bit_exact(dir_a: Path, dir_b: Path) -> None:
    """Assert bit-for-bit identical `ranked.parquet` and `molecules.parquet` (0.0 numerical diff, exact NaNs/schema)."""
    for fname in ("ranked.parquet", "molecules.parquet"):
        ta = pq.read_table(dir_a / fname)
        tb = pq.read_table(dir_b / fname)
        assert ta.schema == tb.schema, f"{fname}: schema mismatch"
        assert ta.num_rows == tb.num_rows, f"{fname}: row count mismatch ({ta.num_rows} vs {tb.num_rows})"
        dfa = ta.to_pandas()
        dfb = tb.to_pandas()
        pd.testing.assert_frame_equal(dfa, dfb, check_exact=True, check_dtype=True)


# --------------------------------------------------------------------------------------------- OPT 1: Shared Store Auto-Discovery & SHA-256 Guards


def test_opt1_paths_registration_and_status() -> None:
    """paths.py exposes and reports the optional shared GLACIER v2, ICEBERG, and FLARE cache stores under INPUTS."""
    assert paths.GLACIER_V2_POS_STORE.is_relative_to(paths.INPUTS)
    assert paths.GLACIER_V2_NEG_STORE.is_relative_to(paths.INPUTS)
    assert paths.ICEBERG_TIMSTOF_STORE.is_relative_to(paths.INPUTS)
    assert paths.FLARE_SCORE_CACHE_SHARED.is_relative_to(paths.INPUTS)
    status_text = "\n".join(paths.status())
    for label in ("GLACIER v2 pos store", "GLACIER v2 neg store", "ICEBERG timsTOF store", "FLARE score cache"):
        assert label in paths.INPUT_FILES
        assert label in status_text


def test_opt1_glacier_v2_autodiscovery_optout_sha_guard_and_readonly_inputs(tmp_path: Path, monkeypatch) -> None:
    """glacier_routed auto-discovers INPUTS pos/neg stores, respects explicit [], rejects wrong/missing SHA-256, never writes INPUTS."""
    cand_dir, spec_path, smis, keys = _make_routed_eval_fixture(tmp_path)
    fake_inputs = tmp_path / "fake_inputs"
    fake_out = tmp_path / "fake_out"
    pos_store = fake_inputs / "glacier_v2" / "simulations_pos"
    neg_store = fake_inputs / "glacier_v2" / "simulations_neg"
    pos_ckpt = tmp_path / "s3_arm3_v2.pt"
    neg_ckpt = tmp_path / "s3_neg_v2.pt"
    wrong_ckpt = tmp_path / "other_ckpt.pt"
    pos_ckpt.write_bytes(b"glacier-pos-v2-bytes")
    neg_ckpt.write_bytes(b"glacier-neg-v2-bytes")
    wrong_ckpt.write_bytes(b"wrong-checkpoint-bytes")
    pos_sha = sha256(pos_ckpt)
    neg_sha = sha256(neg_ckpt)

    _write_glacier_shard(
        pos_store / "timsTOF" / "e40",
        {smis[0]: ([121.03, 138.03], [1.0, 0.5]), smis[1]: ([55.0], [1.0])},
        glacier_sha256=pos_sha, adduct="[M+H]+", energy=40.0, instrument="timsTOF",
    )
    _write_glacier_shard(
        neg_store / "MH_neg" / "timsTOF" / "e35",
        {smis[0]: ([55.0], [1.0]), smis[1]: ([93.03, 137.02], [0.7, 1.0])},
        glacier_sha256=neg_sha, adduct="[M-H]-", energy=35.0, instrument="timsTOF",
    )
    # Also plant an UNMETADATA'd shard in a sibling store to test strict missing-SHA rejection
    no_sha_store = tmp_path / "no_sha_pos"
    _write_glacier_shard(
        no_sha_store / "timsTOF" / "e40",
        {smis[0]: ([121.03, 138.03], [1.0, 0.5]), smis[1]: ([55.0], [1.0])},
        glacier_sha256=None, adduct="[M+H]+", energy=40.0, instrument="timsTOF",
    )

    monkeypatch.setattr(SIM, "INPUTS", fake_inputs)
    monkeypatch.setattr(SIM, "OUT", fake_out)
    monkeypatch.setattr(SIM, "POS_STORES", (pos_store,))
    monkeypatch.setattr(SIM, "NEG_STORES", (neg_store,))
    monkeypatch.delenv(SIM.ENV_LOCAL, raising=False)
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)

    # 1. Auto-discovery active locally when env flags unset; disabled on Kaggle or PIPELINE_LOCAL_SIMULATIONS=off
    assert SIM.default_pos_stores() == [pos_store]
    assert SIM.default_neg_stores() == [neg_store]
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    assert SIM.default_pos_stores() == [] and SIM.default_neg_stores() == []
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE")
    monkeypatch.setenv(SIM.ENV_LOCAL, "off")
    assert SIM.default_pos_stores() == [] and SIM.default_neg_stores() == []
    monkeypatch.delenv(SIM.ENV_LOCAL)

    # 2. usable_cache strictly refuses writing inside shared read-only INPUTS when INPUTS != OUT
    assert SIM.usable_cache(fake_inputs / "glacier_v2" / "new_cache", **QUIET) is None
    assert not (fake_inputs / "glacier_v2" / "new_cache").exists()

    # 3. End-to-end glacier_routed with pos_simulations=None & neg_simulations=None hits 100% auto-discovered stores!
    sim_calls: list[tuple[str, str]] = []

    def spy_sim(missing, ckpt, expected_sha, **kw):
        sim_calls.append((Path(ckpt).name, kw["adduct"]))
        return {s: (np.array([77.0]), np.array([1.0])) for s in missing}, {"simulated_here": len(missing)}

    monkeypatch.setattr(SIM, "simulate_missing", spy_sim)
    monkeypatch.setattr(SIM, "simulate_missing_multi", lambda *a, **k: (_ for _ in ()).throw(AssertionError("unexpected multi")))
    monkeypatch.setattr(SR, "ranker_cosine", lambda *a, **k: (
        np.zeros(6, np.float64), np.zeros(3, bool), {"model": "stub", "ranker_sha256": "0" * 64, "seconds": 0.0},
    ))

    rec_auto = IR.run(
        cand_dir, spec_path, tmp_path / "out_auto", reference=None, weights="ranker-glacier",
        simulations=[], simulation_cache=False, processes=1,
        glacier_pos_checkpoint=pos_ckpt, glacier_pos_instrument="timsTOF",
        glacier_neg_checkpoint=neg_ckpt, glacier_neg_instrument="timsTOF",
        glacier_neg_mode="mh35", glacier_energy_match=True, glacier_metric="hybrid",
        **QUIET,
    )
    assert sim_calls == [], f"expected 0 simulations on auto-discovered hit, got {sim_calls}"
    assert rec_auto["config"]["simulated"]["pos_stores"] == [str(pos_store)]
    assert rec_auto["config"]["simulated"]["neg_stores"] == [str(neg_store)]
    assert rec_auto["config"]["simulated"]["pos_simulations_by_energy"]["40.0"]["from_stores"] == 2
    assert rec_auto["config"]["simulated"]["neg_simulations"]["[M-H]-|timsTOF|35"]["from_stores"] == 2

    # 4. Explicit [] opt-out MUST disable auto-discovery and call simulator!
    sim_calls.clear()
    rec_optout = IR.run(
        cand_dir, spec_path, tmp_path / "out_optout", reference=None, weights="ranker-glacier",
        simulations=[], simulation_cache=False, processes=1,
        glacier_pos_checkpoint=pos_ckpt, glacier_pos_simulations=[], glacier_pos_instrument="timsTOF",
        glacier_neg_checkpoint=neg_ckpt, glacier_neg_simulations=[], glacier_neg_instrument="timsTOF",
        glacier_neg_mode="mh35", glacier_energy_match=True, glacier_metric="hybrid",
        **QUIET,
    )
    assert len(sim_calls) == 2
    assert rec_optout["config"]["simulated"]["pos_stores"] == []
    assert rec_optout["config"]["simulated"]["neg_stores"] == []

    # 5. Wrong checkpoint SHA-256 MUST skip ALL auto-discovered shards and fall back to simulating!
    sim_calls.clear()
    rec_wrong = IR.run(
        cand_dir, spec_path, tmp_path / "out_wrong_sha", reference=None, weights="ranker-glacier",
        simulations=[], simulation_cache=False, processes=1,
        glacier_pos_checkpoint=wrong_ckpt, glacier_pos_instrument="timsTOF",
        glacier_neg_checkpoint=wrong_ckpt, glacier_neg_instrument="timsTOF",
        glacier_neg_mode="mh35", glacier_energy_match=True, glacier_metric="hybrid",
        **QUIET,
    )
    assert len(sim_calls) == 2
    assert rec_wrong["config"]["simulated"]["pos_simulations_by_energy"]["40.0"]["from_stores"] == 0
    assert rec_wrong["config"]["simulated"]["neg_simulations"]["[M-H]-|timsTOF|35"]["from_stores"] == 0

    # 6. Missing-SHA-256 shard MUST be rejected by glacier_routed when pos_checkpoint is active!
    sim_calls.clear()
    rec_nosha = IR.run(
        cand_dir, spec_path, tmp_path / "out_no_sha", reference=None, weights="ranker-glacier",
        simulations=[], simulation_cache=False, processes=1,
        glacier_pos_checkpoint=pos_ckpt, glacier_pos_simulations=[no_sha_store], glacier_pos_instrument="timsTOF",
        glacier_neg_checkpoint=neg_ckpt, glacier_neg_instrument="timsTOF",
        glacier_neg_mode="mh35", glacier_energy_match=True, glacier_metric="hybrid",
        **QUIET,
    )
    assert sim_calls == [("s3_arm3_v2.pt", "[M+H]+")]
    assert rec_nosha["config"]["simulated"]["pos_simulations_by_energy"]["40.0"]["from_stores"] == 0
    assert rec_nosha["config"]["simulated"]["neg_simulations"]["[M-H]-|timsTOF|35"]["from_stores"] == 2


def test_opt1_iceberg_autodiscovery_optout_sha_guard_and_readonly_inputs(tmp_path: Path, monkeypatch) -> None:
    """ICEBERG auto-discovers INPUTS store, respects explicit [], rejects wrong/missing SHA-256, never writes INPUTS."""
    _, spec_path, smis, _ = _make_routed_eval_fixture(tmp_path)
    ckpt = _tiny_iceberg_checkpoint(tmp_path, "ice_v1.pt", seed=1)
    ckpt_other = _tiny_iceberg_checkpoint(tmp_path, "ice_v2.pt", seed=2)
    sha1 = ICS.file_sha256(ckpt)

    fake_inputs = tmp_path / "fake_inputs"
    fake_out = tmp_path / "fake_out"
    ice_store = fake_inputs / "iceberg_timstof" / "simulations"
    _write_iceberg_shard(
        ice_store / "M_Na" / "timsTOF" / "e35",
        {smis[0]: ([121.03, 163.04], [1.0, 0.6]), smis[1]: ([55.0], [1.0])},
        iceberg_sha256=sha1, adduct="[M+Na]+", energy=35.0, instrument="timsTOF", max_nodes=24,
    )
    no_sha_store = tmp_path / "ice_no_sha"
    _write_iceberg_shard(
        no_sha_store / "M_Na" / "timsTOF" / "e35",
        {smis[0]: ([121.03, 163.04], [1.0, 0.6]), smis[1]: ([55.0], [1.0])},
        iceberg_sha256=None, adduct="[M+Na]+", energy=35.0, instrument="timsTOF", max_nodes=24,
    )

    monkeypatch.setattr(ICS, "INPUTS", fake_inputs)
    monkeypatch.setattr(ICS, "OUT", fake_out)
    monkeypatch.setattr(ICS, "DEFAULT_STORES", (ice_store,))
    monkeypatch.delenv(SIM.ENV_LOCAL, raising=False)
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)

    assert ICS.default_stores() == [ice_store]
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Batch")
    assert ICS.default_stores() == []
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE")
    monkeypatch.setenv(SIM.ENV_LOCAL, "off")
    assert ICS.default_stores() == []
    monkeypatch.delenv(SIM.ENV_LOCAL)

    # Strict SHA-256 verification: missing metadata OR wrong SHA-256 returns empty dict
    assert len(ICS.store_lookup([ice_store / "M_Na" / "timsTOF" / "e35"], set(smis), iceberg_sha256=sha1, adduct="[M+Na]+", energy=35.0, instrument="timsTOF", max_nodes=24)) == 2
    assert ICS.store_lookup([ice_store / "M_Na" / "timsTOF" / "e35"], set(smis), iceberg_sha256=ICS.file_sha256(ckpt_other), adduct="[M+Na]+", energy=35.0, instrument="timsTOF", max_nodes=24) == {}
    assert ICS.store_lookup([no_sha_store / "M_Na" / "timsTOF" / "e35"], set(smis), iceberg_sha256=sha1, adduct="[M+Na]+", energy=35.0, instrument="timsTOF", max_nodes=24) == {}

    # Refuses writing inside shared read-only INPUTS
    with pytest.raises(PermissionError, match="INPUTS"):
        ICS.append_to_store(
            fake_inputs / "iceberg_timstof" / "evil_cache",
            [(smis[0], smis[0], np.array([121.0]), np.array([1.0]), 1, "")],
            iceberg_sha256=sha1, adduct="[M+Na]+", energy=35.0, instrument="timsTOF", max_nodes=24,
        )

    # End-to-end score_shortlist: auto-discovery hits store (0 simulated); explicit [] simulates!
    mol_arr = np.array([0, 0], dtype=np.int64)
    short_arr = np.array([0, 1], dtype=np.int64)
    sim_count_calls: list[int] = []

    def spy_ice_sim(jobs_by_setting, checkpoint, **kw):
        n_jobs = sum(len(v) for v in jobs_by_setting.values())
        sim_count_calls.append(n_jobs)
        return {k: {s: (np.array([80.0]), np.array([1.0])) for s in v} for k, v in jobs_by_setting.items()}, {"simulated_here": n_jobs}

    monkeypatch.setattr(ICS, "simulate_missing_multi", spy_ice_sim)
    raw_auto, info_auto = ICS.score_shortlist(
        ckpt, spec_path, ["m_na"], mol_arr, short_arr, smis,
        mode="ensemble", instrument="timsTOF", metric="hybrid", max_nodes=24, simulations=None, **QUIET,
    )
    assert info_auto["from_stores"] == 2 and sim_count_calls == [0]
    assert info_auto["stores"] == [str(ice_store)]
    assert raw_auto[0] > raw_auto[1]

    # Explicit [] opt-out skips auto-discovered store and simulates all 2 SMILES
    sim_count_calls.clear()
    _, info_optout = ICS.score_shortlist(
        ckpt, spec_path, ["m_na"], mol_arr, short_arr, smis,
        mode="ensemble", instrument="timsTOF", metric="hybrid", max_nodes=24, simulations=[], **QUIET,
    )
    assert info_optout["from_stores"] == 0 and sim_count_calls == [2]
    assert info_optout["stores"] == []

    # Wrong checkpoint SHA-256 skips auto-discovered store and simulates all 2 SMILES
    sim_count_calls.clear()
    _, info_wrong = ICS.score_shortlist(
        ckpt_other, spec_path, ["m_na"], mol_arr, short_arr, smis,
        mode="ensemble", instrument="timsTOF", metric="hybrid", max_nodes=24, simulations=None, **QUIET,
    )
    assert info_wrong["from_stores"] == 0 and sim_count_calls == [2]


# --------------------------------------------------------------------------------------------- OPT 2A: FLARE Disk Score Cache


def test_opt2a_config_flare_cache_single_source_and_kaggle_untouched() -> None:
    """flare_cache is declared once in pipeline/config.py (stage_only, not in Kaggle STACK_SPECS)."""
    assert "flare_cache" in CFG.SPEC_BY_KEY
    spec = CFG.SPEC_BY_KEY["flare_cache"]
    assert spec.stage_only is True and spec.notebook_const is None
    assert "flare_cache" not in CFG.SPEC_BY_STACK_KEY
    assert CFG.PipelineConfig().flare_cache is None
    assert CFG.PipelineConfig.from_dict({"flare_cache": False}).flare_cache == "off"
    assert CFG.PipelineConfig.from_dict({"flare_cache": "/tmp/flc"}).flare_cache == "/tmp/flc"
    with pytest.raises(ValueError):
        CFG.PipelineConfig.from_dict({"flare_cache": True})
    assert CFG.parse_set_override("flare_cache=off") == ("flare_cache", "off")
    assert CFG.parse_set_override("flare_cache=none") == ("flare_cache", "off")
    assert CFG.parse_set_override("flare_cache=false") == ("flare_cache", "off")
    assert CFG.parse_set_override("flare_cache=/tmp/custom_fl") == ("flare_cache", "/tmp/custom_fl")
    with pytest.raises(ValueError, match="not a Kaggle"):
        CFG.parse_set_override("flare_cache=/tmp/x", kaggle_mode=True)


def test_opt2a_flare_cache_parity_partial_hit_invalidation_kaggle_and_inputs_separation(tmp_path: Path, monkeypatch) -> None:
    """Cold->warm (0.0 diff), partial hit (<=1e-6), multi-ckpt cache, invalidation on EVERY key dim, Kaggle disable, INPUTS/OUT separation."""
    ckpt1 = _tiny_flare_checkpoint(tmp_path, "fl_v1.pt", seed=11, mol_conditioned=False)
    ckpt2 = _tiny_flare_checkpoint(tmp_path, "fl_v2.pt", seed=22, mol_conditioned=True)

    spec_p = tmp_path / "fl_spec.parquet"
    pd.DataFrame([
        {
            "molecule_id": "m0", "adduct": "[M+H]+", "precursor_mz": 181.05,
            "collision_energy_ev": [35.0], "instrument_type": "timsTOF",
            "ms2_mzs": [93.03, 121.03, 138.03], "ms2_normalized_intensities": [0.3, 1.0, 0.6],
        },
        {
            "molecule_id": "m0", "adduct": "[M+CH2O2-H]-", "precursor_mz": 225.04,
            "collision_energy_ev": [35.0], "instrument_type": "timsTOF",
            "ms2_mzs": [93.03, 137.02], "ms2_normalized_intensities": [0.4, 1.0],
        },
        {
            "molecule_id": "m1", "adduct": "[M+H]+", "precursor_mz": 195.09,
            "collision_energy_ev": [40.0], "instrument_type": "timsTOF",
            "ms2_mzs": [110.07, 138.07], "ms2_normalized_intensities": [0.5, 1.0],
        },
    ]).to_parquet(spec_p, index=False)

    molecules = ["m0", "m1"]
    spec_dict = IR.read_spectra(spec_p, molecules, ranker_columns=True)
    smis = [
        "CC(=O)Oc1ccccc1C(=O)O", "O=C(O)c1ccccc1O", "not_a_valid_smiles",
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "CC(=O)Nc1ccc(O)cc1", "C",
    ]
    mol = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    short = np.arange(len(smis), dtype=np.int64)

    # 1. Cold uncached reference
    ref_v1 = FLS.score_shortlist(
        ckpt1, mol, short, smis, spec_dict, len(molecules),
        adduct_weights_table="legacy", pooling="weighted-mean", flare_mode="combined",
        device="cpu", threads=2, processes=1, cache_dir=False, **QUIET,
    )
    assert np.isfinite(ref_v1["flare_score"][[0, 1, 3, 4]]).all()
    assert np.isnan(ref_v1["flare_score"][[2, 5]]).all()

    # 2. Cold run with cache -> writes meta.json + part-*.parquet + writes.jsonl; exact 0.0 diff vs uncached
    out_cache = tmp_path / "out_flare_cache"
    cold_v1 = FLS.score_shortlist(
        ckpt1, mol, short, smis, spec_dict, len(molecules),
        adduct_weights_table="legacy", pooling="weighted-mean", flare_mode="combined",
        device="cpu", threads=2, processes=1,
        molecules=molecules, spectra_path=spec_p, cache_dir=out_cache, shared_cache_dirs=[], **QUIET,
    )
    np.testing.assert_array_equal(cold_v1["flare_score"], ref_v1["flare_score"])
    assert cold_v1["info"]["cache"]["hits"] == 0 and cold_v1["info"]["cache"]["misses"] == 6
    key_dir = Path(cold_v1["info"]["cache"]["dir"])
    assert (key_dir / "meta.json").is_file() and (key_dir / "writes.jsonl").is_file()
    assert len(list(key_dir.glob("part-*.parquet"))) == 1

    # 3. Warm 100% cache hit -> ZERO PyTorch load & ZERO SMILES featurization, EXACT 0.0 diff (including NaN unsimulables!)
    with monkeypatch.context() as mp:
        mp.setattr(FlareMaxSimModel, "load", lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not load model on 100% hit")))
        mp.setattr(FLS, "featurize_unique_smiles", lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not featurize on 100% hit")))
        warm_v1 = FLS.score_shortlist(
            ckpt1, mol, short, smis, spec_dict, len(molecules),
            adduct_weights_table="legacy", pooling="weighted-mean", flare_mode="combined",
            device="cpu", threads=2, processes=1,
            molecules=molecules, spectra_path=spec_p, cache_dir=out_cache, shared_cache_dirs=[], **QUIET,
        )
    assert warm_v1["info"]["source"] == "cache"
    assert warm_v1["info"]["cache"]["hits"] == 6 and warm_v1["info"]["cache"]["misses"] == 0
    np.testing.assert_array_equal(warm_v1["flare_score"], ref_v1["flare_score"])

    # 4. Partial hit parity: pre-populate cache with first 3 rows, run all 6 -> featurizes ONLY missed SMILES, max_abs_diff <= 1e-6!
    partial_cache = tmp_path / "partial_cache"
    _ = FLS.score_shortlist(
        ckpt1, mol, short[:3], smis[:3], spec_dict, len(molecules),
        adduct_weights_table="legacy", pooling="weighted-mean", flare_mode="combined",
        device="cpu", threads=2, processes=1,
        molecules=molecules, spectra_path=spec_p, cache_dir=partial_cache, shared_cache_dirs=[], **QUIET,
    )
    featurized_batches: list[list[str]] = []
    orig_feat = FLS.featurize_unique_smiles

    def spy_feat(s_list, processes=1):
        featurized_batches.append(list(s_list))
        return orig_feat(s_list, processes=processes)

    with monkeypatch.context() as mp:
        mp.setattr(FLS, "featurize_unique_smiles", spy_feat)
        part_v1 = FLS.score_shortlist(
            ckpt1, mol, short, smis, spec_dict, len(molecules),
            adduct_weights_table="legacy", pooling="weighted-mean", flare_mode="combined",
            device="cpu", threads=2, processes=1,
            molecules=molecules, spectra_path=spec_p, cache_dir=partial_cache, shared_cache_dirs=[], **QUIET,
        )
    assert part_v1["info"]["source"] == "cache+computed"
    assert part_v1["info"]["cache"]["hits"] == 3 and part_v1["info"]["cache"]["misses"] == 3
    assert set(s for b in featurized_batches for s in b) == set(smis[3:])
    np.testing.assert_allclose(part_v1["flare_score"], ref_v1["flare_score"], rtol=0.0, atol=1e-6, equal_nan=True)
    # Second shard written -> subsequent run is 100% cache hit
    assert len(list(Path(part_v1["info"]["cache"]["dir"]).glob("part-*.parquet"))) == 2

    # 5. Cache invalidation on EVERY key dimension!
    spec_p_mod = tmp_path / "fl_spec_mod.parquet"
    df_sp = pd.read_parquet(spec_p)
    df_sp["instrument_type"] = "Orbitrap"
    df_sp.to_parquet(spec_p_mod, index=False)
    base_key = cold_v1["info"]["cache"]["key"]

    spec_sha_a = FLS.file_sha256(spec_p)
    spec_sha_b = FLS.file_sha256(spec_p_mod)
    ckpt1_sha = FLS.file_sha256(ckpt1)
    ckpt2_sha = FLS.file_sha256(ckpt2)
    base_dir = FLC.cache_key_dir(out_cache, checkpoint_sha256=ckpt1_sha, spectra_sha256=spec_sha_a, flare_mode="combined", adduct_weights="legacy", extra_sig={"pooling": "weighted-mean", "instrument_override": None})
    assert base_dir.name == base_key

    # Equivalent adduct_weights (None == "legacy") hits the SAME key
    same_dir = FLC.cache_key_dir(out_cache, checkpoint_sha256=ckpt1_sha, spectra_sha256=spec_sha_a, flare_mode="combined", adduct_weights=None, extra_sig={"pooling": "weighted-mean", "instrument_override": None})
    assert same_dir == base_dir

    # Every single dimension MUST produce a distinct key directory!
    dim_dirs = {
        "checkpoint_sha256": FLC.cache_key_dir(out_cache, checkpoint_sha256=ckpt2_sha, spectra_sha256=spec_sha_a, flare_mode="combined", adduct_weights="legacy", extra_sig={"pooling": "weighted-mean", "instrument_override": None}),
        "spectra_sha256": FLC.cache_key_dir(out_cache, checkpoint_sha256=ckpt1_sha, spectra_sha256=spec_sha_b, flare_mode="combined", adduct_weights="legacy", extra_sig={"pooling": "weighted-mean", "instrument_override": None}),
        "flare_mode": FLC.cache_key_dir(out_cache, checkpoint_sha256=ckpt1_sha, spectra_sha256=spec_sha_a, flare_mode="maxsim", adduct_weights="legacy", extra_sig={"pooling": "weighted-mean", "instrument_override": None}),
        "adduct_weights": FLC.cache_key_dir(out_cache, checkpoint_sha256=ckpt1_sha, spectra_sha256=spec_sha_a, flare_mode="combined", adduct_weights="formate_equal", extra_sig={"pooling": "weighted-mean", "instrument_override": None}),
        "instrument_override": FLC.cache_key_dir(out_cache, checkpoint_sha256=ckpt1_sha, spectra_sha256=spec_sha_a, flare_mode="combined", adduct_weights="legacy", extra_sig={"pooling": "weighted-mean", "instrument_override": "Orbitrap"}),
        "pooling": FLC.cache_key_dir(out_cache, checkpoint_sha256=ckpt1_sha, spectra_sha256=spec_sha_a, flare_mode="combined", adduct_weights="legacy", extra_sig={"pooling": "capped", "instrument_override": None}),
    }
    for dim_name, d_path in dim_dirs.items():
        assert d_path != base_dir, f"cache key failed to invalidate on {dim_name}"
    assert len({d.name for d in dim_dirs.values()}) == len(dim_dirs)

    # Runtime verification: changing flare_mode, adduct_weights, or instrument_override misses warm cache & recomputes!
    for label, kw in (
        ("mode", {"flare_mode": "maxsim"}),
        ("aw", {"adduct_weights_table": "formate_equal"}),
        ("inst", {"instrument_override": "Orbitrap"}),
        ("pool", {"pooling": "capped"}),
    ):
        r_inv = FLS.score_shortlist(
            ckpt1, mol, short, smis, spec_dict, len(molecules),
            device="cpu", threads=2, processes=1,
            molecules=molecules, spectra_path=spec_p, cache_dir=out_cache, shared_cache_dirs=[],
            **{
                "adduct_weights_table": "legacy", "pooling": "weighted-mean", "flare_mode": "combined",
                **kw,
            },
            **QUIET,
        )
        assert r_inv["info"]["cache"]["hits"] == 0, f"expected cache miss when {label} changed"

    # Tampered meta.json is strictly rejected by read_cached
    tamper_dir = tmp_path / "tampered" / base_key
    tamper_dir.mkdir(parents=True)
    for f in key_dir.glob("part-*.parquet"):
        (tamper_dir / f.name).write_bytes(f.read_bytes())
    bad_meta = json.loads((key_dir / "meta.json").read_text())
    bad_meta["flare_mode"] = "maxsim"
    (tamper_dir / "meta.json").write_text(json.dumps(bad_meta))
    exp_meta = json.loads((key_dir / "meta.json").read_text())
    _, h_tamp = FLC.read_cached([tamper_dir], ["m0"], [smis[0]], expected_meta=exp_meta, **QUIET)
    assert not h_tamp.any()

    # 6. score_shortlist_multi (v1 + v2, including molecule-conditioned v2!): cold -> warm 100% hit -> mixed 1-cached/1-missed -> partial both!
    multi_cache = tmp_path / "multi_cache"
    ref_multi = FLS.score_shortlist_multi(
        [ckpt1, ckpt2], mol, short, smis, spec_dict, len(molecules),
        adduct_weights_tables=["legacy", "formate_equal"], pooling="weighted-mean", flare_mode="combined",
        device="cpu", threads=2, processes=1, cache_dir=False, **QUIET,
    )
    cold_multi = FLS.score_shortlist_multi(
        [ckpt1, ckpt2], mol, short, smis, spec_dict, len(molecules),
        adduct_weights_tables=["legacy", "formate_equal"], pooling="weighted-mean", flare_mode="combined",
        device="cpu", threads=2, processes=1,
        molecules=molecules, spectra_path=spec_p, cache_dir=multi_cache, shared_cache_dirs=[], **QUIET,
    )
    for mi in (0, 1):
        np.testing.assert_allclose(cold_multi[mi]["flare_score"], ref_multi[mi]["flare_score"], rtol=0.0, atol=1e-6, equal_nan=True)

    with monkeypatch.context() as mp:
        mp.setattr(FlareMaxSimModel, "load", lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not load on multi 100% hit")))
        mp.setattr(FLS, "featurize_unique_smiles", lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not featurize on multi 100% hit")))
        warm_multi = FLS.score_shortlist_multi(
            [ckpt1, ckpt2], mol, short, smis, spec_dict, len(molecules),
            adduct_weights_tables=["legacy", "formate_equal"], pooling="weighted-mean", flare_mode="combined",
            device="cpu", threads=2, processes=1,
            molecules=molecules, spectra_path=spec_p, cache_dir=multi_cache, shared_cache_dirs=[], **QUIET,
        )
    for mi in (0, 1):
        assert warm_multi[mi]["info"]["source"] == "cache"
        np.testing.assert_array_equal(warm_multi[mi]["flare_score"], cold_multi[mi]["flare_score"])

    # Partial hit on BOTH models in score_shortlist_multi -> shared featurize only missed SMILES, <=1e-6 parity
    multi_part_cache = tmp_path / "multi_part_cache"
    _ = FLS.score_shortlist_multi(
        [ckpt1, ckpt2], mol, short[:3], smis[:3], spec_dict, len(molecules),
        adduct_weights_tables=["legacy", "formate_equal"], pooling="weighted-mean", flare_mode="combined",
        device="cpu", threads=2, processes=1,
        molecules=molecules, spectra_path=spec_p, cache_dir=multi_part_cache, shared_cache_dirs=[], **QUIET,
    )
    part_multi = FLS.score_shortlist_multi(
        [ckpt1, ckpt2], mol, short, smis, spec_dict, len(molecules),
        adduct_weights_tables=["legacy", "formate_equal"], pooling="weighted-mean", flare_mode="combined",
        device="cpu", threads=2, processes=1,
        molecules=molecules, spectra_path=spec_p, cache_dir=multi_part_cache, shared_cache_dirs=[], **QUIET,
    )
    for mi in (0, 1):
        assert part_multi[mi]["info"]["cache"]["hits"] == 3 and part_multi[mi]["info"]["cache"]["misses"] == 3
        np.testing.assert_allclose(part_multi[mi]["flare_score"], ref_multi[mi]["flare_score"], rtol=0.0, atol=1e-6, equal_nan=True)

    # Mixed hit in score_shortlist_multi: ckpt1 is 100% cached in `out_cache`, ckpt2 is 0% cached -> ONLY ckpt2 loads!
    loaded_ckpts: list[str] = []
    orig_fl_load = FlareMaxSimModel.load

    def spy_fl_load(path, *a, **k):
        loaded_ckpts.append(Path(path).name)
        return orig_fl_load(path, *a, **k)

    with monkeypatch.context() as mp:
        mp.setattr(FlareMaxSimModel, "load", spy_fl_load)
        mixed_multi = FLS.score_shortlist_multi(
            [ckpt1, ckpt2], mol, short, smis, spec_dict, len(molecules),
            adduct_weights_tables=["legacy", "formate_equal"], pooling="weighted-mean", flare_mode="combined",
            device="cpu", threads=2, processes=1,
            molecules=molecules, spectra_path=spec_p, cache_dir=out_cache, shared_cache_dirs=[], **QUIET,
        )
    assert loaded_ckpts == [ckpt2.name], f"expected only {ckpt2.name} to load, got {loaded_ckpts}"
    assert mixed_multi[0]["info"]["source"] == "cache"
    np.testing.assert_array_equal(mixed_multi[0]["flare_score"], ref_multi[0]["flare_score"])
    np.testing.assert_allclose(mixed_multi[1]["flare_score"], ref_multi[1]["flare_score"], rtol=0.0, atol=1e-6, equal_nan=True)

    # 7. KAGGLE_KERNEL_RUN_TYPE auto-disables cache (zero reads, zero writes)
    kag_cache = tmp_path / "kaggle_should_stay_empty"
    with monkeypatch.context() as mp:
        mp.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
        assert FLC.resolve_cache_dir(None) is None
        assert FLC.resolve_cache_dir(kag_cache) is None
        assert FLC.default_shared_cache_dirs(None) == []
        r_kag = FLS.score_shortlist(
            ckpt1, mol, short, smis, spec_dict, len(molecules),
            device="cpu", threads=2, processes=1,
            molecules=molecules, spectra_path=spec_p, cache_dir=kag_cache, **QUIET,
        )
        assert "cache" not in r_kag["info"]
        assert not kag_cache.exists()

    # 8. Read-only INPUTS + append-only OUT separation: read hits from INPUTS, append ONLY misses to OUT, never write INPUTS!
    fake_inputs = tmp_path / "sep_inputs"
    fake_out = tmp_path / "sep_out"
    ro_shared = fake_inputs / "flare" / "cache"
    rw_local = fake_out / "flare" / "cache"
    # Seed shared INPUTS cache with first 3 rows before monkeypatching INPUTS/OUT separation
    _ = FLS.score_shortlist(
        ckpt1, mol, short[:3], smis[:3], spec_dict, len(molecules),
        device="cpu", threads=2, processes=1,
        molecules=molecules, spectra_path=spec_p, cache_dir=ro_shared, shared_cache_dirs=[], **QUIET,
    )
    ro_before = sorted(str(p.relative_to(ro_shared)) for p in ro_shared.rglob("*"))
    with monkeypatch.context() as mp:
        mp.setattr(FLC, "INPUTS", fake_inputs)
        mp.setattr(FLC, "OUT", fake_out)
        mp.setattr(FLC, "SHARED_CACHE_DIR", ro_shared)
        mp.setattr(FLC, "DEFAULT_CACHE_DIR", rw_local)
        mp.delenv(SIM.ENV_LOCAL, raising=False)
        mp.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)

        # Direct write attempt into INPUTS MUST raise PermissionError
        with pytest.raises(PermissionError, match="INPUTS"):
            FLC.append_cached(ro_shared / base_key, exp_meta, ["m1"], [smis[3]], [0.5])

        # Default cache_dir=None reads 3 hits from INPUTS and appends 3 misses ONLY to OUT!
        sep_res = FLS.score_shortlist(
            ckpt1, mol, short, smis, spec_dict, len(molecules),
            device="cpu", threads=2, processes=1,
            molecules=molecules, spectra_path=spec_p, cache_dir=None, **QUIET,
        )
        assert sep_res["info"]["cache"]["hits"] == 3 and sep_res["info"]["cache"]["misses"] == 3
        assert Path(sep_res["info"]["cache"]["dir"]).is_relative_to(fake_out)
        np.testing.assert_allclose(sep_res["flare_score"], ref_v1["flare_score"], rtol=0.0, atol=1e-6, equal_nan=True)
    ro_after = sorted(str(p.relative_to(ro_shared)) for p in ro_shared.rglob("*"))
    assert ro_before == ro_after, "read-only INPUTS FLARE cache was modified!"


def test_opt2a_stage_run_flare_cache_end_to_end_parity(tmp_path: Path, monkeypatch) -> None:
    """stage.run(..., flare_checkpoint=..., flare_v2_checkpoint=..., flare_cache=...) cold vs warm matches bit-for-bit."""
    cand_dir, spec_path, _, _ = _make_routed_eval_fixture(tmp_path)
    fl1 = _tiny_flare_checkpoint(tmp_path, "st_fl1.pt", seed=3)
    fl2 = _tiny_flare_checkpoint(tmp_path, "st_fl2.pt", seed=4)
    fl_cache = tmp_path / "stage_fl_cache"

    monkeypatch.setattr(SR, "ranker_cosine", lambda *a, **k: (
        np.array([0.4, 0.3, 0.5, 0.2, 0.6, 0.1], np.float64),
        np.zeros(3, bool),
        {"model": "stub", "ranker_sha256": "0" * 64, "seconds": 0.0},
    ))
    monkeypatch.setattr(CB, "needs", lambda *a, **k: [])

    rec_cold = IR.run(
        cand_dir, spec_path, tmp_path / "out_fl_cold", reference=None, weights="ranker",
        flare_checkpoint=fl1, flare_v2_checkpoint=fl2, flare_cache=fl_cache,
        threads=2, processes=1, **QUIET,
    )
    assert rec_cold["config"]["flare"]["cache"]["hits"] == 0
    assert rec_cold["config"]["flare"]["flare_v2"]["cache"]["hits"] == 0

    with monkeypatch.context() as mp:
        mp.setattr(FlareMaxSimModel, "load", lambda *a, **k: (_ for _ in ()).throw(AssertionError("warm stage.run loaded FLARE checkpoint!")))
        rec_warm = IR.run(
            cand_dir, spec_path, tmp_path / "out_fl_warm", reference=None, weights="ranker",
            flare_checkpoint=fl1, flare_v2_checkpoint=fl2, flare_cache=fl_cache,
            threads=2, processes=1, **QUIET,
        )
    assert rec_warm["config"]["flare"]["source"] == "cache"
    assert rec_warm["config"]["flare"]["flare_v2"]["source"] == "cache"
    _assert_parquet_bit_exact(tmp_path / "out_fl_cold", tmp_path / "out_fl_warm")


# --------------------------------------------------------------------------------------------- OPT 2B: Single-Pass Multi-Library-Mode (extra_hides)


def test_opt2b_extra_hides_bit_exact_parity_e180_gating_analogue_and_locks(tmp_path: Path, monkeypatch) -> None:
    """stage.run(..., extra_hides=...) matches separate stage.run calls bit-for-bit across noref/twins/nolib/full with e180 gating & analogues."""
    # Build synthetic reference library with 4 distinct structures & 4-peak spectra (so high_gate min_matched=4 is exercised!)
    s_a = "CC(=O)Oc1ccccc1C(=O)O"      # candidate A (high-quality library match)
    s_b = "O=C(O)c1ccccc1O"            # candidate B (e180 synthetic key with only 2 matched peaks -> blocked by high_gate!)
    s_c = "COc1ccc(C(=O)O)cc1"         # candidate C (unmatched in library)
    s_ana = "CC(=O)Oc1ccc(C(=O)O)cc1"  # analogue spectrum in library (different precursor mass / shift)
    k_a, k_b, k_c, k_ana = (ST.competition_key(s) for s in (s_a, s_b, s_c, s_ana))

    ref_rows = [
        # obs_0: exact 4-peak match for k_a (hidden in noref, visible in twins & full)
        {"molecule_key": k_a, "normalized_smiles": s_a, "adduct": "[M+H]+", "observation_key": "00000000000000000000",
         "precursor_mz": 181.05, "ms2_mzs": [93.03, 121.03, 138.03, 163.04], "ms2_normalized_intensities": [0.4, 1.0, 0.7, 0.5]},
        # obs_1: second 4-peak spectrum for k_a (hidden in noref AND twins, visible in full)
        {"molecule_key": k_a, "normalized_smiles": s_a, "adduct": "[M+H]+", "observation_key": "00000000000000000001",
         "precursor_mz": 181.05, "ms2_mzs": [93.03, 121.03, 138.03, 163.04], "ms2_normalized_intensities": [0.4, 1.0, 0.7, 0.5]},
        # obs_2: 2-peak match for e180 key k_b (visible in noref/twins/full -> e180 high_gate min_matched=4 shrinks & blocks promotion!)
        {"molecule_key": k_b, "normalized_smiles": s_b, "adduct": "[M+H]+", "observation_key": "00000000000000000002",
         "precursor_mz": 181.05, "ms2_mzs": [121.03, 138.03], "ms2_normalized_intensities": [1.0, 0.7]},
        # obs_3: analogue structure for analogue_term
        {"molecule_key": k_ana, "normalized_smiles": s_ana, "adduct": "[M+H]+", "observation_key": "00000000000000000003",
         "precursor_mz": 195.07, "ms2_mzs": [93.03, 121.03, 138.03, 163.04], "ms2_normalized_intensities": [0.4, 1.0, 0.7, 0.5]},
    ]
    ref_tbl = tmp_path / "ref_table.parquet"
    pd.DataFrame(ref_rows).to_parquet(ref_tbl, index=False)
    ref_dir = tmp_path / "reference"
    REF.build(ref_tbl, ref_dir, key_check=0, processes=1, **QUIET)

    # Build analogue structures table for s_a/s_b/s_c/s_ana
    ana_struct_p = tmp_path / "ana_structures.parquet"
    ANA.build_structures(ref_tbl, ref_dir, ana_struct_p, processes=1, **QUIET)

    # Query spectra + candidates (including a 0-candidate fallback molecule m_fb!)
    spec_p = tmp_path / "q_spec.parquet"
    pd.DataFrame([
        {
            "molecule_id": "m1", "spectrum_id": "q1", "adduct": "[M+H]+", "precursor_mz": 181.05,
            "collision_energy_ev": [35.0], "instrument_type": "timsTOF",
            "ms2_mzs": [93.03, 121.03, 138.03, 163.04], "ms2_normalized_intensities": [0.4, 1.0, 0.7, 0.5],
        },
        {
            "molecule_id": "m_fb", "spectrum_id": "q2", "adduct": "[M+H]+", "precursor_mz": 300.1,
            "collision_energy_ev": [35.0], "instrument_type": "timsTOF",
            "ms2_mzs": [150.05], "ms2_normalized_intensities": [1.0],
        },
    ]).to_parquet(spec_p, index=False)

    cand_dir = tmp_path / "cands"
    cand_dir.mkdir()
    cand_rows = [
        # Give k_c highest prior/cosine so library promotion visibly reorders k_a -> rank 1 when unhidden!
        {"molecule_id": "m1", "formula_key": np.uint64(1), "formula_rank": np.int32(1), "formula_llr": 0.0,
         "key": k_c, "smiles": s_c, "pmid_count": np.int32(50), "patent_count": np.int32(10), "n_taxa": np.int32(2),
         **{f: (f == "in_coconut") for f in SC.ANNOTATION_FLAGS}},
        {"molecule_id": "m1", "formula_key": np.uint64(1), "formula_rank": np.int32(2), "formula_llr": 0.0,
         "key": k_b, "smiles": s_b, "pmid_count": np.int32(5), "patent_count": np.int32(0), "n_taxa": np.int32(0),
         **{f: (f == "in_coconut") for f in SC.ANNOTATION_FLAGS}},
        {"molecule_id": "m1", "formula_key": np.uint64(1), "formula_rank": np.int32(3), "formula_llr": 0.0,
         "key": k_a, "smiles": s_a, "pmid_count": np.int32(1), "patent_count": np.int32(0), "n_taxa": np.int32(0),
         **{f: (f == "in_coconut") for f in SC.ANNOTATION_FLAGS}},
    ]
    pd.DataFrame(cand_rows).to_parquet(cand_dir / "candidates.parquet", index=False)
    pd.DataFrame([
        {"molecule_id": "m1", "status": "ok"},
        {"molecule_id": "m_fb", "status": "no_isomers"},
    ]).to_parquet(cand_dir / "molecules.parquet", index=False)
    (cand_dir / "record.json").write_text(json.dumps({
        "contract": "candidates/v1", "config": {"top": 100},
        "input": {"spectra": str(spec_p), "spectra_sha256": sha256(spec_p)},
    }))

    # Hide files & e180 exclusion list (k_b is e180-only)
    hide_noref = tmp_path / "hide_noref.parquet"
    pd.DataFrame([
        {"molecule_id": "m1", "observation_key": "00000000000000000000"},
        {"molecule_id": "m1", "observation_key": "00000000000000000001"},
    ]).to_parquet(hide_noref, index=False)

    hide_twins = tmp_path / "hide_twins.parquet"
    pd.DataFrame([
        {"molecule_id": "m1", "observation_key": "00000000000000000001"},
    ]).to_parquet(hide_twins, index=False)

    e180_npy = tmp_path / "e180_keys.npy"
    np.save(e180_npy, np.array([k_b], dtype="U"))

    # Stub ranker_cosine deterministically so we exercise fragments + analogues + e180 high_gate + library promotion
    monkeypatch.setattr(SR, "ranker_cosine", lambda *a, **k: (
        np.array([0.8, 0.5, 0.2], np.float64),
        np.array([False, False]),
        {"model": "stub", "ranker_sha256": "0" * 64, "seconds": 0.0},
    ))
    monkeypatch.setattr(CB, "needs", lambda *a, **k: [])

    common_kw = dict(
        weights="ranker-fragments-analogues",
        analogue_reference=ref_dir,
        analogue_hide=hide_noref,
        structures=ana_struct_p,
        library_mode="fragment_max",
        library_metric="entropy",
        library_min_matched=2,
        e180_exclude_keys=e180_npy,
        e180_library_policy="high_gate",
        e180_high_gate_cutoff=0.90,
        e180_high_gate_min_matched=4,
        processes=1,
        **QUIET,
    )

    # 1. Single-pass run writing ALL 4 modes (`noref` primary + `twins`, `nolib`, `full` via extra_hides)
    sp_noref = tmp_path / "sp_noref"
    sp_twins = tmp_path / "sp_twins"
    sp_nolib = tmp_path / "sp_nolib"
    sp_full = tmp_path / "sp_full"
    IR.run(
        cand_dir, spec_p, sp_noref, reference=ref_dir, hide=hide_noref,
        extra_hides={"twins": (hide_twins, sp_twins), "nolib": (False, sp_nolib), "full": (None, sp_full)},
        **common_kw,
    )

    # 2. Separate independent stage.run calls for all 4 modes
    sep_noref = tmp_path / "sep_noref"
    sep_twins = tmp_path / "sep_twins"
    sep_nolib = tmp_path / "sep_nolib"
    sep_full = tmp_path / "sep_full"
    IR.run(cand_dir, spec_p, sep_noref, reference=ref_dir, hide=hide_noref, **common_kw)
    IR.run(cand_dir, spec_p, sep_twins, reference=ref_dir, hide=hide_twins, **common_kw)
    IR.run(cand_dir, spec_p, sep_nolib, reference=None, hide=None, **common_kw)
    IR.run(cand_dir, spec_p, sep_full, reference=ref_dir, hide=None, **common_kw)

    # 3. Bit-for-bit equality for EVERY mode!
    for sp_d, sep_d in ((sp_noref, sep_noref), (sp_twins, sep_twins), (sp_nolib, sep_nolib), (sp_full, sep_full)):
        _assert_parquet_bit_exact(sp_d, sep_d)
        assert (sp_d / "record.json").is_file()

    # 4. Verify library promotion, e180 high-gating, and analogue invariance actually took effect!
    df_noref = pd.read_parquet(sp_noref / "ranked.parquet")
    df_twins = pd.read_parquet(sp_twins / "ranked.parquet")
    df_nolib = pd.read_parquet(sp_nolib / "ranked.parquet")
    # In noref: k_a is hidden and e180 k_b (only 2 matched peaks < 4) is blocked from promotion -> k_c stays rank 1, 0 promoted!
    assert df_noref.iloc[0]["key"] == k_c and not df_noref["promoted"].any()
    # In twins: k_a (4 matched peaks) IS promoted -> jumps to rank 1!
    assert df_twins.iloc[0]["key"] == k_a and bool(df_twins.iloc[0]["promoted"]) is True
    # In nolib: 0 library cosines, 0 promoted, k_c stays rank 1!
    assert df_nolib.iloc[0]["key"] == k_c and df_nolib["library_cosine"].isna().all() and not df_nolib["promoted"].any()
    # Analogue term MUST be identical (key-aligned) across all 4 modes!
    ana_by_key = lambda df: dict(zip(df["key"], df["analogue"]))  # noqa: E731
    assert ana_by_key(df_noref) == ana_by_key(df_twins) == ana_by_key(df_nolib)

    # 5. Also verify bit-for-bit parity under continuous library_mode (which modifies s["score"]!)
    cont_kw = {**common_kw, "library_mode": "continuous", "e180_library_policy": "off", "e180_exclude_keys": None}
    c_sp_nr, c_sp_nl = tmp_path / "c_sp_nr", tmp_path / "c_sp_nl"
    c_sep_nr, c_sep_nl = tmp_path / "c_sep_nr", tmp_path / "c_sep_nl"
    IR.run(cand_dir, spec_p, c_sp_nr, reference=ref_dir, hide=hide_twins, extra_hides={"nolib": (False, c_sp_nl)}, **cont_kw)
    IR.run(cand_dir, spec_p, c_sep_nr, reference=ref_dir, hide=hide_twins, **cont_kw)
    IR.run(cand_dir, spec_p, c_sep_nl, reference=None, hide=None, **cont_kw)
    _assert_parquet_bit_exact(c_sp_nr, c_sep_nr)
    _assert_parquet_bit_exact(c_sp_nl, c_sep_nl)

    # 6. Directory lock on an extra_hides target_out stops immediately with SystemExit!
    locked_target = tmp_path / "locked_extra"
    other = open(paths.lock_file(locked_target), "a+")
    fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        with pytest.raises(SystemExit, match="is being written by"):
            IR.run(
                cand_dir, spec_p, tmp_path / "out_lock_check", reference=ref_dir, hide=hide_noref,
                extra_hides={"twins": (hide_twins, locked_target)}, **common_kw,
            )
    finally:
        other.close()

    # 7. Blocker 2 regression: primary hide=False (nolib) + extra_hides={"twins": ..., "full": ...} matches separate calls bit-for-bit!
    p_nl = tmp_path / "p_nolib"
    p_tw = tmp_path / "p_twins"
    p_fu = tmp_path / "p_full"
    IR.run(
        cand_dir, spec_p, p_nl, reference=ref_dir, hide=False,
        extra_hides={"twins": (hide_twins, p_tw), "full": (None, p_fu)},
        **common_kw,
    )
    _assert_parquet_bit_exact(p_nl, sep_nolib)
    _assert_parquet_bit_exact(p_tw, sep_twins)
    _assert_parquet_bit_exact(p_fu, sep_full)
    # Also np.bool_(False) works cleanly, and hide=True / np.bool_(True) fail fast!
    p_np_nl = tmp_path / "p_np_nolib"
    IR.run(cand_dir, spec_p, p_np_nl, reference=ref_dir, hide=np.bool_(False), **common_kw)
    _assert_parquet_bit_exact(p_np_nl, sep_nolib)
    for bad_h in (True, np.bool_(True)):
        with pytest.raises(ValueError, match="hide=True"):
            IR.run(cand_dir, spec_p, tmp_path / "bad_h_out", reference=ref_dir, hide=bad_h, **common_kw)

    # 8. Warning 1 regression: malformed extra_hides fails BEFORE acquiring locks -> ZERO stray dirs or .lock files!
    stray_parent = tmp_path / "never_created_parent"
    stray_target = stray_parent / "sub"
    with pytest.raises(ValueError, match="hide_spec=True"):
        IR.run(
            cand_dir, spec_p, tmp_path / "out_malformed_eh", reference=ref_dir, hide=hide_noref,
            extra_hides={"ok": (False, stray_target), "bad": (True, tmp_path / "x")}, **common_kw,
        )
    assert not stray_parent.exists()
    assert not paths.lock_file(stray_target).exists()

    # 9. Validation guards on malformed extra_hides (including empty/whitespace target_out)
    with pytest.raises(ValueError, match="hide_spec=True"):
        fusion.validate_extra_hides({"bad": (True, tmp_path / "x")}, primary_out=tmp_path / "p", reference=ref_dir)
    with pytest.raises(ValueError, match="empty or whitespace"):
        fusion.validate_extra_hides({"ws": (False, "   ")}, primary_out=tmp_path / "p", reference=ref_dir)
    with pytest.raises(ValueError, match="duplicates"):
        fusion.validate_extra_hides({"dup": (False, tmp_path / "p")}, primary_out=tmp_path / "p", reference=ref_dir)
    with pytest.raises(ValueError, match="requires reference"):
        fusion.validate_extra_hides({"need_ref": (None, tmp_path / "x")}, primary_out=tmp_path / "p", reference=None)
    with pytest.raises(FileNotFoundError):
        fusion.validate_extra_hides({"missing": (tmp_path / "nope.parquet", tmp_path / "x")}, primary_out=tmp_path / "p", reference=ref_dir)


# --------------------------------------------------------------------------------------------- OPT 3: changed_seed_molecules


def test_opt3_changed_seed_molecules_detection(tmp_path: Path) -> None:
    """changed_seed_molecules detects unchanged, reordered, substituted, SMILES-changed, rank>K, asymmetric, tied-rank, and fallback molecules."""
    assert IR.changed_seed_molecules is fusion.changed_seed_molecules

    def write_ranked_dir(d: Path, ranked_rows: list[tuple[str, int, str, str]], mol_ids: list[str]) -> Path:
        d.mkdir(parents=True, exist_ok=True)
        if ranked_rows:
            t_r = pa.table({
                "molecule_id": pa.array([r[0] for r in ranked_rows], pa.string()),
                "rank": pa.array([r[1] for r in ranked_rows], pa.int32()),
                "key": pa.array([r[2] for r in ranked_rows], pa.string()),
                "smiles": pa.array([r[3] for r in ranked_rows], pa.string()),
            })
        else:
            t_r = pa.table({
                "molecule_id": pa.array([], pa.string()),
                "rank": pa.array([], pa.int32()),
                "key": pa.array([], pa.string()),
                "smiles": pa.array([], pa.string()),
            })
        pq.write_table(t_r, d / "ranked.parquet")
        pq.write_table(pa.table({"molecule_id": pa.array(mol_ids, pa.string())}), d / "molecules.parquet")
        return d

    mols_all = ["m_unchanged", "m_rank6_diff", "m_reordered", "m_substituted", "m_smiles_diff", "m_fb_both", "m_fb_to_ranked"]
    rows_a = [
        # m_unchanged: exact same Top-5
        *[("m_unchanged", i, f"KU{i}", f"C{'C' * i}") for i in range(1, 6)],
        # m_rank6_diff: identical Top-5, rank 6 differs -> MUST be unchanged for top_k=5!
        *[("m_rank6_diff", i, f"KR{i}", f"C{'C' * i}") for i in range(1, 6)],
        ("m_rank6_diff", 6, "KR6_A", "CCCCCCC"),
        # m_reordered: rank 1 and 2 swapped in B -> changed!
        *[("m_reordered", i, f"KO{i}", f"C{'C' * i}") for i in range(1, 6)],
        # m_substituted: rank 5 replaced in B -> changed!
        *[("m_substituted", i, f"KS{i}", f"C{'C' * i}") for i in range(1, 6)],
        # m_smiles_diff: same key at rank 3, different SMILES in B -> changed!
        *[("m_smiles_diff", i, f"KM{i}", f"C{'C' * i}") for i in range(1, 6)],
        # m_fb_both: 0 candidates in both A and B -> unchanged!
        # m_fb_to_ranked: 0 candidates in A, 1 candidate in B -> changed!
    ]
    rows_b = [
        *[("m_unchanged", i, f"KU{i}", f"C{'C' * i}") for i in range(1, 6)],
        *[("m_rank6_diff", i, f"KR{i}", f"C{'C' * i}") for i in range(1, 6)],
        ("m_rank6_diff", 6, "KR6_B", "CCCCCCCC"),
        ("m_reordered", 1, "KO2", "CCC"),
        ("m_reordered", 2, "KO1", "CC"),
        *[("m_reordered", i, f"KO{i}", f"C{'C' * i}") for i in range(3, 6)],
        *[("m_substituted", i, f"KS{i}", f"C{'C' * i}") for i in range(1, 5)],
        ("m_substituted", 5, "KS_NEW", "CCN"),
        *[("m_smiles_diff", i, f"KM{i}", "CCO" if i == 3 else f"C{'C' * i}") for i in range(1, 6)],
        ("m_fb_to_ranked", 1, "K_NEW1", "CCC"),
    ]
    dir_a = write_ranked_dir(tmp_path / "run_a", rows_a, mols_all)
    dir_b = write_ranked_dir(tmp_path / "run_b", rows_b, mols_all)

    unchanged, changed = fusion.changed_seed_molecules(dir_a, dir_b, top_k=5)
    assert unchanged == sorted(["m_unchanged", "m_rank6_diff", "m_fb_both"])
    assert changed == sorted(["m_reordered", "m_substituted", "m_smiles_diff", "m_fb_to_ranked"])
    assert set(unchanged).isdisjoint(set(changed))
    assert set(unchanged) | set(changed) == set(mols_all)

    # With top_k=6, m_rank6_diff now flips to changed!
    unch6, chg6 = fusion.changed_seed_molecules(dir_a, dir_b, top_k=6)
    assert "m_rank6_diff" in chg6 and "m_rank6_diff" not in unch6

    # Direct ranked.parquet paths also work
    unch_p, chg_p = fusion.changed_seed_molecules(dir_a / "ranked.parquet", dir_b / "ranked.parquet", top_k=5)
    assert unch_p == unchanged and chg_p == changed

    # Blocker 3 regression: asymmetric molecule sets (0-candidate fallback only in A, ranked only in B, fallback in both)
    asym_a = write_ranked_dir(tmp_path / "asym_a", [("m_shared_rk", 1, "K1", "CC")], ["m_shared_rk", "m_fb_both", "m_fb_only_a"])
    asym_b = write_ranked_dir(tmp_path / "asym_b", [("m_shared_rk", 1, "K1", "CC"), ("m_rk_only_b", 1, "K2", "CCC")], ["m_shared_rk", "m_fb_both", "m_rk_only_b"])
    u_as, c_as = fusion.changed_seed_molecules(asym_a, asym_b, top_k=5)
    assert u_as == ["m_fb_both", "m_shared_rk"]
    assert c_as == ["m_fb_only_a", "m_rk_only_b"]

    # Warning 2 regression: deterministic tied-rank comparison (order-independent) + rank-change detection + non-positive rank rejection
    tie_a = write_ranked_dir(tmp_path / "tie_a", [("m1", 1, "KB", "CCC"), ("m1", 1, "KA", "CC")], ["m1"])
    tie_b = write_ranked_dir(tmp_path / "tie_b", [("m1", 1, "KA", "CC"), ("m1", 1, "KB", "CCC")], ["m1"])
    tie_c = write_ranked_dir(tmp_path / "tie_c", [("m1", 1, "KA", "CC"), ("m1", 2, "KB", "CCC")], ["m1"])
    assert fusion.changed_seed_molecules(tie_a, tie_b, top_k=5) == (["m1"], [])
    assert fusion.changed_seed_molecules(tie_a, tie_c, top_k=5) == ([], ["m1"])
    bad_rank_dir = write_ranked_dir(tmp_path / "bad_rank", [("m1", 0, "KA", "CC")], ["m1"])
    with pytest.raises(ValueError, match="non-positive rank"):
        fusion.changed_seed_molecules(bad_rank_dir, tie_a, top_k=5)

    # Invalid top_k values rejected
    for bad_k in (0, -2, True, False):
        with pytest.raises(ValueError):
            fusion.changed_seed_molecules(dir_a, dir_b, top_k=bad_k)


# --------------------------------------------------------------------------------------------- Audit Regressions (Blocker 1, Warnings 3/5/6)


def test_audit_regressions_main_readonly_flare_cache_and_defensive_guards(tmp_path: Path, monkeypatch) -> None:
    """Blocker 1 (main INPUTS==OUT 0o555 graceful degrade vs worktree ReadOnlyInputsError), Warning 3, Warning 5, Warning 6."""
    # Warning 6: single-source paths constants
    assert SIM.POS_STORES == (paths.GLACIER_V2_POS_STORE,)
    assert SIM.NEG_STORES == (paths.GLACIER_V2_NEG_STORE,)
    assert ICS.DEFAULT_STORES == (paths.ICEBERG_TIMSTOF_STORE,)

    # Warning 6: simulated.append_to_store refuses writing inside INPUTS when INPUTS != OUT
    fake_in, fake_out = tmp_path / "w_in", tmp_path / "w_out"
    with monkeypatch.context() as mp:
        mp.setattr(SIM, "INPUTS", fake_in)
        mp.setattr(SIM, "OUT", fake_out)
        with pytest.raises(PermissionError, match="INPUTS"):
            SIM.append_to_store(fake_in / "glacier_v2" / "bad", [("CCO", "CCO", np.array([45.0]), np.array([1.0]), 1, "")], glacier_sha256="abc")

    # Warning 3: --set flare_cache=true|1|yes|on rejected; np.bool_ handled cleanly
    for bad_lit in ("true", "1", "yes", "on", "TRUE"):
        with pytest.raises(ValueError, match="flare_cache"):
            CFG.parse_set_override(f"flare_cache={bad_lit}")
    assert FLC.resolve_cache_dir(np.bool_(False)) is None
    with pytest.raises(ValueError, match="flare_cache=True"):
        FLC.resolve_cache_dir(np.bool_(True))

    # Warning 6: caller extra_cache_sig cannot clobber canonical pooling/instrument_override
    cctx = FLS._resolve_flare_cache_ctx(
        ckpt_sha="a" * 64, spectra_path=None, spectra_sha256="b" * 64, molecules=["m0"],
        flare_mode="combined", adduct_weights_table="legacy", pooling="capped",
        cache_dir=tmp_path / "c", shared_cache_dirs=[], instrument_override="Orbitrap",
        extra_cache_sig={"pooling": "weighted-mean", "instrument_override": "QTOF", "custom": 7},
    )
    assert cctx is not None
    assert cctx["meta"]["extra_sig"] == {"custom": 7, "instrument_override": "Orbitrap", "pooling": "capped"}

    # Setup tiny FLARE checkpoints & spectra for Blocker 1 + Warning 5 tests
    ckpt1 = _tiny_flare_checkpoint(tmp_path, "b1_v1.pt", seed=31)
    ckpt2 = _tiny_flare_checkpoint(tmp_path, "b1_v2.pt", seed=32)
    spec_p = tmp_path / "b1_spec.parquet"
    pd.DataFrame([
        {"molecule_id": "m0", "adduct": "[M+H]+", "precursor_mz": 181.05, "collision_energy_ev": [35.0],
         "instrument_type": "timsTOF", "ms2_mzs": [121.03, 138.03], "ms2_normalized_intensities": [1.0, 0.5]},
        {"molecule_id": "m1", "adduct": "[M+H]+", "precursor_mz": 195.09, "collision_energy_ev": [35.0],
         "instrument_type": "timsTOF", "ms2_mzs": [110.07, 138.07], "ms2_normalized_intensities": [0.6, 1.0]},
    ]).to_parquet(spec_p, index=False)
    molecules = ["m0", "m1"]
    spec_dict = IR.read_spectra(spec_p, molecules, ranker_columns=True)
    smis = ["CC(=O)Oc1ccccc1C(=O)O", "O=C(O)c1ccccc1O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "CC(=O)Nc1ccc(O)cc1"]
    mol = np.array([0, 0, 1, 1], dtype=np.int64)
    short = np.arange(4, dtype=np.int64)

    # Warning 5: score_shortlist_multi with cache_dir=False does NOT hash spectra_path
    hashed_paths: list[Path] = []
    orig_fsha = FLS.file_sha256

    def spy_fsha(p):
        hashed_paths.append(Path(p))
        return orig_fsha(p)

    with monkeypatch.context() as mp:
        mp.setattr(FLS, "file_sha256", spy_fsha)
        ref_m = FLS.score_shortlist_multi(
            [ckpt1, ckpt2], mol, short, smis, spec_dict, len(molecules),
            device="cpu", threads=2, processes=1,
            molecules=molecules, spectra_path=spec_p, cache_dir=False, **QUIET,
        )
    assert spec_p not in hashed_paths, f"spectra_path hashed despite cache_dir=False: {hashed_paths}"

    # Blocker 1: simulate main checkout (`INPUTS == OUT`) with a read-only (`0o555`) build/flare/cache containing 2 cached rows!
    main_build = tmp_path / "main_build"
    main_fl_cache = main_build / "flare" / "cache"
    _ = FLS.score_shortlist(
        ckpt1, mol, short[:2], smis[:2], spec_dict, len(molecules),
        device="cpu", threads=2, processes=1,
        molecules=molecules, spectra_path=spec_p, cache_dir=main_fl_cache, shared_cache_dirs=[], **QUIET,
    )
    # Freeze main_fl_cache read-only (0o555 dirs, 0o444 files) just like `paths.py freeze` / `chmod -R a-w`!
    all_nodes = [main_fl_cache, *main_fl_cache.rglob("*")]
    for p_node in sorted(all_nodes, key=lambda x: len(x.parts), reverse=True):
        p_node.chmod(0o444 if p_node.is_file() else 0o555)
    try:
        logs: list[str] = []
        with monkeypatch.context() as mp:
            mp.setattr(FLC, "INPUTS", main_build)
            mp.setattr(FLC, "OUT", main_build)
            mp.setattr(FLC, "DEFAULT_CACHE_DIR", main_fl_cache)
            mp.setattr(FLC, "SHARED_CACHE_DIR", main_fl_cache)
            mp.delenv(SIM.ENV_LOCAL, raising=False)
            mp.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)

            res_ro_main = FLS.score_shortlist(
                ckpt1, mol, short, smis, spec_dict, len(molecules),
                device="cpu", threads=2, processes=1,
                molecules=molecules, spectra_path=spec_p, cache_dir=None, log=logs.append,
            )
        assert res_ro_main["info"]["cache"]["hits"] == 2
        assert res_ro_main["info"]["cache"]["misses"] == 2
        assert res_ro_main["info"]["cache"]["written"] == 0
        assert any("PermissionError" in ln for ln in logs)
        np.testing.assert_allclose(res_ro_main["flare_score"], ref_m[0]["flare_score"], rtol=0.0, atol=1e-6, equal_nan=True)
    finally:
        for p_node in sorted(all_nodes, key=lambda x: len(x.parts)):
            p_node.chmod(0o755 if p_node.is_dir() else 0o644)

    # Blocker 1 contrast: in a worktree (`INPUTS != OUT`), writing into `INPUTS` MUST still raise `ReadOnlyInputsError`!
    with monkeypatch.context() as mp:
        mp.setattr(FLC, "INPUTS", fake_in)
        mp.setattr(FLC, "OUT", fake_out)
        with pytest.raises(FLC.ReadOnlyInputsError, match="INPUTS"):
            FLS.score_shortlist(
                ckpt1, mol, short, smis, spec_dict, len(molecules),
                device="cpu", threads=2, processes=1,
                molecules=molecules, spectra_path=spec_p, cache_dir=fake_in / "flare" / "cache", shared_cache_dirs=[], **QUIET,
            )


def test_audit_m1_local_off_disables_shared_flare_cache_and_m6_corrupt_meta_and_tmp_cleanup(tmp_path, monkeypatch):
    # [M1] PIPELINE_LOCAL_SIMULATIONS=off must disable shared INPUTS/flare/cache even when explicit flare_cache is given
    shared_dir = tmp_path / "shared_flare_cache"
    shared_dir.mkdir()
    monkeypatch.setattr(FLC, "SHARED_CACHE_DIR", shared_dir)
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    monkeypatch.setenv(SIM.ENV_LOCAL, "off")
    assert FLC.default_shared_cache_dirs(tmp_path / "explicit_out_cache") == []
    monkeypatch.delenv(SIM.ENV_LOCAL, raising=False)
    assert FLC.default_shared_cache_dirs(tmp_path / "explicit_out_cache") == [shared_dir]

    # [M6] Corrupt meta.json raises OSError (so _safe_append_flare_cache logs & skips cleanly instead of crashing stage.run)
    meta = FLC.build_meta(
        checkpoint_sha256="a" * 64,
        spectra_sha256="b" * 64,
        flare_mode="combined",
        adduct_weights="legacy",
    )
    bucket = tmp_path / "out_cache" / FLC.cache_key(meta)
    bucket.mkdir(parents=True)
    (bucket / "meta.json").write_text("{corrupt truncated json", encoding="utf-8")
    with pytest.raises(OSError, match="corrupt FLARE cache meta.json"):
        FLC.append_cached(bucket, meta, ["M1"], ["CCO"], [0.5])

    # [M6] Failed parquet write unlinks .parquet.tmp cleanly (no orphan temp file left on disk)
    bucket_ok = tmp_path / "out_cache2" / FLC.cache_key(meta)
    monkeypatch.setattr(pq, "write_table", lambda *a, **kw: (_ for _ in ()).throw(OSError("simulated disk full")))
    with pytest.raises(OSError, match="simulated disk full"):
        FLC.append_cached(bucket_ok, meta, ["M1"], ["CCO"], [0.5])
    assert list(bucket_ok.glob("*.tmp")) == []

    # [M6] Corrupt mz/intensity payload during second read in simulated.store_lookup & iceberg.store_lookup skips cleanly
    from pipeline.iceberg import scorer as ICES
    monkeypatch.undo()
    sim_dir = tmp_path / "sim_corrupt"
    sim_dir.mkdir()
    pq.write_table(
        pa.table({
            "smiles": pa.array(["CCO"], pa.large_string()),
            "mz": pa.array([[100.0]], pa.list_(pa.float64())),
            "intensity": pa.array([[1.0]], pa.list_(pa.float64())),
        }).replace_schema_metadata({
            "glacier_sha256": "g" * 64, "iceberg_sha256": "i" * 64,
            "adduct": "[M+H]+", "energy": "35.0", "instrument": "timsTOF", "max_nodes": "100",
        }),
        sim_dir / "part-0001.parquet",
    )
    monkeypatch.setattr(pq, "read_table", lambda *a, **kw: (_ for _ in ()).throw(pa.ArrowInvalid("corrupt payload page")))
    assert SIM.store_lookup([sim_dir], {"CCO"}, glacier_sha256="g" * 64, adduct="[M+H]+", energy=35.0, instrument="timsTOF", require_sha256=True, **QUIET) == {}
    assert ICES.store_lookup([sim_dir], {"CCO"}, iceberg_sha256="i" * 64, adduct="[M+H]+", energy=35.0, instrument="timsTOF", max_nodes=100, **QUIET) == {}

