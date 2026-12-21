"""Unit and end-to-end tests for Wave 1 stacked integration (--glacier-neg + Kaggle forwarding)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pipeline import run as PIPELINE_RUN
from pipeline import submission as SUBMISSION
from pipeline.formula_rank.stage import sha256
from pipeline.formula_to_isomer import structures as ST
from pipeline.isomer_rank import combiner as CB
from pipeline.isomer_rank import score as SC
from pipeline.isomer_rank import scorers as SR
from pipeline.isomer_rank import simulated as SIM
from pipeline.isomer_rank import stage as IR
from pipeline.isomer_rank import weights as W

ROOT = Path(__file__).resolve().parents[2]


def _write_sim_store(d: Path, sha: str, adduct: str, ev: float, inst: str, smis: list[str], keys: list[str], peaks_by_smi: dict) -> None:
    d.mkdir(parents=True, exist_ok=True)
    t = pa.table({
        "molecule_key": pa.array(keys, pa.string()),
        "smiles": pa.array(smis, pa.string()),
        "glacier_smiles": pa.array(smis, pa.string()),
        "adduct": pa.array([adduct] * len(smis), pa.string()),
        "energy": pa.array([float(ev)] * len(smis), pa.float64()),
        "instrument": pa.array([inst] * len(smis), pa.string()),
        "mz": pa.array([np.array(peaks_by_smi[s][0], np.float32) for s in smis], pa.list_(pa.float32())),
        "intensity": pa.array([np.array(peaks_by_smi[s][1], np.float32) for s in smis], pa.list_(pa.float32())),
        "peaks_merged": pa.array([len(peaks_by_smi[s][0]) for s in smis], pa.int32()),
        "error": pa.array([""] * len(smis), pa.string()),
    }).replace_schema_metadata({"glacier_sha256": sha, "adduct": adduct, "energy": str(float(ev)), "instrument": inst})
    pq.write_table(t, d / "part-00000.parquet")
    (d / "record.json").write_text(json.dumps({
        "contract": "simulations/v1", "checkpoint_sha256": sha, "adduct": adduct, "energy_ev": float(ev), "instrument": inst,
    }))


def _make_tiny_stage_inputs(tmp_path: Path) -> tuple[Path, Path, list[str], list[str]]:
    cand_dir = tmp_path / "cand"
    cand_dir.mkdir()
    spec_path = tmp_path / "spec.parquet"
    smis = ["CCO", "CC(=O)O"]
    keys = [ST.competition_key(s) for s in smis]
    # m_pos: [M+H]+ at 60 eV, peaks at 120, 140
    # m_neg_mh: [M-H]- at 35 eV, native unshifted deprotonated peaks at 110, 150
    # m_neg_fa: [M+CH2O2-H]- at [20, 60] eV (precursor 244.105479 => [M-H]- at 198.1 => cut = 196.6), peaks at 115, 165
    # m_neg_cl: [M+Cl]- at 40 eV (precursor 234.076678 => [M-H]- at 198.1 => cut = 196.6), peaks at 125, 175
    pd.DataFrame([
        {"molecule_id": "m_pos", "spectrum_id": "s1", "adduct": "[M+H]+", "precursor_mz": 200.1,
         "collision_energy_ev": [60.0], "instrument_type": "timsTOF",
         "ms2_mzs": [120.0, 140.0], "ms2_normalized_intensities": [1.0, 0.5]},
        {"molecule_id": "m_neg_mh", "spectrum_id": "s2", "adduct": "[M-H]-", "precursor_mz": 198.1,
         "collision_energy_ev": [35.0], "instrument_type": "timsTOF",
         "ms2_mzs": [110.0, 150.0], "ms2_normalized_intensities": [1.0, 0.5]},
        {"molecule_id": "m_neg_fa", "spectrum_id": "s3", "adduct": "[M+CH2O2-H]-", "precursor_mz": 198.1 + SIM.HCOOH,
         "collision_energy_ev": [20.0, 60.0], "instrument_type": "Orbitrap",
         "ms2_mzs": [115.0, 165.0, 210.0], "ms2_normalized_intensities": [1.0, 0.5, 0.9]},  # 210.0 > cut (196.6) stripped!
        {"molecule_id": "m_neg_cl", "spectrum_id": "s4", "adduct": "[M+Cl]-", "precursor_mz": 198.1 + SIM.CL + SIM.PROTON,
         "collision_energy_ev": [40.0], "instrument_type": "QTOF",
         "ms2_mzs": [125.0, 175.0, 205.0], "ms2_normalized_intensities": [1.0, 0.5, 0.9]},  # 205.0 > cut (196.6) stripped!
    ]).to_parquet(spec_path, index=False)

    cand_rows = []
    for mid in ("m_neg_cl", "m_neg_fa", "m_neg_mh", "m_pos"):
        for i, (k, s) in enumerate(zip(keys, smis)):
            row = {"molecule_id": mid, "formula_key": np.uint64(1), "formula_rank": np.int32(i + 1),
                   "formula_llr": 0.0, "key": k, "smiles": s, "pmid_count": np.int32(0), "patent_count": np.int32(0),
                   "n_taxa": np.int32(0), **{f: False for f in SC.ANNOTATION_FLAGS}}
            row["in_coconut"] = True
            cand_rows.append(row)
    pd.DataFrame(cand_rows).to_parquet(cand_dir / "candidates.parquet", index=False)
    pd.DataFrame([{"molecule_id": m, "status": "ok"} for m in ("m_neg_cl", "m_neg_fa", "m_neg_mh", "m_pos")]).to_parquet(
        cand_dir / "molecules.parquet", index=False
    )
    (cand_dir / "record.json").write_text(json.dumps({"contract": "candidates/v1", "config": {"top": 100}, "input": {"spectra": str(spec_path)}}))
    return cand_dir, spec_path, smis, keys


def test_native_neg_query_spectra_ion_loss_cuts_and_zero_shift(tmp_path: Path) -> None:
    """Native negative routing keeps exact ION_LOSS cuts for formate/chloride and sets shift == 0.0."""
    _, spec_path, _, _ = _make_tiny_stage_inputs(tmp_path)
    mols = ["m_neg_cl", "m_neg_fa", "m_neg_mh", "m_pos"]

    # mh35 mode: all negative adducts map to ([M-H]-, 35 eV, timsTOF) with shift=0.0 and exact ION_LOSS cuts
    sp_mh35, cnt_mh35 = SIM.query_spectra_routed(spec_path, mols, energy_match=True, neg_mode="mh35", neg_instrument="timsTOF")
    assert cnt_mh35["compared_pos"] == 1 and cnt_mh35["compared_neg"] == 3
    for idx in (0, 1, 2):  # m_neg_cl, m_neg_fa, m_neg_mh
        cut, mmz, mw, shift, fam, plan, nad, ninst = sp_mh35[idx][0]
        assert fam == "N" and shift == 0.0
        assert cut == pytest.approx(198.1 - SIM.BELOW_PRECURSOR, abs=1e-6)
        assert mmz.max() < cut  # 205.0 / 210.0 above [M-H]- - 1.5 Da were stripped!
        assert plan == ((35.0, 1.0),) and nad == "[M-H]-" and ninst == "timsTOF"

    # adduct_energy mode with auto instrument: preserves true negative adduct, energy plan, and per-spectrum instrument
    sp_ae, _ = SIM.query_spectra_routed(spec_path, mols, energy_match=True, neg_mode="adduct_energy", neg_instrument="auto")
    # m_neg_cl -> [M+Cl]- at 40 eV QTOF
    assert sp_ae[0][0][5] == ((40.0, 1.0),) and sp_ae[0][0][6] == "[M+Cl]-" and sp_ae[0][0][7] == "QTOF"
    # m_neg_fa -> [M+CH2O2-H]- stepped [20, 60] eV Orbitrap
    assert [e for e, _ in sp_ae[1][0][5]] == [20.0, 60.0] and sp_ae[1][0][6] == "[M+CH2O2-H]-" and sp_ae[1][0][7] == "Orbitrap"
    # m_neg_mh -> [M-H]- at 35 eV timsTOF
    assert sp_ae[2][0][5] == ((35.0, 1.0),) and sp_ae[2][0][6] == "[M-H]-" and sp_ae[2][0][7] == "timsTOF"


def test_stage_native_neg_mh35_and_adduct_energy_full_wave1_stack(tmp_path: Path, monkeypatch) -> None:
    """End-to-end stage.run() with combined --glacier-pos + --glacier-neg (both mh35 and adduct_energy) +
    --glacier-energy-match + --glacier-metric hybrid + --library-mode fragment_max --library-metric entropy."""
    pytest.importorskip("rdkit")
    cand_dir, spec_path, smis, keys = _make_tiny_stage_inputs(tmp_path)

    pos_ckpt = tmp_path / "s3_arm3.pt"
    pos_ckpt.write_bytes(b"fake-s3-arm3")
    pos_sha = sha256(pos_ckpt)
    neg_ckpt = tmp_path / "s2_neg.pt"
    neg_ckpt.write_bytes(b"fake-s2-neg")
    neg_sha = sha256(neg_ckpt)
    rel_sha = W.COMBINER["ranker-glacier"]["glacier_sha256"]

    # Release store gives 0 to all native peaks (ensures neither pos nor neg accidentally reads release!)
    rel_store = tmp_path / "rel_store"
    _write_sim_store(rel_store, rel_sha, "[M+H]+", 35.0, "QTOF", smis, keys, {smis[0]: ([55.0], [1.0]), smis[1]: ([55.0], [1.0])})

    # Positive store: 60 eV timsTOF matches m_pos -> smis[0]
    pos_root = tmp_path / "pos_stores"
    _write_sim_store(pos_root / "timsTOF" / "e60", pos_sha, "[M+H]+", 60.0, "timsTOF", smis, keys,
                     {smis[0]: ([120.0, 140.0], [1.0, 0.5]), smis[1]: ([55.0], [1.0])})

    # Native negative stores:
    neg_root = tmp_path / "neg_stores"
    # mh35: [M-H]- 35 eV timsTOF matches m_neg_mh -> smis[1], m_neg_fa -> smis[0], m_neg_cl -> smis[1]
    _write_sim_store(neg_root / "MH_neg" / "timsTOF" / "e35", neg_sha, "[M-H]-", 35.0, "timsTOF", smis, keys,
                     {smis[0]: ([115.0, 165.0], [1.0, 0.5]), smis[1]: ([110.0, 150.0, 125.0, 175.0], [1.0, 0.5, 1.0, 0.5])})
    # adduct_energy stores (timsTOF): formate 20+60 eV matches smis[1], chloride 40 eV matches smis[0] (opposite of mh35 to prove distinct routing!)
    _write_sim_store(neg_root / "MFormate_neg" / "timsTOF" / "e20", neg_sha, "[M+CH2O2-H]-", 20.0, "timsTOF", smis, keys,
                     {smis[0]: ([55.0], [1.0]), smis[1]: ([115.0], [1.0])})
    _write_sim_store(neg_root / "MFormate_neg" / "timsTOF" / "e60", neg_sha, "[M+CH2O2-H]-", 60.0, "timsTOF", smis, keys,
                     {smis[0]: ([55.0], [1.0]), smis[1]: ([165.0], [1.0])})
    _write_sim_store(neg_root / "MCl_neg" / "timsTOF" / "e40", neg_sha, "[M+Cl]-", 40.0, "timsTOF", smis, keys,
                     {smis[0]: ([125.0, 175.0], [1.0, 0.5]), smis[1]: ([55.0], [1.0])})

    monkeypatch.setattr(SR, "ranker_cosine", lambda *a, **k: (
        np.zeros(8, np.float64), np.zeros(4, bool), {"model": "stub", "ranker_sha256": "0" * 64, "seconds": 0.0},
    ))
    # Do NOT monkeypatch CB.needs: verify combiner.needs() allows missing glacier_msg.ckpt when BOTH pos & neg checkpoints exist!
    monkeypatch.setattr("pipeline.glacier.CHECKPOINT", tmp_path / "nonexistent_release.ckpt")

    # 1. Combined Wave 1 stack with neg_mode="mh35"
    neg_cache_dir = tmp_path / "neg_cache"
    rec_mh35 = IR.run(
        cand_dir, spec_path, tmp_path / "out_mh35", reference=None, weights="ranker-glacier",
        simulations=[], simulation_cache=False, processes=1, log=lambda *a: None,
        glacier_pos_checkpoint=pos_ckpt, glacier_pos_simulations=[pos_root], glacier_pos_instrument="timsTOF",
        glacier_neg_checkpoint=neg_ckpt, glacier_neg_simulations=[neg_root], glacier_neg_instrument="timsTOF",
        glacier_neg_cache=neg_cache_dir, glacier_neg_mode="mh35",
        glacier_energy_match=True, glacier_metric="hybrid",
        library_mode="fragment_max", library_metric="entropy",
    )
    sim_cfg = rec_mh35["config"]["simulated"]
    assert sim_cfg["routed"] is True and sim_cfg["neg_native"] is True
    assert sim_cfg["neg_checkpoint"] == str(neg_ckpt.resolve())
    assert sim_cfg["neg_glacier_sha256"] == neg_sha
    assert sim_cfg["neg_instrument"] == "timsTOF" and sim_cfg["neg_mode"] == "mh35"
    assert sim_cfg["neg_stores"] == [str(neg_root)] and sim_cfg["neg_cache"] == str(neg_cache_dir)
    assert sim_cfg["glacier"] is None  # base checkpoint never touched
    assert "zero shift" in sim_cfg["rule"]
    assert rec_mh35["input"]["simulations"]["neg_checkpoint"] == str(neg_ckpt.resolve())
    assert rec_mh35["input"]["simulations"]["neg_mode"] == "mh35"

    df_mh35 = pd.read_parquet(tmp_path / "out_mh35" / "ranked.parquet")
    top = {r.molecule_id: (r.key, float(r.simulated)) for r in df_mh35[df_mh35["rank"] == 1].itertuples()}
    c_val = W.COMBINER["ranker-glacier"]["c"]
    assert top["m_pos"][0] == keys[0] and top["m_pos"][1] == pytest.approx(c_val, abs=1e-6)
    assert top["m_neg_mh"][0] == keys[1] and top["m_neg_mh"][1] > 0.45 * c_val
    assert top["m_neg_fa"][0] == keys[0] and top["m_neg_fa"][1] == pytest.approx(c_val, abs=1e-6)
    assert top["m_neg_cl"][0] == keys[1] and top["m_neg_cl"][1] > 0.45 * c_val

    # 2. Combined Wave 1 stack with neg_mode="adduct_energy" (steers formate to smis[1] via 20+60 merge & chloride to smis[0] via 40 eV!)
    rec_ae = IR.run(
        cand_dir, spec_path, tmp_path / "out_ae", reference=None, weights="ranker-glacier",
        simulations=[], simulation_cache=False, processes=1, log=lambda *a: None,
        glacier_pos_checkpoint=pos_ckpt, glacier_pos_simulations=[pos_root], glacier_pos_instrument="timsTOF",
        glacier_neg_checkpoint=neg_ckpt, glacier_neg_simulations=[neg_root], glacier_neg_instrument="timsTOF",
        glacier_neg_mode="adduct_energy", glacier_energy_match=True, glacier_metric="hybrid",
    )
    assert rec_ae["config"]["simulated"]["neg_mode"] == "adduct_energy"
    df_ae = pd.read_parquet(tmp_path / "out_ae" / "ranked.parquet")
    top_ae = {r.molecule_id: (r.key, float(r.simulated)) for r in df_ae[df_ae["rank"] == 1].itertuples()}
    assert top_ae["m_pos"][0] == keys[0] and top_ae["m_pos"][1] == pytest.approx(c_val, abs=1e-6)
    assert top_ae["m_neg_mh"][0] == keys[1]
    assert top_ae["m_neg_fa"][0] == keys[1] and top_ae["m_neg_fa"][1] > 0.5 * c_val
    assert top_ae["m_neg_cl"][0] == keys[0] and top_ae["m_neg_cl"][1] == pytest.approx(c_val, abs=1e-6)

    # 3. Default 0.425 legacy & pos-only routed runs stay 100% invariant
    rec_pos_only = IR.run(
        cand_dir, spec_path, tmp_path / "out_posonly", reference=None, weights="ranker-glacier",
        simulations=[rel_store], simulation_cache=False, processes=1, log=lambda *a: None,
        glacier_pos_checkpoint=pos_ckpt, glacier_pos_simulations=[pos_root], glacier_energy_match=True,
    )
    assert rec_pos_only["config"]["simulated"]["neg_native"] is False
    assert rec_pos_only["config"]["simulated"]["neg_mode"] == "legacy_shift"
    assert "-2 protons" in rec_pos_only["config"]["simulated"]["rule"]


@pytest.mark.slow
def test_native_neg_fork_and_spawn_multiprocessing_parity(monkeypatch) -> None:
    """routed_cosines with native neg_sims_by_key (>1000 rows) matches single-process for both fork and CUDA spawn."""
    c_pos = SIM.comparable(np.array([120.0, 140.0]), np.array([1.0, 0.5]), 200.1, "[M+H]+")
    c_neg_fa = SIM.comparable(np.array([115.0, 165.0]), np.array([1.0, 0.5]), 198.1 + SIM.HCOOH, "[M+CH2O2-H]-")
    spectra = {
        0: [(*c_pos, "H", ((60.0, 1.0),), None, None)],
        1: [(c_neg_fa[0], c_neg_fa[1], c_neg_fa[2], 0.0, "N", ((20.0, 0.6), (60.0, 0.4)), "[M+CH2O2-H]-", "timsTOF")],
    }
    pos_sims = {60.0: {"CCO": (np.array([120.0, 140.0]), np.array([1.0, 0.5])), "CCC": (np.array([80.0]), np.array([1.0]))}}
    neg_by_key = {
        ("[M+CH2O2-H]-", 20.0, "timsTOF"): {"CCO": (np.array([115.0]), np.array([1.0])), "CCC": (np.array([70.0]), np.array([1.0]))},
        ("[M+CH2O2-H]-", 60.0, "timsTOF"): {"CCO": (np.array([165.0]), np.array([1.0])), "CCC": (np.array([70.0]), np.array([1.0]))},
    }
    n = 1050
    mol = np.array([i % 2 for i in range(n)], np.int64)
    smi = np.array(["CCO" if (i % 3) else "CCC" for i in range(n)], object)

    ref = SIM.routed_cosines(mol, smi, spectra, pos_sims, {}, processes=1, metric="hybrid", neg_sims_by_key=neg_by_key)
    monkeypatch.setattr(SIM, "_cuda_initialized", lambda: False)
    fork_out = SIM.routed_cosines(mol, smi, spectra, pos_sims, {}, processes=2, metric="hybrid", neg_sims_by_key=neg_by_key)
    assert np.allclose(fork_out, ref, atol=1e-12, rtol=0.0)

    monkeypatch.setattr(SIM, "_cuda_initialized", lambda: True)
    spawn_out = SIM.routed_cosines(mol, smi, spectra, pos_sims, {}, processes=2, metric="hybrid", neg_sims_by_key=neg_by_key)
    assert np.allclose(spawn_out, ref, atol=1e-12, rtol=0.0)


def test_stage_neg_upfront_validation(tmp_path: Path) -> None:
    """Reject invalid glacier_neg_* args, missing checkpoint, orphan neg options, and formula-only weight set."""
    cand_dir, spec_path, _, _ = _make_tiny_stage_inputs(tmp_path)
    neg_ckpt = tmp_path / "neg.pt"
    neg_ckpt.write_bytes(b"neg")

    with pytest.raises(ValueError, match="glacier_neg_mode"):
        IR.run(cand_dir, spec_path, tmp_path / "v1", reference=None, glacier_neg_mode="bogus")
    with pytest.raises(ValueError, match="glacier_neg_instrument"):
        IR.run(cand_dir, spec_path, tmp_path / "v2", reference=None, glacier_neg_instrument="OrbitrapXL")
    with pytest.raises(FileNotFoundError, match="negative GLACIER checkpoint"):
        IR.run(cand_dir, spec_path, tmp_path / "v3", reference=None, glacier_neg_checkpoint=tmp_path / "missing_neg.pt")
    with pytest.raises(ValueError, match="require glacier_neg_checkpoint or glacier_neg_simulations"):
        IR.run(cand_dir, spec_path, tmp_path / "v4", reference=None, glacier_neg_mode="adduct_energy")
    with pytest.raises(ValueError, match="require glacier_neg_checkpoint or glacier_neg_simulations"):
        IR.run(cand_dir, spec_path, tmp_path / "v5", reference=None, glacier_neg_instrument="Orbitrap")
    with pytest.raises(ValueError, match="glacier_neg_cache requires"):
        IR.run(cand_dir, spec_path, tmp_path / "v6", reference=None, glacier_neg_cache=tmp_path / "nc")
    with pytest.raises(ValueError, match="routed GLACIER options require"):
        IR.run(cand_dir, spec_path, tmp_path / "v7", reference=None, weights="formula-only", glacier_neg_checkpoint=neg_ckpt)


def test_cli_and_kaggle_forwarding_run_submission_notebook(tmp_path: Path, monkeypatch) -> None:
    """Verify opt-in Wave 1 flags forward cleanly through run.py, submission.py, and deploy/notebook.py."""
    cli_flags = [
        "--set", "glacier_pos_checkpoint=/tmp/s3.pt",
        "--set", "glacier_pos_simulations=/tmp/ps1,/tmp/ps2",
        "--set", "glacier_pos_instrument=Orbitrap",
        "--set", "glacier_pos_cache=/tmp/pc",
        "--set", "glacier_neg_checkpoint=/tmp/s2neg.pt",
        "--set", "glacier_neg_simulations=/tmp/ns1",
        "--set", "glacier_neg_instrument=auto",
        "--set", "glacier_neg_cache=/tmp/nc",
        "--set", "glacier_neg_mode=adduct_energy",
        "--set", "glacier_energy_match=true",
        "--set", "glacier_null_energy=merge204060",
        "--set", "glacier_merge_mode=equal",
        "--set", "glacier_metric=hybrid",
        "--set", "glacier_metric_scope=pos_only",
        "--set", "glacier_entropy_weight=0.4",
        "--set", "library_mode=fragment_max",
        "--set", "library_metric=cosine",
        "--set", "library_cross_adduct=false",
        "--set", "library_min_matched=3",
        "--set", "library_tie_band=0.02",
    ]
    expected = {
        "glacier_pos_checkpoint": "/tmp/s3.pt",
        "glacier_pos_simulations": ["/tmp/ps1", "/tmp/ps2"],
        "glacier_pos_instrument": "Orbitrap",
        "glacier_pos_cache": "/tmp/pc",
        "glacier_neg_checkpoint": "/tmp/s2neg.pt",
        "glacier_neg_simulations": ["/tmp/ns1"],
        "glacier_neg_instrument": "auto",
        "glacier_neg_cache": "/tmp/nc",
        "glacier_neg_mode": "adduct_energy",
        "glacier_energy_match": True,
        "glacier_null_energy": "merge204060",
        "glacier_merge_mode": "equal",
        "glacier_metric": "hybrid",
        "glacier_metric_scope": "pos_only",
        "glacier_entropy_weight": 0.4,
        "library_mode": "fragment_max",
        "library_metric": "cosine",
        "library_cross_adduct": False,
        "library_min_matched": 3,
        "library_tie_band": 0.02,
    }

    # 1. pipeline/run.py CLI -> run()
    got_run: dict = {}
    monkeypatch.setattr(PIPELINE_RUN, "run", lambda *a, **kw: got_run.update(kw) or {})
    monkeypatch.setattr("sys.argv", ["run.py", "--spectra", "/tmp/s.parquet", "--out", "/tmp/o", "--spectra-state", "raw", *cli_flags])
    PIPELINE_RUN.main()
    for k, v in expected.items():
        assert got_run[k] == pytest.approx(v) if isinstance(v, float) else got_run[k] == v

    # 2. pipeline/submission.py CLI -> submission.run()
    got_sub: dict = {}
    monkeypatch.setattr(SUBMISSION, "run", lambda *a, **kw: got_sub.update(kw) or Path("/tmp/o/submission.csv"))
    monkeypatch.setattr("sys.argv", ["submission.py", "--spectra", "/tmp/s.parquet", "--out", "/tmp/o", *cli_flags])
    SUBMISSION.main()
    for k, v in expected.items():
        assert got_sub[k] == pytest.approx(v) if isinstance(v, float) else got_sub[k] == v

    # 3. pipeline/deploy/notebook.py stack_options(): defaults -> {}, opt-in -> exact forwarded kwargs
    spec = importlib.util.spec_from_file_location("kaggle_notebook_w1", ROOT / "pipeline" / "deploy" / "notebook.py")
    nb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nb)
    assert nb.stack_options() == {}

    monkeypatch.setattr(nb, "GLACIER_POS", "s3_arm3.pt")
    monkeypatch.setattr(nb, "GLACIER_NEG", "s2_neg.pt")
    monkeypatch.setattr(nb, "GLACIER_NEG_MODE", "adduct_energy")
    monkeypatch.setattr(nb, "GLACIER_ENERGY_MATCH", True)
    monkeypatch.setattr(nb, "GLACIER_METRIC", "hybrid")
    monkeypatch.setattr(nb, "LIBRARY_MODE", "fragment_max")
    monkeypatch.setattr(nb, "LIBRARY_METRIC", "entropy")
    opts = nb.stack_options(
        one_fn=lambda name: Path(f"/kaggle/input/ds/{name}"),
        copy_fn=lambda src, tag: Path(f"/tmp/{tag}/{src.name}"),
    )
    assert opts == {
        "glacier_pos_checkpoint": Path("/tmp/glacier_pos/s3_arm3.pt"),
        "glacier_neg_checkpoint": Path("/tmp/glacier_neg/s2_neg.pt"),
        "glacier_neg_mode": "adduct_energy",
        "glacier_energy_match": True,
        "glacier_metric": "hybrid",
        "library_mode": "fragment_max",
    }


def _load_kaggle_upload_mod(name: str = "wave1_kaggle_upload"):
    spec = importlib.util.spec_from_file_location(name, ROOT / "pipeline" / "deploy" / "kaggle_upload.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_kaggle_upload_wave1_bundling_patching_and_default_invariance(tmp_path: Path, monkeypatch) -> None:
    """kaggle_upload.py bundles --glacier-pos-file/--glacier-neg-file (+ optional --omit-legacy-glacier),
    patches all 16 Wave 1 notebook.py constants cleanly, preserves 100% default invariance, and imports no pipeline.*
    beyond pipeline.paths."""
    import re
    import subprocess
    import sys

    K = _load_kaggle_upload_mod()

    # 1. Import hygiene invariant (stdlib-only pipeline.paths and pipeline.config only)
    src = (ROOT / "pipeline" / "deploy" / "kaggle_upload.py").read_text()
    assert not re.search(r"^\s*(from|import)\s+pipeline\b(?!\.(?:paths|config)\b)", src, re.M)

    # 2. Default notebook_source is 100% byte-identical to raw notebook.py when no Wave 1 options are set
    raw_nb = (ROOT / "pipeline" / "deploy" / "notebook.py").read_text()
    assert K.notebook_source(None) == raw_nb
    assert K.notebook_source(None, stack_options={}) == raw_nb
    assert K.notebook_source(None, stack_options={"glacier_metric": "cosine", "library_mode": "legacy"}) == raw_nb
    assert K.notebook_source("formula-only") == K.notebook_source("formula-only", stack_options={})

    # 3. Patching all non-default Wave 1 constants produces valid Python with exact notebook.stack_options()
    patched = K.notebook_source(
        "ranker-glacier",
        stack_options={
            "glacier_pos": "s3_arm3.pt",
            "glacier_pos_instrument": "Orbitrap",
            "glacier_neg": "s2_neg.pt",
            "glacier_neg_instrument": "auto",
            "glacier_neg_mode": "adduct_energy",
            "glacier_energy_match": True,
            "glacier_null_energy": "merge204060",
            "glacier_merge_mode": "equal",
            "glacier_metric": "hybrid",
            "glacier_metric_scope": "pos_only",
            "glacier_entropy_weight": 0.4,
            "library_mode": "fragment_max",
            "library_metric": "cosine",
            "library_cross_adduct": False,
            "library_min_matched": 3,
            "library_tie_band": 0.02,
        },
    )
    ns: dict = {}
    exec(compile(patched, "patched_notebook.py", "exec"), ns)
    assert ns["WEIGHTS"] == "ranker-glacier"
    assert ns["GLACIER_POS"] == "s3_arm3.pt"
    assert ns["GLACIER_NEG"] == "s2_neg.pt"
    opts = ns["stack_options"](
        one_fn=lambda name: Path(f"/kaggle/input/ds/{name}"),
        copy_fn=lambda p, tag: Path(f"/tmp/{tag}/{p.name}"),
    )
    assert opts == {
        "glacier_pos_checkpoint": Path("/tmp/glacier_pos/s3_arm3.pt"),
        "glacier_neg_checkpoint": Path("/tmp/glacier_neg/s2_neg.pt"),
        "glacier_pos_instrument": "Orbitrap",
        "glacier_neg_instrument": "auto",
        "glacier_neg_mode": "adduct_energy",
        "glacier_energy_match": True,
        "glacier_null_energy": "merge204060",
        "glacier_merge_mode": "equal",
        "glacier_metric": "hybrid",
        "glacier_metric_scope": "pos_only",
        "glacier_entropy_weight": 0.4,
        "library_mode": "fragment_max",
        "library_metric": "cosine",
        "library_cross_adduct": False,
        "library_min_matched": 3,
        "library_tie_band": 0.02,
    }

    # 4. Validation errors on bad stack options (including cross-flag & glob/reserved checks)
    for bad in (
        {"glacier_neg_mode": "adduct_energy"},  # missing glacier_neg
        {"glacier_pos_instrument": "Orbitrap"},  # missing glacier_pos
        {"glacier_pos": "../evil.pt"},
        {"glacier_pos": "s3_*.pt"},  # glob metacharacter
        {"glacier_neg": "s2?[0].pt"},  # glob metacharacter
        {"glacier_entropy_weight": 1.5},
        {"glacier_entropy_weight": 0.4},  # requires glacier_metric=hybrid
        {"glacier_metric_scope": "pos_only"},  # requires glacier_metric != cosine
        {"glacier_null_energy": "merge204060"},  # requires glacier_energy_match
        {"glacier_merge_mode": "equal"},  # requires glacier_energy_match or adduct_energy
        {"library_min_matched": -1},
        {"library_min_matched": 3},  # requires library_mode=fragment_max
        {"library_metric": "cosine"},  # requires library_mode=fragment_max
        {"library_cross_adduct": False},  # requires library_mode=fragment_max
        {"library_tie_band": -0.1},
        {"library_tie_band": 0.02},  # requires library_mode=fragment_max
        {"unknown_key": True},
    ):
        with pytest.raises(SystemExit):
            K.validate_stack_options(bad)
    with pytest.raises(SystemExit, match="weight set with GLACIER"):
        K.validate_stack_options({"glacier_pos": "s3_arm3.pt"}, K.notebook_set("formula-only"))

    # 5. ranker_dir bundling + default invariance + --omit-legacy-glacier + collision checks
    rsrc = tmp_path / "ranker_src"
    rsrc.mkdir()
    ckpt_name = K.checkpoint_name()
    ckpt = rsrc / ckpt_name
    ckpt.write_bytes(b"ranker-bytes")
    (rsrc / K.record_name(ckpt_name)).write_text(json.dumps({"copy": {"sha256": K.sha256(ckpt)}}))
    wheel = tmp_path / "rdkit-2026.3.3-cp312-cp312-manylinux_2_28_x86_64.whl"
    wheel.write_bytes(b"wheel-bytes")
    legacy_g = tmp_path / "glacier_msg.ckpt"
    legacy_g.write_bytes(b"legacy-glacier")
    pos_src = tmp_path / "s3" / "best.pt"
    pos_src.parent.mkdir()
    pos_src.write_bytes(b"s3-arm3-bytes")
    neg_src = tmp_path / "s2neg" / "best.pt"
    neg_src.parent.mkdir()
    neg_src.write_bytes(b"s2-neg-bytes")

    monkeypatch.setattr(K, "RANKER", rsrc)
    monkeypatch.setattr(K, "RANKER_DATASET", tmp_path / "ranker_out")
    monkeypatch.setattr(K, "glacier_files", lambda: {"glacier_msg.ckpt": legacy_g})
    monkeypatch.setattr(K, "wheels", lambda: [wheel])
    monkeypatch.setattr(K, "git_commit", lambda: "deadbeef")

    out_default = K.ranker_dir(weights="ranker")
    manifest_default = json.loads((out_default / "ranker_manifest.json").read_text())
    assert sorted(manifest_default["files"]) == sorted([ckpt_name, "ranker_record.json", "glacier_msg.ckpt", wheel.name])

    # Default dest names when both source files are named best.pt (no collision!)
    out_bundled = K.ranker_dir(weights="ranker", glacier_pos_file=str(pos_src), glacier_neg_file=str(neg_src))
    m_bundled = json.loads((out_bundled / "ranker_manifest.json").read_text())
    assert (out_bundled / "glacier_pos.pt").read_bytes() == b"s3-arm3-bytes"
    assert not (out_bundled / "glacier_pos.pt").is_symlink()
    assert (out_bundled / "glacier_neg.pt").read_bytes() == b"s2-neg-bytes"
    assert m_bundled["files"]["glacier_pos.pt"]["sha256"] == K.sha256(pos_src)
    assert m_bundled["files"]["glacier_neg.pt"]["sha256"] == K.sha256(neg_src)
    assert "glacier_msg.ckpt" in m_bundled["files"]

    # Custom PATH:DEST_NAME + omit_legacy_glacier
    out_omit = K.ranker_dir(
        weights="ranker",
        glacier_pos_file=f"{pos_src}:s3_arm3.pt",
        glacier_neg_file=f"{neg_src}:s2_neg.pt",
        omit_legacy_glacier=True,
    )
    m_omit = json.loads((out_omit / "ranker_manifest.json").read_text())
    assert "s3_arm3.pt" in m_omit["files"] and "s2_neg.pt" in m_omit["files"]
    assert "glacier_msg.ckpt" not in m_omit["files"] and not (out_omit / "glacier_msg.ckpt").exists()

    with pytest.raises(SystemExit, match="requires both"):
        K.ranker_dir(weights="ranker", glacier_pos_file=str(pos_src), omit_legacy_glacier=True)
    with pytest.raises(SystemExit, match="collides"):
        K.ranker_dir(weights="ranker", glacier_pos_file=f"{pos_src}:dup.pt", glacier_neg_file=f"{neg_src}:dup.pt")
    with pytest.raises(SystemExit, match="reserved"):
        K.ranker_dir(
            weights="ranker", glacier_pos_file=f"{pos_src}:glacier_msg.ckpt",
            glacier_neg_file=f"{neg_src}:s2_neg.pt", omit_legacy_glacier=True,
        )
    with pytest.raises(SystemExit, match="missing"):
        K.ranker_dir(weights="ranker", glacier_pos_file=str(tmp_path / "nope.pt"))

    # 6. CLI `notebook` writes patched notebook.ipynb & kernel-metadata.json with enable_gpu=True
    monkeypatch.setattr(K, "NOTEBOOK", tmp_path / "nb_out")
    monkeypatch.setattr(K, "kaggle_user", lambda: "alice")
    monkeypatch.setattr(K, "sh", lambda *a, check=True: subprocess.CompletedProcess(a, 0, stdout="complete\n", stderr=""))
    monkeypatch.setattr(
        sys, "argv",
        [
            "kaggle_upload.py", "notebook", "--weights", "ranker-glacier", "--gpu",
            "--set", "glacier_pos=s3_arm3.pt", "--set", "glacier_neg=s2_neg.pt",
            "--set", "glacier_neg_mode=adduct_energy", "--set", "glacier_energy_match=true",
            "--set", "glacier_null_energy=merge204060", "--set", "glacier_metric=hybrid",
            "--set", "library_mode=fragment_max", "--set", "library_metric=entropy",
        ],
    )
    K.main()
    meta = json.loads((tmp_path / "nb_out" / "kernel-metadata.json").read_text())
    assert meta["enable_gpu"] is True
    nb_src = json.loads((tmp_path / "nb_out" / "notebook.ipynb").read_text())["cells"][0]["source"]
    assert "GLACIER_POS = 's3_arm3.pt'" in nb_src
    assert "GLACIER_NEG = 's2_neg.pt'" in nb_src
    assert "GLACIER_NEG_MODE = 'adduct_energy'" in nb_src
    assert "GLACIER_ENERGY_MATCH = True" in nb_src
    assert "GLACIER_NULL_ENERGY = 'merge204060'" in nb_src
    assert "GLACIER_METRIC = 'hybrid'" in nb_src
    assert "LIBRARY_MODE = 'fragment_max'" in nb_src


def test_cuda_pre_gpu_safety_guards_ferrocene_and_tiny_molecules(monkeypatch) -> None:
    """Pre-GPU guards filter high-degree organometallics (degree >= 8, e.g. ferrocene), <3-atom and 0-bond structures
    cleanly BEFORE CUDA so a device-side assert can never poison the GPU context, while keeping valid organic and
    zero-H negative molecules intact (Mode 1 [F]-. requires 0 H; Mode 0 [F-H]- is masked safely per fragment)."""
    pytest.importorskip("rdkit")
    import torch
    import pipeline.glacier as G
    from pipeline.glacier import timstof as T

    ferrocene_deg10 = "C12C3C4C5C1[Fe]23456789C1C6C7C8C91"
    fe_deg8 = "C[Fe](C)(C)(C)(C)(C)(C)C"
    ccl4 = "ClC(Cl)(Cl)Cl"
    c6cl6 = "Clc1c(Cl)c(Cl)c(Cl)c(Cl)c1Cl"
    aspirin = "CC(=O)Oc1ccccc1C(=O)O"

    # 1. simulable_smiles checks
    for bad in (ferrocene_deg10, fe_deg8, "C", "CC", "C.C", "C.C.C", "[H][H]", "not a smiles"):
        assert T.simulable_smiles(bad, "[M+H]+") is None
        assert T.simulable_smiles(bad, "[M-H]-") is None

    # Zero-H molecules are safe on GPU in BOTH positive and negative adducts (Mode 1 radical anions [F]-.)
    for zh in (ccl4, c6cl6):
        assert T.simulable_smiles(zh, "[M+H]+") is not None
        for neg_ad in ("[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-", "[M-H2O-H]-"):
            assert T.simulable_smiles(zh, neg_ad) is not None

    # Valid organic molecules pass both positive and negative adducts
    for ok in ("CCO", aspirin):
        assert T.simulable_smiles(ok, "[M+H]+") is not None
        assert T.simulable_smiles(ok, "[M-H]-") is not None
        assert T.simulable_smiles(ok, "[M+CH2O2-H]-") is not None

    # 2. validate_batch_indices catches out-of-range degree on CPU BEFORE to_device()
    class _StubEnc:
        class _GNF:
            degree_encoder = torch.nn.Embedding(8, 4)

        class _GAB:
            spatial_pos_encoder = torch.nn.Embedding(1025, 2)

        graph_node_feature = _GNF()
        graph_attn_bias = _GAB()

    class _StubModel:
        root_module = _StubEnc()
        own_encoder = False
        adduct_embedder = torch.zeros(14, 2)
        instrument_embedder = torch.zeros(4, 2)
        inten_instruments = ("Orbitrap", "QTOF", "timsTOF")

    f_deg8 = T.features_of(fe_deg8)
    b_deg8 = T.prepare([f_deg8], [35.0], ["[M+H]+"], ["timsTOF"])
    with pytest.raises(ValueError, match="degree index out of range"):
        T.validate_batch_indices(b_deg8, _StubModel())

    f_ok = T.features_of("CCO")
    b_ok = T.prepare([f_ok], [35.0], ["[M+H]+"], ["timsTOF"])
    T.validate_batch_indices(b_ok, _StubModel())  # passes cleanly

    # 3. _simulate_gpu_buckets NEVER passes ferrocene, deg>=8, C, CC, or C.C.C to the GPU model!
    seen_gpu: list[str] = []

    class _Sim:
        def __init__(self, s):
            self.smiles = s
            self.mz = np.array([100.0, 120.0])
            self.intensity = np.array([0.9, 0.4])

    def fake_sim_ts(model, smis, energies, adduct, instrument, batch_size=1, device="cpu"):
        seen_gpu.extend(smis)
        return [_Sim(s) for s in smis]

    monkeypatch.setattr(T, "simulate_timstof", fake_sim_ts)
    monkeypatch.setattr(G, "simulate", fake_sim_ts)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    inputs = [aspirin, ferrocene_deg10, fe_deg8, ccl4, "C", "CC", "C.C.C"]
    rows_neg = SIM._simulate_gpu_buckets(
        _StubModel(), inputs, device="cuda:0", batch_size=16, adduct="[M-H]-", energy=35.0, instrument="timsTOF", is_timstof=True,
    )
    assert set(seen_gpu) == {aspirin, ccl4}  # ferrocene, deg>=8, C, CC, C.C.C blocked; valid 0-H negative kept!
    by_s = {r[0]: r for r in rows_neg}
    assert len(by_s[aspirin][2]) == 2 and by_s[aspirin][5] == ""
    assert len(by_s[ccl4][2]) == 2 and by_s[ccl4][5] == ""
    for filtered in (ferrocene_deg10, fe_deg8, "C", "CC", "C.C.C"):
        assert len(by_s[filtered][2]) == 0 and by_s[filtered][5] == ""

    # Legacy CheckpointGLACIER GPU path also filters ferrocene / deg>=8 / tiny molecules cleanly
    seen_gpu.clear()
    rows_pos = SIM._simulate_gpu_buckets(
        _StubModel(), inputs, device="cuda:0", batch_size=16, adduct="[M+H]+", energy=35.0, instrument="QTOF", is_timstof=False,
    )
    assert set(seen_gpu) == {aspirin, ccl4}
    by_p = {r[0]: r for r in rows_pos}
    assert len(by_p[ferrocene_deg10][2]) == 0 and by_p[ferrocene_deg10][5] == ""
    assert len(by_p[fe_deg8][2]) == 0 and by_p[fe_deg8][5] == ""

    # 4. End-to-end real checkpoint guard test on CPU (skipped if checkpoints absent)
    monkeypatch.undo()
    from pipeline.paths import INPUTS

    s3_ckpt = INPUTS / "glacier" / "s3_arm3.pt"
    neg_ckpt = INPUTS / "glacier" / "s2_neg.pt"
    if s3_ckpt.exists() and neg_ckpt.exists():
        m_pos = T.load_checkpoint(s3_ckpt, threads=2, device="cpu")
        res_p = T.simulate_timstof(m_pos, [aspirin, ferrocene_deg10, fe_deg8, "C", "C.C.C"], [35.0] * 5, "[M+H]+", "timsTOF", batch_size=5)
        assert res_p[0] is not None and len(res_p[0].mz) > 0
        assert all(x is None for x in res_p[1:])
        m_neg = T.load_checkpoint(neg_ckpt, threads=2, device="cpu")
        res_n = T.simulate_timstof(m_neg, [aspirin, ccl4, ferrocene_deg10, "C", "C.C.C"], [35.0] * 5, "[M-H]-", "timsTOF", batch_size=5)
        assert res_n[0] is not None and len(res_n[0].mz) > 0
        assert res_n[1] is not None  # 0-H molecule simulates safely without crashing!
        assert all(x is None for x in res_n[2:])


def test_adduct_energy_null_ce_stays_35ev_under_merge204060(tmp_path: Path) -> None:
    """Negative adduct_energy ALWAYS maps null CEs to 35 eV even when positive uses merge204060."""
    spec_path = tmp_path / "null_ce.parquet"
    pd.DataFrame([
        {"molecule_id": "m_pos_null", "spectrum_id": "s1", "adduct": "[M+H]+", "precursor_mz": 200.1,
         "collision_energy_ev": None, "instrument_type": "timsTOF",
         "ms2_mzs": [120.0, 140.0], "ms2_normalized_intensities": [1.0, 0.5]},
        {"molecule_id": "m_neg_null", "spectrum_id": "s2", "adduct": "[M-H]-", "precursor_mz": 198.1,
         "collision_energy_ev": None, "instrument_type": "timsTOF",
         "ms2_mzs": [110.0, 150.0], "ms2_normalized_intensities": [1.0, 0.5]},
    ]).to_parquet(spec_path, index=False)

    sp, _ = SIM.query_spectra_routed(
        spec_path, ["m_neg_null", "m_pos_null"], energy_match=True, null_policy="merge204060",
        neg_mode="adduct_energy", neg_instrument="timsTOF",
    )
    # Positive null CE uses merge204060 (3 energies)
    assert [e for e, _ in sp[1][0][5]] == [20.0, 40.0, 60.0]
    # Negative null CE stays fixed 35 eV (matches evaluated Wave 1 winner!)
    assert sp[0][0][5] == ((35.0, 1.0),) and sp[0][0][6] == "[M-H]-"


def test_stage_validation_edge_cases_and_neg_branches(tmp_path: Path, monkeypatch) -> None:
    """Covers empty simulation lists, glacier_pos_instrument validation, store-only combiner.needs(),
    neg-only routing, neg-cache write/reload, store-only missing error, and stage CLI parsing."""
    pytest.importorskip("rdkit")
    cand_dir, spec_path, smis, keys = _make_tiny_stage_inputs(tmp_path)
    pos_ckpt = tmp_path / "pos.pt"
    pos_ckpt.write_bytes(b"pos")
    neg_ckpt = tmp_path / "neg.pt"
    neg_ckpt.write_bytes(b"neg")
    neg_sha = sha256(neg_ckpt)
    rel_sha = W.COMBINER["ranker-glacier"]["glacier_sha256"]

    # 1. New upfront validation checks
    with pytest.raises(ValueError, match="glacier_neg_simulations must not be empty"):
        IR.run(cand_dir, spec_path, tmp_path / "e1", reference=None, glacier_neg_simulations=[])
    with pytest.raises(ValueError, match="glacier_pos_simulations must not be empty"):
        IR.run(cand_dir, spec_path, tmp_path / "e2", reference=None, glacier_pos_simulations=[])
    with pytest.raises(ValueError, match="glacier_pos_instrument"):
        IR.run(cand_dir, spec_path, tmp_path / "e3", reference=None, glacier_pos_checkpoint=pos_ckpt, glacier_pos_instrument="bogus")
    with pytest.raises(ValueError, match="glacier_pos_instrument"):
        IR.run(cand_dir, spec_path, tmp_path / "e4", reference=None, glacier_pos_instrument="Orbitrap")
    with pytest.raises(ValueError, match="glacier_null_energy"):
        IR.run(
            cand_dir, spec_path, tmp_path / "e5", reference=None,
            glacier_neg_checkpoint=neg_ckpt, glacier_neg_mode="adduct_energy", glacier_null_energy="merge204060",
        )

    # 2. Store-only combiner.needs() allows missing glacier_msg.ckpt when BOTH pos & neg stores exist
    cfg = CB.configure("ranker-glacier", ["m_pos"], 0.5, lambda *_: None)
    monkeypatch.setattr("pipeline.glacier.CHECKPOINT", tmp_path / "missing_release.ckpt")
    miss = CB.needs(
        cfg, None, "cos_cache", None, simulations=[], simulation_cache=False,
        glacier_pos_simulations=[tmp_path / "pos_s"], glacier_neg_simulations=[tmp_path / "neg_s"],
    )
    assert miss == []

    # 3. --glacier-neg alone (without --glacier-pos) + --glacier-neg-cache write & reload
    rel_store = tmp_path / "rel_store"
    _write_sim_store(rel_store, rel_sha, "[M+H]+", 35.0, "QTOF", smis, keys, {smis[0]: ([120.0, 140.0], [1.0, 0.5]), smis[1]: ([55.0], [1.0])})
    neg_cache_dir = tmp_path / "neg_cache"
    sim_calls: list[list[str]] = []

    def fake_sim_missing(missing, ckpt, expected_sha, processes=1, threads=1, log=None, cache=None, keys=None, of=None, adduct="[M+H]+", energy=35.0, instrument="QTOF"):
        sim_calls.append(sorted(missing))
        rows = [(s, s, np.array([110.0, 150.0], np.float32), np.array([1.0, 0.5], np.float32), 2, "") for s in missing]
        if cache is not None:
            SIM.append_to_store(cache, rows, keys=keys or {}, glacier_sha256=expected_sha, adduct=adduct, energy=energy, instrument=instrument)
        return {s: (np.array([110.0, 150.0]), np.array([1.0, 0.5])) for s in missing}, {"simulated_here": len(missing)}

    monkeypatch.setattr(SR, "ranker_cosine", lambda *a, **k: (
        np.zeros(8, np.float64), np.zeros(4, bool), {"model": "stub", "ranker_sha256": "0" * 64, "seconds": 0.0},
    ))
    monkeypatch.setattr(SIM, "simulate_missing", fake_sim_missing)

    # First run: misses neg_cache, simulates & writes cache
    IR.run(
        cand_dir, spec_path, tmp_path / "out_neg_only_1", reference=None, weights="ranker-glacier",
        simulations=[rel_store], simulation_cache=False, processes=1, log=lambda *a: None,
        glacier_neg_checkpoint=neg_ckpt, glacier_neg_cache=neg_cache_dir, glacier_neg_mode="mh35",
    )
    assert len(sim_calls) == 1 and sim_calls[0] == sorted(smis)
    # Second run: 100% cache hit -> zero new simulate_missing calls!
    IR.run(
        cand_dir, spec_path, tmp_path / "out_neg_only_2", reference=None, weights="ranker-glacier",
        simulations=[rel_store], simulation_cache=False, processes=1, log=lambda *a: None,
        glacier_neg_checkpoint=neg_ckpt, glacier_neg_cache=neg_cache_dir, glacier_neg_mode="mh35",
    )
    assert len(sim_calls) == 1

    # 4. Store-only --glacier-neg-simulations raises clear RuntimeError when a candidate is missing
    empty_neg_store = tmp_path / "empty_neg_store"
    _write_sim_store(empty_neg_store, neg_sha, "[M-H]-", 35.0, "timsTOF", [smis[0]], [keys[0]], {smis[0]: ([110.0], [1.0])})
    with pytest.raises(RuntimeError, match="--glacier-neg checkpoint was not provided"):
        IR.run(
            cand_dir, spec_path, tmp_path / "out_missing_neg", reference=None, weights="ranker-glacier",
            simulations=[rel_store], simulation_cache=False, processes=1, log=lambda *a: None,
            glacier_neg_simulations=[empty_neg_store], glacier_neg_mode="mh35",
        )

    # 5. stage.py CLI parses all 5 --glacier-neg* flags cleanly
    import sys
    seen_cli: dict = {}
    monkeypatch.setattr(IR, "run", lambda *a, **kw: seen_cli.update(kw))
    monkeypatch.setattr(
        sys, "argv",
        [
            "stage.py", "--candidates", str(cand_dir), "--spectra", str(spec_path), "--out", str(tmp_path / "cli_out"),
            "--set", f"glacier_neg_checkpoint={neg_ckpt}", "--set", f"glacier_neg_simulations={empty_neg_store}",
            "--set", "glacier_neg_instrument=auto", "--set", f"glacier_neg_cache={neg_cache_dir}",
            "--set", "glacier_neg_mode=adduct_energy",
        ],
    )
    IR.main()
    assert seen_cli["glacier_neg_checkpoint"] == str(neg_ckpt)
    assert seen_cli["glacier_neg_simulations"] == [str(empty_neg_store)]
    assert seen_cli["glacier_neg_instrument"] == "auto"
    assert seen_cli["glacier_neg_cache"] == str(neg_cache_dir)
    assert seen_cli["glacier_neg_mode"] == "adduct_energy"
