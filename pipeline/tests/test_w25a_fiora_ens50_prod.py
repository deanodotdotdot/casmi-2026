"""Focused unit tests for Wave 25A Phase-3 `fiora_timstof_ensemble_v1` production wiring.

Verifies:
  1. `build_fiora_ensemble_bundle`: `weights_only=True` roundtrip, bit-exact member tensors,
     weight & combine-mode validation, and refusal to nest ensembles.
  2. Single-checkpoint bit-exact preservation (`load_fiora_bundle`, `score_fiora_bundle_queries`).
  3. Ensemble `0.5 * m1 + 0.5 * m2` exact parity on `hybrid`, `entropy`, `cosine`:
     - single-device path, simulated 2-GPU molecule-sharded path, `apply_fiora_v2_forward_slot`
       (`stdR == 1.0`, OFF parity, `P3 blind == 0.0`, `P3 stereo == 0.0`), and `mcache` reuse.
  4. NaN resilience when one member emits a non-finite score on a row.
  5. Opt-in profiles (`w25a_0501_fiora_ens50`, `w25a_0508_w27a_fiora_ens50_frnt`):
     exact 1-option diff over parent `base_0501` profiles (NO `w22b`), local & Kaggle mode
     resolution, and `kaggle_upload.fiora_v2_bundle_files` packaging.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from pipeline import config as CFG
from pipeline.deploy import kaggle_upload as KU
from pipeline.fiora_timstof.build_fiora_ens50_bundle import (
    ENSEMBLE_FORMAT,
    build_fiora_ensemble_bundle,
)
from pipeline.fiora_timstof.model import (
    FioraTimsTOFConfig,
    FioraTimsTOFModel,
    load_checkpoint,
    save_checkpoint,
)
from pipeline.fiora_timstof import prod_scorer as PS
from pipeline.fiora_timstof.scoring import score_candidate_queries

ROOT = Path(__file__).resolve().parents[2]


def _make_two_tiny_ckpts(tmp_path: Path) -> tuple[Path, Path]:
    cfg = FioraTimsTOFConfig(
        d_model=48,
        d_frag=48,
        n_struct_layers=2,
        n_cond_layers=1,
        n_frag_layers=1,
        n_frag_heads=4,
        max_frags=64,
    )
    torch.manual_seed(101)
    m1 = FioraTimsTOFModel(cfg)
    ema1 = {k: v.detach().clone() * 0.99 for k, v in m1.state_dict().items()}
    p1 = tmp_path / "m1.pt"
    save_checkpoint(p1, m1, ema_state=ema1, meta={"epoch": 1, "global_step": 10})

    torch.manual_seed(202)
    m2 = FioraTimsTOFModel(cfg)
    ema2 = {k: v.detach().clone() * 1.01 for k, v in m2.state_dict().items()}
    p2 = tmp_path / "m2.pt"
    save_checkpoint(p2, m2, ema_state=ema2, meta={"epoch": 2, "global_step": 20})
    return p1, p2


def _synthetic_queries() -> dict[str, list[dict]]:
    return {
        "m0": [{
            "mz": [77.0386, 105.0335, 119.0491],
            "inten": [0.4, 1.0, 0.6],
            "adduct": "[M+H]+",
            "ionization_mode": "positive",
            "instrument_type": "timsTOF",
            "precursor_mz": 123.0804,
            "ce_ev": [20.0, 40.0],
        }],
        "m1": [{
            "mz": [65.0386, 91.0542, 107.0491],
            "inten": [0.3, 1.0, 0.7],
            "adduct": "[M+H]+",
            "ionization_mode": "positive",
            "instrument_type": "timsTOF",
            "precursor_mz": 123.0804,
            "ce_ev": [30.0],
        }],
    }


def test_ensemble_bundle_build_weights_only_roundtrip_and_guards(tmp_path: Path) -> None:
    p1, p2 = _make_two_tiny_ckpts(tmp_path)
    out = tmp_path / "ens50.pt"
    man_p = tmp_path / "manifest.json"
    man = build_fiora_ensemble_bundle(
        [p1, p2],
        out,
        member_names=["m1_ema", "m2_ema"],
        weights=[0.5, 0.5],
        combine="raw_mean",
        manifest_out=man_p,
    )
    assert out.is_file() and man_p.is_file()
    assert man["format"] == ENSEMBLE_FORMAT
    assert man["combine"] == "raw_mean"
    assert man["weights"] == [0.5, 0.5]
    assert man["weights_only_roundtrip_verified"] is True
    assert man["bit_exact_member_tensors_verified"] is True
    assert PS.peek_ckpt_max_frags(out) == 64

    # weights_only=True load succeeds with plain tensors/primitives only
    raw = torch.load(out, map_location="cpu", weights_only=True)
    assert raw["format"] == ENSEMBLE_FORMAT
    assert len(raw["members"]) == 2

    # Validation guards
    with pytest.raises(ValueError, match=">= 2"):
        build_fiora_ensemble_bundle([p1], tmp_path / "bad1.pt")
    with pytest.raises(ValueError, match="combine"):
        build_fiora_ensemble_bundle([p1, p2], tmp_path / "bad2.pt", combine="zscore_mean")
    with pytest.raises(ValueError, match="weights"):
        build_fiora_ensemble_bundle([p1, p2], tmp_path / "bad3.pt", weights=[-0.5, 1.5])
    with pytest.raises(ValueError, match="nest"):
        build_fiora_ensemble_bundle([out, p2], tmp_path / "bad4.pt")


def test_single_checkpoint_bit_exact_preservation(tmp_path: Path) -> None:
    p1, _ = _make_two_tiny_ckpts(tmp_path)
    m_orig, _ = load_checkpoint(p1, device="cpu", use_ema=True)
    m_new, _ = PS.load_fiora_bundle(p1, device="cpu", use_ema=True)
    assert isinstance(m_new, FioraTimsTOFModel)
    assert PS.peek_ckpt_max_frags(p1) == 64

    smis = ["C[C@H](O)c1ccccc1", "CC(=O)c1ccccc1", "Cc1ccc(O)cc1"]
    mids = ["m0", "m0", "m0"]
    qmap = _synthetic_queries()
    r_orig = score_candidate_queries(m_orig, smis, mids, qmap, device="cpu", batch_size=8, n_proc=1)
    r_new = PS.score_fiora_bundle_queries(m_new, smis, mids, qmap, device="cpu", batch_size=8, n_proc=1)
    for k in ("hybrid", "cosine", "entropy", "n_scored_spectra"):
        np.testing.assert_array_equal(r_orig[k], r_new[k])


def test_ensemble_exact_50_50_parity_multigpu_and_prod_slot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p1, p2 = _make_two_tiny_ckpts(tmp_path)
    ens_p = tmp_path / "ens50.pt"
    build_fiora_ensemble_bundle([p1, p2], ens_p, weights=[0.5, 0.5], combine="raw_mean")

    m1, _ = load_checkpoint(p1, device="cpu", use_ema=True)
    m2, _ = load_checkpoint(p2, device="cpu", use_ema=True)
    handle, meta = PS.load_fiora_bundle(ens_p, device="cpu", use_ema=True)
    assert isinstance(handle, PS.FioraEnsembleHandle)
    assert len(handle.models) == 2 and handle.weights == [0.5, 0.5] and meta["n_members"] == 2

    smis = [
        "C[C@H](O)c1ccccc1",
        "CC(=O)c1ccccc1",
        "Cc1ccc(O)cc1",
        "C[C@@H](O)c1ccccc1",
        "COc1ccccc1",
        "Cc1cccc(O)c1",
    ]
    mids = ["m0", "m0", "m0", "m1", "m1", "m1"]
    qmap = _synthetic_queries()

    r1 = score_candidate_queries(m1, smis, mids, qmap, device="cpu", batch_size=8, n_proc=1)
    r2 = score_candidate_queries(m2, smis, mids, qmap, device="cpu", batch_size=8, n_proc=1)
    re = PS.score_fiora_bundle_queries(handle, smis, mids, qmap, device="cpu", batch_size=8, n_proc=1)

    for k in ("hybrid", "cosine", "entropy"):
        np.testing.assert_allclose(re[k], 0.5 * r1[k] + 0.5 * r2[k], atol=1e-12, rtol=1e-12)
    np.testing.assert_array_equal(re["n_scored_spectra"], r1["n_scored_spectra"])

    # Verify single-device _score_shortlist_rows caches FioraEnsembleHandle for mass_vnp reuse
    mcache: dict = {}
    val_cpu, cnt_cpu, dev_cpu = PS._score_shortlist_rows(
        ens_p, smis, mids, qmap, metric="hybrid", batch_size=8, n_proc=1, model_cache=mcache
    )
    assert dev_cpu["n_members"] == 2 and dev_cpu["ensemble_format"] == ENSEMBLE_FORMAT
    assert isinstance(mcache["fiora_v2_model"], PS.FioraEnsembleHandle)
    np.testing.assert_allclose(val_cpu, re["hybrid"], atol=1e-12)
    np.testing.assert_array_equal(cnt_cpu, re["n_scored_spectra"])

    # Verify mass_vnp reuse contract (`handle.to(dev)` + `score_fiora_bundle_queries`)
    cached_h = mcache["fiora_v2_model"]
    cached_h.to(torch.device("cpu"))
    r_reuse = PS.score_fiora_bundle_queries(cached_h, smis, mids, qmap, device="cpu", batch_size=8, n_proc=1)
    for k in ("hybrid", "cosine", "entropy"):
        np.testing.assert_allclose(r_reuse[k], re[k], atol=1e-12)

    # Simulate 2-GPU molecule-sharded path on CPU and verify exact parity!
    orig_device = torch.device
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        torch,
        "device",
        lambda d: orig_device("cpu") if isinstance(d, str) and d.startswith("cuda") else orig_device(d),
    )
    mcache_2g: dict = {}
    val_2g, cnt_2g, dev_2g = PS._score_shortlist_rows(
        ens_p, smis, mids, qmap, metric="hybrid", batch_size=8, n_proc=1, model_cache=mcache_2g
    )
    assert dev_2g["n_gpus"] == 2 and dev_2g["n_members"] == 2
    assert isinstance(mcache_2g["fiora_v2_model"], PS.FioraEnsembleHandle)
    np.testing.assert_allclose(val_2g, val_cpu, atol=1e-12)
    np.testing.assert_array_equal(cnt_2g, cnt_cpu)


def test_ensemble_nan_resilience_and_prod_slot_invariants(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p1, p2 = _make_two_tiny_ckpts(tmp_path)
    ens_p = tmp_path / "ens50.pt"
    build_fiora_ensemble_bundle([p1, p2], ens_p, weights=[0.5, 0.5], combine="raw_mean")

    # 1. NaN resilience when member 0 emits NaN on row 1
    handle, _ = PS.load_fiora_bundle(ens_p, device="cpu")
    assert isinstance(handle, PS.FioraEnsembleHandle)
    calls = {"n": 0}

    def _fake_score(model, c_smis, c_mids, qmap, **kw):
        i = calls["n"]
        calls["n"] += 1
        if i == 0:
            return {
                "hybrid": np.array([0.8, np.nan, 0.0]),
                "cosine": np.array([0.8, np.nan, 0.0]),
                "entropy": np.array([0.8, np.nan, 0.0]),
                "n_scored_spectra": np.array([1, 1, 0], dtype=np.int32),
            }
        return {
            "hybrid": np.array([0.4, 0.6, 0.0]),
            "cosine": np.array([0.4, 0.6, 0.0]),
            "entropy": np.array([0.4, 0.6, 0.0]),
            "n_scored_spectra": np.array([1, 1, 0], dtype=np.int32),
        }

    monkeypatch.setattr(PS, "score_candidate_queries", _fake_score)
    res_nan = PS.score_fiora_bundle_queries(handle, ["CCO", "CCC", "CCN"], ["m0", "m0", "m0"], {})
    np.testing.assert_allclose(res_nan["hybrid"], [0.6, 0.6, 0.0], atol=1e-12)
    np.testing.assert_array_equal(res_nan["n_scored_spectra"], [1, 1, 0])
    monkeypatch.undo()

    # 2. End-to-end apply_fiora_v2_forward_slot: stdR==1.0, OFF exact, P3 stereo==0, P3 blind==0
    smis_r = ["C[C@H](O)c1ccccc1", "CC(=O)c1ccccc1", "Cc1ccc(O)cc1"]
    smis_s = ["C[C@@H](O)c1ccccc1", "CC(=O)c1ccccc1", "Cc1ccc(O)cc1"]
    cand_r, cand_s = tmp_path / "cr.parquet", tmp_path / "cs.parquet"
    pq.write_table(pa.table({"smiles": smis_r}), cand_r)
    pq.write_table(pa.table({"smiles": smis_s}), cand_s)
    spec_p, spec_b = tmp_path / "sp.parquet", tmp_path / "sp_b.parquet"
    pq.write_table(pa.table({
        "molecule_id": ["m0"],
        "spectrum_id": ["s0"],
        "ms2_mzs": [[77.0386, 105.0335, 119.0491]],
        "ms2_normalized_intensities": [[0.4, 1.0, 0.6]],
        "adduct": ["[M+H]+"],
        "ionization_mode": ["positive"],
        "instrument_type": ["timsTOF"],
        "precursor_mz": [123.0804],
        "collision_energy_ev": [[20.0, 40.0]],
    }), spec_p)
    pq.write_table(pa.table({
        "molecule_id": ["m0"],
        "spectrum_id": ["s0"],
        "ms2_mzs": [[]],
        "ms2_normalized_intensities": [[]],
        "adduct": ["[M+H]+"],
        "ionization_mode": ["positive"],
        "instrument_type": ["timsTOF"],
        "precursor_mz": [123.0804],
        "collision_energy_ev": [[20.0]],
    }), spec_b)

    def _loader(p: Path, rows_arr: np.ndarray) -> np.ndarray:
        col = pq.read_table(p, columns=["smiles"]).column("smiles").to_pylist()
        return np.array([col[int(i)] for i in rows_arr], dtype=object)

    mol = np.array([0, 0, 0], dtype=np.int64)
    rows = np.array([0, 1, 2], dtype=np.int64)
    gl = np.array([0.85, 0.45, 0.15], dtype=np.float64)

    out_r, info_r = PS.apply_fiora_v2_forward_slot(
        candidates=cand_r, spectra=spec_p, molecules=["m0"], mol=mol, rows=rows, short=rows,
        glacier_scores=gl, smiles_loader=_loader, checkpoint=ens_p, weight=0.14, metric="hybrid",
        max_spectra=16, processes=1,
    )
    out_s, _ = PS.apply_fiora_v2_forward_slot(
        candidates=cand_s, spectra=spec_p, molecules=["m0"], mol=mol, rows=rows, short=rows,
        glacier_scores=gl, smiles_loader=_loader, checkpoint=ens_p, weight=0.14, metric="hybrid",
        max_spectra=16, processes=1,
    )
    out_b, info_b = PS.apply_fiora_v2_forward_slot(
        candidates=cand_r, spectra=spec_b, molecules=["m0"], mol=mol, rows=rows, short=rows,
        glacier_scores=gl, smiles_loader=_loader, checkpoint=ens_p, weight=0.14, metric="hybrid",
        max_spectra=16, processes=1,
    )
    out_off, info_off = PS.apply_fiora_v2_forward_slot(
        candidates=cand_r, spectra=spec_p, molecules=["m0"], mol=mol, rows=rows, short=rows,
        glacier_scores=gl, smiles_loader=_loader, checkpoint=ens_p, weight=0.0, metric="hybrid",
        max_spectra=16, processes=1,
    )
    assert info_r["active"] and info_r["n_members"] == 2 and info_r["ensemble_format"] == ENSEMBLE_FORMAT
    assert abs(float(np.mean(out_r)) - float(np.mean(gl))) < 1e-12
    assert abs(float(np.std(out_r)) - float(np.std(gl))) < 1e-12
    np.testing.assert_array_equal(out_r, out_s)    # exact P3 stereo == 0.0
    np.testing.assert_array_equal(out_b, gl)       # exact P3 blind == 0.0
    assert info_b["n_scored_rows"] == 0 and info_b["n_blended"] == 0
    np.testing.assert_array_equal(out_off, gl)     # exact OFF parity
    assert info_off["active"] is False


def test_w25a_opt_in_profiles_exact_one_option_diff_and_kaggle_bundle(tmp_path: Path) -> None:
    pairs = [
        ("w25a_0501_fiora_ens50", "w18_0500_lse_fiora_v2"),
        ("w25a_0508_w27a_fiora_ens50_frnt", "w27a_0501_mvnp_c1_sufmax2_frnt"),
    ]
    for child, parent in pairs:
        c_raw = json.loads((ROOT / "pipeline/profiles" / f"{child}.json").read_text(encoding="utf-8"))
        p_raw = json.loads((ROOT / "pipeline/profiles" / f"{parent}.json").read_text(encoding="utf-8"))
        c_opts, p_opts = c_raw["options"], p_raw["options"]
        diffs = {k for k in set(c_opts) | set(p_opts) if c_opts.get(k) != p_opts.get(k)}
        assert diffs == {"fiora_v2_checkpoint"}, f"{child} vs {parent} unexpected option diffs: {diffs}"
        assert c_opts["fiora_v2_checkpoint"] == "$INPUTS/w25a_timstof_np_fwd_finetune/fiora_w18b_w25a_ens50.pt"
        assert "library_promotion_guard" not in c_opts  # clean base_0501, NO w22b!

        loc = CFG.PipelineConfig.from_profile(child, kaggle_mode=False)
        kag = CFG.PipelineConfig.from_profile(child, kaggle_mode=True)
        assert loc.library_promotion_guard is None
        assert loc.fiora_v2_weight == pytest.approx(0.14)
        assert loc.fiora_v2_metric == "hybrid"
        assert loc.fiora_v2_max_spectra == 16
        assert kag.fiora_v2_checkpoint == "fiora_w18b_w25a_ens50.pt"

    # Kaggle bundler packages fiora_w18b_w25a_ens50.pt seamlessly with zero config/upload changes
    fake_bundle = tmp_path / "fiora_w18b_w25a_ens50.pt"
    fake_bundle.write_bytes(b"ok")
    assert KU.fiora_v2_bundle_files(SimpleNamespace(fiora_v2_checkpoint=str(fake_bundle))) == [
        f"{fake_bundle}:fiora_w18b_w25a_ens50.pt"
    ]
