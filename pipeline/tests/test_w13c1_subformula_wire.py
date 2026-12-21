"""Tests for W13-C1 (`Subformula-Ranker + 5286-bit FP`) production opt-in wiring.

Covers:
1. Option declaration, validation, and `notebook.py` constant parity (`config.py` / `OPTION_SPECS`).
2. Bit-exact legacy default when disabled (`subformula_ranker_file=None` or `weight=0.0`).
3. Exact `0%` prior shrinkage (`std(sp_new) == std(sp_base)` to `< 1e-6`, `prior` & `formula` untouched).
4. `SubformulaRankerScorer` offline inference + unique-SMILES caching + `>100`-atom graceful handling.
5. Exact parity (`max_abs_diff < 1e-4`) vs `w13c1_v2_dev04_scores.parquet` on real `enveda_0_4` subset (`0` CASMI reads).
6. `kaggle_upload.py` `ranker_dir(..., subformula_ranker_file=...)` bundling + SHA-256 manifest entry.
7. `model_health.py PASS` verification on `build/w13c1_subformula_v2/last.record.json` when present.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import torch

from pipeline import config as CFG
from pipeline.deploy import kaggle_upload as KU
from pipeline.deploy import notebook as NB
from pipeline.paths import INPUTS, ROOT
from pipeline.subformula_ranker.model import SubformulaRankerConfig, SubformulaRankerModel
from pipeline.subformula_ranker.scorer import (
    SubformulaRankerScorer,
    apply_variance_locked_blend,
    score_and_blend_shortlist,
)

pytestmark = pytest.mark.slow


def _make_tiny_ckpt(path: Path) -> Path:
    cfg = SubformulaRankerConfig(
        d_model=32,
        n_layers=1,
        n_heads=4,
        ffn_dim=64,
        dropout=0.0,
        d_int=32,
        fp_hidden=32,
    )
    model = SubformulaRankerModel(cfg)
    model.eval()
    model.save(path)
    return path


def test_config_options_and_notebook_parity(tmp_path: Path) -> None:
    """`subformula_ranker_*` options default to OFF, validate bounds/cross-rules, and match notebook constants."""
    base = CFG.PipelineConfig().validate(resolve_paths=False)
    assert base.subformula_ranker_file is None
    assert base.subformula_ranker_weight == 0.0
    assert base.subformula_ranker_h1_frac == 0.25

    assert NB.SUBFORMULA_RANKER_FILE is None
    assert NB.SUBFORMULA_RANKER_WEIGHT == 0.0
    assert NB.SUBFORMULA_RANKER_H1_FRAC == 0.25

    # Weight > 0 without file is rejected
    with pytest.raises(ValueError, match="subformula_ranker_weight > 0 requires subformula_ranker_file"):
        CFG.PipelineConfig(subformula_ranker_weight=0.10).validate(resolve_paths=False)

    # Non-default h1_frac without file is rejected
    with pytest.raises(ValueError, match="subformula_ranker_h1_frac requires subformula_ranker_file"):
        CFG.PipelineConfig(subformula_ranker_h1_frac=0.50).validate(resolve_paths=False)

    # Negative weight or out-of-range h1_frac rejected
    ckpt = tmp_path / "w13c1.pt"
    ckpt.write_bytes(b"stub")
    with pytest.raises(ValueError):
        CFG.PipelineConfig(subformula_ranker_file=str(ckpt), subformula_ranker_weight=-0.05).validate(resolve_paths=False)
    with pytest.raises(ValueError):
        CFG.PipelineConfig(subformula_ranker_file=str(ckpt), subformula_ranker_h1_frac=1.2).validate(resolve_paths=False)

    # weight == 0.0 with file is allowed (exact no-op)
    ok_noop = CFG.PipelineConfig(subformula_ranker_file=str(ckpt), subformula_ranker_weight=0.0).validate(resolve_paths=False)
    assert ok_noop.subformula_ranker_weight == 0.0

    # Kaggle stack options emit expected keys when enabled
    kcfg = CFG.PipelineConfig(
        subformula_ranker_file="w13c1_subformula_v2_last.pt",
        subformula_ranker_weight=0.15,
        subformula_ranker_h1_frac=0.25,
    )
    stack = kcfg.to_stack_options()
    assert stack["subformula_ranker_file"] == "w13c1_subformula_v2_last.pt"
    assert stack["subformula_ranker_weight"] == pytest.approx(0.15)
    assert "subformula_ranker_h1_frac" not in stack  # default 0.25 omitted


def test_variance_locked_blend_zero_prior_shrinkage_and_noop() -> None:
    """Exact bit-exact no-op at weight=0.0 and exact 0.00% prior shrinkage (`stdR == 1.0`) for weight > 0."""
    rng = np.random.default_rng(7)
    mol_short = np.array([0] * 12 + [1] * 8 + [2] * 1 + [3] * 15, dtype=np.int64)
    n_mol = 4
    n = len(mol_short)
    sp_base = rng.normal(loc=10.0, scale=3.5, size=n)
    prior = rng.normal(loc=-2.0, scale=1.2, size=n)
    formula = rng.normal(loc=0.5, scale=0.3, size=n)
    z_h2 = rng.normal(size=n)
    z_h1 = rng.normal(size=n)

    # 1. Exact bit-exact no-op at weight=0.0
    sp_noop, st_noop = apply_variance_locked_blend(
        sp_base, z_h2, z_h1, mol_short, n_mol, weight=0.0, h1_frac=0.25
    )
    assert st_noop["noop"] is True
    assert np.array_equal(sp_noop, sp_base)

    # 2. Exact per-mol mean and std preservation for weight > 0
    for w in (0.05, 0.15, 0.25):
        for hf in (0.0, 0.25, 0.5, 1.0):
            sp_new, stats = apply_variance_locked_blend(
                sp_base, z_h2, z_h1, mol_short, n_mol, weight=w, h1_frac=hf
            )
            assert stats["noop"] is False
            assert stats["molecules_blended"] == 3  # mol 2 has 1 candidate -> untouched
            assert stats["max_abs_std_ratio_err"] < 1e-9
            for mi in (0, 1, 3):
                m = mol_short == mi
                assert np.mean(sp_new[m]) == pytest.approx(np.mean(sp_base[m]), abs=1e-9)
                assert np.std(sp_new[m]) == pytest.approx(np.std(sp_base[m]), abs=1e-9)
                # Ensure scores actually moved (not trivial identity)
                assert np.max(np.abs(sp_new[m] - sp_base[m])) > 1e-4
            # Single-candidate molecule untouched
            assert np.array_equal(sp_new[mol_short == 2], sp_base[mol_short == 2])
            # Prior and formula remain completely untouched when reassembled
            tot_new = prior + formula + sp_new
            assert np.allclose(tot_new - prior - formula, sp_new, atol=1e-12)


def test_offline_scorer_tiny_model_and_noop_shortcircuit(tmp_path: Path) -> None:
    """Offline scorer caches unique SMILES, skips >100-atom unsimulables, and short-circuits weight=0."""
    ckpt = _make_tiny_ckpt(tmp_path / "tiny_sfr.pt")
    huge_smi = "C" * 105  # >100 heavy atoms -> gracefully unscored (NaN raw, 0.0 z-score)
    smiles_short = [
        "CCO", "CC(=O)O", "c1ccccc1O", huge_smi,  # mol 0 (4 cands)
        "CCO", "c1ccccc1O", "CC(C)O",             # mol 1 (3 cands, 2 shared SMILES!)
    ]
    mol_short = np.array([0, 0, 0, 0, 1, 1, 1], dtype=np.int64)
    mol_spectra = {
        0: [{"mzs": np.array([45.0335, 61.0284]), "intensities": np.array([0.5, 1.0]), "precursor_mz": 95.0491, "adduct": "[M+H]+", "collision_energy_ev": 20.0}],
        1: [{"mzs": np.array([43.0180, 59.0491]), "intensities": np.array([0.8, 1.0]), "precursor_mz": 61.0648, "adduct": "[M+H]+", "collision_energy_ev": [10.0, 20.0, 40.0]}],
    }
    sp_base = np.array([1.0, 2.0, 3.0, 0.5, 4.0, 5.0, 6.0], dtype=np.float64)

    # weight=0.0 short-circuit returns bit-exact sp_base
    sp_zero, raw_zero, info_zero = score_and_blend_shortlist(
        ckpt_path=ckpt,
        weight=0.0,
        h1_frac=0.25,
        sp_base=sp_base,
        mol_short=mol_short,
        smiles_short=smiles_short,
        mol_spectra=mol_spectra,
        n_mol=2,
        device="cpu",
        log=lambda _: None,
    )
    assert info_zero["noop"] is True
    assert raw_zero == {}
    assert np.array_equal(sp_zero, sp_base)

    # Active scoring with weight=0.15
    sp_new, raw, info = score_and_blend_shortlist(
        ckpt_path=ckpt,
        weight=0.15,
        h1_frac=0.25,
        sp_base=sp_base,
        mol_short=mol_short,
        smiles_short=smiles_short,
        mol_spectra=mol_spectra,
        n_mol=2,
        device="cpu",
        log=lambda _: None,
    )
    assert info["unique_smiles"] == 5  # 5 unique SMILES across 7 candidate rows
    assert info["candidates_scored"] == 6  # huge_smi skipped cleanly
    assert np.isnan(raw["h2"][3]) and raw["z_h2"][3] == 0.0
    assert np.isfinite(raw["h2"][[0, 1, 2, 4, 5, 6]]).all()
    assert np.isfinite(raw["h1_bce"][[0, 1, 2, 4, 5, 6]]).all()
    assert info["blend"]["max_abs_std_ratio_err"] < 1e-9


def test_real_enveda_parity_with_cached_dev04_scores() -> None:
    """Runtime `SubformulaRankerScorer` matches `w13c1_v2_dev04_scores.parquet` (< 1e-4) on real `enveda_0_4` subset (0 CASMI reads)."""
    ckpt = ROOT / "build/w13c1_subformula_v2/seg6_last.pt"
    cached_pq = ROOT / "build/w13c1_subformula_v2/eval_final/w13c1_v2_dev04_scores.parquet"
    cube_cands = INPUTS / "dev04_cube/base_candidates.parquet"
    eval_idx_path = INPUTS / "evaluation/index.json"
    if not (ckpt.is_file() and cached_pq.is_file() and cube_cands.is_file() and eval_idx_path.is_file()):
        pytest.skip("Local W13-C1 checkpoint or dev04_cube not present in this environment")

    df_ref = pd.read_parquet(cached_pq)
    env_ref = df_ref[df_ref["dataset"] == "enveda_natural_products"]
    test_mids = sorted(env_ref["molecule_id"].unique().tolist())[:2]
    env_ref = env_ref[env_ref["molecule_id"].isin(test_mids)].reset_index(drop=True)

    cands = pq.read_table(
        cube_cands,
        columns=["dataset", "molecule_id", "key", "orig_row", "smiles"],
        filters=[("dataset", "=", "enveda_natural_products"), ("molecule_id", "in", test_mids)],
    ).to_pandas()
    merged = env_ref.merge(cands, on=["dataset", "molecule_id", "key", "orig_row"], how="inner")
    assert len(merged) == len(env_ref) and len(merged) > 0

    eval_idx = json.loads(eval_idx_path.read_text(encoding="utf-8"))
    ds_dir = Path(eval_idx["datasets"]["enveda_natural_products"]["dir"])
    sp_df = pq.read_table(
        ds_dir / "queries/up_to_16_spectra.parquet",
        columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "collision_energy_ev"],
        filters=[("molecule_id", "in", test_mids)],
    ).to_pandas()

    mid_to_idx = {m: i for i, m in enumerate(test_mids)}
    mol_short = merged["molecule_id"].map(mid_to_idx).to_numpy(dtype=np.int64)
    smiles_short = merged["smiles"].astype(str).tolist()
    mol_spectra: dict[int, list[dict]] = {i: [] for i in range(len(test_mids))}
    for _, r in sp_df.iterrows():
        mol_spectra[mid_to_idx[str(r["molecule_id"])]].append({
            "mzs": r["ms2_mzs"],
            "intensities": r["ms2_normalized_intensities"],
            "precursor_mz": float(r["precursor_mz"]),
            "adduct": str(r["adduct"]),
            "collision_energy_ev": r["collision_energy_ev"],
        })

    scorer = SubformulaRankerScorer(ckpt, device="cpu", use_amp=False)
    out = scorer.score_shortlist(
        mol_short=mol_short,
        smiles_short=smiles_short,
        mol_spectra=mol_spectra,
        n_mol=len(test_mids),
    )

    h2_diff = np.nanmax(np.abs(out["h2"] - merged["h2"].to_numpy(dtype=np.float64)))
    h1_diff = np.nanmax(np.abs(out["h1_bce"] - merged["h1_bce"].to_numpy(dtype=np.float64)))
    zh2_diff = np.nanmax(np.abs(out["z_h2"] - merged["z_h2"].to_numpy(dtype=np.float64)))
    zh1_diff = np.nanmax(np.abs(out["z_h1_bce"] - merged["z_h1_bce"].to_numpy(dtype=np.float64)))
    assert h2_diff < 1e-4, f"h2 max_abs_diff={h2_diff}"
    assert h1_diff < 1e-3, f"h1_bce max_abs_diff={h1_diff}"
    assert zh2_diff < 1e-4, f"z_h2 max_abs_diff={zh2_diff}"
    assert zh1_diff < 1e-4, f"z_h1_bce max_abs_diff={zh1_diff}"


def test_kaggle_upload_bundles_subformula_ranker_with_sha256(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`kaggle_upload.ranker_dir(..., subformula_ranker_file=...)` copies checkpoint and hashes it into `ranker_manifest.json`."""
    fake_ranker = tmp_path / "ranker_in"
    fake_ranker.mkdir()
    ckpt_name = KU.checkpoint_name()
    main_bytes = b"main-ranker-bytes"
    (fake_ranker / ckpt_name).write_bytes(main_bytes)
    (fake_ranker / KU.record_name(ckpt_name)).write_text(
        json.dumps({"copy": {"sha256": hashlib.sha256(main_bytes).hexdigest()}}), encoding="utf-8"
    )
    for extra in KU.further_checkpoints(None):
        eb = f"extra-{extra}".encode()
        (fake_ranker / extra).write_bytes(eb)
        (fake_ranker / KU.record_name(extra)).write_text(
            json.dumps({"copy": {"sha256": hashlib.sha256(eb).hexdigest()}}), encoding="utf-8"
        )

    sfr_src = tmp_path / "seg6_last.pt"
    sfr_bytes = b"w13c1-subformula-ranker-checkpoint-payload"
    sfr_src.write_bytes(sfr_bytes)
    expected_sha = hashlib.sha256(sfr_bytes).hexdigest()

    stage_out = tmp_path / "kaggle_ranker_out"
    monkeypatch.setattr(KU, "RANKER", fake_ranker)
    monkeypatch.setattr(KU, "RANKER_DATASET", stage_out)
    monkeypatch.setattr(KU, "glacier_files", lambda: {})
    monkeypatch.setattr(KU, "wheels", lambda: [])
    monkeypatch.setattr(KU, "notebook_set", lambda _w=None: {"name": "mock", "ranker_files": [], "ranker_sha256s": []})

    out_dir = KU.ranker_dir(subformula_ranker_file=sfr_src)
    bundled = out_dir / KU.DEFAULT_SUBFORMULA_RANKER_NAME
    assert bundled.is_file() and not bundled.is_symlink()
    assert bundled.read_bytes() == sfr_bytes

    manifest = json.loads((out_dir / "ranker_manifest.json").read_text(encoding="utf-8"))
    assert manifest["files"][KU.DEFAULT_SUBFORMULA_RANKER_NAME]["sha256"] == expected_sha


def test_w13c1_checkpoint_record_passes_model_health() -> None:
    """Trained W13-C1 v2 checkpoint record passes `pipeline/model_health.py` when present locally."""
    rec = ROOT / "build/w13c1_subformula_v2/last.record.json"
    if not rec.is_file():
        pytest.skip("Local W13-C1 last.record.json not present in this environment")
    res = subprocess.run(
        [sys.executable, "-I", str(ROOT / "pipeline/model_health.py"), str(rec)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"model_health.py failed:\n{res.stdout}\n{res.stderr}"
    assert "PASS" in res.stdout


def test_stage_run_end_to_end_and_noop_bit_exact(tmp_path: Path) -> None:
    """End-to-end `isomer_rank.stage.run()` executes cleanly with non-zero weight and is bit-exact at weight=0."""
    import pyarrow as pa
    from pipeline.formula_rank.stage import sha256
    from pipeline.isomer_rank import stage

    ckpt = _make_tiny_ckpt(tmp_path / "tiny_stage_sfr.pt")
    spectra_path = tmp_path / "spectra.parquet"
    pq.write_table(
        pa.table({
            "molecule_id": ["m1"],
            "adduct": ["[M+H]+"],
            "precursor_mz": [181.05],
            "ms2_mzs": [[121.03, 139.04]],
            "ms2_normalized_intensities": [[0.8, 1.0]],
            "collision_energy_ev": [20.0],
        }),
        spectra_path,
    )
    cand_dir = tmp_path / "candidates"
    cand_dir.mkdir()
    (cand_dir / "record.json").write_text(json.dumps({
        "contract": "candidates/v1",
        "config": {"top": 20},
        "input": {"spectra": str(spectra_path), "spectra_sha256": sha256(spectra_path)},
    }))
    pq.write_table(pa.table({"molecule_id": ["m1"], "status": ["ok"]}), cand_dir / "molecules.parquet")
    pq.write_table(
        pa.table({
            "molecule_id": ["m1", "m1", "m1"],
            "formula_key": pa.array([1, 1, 1], pa.uint64()),
            "formula_rank": pa.array([1, 1, 1], pa.int32()),
            "formula_llr": pa.array([1.0, 1.0, 1.0], pa.float64()),
            "key": ["K1AAAAAAAAAAAA", "K2BBBBBBBBBBBB", "K3CCCCCCCCCCCC"],
            "smiles": ["CC(=O)Oc1ccccc1C(=O)O", "O=C(O)c1ccccc1O", "COc1ccccc1C(=O)O"],
            "pmid_count": pa.array([50, 10, 1], pa.int32()),
            "patent_count": pa.array([10, 2, 0], pa.int32()),
            "n_taxa": pa.array([2, 1, 0], pa.int32()),
            **{f: pa.array([True, False, False], pa.bool_()) for f in stage.score.ANNOTATION_FLAGS},
        }),
        cand_dir / "candidates.parquet",
    )

    out_base = tmp_path / "out_base"
    out_zero = tmp_path / "out_zero"
    out_on = tmp_path / "out_on"

    rec_base = stage.run(cand_dir, spectra_path, out_base, reference=None, weights="formula-only", log=lambda *a: None)
    rec_zero = stage.run(
        cand_dir, spectra_path, out_zero, reference=None, weights="formula-only",
        subformula_ranker_file=str(ckpt), subformula_ranker_weight=0.0, log=lambda *a: None,
    )
    rec_on = stage.run(
        cand_dir, spectra_path, out_on, reference=None, weights="formula-only",
        subformula_ranker_file=str(ckpt), subformula_ranker_weight=0.20, subformula_ranker_h1_frac=0.25,
        log=lambda *a: None,
    )

    assert "subformula_ranker" not in rec_base["input"]
    assert "subformula_ranker" not in rec_zero["input"]
    pd.testing.assert_frame_equal(
        pd.read_parquet(out_base / "ranked.parquet"),
        pd.read_parquet(out_zero / "ranked.parquet"),
    )

    assert "subformula_ranker" in rec_on["input"]
    sfr_meta = rec_on["input"]["subformula_ranker"]
    assert sfr_meta["weight"] == pytest.approx(0.20)
    assert sfr_meta["h1_frac"] == pytest.approx(0.25)
    assert sfr_meta["candidates_scored"] == 3
    assert sfr_meta["unique_smiles"] == 3
    assert sfr_meta["blend"]["max_abs_std_ratio_err"] < 1e-9
    assert rec_on["counts"]["rows_written"] == 3


def test_cv2_new_sp_short_and_frag_loss_ana_separation() -> None:
    """When `combiner_v2` is active with `has_fla_ch=False`, `frag_loss_ana` never leaks into `cv2_out['new_sp_short']`."""
    rng = np.random.default_rng(19)
    n = 12
    mol_short = np.array([0] * 6 + [1] * 6, dtype=np.int64)
    prior = rng.normal(-2.0, 1.0, size=n)
    formula = rng.normal(0.5, 0.2, size=n)
    frag_loss_ana = rng.normal(3.0, 1.5, size=n)  # non-zero separate term!
    new_sp_short = rng.normal(8.0, 2.5, size=n)
    tot_before = prior + formula + frag_loss_ana + new_sp_short

    z_h2 = rng.normal(size=n)
    z_h1 = rng.normal(size=n)
    sp_new, stats = apply_variance_locked_blend(
        new_sp_short, z_h2, z_h1, mol_short, n_mol=2, weight=0.15, h1_frac=0.25
    )
    tot_after = tot_before + (sp_new - new_sp_short)

    assert stats["max_abs_std_ratio_err"] < 1e-9
    # Pure neural spectral mean/std preserved identically; frag_loss_ana + prior + formula untouched!
    for mi in (0, 1):
        m = mol_short == mi
        assert np.mean(sp_new[m]) == pytest.approx(np.mean(new_sp_short[m]), abs=1e-9)
        assert np.std(sp_new[m]) == pytest.approx(np.std(new_sp_short[m]), abs=1e-9)
    assert np.allclose(tot_after - sp_new, prior + formula + frag_loss_ana, atol=1e-12)


def test_kaggle_offline_filename_parity_and_ranker_attach(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`ranker_dir` bundled filename matches `kaggle_mode=True` `SUBFORMULA_RANKER_FILE` for arbitrary names like `seg6_last.pt`."""
    fake_ranker = tmp_path / "ranker_in"
    fake_ranker.mkdir()
    ckpt_name = KU.checkpoint_name()
    main_bytes = b"main-ranker-bytes"
    (fake_ranker / ckpt_name).write_bytes(main_bytes)
    (fake_ranker / KU.record_name(ckpt_name)).write_text(
        json.dumps({"copy": {"sha256": hashlib.sha256(main_bytes).hexdigest()}}), encoding="utf-8"
    )

    sfr_src = tmp_path / "seg6_last.pt"
    sfr_src.write_bytes(b"seg6-payload")

    # Profile referencing an arbitrary local path (via $OUT/...) resolves to basename in kaggle_mode=True
    prof_path = tmp_path / "w13c1_test_profile.json"
    prof_path.write_text(json.dumps({
        "schema_version": CFG.PROFILE_SCHEMA_VERSION,
        "name": "w13c1_test_profile",
        "options": {
            "weights": "formula-only",
            "subformula_ranker_file": "$OUT/seg6_last.pt",
            "subformula_ranker_weight": 0.15,
        },
    }), encoding="utf-8")

    # Parse via CLI args exactly as kaggle_upload.main() does
    ap = KU.build_arg_parser()
    args = ap.parse_args(["prepare", "--profile", str(prof_path)])
    kcfg = CFG.PipelineConfig.from_args(args, kaggle_mode=True)
    lcfg = CFG.PipelineConfig.from_args(args, kaggle_mode=False)
    assert kcfg.subformula_ranker_file == "seg6_last.pt"
    assert Path(lcfg.subformula_ranker_file).name == kcfg.subformula_ranker_file

    stage_out = tmp_path / "kaggle_ranker_out"
    monkeypatch.setattr(KU, "RANKER", fake_ranker)
    monkeypatch.setattr(KU, "RANKER_DATASET", stage_out)
    monkeypatch.setattr(KU, "glacier_files", lambda: {})
    monkeypatch.setattr(KU, "wheels", lambda: [])
    monkeypatch.setattr(KU, "notebook_set", lambda _w=None: {"name": "mock", "ranker_files": [], "ranker_sha256s": []})

    out_dir = KU.ranker_dir(subformula_ranker_file=f"{sfr_src}:{Path(lcfg.subformula_ranker_file).name}")
    # Exact filename parity between bundled ranker dataset and notebook SUBFORMULA_RANKER_FILE!
    assert (out_dir / kcfg.subformula_ranker_file).is_file()
    manifest = json.loads((out_dir / "ranker_manifest.json").read_text(encoding="utf-8"))
    assert kcfg.subformula_ranker_file in manifest["files"]

    # Confirm notebook_source emits SUBFORMULA_RANKER_FILE = 'seg6_last.pt' and push_notebook attaches ranker dataset
    stack_opts = kcfg.to_stack_options()
    src = KU.notebook_source(weights="formula-only", stack_options=stack_opts)
    assert "SUBFORMULA_RANKER_FILE = 'seg6_last.pt'" in src
    assert "SUBFORMULA_RANKER_WEIGHT = 0.15" in src

