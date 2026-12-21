"""Unit tests for Wave 14 T34 (`w14_full`) multi-seed W13-C1 ensemble wiring and profile validation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pipeline import config as CFG
from pipeline.deploy import kaggle_upload as KU, notebook as NB
from pipeline.subformula_ranker import scorer as SFR

pytestmark = pytest.mark.slow


def test_w13c1_extra_checkpoints_config_default_off_and_validation(tmp_path: Path) -> None:
    assert "w13c1_extra_checkpoints" in CFG.SPEC_BY_KEY
    assert NB.W13C1_EXTRA_CHECKPOINTS is None

    base = CFG.PipelineConfig().validate(resolve_paths=False)
    assert base.w13c1_extra_checkpoints is None

    # Requires subformula_ranker_file
    with pytest.raises(ValueError, match="require subformula_ranker_file"):
        CFG.PipelineConfig(w13c1_extra_checkpoints=["seedB.pt"]).validate(resolve_paths=False)

    # Accepts list or comma-separated string, resolves Kaggle basenames in kaggle_mode
    c1 = tmp_path / "seedA.pt"
    c2 = tmp_path / "seedB.pt"
    c3 = tmp_path / "seedC.pt"
    for p in (c1, c2, c3):
        p.write_bytes(b"ckpt")

    local_cfg = CFG.PipelineConfig(
        subformula_ranker_file=str(c1),
        w13c1_extra_checkpoints=f"{c2}, {c3}",
        subformula_ranker_weight=0.02,
    ).validate(kaggle_mode=False, resolve_paths=True)
    assert local_cfg.w13c1_extra_checkpoints == [str(c2.resolve()), str(c3.resolve())]

    k_stack = CFG.validate_stack_options({
        "subformula_ranker_file": "seedA.pt",
        "w13c1_extra_checkpoints": ["seedB.pt", "seedC.pt"],
        "subformula_ranker_weight": 0.02,
    })
    assert k_stack["w13c1_extra_checkpoints"] == ["seedB.pt", "seedC.pt"]


def test_notebook_stack_options_restores_w13c1_extra_checkpoints(tmp_path: Path) -> None:
    f1 = tmp_path / "seedA.pt"
    f2 = tmp_path / "seedB.pt"
    f3 = tmp_path / "seedC.pt"
    for f in (f1, f2, f3):
        f.write_bytes(b"data")

    ns = {
        "SUBFORMULA_RANKER_FILE": "seedA.pt",
        "W13C1_EXTRA_CHECKPOINTS": ["seedB.pt", "seedC.pt"],
        "SUBFORMULA_RANKER_WEIGHT": 0.02,
    }
    copied: list[tuple[str, str]] = []

    def _one(name: str) -> Path:
        return tmp_path / name

    def _copy(src: Path, tag: str) -> Path:
        copied.append((src.name, tag))
        return src

    opts = CFG.notebook_stack_options(ns, one_fn=_one, copy_fn=_copy)
    assert opts["subformula_ranker_file"] == f1
    assert opts["w13c1_extra_checkpoints"] == [str(f2), str(f3)]
    assert ("seedB.pt", "w13c1_extra_checkpoints") in copied
    assert ("seedC.pt", "w13c1_extra_checkpoints") in copied


def test_combine_multiseed_zscores_identity_and_scale_invariance() -> None:
    mol_short = np.array([0, 0, 0, 0, 1, 1, 1], dtype=np.int32)
    n_mol = 2
    h2_a = np.array([1.2, 0.4, -0.8, 2.5, 0.1, 1.9, -0.5], dtype=np.float64)
    h1_a = np.array([-2.0, -1.0, -3.5, -0.5, -1.2, -0.3, -2.8], dtype=np.float64)
    raw_a = {
        "h2": h2_a,
        "h1_bce": h1_a,
        "z_h2": np.concatenate([SFR._zscore_1d(h2_a[:4]), SFR._zscore_1d(h2_a[4:])]),
        "z_h1_bce": np.concatenate([SFR._zscore_1d(h1_a[:4]), SFR._zscore_1d(h1_a[4:])]),
    }

    # 1) Single checkpoint is bit-exact identity
    out1 = SFR.combine_multiseed_zscores([raw_a], mol_short, n_mol)
    assert np.array_equal(out1["z_h2"], raw_a["z_h2"])
    assert np.array_equal(out1["z_h1_bce"], raw_a["z_h1_bce"])

    # 2) Duplicate checkpoint gives identical per-query z-scores
    out_dup = SFR.combine_multiseed_zscores([raw_a, raw_a], mol_short, n_mol)
    assert np.max(np.abs(out_dup["z_h2"] - raw_a["z_h2"])) < 1e-12
    assert np.max(np.abs(out_dup["z_h1_bce"] - raw_a["z_h1_bce"])) < 1e-12

    # 3) Scale invariance when checkpoint B has 10x larger spread (>1.25x per AGENTS.md)
    h2_b = 10.0 * h2_a + 7.5
    h1_b = 8.0 * h1_a - 3.0
    raw_b = {
        "h2": h2_b,
        "h1_bce": h1_b,
        "z_h2": np.concatenate([SFR._zscore_1d(h2_b[:4]), SFR._zscore_1d(h2_b[4:])]),
        "z_h1_bce": np.concatenate([SFR._zscore_1d(h1_b[:4]), SFR._zscore_1d(h1_b[4:])]),
    }
    out_scaled = SFR.combine_multiseed_zscores([raw_a, raw_b], mol_short, n_mol)
    assert np.max(np.abs(out_scaled["z_h2"] - raw_a["z_h2"])) < 1e-12
    assert np.max(np.abs(out_scaled["z_h1_bce"] - raw_a["z_h1_bce"])) < 1e-12

    # 4) Variance-locked blend preserves exact stdR == 1.0
    sp_base = np.array([5.0, 4.2, 3.1, 6.0, 2.0, 4.5, 1.0], dtype=np.float64)
    sp_new, stats = SFR.apply_variance_locked_blend(
        sp_base, out_scaled["z_h2"], out_scaled["z_h1_bce"], mol_short, n_mol, weight=0.05, h1_frac=0.25
    )
    assert stats["mean_std_ratio"] == pytest.approx(1.0, abs=1e-9)
    assert stats["max_abs_std_ratio_err"] < 1e-9
    assert np.std(sp_new[:4]) == pytest.approx(np.std(sp_base[:4]), rel=1e-9)
    assert np.std(sp_new[4:]) == pytest.approx(np.std(sp_base[4:]), rel=1e-9)


def test_score_and_blend_shortlist_multiseed_mock(tmp_path: Path, monkeypatch) -> None:
    c1 = tmp_path / "seedA.pt"
    c2 = tmp_path / "seedB.pt"
    c1.write_bytes(b"seedA")
    c2.write_bytes(b"seedB")

    h2_map = {
        "seedA.pt": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64),
        "seedB.pt": np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64),  # 10x scale
    }
    h1_map = {
        "seedA.pt": np.array([-4.0, -3.0, -2.0, -1.0], dtype=np.float64),
        "seedB.pt": np.array([-40.0, -30.0, -20.0, -10.0], dtype=np.float64),
    }

    class _FakeScorer:
        def __init__(self, ckpt_path, device=None):
            self.ckpt_path = Path(ckpt_path)
            self.device = "cpu"
            self.amp_dtype = None
            self._smi_cache = {"CCO": None}

        def score_shortlist(self, **_kw):
            h2 = h2_map[self.ckpt_path.name]
            h1 = h1_map[self.ckpt_path.name]
            return {"h2": h2, "h1_bce": h1, "z_h2": SFR._zscore_1d(h2), "z_h1_bce": SFR._zscore_1d(h1)}

    monkeypatch.setattr(SFR, "SubformulaRankerScorer", _FakeScorer)
    sp_base = np.array([4.0, 3.0, 2.0, 1.0], dtype=np.float64)
    mol_short = np.zeros(4, dtype=np.int32)

    sp_single, _, info_single = SFR.score_and_blend_shortlist(
        ckpt_path=c1, weight=0.05, h1_frac=0.25, sp_base=sp_base, mol_short=mol_short,
        smiles_short=["CCO"] * 4, mol_spectra={}, n_mol=1, log=lambda *_: None,
    )
    sp_ens, _, info_ens = SFR.score_and_blend_shortlist(
        ckpt_path=c1, extra_ckpt_paths=[c2], weight=0.05, h1_frac=0.25, sp_base=sp_base,
        mol_short=mol_short, smiles_short=["CCO"] * 4, mol_spectra={}, n_mol=1, log=lambda *_: None,
    )
    assert "n_checkpoints" not in info_single
    assert info_ens["n_checkpoints"] == 2
    assert len(info_ens["extra_sha256s"]) == 1
    assert np.max(np.abs(sp_ens - sp_single)) < 1e-12


def test_kaggle_upload_ranker_dir_bundles_w13c1_extra_checkpoints(tmp_path: Path, monkeypatch) -> None:
    ranker_src = tmp_path / "ranker_src"
    ranker_src.mkdir()
    ckpt = KU.checkpoint_name()
    base_pt = ranker_src / ckpt
    base_pt.write_bytes(b"base")
    (ranker_src / KU.record_name(ckpt)).write_text(json.dumps({"copy": {"sha256": KU.sha256(base_pt)}}))

    sfr_a = tmp_path / "w13c1_seedA.pt"
    sfr_b = tmp_path / "w13c1_seedB.pt"
    sfr_c = tmp_path / "w13c1_seedC.pt"
    sfr_a.write_bytes(b"sfrA")
    sfr_b.write_bytes(b"sfrB")
    sfr_c.write_bytes(b"sfrC")

    out_ds = tmp_path / "ranker_ds"
    monkeypatch.setattr(KU, "RANKER", ranker_src)
    monkeypatch.setattr(KU, "RANKER_DATASET", out_ds)
    monkeypatch.setattr(KU, "glacier_files", lambda: {})
    monkeypatch.setattr(KU, "wheels", lambda: [])
    monkeypatch.setattr(KU, "further_checkpoints", lambda _w: [])
    monkeypatch.setattr(KU, "notebook_set", lambda _w=None: {"name": "mock", "ranker_files": [], "ranker_sha256s": []})

    out_dir = KU.ranker_dir(
        subformula_ranker_file=f"{sfr_a}:w13c1_seedA.pt",
        w13c1_extra_checkpoints=[sfr_b, sfr_c],
    )
    assert (out_dir / "w13c1_seedA.pt").is_file()
    assert (out_dir / "w13c1_seedB.pt").is_file()
    assert (out_dir / "w13c1_seedC.pt").is_file()
    manifest = json.loads((out_dir / "ranker_manifest.json").read_text())
    assert manifest["files"]["w13c1_seedB.pt"]["sha256"] == KU.sha256(sfr_b)
    assert manifest["files"]["w13c1_seedC.pt"]["sha256"] == KU.sha256(sfr_c)


def test_w14_full_profile_validates_local_and_kaggle() -> None:
    local_cfg = CFG.PipelineConfig.from_profile("w14_full", kaggle_mode=False, resolve_paths=True)
    assert local_cfg.w13c1_use_per_candidate_formula is True
    assert local_cfg.w13c1_infer_missing_adduct is True
    assert local_cfg.w13c1_cond_weight_mode == "mol_top1_pubchem"
    assert local_cfg.w13c1_weight == 0.02
    assert local_cfg.w13c1_weight_pubchem == 0.35
    assert local_cfg.w13c1_extra_checkpoints is None
    assert local_cfg.extlib_gapfill_parquet is not None
    assert local_cfg.deep_reach_multicond_specialist_dir is not None
    assert local_cfg.deep_reach_bayes_allocator_file is not None
    assert local_cfg.deep_reach_predicted_parent_store is None
    assert local_cfg.deep_reach_formula_rescue is False

    k_cfg = CFG.PipelineConfig.from_profile("w14_full", kaggle_mode=True, resolve_paths=False)
    assert k_cfg.deep_reach_bayes_allocator_file == "lf_armB_cap3_rk15_nonsealed.json"
    assert k_cfg.extlib_gapfill_parquet == "extlib_gapfill_0iso.parquet"
    assert k_cfg.subformula_ranker_file == "w13c1_subformula_v2_last.pt"

