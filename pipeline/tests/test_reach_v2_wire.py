"""Unit & integration tests for Unified Track 2 Reach v2 production wiring."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import pipeline.config as CFG
from pipeline.isomer_rank import deep_reach_stage as DRS
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.paths import INPUTS, ROOT

KAGGLE_UPLOAD_PATH = ROOT / "pipeline" / "deploy" / "kaggle_upload.py"
PROD_SPEC_DIR = INPUTS / "track2_deep_reach_wide" / "production_specialist"
PROD_MMP_LIB = INPUTS / "track2_mmp_edit" / "coconut_mmp_lib.json"


def _load_kaggle_upload():
    spec = importlib.util.spec_from_file_location("_test_reach_v2_ku", KAGGLE_UPLOAD_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_legacy_profiles_remain_bit_exact_with_reach_v2_defaults() -> None:
    """`wave_d_s4_t1a` and `wave_d_s4_t1a_deep_reach` stay untouched with Reach v2 defaults OFF."""
    base = CFG.PipelineConfig.from_profile("wave_d_s4_t1a", kaggle_mode=False)
    assert base.deep_reach is False
    assert base.deep_reach_stage1_mode == "ens4"
    assert base.deep_reach_vnp1_cap == 4
    assert base.deep_reach_vnp2_cap == 2
    assert base.deep_reach_regio_cap == 2
    assert base.deep_reach_glyco_recomb is False
    assert base.deep_reach_mmp_edit is False
    assert base.deep_reach_mmp_lib is None
    assert base.deep_reach_specialist_dir is None
    assert base.deep_reach_specialist_prob_threshold == pytest.approx(0.12)
    assert base.deep_reach_regio_slot_margin == pytest.approx(2.5)

    legacy_dr = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_deep_reach", kaggle_mode=False)
    assert legacy_dr.deep_reach is True
    assert legacy_dr.deep_reach_stage1_mode == "ens4"
    assert legacy_dr.deep_reach_vnp1_cap == 4
    assert legacy_dr.deep_reach_vnp2_cap == 2
    assert legacy_dr.deep_reach_regio_cap == 2
    assert legacy_dr.deep_reach_glyco_recomb is False
    assert legacy_dr.deep_reach_mmp_edit is False
    assert legacy_dr.deep_reach_specialist_dir is None


def test_reach_v2_profiles_load_validate_and_roundtrip_notebook() -> None:
    """Both Reach v2 production profiles load cleanly and round-trip through Kaggle notebook rendering."""
    ku = _load_kaggle_upload()

    def _fake_one(name: str) -> Path:
        return Path("/fake_kaggle_input") / name

    def _fake_copy(src: Path, tag: str) -> Path:
        return Path("/fake_tmp") / tag / src.name

    for pname, expect_bdn in (
        ("wave_d_s4_t1a_reach_v2", False),
        ("wave_d_s4_t1a_v2_t1c_reach_v2", True),
    ):
        local = CFG.PipelineConfig.from_profile(pname, kaggle_mode=False)
        assert local.deep_reach is True
        assert local.batch_delta_net is expect_bdn
        assert local.deep_reach_stage1_mode == "flare_v2"
        assert (local.deep_reach_vnp1_cap, local.deep_reach_vnp2_cap, local.deep_reach_regio_cap) == (10, 6, 10)
        assert local.deep_reach_glyco_recomb is True
        assert local.deep_reach_mmp_edit is True
        assert local.deep_reach_mmp_lib == str(INPUTS / "track2_mmp_edit" / "coconut_mmp_lib.json")
        assert local.deep_reach_specialist_dir == str(INPUTS / "track2_deep_reach_wide" / "production_specialist")
        assert local.deep_reach_specialist_prob_threshold == pytest.approx(0.12)
        assert local.deep_reach_regio_slot_margin == pytest.approx(2.5)

        kcfg = CFG.PipelineConfig.from_profile(pname, kaggle_mode=True)
        stack_in = kcfg.to_stack_options()
        assert stack_in["deep_reach_mmp_lib"] == "coconut_mmp_lib.json"
        assert stack_in["deep_reach_specialist_dir"] == "production_specialist"

        patched = ku.notebook_source(kcfg.weights, stack_options=stack_in)
        ns: dict[str, Any] = {}
        exec(compile(patched, f"<{pname}>", "exec"), ns)
        out = ns["stack_options"](one_fn=_fake_one, copy_fn=_fake_copy)
        assert out["deep_reach"] is True
        assert out["deep_reach_stage1_mode"] == "flare_v2"
        assert out["deep_reach_glyco_recomb"] is True
        assert out["deep_reach_mmp_edit"] is True
        assert Path(out["deep_reach_mmp_lib"]).name == "coconut_mmp_lib.json"
        assert Path(out["deep_reach_specialist_dir"]).name == "production_specialist"

        # Flat Kaggle dataset fallback for specialist_dir (when only the 3 specialist files exist flat in ranker/)
        copied_sources: list[Path] = []

        def _flat_one(name: str) -> Path:
            if name == "production_specialist":
                raise SystemExit("not found as dir")
            return Path("/fake_kaggle_input/ranker") / name

        def _rec_copy(src: Path, tag: str) -> Path:
            copied_sources.append(src)
            return Path("/fake_tmp") / tag / src.name

        out_flat = ns["stack_options"](one_fn=_flat_one, copy_fn=_rec_copy)
        assert Path(out_flat["deep_reach_specialist_dir"]) == Path("/fake_tmp/deep_reach_specialist_dir")
        spec_copied = [p.name for p in copied_sources if p.parent == Path("/fake_kaggle_input/ranker") and p.name in ("monotone_logistic.json", "monotone_hgbr.joblib", "specialist.record.json")]
        assert spec_copied == ["monotone_logistic.json", "monotone_hgbr.joblib", "specialist.record.json"]
        assert Path("/fake_kaggle_input/ranker") not in copied_sources


def test_reach_v2_options_require_deep_reach() -> None:
    """Any Reach v2 option without `deep_reach=True` is refused by `PipelineConfig.validate()`."""
    for key, val in (
        ("deep_reach_stage1_mode", "flare_v2"),
        ("deep_reach_vnp1_cap", 10),
        ("deep_reach_vnp2_cap", 6),
        ("deep_reach_regio_cap", 10),
        ("deep_reach_glyco_recomb", True),
        ("deep_reach_mmp_edit", True),
        ("deep_reach_mmp_lib", "$INPUTS/track2_mmp_edit/coconut_mmp_lib.json"),
        ("deep_reach_specialist_dir", "$INPUTS/track2_deep_reach_wide/production_specialist"),
        ("deep_reach_specialist_prob_threshold", 0.20),
        ("deep_reach_regio_slot_margin", 2.0),
    ):
        with pytest.raises(ValueError, match="require --deep-reach"):
            CFG.PipelineConfig.from_dict({key: val})


def test_merge_reach_v2_sources_and_specialist_feature_extraction() -> None:
    """`glyco_recomb` and `mmp_edit` source tags extract cleanly into `LocalIsomerSpecialist` with 0 NaN/Inf."""
    base_merged = {
        "m1": [
            {
                "molecule_id": "m1",
                "key": "VNP1KEYAAAAAAA",
                "smiles": "COc1ccccc1",
                "formula_key": 100,
                "sources": ["vnp_1step"],
                "primary_source": "vnp_1step",
                "has_vnp1": True,
                "has_vnp2": False,
                "has_regio": False,
                "parent_modcos": 0.78,
                "parent_n_matched": 6,
                "n_routes": 2,
                "min_seed_rank": 99,
            }
        ]
    }
    glyco_by_mol = {
        "m1": [
            {
                "molecule_id": "m1",
                "key": "GLYCOPARENTAAA",
                "smiles": "Oc1ccccc1OC1OC(CO)C(O)C(O)C1O",
                "formula_key": 100,
                "sources": ["glyco_parent"],
                "has_glyco_parent": True,
                "has_glyco_core": False,
                "parent_modcos": 0.72,
                "parent_n_matched": 4,
                "n_routes": 1,
                "min_seed_rank": 99,
                "best_reaction": "o_hexosylation",
            },
            {
                "molecule_id": "m1",
                "key": "GLYCOCOREAAAAA",
                "smiles": "Oc1cccc(O)c1",
                "formula_key": 100,
                "sources": ["glyco_core"],
                "has_glyco_parent": False,
                "has_glyco_core": True,
                "parent_modcos": 0.0,
                "parent_n_matched": 0,
                "n_routes": 1,
                "min_seed_rank": 2,
                "best_reaction": "migrate_hexose",
            },
        ]
    }
    mmp_by_mol = {
        "m1": [
            {
                "key": "VNP1KEYAAAAAAA",  # overlaps with vnp_1step -> multi-source consensus!
                "smiles": "COc1ccccc1",
                "formula_key": 100,
                "sources": ["mmp_ref_parent"],
                "mmp_parent_modcos": 0.81,
                "mmp_count": 40,
                "mmp_type": "rgroup_swap",
                "n_routes": 1,
            },
            {
                "key": "MMPSEEDAAAAAAA",
                "smiles": "Cc1ccccc1O",
                "formula_key": 100,
                "sources": ["mmp_seed_df0"],
                "mmp_parent_modcos": 0.0,
                "mmp_count": 25,
                "mmp_type": "rgroup_swap",
                "n_routes": 1,
                "seed_rank": 1,
            },
        ]
    }

    merged = DRS.merge_reach_v2_sources(["m1"], base_merged, glyco_by_mol=glyco_by_mol, mmp_by_mol=mmp_by_mol)
    rows = merged["m1"]
    assert len(rows) == 4
    by_k = {r["key"]: r for r in rows}

    # Overlap sums routes and promotes max modcos
    ov = by_k["VNP1KEYAAAAAAA"]
    assert ov["has_vnp1"] is True and ov["has_mmp_parent"] is True
    assert ov["n_routes"] == 3
    assert ov["parent_modcos"] == pytest.approx(0.81)

    # Add synthetic Stage-2 channels and verify extract_pool_features + zero-harm admission
    for i, r in enumerate(rows):
        r.update({
            "sp_plus_f": 14.0 - i * 0.5,
            "sp_neural": 14.0 - i * 0.5,
            "rk_v": 0.65 - i * 0.05,
            "glacier_v2": 0.70 - i * 0.05,
            "flare_v1": 0.60,
            "flare_v2": 0.62,
            "iceberg_bf": float("nan"),
        })

    known_ctx = {
        "max_known_sp": 11.0,
        "top5_known_sp": 11.0,
        "med_known_sp": 9.0,
        "top1_known_sp": 11.0,
        "max_known_glacier_v2": 0.60,
        "max_known_rk_v": 0.55,
        "max_known_flare_v1": 0.55,
        "max_known_flare_v2": 0.55,
    }
    X = LIR.extract_pool_features(rows, known_ctx)
    assert X.shape == (4, len(LIR.SPECIALIST_FEATURES))
    assert np.isfinite(X).all()

    idx_v1 = LIR.SPECIALIST_FEATURES.index("has_vnp1")
    idx_rg = LIR.SPECIALIST_FEATURES.index("has_regio")
    idx_multi = LIR.SPECIALIST_FEATURES.index("multi_src")
    row_idx = {r["key"]: i for i, r in enumerate(rows)}
    assert X[row_idx["VNP1KEYAAAAAAA"], idx_multi] == 1.0
    assert X[row_idx["GLYCOPARENTAAA"], idx_v1] == 1.0
    assert X[row_idx["GLYCOCOREAAAAA"], idx_rg] == 1.0
    assert X[row_idx["MMPSEEDAAAAAAA"], idx_rg] == 1.0

    # Zero-harm admission invariants with specialist policy
    known_rows = [
        {"molecule_id": "m1", "key": f"KNOWN{i:09d}", "promoted": (i == 1), "formula_key": 100, "formula_rank": 1, "formula": 0.0, "sp_plus_f": 11.0 - 0.5 * i}
        for i in range(1, 12)
    ]
    pol = LIR.SpecialistAdmissionPolicy(
        kmax=2, protect_top_m=2, min_place=4, protect_library_hits=True,
        prob_threshold_slot1=0.12, prob_threshold_slot2=0.12, sp_slot_margin=1.0, regio_slot_margin=2.5,
    )
    probs = [0.60, 0.55, 0.50, 0.45]
    admitted = LIR.admit_specialist_candidates(known_rows, rows, probs, pol, top_k=25)
    # Ranks 1..3 untouched
    assert [r["key"] for r in admitted[:3]] == ["KNOWN000000001", "KNOWN000000002", "KNOWN000000003"]
    gens = [r for r in admitted if r.get("is_generated")]
    assert 1 <= len(gens) <= 2
    assert all(r["rank"] >= 4 for r in gens)
    assert all(r["prior"] == 0.0 for r in gens)
    assert all(not r["promoted"] for r in gens)
    # Glyco parent gets clean source tag
    assert any(r["source"] == "local_spec_glyco_parent" for r in gens)


@pytest.mark.skipif(not PROD_SPEC_DIR.is_dir(), reason="installed production_specialist missing")
def test_production_specialist_loads_and_scores_cleanly() -> None:
    """Installed production `LocalIsomerSpecialist` loads, verifies Gate #5 monotonicity, and scores finite probs."""
    spec, pol, rec = LIR.load_production_specialist(PROD_SPEC_DIR)
    assert rec["all_monotone_pos_ge_zero"] is True
    assert rec["hgbr_monotonic_cst_verified"] is True
    assert pol.kmax <= 2 and pol.protect_top_m >= 2 and pol.min_place >= 3
    X = np.zeros((3, len(LIR.SPECIALIST_FEATURES)), dtype=np.float64)
    p = spec.predict_proba(X)
    assert p.shape == (3,)
    assert np.isfinite(p).all()
    assert ((p >= 0.0) & (p <= 1.0)).all()


def test_notebook_stack_options_flat_fallback_never_copies_parent_pt_files(tmp_path: Path) -> None:
    """Flat fallback in `notebook_stack_options` copies ONLY the 3 specialist files, never sibling `.pt` files."""
    import shutil

    ranker_in = tmp_path / "kaggle_input" / "mass-spec-ranker"
    ranker_in.mkdir(parents=True)
    (ranker_in / "huge_checkpoint.pt").write_bytes(b"PT_DO_NOT_COPY")
    for fn in ("monotone_logistic.json", "monotone_hgbr.joblib", "specialist.record.json"):
        (ranker_in / fn).write_text(f"stub:{fn}", encoding="utf-8")

    tmp_dst_root = tmp_path / "tmp_out"

    def _one(name: str) -> Path:
        cand = ranker_in / name
        if cand.exists():
            return cand
        raise SystemExit(f"missing {name}")

    def _copy(src: Path, tag: str) -> Path:
        assert src.is_file(), f"must copy individual specialist files, not directory {src}"
        dst_dir = tmp_dst_root / tag
        dst_dir.mkdir(parents=True, exist_ok=True)
        return Path(shutil.copyfile(src, dst_dir / src.name))

    opts = CFG.notebook_stack_options({"DEEP_REACH_SPECIALIST_DIR": "production_specialist"}, one_fn=_one, copy_fn=_copy)
    out_dir = Path(opts["deep_reach_specialist_dir"])
    assert out_dir == tmp_dst_root / "deep_reach_specialist_dir"
    copied_names = sorted(p.name for p in out_dir.iterdir())
    assert copied_names == ["monotone_hgbr.joblib", "monotone_logistic.json", "specialist.record.json"]
    assert not (out_dir / "huge_checkpoint.pt").exists()


def test_kaggle_upload_cli_parses_and_forwards_reach_v2_bundle_flags(tmp_path: Path, monkeypatch) -> None:
    """`kaggle_upload.py` CLI parses and forwards `--deep-reach-mmp-lib-file` and `--deep-reach-specialist-dir`."""
    ku = _load_kaggle_upload()
    mmp_f = tmp_path / "coconut_mmp_lib.json"
    mmp_f.write_text("{}", encoding="utf-8")
    sp_d = tmp_path / "production_specialist"
    sp_d.mkdir()
    for fn in ("monotone_logistic.json", "monotone_hgbr.joblib", "specialist.record.json"):
        (sp_d / fn).write_text("{}", encoding="utf-8")

    # 1. Explicit CLI flags parse & forward into ranker_dir()
    ap = ku.build_arg_parser()
    parsed = ap.parse_args([
        "prepare",
        "--profile", "wave_d_s4_t1a_reach_v2",
        "--deep-reach-mmp-lib-file", str(mmp_f),
        "--deep-reach-specialist-dir", str(sp_d),
    ])
    assert parsed.deep_reach_mmp_lib_file == str(mmp_f)
    assert parsed.deep_reach_specialist_dir == str(sp_d)

    captured: dict[str, Any] = {}

    def _fake_code_dir() -> Path:
        return tmp_path / "code"

    def _fake_ranker_dir(weights=None, np_scores=None, **kw) -> Path:
        captured["weights"] = weights
        captured.update(kw)
        return tmp_path / "ranker"

    def _fake_obtainable_dir(src=None) -> Path:
        return tmp_path / "obtainable"

    monkeypatch.setattr(ku, "code_dir", _fake_code_dir)
    monkeypatch.setattr(ku, "ranker_dir", _fake_ranker_dir)
    monkeypatch.setattr(ku, "obtainable_dir", _fake_obtainable_dir)
    monkeypatch.setattr(
        "sys.argv",
        [
            "kaggle_upload.py", "prepare",
            "--profile", "wave_d_s4_t1a_reach_v2",
            "--deep-reach-mmp-lib-file", str(mmp_f),
            "--deep-reach-specialist-dir", str(sp_d),
        ],
    )
    ku.main()
    assert captured["deep_reach_mmp_lib_file"] == str(mmp_f)
    assert captured["deep_reach_specialist_dir"] == str(sp_d)

    # 2. Profile-only `prepare --profile wave_d_s4_t1a_reach_v2` auto-populates installed local assets when present
    if PROD_MMP_LIB.is_file() and PROD_SPEC_DIR.is_dir():
        captured.clear()
        monkeypatch.setattr("sys.argv", ["kaggle_upload.py", "prepare", "--profile", "wave_d_s4_t1a_reach_v2"])
        ku.main()
        assert captured["deep_reach_mmp_lib_file"] == str(PROD_MMP_LIB)
        assert captured["deep_reach_specialist_dir"] == str(PROD_SPEC_DIR)
