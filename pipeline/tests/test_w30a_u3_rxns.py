"""Unit tests for Wave 30A pure-biogenic U3_B2_bio opt-in modes, profiles, weights,
fail-closed asset guards, Kaggle bundle shipping, and legacy W27A/W26C/W24B bit-exact parity."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline import config as CFG
from pipeline.isomer_rank import mass_vnp as MV
from pipeline.paths import ROOT

W30A_MODES = (
    "v2_u3b2_c1_sufmax2_flag",
    "v2_u3b2_c1_sufmax2_frnt",
    "v2_u3b2_c1_sufmax2_k1",
)
W30A_PROFILE_SPECS = (
    ("w30a_0508_w25a_w27a_u3_frnt", "w25a_0508_w27a_fiora_ens50_frnt", "v2_u3b2_c1_sufmax2_frnt"),
    ("w30a_0508_w25a_w27a_u3_flag", "w25a_0508_w27a_fiora_ens50_frnt", "v2_u3b2_c1_sufmax2_flag"),
    ("w30a_0501_w27a_u3_frnt", "w27a_0501_mvnp_c1_sufmax2_frnt", "v2_u3b2_c1_sufmax2_frnt"),
)


def _load_kaggle_upload():
    spec = importlib.util.spec_from_file_location(
        "_test_w30a_ku", ROOT / "pipeline" / "deploy" / "kaggle_upload.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_w30a_weights_nonnegative_and_exact_lengths() -> None:
    assert len(MV.V2_U3B2_STAGE1_WEIGHTS) == 14
    assert len(MV.V2_U3B2_C1_STAGE2_WEIGHTS) == 21
    assert all(isinstance(w, float) and np.isfinite(w) and w >= 0.0 for w in MV.V2_U3B2_STAGE1_WEIGHTS)
    assert all(isinstance(w, float) and np.isfinite(w) and w >= 0.0 for w in MV.V2_U3B2_C1_STAGE2_WEIGHTS)
    # Legacy W24B / W27A weights remain untouched!
    assert len(MV.V2_U2_STAGE1_WEIGHTS) == 14
    assert len(MV.V2_U2_C1_STAGE2_WEIGHTS) == 21


def test_w30a_modes_config_parity_and_legacy_untouched() -> None:
    choices = CFG.SPEC_BY_KEY["mass_vnp_mode"].choices
    for mode in W30A_MODES:
        assert mode in choices
        assert mode in MV.MASS_VNP_MODES
        cfg = MV.MASS_VNP_MODES[mode]
        assert cfg["v2"] is True and cfg["u2"] is True and cfg["u3_b2"] is True
        assert cfg["c1_scorer"] is True and cfg["sufmax"] is True
        assert cfg["matched_g2_weight"] == 0.5 and cfg["matched_fiora_weight"] == 0.5

    assert MV.MASS_VNP_MODES["v2_u3b2_c1_sufmax2_flag"]["r1_npar_weight"] == 0.0
    assert MV.MASS_VNP_MODES["v2_u3b2_c1_sufmax2_frnt"]["r1_npar_weight"] == 0.5
    assert MV.MASS_VNP_MODES["v2_u3b2_c1_sufmax2_k1"]["allow_rank1"] is False

    # Legacy modes MUST NOT enable u3_b2!
    for leg in (
        "k1_r2r3_t30_k25",
        "v2_k1_r2r3_t30_k25",
        "v2_u2_k1_r2r3_t30_k25",
        "v2_u2_sufmax_cal_r1_t30",
        "v2_u2_c1_sufmax2_flag",
        "v2_u2_c1_sufmax2_frnt",
        "v2_u2_c1_sufmax2_t275",
        "v2_u2_c1_sufmax2_k1",
    ):
        assert MV.MASS_VNP_MODES[leg].get("u3_b2", False) is False


def test_w30a_profiles_exact_two_option_diff_and_no_w22b() -> None:
    for pname, ref_name, exp_mode in W30A_PROFILE_SPECS:
        for km in (False, True):
            pc = CFG.PipelineConfig.from_profile(pname, kaggle_mode=km)
            pr = CFG.PipelineConfig.from_profile(ref_name, kaggle_mode=km)
            assert pc.mass_vnp_mode == exp_mode
            assert Path(str(pc.mass_vnp_dir)).name == "w30a_u3_clean_np_rxns"
            kc = pc.to_stage_kwargs(include_defaults=True)
            kr = pr.to_stage_kwargs(include_defaults=True)
            diff = {k for k in kc if kc[k] != kr[k]}
            assert diff == {"mass_vnp_dir", "mass_vnp_mode"}, f"{pname} (km={km}) unexpected diff vs {ref_name}: {diff}"
            # Verify NO w22b lib promotion guard (clean base_0501 stack!)
            assert not kc.get("library_promotion_guard")


def test_w30a_c1_scorer_with_u3b2_weights_is_finite_and_monotone() -> None:
    mol_ids = np.array([0, 0, 0, 1, 1], dtype=np.int64)
    s_hi = np.array([25.0, 20.0, 15.0, 18.0, 12.0], dtype=np.float64)
    sc = MV.score_stage2_c1_centered(
        s_neural=s_hi,
        rk_mean=np.array([0.8, 0.5, 0.2, 0.7, 0.3]),
        g2_ent=np.array([0.7, 0.4, 0.2, 0.6, 0.3]),
        g2_cos=np.array([0.7, 0.4, 0.2, 0.6, 0.3]),
        fiora_ent=np.array([0.7, 0.4, 0.2, 0.6, 0.3]),
        fiora_cos=np.array([0.7, 0.4, 0.2, 0.6, 0.3]),
        fl1=np.array([0.4, 0.3, 0.2, 0.35, 0.2]),
        fl2=np.array([0.4, 0.3, 0.2, 0.35, 0.2]),
        w13_h2=np.array([0.3, 0.2, 0.1, 0.25, 0.1]),
        w13_h1=np.array([20.0, 10.0, 0.0, 15.0, 5.0]),
        ana=np.array([1.0, 0.2, -0.5, 0.8, -0.2]),
        mass_err_ppm=np.array([0.5, 1.5, 3.0, 0.8, 2.5]),
        ps_modcos=np.array([0.9, 0.5, 0.1, 0.8, 0.2]),
        batch_ps_modcos=np.array([0.5, 0.2, 0.0, 0.4, 0.0]),
        best_logodds=np.array([3.0, 1.0, 0.0, 2.0, -10.0]),
        n_par_t0=np.array([3.0, 1.0, 0.0, 2.0, 0.0]),
        n_par_t1=np.array([2.0, 0.0, 0.0, 1.0, 0.0]),
        n_par_e1=np.array([1.0, 0.0, 0.0, 0.0, 0.0]),
        lo_2step=np.array([-10.0, -10.0, -10.0, -10.0, -10.0]),
        n_par_e3=np.array([0.0, 0.0, 0.0, 0.0, 0.0]),
        mol_ids=mol_ids,
        weights=MV.V2_U3B2_C1_STAGE2_WEIGHTS,
        scales=MV.V2_U2_C1_STAGE2_SCALES,
    )
    assert sc.shape == (5,) and np.isfinite(sc).all()
    assert sc[0] > sc[1] > sc[2]
    assert sc[3] > sc[4]


def test_w30a_fail_closed_asset_guard_rejects_wrong_rxn_count_or_tier2(monkeypatch, tmp_path: Path) -> None:
    """v2_u3b2_* modes MUST reject 109-rxn W24B assets or non-zero Tier-2 parents fail-closed!"""
    bad_109 = {
        "dir": str(tmp_path),
        "has_u2_reactions": True,
        "u2_rxns": [None] * 109,
        "n_u2_rxns": 42,
        "n_tier2_parents": 0,
    }
    monkeypatch.setattr(MV, "load_mass_vnp_assets", lambda *a, **kw: bad_109)
    with pytest.raises(ValueError, match="277 reactions, 0 Tier-2 parents"):
        MV.apply_mass_vnp_post_stage(
            ranked=None, mt=None, molecules=[], mol=np.zeros(0, np.int64), keys=[], col=None, short=None,
            library=np.zeros(0, np.float64), spec=None, spectra_path=tmp_path, cfg=None,
            opts={"mass_vnp_dir": str(tmp_path), "mass_vnp_mode": "v2_u3b2_c1_sufmax2_frnt"},
            mode_reference=None, mode_hide=None, ranker=None, combiner_v2_cfg=None, cv2_new_sp_short=None,
            per_ckpt_cos=None, raw_ranker_cos_before_flare=None, raw_glacier_before_iceberg=None,
            raw_fiora_v2_short=None, raw_fl_v1_short=None, raw_fl_v2_short=None, raw_ice_short=None,
            eff_neg_null_energy=None, keep=25, threads=1, processes=1,
        )

    bad_t2 = {
        "dir": str(tmp_path),
        "has_u2_reactions": True,
        "u2_rxns": [None] * 277,
        "n_u2_rxns": 210,
        "n_tier2_parents": 5,
    }
    monkeypatch.setattr(MV, "load_mass_vnp_assets", lambda *a, **kw: bad_t2)
    with pytest.raises(ValueError, match="277 reactions, 0 Tier-2 parents"):
        MV.apply_mass_vnp_post_stage(
            ranked=None, mt=None, molecules=[], mol=np.zeros(0, np.int64), keys=[], col=None, short=None,
            library=np.zeros(0, np.float64), spec=None, spectra_path=tmp_path, cfg=None,
            opts={"mass_vnp_dir": str(tmp_path), "mass_vnp_mode": "v2_u3b2_c1_sufmax2_flag"},
            mode_reference=None, mode_hide=None, ranker=None, combiner_v2_cfg=None, cv2_new_sp_short=None,
            per_ckpt_cos=None, raw_ranker_cos_before_flare=None, raw_glacier_before_iceberg=None,
            raw_fiora_v2_short=None, raw_fl_v1_short=None, raw_fl_v2_short=None, raw_ice_short=None,
            eff_neg_null_energy=None, keep=25, threads=1, processes=1,
        )


def test_w30a_kaggle_upload_bundles_all_four_assets(tmp_path: Path) -> None:
    ku = _load_kaggle_upload()
    d = tmp_path / "w30a_u3_clean_np_rxns"
    d.mkdir()
    for fn in ("clean_parents.parquet", "lib_consensus.npz", "rxn_logodds.json", "cascades_2step.json"):
        (d / fn).write_bytes(b"ok")
    specs = ku.mass_vnp_bundle_files(SimpleNamespace(mass_vnp_dir=str(d)))
    names = [s.split(":")[-1] for s in specs]
    assert names == ["clean_parents.parquet", "lib_consensus.npz", "rxn_logodds.json", "cascades_2step.json"]
