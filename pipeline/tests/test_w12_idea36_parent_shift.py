"""Unit & regression tests for Wave 12 Idea #36 (Live Parent GLACIER v2 Double-Differential Shift
+ Pure-NumPy `v1_shift` Specialist Ensemble on top of `reach_v4_unlocked`).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pipeline import config as CFG
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import parent_shift as PS

pytestmark = pytest.mark.slow


def test_config_shift_options_validation_and_profile_load() -> None:
    # Default options leave shift specialist disabled (legacy bit-exact)
    base = CFG.PipelineConfig()
    assert base.deep_reach_shift_specialist_dir is None
    assert base.deep_reach_shift_blend_weight is None

    # Setting shift specialist dir without base specialist dir must raise
    with pytest.raises(ValueError, match="deep_reach_shift_"):
        CFG.PipelineConfig(deep_reach=True, deep_reach_shift_specialist_dir="/tmp/fake").validate()

    # Setting shift blend weight without shift specialist dir must raise
    with pytest.raises(ValueError, match="deep_reach_shift_"):
        CFG.PipelineConfig(
            deep_reach=True,
            deep_reach_specialist_dir="/tmp/base",
            deep_reach_shift_blend_weight=0.5,
        ).validate()

    # Shipped reach_v4_shift profile loads and validates cleanly
    prof = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2_t1c_reach_v4_shift")
    prof.validate()
    assert prof.deep_reach is True
    assert prof.deep_reach_shift_blend_weight == 0.5
    assert "production_specialist_v1_shift" in str(prof.deep_reach_shift_specialist_dir)
    assert prof.deep_reach_tail_kmax == 5
    assert prof.deep_reach_specialist_tier1_prob == 0.96
    assert prof.high_mw_threshold == 500.0


def test_v1_shift_schema_extract_and_pure_numpy_json_roundtrip(tmp_path: Path) -> None:
    assert LIR.FEATURE_SCHEMA_V1_SHIFT == "v1_shift"
    assert len(LIR.SPECIALIST_FEATURES_V1_SHIFT) == len(LIR.SPECIALIST_FEATURES) + 8
    for col in PS.SHIFT_EXTRA_FEATURES:
        assert col in LIR.MONOTONE_POS_FEATURES_V1_SHIFT

    # Empty pool returns (0, 50)
    X_empty = LIR.extract_pool_features([], {}, schema=LIR.FEATURE_SCHEMA_V1_SHIFT)
    assert X_empty.shape == (0, len(LIR.SPECIALIST_FEATURES_V1_SHIFT))

    # Non-empty pool extracts exact 8 shift columns
    novs = [
        {"sp_plus_f": 12.0, "glacier_v2": 0.6, "rk_v": 0.5, "dd_conserved_cos": 0.4, "dd_composite": 0.55, "dd_composite_vs_pool_max": 0.0, "dd_composite_vs_pool_second": 0.25},
        {"sp_plus_f": 10.0, "glacier_v2": 0.4, "rk_v": 0.3, "dd_conserved_cos": 0.1, "dd_composite": 0.30, "dd_composite_vs_pool_max": -0.25, "dd_composite_vs_pool_second": -0.25},
    ]
    X = LIR.extract_pool_features(novs, {"max_known_sp": 11.0}, schema=LIR.FEATURE_SCHEMA_V1_SHIFT)
    assert X.shape == (2, len(LIR.SPECIALIST_FEATURES_V1_SHIFT))
    assert np.isclose(X[0, -3], 0.55)
    assert np.isclose(X[1, -2], -0.25)

    # Fit synthetic v1_shift specialist, save pure-NumPy JSON (no joblib), and verify 0.0 parity
    rng = np.random.default_rng(123)
    X_syn = rng.normal(0.0, 1.0, size=(120, len(LIR.SPECIALIST_FEATURES_V1_SHIFT)))
    y_syn = (X_syn[:, 0] + 0.8 * X_syn[:, -3] + rng.normal(0, 0.3, size=120) > 0.0).astype(np.int64)
    spec = LIR.LocalIsomerSpecialist(random_state=42, feature_schema=LIR.FEATURE_SCHEMA_V1_SHIFT).fit(X_syn, y_syn)
    out_dir = tmp_path / "spec_v1_shift"
    rec = LIR.save_production_specialist(spec, out_dir, parity_X=X_syn, write_joblib=False)
    assert rec["feature_schema"] == LIR.FEATURE_SCHEMA_V1_SHIFT
    assert rec["all_monotone_pos_ge_zero"] is True
    assert rec["hgbr_monotonic_cst_verified"] is True
    assert not (out_dir / "monotone_hgbr.joblib").exists()
    assert (out_dir / "monotone_hgbr.json").is_file()

    reloaded, _, _ = LIR.load_production_specialist(out_dir, prefer_json=True)
    assert reloaded.feature_schema == LIR.FEATURE_SCHEMA_V1_SHIFT
    assert float(np.max(np.abs(spec.predict_proba(X_syn) - reloaded.predict_proba(X_syn)))) <= 1e-12


def test_parent_shift_double_diff_math_and_hide_leak_guard() -> None:
    # Empty spectra -> exact zeros
    assert PS.compute_double_diff_features(
        np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0),
        np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0), 14.01565,
    ) == (0.0, 0.0, 0.0, 0.0, 0.0)

    # Matching methylation shift (+14.01565 Da): conserved peak at 100.05, shifted peak 150.07 -> 164.08565
    par_mz, par_w = PS.prep_spectrum([100.05, 150.07, 200.10], [0.5, 1.0, 0.4])
    prod_mz, prod_w = PS.prep_spectrum([100.05, 164.08565, 214.11565], [0.5, 1.0, 0.4])
    c_cos, g_ov, l_ov, rxn_cos, sim_cos = PS.compute_double_diff_features(
        prod_mz, prod_w, par_mz, par_w, prod_mz, prod_w, par_mz, par_w, 14.01565,
    )
    assert c_cos > 0.99 and g_ov > 0.99 and l_ov > 0.99 and rxn_cos > 0.99 and sim_cos > 0.99

    # Verify attach_live_shift_features respects hide_codes (zero leakage!)
    class _FakeRef:
        n = 1
        adduct_code = {"[M+H]+": 0}
        spectrum_peak_starts = np.array([0, 3], dtype=np.int64)
        spectrum_precursor_mz = np.array([250.1], dtype=np.float64)
        peak_mz = np.array([100.05, 150.07, 200.10], dtype=np.float64)
        peak_intensity = np.array([0.5, 1.0, 0.4], dtype=np.float64)

        def key_index(self, keys):
            return np.array([0 for _ in keys], dtype=np.int64)

        def groups(self, kidxs, acodes):
            return np.array([0], dtype=np.int64), np.array([1], dtype=np.int64)

    q_specs = {"m1": [{"adduct": "[M+H]+", "polarity": "pos", "precursor_mz": 264.11565, "mz": prod_mz, "w": prod_w}]}
    sims = {("PARKEY", "pos"): (par_mz, par_w), ("CANDKEY", "pos"): (prod_mz, prod_w)}
    novs_vis = {"m1": [{"key": "CANDKEY", "smiles": "CCc1ccccc1", "best_parent_key": "PARKEY", "sp_plus_f": 10.0}]}
    PS.attach_live_shift_features(novs_vis, q_specs, _FakeRef(), {"PARKEY": "Cc1ccccc1"}, precomputed_sims=sims)
    assert novs_vis["m1"][0]["dd_composite"] > 0.95

    # Now hide spectrum 0 for m1 (code = m_idx * n_ref + sidx = 0 * 1 + 0 = 0)
    novs_hid = {"m1": [{"key": "CANDKEY", "smiles": "CCc1ccccc1", "best_parent_key": "PARKEY", "sp_plus_f": 10.0}]}
    PS.attach_live_shift_features(
        novs_hid, q_specs, _FakeRef(), {"PARKEY": "Cc1ccccc1"},
        hide_mol_pos={"m1": 0}, hide_codes=np.array([0], dtype=np.int64), precomputed_sims=sims,
    )
    assert novs_hid["m1"][0]["dd_composite"] == 0.0


def test_load_query_spectra_from_parquet_supports_both_schemas(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    p_live = tmp_path / "live_spectra.parquet"
    pq.write_table(
        pa.table({
            "molecule_id": ["m1"],
            "adduct": ["[M+H]+"],
            "precursor_mz": [300.1],
            "ms2_mzs": [[100.05, 150.07]],
            "ms2_normalized_intensities": [[0.5, 1.0]],
        }),
        p_live,
    )
    loaded = PS.load_query_spectra_from_parquet(p_live)
    assert "m1" in loaded and len(loaded["m1"]) == 1 and loaded["m1"][0]["polarity"] == "pos"
    assert len(loaded["m1"][0]["mz"]) == 2

    p_alt = tmp_path / "alt_spectra.parquet"
    pq.write_table(
        pa.table({
            "molecule_id": ["m2"],
            "adduct": ["[M-H]-"],
            "precursor_mz": [298.1],
            "mz": [[99.05, 149.07]],
            "intensity": [[0.4, 1.0]],
        }),
        p_alt,
    )
    loaded2 = PS.load_query_spectra_from_parquet(p_alt)
    assert "m2" in loaded2 and len(loaded2["m2"]) == 1 and loaded2["m2"][0]["polarity"] == "neg"


def test_kaggle_upload_and_notebook_flat_dataset_roundtrip_both_specialists(tmp_path: Path) -> None:
    """Verify kaggle_upload bundles both v1 and pure-NumPy v1_shift specialists without filename
    collision, and notebook_stack_options resolves + loads both schemas cleanly from a flat dataset."""
    import importlib.util
    import shutil

    ku_path = Path(__file__).resolve().parents[2] / "pipeline" / "deploy" / "kaggle_upload.py"
    spec_mod = importlib.util.spec_from_file_location("_test_w12_idea36_ku", ku_path)
    assert spec_mod is not None and spec_mod.loader is not None
    ku = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(ku)

    # 1. Fit synthetic v1 (with joblib+json) and v1_shift (pure-NumPy JSON only, zero joblib)
    rng = np.random.default_rng(7)
    X_v1 = rng.normal(0.0, 1.0, size=(80, len(LIR.SPECIALIST_FEATURES)))
    y = (X_v1[:, 0] + rng.normal(0, 0.3, size=80) > 0.0).astype(np.int64)
    X_sh = np.hstack([X_v1, rng.normal(0.0, 1.0, size=(80, 8))])

    dir_v1 = tmp_path / "src_v1"
    dir_sh = tmp_path / "src_v1_shift"
    m_v1 = LIR.LocalIsomerSpecialist(random_state=42, feature_schema=LIR.FEATURE_SCHEMA_V1).fit(X_v1, y)
    m_sh = LIR.LocalIsomerSpecialist(random_state=42, feature_schema=LIR.FEATURE_SCHEMA_V1_SHIFT).fit(X_sh, y)
    LIR.save_production_specialist(m_v1, dir_v1, parity_X=X_v1, write_joblib=True)
    LIR.save_production_specialist(m_sh, dir_sh, parity_X=X_sh, write_joblib=False)
    assert not (dir_sh / "monotone_hgbr.joblib").exists()

    # 2. Bundle both into one flat Kaggle ranker directory (verify zero filename collisions & zero shift joblib)
    b_v1 = ku.specialist_bundle_files(dir_v1)
    b_sh = ku.shift_specialist_bundle_files(dir_sh)
    assert set(b_v1.keys()).isdisjoint(set(b_sh.keys()))
    assert set(b_sh.keys()) == {"shift_monotone_logistic.json", "shift_monotone_hgbr.json", "shift_specialist.record.json"}
    flat_dir = tmp_path / "flat_ranker_dataset"
    flat_dir.mkdir()
    for dest_name, src_p in {**b_v1, **b_sh}.items():
        shutil.copyfile(src_p, flat_dir / dest_name)

    # 3. Roundtrip wave_d_s4_t1a_v2_t1c_reach_v4_shift through notebook_source + flat-dataset resolver
    kcfg = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2_t1c_reach_v4_shift", kaggle_mode=True)
    stack_in = kcfg.to_stack_options()
    assert stack_in["deep_reach_shift_specialist_dir"] == "production_specialist_v1_shift"
    assert stack_in["deep_reach_shift_blend_weight"] == 0.5

    patched = ku.notebook_source(kcfg.weights, stack_options=stack_in)
    ns: dict[str, object] = {}
    exec(compile(patched, "<reach_v4_shift>", "exec"), ns)

    staged_root = tmp_path / "staged"

    def _flat_one(name: str) -> Path:
        p = flat_dir / name
        if p.exists():
            return p
        if name in ("production_specialist_live_tiered", "production_specialist_v1_shift"):
            raise SystemExit("not found as dir in flat dataset")
        # Return dummy path for other checkpoints not needed by specialist loading
        dummy = tmp_path / "dummy_inputs" / name
        dummy.parent.mkdir(parents=True, exist_ok=True)
        dummy.write_bytes(b"")
        return dummy

    def _real_copy(src: Path, tag: str) -> Path:
        dst = staged_root / tag / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        return dst

    out = ns["stack_options"](one_fn=_flat_one, copy_fn=_real_copy)
    v1_staged = Path(out["deep_reach_specialist_dir"])
    sh_staged = Path(out["deep_reach_shift_specialist_dir"])
    assert v1_staged != sh_staged
    assert not (sh_staged / "monotone_hgbr.joblib").exists()

    # 4. Actually load BOTH staged specialists via production loader (pure-NumPy JSON, zero joblib!)
    loaded_v1, _, _ = LIR.load_production_specialist(v1_staged, prefer_json=True)
    loaded_sh, _, _ = LIR.load_production_specialist(sh_staged, prefer_json=True)
    assert loaded_v1.feature_schema == LIR.FEATURE_SCHEMA_V1
    assert loaded_sh.feature_schema == LIR.FEATURE_SCHEMA_V1_SHIFT
    assert float(np.max(np.abs(m_v1.predict_proba(X_v1) - loaded_v1.predict_proba(X_v1)))) <= 1e-12
    assert float(np.max(np.abs(m_sh.predict_proba(X_sh) - loaded_sh.predict_proba(X_sh)))) <= 1e-12
