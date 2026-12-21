"""Comprehensive tests for Wave 36A declarative `extra_forward_spec/v1` runner, `glacier_slot` vs
`combiner_v2` wiring, T4 native FP32 hardware-capability guard, lazy imports, Kaggle bundling, and
exact `mass_vnp` DB anchor preservation.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from pipeline import config as CFG
from pipeline.extra_forward import runner as EF
from pipeline.isomer_rank import fusion, spectral_combiner_v2 as scv2
from pipeline.paths import INPUTS, ROOT


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _load_kaggle_upload():
    p = ROOT / "pipeline" / "deploy" / "kaggle_upload.py"
    spec = importlib.util.spec_from_file_location("_kaggle_upload_ef_test", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _make_tiny_fiora_g3_ckpt(tmp_path: Path) -> Path:
    from pipeline.fiora_g3.model import FioraG3Config, FioraG3Model, save_checkpoint

    torch.manual_seed(11)
    cfg = FioraG3Config(
        d_model=32, d_edge=16, n_layers=2, n_heads=4, d_ff=64, d_film=16,
        d_frag=32, n_frag_layers=1, n_frag_heads=4, d_frag_ff=64,
        max_frags=64, max_spd=8, dropout=0.0,
    )
    mdl = FioraG3Model(cfg).eval()
    p = tmp_path / "tiny_fg3.pt"
    save_checkpoint(p, mdl, ema_state=mdl.state_dict(), meta={"default_metric": "entropy"})
    return p


def _make_tiny_ringexo_ckpt(tmp_path: Path) -> Path:
    from pipeline.ringexo_fwd.model import RingExoConfig, RingExoFwdModel, save_checkpoint

    torch.manual_seed(22)
    cfg = RingExoConfig(
        d_atom=32, d_bond=16, d_ring=16, d_lg=16, n_layers=2,
        d_atom_ff=64, d_bond_ff=32, d_film=16,
        d_frag=32, n_frag_layers=1, n_frag_heads=4, d_frag_ff=64,
        max_frags=64, max_rings=12, dropout=0.0,
    )
    mdl = RingExoFwdModel(cfg).eval()
    p = tmp_path / "tiny_rx.pt"
    save_checkpoint(p, mdl, ema_state=mdl.state_dict(), meta={"default_metric": "entropy"})
    return p


def _make_tiny_subdag_ckpt(tmp_path: Path) -> Path:
    from pipeline.subdag_fwd.model import SubDAGConfig, SubDAGModel, save_checkpoint

    torch.manual_seed(33)
    cfg = SubDAGConfig(
        d_model=32, d_edge=16, n_mpnn_layers=2, n_mpnn_heads=4, d_ff=64, d_film=16,
        d_frag=32, d_dag_edge=16, n_dag_layers=1, d_frag_ff=64,
        max_frags=64, dropout=0.0,
    )
    mdl = SubDAGModel(cfg).eval()
    p = tmp_path / "tiny_sd.pt"
    save_checkpoint(p, mdl, epoch=1, global_step=1, ema_state=mdl.state_dict())
    return p


def test_config_line_cap_and_extra_forward_validation() -> None:
    cfg_lines = len((ROOT / "pipeline" / "config.py").read_text(encoding="utf-8").splitlines())
    assert cfg_lines < 1000, f"pipeline/config.py must stay < 1000 lines, got {cfg_lines}"

    default_cfg = CFG.PipelineConfig()
    assert default_cfg.extra_forward_spec is None

    # Requires spectral_combiner_v2
    with pytest.raises(ValueError, match="extra_forward_spec requires spectral_combiner_v2"):
        CFG.PipelineConfig.from_dict({"extra_forward_spec": "spec.json"})

    # Mutually exclusive with active fiora_g3_weight > 0
    with pytest.raises(ValueError, match="cannot be combined with fiora_g3_weight > 0"):
        CFG.PipelineConfig.from_dict({
            "spectral_combiner_v2": "cv2.json",
            "extra_forward_spec": "spec.json",
            "fiora_g3_checkpoint": "fg3.pt",
            "fiora_g3_weight": 0.18,
        })

    # Exact 1-variable profile isolation check against w20c & w30a baselines!
    base_w20c = json.loads((ROOT / "pipeline" / "profiles" / "w20c_0501_mass_vnp_v2.json").read_text(encoding="utf-8"))["options"]
    p_w20c = json.loads((ROOT / "pipeline" / "profiles" / "w36a_0508_w20c_gslot_fg3s2_rx.json").read_text(encoding="utf-8"))["options"]
    diff_keys = {k for k in set(base_w20c) | set(p_w20c) if base_w20c.get(k) != p_w20c.get(k)}
    assert diff_keys == {"extra_forward_spec"}

    base_w30a = json.loads((ROOT / "pipeline" / "profiles" / "w30a_0508_r2r3_k1.json").read_text(encoding="utf-8"))["options"]
    p_w30a = json.loads((ROOT / "pipeline" / "profiles" / "w36a_0508_w30a_gslot_fg3s2_rx.json").read_text(encoding="utf-8"))["options"]
    diff_keys_30 = {k for k in set(base_w30a) | set(p_w30a) if base_w30a.get(k) != p_w30a.get(k)}
    assert diff_keys_30 == {"extra_forward_spec"}

    # Both base w36a profiles AND all 3 Phase-4 w30a profiles have exact 1-option isolation (`extra_forward_spec` ONLY!)
    c20 = CFG.PipelineConfig.from_profile("w36a_0508_w20c_gslot_fg3s2_rx")
    c30 = CFG.PipelineConfig.from_profile("w36a_0508_w30a_gslot_fg3s2_rx")
    assert c20.extra_forward_spec is not None and Path(c20.extra_forward_spec).is_file()
    assert c30.extra_forward_spec == c20.extra_forward_spec

    for pname in (
        "w36a_0510_w30a_gslot_3fam_sdhyb",
        "w36a_0510_w30a_gslot_3fam_sdent",
        "w36a_0510_w30a_gslot_fg040_rx035",
    ):
        opts = json.loads((ROOT / "pipeline" / "profiles" / f"{pname}.json").read_text(encoding="utf-8"))["options"]
        assert {k for k in set(base_w30a) | set(opts) if base_w30a.get(k) != opts.get(k)} == {"extra_forward_spec"}
        assert {k for k in set(p_w30a) | set(opts) if p_w30a.get(k) != opts.get(k)} == {"extra_forward_spec"}
        pc = CFG.PipelineConfig.from_profile(pname)
        assert pc.extra_forward_spec is not None and Path(pc.extra_forward_spec).is_file()


def test_lazy_imports_zero_side_effects() -> None:
    """Opus Integrator Condition #4: importing `pipeline.extra_forward.runner` must NOT import
    `pipeline.fiora_g3`, `pipeline.ringexo_fwd`, or `pipeline.subdag_fwd`."""
    probe = (
        f"import sys; sys.path.insert(0, {str(ROOT)!r}); "
        "import pipeline.extra_forward.runner as R; "
        "loaded = [m for m in sys.modules if m.startswith(('pipeline.fiora_g3', 'pipeline.ringexo_fwd', 'pipeline.subdag_fwd'))]; "
        "assert not loaded, f'eagerly imported: {loaded}'; "
        "print('OK')"
    )
    res = subprocess.run([sys.executable, "-I", "-c", probe], capture_output=True, text=True, check=True)
    assert res.stdout.strip() == "OK"


def test_hardware_bf16_guard_t4_runs_fp32(monkeypatch) -> None:
    """Turing Tesla T4 (`sm_75`) must return False even when PyTorch 2.x `is_bf16_supported()` returns True (emulation)."""
    from pipeline.fiora_g3 import scoring as fg3_scoring
    from pipeline.subdag_fwd import model as sd_model

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=0: (7, 5))
    assert EF.cuda_bf16_native_supported(0) is False
    assert fg3_scoring.cuda_bf16_native_supported(0) is False
    assert sd_model.is_bf16_amp_supported(0) is False

    for cap in ((8, 0), (8, 9), (9, 0)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=0, c=cap: c)
        assert EF.cuda_bf16_native_supported(0) is True
        assert fg3_scoring.cuda_bf16_native_supported(0) is True
        assert sd_model.is_bf16_amp_supported(0) is True

    assert EF.cuda_bf16_native_supported(torch.device("cpu")) is False
    assert sd_model.is_bf16_amp_supported(torch.device("cpu")) is False


def test_spec_validation_and_shipped_spec_checksums(tmp_path: Path) -> None:
    spec_dir = ROOT / "pipeline" / "results" / "w36a_mega_forward_stack"
    expected_specs = {
        "gslot_split_fg3s2_rx_s15.json": {"fiora_g3_s2_ens50", "ringexo_v4_s15"},
        "gslot_split_fg3s2_040_rx_s15_035.json": {"fiora_g3_s2_ens50", "ringexo_v4_s15"},
        "gslot_3fam_fg3s2_sdhyb_rx_s15.json": {"fiora_g3_s2_ens50", "subdag_v5_s2b", "ringexo_v4_s15"},
        "gslot_3fam_fg3s2_sdent_rx_s15.json": {"fiora_g3_s2_ens50", "subdag_v5_s2b", "ringexo_v4_s15"},
    }
    for fname, exp_ids in expected_specs.items():
        shipped = spec_dir / fname
        spec = EF.load_and_validate_spec(shipped)
        assert spec["target"] == "glacier_slot"
        assert spec["null_ce_policy"] == "merge204060"
        assert {m["id"] for m in spec["models"]} == exp_ids
        for m in spec["models"]:
            p = EF.resolve_checkpoint_path(m["checkpoint"], spec_dir=shipped.parent)
            if p is not None and p.is_file():
                assert _sha256(p) == m["sha256"]

    # Reject invalid specs (including invalid subdag_v5 metric nl_hybrid)
    def _write(obj: dict) -> Path:
        f = tmp_path / "bad.json"
        f.write_text(json.dumps(obj), encoding="utf-8")
        return f

    base_good = {
        "schema_version": EF.SCHEMA_VERSION,
        "name": "t",
        "target": "glacier_slot",
        "models": [{"id": "m1", "family": "fiora_g3", "checkpoint": "x.pt", "metric": "entropy"}],
        "adduct_routing": {"mode": "blind_query_scan_adducts", "rules": [{"when": "non_nak", "weights": {"m1": 0.35}}]},
    }
    assert EF.load_and_validate_spec(_write(base_good))["name"] == "t"

    bad_cases = [
        {**base_good, "schema_version": "bad/v0"},
        {**base_good, "target": "bad_target"},
        {**base_good, "variance_lock": {"std_ratio": 0.9}},
        {**base_good, "variance_lock": {"prior_shrinkage_pct": 5.0}},
        {**base_good, "adduct_routing": {"mode": "oracle", "rules": [{"when": "non_nak", "weights": {"m1": 0.3}}]}},
        {**base_good, "adduct_routing": {"mode": "blind_query_scan_adducts", "rules": [{"when": "non_nak", "weights": {"m1": -0.1}}]}},
        {**base_good, "adduct_routing": {"mode": "blind_query_scan_adducts", "rules": [{"when": "non_nak", "weights": {"m1": 1.0}}]}},
        {**base_good, "adduct_routing": {"mode": "blind_query_scan_adducts", "rules": [{"when": "non_nak", "weights": {"unknown": 0.2}}]}},
        {**base_good, "adduct_routing": {"mode": "blind_query_scan_adducts", "rules": [{"when": "bad_pred", "weights": {"m1": 0.2}}]}},
        {**base_good, "models": [{"id": "m1", "family": "subdag_v5", "checkpoint": "x.pt", "metric": "nl_hybrid"}]},
    ]
    for bc in bad_cases:
        with pytest.raises(ValueError):
            EF.load_and_validate_spec(_write(bc))


def test_blind_adduct_routing_zero_duplicate_scoring_and_p3_stereo(tmp_path: Path) -> None:
    """End-to-end real tiny `fiora_g3` (non_nak) + real tiny `ringexo_v4` (has_na_k) scoring:
    ZERO duplicate molecule scoring, exact SHA-256 verification, and exact P3 stereo invariance == 0.0."""
    fg3_p = _make_tiny_fiora_g3_ckpt(tmp_path)
    rx_p = _make_tiny_ringexo_ckpt(tmp_path)

    spec_obj = {
        "schema_version": EF.SCHEMA_VERSION,
        "name": "tiny_split_test",
        "target": "glacier_slot",
        "null_ce_policy": "merge204060",
        "max_spectra": 16,
        "models": [
            {"id": "fg3", "family": "fiora_g3", "checkpoint": str(fg3_p), "sha256": _sha256(fg3_p), "metric": "entropy", "batch_size": 8},
            {"id": "rx", "family": "ringexo_v4", "checkpoint": str(rx_p), "sha256": _sha256(rx_p), "metric": "entropy", "batch_size": 8},
        ],
        "adduct_routing": {
            "mode": "blind_query_scan_adducts",
            "rules": [
                {"when": "non_nak", "weights": {"fg3": 0.35}},
                {"when": "has_na_k", "weights": {"rx": 0.35}},
            ],
        },
    }
    spec_p = tmp_path / "spec.json"
    spec_p.write_text(json.dumps(spec_obj), encoding="utf-8")

    # 3 molecules: m0=[M+H]+ (non_nak), m1=[M+Na]+ (has_na_k), m2=[M+CH2O2-H]- (non_nak + formate)
    spec_rows = [
        {"molecule_id": "m0", "spectrum_id": "s0", "ms2_mzs": [121.0289, 137.0597], "ms2_normalized_intensities": [0.5, 1.0],
         "adduct": "[M+H]+", "ionization_mode": "positive", "instrument_type": "timsTOF", "precursor_mz": 167.0703, "collision_energy_ev": "20,40,60"},
        {"molecule_id": "m1", "spectrum_id": "s1", "ms2_mzs": [121.0289, 151.0390], "ms2_normalized_intensities": [0.4, 1.0],
         "adduct": "[M+Na]+", "ionization_mode": "positive", "instrument_type": "timsTOF", "precursor_mz": 189.0522, "collision_energy_ev": "40"},
        {"molecule_id": "m2", "spectrum_id": "s2", "ms2_mzs": [93.0346, 119.0139], "ms2_normalized_intensities": [1.0, 0.6],
         "adduct": "[M+CH2O2-H]-", "ionization_mode": "negative", "instrument_type": "timsTOF", "precursor_mz": 183.0299, "collision_energy_ev": None},
    ]
    spec_pq = tmp_path / "spectra.parquet"
    pq.write_table(pa.Table.from_pylist(spec_rows), spec_pq)

    # Enantiomer pair in m0 and m1 to prove P3 stereo == 0.0 for BOTH families!
    cand_smis = np.array([
        "C[C@H](O)c1ccc(OC)cc1",
        "C[C@@H](O)c1ccc(OC)cc1",
        "COc1ccc(CC(=O)O)cc1",
        "C[C@H](O)c1ccc(OC)cc1",
        "C[C@@H](O)c1ccc(OC)cc1",
        "O=C(O)c1ccc(O)cc1",
        "COc1ccc2c(c1)oc(=O)cc2O",
    ], dtype=object)
    mol = np.array([0, 0, 0, 1, 1, 2, 2], dtype=np.int64)
    rows = np.arange(len(cand_smis), dtype=np.int64)
    short = np.arange(len(cand_smis), dtype=np.int64)

    res = EF.score_shortlist_extra_forward(
        candidates=tmp_path / "cands.parquet",
        spectra=spec_pq,
        molecules=["m0", "m1", "m2"],
        mol=mol,
        rows=rows,
        short=short,
        smiles_loader=lambda _p, idxs: cand_smis[idxs],
        spec_path=spec_p,
        processes=1,
    )
    fg3_s = res["scores_by_model"]["fg3"]
    rx_s = res["scores_by_model"]["rx"]
    # Zero duplicate scoring: fg3 scored ONLY m0 & m2 (5 rows), rx scored ONLY m1 (2 rows)!
    assert res["info"]["models"]["fg3"]["n_active_mols"] == 2
    assert res["info"]["models"]["fg3"]["n_active_rows"] == 5
    assert res["info"]["models"]["rx"]["n_active_mols"] == 1
    assert res["info"]["models"]["rx"]["n_active_rows"] == 2
    assert np.isfinite(fg3_s[[0, 1, 2, 5, 6]]).all() and np.isnan(fg3_s[[3, 4]]).all()
    assert np.isfinite(rx_s[[3, 4]]).all() and np.isnan(rx_s[[0, 1, 2, 5, 6]]).all()
    # Exact P3 stereo invariance == 0.0 on BOTH families!
    assert abs(float(fg3_s[0] - fg3_s[1])) == 0.0
    assert abs(float(rx_s[3] - rx_s[4])) == 0.0

    # Fail-closed on SHA-256 mismatch
    bad_spec = dict(spec_obj)
    bad_spec["models"] = [dict(spec_obj["models"][0], sha256="0" * 64), spec_obj["models"][1]]
    bad_p = tmp_path / "bad_sha.json"
    bad_p.write_text(json.dumps(bad_spec), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        EF.score_shortlist_extra_forward(
            candidates=tmp_path / "cands.parquet", spectra=spec_pq, molecules=["m0", "m1", "m2"],
            mol=mol, rows=rows, short=short, smiles_loader=lambda _p, idxs: cand_smis[idxs], spec_path=bad_p, processes=1,
        )


def test_glacier_slot_and_combiner_v2_blend_exact_variance_lock_and_parity() -> None:
    rng = np.random.default_rng(7)
    n_mol = 4
    sl_mol = np.repeat(np.arange(n_mol, dtype=np.int64), 10)
    gl_base = rng.normal(0.4, 0.12, size=len(sl_mol))
    gl_base[20:30] = np.nan  # mol 2 has NaN glacier -> must backfill in glacier_slot!
    s_fg3 = rng.normal(0.5, 0.15, size=len(sl_mol))
    s_rx = rng.normal(0.3, 0.09, size=len(sl_mol))

    w_fg3 = np.array([0.35, 0.0, 0.0, 0.0])  # mol 0 only
    w_rx = np.array([0.0, 0.35, 0.35, 0.0])  # mol 1 (blend) + mol 2 (backfill); mol 3 unrouted!

    out_g, act_g, st_g = EF.blend_extra_forward_into_glacier_slot(
        gl_base, {"fg3": s_fg3, "rx": s_rx}, {"fg3": w_fg3, "rx": w_rx}, sl_mol, n_mol,
    )
    assert st_g["n_blended"] == 2 and st_g["n_backfilled"] == 1 and st_g["n_skipped_unrouted"] == 1
    assert st_g["max_abs_std_ratio_err"] < 1e-12
    assert st_g["prior_shrinkage_pct"] == 0.0
    assert np.array_equal(act_g, np.array([True, True, True, False]))
    # Unrouted mol 3 is bit-exact identical
    assert np.array_equal(out_g[30:40], gl_base[30:40])
    # Exact (mean, std) lock on blended mols 0 & 1
    for mi in (0, 1):
        sl = slice(mi * 10, (mi + 1) * 10)
        assert abs(float(np.std(out_g[sl])) / float(np.std(gl_base[sl])) - 1.0) < 1e-12
        assert abs(float(np.mean(out_g[sl])) - float(np.mean(gl_base[sl]))) < 1e-12
    # Backfilled mol 2 matches rx on finite rows
    assert np.allclose(out_g[20:30], s_rx[20:30], atol=1e-12)

    # Outer combiner_v2 blend locks stdR==1.0 and keeps unrouted mols bit-exact
    cv2_base = rng.normal(12.0, 3.5, size=len(sl_mol))
    out_c, act_c, st_c = EF.blend_extra_forward_into_combiner_v2(
        cv2_base, {"fg3": s_fg3}, {"fg3": w_fg3}, sl_mol, n_mol,
    )
    assert st_c["n_blended"] == 1 and st_c["max_abs_std_ratio_err"] < 1e-12
    assert np.array_equal(act_c, np.array([True, False, False, False]))
    assert np.array_equal(out_c[10:], cv2_base[10:])


def test_fusion_off_parity_and_mass_vnp_db_anchor_preservation() -> None:
    """Verify `fusion.apply_combiner_v2` keeps OFF bit-exact AND preserves pre-extra_forward
    `cv2_pre_w13c1_sp_short` identically for `mass_vnp` DB anchors when `target=='glacier_slot'`!"""
    cv2_cfg, cv2_sha = scv2.load_config(ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json")
    rng = np.random.default_rng(123)
    n_mol = 2
    n_all = 20
    mol = np.repeat(np.arange(n_mol, dtype=np.int64), 10)
    short = np.arange(n_all, dtype=np.int64)
    prior = rng.normal(0.0, 2.0, size=n_all)
    formula = rng.normal(0.0, 1.0, size=n_all)
    rk = rng.normal(0.5, 0.1, size=n_all)
    gl = rng.normal(0.4, 0.12, size=n_all)
    f1 = rng.normal(0.2, 0.05, size=n_all)
    f2 = rng.normal(0.2, 0.05, size=n_all)
    ic = rng.normal(0.3, 0.08, size=n_all)
    fg3 = rng.normal(0.5, 0.15, size=n_all)
    spec = {"mol": np.array([0, 1], dtype=np.int64), "adduct": ["[M+H]+", "[M+Na]+"]}

    sp_base_arr = rng.normal(5.0, 1.0, size=n_all)

    def _run(ef_pending):
        s = {
            "spectral": sp_base_arr.copy(),
            "simulated": gl * 10.0,
            "fragment": np.zeros(n_all),
            "analogue": np.zeros(n_all),
            "formula": formula,
        }
        if ef_pending is not None:
            s["_extra_forward_pending"] = ef_pending
        cv2_out: dict = {}
        info, _ = fusion.apply_combiner_v2_and_aprior(
            combiner_v2_cfg=cv2_cfg,
            combiner_v2_path=ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json",
            combiner_v2_sha=cv2_sha,
            mol=mol, short=short, n_mol=n_mol, spec=spec,
            scores={"cosine": rk, "glacier": gl}, s=s,
            prior=prior, total=prior + formula + s["spectral"] + s["simulated"],
            raw_ranker_cos_before_flare=rk, raw_glacier_before_iceberg=gl,
            raw_fl_v1_short=f1, raw_fl_v2_short=f2, raw_ice_short=ic,
            raw_subformula_ranker_short=None, without_cosine=None,
            aprior_centered_short=None, aprior_weight=None, cv2_out=cv2_out,
            log=lambda _m: None,
        )
        return s["score"], cv2_out, info

    score_off, out_off, info_off = _run(None)
    assert "extra_forward" not in info_off

    ef_pend = {
        "target": "glacier_slot",
        "strict_cv2_std_lock": False,
        "scores_by_model": {"fg3": fg3},
        "weights_by_model": {"fg3": np.array([0.35, 0.0])},
        "info": {"name": "test_gslot", "seconds": 0.1},
    }
    score_on, out_on, info_on = _run(ef_pend)
    assert info_on["extra_forward"]["target"] == "glacier_slot"
    assert info_on["extra_forward"]["n_blended"] == 1
    # Routed mol 0 changes, unrouted mol 1 is bit-exact unchanged!
    assert not np.allclose(score_on[:10], score_off[:10])
    assert np.array_equal(score_on[10:], score_off[10:])
    # CRITICAL: `cv2_pre_w13c1_sp_short` (used by mass_vnp DB anchors!) stays bit-exact identical to OFF!
    assert float(np.max(np.abs(out_on["cv2_pre_w13c1_sp_short"] - out_off["cv2_pre_w13c1_sp_short"]))) == 0.0


def test_kaggle_upload_extra_forward_bundle_and_notebook_render(tmp_path: Path) -> None:
    K = _load_kaggle_upload()
    pcfg = CFG.PipelineConfig.from_profile("w36a_0508_w20c_gslot_fg3s2_rx")
    # Shipped bundle files resolve & verify BOTH pinned SHA-256s
    specs = K.extra_forward_bundle_files(pcfg)
    names = [s.split(":")[-1] for s in specs]
    assert names == [
        "gslot_split_fg3s2_rx_s15.json",
        "fiora_g3_s15_s2_ens50.pt",
        "ringexo_v4_s15_best.pt",
    ]
    # Notebook render sets EXTRA_FORWARD_SPEC basename and compiles cleanly!
    pcfg_kaggle = CFG.PipelineConfig.from_profile("w36a_0508_w20c_gslot_fg3s2_rx", kaggle_mode=True)
    stack = pcfg_kaggle.to_stack_options()
    assert stack["extra_forward_spec"] == "gslot_split_fg3s2_rx_s15.json"
    src = K.notebook_source(pcfg.weights, stack_options=stack)
    ast.parse(src)
    assert "EXTRA_FORWARD_SPEC = 'gslot_split_fg3s2_rx_s15.json'" in src

    # Simulated flat Kaggle `/kaggle/input/<ds>/` resolution
    k_root = tmp_path / "kaggle_input"
    ds_dir = k_root / "ranker-ds"
    ds_dir.mkdir(parents=True)
    fake_pt = ds_dir / "ringexo_v4_s15_best.pt"
    fake_pt.write_bytes(b"fake")
    found = EF.resolve_checkpoint_path("ringexo_v4_s15_best.pt", spec_dir=tmp_path / "other", kaggle_input_root=k_root)
    assert found is not None and found.resolve() == fake_pt.resolve()

    # Fail closed on missing checkpoint in kaggle_upload
    bad_spec = tmp_path / "missing_ckpt.json"
    bad_spec.write_text(json.dumps({
        "schema_version": EF.SCHEMA_VERSION,
        "name": "bad",
        "target": "glacier_slot",
        "models": [{"id": "m1", "family": "fiora_g3", "checkpoint": str(tmp_path / "nope.pt"), "metric": "entropy"}],
        "adduct_routing": {"mode": "blind_query_scan_adducts", "rules": [{"when": "non_nak", "weights": {"m1": 0.35}}]},
    }), encoding="utf-8")
    bad_pcfg = CFG.PipelineConfig.from_dict({"spectral_combiner_v2": "cv2.json", "extra_forward_spec": str(bad_spec)})
    with pytest.raises(SystemExit, match="does not exist"):
        K.extra_forward_bundle_files(bad_pcfg)


def test_resolve_checkpoint_kaggle_3deep_and_ambiguity(tmp_path: Path, monkeypatch) -> None:
    """Simulate real Kaggle rerun layout: empty MASS_SPEC_INPUTS, spec JSON copied into
    `/tmp/.../extra_forward_spec/`, and checkpoints mounted 3 folders deep under
    `/kaggle/input/datasets/<owner>/<slug>/<file>.pt` (plus symlink dedup and ambiguity fail-closed)."""
    empty_inputs = tmp_path / "empty_inputs"
    empty_inputs.mkdir()
    monkeypatch.setenv("MASS_SPEC_INPUTS", str(empty_inputs))

    # Spec JSON staged into an isolated /tmp-like folder (checkpoints are NOT beside it!)
    staged_spec_dir = tmp_path / "tmp_stage" / "extra_forward_spec"
    staged_spec_dir.mkdir(parents=True)
    (staged_spec_dir / "gslot_split_fg3s2_rx_s15.json").write_text("{}", encoding="utf-8")

    # Real Kaggle 3-deep mount: <kaggle_root>/datasets/<owner>/<slug>/<file>.pt
    k_root = tmp_path / "kaggle_input"
    slug_dir = k_root / "datasets" / "alice" / "mass-spec-ranker"
    slug_dir.mkdir(parents=True)
    rx_pt = slug_dir / "ringexo_v4_s15_best.pt"
    fg3_pt = slug_dir / "fiora_g3_s15_s2_ens50.pt"
    rx_pt.write_bytes(b"rx-bytes")
    fg3_pt.write_bytes(b"fg3-bytes")

    found_rx = EF.resolve_checkpoint_path(
        "$INPUTS/w31a_ringexo_fwd_v4/ringexo_v4_s15_best.pt",
        spec_dir=staged_spec_dir,
        kaggle_input_root=k_root,
    )
    found_fg3 = EF.resolve_checkpoint_path(
        "$INPUTS/w33a_fiora_g3_stage2_timstof/fiora_g3_s15_s2_ens50.pt",
        spec_dir=staged_spec_dir,
        kaggle_input_root=k_root,
    )
    assert found_rx is not None and found_rx.resolve() == rx_pt.resolve()
    assert found_fg3 is not None and found_fg3.resolve() == fg3_pt.resolve()

    # Symlink to the SAME underlying real file deduplicates cleanly (no false ambiguity)
    alias_dir = k_root / "datasets" / "alice" / "alias-slug"
    alias_dir.mkdir(parents=True)
    sym_rx = alias_dir / "ringexo_v4_s15_best.pt"
    sym_rx.symlink_to(rx_pt)
    found_dedup = EF.resolve_checkpoint_path(
        "$INPUTS/w31a_ringexo_fwd_v4/ringexo_v4_s15_best.pt",
        spec_dir=staged_spec_dir,
        kaggle_input_root=k_root,
    )
    assert found_dedup is not None and found_dedup.resolve() == rx_pt.resolve()

    # Two DISTINCT files with the same basename under /kaggle/input MUST raise RuntimeError!
    sym_rx.unlink()
    dup_dir = k_root / "datasets" / "bob" / "other-ranker"
    dup_dir.mkdir(parents=True)
    (dup_dir / "ringexo_v4_s15_best.pt").write_bytes(b"different-rx-bytes")
    with pytest.raises(RuntimeError, match="ambiguous Kaggle checkpoint basename"):
        EF.resolve_checkpoint_path(
            "$INPUTS/w31a_ringexo_fwd_v4/ringexo_v4_s15_best.pt",
            spec_dir=staged_spec_dir,
            kaggle_input_root=k_root,
        )


def test_3family_subdag_glacier_slot_zero_dup_p3_and_kaggle_bundle(tmp_path: Path, monkeypatch) -> None:
    """Phase-4 end-to-end 3-family `glacier_slot` test (`fiora_g3` + `subdag_v5` on `non_nak`,
    `ringexo_v4` on `has_na_k`): verifies zero duplicate cross-adduct scoring, exact P3 stereo == 0.0
    for all 3 families including `subdag_v5`, exact `stdR == 1.0`, 3-deep Kaggle resolution for
    `subdag_v5_s2b_fulldata_best.pt`, and `kaggle_upload` bundling for all 3 new Day-4 profiles."""
    fg3_p = _make_tiny_fiora_g3_ckpt(tmp_path)
    sd_p = _make_tiny_subdag_ckpt(tmp_path)
    rx_p = _make_tiny_ringexo_ckpt(tmp_path)

    spec_obj = {
        "schema_version": EF.SCHEMA_VERSION,
        "name": "tiny_3fam_test",
        "target": "glacier_slot",
        "null_ce_policy": "merge204060",
        "max_spectra": 16,
        "models": [
            {"id": "fg3", "family": "fiora_g3", "checkpoint": str(fg3_p), "sha256": _sha256(fg3_p), "metric": "entropy", "batch_size": 8},
            {"id": "sd", "family": "subdag_v5", "checkpoint": str(sd_p), "sha256": _sha256(sd_p), "metric": "hybrid", "batch_size": 8},
            {"id": "rx", "family": "ringexo_v4", "checkpoint": str(rx_p), "sha256": _sha256(rx_p), "metric": "entropy", "batch_size": 8},
        ],
        "adduct_routing": {
            "mode": "blind_query_scan_adducts",
            "rules": [
                {"when": "non_nak", "weights": {"fg3": 0.25, "sd": 0.25}},
                {"when": "has_na_k", "weights": {"rx": 0.35}},
            ],
        },
    }
    spec_p = tmp_path / "spec_3fam.json"
    spec_p.write_text(json.dumps(spec_obj), encoding="utf-8")

    spec_rows = [
        {"molecule_id": "m0", "spectrum_id": "s0", "ms2_mzs": [121.0289, 137.0597], "ms2_normalized_intensities": [0.5, 1.0],
         "adduct": "[M+H]+", "ionization_mode": "positive", "instrument_type": "timsTOF", "precursor_mz": 167.0703, "collision_energy_ev": "20,40,60"},
        {"molecule_id": "m1", "spectrum_id": "s1", "ms2_mzs": [121.0289, 151.0390], "ms2_normalized_intensities": [0.4, 1.0],
         "adduct": "[M+Na]+", "ionization_mode": "positive", "instrument_type": "timsTOF", "precursor_mz": 189.0522, "collision_energy_ev": "40"},
        {"molecule_id": "m2", "spectrum_id": "s2", "ms2_mzs": [93.0346, 119.0139], "ms2_normalized_intensities": [1.0, 0.6],
         "adduct": "[M+CH2O2-H]-", "ionization_mode": "negative", "instrument_type": "timsTOF", "precursor_mz": 183.0299, "collision_energy_ev": None},
    ]
    spec_pq = tmp_path / "spectra_3fam.parquet"
    pq.write_table(pa.Table.from_pylist(spec_rows), spec_pq)

    cand_smis = np.array([
        "C[C@H](O)c1ccc(OC)cc1",
        "C[C@@H](O)c1ccc(OC)cc1",
        "COc1ccc(CC(=O)O)cc1",
        "C[C@H](O)c1ccc(OC)cc1",
        "C[C@@H](O)c1ccc(OC)cc1",
        "COc1ccc(CC(=O)O)cc1",
        "O=C(O)c1ccc(O)cc1",
        "COc1ccc2c(c1)oc(=O)cc2O",
    ], dtype=object)
    mol = np.array([0, 0, 0, 1, 1, 1, 2, 2], dtype=np.int64)
    rows = np.arange(len(cand_smis), dtype=np.int64)
    short = np.arange(len(cand_smis), dtype=np.int64)

    res = EF.score_shortlist_extra_forward(
        candidates=tmp_path / "cands.parquet",
        spectra=spec_pq,
        molecules=["m0", "m1", "m2"],
        mol=mol,
        rows=rows,
        short=short,
        smiles_loader=lambda _p, idxs: cand_smis[idxs],
        spec_path=spec_p,
        processes=1,
    )
    fg3_s = res["scores_by_model"]["fg3"]
    sd_s = res["scores_by_model"]["sd"]
    rx_s = res["scores_by_model"]["rx"]
    # Zero duplicate cross-adduct scoring: fg3 + sd score ONLY m0 & m2 (5 rows), rx scores ONLY m1 (3 rows)!
    assert res["info"]["models"]["fg3"]["n_active_mols"] == 2 and res["info"]["models"]["fg3"]["n_active_rows"] == 5
    assert res["info"]["models"]["sd"]["n_active_mols"] == 2 and res["info"]["models"]["sd"]["n_active_rows"] == 5
    assert res["info"]["models"]["sd"]["metric"] == "hybrid"
    assert res["info"]["models"]["sd"]["shared_featurization"] is True
    assert res["info"]["models"]["rx"]["n_active_mols"] == 1 and res["info"]["models"]["rx"]["n_active_rows"] == 3
    assert np.isfinite(sd_s[[0, 1, 2, 6, 7]]).all() and np.isnan(sd_s[[3, 4, 5]]).all()
    # Exact P3 stereo invariance == 0.0 on ALL 3 families!
    assert abs(float(fg3_s[0] - fg3_s[1])) == 0.0
    assert abs(float(sd_s[0] - sd_s[1])) == 0.0
    assert abs(float(rx_s[3] - rx_s[4])) == 0.0

    # 3-family glacier_slot variance lock (stdR == 1.0, 0% prior shrinkage)
    gl_base = np.array([0.45, 0.30, 0.20, 0.50, 0.25, 0.15, 0.60, 0.15], dtype=np.float64)
    out_g, act_g, st_g = EF.blend_extra_forward_into_glacier_slot(
        gl_base, res["scores_by_model"], res["weights_by_model"], mol, 3,
    )
    assert st_g["max_abs_std_ratio_err"] < 1e-12
    assert st_g["prior_shrinkage_pct"] == 0.0
    assert st_g["n_blended"] == 3
    assert act_g.all()

    # Kaggle 3-deep resolution for subdag_v5_s2b_fulldata_best.pt with empty MASS_SPEC_INPUTS
    empty_inputs = tmp_path / "empty_inputs_sd"
    empty_inputs.mkdir()
    monkeypatch.setenv("MASS_SPEC_INPUTS", str(empty_inputs))
    staged_spec_dir = tmp_path / "tmp_stage_sd" / "extra_forward_spec"
    staged_spec_dir.mkdir(parents=True)
    k_root = tmp_path / "kaggle_input_sd"
    slug_dir = k_root / "datasets" / "owner" / "ranker-day4"
    slug_dir.mkdir(parents=True)
    sd_k = slug_dir / "subdag_v5_s2b_fulldata_best.pt"
    sd_k.write_bytes(b"sd-bytes")
    found_sd = EF.resolve_checkpoint_path(
        "$INPUTS/w35a_subdag_fwd_v5/subdag_v5_s2b_fulldata_best.pt",
        spec_dir=staged_spec_dir,
        kaggle_input_root=k_root,
    )
    assert found_sd is not None and found_sd.resolve() == sd_k.resolve()
    monkeypatch.delenv("MASS_SPEC_INPUTS", raising=False)

    # Verify kaggle_upload.extra_forward_bundle_files + notebook_source compilation for ALL 3 Phase-4 profiles!
    K = _load_kaggle_upload()
    expected_bundles = {
        "w36a_0510_w30a_gslot_3fam_sdhyb": [
            "gslot_3fam_fg3s2_sdhyb_rx_s15.json",
            "fiora_g3_s15_s2_ens50.pt",
            "subdag_v5_s2b_fulldata_best.pt",
            "ringexo_v4_s15_best.pt",
        ],
        "w36a_0510_w30a_gslot_3fam_sdent": [
            "gslot_3fam_fg3s2_sdent_rx_s15.json",
            "fiora_g3_s15_s2_ens50.pt",
            "subdag_v5_s2b_fulldata_best.pt",
            "ringexo_v4_s15_best.pt",
        ],
        "w36a_0510_w30a_gslot_fg040_rx035": [
            "gslot_split_fg3s2_040_rx_s15_035.json",
            "fiora_g3_s15_s2_ens50.pt",
            "ringexo_v4_s15_best.pt",
        ],
    }
    for pname, exp_names in expected_bundles.items():
        pcfg = CFG.PipelineConfig.from_profile(pname)
        specs = K.extra_forward_bundle_files(pcfg)
        assert [s.split(":")[-1] for s in specs] == exp_names
        pcfg_k = CFG.PipelineConfig.from_profile(pname, kaggle_mode=True)
        stack = pcfg_k.to_stack_options()
        assert stack["extra_forward_spec"] == exp_names[0]
        src = K.notebook_source(pcfg.weights, stack_options=stack)
        ast.parse(src)
        assert f"EXTRA_FORWARD_SPEC = '{exp_names[0]}'" in src
