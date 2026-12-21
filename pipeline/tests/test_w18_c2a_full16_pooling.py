"""Unit tests for Wave 18 Class 2A Exp 4: `multispec_pool_mode` (`linear` default-OFF | `lse_v1` opt-in).

Covers:
  1. Config option declaration, validation, default-OFF (`linear`), and `notebook.py` constant parity.
  2. `w18_c2a_full16_lse.json` profile parity with `w15_0492_anacross.json`.
  3. `contrastive.weighted_lse` mathematical invariants (single-scan exact identity, exact `P3 blind == 0.0`,
     high-tau -> weighted_mean, low-tau -> max, NaN-safety, overflow safety, invalid tau validation).
  4. `orth_anacross.contexts.potentials` + `prod_scorer.row_potentials` bit-exact OFF parity, `lse_v1`
     adduct-weighted LSE behavior, and exact `P3 blind == 0.0` on zero `z_out`.
  5. `flare.scorer._resolve_flare_cache_ctx` cache-key OFF bit-invariance and `lse_tau` key isolation.
  6. `subformula_ranker.scorer` `adduct_weights_table="formate_equal"` multi-scan weighting vs uniform OFF.
  7. `scorers.ranker_cosine` fail-closed refusal when combining `lse_tau` with a linear cosine cache.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline import config as CFG
from pipeline.deploy import notebook as NB
from pipeline.flare import scorer as FL_SCORER
from pipeline.isomer_rank import contrastive, scorers
from pipeline.orth_anacross import contexts as AC_CTX
from pipeline.orth_anacross import prod_scorer as AC_PROD
from pipeline.orth_anacross import slates as AC_SL

ROOT = Path(__file__).resolve().parents[2]


def test_config_option_and_notebook_parity() -> None:
    spec = CFG.SPEC_BY_KEY["multispec_pool_mode"]
    assert spec.default == "linear"
    assert spec.choices == ("linear", "lse_v1")
    assert spec.notebook_const == "MULTISPEC_POOL_MODE"
    assert getattr(NB, "MULTISPEC_POOL_MODE") == "linear"

    c_def = CFG.PipelineConfig().validate(resolve_paths=False)
    assert c_def.multispec_pool_mode == "linear"

    c_on = CFG.PipelineConfig(multispec_pool_mode="lse_v1").validate(resolve_paths=False)
    assert c_on.multispec_pool_mode == "lse_v1"

    with pytest.raises(ValueError, match="multispec_pool_mode"):
        CFG.PipelineConfig(multispec_pool_mode="bad_mode").validate(resolve_paths=False)


def test_w18_lse_profile_matches_anacross_plus_pool_mode() -> None:
    p_base = json.loads((ROOT / "pipeline" / "profiles" / "w15_0492_anacross.json").read_text())
    p_new = json.loads((ROOT / "pipeline" / "profiles" / "w18_c2a_full16_lse.json").read_text())
    assert p_new["options"]["multispec_pool_mode"] == "lse_v1"
    opt_cmp = dict(p_new["options"])
    opt_cmp.pop("multispec_pool_mode")
    assert opt_cmp == p_base["options"]
    cfg = CFG.PipelineConfig.from_profile("w18_c2a_full16_lse").validate(resolve_paths=False)
    assert cfg.multispec_pool_mode == "lse_v1"


def test_weighted_lse_mathematical_invariants() -> None:
    # 1. Single-scan exact identity
    x1 = np.array([[0.123, -0.456, 0.789, np.nan]], dtype=np.float64)
    out1 = contrastive.weighted_lse(x1, np.array([0.4]), tau=0.10)
    np.testing.assert_array_equal(out1[:3], x1[0, :3])
    assert np.isnan(out1[3])

    # 2. Exact P3 blind == 0.0 on all-zero finite inputs across asymmetric weights & taus
    zeros = np.zeros((5, 7), dtype=np.float64)
    w_asym = np.array([1.0, 1.0, 0.4, 0.2, 0.2], dtype=np.float64)
    for tau in (0.05, 0.10, 0.15, 1.00):
        z_out = contrastive.weighted_lse(zeros, w_asym, tau=tau)
        assert np.all(z_out == 0.0), f"Expected exact 0.0 for tau={tau}, got {z_out}"

    # 3. High-tau approaches weighted_mean; low-tau approaches max over positive-weight scans
    sims = np.array([[0.72, 0.45, np.nan], [0.68, 0.42, 0.50], [0.12, 0.22, 0.10]], dtype=np.float64)
    w = np.array([1.0, 1.0, 0.2], dtype=np.float64)
    wm = contrastive.weighted_mean(sims[:, :2], w)
    lse_hi = contrastive.weighted_lse(sims[:, :2], w, tau=1e5)
    np.testing.assert_allclose(lse_hi, wm, atol=1e-5)

    lse_lo = contrastive.weighted_lse(sims[:, :2], w, tau=1e-3)
    np.testing.assert_allclose(lse_lo, np.max(sims[:, :2], axis=0), atol=2e-3)

    # 4. NaN-safe column (scan 0 is NaN for candidate 2 -> pools scans 1 & 2 cleanly)
    lse_nan = contrastive.weighted_lse(sims, w, tau=0.10)
    expected_c2 = contrastive.weighted_lse(sims[1:, 2:3], w[1:], tau=0.10)[0]
    assert np.isclose(lse_nan[2], expected_c2, atol=1e-12)

    # 5. Overflow / underflow safety on extreme logits
    extreme = np.array([[5000.0, -5000.0], [4999.0, -4999.0]], dtype=np.float64)
    out_ext = contrastive.weighted_lse(extreme, np.array([1.0, 1.0]), tau=0.10)
    assert np.all(np.isfinite(out_ext))
    assert out_ext[0] > 4999.5 and out_ext[1] > -4999.5

    # 6. Invalid tau raises ValueError
    with pytest.raises(ValueError, match="tau > 0"):
        contrastive.weighted_lse(zeros, w_asym, tau=0.0)
    with pytest.raises(ValueError, match="tau > 0"):
        contrastive.weighted_lse(zeros, w_asym, tau=-0.1)


def test_anacross_potentials_off_parity_lse_and_p3_blind() -> None:
    # Synthetic 1-context, 3-node, 3-scan builder ([M+H]+, [M-H]-, [M+Na]+)
    slates = [[0, 1, 2]]
    fake_b = SimpleNamespace(
        contexts=[{"nodes": [10, 20, 30], "slates": slates, "queries": [[0, 1, 2]]}],
        refs=[(0, 0, 0, 0), (0, 0, 1, 0), (0, 0, 2, 0)],
    )
    # Scan 0 ([M+H]+) & Scan 1 ([M-H]-) strongly favor node 0; Scan 2 ([M+Na]+) favors noisy node 1
    z_out = np.array(
        [
            [2.0, -1.0, -1.0],
            [1.6, -0.8, -0.8],
            [-0.4, 0.5, -0.1],
        ],
        dtype=np.float64,
    )
    qspecs = [{"adduct": "[M+H]+"}, {"adduct": "[M-H]-"}, {"adduct": "[M+Na]+"}]
    ctx = {"B": fake_b, "ctx_rows": {0: [0, 1, 2]}, "row_node": np.array([10, 20, 30]), "qspecs": qspecs}

    # Default OFF ("linear"): exact uniform mean of per-scan LS potentials
    phis = [AC_SL.ls_potential(3, slates, [z_out[si]]) for si in range(3)]
    pot_lin, cov_lin = AC_PROD.row_potentials(ctx, z_out, 3, multispec_pool_mode="linear")
    assert cov_lin.all()
    np.testing.assert_array_equal(pot_lin, np.mean(phis, axis=0))

    # Opt-in "lse_v1": exact match to manual formate_equal weighted_lse(tau=1.0)
    pot_lse, cov_lse = AC_PROD.row_potentials(ctx, z_out, 3, multispec_pool_mode="lse_v1")
    w_fe = contrastive.adduct_weights(["[M+H]+", "[M-H]-", "[M+Na]+"], "formate_equal")
    expected_lse = contrastive.weighted_lse(np.stack(phis, axis=0), w_fe, tau=1.0)
    assert cov_lse.all()
    np.testing.assert_allclose(pot_lse, expected_lse, atol=1e-12)
    # Node 0 margin over Node 1 should increase when noisy [M+Na]+ scan is downweighted + LSE pooled
    assert (pot_lse[0] - pot_lse[1]) > (pot_lin[0] - pot_lin[1])

    # Exact P3 blind == 0.0 on zeroed z_out
    z_zero = np.zeros_like(z_out)
    pots_blind = AC_CTX.potentials(fake_b, z_zero, [0], spec_weights=w_fe, pool_mode="lse", lse_tau=1.0)
    assert np.all(pots_blind[0][0] == 0.0)
    pot_b, cov_b = AC_PROD.row_potentials(ctx, z_zero, 3, multispec_pool_mode="lse_v1")
    assert np.all(pot_b == 0.0) and not cov_b.any()


def test_flare_cache_key_off_invariance_and_lse_isolation(tmp_path: Path) -> None:
    common = dict(
        ckpt_sha="a" * 64,
        spectra_path=None,
        spectra_sha256="b" * 64,
        molecules=["m1", "m2"],
        flare_mode="combined",
        adduct_weights_table="formate_equal",
        pooling="weighted-mean",
        cache_dir=tmp_path,
        shared_cache_dirs=[],
    )
    c_default = FL_SCORER._resolve_flare_cache_ctx(**common)
    c_none = FL_SCORER._resolve_flare_cache_ctx(**common, lse_tau=None)
    c_lse10 = FL_SCORER._resolve_flare_cache_ctx(**common, lse_tau=0.10)
    c_lse15 = FL_SCORER._resolve_flare_cache_ctx(**common, lse_tau=0.15)
    assert c_default is not None and c_none is not None and c_lse10 is not None and c_lse15 is not None
    assert c_default["key"] == c_none["key"]
    assert c_lse10["key"] != c_default["key"]
    assert c_lse15["key"] != c_lse10["key"]


def test_subformula_ranker_adduct_weights_table_behavior() -> None:
    import torch
    from pipeline.subformula_ranker.scorer import SubformulaRankerScorer

    class _DummyModel:
        cfg = SimpleNamespace(uses_joint_views=False)
        view_quality_pooler = None

        def encode_spectra(self, sb: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            b = int(sb["adduct_id"].shape[0])
            # Distinct per-scan FP logits: scan 0 = +1.0, scan 1 = +1.0, scan 2 ([M+Na]+) = -5.0
            vals = torch.tensor([1.0, 1.0, -5.0][:b], dtype=torch.float32)[:, None].expand(b, 4).clone()
            return {
                "peak_tokens": torch.zeros((b, 2, 4), dtype=torch.float32),
                "peak_mask": torch.ones((b, 2), dtype=torch.bool),
                "peak_weights": torch.ones((b, 2), dtype=torch.float32),
                "global_vec": torch.zeros((b, 4), dtype=torch.float32),
                "fp_logits": vals,
            }

    sc = SubformulaRankerScorer.__new__(SubformulaRankerScorer)
    sc.model = _DummyModel()
    sc.device = torch.device("cpu")
    sc.amp_dtype = None
    sc.bit_exact = True
    sc.spec_batch_size = 16
    from pipeline.subformula_ranker.tokenizer import TokenizerConfig
    sc.tok_cfg = TokenizerConfig()

    mol_spectra = {
        0: [
            {"mzs": [100.0, 150.0], "intensities": [1.0, 0.5], "precursor_mz": 201.1, "adduct": "[M+H]+", "collision_energy_ev": [20.0]},
            {"mzs": [100.0, 150.0], "intensities": [1.0, 0.5], "precursor_mz": 245.1, "adduct": "[M+CH2O2-H]-", "collision_energy_ev": [20.0]},
            {"mzs": [100.0, 150.0], "intensities": [1.0, 0.5], "precursor_mz": 223.1, "adduct": "[M+Na]+", "collision_energy_ev": [20.0]},
        ]
    }
    enc_unif = sc._encode_spec_pairs(mol_spectra, [(0, "C10H16O4")], adduct_weights_table=None)[(0, "C10H16O4")]
    enc_fe = sc._encode_spec_pairs(mol_spectra, [(0, "C10H16O4")], adduct_weights_table="formate_equal")[(0, "C10H16O4")]

    # Uniform mean of [1, 1, -5] = -1.0; view_w_h2 absent
    assert "view_w_h2" not in enc_unif
    np.testing.assert_allclose(enc_unif["mean_fp_logits"], np.full(4, -1.0), atol=1e-6)

    # formate_equal weights [1.0, 1.0, 0.2] -> (1 + 1 - 1.0) / 2.2 = +1.0 / 2.2
    assert "view_w_h2" in enc_fe
    np.testing.assert_allclose(enc_fe["view_w_h2"].numpy(), np.array([1.0, 1.0, 0.2]) / 2.2, atol=1e-6)
    np.testing.assert_allclose(enc_fe["mean_fp_logits"], np.full(4, 1.0 / 2.2), atol=1e-6)


def test_ranker_cosine_refuses_lse_tau_with_linear_cache(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="precomputed linear cosine cache"):
        scorers.ranker_cosine(
            {"ranker_sha256": "x"}, tmp_path, tmp_path, ["m1"],
            np.array([0]), np.array([0]), np.array([0]),
            ranker=tmp_path, cosines=tmp_path, threads=1, processes=1, log=lambda _s: None,
            lse_tau=0.10,
        )


def test_shared_lse_v1_constants_and_params() -> None:
    assert contrastive.LSE_V1_TAUS == {
        "ens4": 0.10,
        "flare_v1": 0.15,
        "flare_v2": 0.10,
        "anacross": 1.0,
    }
    assert contrastive.LSE_V1_ADDUCT_WEIGHTS == "formate_equal"
    assert contrastive.LSE_V1_UNKNOWN_ADDUCT_WEIGHT == 0.5
    assert contrastive.DEFAULT_ADDUCT_WEIGHT == 1.0

    p_lin = contrastive.lse_v1_params("linear")
    assert p_lin == contrastive.lse_v1_params(None)
    assert p_lin["active"] is False
    assert p_lin["ens4_tau"] is None
    assert p_lin["flare_v1_tau"] is None
    assert p_lin["flare_v2_tau"] is None
    assert p_lin["anacross_tau"] is None
    assert p_lin["adduct_weights"] is None
    assert p_lin["unknown_adduct_weight"] == 1.0

    p_lse = contrastive.lse_v1_params("lse_v1")
    assert p_lse["active"] is True
    assert p_lse["ens4_tau"] == contrastive.LSE_V1_TAUS["ens4"]
    assert p_lse["flare_v1_tau"] == contrastive.LSE_V1_TAUS["flare_v1"]
    assert p_lse["flare_v2_tau"] == contrastive.LSE_V1_TAUS["flare_v2"]
    assert p_lse["anacross_tau"] == contrastive.LSE_V1_TAUS["anacross"]
    assert p_lse["adduct_weights"] == "formate_equal"
    assert p_lse["unknown_adduct_weight"] == 0.5

    with pytest.raises(ValueError, match="multispec_pool_mode"):
        contrastive.lse_v1_params("invalid_mode")


def test_unknown_adduct_weight_lse_v1_vs_linear(monkeypatch: pytest.MonkeyPatch) -> None:
    """Under `lse_v1`, unknown adducts outside the 10-adduct table get weight 0.5 (matching
    `eval_up16_physics_v2.py`); under `linear`, they stay bit-exact at `DEFAULT_ADDUCT_WEIGHT == 1.0`."""
    # 1. Contrastive `cosines` and `cosines_of_several`
    class _FakeRanker:
        path = Path("fake.pt")
        strip_stereo = False
        structure_kind = "fingerprint"
        _is_cuda = False
        model = SimpleNamespace(spectrum_encoder=SimpleNamespace(d_model=2))

        def embed_spectra(self, *args, **kwargs):
            # 2 spectra for mol 0: spec 0 = [M+H]+ (unit vec [1,0]), spec 1 = [M+Cs]+ unknown (unit vec [0,1])
            return np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

        def embed_dense(self, dense, **kwargs):
            # 1 candidate with embedding [0.8, 0.2]
            return np.tile(np.array([[0.8, 0.2]], dtype=np.float32), (len(dense), 1))

    class _FakeSparse:
        def __init__(self, n: int):
            self.ok = np.ones(n, dtype=bool)
            self._n = n

        def __len__(self) -> int:
            return self._n

        def dense(self, s: int, e: int) -> np.ndarray:
            return np.zeros((e - s, 4), dtype=np.float32)

    class _FakeWorkers:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def submit(self, smis):
            return SimpleNamespace(get=lambda: _FakeSparse(len(smis)))

    from pipeline.isomer_rank import fingerprint as FP

    monkeypatch.setattr(FP, "Workers", _FakeWorkers)
    spectra = {
        "mol": np.array([0, 0], dtype=np.int64),
        "off": np.array([0, 1, 2], dtype=np.int64),
        "mz": np.array([100.0, 100.0], dtype=np.float32),
        "it": np.array([1.0, 1.0], dtype=np.float32),
        "precursor": np.array([200.0, 332.0], dtype=np.float32),
        "adduct": ["[M+H]+", "[M+Cs]+"],
        "instrument": ["timsTOF", "timsTOF"],
        "energies": [[20.0], [20.0]],
    }
    r_fake = _FakeRanker()
    # Linear: unknown [M+Cs]+ gets weight 1.0 -> (1.0*0.8 + 1.0*0.2) / 2.0 = 0.5
    res_lin = contrastive.cosines(
        r_fake, np.array([0]), np.array([0]), lambda _: ["CCO"], spectra, 1,
        weights="formate_equal", processes=1, prefetch=False, log=lambda *_: None,
    )
    res_lin_sev = contrastive.cosines_of_several(
        [r_fake], np.array([0]), np.array([0]), lambda _: ["CCO"], spectra, 1,
        weights="formate_equal", processes=1, log=lambda *_: None,
    )[0]
    expected_lin = contrastive.weighted_mean(np.array([[0.8], [0.2]], np.float32), np.array([1.0, 1.0], np.float32))
    np.testing.assert_allclose(res_lin["cosine"], expected_lin, atol=1e-7)
    np.testing.assert_allclose(res_lin_sev["cosine"], expected_lin, atol=1e-7)

    # LSE v1: unknown [M+Cs]+ gets weight 0.5 (not 1.0)
    res_lse = contrastive.cosines(
        r_fake, np.array([0]), np.array([0]), lambda _: ["CCO"], spectra, 1,
        weights="formate_equal", processes=1, prefetch=False, log=lambda *_: None,
        lse_tau=contrastive.LSE_V1_TAUS["ens4"],
    )
    res_lse_sev = contrastive.cosines_of_several(
        [r_fake], np.array([0]), np.array([0]), lambda _: ["CCO"], spectra, 1,
        weights="formate_equal", processes=1, log=lambda *_: None,
        lse_tau=contrastive.LSE_V1_TAUS["ens4"],
    )[0]
    expected_lse_05 = contrastive.weighted_lse(np.array([[0.8], [0.2]]), np.array([1.0, 0.5]), tau=0.10)
    expected_lse_10 = contrastive.weighted_lse(np.array([[0.8], [0.2]]), np.array([1.0, 1.0]), tau=0.10)
    np.testing.assert_allclose(res_lse["cosine"], expected_lse_05, atol=1e-6)
    np.testing.assert_allclose(res_lse_sev["cosine"], expected_lse_05, atol=1e-6)
    assert not np.allclose(res_lse["cosine"], expected_lse_10, atol=1e-4)

    # 1b. FLARE unknown adduct weight check: `adduct_weights` default is 0.5 under lse_tau, 1.0 under linear
    w_fl_lin = contrastive.adduct_weights(["[M+H]+", "[M+Cs]+"], "formate_equal", default=contrastive.DEFAULT_ADDUCT_WEIGHT)
    w_fl_lse = contrastive.adduct_weights(["[M+H]+", "[M+Cs]+"], "formate_equal", default=contrastive.LSE_V1_UNKNOWN_ADDUCT_WEIGHT)
    np.testing.assert_allclose(w_fl_lin, np.array([1.0, 1.0], np.float32))
    np.testing.assert_allclose(w_fl_lse, np.array([1.0, 0.5], np.float32))

    # 2. F7-AnaCross `row_potentials` unknown adduct gets 0.5 under lse_v1 vs uniform under linear
    slates = [[0, 1, 2]]
    fake_b = SimpleNamespace(
        contexts=[{"nodes": [10, 20, 30], "slates": slates, "queries": [[0, 1]]}],
        refs=[(0, 0, 0, 0), (0, 0, 1, 0)],
    )
    z_out = np.array([[2.0, -1.0, -1.0], [-0.4, 0.5, -0.1]], dtype=np.float64)
    qspecs = [{"adduct": "[M+H]+"}, {"adduct": "[M+Cs]+"}]
    ctx = {"B": fake_b, "ctx_rows": {0: [0, 1, 2]}, "row_node": np.array([10, 20, 30]), "qspecs": qspecs}
    phis = [AC_SL.ls_potential(3, slates, [z_out[si]]) for si in range(2)]
    pot_lin, _ = AC_PROD.row_potentials(ctx, z_out, 3, multispec_pool_mode="linear")
    pot_lse, _ = AC_PROD.row_potentials(ctx, z_out, 3, multispec_pool_mode="lse_v1")
    np.testing.assert_array_equal(pot_lin, np.mean(phis, axis=0))
    exp_ana_05 = contrastive.weighted_lse(np.stack(phis, axis=0), np.array([1.0, 0.5]), tau=contrastive.LSE_V1_TAUS["anacross"])
    np.testing.assert_allclose(pot_lse, exp_ana_05, atol=1e-12)

    # 3. W13-C1 `SubformulaRankerScorer._encode_spec_pairs` unknown adduct weight 0.5 when passed from lse_v1
    import torch
    from pipeline.subformula_ranker.scorer import SubformulaRankerScorer
    from pipeline.subformula_ranker.tokenizer import TokenizerConfig

    class _DummyModel:
        cfg = SimpleNamespace(uses_joint_views=False)
        view_quality_pooler = None

        def encode_spectra(self, sb: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            b = int(sb["adduct_id"].shape[0])
            vals = torch.tensor([1.0, -3.0][:b], dtype=torch.float32)[:, None].expand(b, 4).clone()
            return {
                "peak_tokens": torch.zeros((b, 2, 4), dtype=torch.float32),
                "peak_mask": torch.ones((b, 2), dtype=torch.bool),
                "peak_weights": torch.ones((b, 2), dtype=torch.float32),
                "global_vec": torch.zeros((b, 4), dtype=torch.float32),
                "fp_logits": vals,
            }

    sc = SubformulaRankerScorer.__new__(SubformulaRankerScorer)
    sc.model = _DummyModel()
    sc.device = torch.device("cpu")
    sc.amp_dtype = None
    sc.bit_exact = True
    sc.spec_batch_size = 16
    sc.tok_cfg = TokenizerConfig()
    mol_spectra = {
        0: [
            {"mzs": [100.0, 150.0], "intensities": [1.0, 0.5], "precursor_mz": 201.1, "adduct": "[M+H]+", "collision_energy_ev": [20.0]},
            {"mzs": [100.0, 150.0], "intensities": [1.0, 0.5], "precursor_mz": 333.1, "adduct": "[M+Cs]+", "collision_energy_ev": [20.0]},
        ]
    }
    enc_def = sc._encode_spec_pairs(mol_spectra, [(0, "C10H16O4")], adduct_weights_table="formate_equal")[(0, "C10H16O4")]
    enc_05 = sc._encode_spec_pairs(
        mol_spectra, [(0, "C10H16O4")], adduct_weights_table="formate_equal", unknown_adduct_weight=0.5,
    )[(0, "C10H16O4")]
    np.testing.assert_allclose(enc_def["view_w_h2"].numpy(), np.array([0.5, 0.5]), atol=1e-6)
    np.testing.assert_allclose(enc_05["view_w_h2"].numpy(), np.array([1.0, 0.5]) / 1.5, atol=1e-6)


def test_known_and_generated_candidate_paths_share_exact_lse_v1_params(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Verify known-candidate (`fusion`) and generated-candidate (`virtual_np_stage`, `deep_reach_stage`,
    `deep_reach_wide`) paths invoke the EXACT same `lse_tau` and `adduct_weights` under both `lse_v1` and `linear`."""
    from pipeline.isomer_rank import combiner, deep_reach_stage as DRS, deep_reach_wide as DRW, fusion, stage as ST, virtual_np_stage as VNS

    dummy_fl1 = tmp_path / "flare_v1.pt"
    dummy_fl2 = tmp_path / "flare_v2.pt"
    dummy_fl1.write_bytes(b"fl1")
    dummy_fl2.write_bytes(b"fl2")
    dummy_spec = tmp_path / "spec.parquet"
    dummy_spec.write_bytes(b"sp")

    fake_spec = {
        "mol": np.array([0], np.int64),
        "off": np.array([0, 1], np.int64),
        "mz": np.array([100.0], np.float32),
        "it": np.array([1.0], np.float32),
        "precursor": np.array([200.0], np.float32),
        "adduct": ["[M+H]+"],
        "instrument": ["timsTOF"],
        "energies": [[20.0]],
    }
    class _DummyRanker:
        _is_cuda = False

        def __init__(self, *args, **kwargs):
            pass

        def info(self) -> dict:
            return {}

    monkeypatch.setattr(ST, "read_spectra", lambda *a, **k: fake_spec)
    monkeypatch.setattr(contrastive, "Ranker", _DummyRanker)
    monkeypatch.setattr(scorers, "resolve_ranker_checkpoint", lambda fn, folder=None: tmp_path / str(fn))

    base_cfg_multi = combiner.Configuration(
        name="test_multi",
        scorers=("cosine",),
        weights={"formula": 1.0, "cosine": 1.0},
        lam=0.0,
        q=1 / 3,
        shortlist=None,
        shortlist_weights=None,
        shortlisted_first=False,
        centring="mean",
        eps={},
        per_molecule=False,
        ranker={
            "ranker_files": ["a.pt", "b.pt"],
            "ranker_sha256s": [None, None],
            "adduct_weights": "legacy",
            "pooling": "weighted-mean",
            "ranker_combine": "mean",
        },
        glacier=None,
        info={},
    )
    base_cfg_single = combiner.Configuration(
        name="test_single",
        scorers=("cosine",),
        weights={"formula": 1.0, "cosine": 1.0},
        lam=0.0,
        q=1 / 3,
        shortlist=None,
        shortlist_weights=None,
        shortlisted_first=False,
        centring="mean",
        eps={},
        per_molecule=False,
        ranker={
            "adduct_weights": "legacy",
            "pooling": "weighted-mean",
        },
        glacier=None,
        info={},
    )

    for mode in ("linear", "lse_v1"):
        mp = contrastive.lse_v1_params(mode)
        exp_ens_tau = mp["ens4_tau"]
        exp_fl1_tau = mp["flare_v1_tau"]
        exp_fl2_tau = mp["flare_v2_tau"]
        exp_ens_aw = contrastive.resolve_adduct_weights("formate_equal" if mp["active"] else "legacy")
        exp_fl1_aw = "formate_equal" if mp["active"] else "legacy"
        exp_fl2_aw = "formate_equal"

        # 0. Known-candidate path: `fusion.validate_fusion_against_cfg` + `fusion.score_flare_channels`
        fctx = {
            "combiner_v2_cfg": None,
            "aprior_obj": None,
            "aprior_weight": 0.0,
            "listnet_cfg": None,
            "listnet_ranker_override": None,
            "meta_reranker_cfg": None,
            "use_flare_v1": False,
            "use_flare_v2": False,
            "use_flare": False,
            "use_iceberg": False,
            "multispec_pool_mode": mode,
        }
        cfg_known = fusion.validate_fusion_against_cfg(
            fctx,
            base_cfg_multi,
            library_mode="fragment_max",
            eff_e180_policy="off",
            flare_mode="combined",
            flare_adduct_weights="legacy",
            flare_v2_adduct_weights="formate_equal",
            subformula_ranker_file=None,
            subformula_ranker_external_active=False,
            subformula_ranker_h1_frac=0.0,
            w13c1_extra_checkpoints=None,
        )
        assert cfg_known.ranker.get("lse_tau") == exp_ens_tau
        assert contrastive.resolve_adduct_weights(cfg_known.ranker.get("adduct_weights")) == exp_ens_aw

        known_flare_calls: list[dict] = []
        monkeypatch.setattr(
            FL_SCORER,
            "score_shortlist_multi",
            lambda ckpts, mol, short, smis, spec, n_mol, **kw: (
                known_flare_calls.append(kw)
                or [
                    {"flare_score": np.zeros(len(short), np.float64), "info": {"counts": {}, "seconds": 0.0}},
                    {"flare_score": np.zeros(len(short), np.float64), "info": {"counts": {}, "seconds": 0.0}},
                ]
            ),
        )
        fusion.score_flare_channels(
            candidates=tmp_path,
            spectra=dummy_spec,
            molecules=["m0"],
            mol=np.array([0], np.int64),
            rows=np.array([0], np.int64),
            keys=None,
            short=np.array([0], np.int64),
            n_mol=1,
            cfg=cfg_known,
            scores={"cosine": np.array([0.5], np.float64)},
            ann=np.array([True]),
            col={},
            q=1 / 3,
            organism=None,
            spread=None,
            first=None,
            without_cosine=np.array([False]),
            read_spectra_fn=lambda *a, **k: fake_spec,
            smiles_loader=lambda *a, **k: ["CCO"],
            combiner_v2_cfg={"flare_v1_adduct_weights": "legacy", "flare_v2_adduct_weights": "formate_equal"},
            flare_checkpoint=dummy_fl1,
            flare_scores=None,
            flare_weight=0.0,
            flare_scale=1.0,
            flare_renorm=1.0,
            flare_mode="combined",
            flare_adduct_weights="legacy",
            flare_v2_checkpoint=dummy_fl2,
            flare_v2_scores=None,
            flare_v2_weight=0.0,
            flare_v2_scale=1.0,
            flare_v2_adduct_weights="formate_equal",
            multispec_pool_mode=mode,
            log=lambda *_: None,
        )
        assert len(known_flare_calls) == 1
        assert known_flare_calls[0]["lse_taus"] == [exp_fl1_tau, exp_fl2_tau]
        assert known_flare_calls[0]["adduct_weights_tables"] == [exp_fl1_aw, exp_fl2_aw]

        # Capture generated-candidate calls across virtual_np_stage, deep_reach_stage, deep_reach_wide
        rk_multi_calls: list[dict] = []
        rk_single_calls: list[dict] = []
        fl_calls: list[dict] = []

        def _fake_cos_sev(rankers, mol, kc, sfn, spec, n_mol, weights=None, **kw):
            rk_multi_calls.append({"weights": weights, **kw})
            return [{"cosine": np.full(len(mol), 0.5, np.float64)} for _ in rankers]

        def _fake_cos_one(ranker, mol, kc, sfn, spec, n_mol, weights=None, **kw):
            rk_single_calls.append({"weights": weights, **kw})
            return {"cosine": np.full(len(mol), 0.5, np.float64)}

        def _fake_fl_one(ckpt, mol, short, smis, spec, n_mol, **kw):
            fl_calls.append({"ckpt": Path(ckpt).name, **kw})
            return {"flare_score": np.full(len(short), 0.4, np.float64), "info": {"counts": {}}}

        monkeypatch.setattr(contrastive, "cosines_of_several", _fake_cos_sev)
        monkeypatch.setattr(contrastive, "cosines", _fake_cos_one)
        monkeypatch.setattr(FL_SCORER, "score_shortlist", _fake_fl_one)

        opts = {
            "multispec_pool_mode": mode,
            "flare_checkpoint": dummy_fl1,
            "flare_v2_checkpoint": dummy_fl2,
            "flare_adduct_weights": "legacy",
            "flare_v2_adduct_weights": "formate_equal",
            "flare_mode": "combined",
        }
        virt_rows = [{"molecule_id": "m0", "key": "K1", "smiles": "CCO"}]

        # 1a. `virtual_np_stage._score_virtual_candidates_runtime` (multi-ckpt + FLARE v1 + FLARE v2)
        VNS._score_virtual_candidates_runtime(
            molecules=["m0"],
            virt_rows=virt_rows,
            spectra_path=dummy_spec,
            cfg=cfg_known,
            opts=opts,
            ranker=tmp_path,
            glacier=None,
            combiner_v2_cfg=None,
            rk_stats=None,
            comb_offsets=None,
            eff_neg_null_energy="35ev",
            threads=1,
            processes=1,
            log=lambda *_: None,
        )
        assert rk_multi_calls[-1]["lse_tau"] == exp_ens_tau
        assert contrastive.resolve_adduct_weights(rk_multi_calls[-1]["weights"]) == exp_ens_aw
        fl1_call, fl2_call = fl_calls[-2], fl_calls[-1]
        assert fl1_call["ckpt"] == "flare_v1.pt" and fl1_call["lse_tau"] == exp_fl1_tau and fl1_call["adduct_weights_table"] == exp_fl1_aw
        assert fl2_call["ckpt"] == "flare_v2.pt" and fl2_call["lse_tau"] == exp_fl2_tau and fl2_call["adduct_weights_table"] == exp_fl2_aw

        # 1b. `virtual_np_stage._score_virtual_candidates_runtime` (single-ckpt `contrastive.cosines`)
        VNS._score_virtual_candidates_runtime(
            molecules=["m0"],
            virt_rows=virt_rows,
            spectra_path=dummy_spec,
            cfg=base_cfg_single,
            opts={**opts, "flare_checkpoint": None, "flare_v2_checkpoint": None},
            ranker=SimpleNamespace(_is_cuda=False),
            glacier=None,
            combiner_v2_cfg=None,
            rk_stats=None,
            comb_offsets=None,
            eff_neg_null_energy="35ev",
            threads=1,
            processes=1,
            log=lambda *_: None,
        )
        assert rk_single_calls[-1]["lse_tau"] == exp_ens_tau
        assert contrastive.resolve_adduct_weights(rk_single_calls[-1]["weights"]) == exp_ens_aw

        # 2. `deep_reach_stage.prefilter_regio_with_ens4` (ens4 Stage-1 path)
        from pipeline.formula_to_isomer import regio_gen as RG
        monkeypatch.setattr(RG, "resolve_exact_keys", lambda pairs, workers=1: {p: "K_GEN" for p in pairs})
        fake_idx = SimpleNamespace(span=lambda fk: (0, 0), table=None)
        DRS.prefilter_regio_with_ens4(
            "test",
            ["m0"],
            {"m0": [{"molecule_id": "m0", "key": "K1", "smiles": "CCO", "formula_key": 1, "n_routes": 1}]},
            dummy_spec,
            rk_stats=None,
            max_known_rk_by_mol={"m0": 0.0},
            idx=fake_idx,
            cfg=cfg_known,
            ranker=tmp_path,
            processes=1,
            multispec_pool_mode=mode,
            log=lambda *_: None,
        )
        assert rk_multi_calls[-1]["lse_tau"] == exp_ens_tau
        assert contrastive.resolve_adduct_weights(rk_multi_calls[-1]["weights"]) == exp_ens_aw

        # 3. `deep_reach_wide.score_pairs_ens4` & `score_pairs_flare2` (wide Stage-1 path)
        DRW.score_pairs_ens4(
            ["m0"], [("m0", "CCO")], dummy_spec, rk_stats=None, ens4_cache={},
            processes=1, spec_rk=fake_spec, cfg=cfg_known, ranker=tmp_path,
            multispec_pool_mode=mode,
        )
        assert rk_multi_calls[-1]["lse_tau"] == exp_ens_tau
        assert contrastive.resolve_adduct_weights(rk_multi_calls[-1]["weights"]) == exp_ens_aw

        DRW.score_pairs_flare2(
            ["m0"], [("m0", "CCO")], dummy_spec, flare2_cache={},
            processes=1, spec_rk=fake_spec, flare_v2_ckpt=dummy_fl2,
            multispec_pool_mode=mode,
        )
        assert fl_calls[-1]["ckpt"] == "flare_v2.pt"
        assert fl_calls[-1]["lse_tau"] == exp_fl2_tau
        assert fl_calls[-1]["adduct_weights_table"] == exp_fl2_aw

        # 4. `deep_reach_wide.prefilter_wide_stage1` forwards `multispec_pool_mode` to BOTH ens4 and FLARE v2
        rk_before, fl_before = len(rk_multi_calls), len(fl_calls)
        DRW.prefilter_wide_stage1(
            "test",
            ["m0"],
            vnp1_raw={"m0": [{"molecule_id": "m0", "key": "K1", "smiles": "CCO", "formula_key": 1, "parent_modcos": 0.8}]},
            vnp2_raw={"m0": []},
            regio_raw={"m0": []},
            spectra_path=dummy_spec,
            rk_stats=None,
            max_known_rk_by_mol={"m0": 0.0},
            idx=fake_idx,
            cfg=DRW.WideStage1Config(vnp1_cap=2, vnp2_cap=0, regio_cap=0, use_flare_v2=True),
            spec_rk=fake_spec,
            flare_v2_ckpt=dummy_fl2,
            cfg_ranker=cfg_known,
            ranker=tmp_path,
            multispec_pool_mode=mode,
            processes=1,
            log=lambda *_: None,
        )
        assert len(rk_multi_calls) == rk_before + 1
        assert rk_multi_calls[-1]["lse_tau"] == exp_ens_tau
        assert contrastive.resolve_adduct_weights(rk_multi_calls[-1]["weights"]) == exp_ens_aw
        assert len(fl_calls) == fl_before + 1
        assert fl_calls[-1]["ckpt"] == "flare_v2.pt"
        assert fl_calls[-1]["lse_tau"] == exp_fl2_tau
        assert fl_calls[-1]["adduct_weights_table"] == exp_fl2_aw

        # 5. `deep_reach_stage._apply_predicted_parent_fallback` FLARE v2 prefilter uses exact `lse_v1` vs `linear`
        from pipeline.formula_to_isomer import predicted_parent_index as PPI

        monkeypatch.setattr(PPI, "PredictedParentIndex", lambda *a, **k: SimpleNamespace())
        monkeypatch.setattr(VNS, "load_flat_spectra", lambda *a, **k: {})
        monkeypatch.setattr(PPI, "find_predicted_grounded_parents", lambda *a, **k: ({"m0": []}, {"molecules_with_grounded_parent": 1}))
        monkeypatch.setattr(
            PPI,
            "generate_predicted_parent_candidates",
            lambda *a, **k: ({"m0": [{"key": "K_PP1", "smiles": "CCO", "formula_key": 1, "parent_modcos": 0.7}]}, {}),
        )
        fl_before = len(fl_calls)
        DRS._apply_predicted_parent_fallback(
            molecules=["m0"],
            admitted_by_mol={"m0": [{"key": "K_KNOWN", "promoted": False, "is_generated": False, "sp_plus_f": 1.0}]},
            known_rows_by_mol={"m0": [{"key": "K_KNOWN", "promoted": False, "is_generated": False, "sp_plus_f": 1.0}]},
            known_keys_by_mol={"m0": {"K_KNOWN"}},
            merged_by_mol={"m0": []},
            top_formulas={"m0": [1]},
            mol_fk_to_f={("m0", 1): (0.0, 1)},
            known_ch_max={},
            ranked_cols={"formula": [0.0], "formula_rank": [1]},
            mol_to_ridx={"m0": [0]},
            idx=fake_idx,
            spectra_path=dummy_spec,
            excluded_parent_keys_by_mol=None,
            predicted_parent_store=dummy_spec,
            min_modcos=0.45,
            top_k_per_mol=5,
            min_place=4,
            top_k_window=25,
            specialist_model=SimpleNamespace(feature_schema="v1", predict_proba=lambda feats: np.zeros(len(feats))),
            specialist_policy=SimpleNamespace(),
            cfg=cfg_known,
            opts=opts,
            ranker=tmp_path,
            glacier=None,
            combiner_v2_cfg=None,
            rk_stats=None,
            comb_offsets=None,
            eff_neg_null_energy="35ev",
            threads=1,
            processes=1,
            virtual_scorer_fn=lambda rows, **kw: (np.full(len(rows), np.nan), np.full(len(rows), np.nan)),
            log=lambda *_: None,
        )
        assert len(fl_calls) == fl_before + 1
        assert fl_calls[-1]["ckpt"] == "flare_v2.pt"
        assert fl_calls[-1]["lse_tau"] == exp_fl2_tau
        assert fl_calls[-1]["adduct_weights_table"] == exp_fl2_aw

        # 6. `regio_stage._score_novel_ranker` and `_score_novel_flare` also share exact `lse_v1` vs `linear`
        from pipeline.isomer_rank import regio_stage as RS

        rk_before = len(rk_multi_calls)
        RS._score_novel_ranker(
            cfg=cfg_known,
            spectra=dummy_spec,
            molecules=["m0"],
            gen_mol=np.array([0], np.int64),
            gen_smis=["CCO"],
            ranker=tmp_path,
            per_ckpt_cos=None,
            known_mol=np.array([0], np.int64),
            known_cos=None,
            threads=1,
            processes=1,
            log=lambda *_: None,
        )
        assert len(rk_multi_calls) == rk_before + 1
        assert rk_multi_calls[-1]["lse_tau"] == exp_ens_tau
        assert contrastive.resolve_adduct_weights(rk_multi_calls[-1]["weights"]) == exp_ens_aw

        known_flare_calls.clear()
        RS._score_novel_flare(
            cfg=cfg_known,
            opts=opts,
            combiner_v2_cfg={"flare_v1_adduct_weights": "legacy", "flare_v2_adduct_weights": "formate_equal"},
            spectra=dummy_spec,
            molecules=["m0"],
            gen_mol=np.array([0], np.int64),
            gen_smis=["CCO"],
            threads=1,
            processes=1,
            log=lambda *_: None,
        )
        assert len(known_flare_calls) == 1
        assert known_flare_calls[0]["lse_taus"] == [exp_fl1_tau, exp_fl2_tau]
        assert known_flare_calls[0]["adduct_weights_tables"] == [exp_fl1_aw, exp_fl2_aw]



