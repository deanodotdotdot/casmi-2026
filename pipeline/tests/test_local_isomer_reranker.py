"""Unit and zero-harm invariant tests for `pipeline.isomer_rank.local_isomer_reranker`."""
from __future__ import annotations

import math

import numpy as np
import pytest

from pipeline.isomer_rank import local_isomer_reranker as LIR


def _make_known_rows(n: int = 10, *, promoted_ranks: set[int] | None = None) -> list[dict]:
    promoted_ranks = promoted_ranks or set()
    rows = []
    for i in range(1, n + 1):
        sp = 10.0 - 0.8 * (i - 1)
        rows.append({
            "molecule_id": "mol-1",
            "key": f"KNOWNKEY{i:06d}",
            "smiles": "CCO",
            "formula_key": 1001,
            "formula_rank": 1,
            "rank": i,
            "score": sp + 3.0,
            "prior": 3.0,
            "formula": 1.0,
            "spectral": sp - 1.0,
            "fragment": 0.0,
            "analogue": 0.0,
            "promoted": i in promoted_ranks,
            "source": "index",
            "is_generated": False,
        })
    return rows


def _make_novel_row(
    key: str,
    *,
    sp_plus_f: float = 9.0,
    has_vnp1: bool = True,
    has_vnp2: bool = False,
    has_regio: bool = False,
    parent_modcos: float = 0.85,
    n_routes: int = 3,
) -> dict:
    return {
        "molecule_id": "mol-1",
        "key": key,
        "smiles": "CCCO",
        "formula_key": 1001,
        "formula_rank": 1,
        "sp_plus_f": sp_plus_f,
        "sp_neural": sp_plus_f - 1.0,
        "formula": 1.0,
        "rk_v": 0.62,
        "glacier_v2": 0.65,
        "flare_v1": 0.85,
        "flare_v2": 0.89,
        "cos_A_ema": 0.65,
        "cos_B_ema": 0.61,
        "cos_sim67": 0.63,
        "cos_final30B": 0.62,
        "iceberg_bf": float("nan"),
        "has_vnp1": has_vnp1,
        "has_vnp2": has_vnp2,
        "has_regio": has_regio,
        "parent_modcos": parent_modcos,
        "parent_n_matched": 4,
        "n_routes": n_routes,
        "min_seed_rank": 1 if has_regio else 99,
        "regio_subfamily": "",
        "best_reaction": "methylation",
    }


def test_policy_validation_rejects_unsafe_configs() -> None:
    LIR.DEFAULT_SPECIALIST_POLICY.validate()
    with pytest.raises(ValueError):
        LIR.SpecialistAdmissionPolicy(kmax=0).validate()
    with pytest.raises(ValueError):
        LIR.SpecialistAdmissionPolicy(kmax=3).validate()
    with pytest.raises(ValueError):
        LIR.SpecialistAdmissionPolicy(protect_top_m=1).validate()
    with pytest.raises(ValueError):
        LIR.SpecialistAdmissionPolicy(min_place=2).validate()
    with pytest.raises(ValueError):
        LIR.SpecialistAdmissionPolicy(prob_threshold_slot1=1.2).validate()
    with pytest.raises(ValueError):
        LIR.SpecialistAdmissionPolicy(sp_slot_margin=float("nan")).validate()


def test_zero_harm_invariants_top3_and_library_protected() -> None:
    known = _make_known_rows(12, promoted_ranks={4, 5})
    # Give novels absurdly high sp_plus_f and prob=0.99 to stress-test hard guards
    novels = [
        _make_novel_row("GENKEY00000001", sp_plus_f=99.0),
        _make_novel_row("GENKEY00000002", sp_plus_f=98.0),
        _make_novel_row("GENKEY00000003", sp_plus_f=97.0),
    ]
    merged = LIR.admit_specialist_candidates(
        known, novels, [0.99, 0.98, 0.97], LIR.DEFAULT_SPECIALIST_POLICY, top_k=25
    )
    # Ranks 1..3 strictly unchanged
    assert [r["key"] for r in merged[:3]] == [known[0]["key"], known[1]["key"], known[2]["key"]]
    # Promoted rows at ranks 4 and 5 stay ahead of generated candidates
    assert [r["key"] for r in merged[3:5]] == [known[3]["key"], known[4]["key"]]
    # At most kmax=2 generated candidates admitted
    gen_rows = [r for r in merged if r["is_generated"]]
    assert len(gen_rows) == 2
    for gr in gen_rows:
        assert gr["prior"] == 0.0
        assert gr["promoted"] is False
        assert gr["rank"] >= 6  # after protected top-3 + 2 promoted hits


def test_specialist_prob_never_overrides_sp_plus_f_vs_knowns() -> None:
    known = _make_known_rows(8)
    # Known rank-4 has sp_plus_f = 7.6; novel has sp_plus_f = 7.5 (< 7.6 + 1.0) even with prob=1.0
    novels = [_make_novel_row("GENKEY00000001", sp_plus_f=7.5)]
    merged = LIR.admit_specialist_candidates(
        known, novels, [1.0], LIR.DEFAULT_SPECIALIST_POLICY, top_k=25
    )
    rank_by_key = {r["key"]: r["rank"] for r in merged}
    # Must NOT jump ahead of known rank-4 (sp=7.6) or rank-5 (sp=6.8, since 7.5 <= 6.8+1.0=7.8)
    assert rank_by_key["GENKEY00000001"] > rank_by_key[known[3]["key"]]
    assert rank_by_key["GENKEY00000001"] > rank_by_key[known[4]["key"]]
    # Should insert ahead of known rank-6 (sp=6.0, since 7.5 > 6.0 + 1.0)
    assert rank_by_key["GENKEY00000001"] < rank_by_key[known[5]["key"]]


def test_regio_slot_margin_is_stricter_than_parent_grounded() -> None:
    known = _make_known_rows(10)
    # Known rank-4 has sp=7.6; candidate has sp=9.0 -> beats 7.6+1.0=8.6 (vnp1) but NOT 7.6+2.0=9.6 (pure regio)
    vnp_cand = [_make_novel_row("GEN_VNP1", sp_plus_f=9.0, has_vnp1=True, has_regio=False)]
    reg_cand = [_make_novel_row("GEN_REG1", sp_plus_f=9.0, has_vnp1=False, has_regio=True, parent_modcos=0.0)]

    m_vnp = LIR.admit_specialist_candidates(known, vnp_cand, [0.9], LIR.DEFAULT_SPECIALIST_POLICY, top_k=25)
    m_reg = LIR.admit_specialist_candidates(known, reg_cand, [0.9], LIR.DEFAULT_SPECIALIST_POLICY, top_k=25)

    r_vnp = next(r["rank"] for r in m_vnp if r["key"] == "GEN_VNP1")
    r_reg = next(r["rank"] for r in m_reg if r["key"] == "GEN_REG1")
    assert r_vnp == 4
    assert r_reg > 4


def test_feature_extraction_shapes_and_edge_cases() -> None:
    ctx = {
        "max_known_sp": 10.0,
        "top5_known_sp": 9.5,
        "med_known_sp": 5.0,
        "top1_known_sp": 9.5,
        "max_known_rk_v": 0.60,
        "max_known_glacier_v2": 0.60,
        "max_known_flare_v1": 0.85,
        "max_known_flare_v2": 0.88,
    }
    X0 = LIR.extract_pool_features([], ctx)
    assert X0.shape == (0, len(LIR.SPECIALIST_FEATURES))

    X1 = LIR.extract_pool_features([_make_novel_row("GEN1")], ctx)
    assert X1.shape == (1, len(LIR.SPECIALIST_FEATURES))
    assert np.all(np.isfinite(X1))

    X2 = LIR.extract_pool_features(
        [_make_novel_row("GEN1", sp_plus_f=10.5), _make_novel_row("GEN2", sp_plus_f=8.0)], ctx
    )
    assert X2.shape == (2, len(LIR.SPECIALIST_FEATURES))
    idx_sec = LIR.SPECIALIST_FEATURES.index("sp_vs_pool_second")
    assert math.isclose(X2[0, idx_sec], 2.5, abs_tol=1e-9)
    assert math.isclose(X2[1, idx_sec], -2.5, abs_tol=1e-9)


def test_monotone_logistic_and_specialist_enforce_sign_bounds() -> None:
    rng = np.random.default_rng(7)
    n, d = 300, len(LIR.SPECIALIST_FEATURES)
    X = rng.normal(0.0, 1.0, size=(n, d))
    # Construct target correlated with positive-monotone features
    idx_sp = LIR.SPECIALIST_FEATURES.index("sp_plus_f")
    idx_gl = LIR.SPECIALIST_FEATURES.index("glacier_v2")
    idx_mc = LIR.SPECIALIST_FEATURES.index("parent_modcos")
    logits = 1.5 * X[:, idx_sp] + 1.2 * X[:, idx_gl] + 0.8 * X[:, idx_mc]
    y = (logits + rng.normal(0.0, 0.5, size=n) > 0.0).astype(np.float64)

    mdl = LIR.MonotoneLogisticSpecialist(l2=2.0).fit(X, y)
    for j, feat in enumerate(LIR.SPECIALIST_FEATURES):
        if feat in LIR.MONOTONE_POS_FEATURES:
            assert mdl.w_[j] >= -1e-12, f"Negative weight on {feat}: {mdl.w_[j]}"

    # JSON dict round-trip parity
    mdl2 = LIR.MonotoneLogisticSpecialist.from_dict(mdl.to_dict())
    np.testing.assert_allclose(mdl.predict_proba(X[:10]), mdl2.predict_proba(X[:10]), atol=1e-12)

    # Full blend specialist monotonicity check on sp_plus_f
    spec = LIR.LocalIsomerSpecialist(hgbr_max_iter=40, hgbr_min_samples_leaf=10, random_state=7).fit(X, y)
    x_lo = np.zeros((1, d), dtype=np.float64)
    x_hi = np.zeros((1, d), dtype=np.float64)
    x_lo[0, idx_sp] = -2.0
    x_hi[0, idx_sp] = +2.0
    p_lo = spec.predict_proba(x_lo)[0]
    p_hi = spec.predict_proba(x_hi)[0]
    assert 0.0 <= p_lo < p_hi <= 1.0


def test_monotone_pos_includes_modcos_and_iceberg_and_roundtrip_production_model(tmp_path) -> None:
    assert len(LIR.MONOTONE_POS_FEATURES) == 35
    assert "modcos_vs_pool_max" in LIR.MONOTONE_POS_FEATURES
    assert "iceberg_bf_fill" in LIR.MONOTONE_POS_FEATURES
    cst = LIR.monotone_constraints_vector()
    assert sum(cst) == 35
    assert cst[LIR.SPECIALIST_FEATURES.index("modcos_vs_pool_max")] == 1
    assert cst[LIR.SPECIALIST_FEATURES.index("iceberg_bf_fill")] == 1

    rng = np.random.default_rng(11)
    n, d = 250, len(LIR.SPECIALIST_FEATURES)
    X = rng.normal(0.0, 1.0, size=(n, d))
    y = (1.2 * X[:, LIR.SPECIALIST_FEATURES.index("glacier_v2")] + rng.normal(0.0, 0.6, size=n) > 0.0).astype(np.float64)

    out_dir = tmp_path / "prod_spec"
    spec, rec = LIR.fit_production_specialist(
        X, y, out_dir=out_dir, provenance={"train_folds": [0, 1, 2, 3, 4], "casmi_reads": 0}, random_state=11
    )
    assert rec is not None
    assert rec["n_monotone_pos_features"] == 35
    assert rec["all_monotone_pos_ge_zero"] is True
    assert rec["hgbr_monotonic_cst_verified"] is True
    assert rec["min_monotone_weight"] >= 0.0
    assert len(rec["artifacts"]["monotone_logistic_json"]["sha256"]) == 64
    assert len(rec["artifacts"]["monotone_hgbr_joblib"]["sha256"]) == 64

    spec_loaded, pol_loaded, rec_loaded = LIR.load_production_specialist(out_dir)
    assert pol_loaded == LIR.DEFAULT_SPECIALIST_POLICY
    assert rec_loaded["n_monotone_pos_features"] == 35
    np.testing.assert_allclose(spec.predict_proba(X[:16]), spec_loaded.predict_proba(X[:16]), atol=1e-12)

