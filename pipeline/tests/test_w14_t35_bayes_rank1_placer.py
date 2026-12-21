"""Unit tests for Wave 14-3 Task Card T35: Bayes Expected-MRR Rank-1..25 Allocator."""
from __future__ import annotations

import ast
import itertools
from pathlib import Path

import numpy as np
import pytest

from pipeline.isomer_rank import bayes_slot_allocator as BSA

pytestmark = pytest.mark.slow


def _make_known_rows(n: int = 10, *, promoted_first: bool = False) -> list[dict]:
    rows = []
    for i in range(n):
        rows.append({
            "molecule_id": "m1",
            "key": f"KNOWN_{i:02d}",
            "rank": i + 1,
            "score": 10.0 - 0.8 * i,
            "sp_plus_f": 5.0 - 0.5 * i,
            "prior": 1.0 if i < 3 else 0.0,
            "promoted": bool(promoted_first and i == 0),
            "is_generated": False,
            "is_annotated": i < 3,
            "lib_sim": 0.90 if (promoted_first and i == 0) else 0.2,
            "source": "index",
        })
    return rows


def test_default_off_bit_exact() -> None:
    known = _make_known_rows(10)
    novels = [{"key": "NOVEL_01", "sp_plus_f": 9.0, "score": 9.0, "is_generated": True}]
    vouched = [{"key": "KNOWN_05", "sp_plus_f": 8.0, "score": 8.0, "base_rank": 6}]
    cfg_off = BSA.BayesSlotAllocatorConfig(enabled=False)
    out = BSA.allocate_from_posteriors(
        known,
        np.linspace(0.5, 0.01, len(known)),
        novel_rows=novels,
        p_novel=np.array([0.99]),
        vouched_rows=vouched,
        p_vouched=np.array([0.95]),
        config=cfg_off,
        top_k=10,
    )
    assert out == known


def test_protect_library_hits_strict_uses_fallback_and_never_calls_allocator() -> None:
    known = _make_known_rows(10, promoted_first=True)
    novels = [{"key": "NOVEL_01", "sp_plus_f": 12.0, "score": 12.0, "sp_neural": 11.0}]
    vouched = [{"key": "KNOWN_06", "sp_plus_f": 11.0, "score": 11.0, "base_rank": 7}]
    fallback = [known[0], {"key": "NOVEL_FB", "is_generated": True, "score": 9.5, "spectral": 9.0, "formula": 0.5}] + known[1:9]
    cfg = BSA.BayesSlotAllocatorConfig(enabled=True, protect_library_hits=True, lock_rank1=False)
    out = BSA.allocate_from_posteriors(
        known,
        np.linspace(0.2, 0.01, len(known)),
        novel_rows=novels,
        p_novel=np.array([0.99]),
        vouched_rows=vouched,
        p_vouched=np.array([0.98]),
        promoted_fallback_rows=fallback,
        config=cfg,
        top_k=10,
    )
    # Promoted molecules return the exact fallback list untouched (0 Cond A & 0 Cond B loss)
    assert [r["key"] for r in out] == [r["key"] for r in fallback]
    assert out[0]["promoted"] is True

    # Without explicit fallback, returns known rows untouched
    out_bare = BSA.allocate_from_posteriors(
        known,
        np.linspace(0.2, 0.01, len(known)),
        novel_rows=novels,
        p_novel=np.array([0.99]),
        config=cfg,
        top_k=10,
    )
    assert [r["key"] for r in out_bare] == [r["key"] for r in known]


def test_exact_expected_mrr_optimality() -> None:
    known = _make_known_rows(4)
    novels = [
        {"key": "NOVEL_A", "sp_plus_f": 6.0},
        {"key": "NOVEL_B", "sp_plus_f": 4.0},
    ]
    vouched = [
        {"key": "VOUCH_C", "sp_plus_f": 5.5, "base_rank": 8},
    ]
    p_known = np.array([0.35, 0.22, 0.10, 0.04])
    p_novel = np.array([0.50, 0.15])
    p_vouch = np.array([0.28])

    cfg = BSA.BayesSlotAllocatorConfig(
        enabled=True,
        protect_library_hits=True,
        preserve_known_order=True,
        lock_rank1=False,
        vouch_lock_rank1=False,
    )
    out = BSA.allocate_from_posteriors(
        known, p_known, novel_rows=novels, p_novel=p_novel, vouched_rows=vouched, p_vouched=p_vouch, config=cfg, top_k=7
    )
    prob_by_key = {
        **{known[i]["key"]: float(p_known[i]) for i in range(len(known))},
        "NOVEL_A": 0.50,
        "NOVEL_B": 0.15,
        "VOUCH_C": 0.28,
    }
    alloc_emrr = sum(prob_by_key[r["key"]] / float(r["rank"]) for r in out)

    # Brute-force check over all 7! = 5,040 permutations
    best_emrr = max(
        sum(prob_by_key[k] / float(idx + 1) for idx, k in enumerate(perm))
        for perm in itertools.permutations(prob_by_key.keys())
    )
    assert abs(alloc_emrr - best_emrr) <= 1e-12
    assert [r["key"] for r in out] == [
        "NOVEL_A",
        "KNOWN_00",
        "VOUCH_C",
        "KNOWN_01",
        "NOVEL_B",
        "KNOWN_02",
        "KNOWN_03",
    ]


def test_zero_duplicate_keys_and_never_demote_vouched() -> None:
    known = _make_known_rows(8)
    # KNOWN_05 is vouched with higher prob -> should move up and appear once
    # KNOWN_04 is vouched with lower prob -> should NOT demote and appear once
    # KNOWN_01 appears in novels -> must be deduplicated cleanly
    p_known = np.array([0.50, 0.30, 0.20, 0.15, 0.10, 0.05, 0.03, 0.01])
    vouched = [
        {"key": "KNOWN_05", "sp_plus_f": 5.0, "base_rank": 6},
        {"key": "KNOWN_04", "sp_plus_f": 2.0, "base_rank": 5},
    ]
    p_vouch = np.array([0.40, 0.02])
    novels = [{"key": "KNOWN_01", "sp_plus_f": 9.0}, {"key": "NOVEL_NEW", "sp_plus_f": 6.0}]
    p_novel = np.array([0.90, 0.25])

    cfg = BSA.BayesSlotAllocatorConfig(enabled=True, lock_rank1=False, vouch_lock_rank1=True)
    out = BSA.allocate_from_posteriors(
        known, p_known, novel_rows=novels, p_novel=p_novel, vouched_rows=vouched, p_vouched=p_vouch, config=cfg, top_k=25
    )
    keys = [r["key"] for r in out]
    assert len(keys) == len(set(keys))
    # KNOWN_05 promoted to Rank 2 (p=0.40 < KNOWN_00 p=0.50)
    assert keys[0] == "KNOWN_00"
    assert keys[1] == "KNOWN_05"
    # KNOWN_04 never demoted below its original p=0.10 (stays ahead of KNOWN_06 p=0.03)
    assert keys.index("KNOWN_04") < keys.index("KNOWN_06")


def test_lock_rank1_arm_a_guard() -> None:
    known = _make_known_rows(6)
    novels = [{"key": "NOVEL_STRONG", "sp_plus_f": 9.0}]
    cfg_a = BSA.BayesSlotAllocatorConfig(enabled=True, lock_rank1=True, vouch_lock_rank1=True)
    out = BSA.allocate_from_posteriors(
        known,
        np.array([0.20, 0.10, 0.05, 0.03, 0.02, 0.01]),
        novel_rows=novels,
        p_novel=np.array([0.95]),
        config=cfg_a,
        top_k=6,
    )
    assert out[0]["key"] == "KNOWN_00"
    assert out[1]["key"] == "NOVEL_STRONG"


def test_shortlist_consensus_strictly_ignores_non_shortlist_rows() -> None:
    keys = ["K0", "K1", "K2", "K3", "OUT_0", "OUT_1"]
    in_sl = np.array([True, True, True, True, False, False])
    fams_a = {
        "cos_ens4": np.array([5.0, 4.0, 3.0, 2.0, 99.0, -99.0]),
        "glacier_v2": np.array([0.9, 0.8, 0.7, 0.6, 1.0, 0.0]),
        "flare_v2": np.array([0.8, 0.9, 0.5, 0.4, 1.0, 0.0]),
        "w13c1_h2": np.array([3.0, 2.0, 1.0, 0.0, 50.0, -50.0]),
    }
    fams_b = {k: v.copy() for k, v in fams_a.items()}
    for k in fams_b:
        fams_b[k][4] = -1234.0
        fams_b[k][5] = 5678.0

    c_a = BSA.compute_shortlist_consensus_by_key(
        keys, in_sl, fams_a, w13c1_h2=fams_a["w13c1_h2"], w13c1_h1_bce=fams_a["w13c1_h2"]
    )
    c_b = BSA.compute_shortlist_consensus_by_key(
        keys, in_sl, fams_b, w13c1_h2=fams_b["w13c1_h2"], w13c1_h1_bce=fams_b["w13c1_h2"]
    )
    assert set(c_a.keys()) == {"K0", "K1", "K2", "K3"}
    assert c_a == c_b
    assert c_a["K0"]["max_fam_rank"] == pytest.approx(2.0)  # flare_v2 ranked K0 #2


def test_pure_numpy_json_roundtrip_and_monotone_signs(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n = 200
    Xk = rng.normal(size=(n, len(BSA.KNOWN_FEATURES)))
    yk = (Xk[:, 0] - Xk[:, 8] + rng.normal(scale=0.5, size=n) > 0).astype(np.float64)
    Xn = rng.normal(size=(n, len(BSA.NOVEL_FEATURES)))
    yn = (Xn[:, 0] + Xn[:, 4] + rng.normal(scale=0.5, size=n) > 0).astype(np.float64)
    Xv = rng.normal(size=(n, len(BSA.VOUCHED_FEATURES)))
    yv = (Xv[:, 0] - Xv[:, 6] + rng.normal(scale=0.5, size=n) > 0).astype(np.float64)

    kh = BSA.fit_monotone_logistic_head(Xk, yk, BSA.KNOWN_FEATURES, monotone_signs=BSA.KNOWN_MONO, l2=2.0)
    nh = BSA.fit_monotone_logistic_head(Xn, yn, BSA.NOVEL_FEATURES, monotone_signs=BSA.NOVEL_MONO, l2=2.0)
    vh = BSA.fit_monotone_logistic_head(Xv, yv, BSA.VOUCHED_FEATURES, monotone_signs=BSA.VOUCHED_MONO, l2=2.0)

    # Check exact sign constraints
    for head, mono in ((kh, BSA.KNOWN_MONO), (nh, BSA.NOVEL_MONO), (vh, BSA.VOUCHED_MONO)):
        for f, w in zip(head.features, head.coef):
            sgn = mono.get(f, 0)
            if sgn > 0:
                assert w >= 0.0
            elif sgn < 0:
                assert w <= 0.0

    alloc = BSA.BayesSlotAllocator(
        known_head=kh,
        novel_head=nh,
        vouched_head=vh,
        config=BSA.BayesSlotAllocatorConfig(enabled=True, lock_rank1=False),
    )
    p_json = tmp_path / "alloc.json"
    alloc.save_json(p_json)
    loaded = BSA.BayesSlotAllocator.load_json(p_json)

    assert float(np.max(np.abs(alloc.known_head.predict_proba(Xk) - loaded.known_head.predict_proba(Xk)))) == 0.0
    assert float(np.max(np.abs(alloc.novel_head.predict_proba(Xn) - loaded.novel_head.predict_proba(Xn)))) == 0.0
    assert float(np.max(np.abs(alloc.vouched_head.predict_proba(Xv) - loaded.vouched_head.predict_proba(Xv)))) == 0.0


def test_no_forbidden_imports() -> None:
    src_path = Path(BSA.__file__)
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("pipeline.results")
                assert not alias.name.startswith("legacy")
                assert alias.name not in ("pickle", "joblib")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("pipeline.results")
            assert not mod.startswith("legacy")
            assert mod not in ("pickle", "joblib")


def test_extract_live_vouched_db_rows_filters_strictly() -> None:
    shortlist = _make_known_rows(8)
    # Ranks 1..3 are annotated; Ranks 4..8 are unannotated
    raw_gen = [
        # Rank 2 (protected top-3 & annotated) -> excluded
        {"key": "KNOWN_01", "has_vnp1": True, "best_parent_key": "P1", "parent_modcos": 0.9},
        # Rank 5 unannotated, parent-grounded, cand != parent -> KEPT
        {"key": "KNOWN_04", "has_vnp1": True, "best_parent_key": "P1", "parent_modcos": 0.85},
        # Self-seed (cand_key == best_parent_key) -> excluded
        {"key": "KNOWN_05", "has_vnp1": True, "best_parent_key": "KNOWN_05", "parent_modcos": 0.9},
        # Not parent-grounded -> excluded
        {"key": "KNOWN_06", "has_vnp1": False, "has_regio": True, "best_parent_key": "P2", "parent_modcos": 0.8},
    ]
    vouched = BSA.extract_live_vouched_db_rows(raw_gen, shortlist, min_base_rank=4)
    assert [r["key"] for r in vouched] == ["KNOWN_04"]
    assert vouched[0]["base_rank"] == 5


def test_config_option_specs_default_off_and_validation(tmp_path: Path) -> None:
    from pipeline.config import PipelineConfig, SPEC_BY_KEY

    assert "deep_reach_bayes_allocator_file" in SPEC_BY_KEY
    assert "deep_reach_multicond_specialist_dir" in SPEC_BY_KEY
    cfg_default = PipelineConfig().validate(resolve_paths=False)
    assert cfg_default.deep_reach_bayes_allocator_file is None
    assert cfg_default.deep_reach_multicond_specialist_dir is None

    dummy = tmp_path / "alloc.json"
    dummy.write_text("{}", encoding="utf-8")
    # Must require --deep-reach
    with pytest.raises(ValueError, match="require --deep-reach"):
        PipelineConfig(deep_reach=False, deep_reach_bayes_allocator_file=str(dummy)).validate(resolve_paths=False)

    cfg_on = PipelineConfig(deep_reach=True, deep_reach_bayes_allocator_file=str(dummy)).validate(resolve_paths=False)
    assert cfg_on.deep_reach_bayes_allocator_file == str(dummy)


def test_novel_rows_include_spectral_and_simulated_and_vouched_has_real_sp_neural() -> None:
    known = _make_known_rows(6)
    novels = [{"key": "NOVEL_LIVE", "sp_neural": 7.5, "formula": 1.2, "sp_plus_f": 8.7, "glacier_v2": 0.88, "smiles": "CCO", "formula_key": 1, "formula_rank": 1}]
    out = BSA.allocate_from_posteriors(
        known,
        np.array([0.3, 0.2, 0.1, 0.05, 0.02, 0.01]),
        novel_rows=novels,
        p_novel=np.array([0.95]),
        config=BSA.BayesSlotAllocatorConfig(enabled=True, lock_rank1=False),
        top_k=6,
    )
    nov_out = next(r for r in out if r["key"] == "NOVEL_LIVE")
    assert nov_out["spectral"] == pytest.approx(7.5)
    assert nov_out["formula"] == pytest.approx(1.2)
    assert nov_out["simulated"] == pytest.approx(0.88)

    shortlist = [
        {**r, "sp_neural": 4.0 - 0.3 * i, "formula": 1.0, "glacier_v2": 0.7 - 0.05 * i, "cos_ens4": 2.0 - 0.2 * i, "flare_v1": 0.5, "flare_v2": 0.6, "iceberg_bf": 0.4}
        for i, r in enumerate(known)
    ]
    vouched = BSA.extract_live_vouched_db_rows(
        [{"key": "KNOWN_04", "has_vnp1": True, "best_parent_key": "PARENT_X", "parent_modcos": 0.85}],
        shortlist,
        min_base_rank=4,
    )
    assert len(vouched) == 1
    assert vouched[0]["sp_neural"] == pytest.approx(4.0 - 0.3 * 4)
    assert vouched[0]["glacier_v2"] == pytest.approx(0.7 - 0.05 * 4)
    assert vouched[0]["ranker_z"] == pytest.approx(2.0 - 0.2 * 4)
    assert vouched[0]["flare_v2"] == pytest.approx(0.6)


def test_e2e_live_exported_json_and_feature_parity_and_kaggle_bundle() -> None:
    from pipeline.deploy import kaggle_upload as KU
    from pipeline.isomer_rank import specialist_multicond as SM
    from pipeline.paths import INPUTS, OUT

    alloc_candidates = [
        INPUTS / "w14_t35_bayes_rank1_placer" / "lf_armB_cap3_rk15_nonsealed.json",
        OUT / "w14_t35_bayes_rank1_placer" / "nonsealed_exports_leakfree" / "lf_armB_cap3_rk15_nonsealed.json",
    ]
    alloc_path = next((p for p in alloc_candidates if p.is_file()), None)
    t15_dir = INPUTS / "w14_t15_multicond_specialist" / "specialist_v3_armA_htop1_zero_nonsealed"
    if alloc_path is None or not t15_dir.is_dir():
        pytest.skip("Exported leak-free T35 JSON or T15 nonsealed dir not present")

    alloc = BSA.BayesSlotAllocator.load_json(alloc_path)
    assert alloc.metadata.get("p_shipped_used") is False
    assert alloc.metadata.get("sealed_1_3_clusters") == 0

    # Verify kaggle_upload bundling helper on real T15 dir
    bundle = KU.multicond_specialist_bundle_files(t15_dir)
    assert set(bundle.keys()) == {"multicond_monotone_logistic.json", "multicond_monotone_hgbr.json", "multicond_specialist.record.json"}

    # Verify exact live-vs-offline feature parity (`max|df| < 1e-6`) on a realistic query
    mc_spec, _, _ = SM.load_multicond_specialist(t15_dir)
    import pandas as pd
    keys = [f"K{i:02d}" for i in range(6)]
    in_sl = np.array([True, True, True, True, True, True])
    rk = np.array([2.5, 1.8, 1.0, 0.5, 2.2, -0.5])
    gl = np.array([0.80, 0.72, 0.65, 0.55, 0.78, 0.40])
    fl2 = np.array([0.75, 0.60, 0.50, 0.45, 0.74, 0.30])
    h2 = np.array([3.0, 1.5, 0.8, 0.2, 2.8, -1.0])
    h1 = np.array([2.0, 1.0, 0.5, 0.1, 1.9, -0.8])
    ann = np.array([True, True, True, False, False, False])
    lib_cos = np.array([0.35, 0.20, 0.10, 0.05, 0.15, 0.0])

    consensus = BSA.compute_shortlist_consensus_by_key(
        keys, in_sl, {"cos_ens4": rk, "glacier_v2": gl, "flare_v2": fl2, "w13c1_h2": h2}, w13c1_h2=h2, w13c1_h1_bce=h1
    )
    live_known = [
        {
            "molecule_id": "m_test", "key": keys[i], "rank": i + 1, "score": 8.0 - 0.7 * i,
            "sp_neural": 5.0 - 0.5 * i, "formula": 1.0, "sp_plus_f": 6.0 - 0.5 * i,
            "prior": -2.0 if ann[i] else -5.0, "is_annotated": bool(ann[i]), "lib_sim": float(lib_cos[i]),
            "promoted": False, "is_generated": False, "formula_key": 100, "formula_rank": 1,
            "glacier_v2": float(gl[i]), "cos_ens4": float(rk[i]), "flare_v1": 0.5, "flare_v2": float(fl2[i]), "iceberg_bf": 0.4,
        }
        for i in range(6)
    ]
    sl_df = pd.DataFrame({"key": keys, "in_shortlist": in_sl, "w13c1_h2": h2, "w13c1_h1_bce": h1})
    k_ctx = SM.build_known_context(live_known, shortlist_df=sl_df, include_w13c1=True)
    novels = [
        {
            "key": "NOVEL_TEST_1", "smiles": "CCO", "formula_key": 100, "formula_rank": 1,
            "formula": 1.0, "sp_neural": 7.2, "sp_plus_f": 8.2, "glacier_v2": 0.85, "ranker_z": 2.9,
            "flare_v1": 0.7, "flare_v2": 0.82, "iceberg_bf": 0.6, "parent_modcos": 0.88,
            "has_vnp1": True, "n_routes": 2, "primary_source": "vnp_1step",
        }
    ]
    Xn = SM.extract_multicond_features(novels, k_ctx, schema=mc_spec.feature_schema)
    p_nov = mc_spec.predict_proba(Xn)
    vouched = BSA.extract_live_vouched_db_rows(
        [{"key": "K04", "has_vnp1": True, "best_parent_key": "PARENT_Z", "parent_modcos": 0.86, "n_routes": 1}],
        live_known, min_base_rank=4,
    )
    Xv = SM.extract_multicond_features(vouched, k_ctx, schema=mc_spec.feature_schema)
    p_vouch = mc_spec.predict_proba(Xv)

    out = alloc.allocate(
        live_known, consensus, novel_rows=novels, novel_spec_probs=p_nov, vouched_rows=vouched, vouched_spec_probs=p_vouch, top_k=6
    )
    assert len(out) == 6
    assert len({r["key"] for r in out}) == 6
    for r in out:
        if r.get("is_generated"):
            assert "spectral" in r and np.isfinite(float(r["spectral"]))
            assert "formula" in r and "simulated" in r


def test_apply_deep_reach_post_stage_live_bayes_no_crash_and_vouch_reorder(tmp_path: Path, monkeypatch) -> None:
    """End-to-end live test calling `apply_deep_reach_post_stage` with real exported JSON + T15 dir."""
    import pandas as pd
    import pyarrow as pa
    from pipeline.isomer_rank import combiner, deep_reach_stage as DRS
    from pipeline.isomer_rank.fusion import MOLECULE_SCHEMA, RANKED_SCHEMA
    from pipeline.paths import INPUTS, OUT

    alloc_candidates = [
        INPUTS / "w14_t35_bayes_rank1_placer" / "lf_armB_cap3_rk15_nonsealed.json",
        OUT / "w14_t35_bayes_rank1_placer" / "nonsealed_exports_leakfree" / "lf_armB_cap3_rk15_nonsealed.json",
    ]
    alloc_path = next((p for p in alloc_candidates if p.is_file()), None)
    t15_dir = INPUTS / "w14_t15_multicond_specialist" / "specialist_v3_armA_htop1_zero_nonsealed"
    if alloc_path is None or not t15_dir.is_dir():
        pytest.skip("Exported leak-free T35 JSON or T15 nonsealed dir not present")

    # Tiny 2-molecule synthetic table: m_unprom (!promoted) and m_prom (promoted == True)
    molecules = ["m_unprom", "m_prom"]
    n_cands_per_mol = 6
    n_tot = len(molecules) * n_cands_per_mol
    mol_arr = np.repeat(np.arange(len(molecules), dtype=np.int64), n_cands_per_mol)
    keys_list = [f"K{m}_{i:02d}" for m in range(2) for i in range(n_cands_per_mol)]
    ann_arr = np.array([True, True, True, False, False, False] * 2, dtype=bool)
    short_arr = np.ones(n_tot, dtype=bool)
    kept_arr = np.arange(n_tot, dtype=np.int64)

    ranked_dict = {
        "molecule_id": [molecules[int(m)] for m in mol_arr],
        "rank": [i + 1 for _ in range(2) for i in range(n_cands_per_mol)],
        "key": keys_list,
        "smiles": ["CCO"] * n_tot,
        "formula_key": [100] * n_tot,
        "formula_rank": [1] * n_tot,
        "score": [8.0 - 0.7 * i for _ in range(2) for i in range(n_cands_per_mol)],
        "prior": [-2.0 if a else -5.0 for a in ann_arr],
        "formula": [1.0] * n_tot,
        "spectral": [5.0 - 0.5 * i for _ in range(2) for i in range(n_cands_per_mol)],
        "fragment": [None] * n_tot,
        "analogue": [None] * n_tot,
        "library_cosine": [0.92 if (m == 1 and i == 0) else 0.15 for m in range(2) for i in range(n_cands_per_mol)],
        "library_spectra": [1 if (m == 1 and i == 0) else 0 for m in range(2) for i in range(n_cands_per_mol)],
        "promoted": [bool(m == 1 and i == 0) for m in range(2) for i in range(n_cands_per_mol)],
        "source": ["index"] * n_tot,
        "simulated": [0.7 - 0.05 * i for _ in range(2) for i in range(n_cands_per_mol)],
    }
    ranked_tbl = pa.table(ranked_dict, schema=RANKED_SCHEMA)
    mt_tbl = pa.table(
        {
            "molecule_id": molecules,
            "isomer_status": ["ok", "ok"],
            "n_spectra": [1, 1],
            "n_candidates": [n_cands_per_mol, n_cands_per_mol],
            "n_with_reference": [0, 1],
            "n_promoted": [0, 1],
            "n_guesses": [n_cands_per_mol, n_cands_per_mol],
            "n_written": [n_cands_per_mol, n_cands_per_mol],
            "status": ["ok", "ok"],
        },
        schema=MOLECULE_SCHEMA,
    )
    col = {"formula_key": np.full(n_tot, 100, dtype=np.uint64), "formula_rank": np.ones(n_tot, dtype=np.int64)}
    s_dict = {
        "formula": np.ones(n_tot, dtype=np.float64),
        "spectral": np.array(ranked_dict["spectral"], dtype=np.float64),
        "score": np.array(ranked_dict["score"], dtype=np.float64),
        "w13c1_h2": np.array([3.0, 1.5, 0.8, 0.2, 2.8, -1.0] * 2, dtype=np.float64),
        "w13c1_h1_bce": np.array([2.0, 1.0, 0.5, 0.1, 1.9, -0.8] * 2, dtype=np.float64),
    }

    # Stub Index and live generators so apply_deep_reach_post_stage runs in <1s without disk index
    class _DummyIndex:
        def __init__(self, *_a, **_kw):
            pass

    monkeypatch.setattr(DRS, "Index", _DummyIndex)

    def _fake_scorer(flat_novels, **_kw):
        n_f = len(flat_novels)
        return (
            np.full(n_f, 8.5, dtype=np.float64),
            np.full(n_f, 0.90, dtype=np.float64),
            {
                "ranker_z": np.full(n_f, 3.5, dtype=np.float64),
                "glacier_v2": np.full(n_f, 0.90, dtype=np.float64),
                "flare_v1": np.full(n_f, 0.80, dtype=np.float64),
                "flare_v2": np.full(n_f, 0.88, dtype=np.float64),
                "iceberg_bf": np.full(n_f, 0.70, dtype=np.float64),
            },
        )

    # Pre-seed merged_by_mol via vnp1 mock by monkeypatching merge_three_sources
    monkeypatch.setattr(
        DRS.DRG,
        "merge_three_sources",
        lambda mols, *_a: {
            "m_unprom": [
                {"molecule_id": "m_unprom", "key": "NOVEL_E2E_0", "smiles": "CCCO", "formula_key": 100, "has_vnp1": True, "best_parent_key": "P1", "parent_modcos": 0.92, "n_routes": 3, "primary_source": "vnp_1step"},
                {"molecule_id": "m_unprom", "key": "K0_04", "smiles": "CCO", "formula_key": 100, "has_vnp1": True, "best_parent_key": "P1", "parent_modcos": 0.88, "n_routes": 2, "primary_source": "vnp_1step"},
            ],
            "m_prom": [
                {"molecule_id": "m_prom", "key": "NOVEL_E2E_1", "smiles": "CCCO", "formula_key": 100, "has_vnp1": True, "best_parent_key": "P2", "parent_modcos": 0.92, "n_routes": 3, "primary_source": "vnp_1step"},
            ],
        },
    )

    out_ranked, out_mt, tel = DRS.apply_deep_reach_post_stage(
        ranked=ranked_tbl,
        mt=mt_tbl,
        molecules=molecules,
        mol=mol_arr,
        keys=pa.array(keys_list),
        col=col,
        kept=kept_arr,
        s=s_dict,
        term=np.zeros(n_tot, dtype=np.float64),
        short=short_arr,
        spec={},
        spectra_path=tmp_path / "dummy.parquet",
        c_record={"config": {"top": 10}},
        cfg=combiner.configure("formula-only", molecules, 0.5, log=lambda *_a, **_kw: None),
        opts={
            "deep_reach": True,
            "deep_reach_regio_cap": 0,
            "deep_reach_multicond_specialist_dir": str(t15_dir),
            "deep_reach_bayes_allocator_file": str(alloc_path),
        },
        reference=None,
        mode_hide=None,
        ranker=None,
        glacier=None,
        combiner_v2_cfg=None,
        cv2_new_sp_short=None,
        per_ckpt_cos=None,
        raw_ranker_cos_before_flare=np.array([2.5, 1.8, 1.0, 0.5, 2.2, -0.5] * 2, dtype=np.float64),
        raw_glacier_before_iceberg=np.array([0.80, 0.72, 0.65, 0.55, 0.78, 0.40] * 2, dtype=np.float64),
        raw_fl_v1_short=np.full(n_tot, 0.5, dtype=np.float64),
        raw_fl_v2_short=np.array([0.75, 0.60, 0.50, 0.45, 0.74, 0.30] * 2, dtype=np.float64),
        raw_ice_short=np.full(n_tot, 0.4, dtype=np.float64),
        eff_neg_null_energy="35ev",
        keep=6,
        index_path=tmp_path,
        virtual_scorer_fn=_fake_scorer,
        ann=ann_arr,
        log=lambda *_a, **_kw: None,
    )
    assert out_ranked.schema == RANKED_SCHEMA
    assert out_mt.schema == MOLECULE_SCHEMA
    df_out = out_ranked.to_pandas()
    # Promoted molecule keeps its Rank-1 promoted hit strictly untouched
    prom_rows = df_out[df_out["molecule_id"] == "m_prom"].sort_values("rank")
    assert prom_rows.iloc[0]["key"] == "K1_00"
    assert bool(prom_rows.iloc[0]["promoted"]) is True
    # Unpromoted molecule admits NOVEL_E2E_0 cleanly without KeyError: 'spectral' and zero duplicates
    unprom_rows = df_out[df_out["molecule_id"] == "m_unprom"].sort_values("rank")
    assert len(unprom_rows["key"].unique()) == len(unprom_rows)
    assert "NOVEL_E2E_0" in set(unprom_rows["key"])
    assert np.isfinite(float(unprom_rows[unprom_rows["key"] == "NOVEL_E2E_0"]["spectral"].iat[0]))


def test_live_vs_offline_feature_and_posterior_parity_n40(tmp_path: Path, monkeypatch) -> None:
    """Verify exact live-vs-offline parity (`max|df| < 1e-6`) when N=40 (>25) candidates exist."""
    import pandas as pd
    import pandas as pd
    import pyarrow as pa
    from pipeline.isomer_rank import combiner, deep_reach_stage as DRS, specialist_multicond as SM
    from pipeline.isomer_rank.fusion import MOLECULE_SCHEMA, RANKED_SCHEMA
    from pipeline.paths import INPUTS, OUT

    alloc_candidates = [
        INPUTS / "w14_t35_bayes_rank1_placer" / "lf_armB_cap3_rk15_nonsealed.json",
        OUT / "w14_t35_bayes_rank1_placer" / "nonsealed_exports_leakfree" / "lf_armB_cap3_rk15_nonsealed.json",
    ]
    alloc_path = next((p for p in alloc_candidates if p.is_file()), None)
    t15_dir = INPUTS / "w14_t15_multicond_specialist" / "specialist_v3_armA_htop1_zero_nonsealed"
    if alloc_path is None or not t15_dir.is_dir():
        pytest.skip("Exported leak-free T35 JSON or T15 nonsealed dir not present")

    n_tot = 40
    molecules = ["m_n40"]
    mol_arr = np.zeros(n_tot, dtype=np.int64)
    keys_list = [f"K_{i:02d}" for i in range(n_tot)]
    ann_arr = np.array([i < 5 for i in range(n_tot)], dtype=bool)
    short_arr = np.array([i < 35 for i in range(n_tot)], dtype=bool)  # 35 shortlisted, 5 non-shortlisted
    kept_arr = np.arange(n_tot, dtype=np.int64)
    scores = np.array([10.0 - 0.2 * i for i in range(n_tot)], dtype=np.float64)
    sp_vals = np.array([6.0 - 0.15 * i for i in range(n_tot)], dtype=np.float64)
    # Give K_30 (rank 31, in_shortlist==True, unannotated!) strong spectral channels so it is vouched!
    rk = np.linspace(3.0, -2.0, n_tot)
    gl = np.linspace(0.85, 0.20, n_tot)
    fl2 = np.linspace(0.80, 0.15, n_tot)
    h2 = np.linspace(3.0, -2.0, n_tot)
    h1 = np.linspace(2.0, -1.5, n_tot)
    rk[30], gl[30], fl2[30], h2[30], h1[30] = 2.9, 0.84, 0.79, 2.9, 1.9

    ranked_dict = {
        "molecule_id": ["m_n40"] * n_tot,
        "rank": list(range(1, n_tot + 1)),
        "key": keys_list,
        "smiles": ["CCO"] * n_tot,
        "formula_key": [100] * n_tot,
        "formula_rank": [1] * n_tot,
        "score": scores.tolist(),
        "prior": [-2.0 if a else -5.0 for a in ann_arr],
        "formula": [1.0] * n_tot,
        "spectral": sp_vals.tolist(),
        "fragment": [None] * n_tot,
        "analogue": [None] * n_tot,
        "library_cosine": [0.15] * n_tot,
        "library_spectra": [0] * n_tot,
        "promoted": [False] * n_tot,
        "source": ["index"] * n_tot,
        "simulated": gl.tolist(),
    }
    ranked_tbl = pa.table(ranked_dict, schema=RANKED_SCHEMA)
    mt_tbl = pa.table(
        {
            "molecule_id": molecules,
            "isomer_status": ["ok"],
            "n_spectra": [1],
            "n_candidates": [n_tot],
            "n_with_reference": [0],
            "n_promoted": [0],
            "n_guesses": [n_tot],
            "n_written": [n_tot],
            "status": ["ok"],
        },
        schema=MOLECULE_SCHEMA,
    )
    col = {"formula_key": np.full(n_tot, 100, dtype=np.uint64), "formula_rank": np.ones(n_tot, dtype=np.int64)}
    s_dict = {"formula": np.ones(n_tot), "spectral": sp_vals, "score": scores, "w13c1_h2": h2, "w13c1_h1_bce": h1}

    # Capture the exact posteriors produced inside live `apply_deep_reach_post_stage`
    captured: dict[str, object] = {}
    orig_allocate = BSA.BayesSlotAllocator.allocate

    def _spy_allocate(self, known_rows, consensus_by_key, **kw):
        pk, pn, pv = self.predict_posteriors(
            known_rows, consensus_by_key,
            novel_rows=kw.get("novel_rows", ()), novel_spec_probs=kw.get("novel_spec_probs"),
            vouched_rows=kw.get("vouched_rows", ()), vouched_spec_probs=kw.get("vouched_spec_probs"),
        )
        captured["live_n_known"] = len(known_rows)
        captured["live_vouched_keys"] = [r["key"] for r in kw.get("vouched_rows", ())]
        captured["live_pk"] = pk
        captured["live_pn"] = pn
        captured["live_pv"] = pv
        return orig_allocate(self, known_rows, consensus_by_key, **kw)

    class _DummyIndex:
        def __init__(self, *_a, **_kw):
            pass

    monkeypatch.setattr(DRS, "Index", _DummyIndex)
    monkeypatch.setattr(BSA.BayesSlotAllocator, "allocate", _spy_allocate)
    monkeypatch.setattr(
        DRS.DRG,
        "merge_three_sources",
        lambda mols, *_a: {
            "m_n40": [
                {"molecule_id": "m_n40", "key": "NOVEL_N40", "smiles": "CCCO", "formula_key": 100, "has_vnp1": True, "best_parent_key": "P1", "parent_modcos": 0.90, "n_routes": 2, "primary_source": "vnp_1step"},
                # K_30 is at rank 31 (>25!) and in_shortlist==True -> MUST be found by full-shortlist live vouching!
                {"molecule_id": "m_n40", "key": "K_30", "smiles": "CCO", "formula_key": 100, "has_vnp1": True, "best_parent_key": "P1", "parent_modcos": 0.88, "n_routes": 2, "primary_source": "vnp_1step"},
            ],
        },
    )

    def _fake_scorer(flat_novels, **_kw):
        n_f = len(flat_novels)
        return (
            np.full(n_f, 7.5, dtype=np.float64),
            np.full(n_f, 0.88, dtype=np.float64),
            {
                "ranker_z": np.full(n_f, 3.2, dtype=np.float64),
                "glacier_v2": np.full(n_f, 0.88, dtype=np.float64),
                "flare_v1": np.full(n_f, 0.75, dtype=np.float64),
                "flare_v2": np.full(n_f, 0.85, dtype=np.float64),
                "iceberg_bf": np.full(n_f, 0.65, dtype=np.float64),
            },
        )

    DRS.apply_deep_reach_post_stage(
        ranked=ranked_tbl, mt=mt_tbl, molecules=molecules, mol=mol_arr, keys=pa.array(keys_list),
        col=col, kept=kept_arr, s=s_dict, term=np.zeros(n_tot), short=short_arr, spec={},
        spectra_path=tmp_path / "dummy.parquet", c_record={},
        cfg=combiner.configure("formula-only", molecules, 0.5, log=lambda *_a, **_kw: None),
        opts={
            "deep_reach": True, "deep_reach_regio_cap": 0,
            "deep_reach_multicond_specialist_dir": str(t15_dir),
            "deep_reach_bayes_allocator_file": str(alloc_path),
        },
        reference=None, mode_hide=None, ranker=None, glacier=None, combiner_v2_cfg=None,
        cv2_new_sp_short=None, per_ckpt_cos=None,
        raw_ranker_cos_before_flare=rk, raw_glacier_before_iceberg=gl,
        raw_fl_v1_short=np.full(int(short_arr.sum()), 0.5),
        raw_fl_v2_short=fl2[short_arr], raw_ice_short=np.full(int(short_arr.sum()), 0.4),
        eff_neg_null_energy="35ev", keep=40, index_path=tmp_path,
        virtual_scorer_fn=_fake_scorer, ann=ann_arr, log=lambda *_a, **_kw: None,
    )

    # Now compute exact offline reference (`perm[:25]` + full shortlist vouching)
    alloc = BSA.BayesSlotAllocator.load_json(alloc_path)
    mc_spec, _, _ = SM.load_multicond_specialist(t15_dir)
    fl2_full = np.full(n_tot, np.nan)
    fl2_full[short_arr] = fl2[short_arr]
    consensus_off = BSA.compute_shortlist_consensus_by_key(
        keys_list, short_arr, {"cos_ens4": rk, "glacier_v2": gl, "flare_v2": fl2_full, "w13c1_h2": h2}, w13c1_h2=h2, w13c1_h1_bce=h1
    )
    off_known25 = [
        {
            "molecule_id": "m_n40", "key": keys_list[i], "rank": i + 1, "score": float(scores[i]),
            "sp_plus_f": float(sp_vals[i] + 1.0), "prior": -2.0 if ann_arr[i] else -5.0,
            "is_annotated": bool(ann_arr[i]), "lib_sim": 0.15, "promoted": False,
            "glacier_v2": float(gl[i]), "cos_ens4": float(rk[i]), "flare_v1": 0.5, "flare_v2": float(fl2_full[i]),
        }
        for i in range(25)
    ]
    sl_df = pd.DataFrame({"key": keys_list, "in_shortlist": short_arr, "w13c1_h2": h2, "w13c1_h1_bce": h1})
    k_ctx_off = SM.build_known_context(off_known25, shortlist_df=sl_df, include_w13c1=True)
    off_nov = [{
        "key": "NOVEL_N40", "smiles": "CCCO", "formula_key": 100, "formula_rank": 1,
        "formula": 1.0, "sp_neural": 7.5, "sp_plus_f": 8.5, "glacier_v2": 0.88, "ranker_z": 3.2,
        "flare_v1": 0.75, "flare_v2": 0.85, "iceberg_bf": 0.65, "parent_modcos": 0.90,
        "best_parent_key": "P1", "has_vnp1": True, "n_routes": 2, "primary_source": "vnp_1step",
    }]
    off_vouch = [{
        "key": "K_30", "smiles": "CCO", "formula_key": 100, "formula_rank": 1, "base_rank": 31, "rank": 31,
        "formula": 1.0, "sp_neural": float(sp_vals[30]), "sp_plus_f": float(sp_vals[30] + 1.0), "score": float(scores[30]),
        "glacier_v2": float(gl[30]), "ranker_z": float(rk[30]), "flare_v1": 0.5, "flare_v2": float(fl2[30]), "iceberg_bf": 0.4,
        "best_parent_key": "P1", "parent_modcos": 0.88, "has_vnp1": True, "n_routes": 2, "primary_source": "vnp_1step",
    }]
    p_nov_off = mc_spec.predict_proba(SM.extract_multicond_features(off_nov, k_ctx_off, schema=mc_spec.feature_schema))
    p_vouch_off = mc_spec.predict_proba(SM.extract_multicond_features(off_vouch, k_ctx_off, schema=mc_spec.feature_schema))
    pk_off, pn_off, pv_off = alloc.predict_posteriors(
        off_known25, consensus_off, novel_rows=off_nov, novel_spec_probs=p_nov_off, vouched_rows=off_vouch, vouched_spec_probs=p_vouch_off
    )

    assert captured["live_n_known"] == 25
    assert captured["live_vouched_keys"] == ["K_30"]
    assert float(np.max(np.abs(captured["live_pk"] - pk_off))) < 1e-6
    assert float(np.max(np.abs(captured["live_pn"] - pn_off))) < 1e-6
    assert float(np.max(np.abs(captured["live_pv"] - pv_off))) < 1e-6

    # Verify production integer-index `short` (as produced by shortlist.rows in fusion.py)
    # produces exact bit-identical posteriors without IndexError!
    short_int_idx = np.flatnonzero(short_arr).astype(np.int64)
    assert len(short_int_idx) < n_tot
    captured_int: dict[str, object] = {}

    def _spy_allocate_int(self, known_rows, consensus_by_key, **kw):
        pk, pn, pv = self.predict_posteriors(
            known_rows, consensus_by_key,
            novel_rows=kw.get("novel_rows", ()), novel_spec_probs=kw.get("novel_spec_probs"),
            vouched_rows=kw.get("vouched_rows", ()), vouched_spec_probs=kw.get("vouched_spec_probs"),
        )
        captured_int["live_pk"] = pk
        captured_int["live_pn"] = pn
        captured_int["live_pv"] = pv
        captured_int["live_vouched"] = list(kw.get("vouched_rows", ()))
        return orig_allocate(self, known_rows, consensus_by_key, **kw)

    monkeypatch.setattr(BSA.BayesSlotAllocator, "allocate", _spy_allocate_int)
    DRS.apply_deep_reach_post_stage(
        ranked=ranked_tbl, mt=mt_tbl, molecules=molecules, mol=mol_arr, keys=pa.array(keys_list),
        col=col, kept=kept_arr, s=s_dict, term=np.zeros(n_tot), short=short_int_idx, spec={},
        spectra_path=tmp_path / "dummy.parquet", c_record={},
        cfg=combiner.configure("formula-only", molecules, 0.5, log=lambda *_a, **_kw: None),
        opts={
            "deep_reach": True, "deep_reach_regio_cap": 0,
            "deep_reach_multicond_specialist_dir": str(t15_dir),
            "deep_reach_bayes_allocator_file": str(alloc_path),
        },
        reference=None, mode_hide=None, ranker=None, glacier=None, combiner_v2_cfg=None,
        cv2_new_sp_short=None, per_ckpt_cos=None,
        raw_ranker_cos_before_flare=rk, raw_glacier_before_iceberg=gl,
        raw_fl_v1_short=np.full(len(short_int_idx), 0.5),
        raw_fl_v2_short=fl2[short_int_idx], raw_ice_short=np.full(len(short_int_idx), 0.4),
        eff_neg_null_energy="35ev", keep=40, index_path=tmp_path,
        virtual_scorer_fn=_fake_scorer, ann=ann_arr, log=lambda *_a, **_kw: None,
    )
    assert np.array_equal(captured_int["live_pk"], captured["live_pk"])
    assert np.array_equal(captured_int["live_pn"], captured["live_pn"])
    assert np.array_equal(captured_int["live_pv"], captured["live_pv"])
    # Polish (b): K_30 outside `keep` (or empty smiles in known) falls back to Reach row SMILES
    assert captured_int["live_vouched"][0]["smiles"] == "CCO"


def test_rev_t35_v4_parity_polishes_rank_filter_and_smiles_fallback() -> None:
    """Verify rev-t35-v4 polishes:
    (a) `min_base_rank` filters on `r["rank"]` rather than list index;
    (b) empty `sr["smiles"]` falls back to Reach row `g["smiles"]`.
    """
    shortlist = [
        {"key": "K_R2", "rank": 2, "is_annotated": False, "smiles": "", "formula": 1.0, "sp_plus_f": 5.0},
        {"key": "K_R5", "rank": 5, "is_annotated": False, "smiles": "", "formula": 1.0, "sp_plus_f": 4.0},
        {"key": "K_R6", "rank": 6, "is_annotated": False, "smiles": "CCCC", "formula": 1.0, "sp_plus_f": 3.5},
        {"key": "K_R3_POS4", "rank": 3, "is_annotated": False, "smiles": "", "formula": 1.0, "sp_plus_f": 4.5},
    ]
    raw_gen = [
        {"key": "K_R2", "smiles": "CC", "has_vnp1": True, "best_parent_key": "P1", "parent_modcos": 0.9},
        {"key": "K_R5", "smiles": "CCC", "has_vnp1": True, "best_parent_key": "P1", "parent_modcos": 0.85},
        {"key": "K_R6", "smiles": "IGNORED", "has_vnp1": True, "best_parent_key": "P1", "parent_modcos": 0.80},
        {"key": "K_R3_POS4", "smiles": "CO", "has_vnp1": True, "best_parent_key": "P1", "parent_modcos": 0.88},
    ]
    vouched = BSA.extract_live_vouched_db_rows(raw_gen, shortlist, min_base_rank=4)
    assert [r["key"] for r in vouched] == ["K_R5", "K_R6"]
    assert vouched[0]["base_rank"] == 5
    assert vouched[0]["smiles"] == "CCC"
    assert vouched[1]["smiles"] == "CCCC"


def test_fusion_to_deep_reach_bayes_e2e_integer_short(tmp_path: Path, monkeypatch) -> None:
    """Real E2E test calling `fusion.finalize_and_write_mode` -> `deep_reach_stage.apply_deep_reach_post_stage`
    with production integer-index `short` (`len(short) < len(mol)`) and `deep_reach_bayes_allocator_file` enabled.
    """
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    from dataclasses import asdict
    from pipeline.config import PipelineConfig
    from pipeline.isomer_rank import combiner, deep_reach_stage as DRS, fusion, stage as IR_STAGE
    from pipeline.paths import INPUTS

    alloc_path = INPUTS / "w14_t35_bayes_rank1_placer" / "lf_armB_cap3_rk15_nonsealed.json"
    t15_dir = INPUTS / "w14_t15_multicond_specialist" / "specialist_v3_armA_htop1_zero_nonsealed"
    if not alloc_path.is_file() or not t15_dir.is_dir():
        pytest.skip("Installed T35 allocator or T15 specialist missing in INPUTS/")

    # 2 molecules, 20 candidates each (40 total); shortlist has 12 integer indices per molecule (24 < 40)
    n_per = 20
    n_tot = 2 * n_per
    molecules = ["m0", "m1"]
    mol_arr = np.repeat(np.arange(2, dtype=np.int32), n_per)
    rows_arr = np.arange(n_tot, dtype=np.int64)
    keys_list = [f"M{m}_K{i:02d}" for m in range(2) for i in range(n_per)]
    smiles_list = ["CCO"] * n_tot
    short_int = np.concatenate([np.arange(0, 12, dtype=np.int64), np.arange(20, 32, dtype=np.int64)])
    assert len(short_int) == 24 < n_tot

    # Include a tied-score pair at indices 3 & 4 of m0 to verify formula_rank tie-break
    scores = np.array([10.0 - 0.3 * (i % n_per) for i in range(n_tot)], dtype=np.float64)
    scores[4] = scores[3]  # exact score tie
    franks = np.ones(n_tot, dtype=np.int32)
    franks[3] = 2  # worse formula_rank
    franks[4] = 1  # better formula_rank -> should rank ahead of index 3 on tie
    fkeys = np.full(n_tot, 100, dtype=np.uint64)
    sp_vals = scores - 1.0
    ann_arr = np.zeros(n_tot, dtype=bool)
    ann_arr[[0, 1, 2, 20, 21, 22]] = True

    cand_dir = tmp_path / "candidates"
    cand_dir.mkdir()
    pq.write_table(pa.table({"smiles": pa.array(smiles_list)}), cand_dir / "candidates.parquet")
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    class _DummyIndex:
        def __init__(self, *_a, **_kw):
            pass

    monkeypatch.setattr(DRS, "Index", _DummyIndex)
    monkeypatch.setattr(
        DRS.DRG,
        "merge_three_sources",
        lambda mols, *_a: {
            "m0": [
                {"molecule_id": "m0", "key": "NOVEL_M0", "smiles": "CCCO", "formula_key": 100, "has_vnp1": True, "best_parent_key": "P1", "parent_modcos": 0.90, "n_routes": 2, "primary_source": "vnp_1step"},
                {"molecule_id": "m0", "key": "M0_K06", "smiles": "CCCCO", "formula_key": 100, "has_vnp1": True, "best_parent_key": "P1", "parent_modcos": 0.88, "n_routes": 2, "primary_source": "vnp_1step"},
            ],
            "m1": [],
        },
    )

    def _fake_scorer(flat_novels, **_kw):
        n_f = len(flat_novels)
        return (
            np.full(n_f, 8.5, dtype=np.float64),
            np.full(n_f, 0.90, dtype=np.float64),
            {
                "ranker_z": np.full(n_f, 3.0, dtype=np.float64),
                "glacier_v2": np.full(n_f, 0.90, dtype=np.float64),
                "flare_v1": np.full(n_f, 0.80, dtype=np.float64),
                "flare_v2": np.full(n_f, 0.85, dtype=np.float64),
                "iceberg_bf": np.full(n_f, 0.70, dtype=np.float64),
            },
        )

    cfg = combiner.configure("formula-only", molecules, 0.5, log=lambda *_a, **_kw: None)
    opts = {
        **asdict(PipelineConfig()),
        "lib_weight": None,
        "lib_floor": None,
        "multi_adduct_bonus": None,
        "deep_reach": True,
        "deep_reach_regio_cap": 0,
        "deep_reach_multicond_specialist_dir": str(t15_dir),
        "deep_reach_bayes_allocator_file": str(alloc_path),
        "batch_delta_net": False,
        "extlib_gapfill_parquet": None,
        "virtual_np_kmax": 0,
    }
    mode_s = {
        "formula": np.ones(n_tot, dtype=np.float64),
        "prior": np.zeros(n_tot, dtype=np.float64),
        "spectral": sp_vals.copy(),
        "fragment": None,
        "analogue": None,
        "score": scores.copy(),
        "w13c1_h2": np.linspace(3.0, -1.0, n_tot),
        "w13c1_h1_bce": np.linspace(2.0, -1.0, n_tot),
    }
    col = {"formula_key": fkeys, "formula_rank": franks}
    fctx = {
        "combiner_v2_cfg": None,
        "meta_reranker_cfg": None,
        "listnet_cfg": None,
        "e180_keys": None,
        "e180_mask": None,
        "reference_path": None,
        "extra_reference_parquet": None,
    }
    rec = fusion.finalize_and_write_mode(
        target_out=out_dir,
        mode_reference=None,
        mode_hide=None,
        base_score=scores.copy(),
        s=mode_s,
        term=np.zeros(n_tot, dtype=np.float64),
        contract="isomer_rank/v2",
        version="test",
        outputs=("ranked.parquet", "molecules.parquet", "record.json"),
        cfg=cfg,
        opts=opts,
        fctx=fctx,
        eff_e180_policy="off",
        q=0.5,
        annotated_first=False,
        cutoff=0.75,
        keep=25,
        candidates=cand_dir,
        c_record={"config": {"top": 10}},
        spectra=tmp_path / "dummy_spectra.parquet",
        spectra_sha256="0" * 64,
        chain_sha256=None,
        weights_file=None,
        cosines=None,
        ranker=None,
        molecules=molecules,
        mols=pd.DataFrame({"molecule_id": molecules, "status": ["ok", "ok"]}),
        mol=mol_arr,
        rows=rows_arr,
        keys=pa.array(keys_list),
        col=col,
        n_mol=2,
        short=short_int,
        first=np.zeros(n_tot, dtype=bool),
        spec={"mol": np.arange(2, dtype=np.int32), "n_spectra": np.ones(2, dtype=np.int32), "precursor_mz": np.array([300.0, 350.0]), "counts": {}},
        scores={},
        cos=None,
        per_ckpt_cos=None,
        raw_ranker_cos_before_flare=np.linspace(2.0, 0.0, n_tot),
        raw_glacier_before_iceberg=np.linspace(0.9, 0.1, n_tot),
        rich_out=None,
        raw_fl_v1_short=np.full(len(short_int), 0.5),
        raw_fl_v2_short=np.full(len(short_int), 0.6),
        raw_ice_short=np.full(len(short_int), 0.4),
        without_cosine=None,
        prior=np.zeros(n_tot, dtype=np.float64),
        w_info={},
        sim_info=None,
        spectral_info=None,
        frag_info=None,
        ana_info=None,
        np_info=None,
        share_info=None,
        flag_info=None,
        emb_info=None,
        batch_info=None,
        flare_info=None,
        iceberg_info=None,
        combiner_v2_info=None,
        aprior_info=None,
        with_candidates=molecules,
        duplicates=0,
        ann=ann_arr,
        base_timing={},
        t0=0.0,
        smiles_loader=lambda p, idxs: np.asarray([smiles_list[int(i)] for i in idxs], dtype=object),
        plain_fn=IR_STAGE.plain,
        kw_for_fn=IR_STAGE._kw_for,
        glacier=None,
        cv2_new_sp_short=None,
        eff_neg_null_energy="35ev",
        threads=1,
        processes=1,
        virtual_np_index=tmp_path,
        virtual_scorer_fn=_fake_scorer,
        log=lambda *_a, **_kw: None,
    )
    assert (out_dir / "ranked.parquet").is_file()
    out_ranked = pq.read_table(out_dir / "ranked.parquet")
    assert len(out_ranked) > 0
    assert rec["deep_reach"] is not None
    assert rec["deep_reach"]["bayes_allocator_enabled"] is True
    m0_keys = [
        str(k)
        for m, k in zip(out_ranked.column("molecule_id").to_pylist(), out_ranked.column("key").to_pylist())
        if m == "m0"
    ]
    assert m0_keys.index("M0_K04") < m0_keys.index("M0_K03")





