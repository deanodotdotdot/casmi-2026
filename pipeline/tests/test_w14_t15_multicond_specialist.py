"""Unit tests for Wave 14-2 T15 (`pipeline/isomer_rank/specialist_multicond.py`).

Tests:
  1. 5-condition episode construction (`lao`, `lao_nearest_parent_out`, `cluster_out_072`,
     `cluster_out_065`, `class2b_masked_indb`) with `strict_tier3b=True` and `y_gen == 0` on Class 2B.
  2. Strict IK14 + Morgan-2048 T>=0.72 cluster-disjoint 5-fold assignment.
  3. Shortlist-only W13-C1 z-scoring (unaffected by non-shortlisted rows).
  4. Un-aliased source provenance, `parent_modcos_pool_z`, and `n_distinct_parent_scaffolds`.
  5. Monotone `+1` constraints in both Logistic (`w_j >= 0`) and HGBR (`monotonic_cst`).
  6. Pure-NumPy JSON export/load parity (`max_abs_diff <= 1e-12`), zero `.joblib`/pickle files,
     and SHA-256 integrity verification.
  7. `H_top1 == 0.0` guard and library-promotion protection.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import specialist_multicond as SM

pytestmark = pytest.mark.slow


def _synthetic_mol_df_and_novels() -> tuple[pd.DataFrame, list[dict], list[dict], dict[str, dict], dict[str, str]]:
    """Construct a small synthetic molecule with known candidates, congener, distant scaffold, and novels."""
    # Truth: quercetin-like flavone; Congener: kaempferol-like (high Tanimoto); Distant: simple aliphatic acid
    smi_truth = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
    smi_cong = "O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12"      # Tanimoto ~0.82 to truth
    smi_mid = "O=c1cc(-c2ccccc2)oc2ccccc12"                   # Flavone core (lower Tanimoto)
    smi_far = "CCCCCCCCCCCCCCCC(=O)O"                         # Palmitic acid (Tanimoto ~0.05)

    cand_df = pd.DataFrame([
        {
            "molecule_id": "m1", "key": "K_TRUTH", "smiles": smi_truth,
            "formula_key": np.uint64(1), "formula_rank": 1, "formula_llr": 0.0, "formula": 0.0,
            "prior": -2.0, "in_shortlist": True, "sp_all": 4.0, "tot_base": 2.0, "sp_plus_f": 4.0,
            "cos_ens4": 0.85, "glacier_v2": 0.80, "flare_v1": 0.80, "flare_v2": 0.85, "iceberg_bf": np.nan,
            "b_w_cos": 1.0, "w13c1_h2": 0.90, "w13c1_h1_bce": 2.0,
        },
        {
            "molecule_id": "m1", "key": "K_CONG", "smiles": smi_cong,
            "formula_key": np.uint64(1), "formula_rank": 1, "formula_llr": 0.0, "formula": 0.0,
            "prior": -1.5, "in_shortlist": True, "sp_all": 3.0, "tot_base": 1.5, "sp_plus_f": 3.0,
            "cos_ens4": 0.70, "glacier_v2": 0.65, "flare_v1": 0.65, "flare_v2": 0.70, "iceberg_bf": np.nan,
            "b_w_cos": 0.8, "w13c1_h2": 0.60, "w13c1_h1_bce": 1.0,
        },
        {
            "molecule_id": "m1", "key": "K_MID", "smiles": smi_mid,
            "formula_key": np.uint64(1), "formula_rank": 1, "formula_llr": 0.0, "formula": 0.0,
            "prior": -1.0, "in_shortlist": True, "sp_all": 2.0, "tot_base": 1.0, "sp_plus_f": 2.0,
            "cos_ens4": 0.55, "glacier_v2": 0.50, "flare_v1": 0.50, "flare_v2": 0.55, "iceberg_bf": np.nan,
            "b_w_cos": 0.6, "w13c1_h2": 0.40, "w13c1_h1_bce": 0.2,
        },
        {
            "molecule_id": "m1", "key": "K_FAR", "smiles": smi_far,
            "formula_key": np.uint64(1), "formula_rank": 1, "formula_llr": 0.0, "formula": 0.0,
            "prior": -1.0, "in_shortlist": True, "sp_all": 1.0, "tot_base": 0.0, "sp_plus_f": 1.0,
            "cos_ens4": 0.30, "glacier_v2": 0.20, "flare_v1": 0.20, "flare_v2": 0.25, "iceberg_bf": np.nan,
            "b_w_cos": 0.3, "w13c1_h2": 0.10, "w13c1_h1_bce": -1.0,
        },
    ])

    flags_by_key = {
        "K_TRUTH": {"in_coconut": True, "obtainable": True, "pmid_count": 50, "patent_count": 0, "n_taxa": 10, "in_library": False, "np_score": 1.5},
        "K_CONG": {"in_coconut": True, "obtainable": True, "pmid_count": 30, "patent_count": 0, "n_taxa": 5, "in_library": False, "np_score": 1.2},
        "K_MID": {"in_coconut": True, "obtainable": True, "pmid_count": 20, "patent_count": 0, "n_taxa": 2, "in_library": False, "np_score": 0.8},
        "K_FAR": {"in_coconut": False, "obtainable": False, "pmid_count": 0, "patent_count": 0, "n_taxa": 0, "in_library": False, "np_score": 0.1},
    }
    parent_smiles_map = {
        "K_CONG": smi_cong,
        "K_MID": smi_mid,
        "K_FAR": smi_far,
    }
    # Condition B novels: one from K_CONG (highest modcos), one from K_FAR (survives cluster-out)
    cond_b_novels = [
        {
            "key": "K_TRUTH", "smiles": smi_truth, "formula_key": 1,
            "sp_neural": 4.2, "ranker_z": 1.8, "glacier_v2": 0.82, "flare_v1": 0.81, "flare_v2": 0.86,
            "has_vnp1": True, "has_vnp2": False, "has_regio": False, "has_mmp_parent": True,
            "sources": "vnp_1step,mmp_ref_parent", "parent_modcos": 0.88, "parent_n_matched": 12,
            "n_routes": 3, "min_seed_rank": 1, "mmp_count": 20, "best_parent_key": "K_CONG",
        },
        {
            "key": "K_NOV_FAR", "smiles": "CCCCCCCCCCCCCCCC(O)C(=O)O", "formula_key": 1,
            "sp_neural": 2.5, "ranker_z": 0.5, "glacier_v2": 0.45, "flare_v1": 0.45, "flare_v2": 0.50,
            "has_vnp1": False, "has_vnp2": True, "has_regio": False, "has_mmp_parent": False,
            "sources": "vnp_2step,p59_pred", "parent_modcos": 0.62, "parent_n_matched": 6,
            "n_routes": 1, "min_seed_rank": 3, "mmp_count": 0, "best_parent_key": "K_FAR",
        },
    ]
    cond_a_novels = [
        {
            "key": "K_NOV_A", "smiles": "CCCCCCCCCCCCCCCC(O)C(=O)O", "formula_key": 1,
            "sp_neural": 2.4, "ranker_z": 0.4, "glacier_v2": 0.42, "flare_v1": 0.42, "flare_v2": 0.48,
            "has_vnp1": True, "has_vnp2": False, "has_regio": False, "has_mmp_parent": False,
            "sources": "vnp_1step", "parent_modcos": 0.70, "parent_n_matched": 8,
            "n_routes": 2, "min_seed_rank": 2, "mmp_count": 0, "best_parent_key": "K_FAR",
        },
    ]
    return cand_df, cond_b_novels, cond_a_novels, flags_by_key, parent_smiles_map


def test_five_condition_episodes_construction() -> None:
    cand_df, cond_b, cond_a, flags_by_key, psmap = _synthetic_mol_df_and_novels()
    cfg = BAD.load_production_weight_config()
    eps = SM.build_five_condition_episodes_for_molecule(
        dataset="enveda_natural_products",
        molecule_id="m1",
        cluster_id="C1",
        truth_keys={"K_TRUTH"},
        truth_smiles=cand_df.loc[0, "smiles"],
        cand_df=cand_df,
        cond_b_novels=cond_b,
        cond_a_novels=cond_a,
        flags_by_key=flags_by_key,
        weight_cfg=cfg,
        parent_smiles_map=psmap,
        include_w13c1=True,
    )
    by_cond = {e.condition: e for e in eps}
    assert set(by_cond.keys()) == set(SM.CONDITION_NAMES)

    # 1. LAO keeps both novels; truth is positive
    assert {r["key"] for r in by_cond["lao"].novel_rows} == {"K_TRUTH", "K_NOV_FAR"}
    assert float(by_cond["lao"].y_gen.sum()) == 1.0

    # 2. LAO + nearest parent out deletes K_CONG (highest modcos 0.88), leaving only K_NOV_FAR
    assert {r["key"] for r in by_cond["lao_nearest_parent_out"].novel_rows} == {"K_NOV_FAR"}

    # 3 & 4. Cluster-out 0.72 and 0.65 delete K_CONG (T~0.82 >= 0.72), leaving K_NOV_FAR
    assert {r["key"] for r in by_cond["cluster_out_072"].novel_rows} == {"K_NOV_FAR"}
    assert {r["key"] for r in by_cond["cluster_out_065"].novel_rows} == {"K_NOV_FAR"}

    # 5. Class 2B masked in-DB keeps K_TRUTH in known_rows and sets y_gen == 0 for ALL novels
    ep2b = by_cond["class2b_masked_indb"]
    assert ep2b.is_indb_negative is True
    assert "K_TRUTH" in {r["key"] for r in ep2b.known_rows}
    assert float(ep2b.y_gen.sum()) == 0.0
    assert len(ep2b.y_gen) == len(ep2b.novel_rows)


def test_cluster_disjoint_folds_no_ik14_or_congener_leak() -> None:
    smi_q = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
    smi_k = "O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12"       # T >= 0.72 to smi_q
    smi_far1 = "CCCCCCCCCCCCCCCC(=O)O"
    smi_far2 = "c1ccc2c(c1)ccc1ccccc12"
    mols = [
        {"dataset": "d1", "molecule_id": "m1", "primary_key": "IK_Q", "smiles": smi_q},
        {"dataset": "d2", "molecule_id": "m2", "primary_key": "IK_Q", "smiles": smi_q},  # same IK14
        {"dataset": "d1", "molecule_id": "m3", "primary_key": "IK_K", "smiles": smi_k},  # T >= 0.72 congener
        {"dataset": "d1", "molecule_id": "m4", "primary_key": "IK_F1", "smiles": smi_far1},
        {"dataset": "d1", "molecule_id": "m5", "primary_key": "IK_F2", "smiles": smi_far2},
    ]
    cf = SM.assign_cluster_disjoint_folds(mols, n_folds=5, tau_cluster=0.72)
    # m1, m2 (same IK14), and m3 (T >= 0.72 congener) must share exact same cluster_id and fold
    assert cf[("d1", "m1")] == cf[("d2", "m2")]
    assert cf[("d1", "m1")] == cf[("d1", "m3")]
    # Distant molecules get distinct cluster IDs
    assert cf[("d1", "m4")][0] != cf[("d1", "m1")][0]
    assert cf[("d1", "m5")][0] != cf[("d1", "m1")][0]


def test_shortlist_only_w13c1_zscore_invariant() -> None:
    """W13-C1 z-scores must be computed strictly over in_shortlist==True rows, ignoring outside rows."""
    known_rows = [{"key": "K1"}, {"key": "K2"}, {"key": "K3"}]
    df_sl_only = pd.DataFrame([
        {"key": "K1", "in_shortlist": True, "w13c1_h2": 0.9, "w13c1_h1_bce": 2.0},
        {"key": "K2", "in_shortlist": True, "w13c1_h2": 0.5, "w13c1_h1_bce": 0.0},
        {"key": "K3", "in_shortlist": True, "w13c1_h2": 0.1, "w13c1_h1_bce": -2.0},
    ])
    df_with_outliers = pd.concat([
        df_sl_only,
        pd.DataFrame([
            {"key": "K_OUT1", "in_shortlist": False, "w13c1_h2": 999.0, "w13c1_h1_bce": 999.0},
            {"key": "K_OUT2", "in_shortlist": False, "w13c1_h2": -999.0, "w13c1_h1_bce": -999.0},
        ]),
    ], ignore_index=True)

    c1 = SM.compute_shortlist_w13c1_context(known_rows, df_sl_only)
    c2 = SM.compute_shortlist_w13c1_context(known_rows, df_with_outliers)
    for k in SM.W13C1_KNOWN_CONTEXT_FEATURES:
        assert abs(c1[k] - c2[k]) <= 1e-12, f"Non-shortlist outlier contaminated {k}: {c1[k]} vs {c2[k]}"


def test_unaliased_features_monotone_and_pure_numpy_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(1234)
    n = 600
    schema = SM.FEATURE_SCHEMA_V3_W13C1
    d = len(SM.FEATURES_BY_SCHEMA[schema])
    X = rng.standard_normal((n, d))
    # Construct label positively correlated with sp_plus_f (col 0) and sp_minus_maxk (col 9)
    logits = 1.2 * X[:, 0] + 0.8 * X[:, 9] - 0.5
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(n) < probs).astype(np.float64)

    spec = SM.MultiCondSpecialist(
        hgbr_max_iter=40,
        hgbr_min_samples_leaf=15,
        feature_schema=schema,
        random_state=7,
    ).fit(X, y)

    # 1. Verify monotone +1 weights in Logistic and monotonic_cst in HGBR
    feats = SM.FEATURES_BY_SCHEMA[schema]
    mono = SM.MONOTONE_BY_SCHEMA[schema]
    for j, f in enumerate(feats):
        if f in mono:
            assert spec.logit_.w_[j] >= -1e-12
    assert list(spec.hgbr_.monotonic_cst) == SM.monotone_constraints_vector(schema)

    # Verify monotonicity empirically: increasing sp_plus_f (index 0) never decreases probability
    X_hi = X.copy()
    X_hi[:, 0] += 3.0
    assert np.all(spec.predict_proba(X_hi) >= spec.predict_proba(X) - 1e-12)

    # 2. Save pure-NumPy JSONs and assert ZERO .joblib / .pkl files and parity <= 1e-12
    pol = SM.default_tier_policy_grid()["shipped_v4_base"]
    out_dir = tmp_path / "spec_v3"
    rec = SM.save_multicond_specialist(spec, out_dir, policy=pol, parity_X=X, max_parity_tol=1e-12)
    assert rec["hgbr_json_parity_max_abs_dp"] <= 1e-12
    assert not list(out_dir.glob("*.joblib"))
    assert not list(out_dir.glob("*.pkl"))

    loaded_spec, loaded_pol, loaded_rec = SM.load_multicond_specialist(out_dir)
    assert loaded_pol == pol
    assert loaded_rec["feature_schema"] == schema
    p_orig = spec.predict_proba(X)
    p_load = loaded_spec.predict_proba(X)
    assert float(np.max(np.abs(p_orig - p_load))) <= 1e-12

    # 3. Verify SHA-256 tamper detection
    hgbr_p = out_dir / "monotone_hgbr.json"
    hgbr_p.write_text(hgbr_p.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        SM.load_multicond_specialist(out_dir)


def test_unaliased_source_extraction_and_scaffolds() -> None:
    cand_df, cond_b, _cond_a, _flags, psmap = _synthetic_mol_df_and_novels()
    known_rows = [{"key": "K_CONG", "sp_plus_f": 3.0, "score": 1.5, "prior": -1.5, "promoted": False}]
    kctx = SM.build_known_context(known_rows, shortlist_df=cand_df, include_w13c1=True)
    X = SM.extract_multicond_features(
        cond_b, kctx, schema=SM.FEATURE_SCHEMA_V3_W13C1, parent_smiles_map=psmap
    )
    feats = SM.FEATURES_BY_SCHEMA[SM.FEATURE_SCHEMA_V3_W13C1]
    idx = {f: i for i, f in enumerate(feats)}
    assert X.shape == (2, len(feats))
    assert np.all(np.isfinite(X))
    # Row 0: vnp1 + mmp_parent, NOT 2hop, NOT p59
    assert X[0, idx["has_vnp1"]] == 1.0
    assert X[0, idx["is_mmp"]] == 1.0
    assert X[0, idx["is_2hop"]] == 0.0
    assert X[0, idx["is_p59_pred"]] == 0.0
    # Row 1: 2hop + p59_pred, NOT vnp1, NOT mmp
    assert X[1, idx["has_vnp1"]] == 0.0
    assert X[1, idx["is_2hop"]] == 1.0
    assert X[1, idx["is_p59_pred"]] == 1.0
    assert X[1, idx["is_mmp"]] == 0.0
    # parent_modcos_pool_z: row 0 (0.88) > row 1 (0.62)
    assert X[0, idx["parent_modcos_pool_z"]] > X[1, idx["parent_modcos_pool_z"]]
    # n_distinct_parent_scaffolds: 2 distinct parents (K_CONG flavone + K_FAR acyclic) -> log1p(2)
    assert abs(X[0, idx["n_distinct_parent_scaffolds"]] - np.log1p(2.0)) <= 1e-12


def test_htop1_guard_and_promoted_protection() -> None:
    """Verify H_top1==0 guard rejects Place-1 flips and promoted knowns are never displaced."""
    known_unprom = [
        {"key": "K_TRUTH", "rank": 1, "score": 2.0, "sp_plus_f": 2.0, "prior": 0.0, "promoted": False},
        {"key": "K_OTHER", "rank": 2, "score": 1.0, "sp_plus_f": 1.0, "prior": 0.0, "promoted": False},
    ]
    known_prom = [
        {**known_unprom[0], "promoted": True},
        known_unprom[1],
    ]
    novels = [
        {
            "key": "K_DECOY", "smiles": "CC", "formula_key": 1, "formula_rank": 1,
            "sp_plus_f": 6.0, "sp_neural": 6.0, "has_vnp1": True, "n_routes": 3,
            "sources": ["vnp_1step", "mmp_ref_parent"],
        }
    ]
    pol_aggr = SM.default_tier_policy_grid()["mc_p1_p40_m10_any"]
    pol_safe = SM.default_tier_policy_grid()["mc_safe_not1_t2p70"]

    # On promoted query, even aggressive Tier-1 policy NEVER displaces rank-1 promoted truth
    merged_prom = LIR.admit_specialist_candidates(known_prom, novels, [0.99], pol_aggr, top_k=25)
    assert merged_prom[0]["key"] == "K_TRUTH"

    # On unpromoted Class 2B episode, aggressive policy causes H_top1 flip, safe policy does not
    ep = SM.EpisodeRecord(
        dataset="enveda_natural_products",
        molecule_id="m1",
        cluster_id="C1",
        condition="class2b_masked_indb",
        truth_keys=frozenset({"K_TRUTH"}),
        known_rows=known_unprom,
        novel_rows=novels,
        known_ctx={},
        y_gen=np.array([0.0]),
        is_indb_negative=True,
    )
    res_aggr = SM.evaluate_policy_on_episodes([ep], [np.array([0.99])], pol_aggr)
    res_safe = SM.evaluate_policy_on_episodes([ep], [np.array([0.99])], pol_safe)
    assert res_aggr["h_top1_flips"] == 1
    assert res_safe["h_top1_flips"] == 0
    assert res_safe["h_top1"] == 0.0
