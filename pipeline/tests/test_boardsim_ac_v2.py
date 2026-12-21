"""Unit tests for Wave 14 `boardsim_ac` v2 (`T01`).

Covers:
  - Deterministic sealed 1/3 congener-cluster holdout (`SHA-256("w14_boardsim_seal_v1:" + cid) % 3 == 0`),
    zero cluster overlap between `dev_2_3` and `sealed_1_3`, and congener-pair co-assignment
  - Sealed holdout lock refusal on ALL splits including sealed clusters (`sealed_1_3`, `legacy_all`,
    `full_calibration`) without `--sealed-confirm-locked`, with zero manifest/disk I/O on refusal
  - Zero CASMI reads (`casmi_files_read == 0`) & zero overlap with `final_slice_t1.txt`
  - Honest `unsupported_knobs` detection for `#59` / `#22` / `#51b` (`reach_novel_formula_rescue`)
    while `W13-C1` (`subformula_ranker_*` + conditional blend hook) is supported live
  - Exact W13-C1 per-molecule variance lock (`stdR == 1.0`, `0%` prior shrinkage) preserving extra spectral terms
  - M8 per-molecule fate bucket accounting (5 in-DB buckets + 7 Class 3A/3B buckets, mutually exclusive)
  - M9 input-ablated Class 2B sanity (`spectral_only_fixed_shortlist`, `spectral_only`, `prior_only`)
  - Congener `cluster_id`-grouped paired bootstrap in `compare_profiles`
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.evaluation import boardsim_ac as BAC
from pipeline.evaluation import boardsim_ac_data as BAD


def test_sealed_cluster_partition_determinism_and_zero_overlap():
    quercetin = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
    methyl_q = "COc1c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c2c1=O"
    caffeine = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"
    rows = [
        {"dataset": "enveda_natural_products", "molecule_id": "m_q1", "primary_key": "KEY_QUERC_0001", "primary_smiles": quercetin, "in_primary_pool": True},
        {"dataset": "enveda_natural_products", "molecule_id": "m_q2", "primary_key": "KEY_QUERC_0002", "primary_smiles": methyl_q, "in_primary_pool": True},
        {"dataset": "enveda_natural_products", "molecule_id": "m_cf", "primary_key": "KEY_CAFF__0001", "primary_smiles": caffeine, "in_primary_pool": True},
    ]
    for i in range(30):
        rows.append(
            {
                "dataset": "gnps_timstof_stress",
                "molecule_id": f"m_{i:03d}",
                "primary_key": f"KEY_SYN_{i:06d}",
                "primary_smiles": "",
                "in_primary_pool": True,
            }
        )
    df = pd.DataFrame(rows)
    out = BAD.assign_congener_clusters(df, tau_cluster=0.65)
    assert "cluster_id" in out.columns and "board_split" in out.columns
    assert out.loc[0, "cluster_id"] == out.loc[1, "cluster_id"]
    assert out.loc[0, "board_split"] == out.loc[1, "board_split"]

    for cid, sp in zip(out["cluster_id"], out["board_split"]):
        h = int.from_bytes(hashlib.sha256(f"w14_boardsim_seal_v1:{cid}".encode("utf-8")).digest()[:8], "big")
        expected = "sealed_1_3" if (h % 3 == 0) else "dev_2_3"
        assert sp == expected

    dev_df = BAD.filter_manifest_by_split(out, "dev_2_3")
    seal_df = BAD.filter_manifest_by_split(out, "sealed_1_3", sealed_confirm_locked=True)
    dev_c = set(dev_df["cluster_id"].astype(str))
    seal_c = set(seal_df["cluster_id"].astype(str))
    assert len(dev_c & seal_c) == 0
    assert len(dev_df) + len(seal_df) == len(out)

    all_df = BAD.filter_manifest_by_split(out, "legacy_all", sealed_confirm_locked=True)
    assert len(all_df) == len(out)


def test_sealed_holdout_lock_refusal_all_sealed_splits_and_zero_io(monkeypatch):
    df = pd.DataFrame(
        {
            "dataset": ["enveda_natural_products", "enveda_natural_products"],
            "molecule_id": ["m1", "m2"],
            "primary_key": ["K1", "K2"],
            "in_primary_pool": [True, True],
        }
    )
    # Fail loudly if any manifest/file I/O is attempted before lock validation
    def _forbid_io(*args, **kwargs):
        raise AssertionError("Manifest/disk I/O must not run when split lock refuses")

    monkeypatch.setattr(BAD, "build_timstof_np_expanded_manifest", _forbid_io)

    for locked_split in ("sealed_1_3", "legacy_all", "full_calibration"):
        with pytest.raises(PermissionError, match="SEALED HOLDOUT LOCK"):
            BAD.filter_manifest_by_split(df, locked_split, sealed_confirm_locked=False)
        with pytest.raises(PermissionError, match="SEALED HOLDOUT LOCK"):
            BAC.main(["eval", "--profile", "wave_d_s4", "--split", locked_split])
        with pytest.raises(PermissionError, match="SEALED HOLDOUT LOCK"):
            BAC.main(["backtest", "--split", locked_split])
        with pytest.raises(PermissionError, match="SEALED HOLDOUT LOCK"):
            BAC.main(["m9", "--split", locked_split])


def test_real_manifest_disjointness_and_zero_leakage():
    cache_pq = BAD.DEFAULT_CACHE_DIR / "timstof_np_expanded.parquet"
    inputs_pq = BAD.INPUTS / "eval_boardsim_ac" / "timstof_np_expanded.parquet"
    if not cache_pq.is_file() and not inputs_pq.is_file():
        pytest.skip("timstof_np_expanded.parquet not built")
    src_pq = cache_pq if cache_pq.is_file() else inputs_pq
    df = pd.read_parquet(src_pq)
    BAD.assert_no_casmi(df["dataset"].unique().tolist())

    t1 = BAD.load_final_slice_t1_keys()
    keys = set(df["primary_key"].dropna().astype(str))
    for ks in df["accepted_keys_csv"].dropna():
        if ks:
            keys.update(str(ks).split(","))
    assert len(keys & t1) == 0

    summ = BAD.split_summary(df)
    assert summ["cluster_overlap"] == 0
    assert summ["dev_2_3_clusters"] + summ["sealed_1_3_clusters"] == summ["primary_total_clusters"]
    assert summ["dev_2_3_molecules"] + summ["sealed_1_3_molecules"] == summ["primary_total_molecules"]
    assert summ["dev_2_3_molecules"] >= 400
    assert summ["sealed_1_3_molecules"] >= 400


def test_honest_unsupported_knobs_and_live_w13c1_support(tmp_path):
    # Profile with #59v2 / #22 / #51b must honestly surface all three in unsupported_knobs,
    # while parsing W13-C1 knobs cleanly for live evaluation with --allow-unsupported-knobs.
    p_w13 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    assert any("deep_reach_predicted_parent_" in k for k in p_w13.unsupported_knobs)
    assert any("deep_reach_formula_rescue" in k for k in p_w13.unsupported_knobs)
    assert any("reach_novel_formula_rescue" in k for k in p_w13.unsupported_knobs)
    assert not any("subformula_ranker" in k for k in p_w13.unsupported_knobs)
    assert p_w13.subformula_ranker_weight == pytest.approx(0.015)
    assert p_w13.subformula_ranker_h1_frac == pytest.approx(0.25)

    # A profile with live Reach + W13-C1 (no #59/#22/#51b) has unsupported_knobs == ()
    p_live = {
        "schema_version": "pipeline_profile/v1",
        "name": "live_reach_plus_w13c1",
        "options": {
            "library_min_matched": 4,
            "library_cutoff": 0.75,
            "batch_delta_net": True,
            "deep_reach": True,
            "subformula_ranker_file": "$ROOT/build/w13c1_subformula_v2/w13c1_subformula_v2_last.pt",
            "subformula_ranker_weight": 0.015,
            "subformula_ranker_h1_frac": 0.25,
            "subformula_ranker_conditional_mode": "mol_top1_pubchem",
            "subformula_ranker_conditional_weight": 0.25,
        },
    }
    p_path = tmp_path / "live_w13c1.json"
    p_path.write_text(json.dumps(p_live), encoding="utf-8")
    spec_live = BAC.profile_spec_from_json(p_path)
    assert spec_live.unsupported_knobs == ()
    assert spec_live.subformula_ranker_conditional_mode == "mol_top1_pubchem"
    assert spec_live.subformula_ranker_conditional_weight == pytest.approx(0.25)


def test_m8_fate_bucket_classification_and_accounting():
    df_sl = pd.DataFrame({"key": ["K_TRUE", "K_DEC1", "K_DEC2"], "in_shortlist": [True, True, False]})
    assert BAC._classify_in_db_fate(["K_TRUE", "K_DEC1"], {"K_TRUE"}, df_sl) == "rank_1"
    assert BAC._classify_in_db_fate(["K_DEC1", "K_TRUE"], {"K_TRUE"}, df_sl) == "rank_2_3"
    assert BAC._classify_in_db_fate(["K_DEC1", "K_DEC2", "K_D3", "K_TRUE"], {"K_TRUE"}, df_sl) == "rank_4_25"
    assert BAC._classify_in_db_fate(["K_DEC1", "K_DEC2"], {"K_TRUE"}, df_sl) == "in_shortlist_gt25"
    df_nosl = pd.DataFrame({"key": ["K_TRUE", "K_DEC1"], "in_shortlist": [False, True]})
    assert BAC._classify_in_db_fate(["K_DEC1"], {"K_TRUE"}, df_nosl) == "not_in_shortlist"

    assert (
        BAC._classify_class3_fate(
            ["K_D1", "K_TRUE"], {"K_TRUE"},
            killed_by_false_promo=False, stage2_scored_keys={"K_TRUE"}, raw_surviving_gen_keys={"K_TRUE"}, had_surviving_parent=True,
        )
        == "placed_1_3"
    )
    assert (
        BAC._classify_class3_fate(
            ["K_D1", "K_D2", "K_D3", "K_TRUE"], {"K_TRUE"},
            killed_by_false_promo=False, stage2_scored_keys={"K_TRUE"}, raw_surviving_gen_keys={"K_TRUE"}, had_surviving_parent=True,
        )
        == "placed_4_25"
    )
    assert (
        BAC._classify_class3_fate(
            ["K_D1"], {"K_TRUE"},
            killed_by_false_promo=True, stage2_scored_keys={"K_TRUE"}, raw_surviving_gen_keys={"K_TRUE"}, had_surviving_parent=True,
        )
        == "killed_by_false_promo"
    )
    assert (
        BAC._classify_class3_fate(
            ["K_D1"], {"K_TRUE"},
            killed_by_false_promo=False, stage2_scored_keys={"K_TRUE"}, raw_surviving_gen_keys={"K_TRUE"}, had_surviving_parent=True,
        )
        == "stage2_rejected_by_specialist"
    )
    assert (
        BAC._classify_class3_fate(
            ["K_D1"], {"K_TRUE"},
            killed_by_false_promo=False, stage2_scored_keys=set(), raw_surviving_gen_keys={"K_TRUE"}, had_surviving_parent=True,
        )
        == "generated_filtered_stage1"
    )
    assert (
        BAC._classify_class3_fate(
            ["K_D1"], {"K_TRUE"},
            killed_by_false_promo=False, stage2_scored_keys=set(), raw_surviving_gen_keys=set(), had_surviving_parent=True,
        )
        == "parent_retrieved_not_generated"
    )
    assert (
        BAC._classify_class3_fate(
            ["K_D1"], {"K_TRUE"},
            killed_by_false_promo=False, stage2_scored_keys=set(), raw_surviving_gen_keys=set(), had_surviving_parent=False,
        )
        == "no_parent_retrieved"
    )

    strata = np.array(["Class2B_unannot", "Class2B_unannot", "Class3A_1hop", "Class3A_1hop"], dtype=object)
    fates = ["rank_1", "in_shortlist_gt25", "placed_4_25", "no_parent_retrieved"]
    ft = BAC._aggregate_fate_table(strata, fates)
    assert sum(ft["by_stratum"]["Class2B_unannot"].values()) == 2
    assert sum(ft["by_stratum"]["Class3A_1hop"].values()) == 2


def test_m9_ablation_modes_and_w13c1_variance_lock():
    class _MiniCtx:
        def __init__(self):
            self.weight_cfg = BAD.load_production_weight_config()
            self.flags_by_key = {
                "K_TRUE": {"in_coconut": True, "obtainable": True, "pmid_count": 20, "patent_count": 1, "n_taxa": 2, "np_score": 1.0},
                "K_DEC1": {"in_coconut": True, "obtainable": True, "pmid_count": 15, "patent_count": 1, "n_taxa": 1, "np_score": 0.8},
                "K_DEC2": {"in_coconut": False, "obtainable": False, "pmid_count": 0, "patent_count": 0, "n_taxa": 0, "np_score": 0.1},
            }
            self.mol_info = {
                ("ds", "m1"): {"truth_keys": {"K_TRUE"}, "primary_smiles": "", "is_light_le348": True, "cluster_id": "CL1"}
            }
            # Include a +1.25 extra spectral rule term (tot_base != prior + formula + sp_all) to verify additive preservation!
            self.mol_cands = {
                ("ds", "m1"): pd.DataFrame(
                    {
                        "key": ["K_TRUE", "K_DEC1", "K_DEC2"],
                        "smiles": ["C", "CC", "CCC"],
                        "formula_key": np.array([1, 1, 1], dtype=np.uint64),
                        "formula_rank": np.array([1, 1, 1], dtype=np.int64),
                        "formula_llr": np.array([0.0, 0.0, 0.0], dtype=np.float64),
                        "formula": np.array([0.0, 0.0, 0.0], dtype=np.float64),
                        "prior": np.array([-1.5, -1.8, -6.0], dtype=np.float64),
                        "in_shortlist": np.array([True, True, True], dtype=bool),
                        "sp_all": np.array([5.0, 3.0, 1.0], dtype=np.float64),
                        "tot_base": np.array([4.75, 1.2, -5.0], dtype=np.float64),
                        "sp_plus_f": np.array([5.0, 3.0, 1.0], dtype=np.float64),
                        "cos_ens4": np.array([0.9, 0.7, 0.3], dtype=np.float64),
                        "b_w_cos": np.array([4.5, 3.5, 1.5], dtype=np.float64),
                        "w13c1_h2": np.array([2.0, 0.5, -1.0], dtype=np.float64),
                        "w13c1_h1_bce": np.array([1.5, 0.2, -0.8], dtype=np.float64),
                    }
                )
            }

    ctx = _MiniCtx()
    # 1. W13-C1 exact variance lock (stdR == 1.0, 0% prior shrinkage) AND preserves extra +1.25 rule term
    spec_w = BAC.ProfileSpec(
        name="w13c1_test",
        subformula_ranker_file="dummy.pt",
        subformula_ranker_weight=0.15,
        subformula_ranker_h1_frac=0.25,
    )
    diag: dict[str, float] = {}
    df_w, _ = BAC._prepare_molecule_stage1_stage2(ctx, "ds", "m1", "Class2A_coconut", spec_w, diag_out=diag)
    assert diag["w13c1_max_abs_std_ratio_err"] < 1e-12
    assert np.isclose(np.std(df_w["sp_all"].to_numpy()), np.std(ctx.mol_cands[("ds", "m1")]["sp_all"].to_numpy()), atol=1e-12)
    extra_after = df_w["tot_base"].to_numpy() - (df_w["prior"].to_numpy() + df_w["formula"].to_numpy() + df_w["sp_all"].to_numpy())
    assert np.allclose(extra_after, np.array([1.25, 0.0, 0.0]), atol=1e-12)

    # 2. M9 spectral_only_fixed_shortlist preserves exact Class 2B masked shortlist while zeroing prior
    df_full, _ = BAC._prepare_molecule_stage1_stage2(ctx, "ds", "m1", "Class2B_unannot", spec_w)
    df_fix, _ = BAC._prepare_molecule_stage1_stage2(
        ctx, "ds", "m1", "Class2B_unannot", replace(spec_w, ablation_mode="spectral_only_fixed_shortlist")
    )
    assert np.array_equal(df_fix["in_shortlist"].to_numpy(), df_full["in_shortlist"].to_numpy())
    assert np.allclose(df_fix["prior"].to_numpy(), 0.0)
    assert np.allclose(df_fix["tot_base"].to_numpy(), df_full["tot_base"].to_numpy() - df_full["prior"].to_numpy())

    # 3. M9 spectral_only zeroes prior & preserves extra spectral rules
    df_so, _ = BAC._prepare_molecule_stage1_stage2(
        ctx, "ds", "m1", "Class2B_unannot", replace(spec_w, ablation_mode="spectral_only")
    )
    assert np.allclose(df_so["prior"].to_numpy(), 0.0)

    # 4. M9 prior_only sets sp_all == 0 and tot_base == prior + formula
    df_po, _ = BAC._prepare_molecule_stage1_stage2(
        ctx, "ds", "m1", "Class2B_unannot", replace(spec_w, ablation_mode="prior_only")
    )
    assert np.allclose(df_po["sp_all"].to_numpy(), 0.0)
    assert np.allclose(df_po["tot_base"].to_numpy(), df_po["prior"].to_numpy() + df_po["formula"].to_numpy())

    # 5. Invalid ablation_mode raises ValueError
    with pytest.raises(ValueError, match="Unknown ablation_mode"):
        BAC._prepare_molecule_stage1_stage2(ctx, "ds", "m1", "Class2B_unannot", replace(spec_w, ablation_mode="bogus"))


def test_compare_profiles_bootstraps_by_cluster_id():
    # 6 observations across 6 distinct molecule IDs, but only 2 distinct cluster_ids
    cand = {
        "profile": "cand",
        "false_promo_reach_kills": 0,
        "tier1_harms_2b": 0,
        "_mrr_flat": np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]),
        "_strata_flat": np.array(["Class2B_unannot"] * 6, dtype=object),
        "_mols_flat": [f"m{i}" for i in range(6)],
        "_clusters_flat": ["C1", "C1", "C1", "C2", "C2", "C2"],
    }
    base = {
        **cand,
        "profile": "base",
        "_mrr_flat": np.zeros(6),
    }
    cmp = BAC.compare_profiles(cand, base, n_boot=200, seed=42)
    assert cmp["bootstrap_group"] == "cluster_id"
    assert cmp["overall"]["n_clusters"] == 2
    assert cmp["by_stratum"]["Class2B_unannot"]["n_clusters"] == 2
