"""Unit tests for Path A + Path C Targeted Evaluation Suite (`boardsim_ac`).

Covers:
  - Strict CASMI lock & zero-leakage (`final_slice_t1.txt`, no `pipeline.results` / `legacy-pipeline` imports)
  - Component 1: `sample_virtual_boards` stratification (50/50 mass, 70/30 CHO, 5 strata, 0 intra-board dupes),
    `mask_metasci_self_keys`
  - Component 2A: `Tier 3A` (`Leave-IK14-Out`) and `Tier 3B` (`Leave-Congener-Cluster-Out`, `tau_cluster=0.72`
    and `0.65`, plus `same_murcko_dmw_da=48.0`) candidate & parent filtering
  - Component 2B: `Class 2B` (`Masked-Annotation Analog`) exact production `prior(k*)` drop & decoy invariance
  - Component 3: `ProfileSpec` loading & arbitrary `min_place >= 1` / `tail_kmax <= 6` admission policies,
    molecule-cluster paired bootstrap (verifying no cross-board double-counting!)
"""
from __future__ import annotations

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


def test_strict_casmi_lock_and_import_hygiene():
    for bad in ("casmi2022_transfer", "casmi2017", "CASMI_test", "/tmp/build/evaluation/casmi2022"):
        with pytest.raises(PermissionError, match="STRICT CASMI LOCK"):
            BAD.assert_no_casmi([bad])
    # Allowed dev datasets pass cleanly
    BAD.assert_no_casmi(BAD.ALLOWED_DEV_DATASETS)

    # Zero imports from pipeline.results or legacy-pipeline and zero casmi path reads
    import ast

    for rel in ("pipeline/evaluation/boardsim_ac_data.py", "pipeline/evaluation/boardsim_ac.py"):
        src = (ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("pipeline.results"), f"{rel} imports {alias.name}"
                    assert not alias.name.startswith("legacy"), f"{rel} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("pipeline.results"), f"{rel} imports from {node.module}"
                assert not node.module.startswith("legacy"), f"{rel} imports from {node.module}"
        # Ensure no non-docstring string literal references build/evaluation/casmi
        doc_nodes: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
                first = node.body[0]
                if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                    doc_nodes.add(id(first.value))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_nodes:
                assert "evaluation/casmi" not in node.value.lower(), f"{rel} must not read build/evaluation/casmi*"


def test_final_slice_t1_anti_leakage():
    t1 = BAD.load_final_slice_t1_keys()
    assert len(t1) > 0
    # If cached manifest exists, verify 0 overlap with final_slice_t1.txt and 0 CASMI datasets
    cache_pq = BAD.DEFAULT_CACHE_DIR / "timstof_np_expanded.parquet"
    if cache_pq.is_file():
        df = pd.read_parquet(cache_pq)
        BAD.assert_no_casmi(df["dataset"].unique().tolist())
        keys = set(df["primary_key"].dropna().astype(str))
        for ks in df["accepted_keys_csv"].dropna():
            if ks:
                keys.update(str(ks).split(","))
        assert len(keys & t1) == 0, "Enrolled manifest keys must have 0 overlap with final_slice_t1.txt"
        dev_sub = df[df["dataset"].isin(BAD.ALLOWED_DEV_DATASETS)]
        assert bool(dev_sub["is_dev04"].all()), "All dev04_cube enrolled molecules must have is_dev04 == True"


def test_mask_metasci_self_keys():
    df = pd.DataFrame(
        {
            "inchikey14": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"],
            "precursor_mz": [300.1, 350.2, 400.3],
        }
    )
    out = BAD.mask_metasci_self_keys(df, {"BBBBBBBBBBBBBB"})
    assert list(out["inchikey14"]) == ["AAAAAAAAAAAAAA", "CCCCCCCCCCCCCC"]


def test_tier3a_and_tier3b_congener_exclusions():
    # Quercetin (flavonol) vs 3-O-methylquercetin (close 1-methyl congener) vs caffeine (distant)
    truth_smi = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
    congener_smi = "COc1c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c2c1=O"  # 1-methyl sibling
    distant_smi = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"  # caffeine

    k2s = {
        "KEY_TRUTH_0001": truth_smi,
        "KEY_SIBLING_01": congener_smi,
        "KEY_DISTANT_01": distant_smi,
    }
    e3a = BAD.compute_congener_exclusions({"KEY_TRUTH_0001"}, truth_smi, k2s, regime="tier3a")
    assert e3a == {"KEY_TRUTH_0001"}

    # With tau_cluster=0.65 (and Murcko + dMW <= 48 Da), 1-methyl sibling is excluded while caffeine remains
    e3b_65 = BAD.compute_congener_exclusions({"KEY_TRUTH_0001"}, truth_smi, k2s, regime="tier3b", tau_cluster=0.65)
    assert "KEY_TRUTH_0001" in e3b_65
    assert "KEY_DISTANT_01" not in e3b_65

    e3b_murcko = BAD.compute_congener_exclusions(
        {"KEY_TRUTH_0001"}, truth_smi, k2s, regime="tier3b", tau_cluster=0.95, same_murcko_dmw_da=48.0
    )
    assert "KEY_TRUTH_0001" in e3b_murcko
    assert "KEY_SIBLING_01" in e3b_murcko
    assert "KEY_DISTANT_01" not in e3b_murcko

    # Candidate & parent filtering
    cand_df = pd.DataFrame({"key": ["KEY_TRUTH_0001", "KEY_SIBLING_01", "KEY_DISTANT_01"], "score": [1.0, 0.9, 0.5]})
    filt_c = BAD.filter_candidates_by_exclusion(cand_df, e3b_murcko)
    assert list(filt_c["key"]) == ["KEY_DISTANT_01"]

    gen_rows = [
        {"key": "GEN_FROM_SIB", "best_parent_key": "KEY_SIBLING_01"},
        {"key": "GEN_FROM_DIST", "best_parent_key": "KEY_DISTANT_01"},
    ]
    filt_g = BAD.filter_generated_by_parent_exclusion(gen_rows, e3b_murcko)
    assert [r["key"] for r in filt_g] == ["GEN_FROM_DIST"]


def test_class2b_masked_annotation_analog_prior_and_decoy_invariance():
    cfg = BAD.load_production_weight_config()
    cand_df = pd.DataFrame(
        {
            "key": ["K_TRUTH", "K_DECOY_ANN", "K_DECOY_PUB"],
            "formula_rank": [1, 1, 1],
        }
    )
    flags = {
        "K_TRUTH": {
            "in_coconut": True,
            "in_taxonomy": True,
            "obtainable": True,
            "in_library": True,
            "pmid_count": 25,
            "patent_count": 3,
            "n_taxa": 5,
            "np_score": 1.2,
        },
        "K_DECOY_ANN": {
            "in_coconut": True,
            "in_taxonomy": False,
            "obtainable": True,
            "in_library": False,
            "pmid_count": 10,
            "patent_count": 1,
            "n_taxa": 1,
            "np_score": 0.8,
        },
        "K_DECOY_PUB": {
            "in_coconut": False,
            "in_taxonomy": False,
            "obtainable": False,
            "in_library": False,
            "pmid_count": 0,
            "patent_count": 0,
            "n_taxa": 0,
            "np_score": 0.2,
        },
    }
    cos = np.array([0.8, 0.75, 0.5], dtype=np.float64)
    fllr = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    frank = np.array([1, 1, 1], dtype=np.int64)

    p_unm, s1_unm, _ = BAD.recompute_prior_and_shortlist_for_molecule(
        cand_df, flags, cfg=cfg, cosine=cos, formula_llr=fllr, formula_rank=frank, mask_truth_keys=None
    )
    p_msk, s1_msk, _ = BAD.recompute_prior_and_shortlist_for_molecule(
        cand_df, flags, cfg=cfg, cosine=cos, formula_llr=fllr, formula_rank=frank, mask_truth_keys={"K_TRUTH"}
    )
    # Masking K_TRUTH's curated DB flags must strictly drop its prior and pre-shortlist s1
    assert p_msk[0] < p_unm[0] - 0.1
    assert s1_msk[0] < s1_unm[0] - 0.1

    # Exact full-formula helper keeps rival decoys at exact cube_prior while dropping K_TRUTH
    cube_prior = np.array([-2.0, -2.5, -6.0], dtype=np.float64)
    p_full, _, _ = BAD.exact_full_formula_masked_prior(
        cand_df,
        flags,
        cfg=cfg,
        cosine=cos,
        formula_llr=fllr,
        formula_rank=frank,
        cube_prior=cube_prior,
        mask_truth_keys={"K_TRUTH"},
    )
    assert np.isclose(p_full[1], cube_prior[1])
    assert np.isclose(p_full[2], cube_prior[2])
    assert p_full[0] < cube_prior[0] - 1.0


def test_sample_virtual_boards_stratification_and_determinism():
    # Synthetic pool with 600 molecules covering all 4 (light x CHO) cells
    rows = []
    for i in range(600):
        is_light = (i % 2) == 0
        is_cho = (i % 10) < 7
        rows.append(
            {
                "dataset": "enveda_natural_products",
                "molecule_id": f"m-{i:04d}",
                "stratum_source": "enveda_0_4",
                "is_light_le348": is_light,
                "element_class": "CHO" if is_cho else "CHNO",
                "in_coconut": (i % 3) != 0,
                "in_primary_pool": True,
            }
        )
    mdf = pd.DataFrame(rows)
    b1 = BAC.sample_virtual_boards(mdf, n_boards=3, board_size=100, base_seed=20261205)
    b2 = BAC.sample_virtual_boards(mdf, n_boards=3, board_size=100, base_seed=20261205)
    assert len(b1) == 3
    for d1, d2 in zip(b1, b2):
        assert len(d1) == 100
        assert d1["molecule_id"].nunique() == 100  # zero intra-board duplicates
        assert list(d1["molecule_id"]) == list(d2["molecule_id"])  # deterministic
        assert list(d1["stratum"]) == list(d2["stratum"])
        assert int(d1["is_light_le348"].sum()) == 50  # 50% <= 348 Da
        assert int((d1["element_class"] == "CHO").sum()) == 70  # 70% CHO
        vc = d1["stratum"].value_counts().to_dict()
        assert vc == {
            "Class1_twins": 20,
            "Class2A_coconut": 22,
            "Class2B_unannot": 20,
            "Class3A_1hop": 23,
            "Class3B_cluster": 15,
        }


def test_profile_spec_arbitrary_min_place_and_tail_kmax():
    # Verify all 5 historical profiles parse cleanly
    for pname in (
        "wave_d_s4",
        "wave_d_s4_t1a",
        "wave_d_s4_t1a_v2_t1c_reach_v2",
        "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb",
        "wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal",
    ):
        spec = BAC.profile_spec_from_json(pname)
        assert spec.name == pname
        if spec.deep_reach:
            pol = spec.build_admission_policy()
            pol.validate()

    # Verify arbitrary min_place=1 and tail_kmax=6 (unlike legacy lao_runner)
    p1 = BAC.ProfileSpec(
        name="test_p1_tail6",
        deep_reach=True,
        deep_reach_min_place=1,
        deep_reach_tail_kmax=6,
        deep_reach_tail_min_place=6,
    )
    pol1 = p1.build_admission_policy()
    assert pol1.tier1_prob is not None
    assert pol1.tail_kmax == 6


def test_molecule_cluster_paired_bootstrap_no_double_counting():
    rng = np.random.default_rng(123)
    n_u = 100
    mols = [f"mol_{i}" for i in range(n_u)]
    a = rng.uniform(0.0, 1.0, size=n_u)
    b = a - rng.normal(0.05, 0.2, size=n_u)

    r1 = BAC.molecule_cluster_paired_bootstrap(a, b, mols, n_boot=1000, seed=42)
    # Repeat every observation 10x with identical molecule IDs (simulating cross-board overlap)
    r10 = BAC.molecule_cluster_paired_bootstrap(
        np.tile(a, 10), np.tile(b, 10), mols * 10, n_boot=1000, seed=42
    )
    assert r1["n_clusters"] == n_u
    assert r10["n_clusters"] == n_u
    assert r10["n_obs"] == 10 * n_u
    # Exact same point estimate and exact same cluster bootstrap CI!
    assert np.isclose(r1["delta"], r10["delta"], atol=1e-12)
    assert np.isclose(r1["ci_lo"], r10["ci_lo"], atol=1e-12)
    assert np.isclose(r1["ci_hi"], r10["ci_hi"], atol=1e-12)


def test_tier3b_strict_blank_parent_and_seed_exclusion():
    truth_smi = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"  # quercetin
    near_surv_smi = "O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"  # luteolin (surviving seed)
    distant_smi = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"  # caffeine (distant surviving seed)

    gen_rows = [
        # 1. Non-seed-derived with blank parent key -> must be fail-closed excluded in Tier 3B
        {"key": "G_BLANK_REF", "best_parent_key": "", "has_regio": False, "has_mmp_seed": False, "smiles": truth_smi},
        # 2. Seed-derived whose min_seed_rank (1) was deleted -> must be excluded
        {"key": "G_DEL_SEED", "best_parent_key": "", "has_regio": True, "min_seed_rank": 1, "smiles": truth_smi},
        # 3. Seed-derived whose min_seed_rank (2) survived, but only distant seed survives (T < 0.50) -> excluded
        {"key": "G_DIST_SEED", "best_parent_key": "", "has_regio": True, "min_seed_rank": 2, "smiles": truth_smi},
        # 4. Seed-derived whose min_seed_rank (2) survived and has close surviving seed (T >= 0.50) -> kept
        {"key": "G_OK_SEED", "best_parent_key": "", "has_regio": True, "min_seed_rank": 2, "smiles": truth_smi},
    ]

    # With only caffeine surviving: G_BLANK_REF, G_DEL_SEED, G_DIST_SEED, G_OK_SEED all excluded
    out_dist = BAD.filter_generated_by_parent_exclusion(
        gen_rows,
        set(),
        strict_tier3b=True,
        deleted_seed_ranks={1},
        surviving_top_seed_smiles=[distant_smi],
    )
    assert out_dist == []

    # With luteolin surviving: G_OK_SEED and G_DIST_SEED (rank 2, T >= 0.50 to luteolin) survive;
    # G_BLANK_REF (non-seed blank parent) and G_DEL_SEED (rank 1 deleted) are still excluded!
    out_near = BAD.filter_generated_by_parent_exclusion(
        gen_rows,
        set(),
        strict_tier3b=True,
        deleted_seed_ranks={1},
        surviving_top_seed_smiles=[near_surv_smi],
    )
    assert [r["key"] for r in out_near] == ["G_DIST_SEED", "G_OK_SEED"]


def test_unsupported_knobs_detection_and_no_noop_p59v2():
    # Default calibration profiles must NOT include the silent no-op p59v2 row
    cal_names = [p.name for p in BAC.default_calibration_profiles()]
    assert "wave_d_s4_t1a_v2_t1c_reach_v4_tier_cal_p59v2" not in cal_names
    assert len(cal_names) == 6

    # Profile with #59/#22 knobs must surface them in unsupported_knobs and refuse eval without flag
    p_rv4 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb")
    assert len(p_rv4.unsupported_knobs) > 0
    assert any("deep_reach_predicted_parent_" in k for k in p_rv4.unsupported_knobs)
    assert any("deep_reach_formula_rescue" in k for k in p_rv4.unsupported_knobs)

    with pytest.raises(ValueError, match="unsupported #59/#22 knobs"):
        BAC.main(["eval", "--profile", "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59_fb"])

