"""Unit and contract tests for Wave 22B (`w22b-lib-promotion-guard`).

Verifies:
  - Exact `0.501` baseline parity (`GuardConfig(arm="baseline")` == `score.order`, saved records <= 1e-12)
  - Zero prior shrinkage and bit-exact invariance on all non-promoted molecules
  - Non-negative library bonus weights (`>= 0`) and monotonicity
  - Exact Arm 1, Arm 2 (`demote`, `hedge_r2`, `min_sp_lead`), Arm 3, Arm 4A, and Arm 4B semantics
  - Leading-only `promoted` mask on Arm 4B (never blocks deep Track 2 specialist slots)
  - P3 shuffled-spectrum null control sanity
  - Strict cluster-disjoint OOF folds, zero CASMI reads, and valid `summary.json`
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
W22B_DIR = ROOT / "pipeline" / "results" / "w22b_lib_promotion_guard"
if str(W22B_DIR) not in sys.path:
    sys.path.insert(0, str(W22B_DIR))

from lib_guard import GuardConfig, build_arm_catalog, order_molecule_guarded
from pipeline.isomer_rank import score as rank_score
from pipeline.results import summary_registry as SR


def test_baseline_exact_parity_against_score_order():
    rng = np.random.default_rng(20261212)
    base_cfg = GuardConfig(name="baseline_0501", arm="baseline")
    for _ in range(30):
        n = int(rng.integers(5, 60))
        tot = rng.normal(0.0, 3.0, size=n)
        frank = rng.integers(1, 5, size=n)
        lib = np.where(rng.random(n) < 0.25, rng.uniform(0.5, 0.99, size=n), np.nan)
        cut = np.where(rng.random(n) < 0.1, 0.90, 0.75)
        p_ref, pr_ref = rank_score.order(np.zeros(n, dtype=np.int64), tot, frank, lib, cut)
        p_got, pr_got = order_molecule_guarded(tot, frank, lib, cut, base_cfg)
        assert np.array_equal(p_got, p_ref)
        assert np.array_equal(pr_got, pr_ref)


def test_non_promoted_molecules_zero_change_zero_prior_shrinkage():
    """All Arms 1-4 must leave molecules with zero baseline-promoted candidates 100% untouched."""
    rng = np.random.default_rng(7)
    n = 40
    tot = rng.normal(0.0, 2.5, size=n)
    prior = rng.normal(-2.0, 1.5, size=n)
    sp_pf = tot - prior
    frank = rng.integers(1, 4, size=n)
    lib = np.where(rng.random(n) < 0.4, rng.uniform(0.30, 0.749, size=n), np.nan)
    cut = np.full(n, 0.75, dtype=np.float64)
    in_sl = np.ones(n, dtype=bool)
    p_ref, pr_ref = rank_score.order(np.zeros(n, dtype=np.int64), tot, frank, lib, cut)
    assert not pr_ref.any()

    sample_cfgs = [
        GuardConfig(name="a1", arm="arm1", cutoff_override=0.80),
        GuardConfig(name="a1mp", arm="arm1", max_prom_count=2),
        GuardConfig(name="a2d", arm="arm2", tau_lock=0.90, veto_metric="dscore", veto_thr=1.5, veto_action="demote"),
        GuardConfig(name="a2h", arm="arm2", tau_lock=0.90, veto_metric="dscore", veto_thr=1.5, veto_action="hedge_r2", min_sp_lead=0.0),
        GuardConfig(name="a3", arm="arm3", prom_blend_mode="score", prom_blend_alpha=0.01),
        GuardConfig(name="a4a", arm="arm4a", prom_blend_mode="score", prom_blend_alpha=0.01, tau_lock=0.90, veto_metric="dscore", veto_thr=2.0, veto_action="hedge_r2", min_sp_lead=0.0),
        GuardConfig(name="a4b_dem", arm="arm4b", tau_lock=0.95, soft_bonus_base=2.0, soft_bonus_slope=25.0, soft_bonus_hedge_r2=False),
        GuardConfig(name="a4b_hr2", arm="arm4b", tau_lock=0.95, soft_bonus_base=2.0, soft_bonus_slope=25.0, soft_bonus_hedge_r2=True),
    ]
    for cfg in sample_cfgs:
        p_got, pr_got = order_molecule_guarded(tot, frank, lib, cut, cfg, sp_pf=sp_pf, in_sl=in_sl)
        assert np.array_equal(p_got, p_ref), f"Non-promoted changed under {cfg.name}"
        assert np.array_equal(pr_got, pr_ref), f"Promoted mask changed under {cfg.name}"


def test_arm2_hedge_r2_and_zero_prior_spectral_guard():
    """Verify Rank-2 hedge places neural R1 at Rank 1, promoted hit at Rank 2, and respects min_sp_lead."""
    # Candidate 0: neural R1 (tot=10, sp_pf=8, prior=2, no lib)
    # Candidate 1: promoted hit (tot=7, sp_pf=7.5, prior=-0.5, lib=0.82) -> dscore=3.0, dsp=+0.5
    # Candidate 2: promoted hit with stronger sp_pf than R1 (sp_pf=9.0, prior=-2.0) -> prior-only disagreement!
    tot = np.array([10.0, 7.0, 5.0, 4.0])
    frank = np.array([1, 1, 1, 1])
    lib = np.array([np.nan, 0.82, np.nan, np.nan])
    cut = np.full(4, 0.75)

    # Case 1: spectral agrees (sp_pf[0]=8.0 > sp_pf[1]=7.5 -> lead +0.5 >= 0.0) -> hedge_r2 fires!
    sp_agree = np.array([8.0, 7.5, 5.0, 4.0])
    cfg = GuardConfig(name="hr2_sp0", arm="arm2", tau_lock=0.90, veto_metric="dscore", veto_thr=2.0, veto_action="hedge_r2", min_sp_lead=0.0)
    perm, prom = order_molecule_guarded(tot, frank, lib, cut, cfg, sp_pf=sp_agree)
    assert list(perm[:2]) == [0, 1]
    assert not prom[0] and prom[1] and not prom[2]

    # Case 2: prior-only disagreement (sp_pf[0]=6.0 < sp_pf[1]=8.5 -> lead -2.5 < 0.0) -> veto BLOCKED!
    sp_prior_only = np.array([6.0, 8.5, 5.0, 4.0])
    perm2, prom2 = order_molecule_guarded(tot, frank, lib, cut, cfg, sp_pf=sp_prior_only)
    assert int(perm2[0]) == 1
    assert prom2[1]

    # Case 3: high lib >= tau_lock=0.90 -> locked, never vetoed even with huge dscore!
    lib_hi = np.array([np.nan, 0.92, np.nan, np.nan])
    perm3, prom3 = order_molecule_guarded(tot, frank, lib_hi, cut, cfg, sp_pf=sp_agree)
    assert int(perm3[0]) == 1 and prom3[1]


def test_arm3_reorders_only_within_promoted_band():
    """Arm 3 breaks close library ties using 0.501 score without ever demoting promoted below unpromoted."""
    tot = np.array([20.0, 5.0, 10.0, 1.0])
    frank = np.array([1, 1, 1, 1])
    lib = np.array([np.nan, 0.86, 0.84, np.nan])  # cand 1 (0.86, tot=5) vs cand 2 (0.84, tot=10)
    cut = np.full(4, 0.75)
    cfg = GuardConfig(name="a3_sc", arm="arm3", prom_blend_mode="score", prom_blend_alpha=0.01)
    # 0.86 + 0.05 = 0.91 vs 0.84 + 0.10 = 0.94 -> cand 2 wins Rank 1, cand 1 Rank 2, unpromoted cand 0 stays Rank 3!
    perm, prom = order_molecule_guarded(tot, frank, lib, cut, cfg)
    assert list(perm[:3]) == [2, 1, 0]
    assert prom[2] and prom[1] and not prom[0]


def test_arm4b_unified_finite_bonus_monotone_and_leading_prom_only():
    """Verify Arm 4B rejects negative weights, obeys exact bonus threshold, and only marks leading promoted rows."""
    tot = np.array([10.0, 6.5, 5.0, 4.0])
    frank = np.array([1, 1, 1, 1])
    cut = np.full(4, 0.75)

    # Negative bonus rejected
    bad_cfg = GuardConfig(name="bad", arm="arm4b", tau_lock=0.95, soft_bonus_base=-1.0, soft_bonus_slope=10.0)
    with pytest.raises(ValueError, match=">= 0"):
        order_molecule_guarded(tot, frank, np.array([np.nan, 0.80, np.nan, np.nan]), cut, bad_cfg)

    cfg = GuardConfig(name="a4b_dem", arm="arm4b", tau_lock=0.95, soft_bonus_base=2.0, soft_bonus_slope=25.0)
    # At lib=0.80 (cut=0.75): bonus = 2.0 + 25*0.05 = 3.25 -> eff[1] = 9.75 < tot[0]=10.0 -> cand 0 wins Rank 1!
    # Because cand 0 is unpromoted, leading promoted mask must be ALL False (unblocking Track 2 deep_reach!).
    perm_lo, prom_lo = order_molecule_guarded(tot, frank, np.array([np.nan, 0.80, np.nan, np.nan]), cut, cfg)
    assert list(perm_lo[:2]) == [0, 1]
    assert not prom_lo.any()

    # At lib=0.85 (cut=0.75): bonus = 2.0 + 25*0.10 = 4.50 -> eff[1] = 11.0 > tot[0]=10.0 -> cand 1 stays Rank 1!
    perm_hi, prom_hi = order_molecule_guarded(tot, frank, np.array([np.nan, 0.85, np.nan, np.nan]), cut, cfg)
    assert list(perm_hi[:2]) == [1, 0]
    assert prom_hi[1] and not prom_hi[0]

    # At lib=0.96 >= tau_lock=0.95: hard-promoted regardless of score gap!
    tot_huge = np.array([50.0, 0.0, -1.0, -2.0])
    perm_lk, prom_lk = order_molecule_guarded(tot_huge, frank, np.array([np.nan, 0.96, np.nan, np.nan]), cut, cfg)
    assert int(perm_lk[0]) == 1 and prom_lk[1]


def test_p3_null_control_determinism_and_catalog_nonempty():
    catalog = build_arm_catalog()
    names = [c.name for c in catalog]
    assert len(names) == len(set(names))
    assert "baseline_0501" in names
    assert "A4B_dem_b2.0_s25_t95" in names
    assert "A4A_bs01_hr2_dsc2.0_sp0_t90" in names

    # Shuffled-neural RNG is deterministic given identical seed
    tot = np.linspace(10.0, 1.0, 20)
    frank = np.ones(20, dtype=np.int64)
    lib = np.full(20, np.nan)
    lib[5] = 0.82
    cut = np.full(20, 0.75)
    cfg = GuardConfig(name="t", arm="arm4b", tau_lock=0.95, soft_bonus_base=2.0, soft_bonus_slope=25.0)
    p1, pr1 = order_molecule_guarded(tot, frank, lib, cut, cfg, rng_null=np.random.default_rng(42))
    p2, pr2 = order_molecule_guarded(tot, frank, lib, cut, cfg, rng_null=np.random.default_rng(42))
    assert np.array_equal(p1, p2) and np.array_equal(pr1, pr2)


def test_cluster_disjoint_folds_zero_leakage():
    import eval_boardsim_oof as EB

    clusters = [f"cl_{i % 50}" for i in range(500)]
    folds = EB._assign_cluster_folds(clusters, n_folds=5)
    assert len(folds) == len(clusters)
    # Every cluster maps to exactly one fold (zero train/val cluster leakage)
    seen: dict[str, int] = {}
    for c, f in zip(clusters, folds):
        if c in seen:
            assert seen[c] == int(f)
        else:
            seen[c] = int(f)
    assert len(set(folds.tolist())) == 5


def test_saved_records_parity_no_casmi_and_summary_valid():
    diag = json.loads((W22B_DIR / "diag_lib_promotions.json").read_text())
    d04 = json.loads((W22B_DIR / "eval_dev04_oof.json").read_text())
    bs = json.loads((W22B_DIR / "eval_boardsim_oof.json").read_text())
    summ = json.loads((W22B_DIR / "summary.json").read_text())

    # Zero CASMI reads across all records
    assert diag["casmi_files_read"] == 0
    assert d04["casmi_files_read"] == 0
    assert bs["casmi_files_read"] == 0

    # Exact <= 1e-12 baseline parity on both dev04_cube and boardsim_ac
    assert diag["boardsim_dev23"]["parity_err_vs_w18e_ref"] <= 1e-12
    assert d04["baseline_parity_max_abs_diff"] <= 1e-12
    assert bs["baseline_parity_max_abs_diff"] <= 1e-12

    # P3 null sanity on boardsim_ac and dev04_cube for recommended winner A4B_dem_b2.0_s25_t95
    p3_d04 = d04["top_candidates_audit"]["A4B_dem_b2.0_s25_t95"]["p3_null"]
    assert p3_d04["selectivity"] > 2.0
    assert p3_d04["shuf_r1_noref"] < -0.01
    assert p3_d04["shuf_r1_twins"] < -0.10

    p3_bs = bs["p3_null_controls"]["A4B_dem_b2.0_s25_t95"]
    assert p3_bs["selectivity_non_c1_over_c1"] > 10.0
    assert p3_bs["real_m7"] > p3_bs["rate_matched_rand_veto_5seed"]["m7_mean"] + 0.002
    assert p3_bs["shuffled_r1_5seed"]["m7_mean"] < -0.02

    # Zero forbidden CASMI or held-out path reads in W22B scripts
    for py_f in W22B_DIR.glob("*.py"):
        code_lines = [ln for ln in py_f.read_text(encoding="utf-8").splitlines() if not ln.lstrip().startswith("#")]
        joined = "\n".join(code_lines).lower()
        assert "casmi2022" not in joined
        assert "casmi2017" not in joined
        assert "final_slice_t1.txt" not in joined

    # summary.json schema validation
    errs = SR.validate_summary(summ, root=ROOT, check_paths=True)
    assert errs == [], f"summary.json validation failed: {errs}"


# ---------------------------------------------------------------------------
# Production Wiring Tests (`library_match.py`, `combiner.py`, `fusion.py`, `config.py`, `notebook.py`)
# ---------------------------------------------------------------------------

def test_production_guard_exact_parity_with_offline_lib_guard():
    """Production `library_match.order_with_promotion_guard` matches offline `lib_guard` A4B_dem_b2.0_s25_t95 bit-for-bit."""
    from pipeline.isomer_rank import library_match as LM

    rng = np.random.default_rng(20261213)
    off_cfg = GuardConfig(
        name="A4B_dem_b2.0_s25_t95", arm="arm4b", tau_lock=0.95,
        soft_bonus_base=2.0, soft_bonus_slope=25.0, soft_bonus_hedge_r2=False,
    )

    # Test 25 multi-molecule batches covering non-promoted, borderline override, borderline keep,
    # multi-candidate promoted tie-breaking, hard lock >= 0.95, light <= 350 Da cutoff 0.80, and e180 0.90
    for _ in range(25):
        n_mols = int(rng.integers(3, 12))
        m_lens = rng.integers(4, 25, size=n_mols)
        mol_parts, tot_parts, fr_parts, lib_parts, cut_parts = [], [], [], [], []
        exp_perm_parts, exp_prom_parts = [], []
        offset = 0
        for mi, mlen in enumerate(m_lens):
            ml = int(mlen)
            tot_m = rng.normal(0.0, 4.0, size=ml)
            fr_m = rng.integers(1, 5, size=ml)
            # Mix of no-lib, <cut, borderline [cut, 0.95), and hard-locked >= 0.95
            r_draw = rng.random(ml)
            lib_m = np.where(
                r_draw < 0.10, rng.uniform(0.95, 1.00, size=ml),
                np.where(r_draw < 0.30, rng.uniform(0.74, 0.949, size=ml),
                         np.where(r_draw < 0.50, rng.uniform(0.30, 0.74, size=ml), np.nan)),
            )
            base_c = 0.80 if (mi % 2 == 0) else 0.75
            cut_m = np.where(rng.random(ml) < 0.15, 0.90, base_c)
            p_off, pr_off = order_molecule_guarded(tot_m, fr_m, lib_m, cut_m, off_cfg)
            exp_perm_parts.append(p_off + offset)
            exp_prom_parts.append(pr_off)
            mol_parts.append(np.full(ml, mi, dtype=np.int64))
            tot_parts.append(tot_m)
            fr_parts.append(fr_m)
            lib_parts.append(lib_m)
            cut_parts.append(cut_m)
            offset += ml

        mol_all = np.concatenate(mol_parts)
        tot_all = np.concatenate(tot_parts)
        fr_all = np.concatenate(fr_parts)
        lib_all = np.concatenate(lib_parts)
        cut_all = np.concatenate(cut_parts)
        exp_perm = np.concatenate(exp_perm_parts)
        exp_prom = np.concatenate(exp_prom_parts)

        tele: dict = {}
        got_perm, got_prom = LM.order_with_promotion_guard(
            mol_all, tot_all, fr_all, lib_all, cut_all,
            library_promotion_guard="a4b_dem_b2_s25_t95", telemetry_out=tele,
        )
        assert np.array_equal(got_perm, exp_perm)
        assert np.array_equal(got_prom, exp_prom)
        assert tele["guard"] == "a4b_dem_b2_s25_t95"
        assert tele["hard_locked_molecules"] + tele["kept_promoted_molecules"] + tele["overridden_molecules"] == tele["raw_promoted_molecules"]


def test_production_guard_off_parity_and_edge_cases():
    """None/'none' is 100% bit-exact OFF parity; empty and no-library inputs work cleanly; deep_reach unblocked."""
    from pipeline.isomer_rank import library_match as LM
    from pipeline.isomer_rank import local_isomer_reranker as LIR

    rng = np.random.default_rng(99)
    n = 30
    mol = np.repeat(np.arange(3, dtype=np.int64), 10)
    tot = rng.normal(0.0, 3.0, size=n)
    fr = rng.integers(1, 4, size=n)
    lib = np.where(rng.random(n) < 0.3, rng.uniform(0.70, 0.99, size=n), np.nan)
    cut = np.full(n, 0.75)

    p_ref, pr_ref = rank_score.order(mol, tot, fr, lib, cut)
    for off_val in (None, "none"):
        p_off, pr_off = LM.order_with_promotion_guard(mol, tot, fr, lib, cut, library_promotion_guard=off_val)
        assert np.array_equal(p_off, p_ref)
        assert np.array_equal(pr_off, pr_ref)

    # Empty input and None library
    pe, pre = LM.order_with_promotion_guard(
        np.zeros(0, np.int64), np.zeros(0), np.zeros(0, np.int64), np.zeros(0), 0.75,
        library_promotion_guard="a4b_dem_b2_s25_t95",
    )
    assert len(pe) == 0 and len(pre) == 0

    pnl, prnl = LM.order_with_promotion_guard(
        mol, tot, fr, None, 0.75, library_promotion_guard="a4b_dem_b2_s25_t95",
    )
    p_ref_nl, pr_ref_nl = rank_score.order(mol, tot, fr, None, 0.75)
    assert np.array_equal(pnl, p_ref_nl) and np.array_equal(prnl, pr_ref_nl)

    # Verify deep_reach specialist unblocking when a borderline false promotion is overridden
    mol1 = np.zeros(4, dtype=np.int64)
    tot1 = np.array([12.0, 8.0, 7.0, 6.0])  # cand 0 strong neural R1; cand 1 false promo lib=0.80 (bonus 3.25 -> 11.25 < 12.0)
    lib1 = np.array([np.nan, 0.80, np.nan, np.nan])
    fr1 = np.ones(4, dtype=np.int64)
    perm_g, prom_g = LM.order_with_promotion_guard(
        mol1, tot1, fr1, lib1, 0.75, library_promotion_guard="a4b_dem_b2_s25_t95",
    )
    assert list(perm_g[:2]) == [0, 1] and not prom_g.any()

    # Feed into LIR.admit_specialist_candidates: because prom_g is all False, a high-prob novel can enter slot 2!
    pol = LIR.SpecialistAdmissionPolicy(
        kmax=2, protect_top_m=2, min_place=4, protect_library_hits=True,
        prob_threshold_slot1=0.12, prob_threshold_slot2=0.12,
        sp_slot_margin=1.0, tier2_prob=0.90, tier2_margin=1.5, tier3_prob=0.70,
    )
    known_rows = [
        {"molecule_id": "M1", "key": f"K{r}", "rank": i + 1, "score": float(tot1[r]), "sp_plus_f": float(tot1[r]),
         "prior": 0.0, "formula_key": 1, "formula_rank": 1, "promoted": bool(prom_g[r]), "is_generated": False, "source": "index"}
        for i, r in enumerate(perm_g)
    ]
    novels = [{"key": "NOVEL1", "smiles": "CCO", "sp_plus_f": 10.5, "formula": 0.0, "formula_rank": 1, "parent_modcos": 0.85, "source": "vnp_1step"}]
    merged_g = LIR.admit_specialist_candidates(known_rows, novels, np.array([0.95]), pol, top_k=5)
    assert merged_g[1]["key"] == "NOVEL1"  # unblocked at place 2!

    # Compare against legacy hard promotion: cand 1 at Rank 1 with promoted=True (still allows place 2 if only 1 prom,
    # or blocks place 2 when 2 false promos sit at ranks 1-2!)
    lib2 = np.array([np.nan, 0.80, 0.78, np.nan])
    perm_l2, prom_l2 = rank_score.order(mol1, tot1, fr1, lib2, 0.75)
    known_l2 = [
        {"molecule_id": "M1", "key": f"K{r}", "rank": i + 1, "score": float(tot1[r]), "sp_plus_f": float(tot1[r]),
         "prior": 0.0, "formula_key": 1, "formula_rank": 1, "promoted": bool(prom_l2[r]), "is_generated": False, "source": "index"}
        for i, r in enumerate(perm_l2)
    ]
    merged_l2 = LIR.admit_specialist_candidates(known_l2, novels, np.array([0.95]), pol, top_k=5)
    assert merged_l2[1]["key"] != "NOVEL1"  # blocked under legacy hard promo!
    perm_g2, prom_g2 = LM.order_with_promotion_guard(mol1, tot1, fr1, lib2, 0.75, library_promotion_guard="a4b_dem_b2_s25_t95")
    assert not prom_g2.any() and int(perm_g2[0]) == 0  # both overridden, unblocked!


def test_production_config_validation_profiles_and_no_fast_chem(monkeypatch):
    """Verify config.py < 1000 lines, validation rules, notebook parity, profile round-trip, and FAST_CHEM off."""
    from pipeline import config as CFG
    from pipeline.deploy import notebook as NB
    from pipeline.isomer_rank import library_match as LM

    # 1. Line budget and default OFF parity
    cfg_lines = (ROOT / "pipeline" / "config.py").read_text(encoding="utf-8").splitlines()
    assert len(cfg_lines) < 1000, f"pipeline/config.py has {len(cfg_lines)} lines (must be < 1000)"
    assert hasattr(NB, "LIBRARY_PROMOTION_GUARD") and NB.LIBRARY_PROMOTION_GUARD is None
    default_cfg = CFG.PipelineConfig().validate()
    assert default_cfg.library_promotion_guard is None

    # 2. Validation rejects invalid values, non-fragment_max library_mode, and listnet_model conflict
    with pytest.raises(ValueError, match="library_promotion_guard"):
        CFG.PipelineConfig.from_dict({"library_mode": "fragment_max", "library_promotion_guard": "bogus"})
    with pytest.raises(ValueError, match="fragment_max"):
        CFG.PipelineConfig.from_dict({"library_mode": "legacy", "library_promotion_guard": "a4b_dem_b2_s25_t95"})
    with pytest.raises(ValueError, match="fragment_max"):
        CFG.PipelineConfig.from_dict({"library_mode": "continuous", "library_promotion_guard": "a4b_dem_b2_s25_t95"})
    with pytest.raises(ValueError, match="listnet-model"):
        CFG.PipelineConfig.from_dict(
            {"library_mode": "fragment_max", "listnet_model": "listnet_v1.json", "library_promotion_guard": "a4b_dem_b2_s25_t95"},
            kaggle_mode=True, resolve_paths=False,
        )
    with pytest.raises(ValueError, match="library_promotion_guard"):
        LM.validate_library_promotion_guard(True, library_mode="fragment_max")

    # 2b. judge_lib_guard_hook matches production order_with_promotion_guard bit-for-bit
    from pipeline.isomer_rank import score as rank_score
    from pipeline.results.w22b_lib_promotion_guard import judge_lib_guard_hook as JH

    rng_h = np.random.default_rng(123)
    mol_h = np.repeat(np.arange(20, dtype=np.int64), 10)
    tot_h = rng_h.normal(10.0, 5.0, size=200)
    fr_h = rng_h.integers(1, 4, size=200)
    lib_h = np.where(rng_h.random(200) < 0.25, rng_h.uniform(0.65, 1.0, size=200), np.nan)
    cut_h = rng_h.choice([0.75, 0.80, 0.90], size=200)
    perm_prod, _ = LM.order_with_promotion_guard(mol_h, tot_h, fr_h, lib_h, cut_h, library_promotion_guard="a4b_dem_b2_s25_t95")
    eff_s, hard_l, cut_out = JH.apply_promotion_guard_to_hook_outputs(tot_h, lib_h, cut_h, mode="noref")
    perm_hook, _ = rank_score.order(mol_h, np.nan_to_num(eff_s, nan=-1e9), fr_h, hard_l, cut_out)
    assert np.array_equal(perm_prod, perm_hook)
    eff_nl, lib_nl, cut_nl = JH.apply_promotion_guard_to_hook_outputs(tot_h, None, cut_h, mode="nolib")
    assert np.array_equal(eff_nl, tot_h) and lib_nl is None

    # 3. All 3 shipped Wave 22B profiles validate cleanly (local & kaggle_mode via to_stack_options)
    for pname in ("w22b_0501_libguard", "w22b_0506_libguard_mvnp_v2", "w22b_0506_libguard_mvnp_v2_calr1"):
        p_cfg = CFG.PipelineConfig.from_profile(pname, kaggle_mode=False)
        assert p_cfg.library_promotion_guard == "a4b_dem_b2_s25_t95"
        assert p_cfg.library_mode == "fragment_max"
        p_kag = CFG.PipelineConfig.from_profile(pname, kaggle_mode=True)
        k_opts = p_kag.to_stack_options()
        assert k_opts["library_promotion_guard"] == "a4b_dem_b2_s25_t95"
        validated = CFG.validate_stack_options(k_opts)
        assert validated["library_promotion_guard"] == "a4b_dem_b2_s25_t95"

    # 4. library_record_block emits zero extra keys when OFF and full guard stats when ON
    rec_off = LM.library_record_block(
        reference="ref.npz", library_mode="fragment_max", library_metric="entropy",
        library_cross_adduct=True, library_min_matched=4, library_cutoff=0.75,
        library_light_cutoff=0.80, library_polarity_blend=0.75, library_min_linear_cosine=0.50,
        library_tie_band=0.0, library_promotion_guard=None, library_promotion_guard_info=None,
        lib_weight=25.0, lib_floor=0.40, multi_adduct_bonus=0.0, listnet_info=None, ln_meta=None,
    )
    assert "library_promotion_guard" not in rec_off
    assert "library_promotion_guard_stats" not in rec_off
    rec_on = LM.library_record_block(
        reference="ref.npz", library_mode="fragment_max", library_metric="entropy",
        library_cross_adduct=True, library_min_matched=4, library_cutoff=0.75,
        library_light_cutoff=0.80, library_polarity_blend=0.75, library_min_linear_cosine=0.50,
        library_tie_band=0.0, library_promotion_guard="a4b_dem_b2_s25_t95",
        library_promotion_guard_info={"overridden_molecules": 1, "kept_promoted_molecules": 2},
        lib_weight=25.0, lib_floor=0.40, multi_adduct_bonus=0.0, listnet_info=None, ln_meta=None,
    )
    assert rec_on["library_promotion_guard"] == "a4b_dem_b2_s25_t95"
    assert rec_on["library_promotion_guard_stats"]["overridden_molecules"] == 1

    # 5. Clean interaction with mass_vnp KEEP1 (rescued neural Rank 1 preserved; lib_gate respected)
    from pipeline.isomer_rank import mass_vnp as MVNP

    mol_m = np.zeros(4, dtype=np.int64)
    tot_m = np.array([10.5, 6.0, 5.0, 4.0])
    fr_m = np.ones(4, dtype=np.int64)
    lib_m = np.array([np.nan, 0.77, np.nan, np.nan])  # cut=0.75 -> overridden AND lib_max=0.77 < 0.80
    perm_m, prom_m = LM.order_with_promotion_guard(mol_m, tot_m, fr_m, lib_m, 0.75, library_promotion_guard="a4b_dem_b2_s25_t95")
    assert int(perm_m[0]) == 0 and not prom_m.any()
    db_keys = [f"KEY{int(r):011d}" for r in perm_m]
    db_scores = [float(tot_m[r]) for r in perm_m]
    virt = [{"comp_key": "VIRT0000000001", "score_p2": 0.99, "s_neural_virt": 12.0}]
    slots_77, info_77 = MVNP.place_mass_vnp_keep1(db_keys, db_scores, virt, lib_max=0.77, lib_gate=0.80, tau2=3.0)
    assert slots_77[0] == ("db", 0)  # rescued neural Rank 1 untouched!
    assert info_77["lib_gated"] is False and info_77["n_inserted"] == 1
    slots_85, info_85 = MVNP.place_mass_vnp_keep1(db_keys, db_scores, virt, lib_max=0.85, lib_gate=0.80, tau2=3.0)
    assert slots_85[0] == ("db", 0) and info_85["lib_gated"] is True and info_85["n_inserted"] == 0

    # 6. Identical behavior under MASS_SPEC_DISABLE_FAST_CHEM=1
    monkeypatch.setenv("MASS_SPEC_DISABLE_FAST_CHEM", "1")
    mol = np.zeros(4, dtype=np.int64)
    tot = np.array([10.0, 6.5, 5.0, 4.0])
    fr = np.ones(4, dtype=np.int64)
    lib = np.array([np.nan, 0.80, np.nan, np.nan])
    perm, prom = LM.order_with_promotion_guard(mol, tot, fr, lib, 0.75, library_promotion_guard="a4b_dem_b2_s25_t95")
    assert list(perm[:2]) == [0, 1] and not prom.any()


def test_stage_run_end_to_end_off_parity_and_guard_activation(tmp_path: Path):
    """End-to-end stage.run (weights='formula-only', untouched stage.py -> fusion.py -> library_match.py):
      - OFF parity: library_promotion_guard=None == 'none' bit-for-bit, zero extra record keys.
      - ON ('a4b_dem_b2_s25_t95'): overrides borderline false promo (M_override), preserves borderline
        aligned promo (M_kept), and hard-locks >=0.95 match (M_hard) even against a huge score gap.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq
    from pipeline.formula_to_isomer.structures import competition_key
    from pipeline.isomer_rank import reference as REF
    from pipeline.isomer_rank import score as SCORE
    from pipeline.isomer_rank import stage as STAGE

    # Keys for 2 candidates per molecule
    key_a = competition_key("CCO")
    key_b = competition_key("COC")
    key_c = competition_key("CC(=O)O")
    key_d = competition_key("COC=O")
    assert len({key_a, key_b, key_c, key_d}) == 4

    # Reference spectra at precursor_mz=400.0 (> 350 Da -> heavy cutoff 0.75)
    # key_b matches query with 4 shared peaks + 1 unmatched peak -> entropy sim ~0.82 (borderline in [0.75, 0.95))
    # key_d matches query identically -> entropy sim 1.00 (>= 0.95 -> hard-locked)
    ref_rows = [
        {
            "molecule_key": key_b, "normalized_smiles": "COC", "adduct": "[M+H]+",
            "observation_key": "obs_borderline_00001", "precursor_mz": 400.0,
            "ms2_mzs": [100.0, 150.0, 200.0, 250.0, 300.0],
            "ms2_normalized_intensities": [1.0, 0.9, 0.8, 0.7, 0.55],
        },
        {
            "molecule_key": key_d, "normalized_smiles": "COC=O", "adduct": "[M+H]+",
            "observation_key": "obs_hardlock_0000002", "precursor_mz": 400.0,
            "ms2_mzs": [110.0, 160.0, 210.0, 260.0],
            "ms2_normalized_intensities": [1.0, 0.8, 0.6, 0.4],
        },
    ]
    ref_pq = tmp_path / "ref.parquet"
    pq.write_table(pa.Table.from_pylist(ref_rows), ref_pq)
    ref_dir = tmp_path / "ref"
    REF.build(ref_pq, ref_dir, key_check=0, processes=1, log=lambda *a: None)

    spec_path = tmp_path / "spectra.parquet"
    pq.write_table(pa.table({
        "molecule_id": pa.array(["M_hard", "M_kept", "M_override"], pa.string()),
        "adduct": pa.array(["[M+H]+", "[M+H]+", "[M+H]+"], pa.string()),
        "precursor_mz": pa.array([400.0, 400.0, 400.0], pa.float64()),
        "ms2_mzs": pa.array([
            [110.0, 160.0, 210.0, 260.0],
            [100.0, 150.0, 200.0, 250.0, 320.0],
            [100.0, 150.0, 200.0, 250.0, 320.0],
        ], pa.list_(pa.float64())),
        "ms2_normalized_intensities": pa.array([
            [1.0, 0.8, 0.6, 0.4],
            [1.0, 0.9, 0.8, 0.7, 0.55],
            [1.0, 0.9, 0.8, 0.7, 0.55],
        ], pa.list_(pa.float64())),
    }), spec_path)

    cand_dir = tmp_path / "candidates"
    cand_dir.mkdir()
    pq.write_table(pa.table({
        "molecule_id": pa.array(["M_hard", "M_kept", "M_override"], pa.string()),
        "status": pa.array(["ok", "ok", "ok"], pa.string()),
    }), cand_dir / "molecules.parquet")
    # formula_llr diffs (weighted by formula-only a ~ 0.69):
    # - M_hard:     C has +40 llr over D -> huge gap (~27), yet D (lib=1.0) MUST stay hard-locked at Rank 1!
    # - M_kept:     A has +1 llr over B  -> tiny gap (~0.7 < bonus ~3.8), B MUST stay promoted at Rank 1!
    # - M_override: A has +20 llr over B -> large gap (~13.8 > bonus ~3.8), B MUST be overridden -> A Rank 1, promoted=False!
    pq.write_table(pa.table({
        "molecule_id": pa.array(["M_hard", "M_hard", "M_kept", "M_kept", "M_override", "M_override"], pa.string()),
        "formula_key": pa.array([1, 2, 1, 2, 1, 2], pa.int64()),
        "formula_rank": pa.array([1, 2, 1, 2, 1, 2], pa.int32()),
        "formula_llr": pa.array([40.0, 0.0, 1.0, 0.0, 20.0, 0.0], pa.float64()),
        "key": pa.array([key_c, key_d, key_a, key_b, key_a, key_b], pa.string()),
        "smiles": pa.array(["CC(=O)O", "COC=O", "CCO", "COC", "CCO", "COC"], pa.string()),
        "pmid_count": pa.array([0, 0, 0, 0, 0, 0], pa.int64()),
        "patent_count": pa.array([0, 0, 0, 0, 0, 0], pa.int64()),
        "n_taxa": pa.array([0, 0, 0, 0, 0, 0], pa.int64()),
        **{flag: pa.array([flag == "in_coconut"] * 6, pa.bool_()) for flag in SCORE.ANNOTATION_FLAGS},
    }), cand_dir / "candidates.parquet")
    (cand_dir / "record.json").write_text(json.dumps({
        "contract": "candidates/v1", "config": {"top": 100}, "input": {"spectra": str(spec_path)},
    }))

    common = dict(
        reference=ref_dir, weights="formula-only",
        library_mode="fragment_max", library_metric="entropy",
        library_cutoff=0.75, library_min_matched=4, log=lambda *a: None,
    )
    rec_null = STAGE.run(cand_dir, spec_path, tmp_path / "out_null", library_promotion_guard=None, **common)
    rec_none = STAGE.run(cand_dir, spec_path, tmp_path / "out_none", library_promotion_guard="none", **common)
    rec_on = STAGE.run(cand_dir, spec_path, tmp_path / "out_on", library_promotion_guard="a4b_dem_b2_s25_t95", **common)

    df_null = pq.read_table(tmp_path / "out_null" / "ranked.parquet").to_pandas()
    df_none = pq.read_table(tmp_path / "out_none" / "ranked.parquet").to_pandas()
    df_on = pq.read_table(tmp_path / "out_on" / "ranked.parquet").to_pandas()

    # Bit-exact OFF parity (None == 'none') and zero extra record keys
    assert df_null.equals(df_none)
    assert rec_null["config"]["library"] == rec_none["config"]["library"]
    assert "library_promotion_guard" not in rec_null["config"]["library"]
    assert "library_promotion_guard_stats" not in rec_null["config"]["library"]

    # Legacy OFF promotes all 3 library hits at Rank 1
    for mid, exp_key in (("M_hard", key_d), ("M_kept", key_b), ("M_override", key_b)):
        r1 = df_null[(df_null["molecule_id"] == mid) & (df_null["rank"] == 1)].iloc[0]
        assert r1["key"] == exp_key and bool(r1["promoted"])

    # Guard ON: M_hard stays hard-locked, M_kept stays promoted, M_override overridden to key_a with promoted=False
    r1_hard = df_on[(df_on["molecule_id"] == "M_hard") & (df_on["rank"] == 1)].iloc[0]
    r1_kept = df_on[(df_on["molecule_id"] == "M_kept") & (df_on["rank"] == 1)].iloc[0]
    sub_ovr = df_on[df_on["molecule_id"] == "M_override"].sort_values("rank")
    assert r1_hard["key"] == key_d and bool(r1_hard["promoted"])
    assert r1_kept["key"] == key_b and bool(r1_kept["promoted"])
    assert sub_ovr.iloc[0]["key"] == key_a and not bool(sub_ovr["promoted"].any())

    stats = rec_on["config"]["library"]["library_promotion_guard_stats"]
    assert rec_on["config"]["library"]["library_promotion_guard"] == "a4b_dem_b2_s25_t95"
    assert stats["raw_promoted_molecules"] == 3
    assert stats["hard_locked_molecules"] == 1
    assert stats["kept_promoted_molecules"] == 1
    assert stats["overridden_molecules"] == 1
    assert stats["reordered_rank1_molecules"] == 1

