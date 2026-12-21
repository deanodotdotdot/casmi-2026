"""Fast unit tests for Wave 19A (`w19a-mass-vnp`):
  - Exact-mass inverse-delta math & neutral monoisotopic mass from `formula_key` (incl. permanent cations)
  - Zero-leakage assertions (`STRATUM_TO_VIRT_COND`, `assert_no_casmi`, `T >= 0.72` Class 3B filter, `final_slice_t1`)
  - Parent-spectrum shifted ModCos (`_cons_shifted_modcos_one`)
  - Virtual placement invariants (`KEEP1` Rank-1 lock, deduplication in `top25` & `shortlist` modes,
    `<= 25` SMILES cap, `lib_gate >= 0.80` shield, sparse `P_k1_r3` / `P_k1_r2` / `P_r1_cal` gates)
  - Exact DB-anchored `comb_v2_fiora` identity (`< 1e-9` error on DB shortlist candidates)
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.fiora_timstof.prod_scorer import blend_fiora_into_glacier_slot
from pipeline.formula import rules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.isomer_rank import scorers as rank_scorers
from pipeline.isomer_rank import spectral_combiner_v2 as scv2
from pipeline.results.w19a_mass_vnp import phase2_colab_score_top50 as P2
from pipeline.results.w19a_mass_vnp import placement_utils as PU
from pipeline.results.w19a_mass_vnp import step3_enumerate_and_score as S3


# ---------------------------------------------------------------------------
# 1. Exact-mass inverse-delta math & neutral mass from formula_key
# ---------------------------------------------------------------------------

def test_exact_mass_inverse_delta_and_neutral_mass():
    from rdkit import Chem
    from pipeline import fast_chem

    # Verify neutral mass from formula_key handles permanent quaternary ammonium cations cleanly
    # (C4H12N+ neutral formula C4H12N exact monoisotopic mass without +1.007 Da ion offset)
    quat_smi = "C[N+](C)(C)C"
    mol_q = VNG._prepare_parent_mol(quat_smi)
    assert mol_q is not None
    cnt_q = VNG._mol_neutral_counts(mol_q)
    assert cnt_q is not None
    fk_q = int(rules.pack_keys(cnt_q.reshape(1, -1))[0])
    m_fk = float(rules.mass_of(rules.unpack_keys(np.array([fk_q], dtype=np.uint64)))[0])
    # Neutral C4H11N (after H-neutralization of [N+](C)4 -> 11 or 12 H) matches rules.mass_of(cnt_q) identically
    assert abs(m_fk - float(rules.mass_of(cnt_q.reshape(1, -1))[0])) < 1e-12
    assert m_fk > 70.0

    # Verify inverse-delta 1-step exact-mass retrieval: parent (phenol) + o_methylation (+CH2) -> anisole
    parent_smi = "Oc1ccccc1"
    prod_smi = "COc1ccccc1"
    cnt_p = VNG._mol_neutral_counts(VNG._prepare_parent_mol(parent_smi))
    cnt_prod = VNG._mol_neutral_counts(VNG._prepare_parent_mol(prod_smi))
    m_parent = float(rules.mass_of(cnt_p.reshape(1, -1))[0])
    m_prod = float(rules.mass_of(cnt_prod.reshape(1, -1))[0])

    ometh_rxns = [r for r in VNG.CURATED_REACTIONS if r.name == "o_methylation"]
    assert len(ometh_rxns) == 1
    rxn = ometh_rxns[0]
    dm = float(rules.mass_of(np.asarray(rxn.delta, dtype=np.float64).reshape(1, -1))[0])
    assert abs(dm - 14.01565006) < 1e-4

    # Blind inverse-delta parent mass window: [M_q - dm - 5ppm, M_q - dm + 5ppm]
    tol_da = 5.0 * 1e-6 * m_prod
    lo = m_prod - dm - tol_da
    hi = m_prod - dm + tol_da
    assert lo <= m_parent <= hi, f"Parent mass {m_parent} outside inverse-delta window [{lo}, {hi}]"

    # Applying the reaction regenerates anisole's exact competition_key
    prods = VNG.apply_reaction_to_mol(Chem.MolFromSmiles(parent_smi), rxn, cnt_prod, max_products=8)
    prod_keys = set(fast_chem.batch_competition_keys(list(prods)))
    expected_key = fast_chem.batch_competition_keys([prod_smi])[0]
    assert expected_key in prod_keys


# ---------------------------------------------------------------------------
# 2. Zero-leakage assertions
# ---------------------------------------------------------------------------

def test_zero_leakage_guards():
    # Exact zero-leakage stratum -> virtual condition mapping
    assert PU.STRATUM_TO_VIRT_COND == {
        "Class1_twins": "base",
        "Class2A_coconut": "3a",
        "Class2B_unannot": "3a",
        "Class3A_1hop": "3a",
        "Class3B_cluster": "3b",
    }
    # No Class 2 or Class 3 stratum may ever use `base`
    for st in ("Class2A_coconut", "Class2B_unannot", "Class3A_1hop", "Class3B_cluster"):
        assert PU.STRATUM_TO_VIRT_COND[st] != "base"
    assert PU.STRATUM_TO_VIRT_COND["Class3B_cluster"] == "3b"

    # CASMI lock refuses any CASMI dataset
    with pytest.raises((PermissionError, ValueError, AssertionError)):
        BAD.assert_no_casmi(["enveda_natural_products", "casmi_2022_transfer"])

    # final_slice_t1.txt loads non-empty held-out ban set
    t1_keys = BAD.load_final_slice_t1_keys()
    assert len(t1_keys) > 0

    # Morgan-2048 r2 Tanimoto >= 0.72 Class 3B exclusion filter
    q_smi = "COc1cc(C=O)ccc1O"  # vanillin
    near_smi = "COc1cc(C=O)ccc1O"  # self (T=1.0)
    far_smi = "CCCCCCCCCCCC(=O)O"  # lauric acid (distinct scaffold, T << 0.72)
    q_fp = P2._packed_morgan_r2_2048(q_smi)
    fps = np.stack([P2._packed_morgan_r2_2048(near_smi), P2._packed_morgan_r2_2048(far_smi)], axis=0)
    pops = np.bitwise_count(fps).sum(axis=1, dtype=np.int64)
    hit_rows = P2._find_tanimoto_ge_rows(q_fp, fps, pops, thresh=0.72)
    assert hit_rows.tolist() == [0]


# ---------------------------------------------------------------------------
# 3. Parent-spectrum shifted ModCos (`ps_modcos`)
# ---------------------------------------------------------------------------

def test_ps_modcos_direct_and_shifted():
    base_mz = np.array([101.05, 135.08, 163.11, 205.12, 247.15, 289.18], dtype=np.float64)
    raw_it = np.array([0.5, 1.0, 0.8, 0.6, 0.4, 0.3], dtype=np.float64)
    unit_it = raw_it / np.linalg.norm(raw_it)

    # Identical spectra (shift = 0) -> exact 1.0
    s_same = S3._cons_shifted_modcos_one(base_mz, unit_it, base_mz, unit_it, 0.0, 0.02, 4)
    assert abs(s_same - 1.0) < 1e-9

    # Purely shifted spectrum (+14.01565 Da methylation shift, 6 matched peaks) -> exact 1.0
    dm = 14.01565
    shifted_mz = base_mz + dm
    s_shift = S3._cons_shifted_modcos_one(shifted_mz, unit_it, base_mz, unit_it, dm, 0.02, 4)
    assert abs(s_shift - 1.0) < 1e-9

    # Mixed 3 direct peaks + 3 shifted peaks -> exact 1.0
    mixed_mz = np.sort(np.concatenate([base_mz[:3], base_mz[3:] + dm]))
    s_mix = S3._cons_shifted_modcos_one(mixed_mz, unit_it, base_mz, unit_it, dm, 0.02, 4)
    assert abs(s_mix - 1.0) < 1e-9

    # Below min_matched = 4 -> strictly 0.0
    short_mz = base_mz[:3]
    short_it = unit_it[:3] / np.linalg.norm(unit_it[:3])
    s_short = S3._cons_shifted_modcos_one(short_mz, short_it, short_mz, short_it, 0.0, 0.02, 4)
    assert s_short == 0.0

    # Empty spectrum -> strictly 0.0
    empty = np.zeros(0, dtype=np.float64)
    assert S3._cons_shifted_modcos_one(empty, empty, base_mz, unit_it, 0.0, 0.02, 4) == 0.0


# ---------------------------------------------------------------------------
# 4. Placement invariants (KEEP1 lock, dedup, <= 25 cap, lib_gate, margin gates)
# ---------------------------------------------------------------------------

def test_placement_invariants_keep1_dedup_libgate_and_margin_gates():
    db_top25 = [f"DB{i:02d}" for i in range(1, 26)]
    db_shortlist = set(db_top25) | {"SL_ONLY_1", "SL_ONLY_2"}
    virts = [
        {"comp_key": "DB01", "score_oof5": 99.0, "s_neural_virt": 12.0, "ps_modcos": 0.9},        # dup of DB top1
        {"comp_key": "SL_ONLY_1", "score_oof5": 95.0, "s_neural_virt": 11.5, "ps_modcos": 0.85},  # in DB shortlist
        {"comp_key": "VIRT_A", "score_oof5": 10.0, "s_neural_virt": 8.0, "ps_modcos": 0.65},
        {"comp_key": "VIRT_A", "score_oof5": 9.5, "s_neural_virt": 7.9, "ps_modcos": 0.60},       # dup virtual
        {"comp_key": "VIRT_B", "score_oof5": 8.5, "s_neural_virt": 6.0, "ps_modcos": 0.40},
        {"comp_key": "VIRT_C", "score_oof5": 7.0, "s_neural_virt": 4.0, "ps_modcos": 0.10},
    ]

    # (a) lib_gate >= 0.80 leaves DB list strictly untouched
    out_lib, info_lib = PU.place_virtual_candidates(
        db_top25, virts, lock_k=0, max_insert=6, lib_max=0.82, lib_gate=0.80, dedup_mode="top25"
    )
    assert out_lib == db_top25
    assert info_lib["n_inserted"] == 0 and info_lib["lib_gated"] is True

    # (b) dedup_mode="top25" vs "shortlist": KEEP1 Rank-1 lock + <= 25 + 0 duplicates
    out_t25, info_t25 = PU.place_virtual_candidates(
        db_top25, virts, lock_k=2, max_insert=6, lib_max=0.20, dedup_mode="top25", db_shortlist_keys=db_shortlist
    )
    assert len(out_t25) == 25 and len(set(out_t25)) == 25
    assert out_t25[:2] == ["DB01", "DB02"]
    assert "SL_ONLY_1" in out_t25[2:8]
    assert out_t25.count("VIRT_A") == 1

    out_sl, info_sl = PU.place_virtual_candidates(
        db_top25, virts, lock_k=2, max_insert=6, lib_max=0.20, dedup_mode="shortlist", db_shortlist_keys=db_shortlist
    )
    assert len(out_sl) == 25 and len(set(out_sl)) == 25
    assert out_sl[:2] == ["DB01", "DB02"]
    assert "SL_ONLY_1" not in out_sl
    assert out_sl[2:5] == ["VIRT_A", "VIRT_B", "VIRT_C"]

    # (c) P_k1_r3 sparse gated: lock Ranks 1-2, insert ONLY virtuals with s_neural_virt - db_top3 >= 1.5
    out_r3, info_r3 = PU.place_virtual_candidates(
        db_top25, virts, lock_k=2, max_insert=2, lib_max=0.10, dedup_mode="shortlist",
        db_shortlist_keys=db_shortlist, db_top3_neural=5.0, neural_key="s_neural_virt",
        rank3_margin=1.5, require_margin_for_insert=True,
    )
    assert out_r3[:2] == ["DB01", "DB02"]
    assert out_r3[2] == "VIRT_A"  # 8.0 - 5.0 = 3.0 >= 1.5
    assert "VIRT_B" not in out_r3[:5]  # 6.0 - 5.0 = 1.0 < 1.5 -> blocked!
    assert info_r3["n_inserted"] == 1

    # (d) P_k1_r2 sparse gated: Rank 1 strictly locked (H_top1 == 0), Rank 2 gated on margin >= 1.0
    out_r2_pass, info_r2_pass = PU.place_virtual_candidates(
        db_top25, virts, lock_k=1, max_insert=1, lib_max=0.10, dedup_mode="shortlist",
        db_shortlist_keys=db_shortlist, db_top2_neural=6.5, neural_key="s_neural_virt",
        rank2_margin=1.0, require_margin_for_insert=True,
    )
    assert out_r2_pass[0] == "DB01"  # Rank 1 strictly locked!
    assert out_r2_pass[1] == "VIRT_A"  # 8.0 - 6.5 = 1.5 >= 1.0 -> Rank 2 override!
    assert info_r2_pass["rank2_override"] is True and info_r2_pass["n_inserted"] == 1

    out_r2_fail, info_r2_fail = PU.place_virtual_candidates(
        db_top25, virts, lock_k=1, max_insert=1, lib_max=0.10, dedup_mode="shortlist",
        db_shortlist_keys=db_shortlist, db_top2_neural=7.5, neural_key="s_neural_virt",
        rank2_margin=1.0, require_margin_for_insert=True,
    )
    assert out_r2_fail == db_top25  # 8.0 - 7.5 = 0.5 < 1.0 -> 0 insertions!
    assert info_r2_fail["n_inserted"] == 0

    # (e) P_r1_cal: Rank 1 override requires BOTH margin >= tau1 AND ps_modcos >= ps_min
    out_r1_pass, info_r1_pass = PU.place_virtual_candidates(
        db_top25, virts, lock_k=0, max_insert=1, lib_max=0.10, dedup_mode="shortlist",
        db_shortlist_keys=db_shortlist, db_top1_neural=6.0, db_top2_neural=5.5,
        neural_key="s_neural_virt", rank1_margin=1.5, rank1_ps_min=0.50,
        rank2_margin=1.0, require_margin_for_insert=True,
    )
    assert out_r1_pass[0] == "VIRT_A"  # margin 2.0 >= 1.5 AND ps 0.65 >= 0.50
    assert info_r1_pass["rank1_override"] is True

    out_r1_ps_block, info_r1_ps_block = PU.place_virtual_candidates(
        db_top25, virts, lock_k=0, max_insert=1, lib_max=0.10, dedup_mode="shortlist",
        db_shortlist_keys=db_shortlist, db_top1_neural=6.0, db_top2_neural=5.5,
        neural_key="s_neural_virt", rank1_margin=1.5, rank1_ps_min=0.80,
        rank2_margin=1.0, require_margin_for_insert=True,
    )
    assert out_r1_ps_block[0] == "DB01"  # ps_modcos 0.65 < 0.80 -> Rank 1 blocked, falls back to Rank 2!
    assert out_r1_ps_block[1] == "VIRT_A"
    assert info_r1_ps_block["rank1_override"] is False and info_r1_ps_block["rank2_override"] is True


# ---------------------------------------------------------------------------
# 5. Exact DB-aligned `comb_v2_fiora` identity (`< 1e-9` error on DB shortlist)
# ---------------------------------------------------------------------------

def test_db_aligned_comb_v2_exact_identity():
    rng = np.random.default_rng(42)
    n = 12
    mol_arr = np.zeros(n, dtype=np.int64)
    short = np.arange(n, dtype=np.int64)

    rk_parts = [rng.normal(0.35 + 0.02 * k, 0.07, n) for k in range(4)]
    g2 = rng.uniform(0.1, 0.8, n)
    fiora = rng.uniform(0.1, 0.8, n)
    f1 = rng.normal(0.25, 0.05, n)
    f2 = rng.normal(0.28, 0.04, n)
    ic = np.full(n, np.nan)

    cv2_cfg, _ = scv2.load_config(ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json")
    rk_v = rank_scorers.combine_checkpoint_cosines(rk_parts, mol_arr, mode="zscore_mean")
    g2_fiora, _ = blend_fiora_into_glacier_slot(g2, fiora, mol_arr, short, 1, 0.14, fill_na_k=True)
    base_anchor = 20.0 * rk_v + 15.0 * g2_fiora
    sp_cv2, _ = scv2.apply_combiner(
        cv2_cfg, mol_arr, short, 1,
        {"ranker": rk_v, "glacier": g2_fiora, "flare_v1": f1, "flare_v2": f2, "iceberg": ic},
        base_anchor, ["pos_mh"],
    )

    # Build anchor dict identically to `build_db_neural_anchors`
    stacked_rk = np.stack(rk_parts, axis=0)
    arith = np.mean(stacked_rk, axis=0)
    k_means = [float(np.mean(stacked_rk[k])) for k in range(4)]
    k_stds = [float(np.std(stacked_rk[k])) for k in range(4)]
    z_avg = sum((stacked_rk[k] - k_means[k]) / k_stds[k] for k in range(4)) / 4.0

    g_mu, g_sd = float(np.mean(g2)), float(np.std(g2))
    f_mu, f_sd = float(np.mean(fiora)), float(np.std(fiora))
    comb = 0.86 * ((g2 - g_mu) / g_sd) + 0.14 * ((fiora - f_mu) / f_sd)

    rw = cv2_cfg["regime_weights"]["pos_mh"]
    eff_renorm = float(cv2_cfg["regime_renorm"]["pos_mh"])
    scales = cv2_cfg["channel_scales"]
    raw_m = (
        (rk_v / scales["ranker"]) * rw["ranker"]
        + (g2_fiora / scales["glacier"]) * rw["glacier"]
        + (f1 / scales["flare_v1"]) * rw["flare_v1"]
        + (f2 / scales["flare_v2"]) * rw["flare_v2"]
    ) * eff_renorm

    anchor = {
        "regime": "pos_mh",
        "rk_b_mean": float(np.mean(arith)),
        "rk_b_std": float(np.std(arith)),
        "rk_k_means": k_means,
        "rk_k_stds": k_stds,
        "rk_z_mean": float(np.mean(z_avg)),
        "rk_z_std": float(np.std(z_avg)),
        "gf_mode": "blended",
        "g_min": float(np.min(g2)),
        "f_min": float(np.min(fiora)),
        "g_mu": g_mu,
        "g_sd": g_sd,
        "f_mu": f_mu,
        "f_sd": f_sd,
        "g_mu_raw": g_mu,
        "g_sd_raw": g_sd,
        "c_mu": float(np.mean(comb)),
        "c_sd": float(np.std(comb)),
        "mol_has": {c: True for c in ("ranker", "glacier", "flare_v1", "flare_v2")},
        "ch_min": {"ranker": float(np.min(rk_v)), "glacier": float(np.min(g2_fiora)), "flare_v1": float(np.min(f1)), "flare_v2": float(np.min(f2))},
        "eff_renorm": eff_renorm,
        "comb_shift": float(np.mean(sp_cv2) - np.mean(raw_m)),
    }

    for i in range(n):
        got = PU.align_single_virtual_to_db_anchor(
            [rk_parts[k][i] for k in range(4)], float(g2[i]), float(fiora[i]), float(f1[i]), float(f2[i]),
            anchor, cv2_cfg, fiora_alpha=0.14,
        )
        assert abs(got - float(sp_cv2[i])) < 1e-9, f"Row {i}: got={got} vs expected={sp_cv2[i]}"


def test_phase2_eval_np_matched_oof_and_unshifted_combiner():
    from pipeline.results.w19a_mass_vnp import phase2_eval_coupled_boardsim as P2E

    # Verify unshifted combiner_v2 handles missing channels gracefully without NaN explosion
    rk = np.array([0.40, 0.35], dtype=np.float64)
    gl = np.array([0.50, np.nan], dtype=np.float64)
    f1 = np.array([0.25, 0.20], dtype=np.float64)
    f2 = np.array([0.28, 0.22], dtype=np.float64)
    cv = P2.compute_unshifted_combiner_v2(rk, gl, f1, f2)
    assert np.all(np.isfinite(cv)) and cv[0] > cv[1]

    # Verify _canonical_cohort maps all 4 dev_2_3 stratum_source labels accurately
    assert P2E._canonical_cohort("enveda_natural_products", "enveda_0_4") == "enveda_natural_products"
    assert P2E._canonical_cohort("timsbench_plant_standards", "timsbench") == "timsbench_plant_standards"
    assert P2E._canonical_cohort("gnps_timstof_stress", "gnps_timstof_coconut") == "gnps_timstof_coconut"
    assert P2E._canonical_cohort("gnps_timstof_stress", "gnps_timstof_np_analog") == "gnps_timstof_np_analog"

    # (a) Verify NP Class 3 real baseline cache (if built) has 0 empty DB lists & real lib_max > 0 (incl. >= 0.80)
    np_cache = ROOT / "build" / "w19a_mass_vnp" / "np_class3_baselines_cache.json"
    if np_cache.is_file():
        import json
        np_bs = json.loads(np_cache.read_text(encoding="utf-8"))
        for arm in ("base_0501", "base_w18e"):
            recs = P2E.build_real_np_class3_records(np_bs, arm, {}, {})
            assert len(recs["np_3a"]) == 637 and len(recs["np_3b"]) == 637
            assert all(len(r["top25_keys"]) > 0 for r in recs["np_3a"])
            assert all(len(r["top25_keys"]) > 0 for r in recs["np_3b"])
            assert sum(1 for r in recs["np_3a"] if r["lib_max"] >= 0.80) > 0
            assert sum(1 for r in recs["np_3b"] if r["lib_max"] >= 0.80) > 0
            assert sum(1 for r in recs["np_3a"] if r["base_mrr"] > 0.0) > 0

    # (b) Verify non-zero lib_max >= 0.80 library gating is enforced identically on NP Class 3 records
    np_rec_gated = {
        "dataset": "enveda_natural_products", "molecule_id": "m_gate", "cohort": "enveda_natural_products",
        "fold": "0", "truth_keys": ["V_T"], "top25_keys": ["DB_1", "DB_2", "DB_3"],
        "shortlist_keys": ["DB_1", "DB_2", "DB_3"], "lib_max": 0.85, "base_mrr": 0.0,
        "db_top1_n": 5.0, "db_top2_n": 4.0, "db_top3_n": 3.0, "db_max_n": 5.0,
    }
    np_rec_open = {**np_rec_gated, "molecule_id": "m_open", "lib_max": 0.40}
    vlut = {
        ("3a", "enveda_natural_products", "m_gate"): [{"comp_key": "V_T", "score_p2_oof": 10.0, "s_neural_virt": 9.0, "ps_modcos": 0.9}],
        ("3a", "enveda_natural_products", "m_open"): [{"comp_key": "V_T", "score_p2_oof": 10.0, "s_neural_virt": 9.0, "ps_modcos": 0.9}],
    }
    prm_r2 = {"lock_k": 1, "max_insert": 1, "rank2_margin": 0.5, "require_margin_for_insert": True}
    mrr_np, info_np = P2E._eval_subset_np3(
        [np_rec_gated, np_rec_open], np.array([0, 1]), "3a", vlut, prm_r2,
        dedup_mode="shortlist", score_key="score_p2_oof", neural_key="s_neural_virt",
    )
    assert mrr_np[0] == 0.0 and mrr_np[1] == 0.5  # lib_max=0.85 blocked; lib_max=0.40 placed at Rank 2!
    assert info_np["n_lib_gated"] == 1 and info_np["n_inserted"] == 1


def test_strict_nested_oof_zero_fold_f_leakage():
    """Mutating held-out fold `f` labels & scores must leave fold `f` Stage-2 weights,
    inner training-fold scores, and selected policy parameters 100% bit-for-bit identical."""
    from pipeline.results.w19a_mass_vnp import phase2_eval_coupled_boardsim as P2E

    rng = np.random.default_rng(1234)
    # 15 queries across 3 folds ("0", "1", "2"), 4 candidates per query
    n_q = 15
    k_c = 4
    n = n_q * k_c
    q_ids = np.repeat(np.arange(n_q, dtype=np.int64), k_c)
    folds = np.repeat(np.array([str(i % 3) for i in range(n_q)], dtype=object), k_c)
    is_ans_a = np.tile(np.array([True, False, False, False]), n_q)
    X_a = rng.normal(0.0, 1.0, (n, 3))
    X_a[is_ans_a, 0] += 2.0  # feature 0 is informative

    # Create mutated version B where held-out fold "0" has completely flipped labels & corrupted features!
    is_ans_b = is_ans_a.copy()
    X_b = X_a.copy()
    m0 = folds == "0"
    is_ans_b[m0] = np.tile(np.array([False, False, False, True]), int(m0.sum()) // k_c)
    X_b[m0] = rng.normal(50.0, 10.0, (int(m0.sum()), 3))

    fit_a = P2E.fit_strict_nested_oof_scores(X_a, is_ans_a, q_ids, folds)
    fit_b = P2E.fit_strict_nested_oof_scores(X_b, is_ans_b, q_ids, folds)

    # Outer weights for fold "0" AND inner training scores for fold "0" must be BIT-EXACT identical!
    assert fit_a["outer_weights"]["0"] == fit_b["outer_weights"]["0"]
    assert np.array_equal(fit_a["inner_train_scores"]["0"][~m0], fit_b["inner_train_scores"]["0"][~m0])

    # Also verify `fit_nested_oof_policy_grid` selected policy for fold "0" is bit-exact invariant!
    obs_a = [
        {"dataset": "enveda_natural_products", "molecule_id": f"m{i}", "stratum": "Class2A_coconut", "fold": str(i % 3), "truth_keys": [f"DB_T{i}"]}
        for i in range(n_q)
    ]
    obs_b = [dict(o) for o in obs_a]
    for o in obs_b:
        if o["fold"] == "0":
            o["truth_keys"] = ["COMPLETELY_DIFFERENT_KEY"]
    arm_rows = [
        {"top25_keys": [f"DB_T{i}", f"DB_D{i}", f"DB_E{i}"], "shortlist_keys": [f"DB_T{i}", f"DB_D{i}", f"DB_E{i}"], "lib_max": 0.1, "base_mrr": 1.0}
        for i in range(n_q)
    ]
    db_scores = [(10.0, 8.0, 6.0, 10.0)] * n_q
    base_mrr = np.ones(n_q, dtype=np.float64)

    def _build_luts(fit_obj):
        inner_l = {f: {} for f in ("0", "1", "2")}
        outer_l = {f: {} for f in ("0", "1", "2")}
        for f in ("0", "1", "2"):
            for i in range(n_q):
                sc_v = float(fit_obj["outer_oof"][i * k_c]) if str(i % 3) == f else float(fit_obj["inner_train_scores"][f][i * k_c])
                rec = [{"comp_key": f"V_T{i}", "score_p2_oof": sc_v, "s_neural_virt": 9.0, "ps_modcos": 0.8}]
                for vc in ("base", "3a", "3b"):
                    if str(i % 3) == f:
                        outer_l[f][(vc, "enveda_natural_products", f"m{i}")] = rec
                    else:
                        inner_l[f][(vc, "enveda_natural_products", f"m{i}")] = rec
        return inner_l, outer_l

    in_a, out_a = _build_luts(fit_a)
    in_b, out_b = _build_luts(fit_b)
    np_recs = [
        {"dataset": "enveda_natural_products", "molecule_id": f"m{i}", "cohort": "enveda_natural_products", "fold": str(i % 3),
         "truth_keys": [f"V_T{i}"], "top25_keys": [f"DB_D{i}", f"DB_E{i}", f"DB_F{i}"], "shortlist_keys": [f"DB_D{i}", f"DB_E{i}", f"DB_F{i}"],
         "lib_max": 0.1, "base_mrr": 0.0, "db_top1_n": 8.0, "db_top2_n": 6.0, "db_top3_n": 5.0, "db_max_n": 8.0}
        for i in range(n_q)
    ]
    grid = [
        {"lock_k": 1, "max_insert": 1, "rank2_margin": 0.5, "require_margin_for_insert": True},
        {"lock_k": 1, "max_insert": 1, "rank2_margin": 1e6, "require_margin_for_insert": True},
    ]
    m7w = {"Class1_twins": 0.2, "Class2A_coconut": 0.2, "Class2B_unannot": 0.2, "Class3A_1hop": 0.25, "Class3B_cluster": 0.15}
    res_a = P2E.fit_nested_oof_policy_grid(
        grid, obs_a, arm_rows, db_scores, base_mrr, in_a, out_a, m7w, {"np_3a": np_recs, "np_3b": np_recs},
        dedup_mode="shortlist", score_key="score_p2_oof", neural_key="s_neural_virt",
        require_nonreg_c12_ev_tb=True, optimize_np_matched=True,
    )
    res_b = P2E.fit_nested_oof_policy_grid(
        grid, obs_b, arm_rows, db_scores, base_mrr, in_b, out_b, m7w, {"np_3a": np_recs, "np_3b": np_recs},
        dedup_mode="shortlist", score_key="score_p2_oof", neural_key="s_neural_virt",
        require_nonreg_c12_ev_tb=True, optimize_np_matched=True,
    )
    assert res_a["picked"]["0"] == res_b["picked"]["0"]
    assert res_a["picked"]["0"]["rank2_margin"] == 0.5


def test_colab_upload_tarball_zero_truth_columns(tmp_path):
    import tarfile
    import pandas as pd

    # Negative check: synthetic tarball containing a truth column MUST fail assertion
    bad_pq = tmp_path / "leaky.parquet"
    pd.DataFrame({"molecule_id": ["m1"], "primary_smiles": ["CCO"]}).to_parquet(bad_pq, index=False)
    bad_tar = tmp_path / "bad.tar.gz"
    with tarfile.open(bad_tar, "w:gz") as tf:
        tf.add(bad_pq, arcname="leaky.parquet")
    with pytest.raises(AssertionError, match="TRUTH COLUMN LEAK"):
        P2.assert_no_truth_columns_in_tarball(bad_tar)

    # Positive check: real built Phase-2 upload tarball (if present) MUST contain 0 truth columns!
    real_tar = ROOT / "build" / "w19a_mass_vnp" / "phase2_pack" / "phase2_data.tar.gz"
    if real_tar.is_file():
        schemas = P2.assert_no_truth_columns_in_tarball(real_tar)
        assert "queries_dev23.parquet" not in schemas
        assert "queries_blind_dev23.parquet" in schemas
        assert "unique_pairs.parquet" in schemas


# ---------------------------------------------------------------------------
# Production Wiring Tests (`pipeline/isomer_rank/mass_vnp.py`, `config.py`, `kaggle_upload.py`)
# ---------------------------------------------------------------------------

def test_production_mass_vnp_isolation_and_config_parity(tmp_path):
    """Verify `mass_vnp.py` has zero forbidden imports, `config.py < 1000` lines,
    both shipped profiles validate cleanly (local & Kaggle), and `notebook_stack_options` resolves flat files."""
    from pipeline import config as CFG
    from pipeline.deploy import notebook as NB
    from pipeline.isomer_rank import mass_vnp as MV

    # 1. Zero forbidden imports / pickle in production module (AST-verified!)
    import ast
    src = (ROOT / "pipeline" / "isomer_rank" / "mass_vnp.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported_mods: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_mods.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_mods.append(node.module)
    for mod in imported_mods:
        assert not mod.startswith("pipeline.results"), f"Forbidden import {mod}"
        assert "legacy" not in mod, f"Forbidden import {mod}"
        assert mod != "pickle", f"Forbidden import {mod}"
    assert "allow_pickle=True" not in src

    # 2. config.py strictly < 1000 lines & option parity
    cfg_lines = (ROOT / "pipeline" / "config.py").read_text(encoding="utf-8").splitlines()
    assert len(cfg_lines) < 1000, f"pipeline/config.py reached {len(cfg_lines)} lines (must be < 1000)"
    assert hasattr(NB, "MASS_VNP_DIR") and NB.MASS_VNP_DIR is None
    assert hasattr(NB, "MASS_VNP_MODE") and NB.MASS_VNP_MODE is None

    # 3. Default OFF & validation rule: mass_vnp_mode requires mass_vnp_dir
    default_cfg = CFG.PipelineConfig().validate()
    assert default_cfg.mass_vnp_dir is None and default_cfg.mass_vnp_mode is None
    with pytest.raises(ValueError, match="mass_vnp_mode requires mass_vnp_dir"):
        CFG.PipelineConfig.from_dict({"mass_vnp_mode": "k1_r2r3_t30_k25"})
    with pytest.raises(ValueError):
        CFG.PipelineConfig.from_dict({"mass_vnp_dir": str(tmp_path), "mass_vnp_mode": "bogus_mode"})

    # 4. Both shipped profiles validate cleanly in local AND Kaggle mode
    for prof_name in ("w19a_0501_mass_vnp", "w19a_w18e_mass_vnp"):
        p_loc = CFG.PipelineConfig.from_profile(prof_name, kaggle_mode=False, resolve_paths=False)
        assert p_loc.mass_vnp_dir == "$INPUTS/w19a_mass_vnp"
        assert p_loc.mass_vnp_mode == MV.DEFAULT_MASS_VNP_MODE
        p_kag = CFG.PipelineConfig.from_profile(prof_name, kaggle_mode=True, resolve_paths=False)
        assert p_kag.mass_vnp_dir == "w19a_mass_vnp"
        assert p_kag.mass_vnp_mode == MV.DEFAULT_MASS_VNP_MODE
        stack = p_kag.to_stack_options()
        assert stack["mass_vnp_dir"] == "w19a_mass_vnp"
        assert stack["mass_vnp_mode"] == MV.DEFAULT_MASS_VNP_MODE

    # 5. notebook_stack_options resolves flat bundled Kaggle files into a local directory
    flat_in = tmp_path / "kaggle_in"
    flat_in.mkdir()
    for fn in MV.REQUIRED_ASSET_FILES:
        (flat_in / fn).write_bytes(b"ok")
    copied_dir = tmp_path / "copied"

    def _one_fn(name: str) -> Path:
        p = flat_in / name
        if p.exists():
            return p
        raise SystemExit(f"missing {name}")

    def _copy_fn(src_p: Path, tag: str) -> Path:
        dst = copied_dir / tag / src_p.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(src_p.read_bytes())
        return dst

    nb_opts = CFG.notebook_stack_options(
        {"MASS_VNP_DIR": "w19a_mass_vnp", "MASS_VNP_MODE": "k1_r2r3_t30_k25"},
        one_fn=_one_fn,
        copy_fn=_copy_fn,
    )
    resolved_dir = Path(nb_opts["mass_vnp_dir"])
    assert resolved_dir.is_dir()
    for fn in MV.REQUIRED_ASSET_FILES:
        assert (resolved_dir / fn).is_file()
    assert nb_opts["mass_vnp_mode"] == "k1_r2r3_t30_k25"


def test_production_kaggle_bundle_and_fusion_wiring_order(tmp_path):
    """Verify `kaggle_upload.mass_vnp_bundle_files` and exact post-BDN/KEEP1/deep_reach wiring order in `fusion.py`."""
    from types import SimpleNamespace
    from pipeline.deploy import kaggle_upload as KU
    from pipeline.isomer_rank import mass_vnp as MV

    # OFF -> []
    assert KU.mass_vnp_bundle_files(SimpleNamespace(mass_vnp_dir=None)) == []

    # Missing dir -> SystemExit
    with pytest.raises(SystemExit, match="does not exist"):
        KU.mass_vnp_bundle_files(SimpleNamespace(mass_vnp_dir=str(tmp_path / "nope")))

    # Incomplete dir -> SystemExit
    d_inc = tmp_path / "inc"
    d_inc.mkdir()
    (d_inc / "clean_parents.parquet").write_bytes(b"x")
    with pytest.raises(SystemExit, match="missing under"):
        KU.mass_vnp_bundle_files(SimpleNamespace(mass_vnp_dir=str(d_inc)))

    # Complete dir -> exact 3 PATH:NAME specs
    for fn in MV.REQUIRED_ASSET_FILES:
        (d_inc / fn).write_bytes(b"ok")
    got = KU.mass_vnp_bundle_files(SimpleNamespace(mass_vnp_dir=str(d_inc)))
    assert got == [f"{d_inc / fn}:{fn}" for fn in MV.REQUIRED_ASSET_FILES]

    # Fusion wiring order: strictly AFTER BDN, KEEP1 IDF, and deep_reach; writes record["input"]["mass_vnp"]
    fsrc = (ROOT / "pipeline" / "isomer_rank" / "fusion.py").read_text(encoding="utf-8")
    body = fsrc[fsrc.index("def finalize_and_write_mode("):]
    assert body.index("apply_batch_delta_net_post_stage(") < body.index("apply_mass_vnp_post_stage(")
    assert body.index("apply_mode_idf_modcos_ana(") < body.index("apply_mass_vnp_post_stage(")
    assert body.index("apply_deep_reach_post_stage(") < body.index("apply_mass_vnp_post_stage(")
    assert 'record["input"]["mass_vnp"] = mass_vnp_info' in body


def test_production_place_mass_vnp_keep1_and_runtime_db_anchor_parity():
    """Verify exact KEEP1 (`H_top1 == 0.0000`), `lib_gate >= 0.80`, `shortlist` dedup, Tier R2+R3,
    <=25 cap, and exact `< 1e-9` DB-anchor parity in `pipeline/isomer_rank/mass_vnp.py`."""
    from pipeline.isomer_rank import mass_vnp as MV
    from pipeline.isomer_rank import scorers as rank_scorers
    from pipeline.isomer_rank import spectral_combiner_v2 as scv2
    from pipeline.fiora_timstof.prod_scorer import blend_fiora_into_glacier_slot

    db_keys = [f"DB_{i:02d}" for i in range(25)]
    db_neural = [20.0 - 0.5 * i for i in range(25)]  # r1=20.0, r2=19.5, r3=19.0
    v_cands = [
        {"comp_key": "DB_SL_ONLY", "score_p2": 99.0, "s_neural_virt": 40.0},  # must be deduped by shortlist!
        {"comp_key": "DB_00", "score_p2": 98.0, "s_neural_virt": 40.0},       # duplicate of Rank 1!
        {"comp_key": "V_R2_A", "score_p2": 10.0, "s_neural_virt": 23.0},      # +3.5 over r2 (19.5) -> Tier R2!
        {"comp_key": "V_R2_B", "score_p2": 9.0, "s_neural_virt": 22.2},       # +2.7 over r2 (<3.0), +3.2 over r3 (19.0) -> Tier R3!
        {"comp_key": "V_LOW", "score_p2": 8.0, "s_neural_virt": 21.0},        # +2.0 over r3 (<3.0) -> rejected!
    ]
    sl_set = set(db_keys) | {"DB_SL_ONLY"}

    # 1. Library gate >= 0.80 -> complete bypass
    slots_g, info_g = MV.place_mass_vnp_keep1(
        db_keys, db_neural, v_cands, lib_max=0.80, lib_gate=0.80, db_shortlist_keys=sl_set,
    )
    assert info_g["lib_gated"] is True and info_g["n_inserted"] == 0
    assert slots_g == [("db", i) for i in range(25)]

    # 2. Active Tier R2 + Tier R3 (`k2=2, tau2=3.0, k3=1, tau3=3.0`), Rank 1 strictly locked!
    slots_a, info_a = MV.place_mass_vnp_keep1(
        db_keys, db_neural, v_cands, lib_max=0.40, lib_gate=0.80, db_shortlist_keys=sl_set,
        k2=2, tau2=3.0, k3=1, tau3=3.0, top_k=25,
    )
    out_keys = [db_keys[p] if kind == "db" else p["comp_key"] for kind, p in slots_a]
    assert len(out_keys) == 25
    assert len(out_keys) == len(set(out_keys))
    assert out_keys[0] == "DB_00"  # KEEP1 H_top1 == 0.0000!
    assert out_keys[1] == "V_R2_A"  # Tier R2 before DB_01
    assert out_keys[2] == "DB_01"
    assert out_keys[3] == "V_R2_B"  # Tier R3 before DB_02
    assert out_keys[4] == "DB_02"
    assert "DB_SL_ONLY" not in out_keys and "V_LOW" not in out_keys
    assert info_a["n_inserted"] == 2 and info_a["n_r2"] == 1 and info_a["n_r3"] == 1

    # 3. Runtime DB-anchor exact identity (< 1e-9 vs live combiner_v2 + FIORA blend!)
    rng = np.random.default_rng(1904)
    cv2_cfg, _ = scv2.load_config(ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json")
    n_c = 16
    mol = np.zeros(n_c, dtype=np.int64)
    short = np.arange(n_c, dtype=np.int64)
    rk_parts = [rng.normal(0.3 + 0.05 * k, 0.08 + 0.02 * k, size=n_c) for k in range(4)]
    rk_comb = rank_scorers.combine_checkpoint_cosines(rk_parts, mol, mode="zscore_mean")
    g2_raw = rng.uniform(0.2, 0.85, size=n_c)
    fi_raw = rng.uniform(0.15, 0.90, size=n_c)
    f1_raw = rng.normal(0.15, 0.05, size=n_c)
    f2_raw = rng.normal(0.18, 0.04, size=n_c)
    ic_raw = np.full(n_c, np.nan, dtype=np.float64)
    blended_g, _ = blend_fiora_into_glacier_slot(g2_raw, fi_raw, mol, short, 1, 0.14, fill_na_k=True)
    base_sp = 6.0 * rk_comb + 10.0 * blended_g
    spec_mock = {"mol": np.array([0], dtype=np.int64), "adduct": ["[M+H]+"]}
    regimes = scv2.molecule_regimes_from_spectra(spec_mock, 1)
    sp_cv2, _ = scv2.apply_combiner(
        cv2_cfg, mol, short, 1,
        {"ranker": rk_comb, "glacier": blended_g, "flare_v1": f1_raw, "flare_v2": f2_raw, "iceberg": ic_raw},
        base_sp, regimes,
    )
    anchors, key_to_cv2 = MV.build_runtime_db_anchors(
        combiner_v2_cfg=cv2_cfg, mol=mol, short=short, keys_all=[f"K{i}" for i in range(n_c)], n_mol=1,
        spec=spec_mock, per_ckpt_cos={"__ordered__": rk_parts},
        raw_ranker_cos_before_flare=rk_comb, raw_glacier_before_iceberg=g2_raw,
        raw_fiora_v2_short=fi_raw, raw_fl_v1_short=f1_raw, raw_fl_v2_short=f2_raw, raw_ice_short=ic_raw,
        cv2_new_sp_short=sp_cv2, fiora_alpha=0.14,
    )
    for i in range(n_c):
        got_v = MV.align_single_virtual_to_db_anchor(
            [rk_parts[k][i] for k in range(4)], float(g2_raw[i]), float(fi_raw[i]),
            float(f1_raw[i]), float(f2_raw[i]), anchors[0], cv2_cfg, fiora_alpha=0.14,
        )
        assert abs(got_v - float(sp_cv2[i])) < 1e-9
        assert abs(key_to_cv2[0][f"K{i}"] - float(sp_cv2[i])) < 1e-12


def test_production_apply_mass_vnp_post_stage_synthetic_end_to_end(tmp_path):
    """End-to-end synthetic stage test of `apply_mass_vnp_post_stage`: verifies asset load,
    lib_max>=0.80 bypass, exact-mass 1-step enumeration, KEEP1 Rank-1 lock, RANKED_SCHEMA, and telemetry."""
    import json
    import pandas as pd
    import pyarrow as pa
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    from clean.adducts import precursor_mz
    from pipeline.formula import rules
    from pipeline.isomer_rank import combiner as rank_combiner
    from pipeline.isomer_rank import mass_vnp as MV
    from pipeline.isomer_rank.fusion import MOLECULE_SCHEMA, RANKED_SCHEMA

    # Parent: phenol (Oc1ccccc1) -> O-methylation (+CH2) -> anisole (COc1ccccc1)
    p_smi = "Oc1ccccc1"
    q_smi = "COc1ccccc1"
    p_mol = Chem.MolFromSmiles(p_smi)
    q_mol = Chem.MolFromSmiles(q_smi)
    p_mass = float(Descriptors.ExactMolWt(p_mol))
    q_mass = float(Descriptors.ExactMolWt(q_mol))
    p_counts = np.array([sum(1 for a in p_mol.GetAtoms() if a.GetSymbol() == el) + (sum(a.GetTotalNumHs() for a in p_mol.GetAtoms()) if el == "H" else 0) for el in rules.ELEMENTS], dtype=np.int64)
    p_fk = int(rules.pack_keys(p_counts[None, :])[0])
    q_counts = np.array([sum(1 for a in q_mol.GetAtoms() if a.GetSymbol() == el) + (sum(a.GetTotalNumHs() for a in q_mol.GetAtoms()) if el == "H" else 0) for el in rules.ELEMENTS], dtype=np.int64)
    q_fk = int(rules.pack_keys(q_counts[None, :])[0])

    # Write minimal synthetic clean assets under tmp_path/vnp
    vdir = tmp_path / "vnp"
    vdir.mkdir()
    pd.DataFrame([{
        "exact_mass": p_mass, "formula_key": np.uint64(p_fk),
        "ik14": "ISWSIDIOOBJBQZ", "comp_key": "ISWSIDIOOBJBQZ",
        "smiles": p_smi, "in_coconut": True, "in_lib": True,
    }]).to_parquet(vdir / "clean_parents.parquet", index=False)
    pmz_p = precursor_mz(p_mass, "[M+H]+")
    pmz_q = precursor_mz(q_mass, "[M+H]+")
    np.savez(
        vdir / "lib_consensus.npz",
        comp_keys=np.array([b"ISWSIDIOOBJBQZ"], dtype="|S14"),
        adduct_names=np.array([a.encode("ascii") for a in MV.CONSENSUS_ADDUCTS], dtype="|S16"),
        key_offsets=np.array([0, 1], dtype=np.int64),
        entry_key_idx=np.array([0], dtype=np.int32),
        entry_adduct_id=np.array([0], dtype=np.uint8),
        entry_prec_mz=np.array([pmz_p], dtype=np.float64),
        entry_n_spec=np.array([1], dtype=np.int32),
        peak_offsets=np.array([0, 5], dtype=np.int64),
        peak_mz=np.array([50.0, 65.0, 77.0, 81.0, 91.0], dtype=np.float32),
        peak_it=np.full(5, 1.0 / math.sqrt(5.0), dtype=np.float32),
    )
    (vdir / "rxn_logodds.json").write_text(json.dumps({"logodds": {"o_methylation": 2.5}}), encoding="utf-8")

    # Two molecules: m0 (lib_max=0.20, eligible), m1 (lib_max=0.92, lib_gated!)
    molecules = ["m0", "m1"]
    spec = {
        "mol": np.array([0, 1], dtype=np.int64),
        "adduct": np.array(["[M+H]+", "[M+H]+"], dtype=object),
        "precursor_mz": np.array([pmz_q, pmz_q], dtype=np.float64),
        "off": np.array([0, 5, 10], dtype=np.int64),
        "mz": np.array([50.0, 65.0, 77.0, 81.0, 91.0] * 2, dtype=np.float64),
        "it": np.array([0.2, 0.2, 0.2, 0.2, 0.2] * 2, dtype=np.float64),
    }
    # Write tiny spectra parquet for read_spectra
    spec_pq = tmp_path / "spectra.parquet"
    pd.DataFrame([
        {"molecule_id": "m0", "adduct": "[M+H]+", "precursor_mz": pmz_q, "ms2_mzs": [50.0, 65.0, 77.0, 81.0, 91.0],
         "ms2_normalized_intensities": [0.2] * 5, "instrument_type": "timsTOF", "collision_energy_ev": [35.0]},
        {"molecule_id": "m1", "adduct": "[M+H]+", "precursor_mz": pmz_q, "ms2_mzs": [50.0, 65.0, 77.0, 81.0, 91.0],
         "ms2_normalized_intensities": [0.2] * 5, "instrument_type": "timsTOF", "collision_energy_ev": [35.0]},
    ]).to_parquet(spec_pq, index=False)

    ranked_rows = []
    for mid in molecules:
        for rk, (k, smi, sc) in enumerate([("DB_TOP1", "CCc1ccccc1", 10.0), ("DB_TOP2", "CCCc1ccccc1", 5.0), ("DB_TOP3", "CCCCc1ccccc1", 4.0)], start=1):
            ranked_rows.append({
                "molecule_id": mid, "rank": rk, "key": k, "smiles": smi, "formula_key": q_fk, "formula_rank": 1,
                "score": sc, "prior": 0.0, "formula": 0.0, "spectral": sc, "fragment": 0.0, "analogue": 0.0,
                "library_cosine": (0.92 if (mid == "m1" and rk == 1) else float("nan")),
                "library_spectra": (1 if (mid == "m1" and rk == 1) else 0),
                "promoted": (mid == "m1" and rk == 1), "source": "known", "simulated": float("nan"),
            })
    ranked_in = pa.Table.from_pylist(ranked_rows, schema=RANKED_SCHEMA)
    mt_in = pa.Table.from_pylist([
        {"molecule_id": "m0", "isomer_status": "ok", "status": "ranked", "n_spectra": 1, "n_candidates": 3, "n_with_reference": 0, "n_promoted": 0, "n_guesses": 3},
        {"molecule_id": "m1", "isomer_status": "ok", "status": "ranked", "n_spectra": 1, "n_candidates": 3, "n_with_reference": 1, "n_promoted": 1, "n_guesses": 3},
    ], schema=MOLECULE_SCHEMA)

    mol_arr = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    keys_arr = pa.array(["DB_TOP1", "DB_TOP2", "DB_TOP3", "DB_TOP1", "DB_TOP2", "DB_TOP3"], pa.string())
    lib_arr = np.array([0.20, np.nan, np.nan, 0.92, np.nan, np.nan], dtype=np.float64)
    from types import SimpleNamespace
    cfg_min = SimpleNamespace(name="synth", scorers=(), weights={}, lam=0.0, ranker=None, glacier=None)

    new_ranked, new_mt, tel = MV.apply_mass_vnp_post_stage(
        ranked=ranked_in, mt=mt_in, molecules=molecules, mol=mol_arr, keys=keys_arr,
        col={"formula_key": np.full(6, q_fk, dtype=np.uint64)}, short=np.arange(6, dtype=np.int64),
        library=lib_arr, spec=spec, spectra_path=spec_pq, cfg=cfg_min,
        opts={"mass_vnp_dir": str(vdir), "mass_vnp_mode": "k1_r2r3_t30_k25"},
        mode_reference=object(), mode_hide=None, ranker=None, combiner_v2_cfg=None,
        cv2_new_sp_short=None, per_ckpt_cos=None, raw_ranker_cos_before_flare=None,
        raw_glacier_before_iceberg=None, raw_fiora_v2_short=None, raw_fl_v1_short=None,
        raw_fl_v2_short=None, raw_ice_short=None, eff_neg_null_energy="35ev",
        keep=25, threads=1, processes=1, bdn_cache={}, model_cache={}, log=lambda *_: None,
    )
    assert tel["active"] is True
    assert tel["mode"] == "k1_r2r3_t30_k25"
    assert tel["molecules_eligible"] == 1
    assert tel["molecules_lib_gated"] == 1
    assert tel["rank1_locked_verified"] is True
    assert tel["n_mol_errors"] == 0
    assert tel["stage1_candidates_total"] >= 1
    assert new_ranked.schema == RANKED_SCHEMA
    assert new_mt.schema == MOLECULE_SCHEMA
    # Rank 1 unchanged and scores strictly non-increasing with rank on both molecules
    df_out = new_ranked.to_pandas()
    for mid in molecules:
        sub = df_out[df_out["molecule_id"] == mid].sort_values("rank")
        assert sub.iloc[0]["key"] == "DB_TOP1"
        sc_vals = sub["score"].to_numpy(dtype=np.float64)
        assert np.all(np.diff(sc_vals) <= 1e-12)


def test_stage1_ens4_zscore_mean_parity_with_step3():
    """Verify live Stage-1 `ens4` combination matches `step3_enumerate_and_score.py`'s
    `scorers.combine_checkpoint_cosines(..., mode='zscore_mean')` (< 1e-6, actually < 1e-12)
    even with > 3x checkpoint spread ratio, and handles partial NaNs cleanly."""
    from pipeline.isomer_rank import mass_vnp as MV
    from pipeline.isomer_rank import scorers as rank_scorers

    rng = np.random.default_rng(20261212)
    row_mol = np.repeat(np.arange(5, dtype=np.int64), 40)
    n = len(row_mol)
    # Construct 4 checkpoints with 3.5x spread disparity (matching real ens4's 3.23x spread ratio!)
    scales = np.array([1.0, 1.4, 2.2, 3.5], dtype=np.float64)
    raw = np.vstack([rng.normal(loc=0.1 * i, scale=scales[i], size=n) for i in range(4)])

    got = MV.combine_stage1_ens4_cosines(raw, row_mol, mode="zscore_mean")
    ref = rank_scorers.combine_checkpoint_cosines([raw[ci] for ci in range(4)], row_mol, mode="zscore_mean")
    assert float(np.max(np.abs(got - ref))) < 1e-12

    # Confirm zscore_mean differs materially from uncalibrated np.nanmean under 3.5x spread disparity
    naive = np.nanmean(raw, axis=0)
    assert float(np.max(np.abs(got - naive))) > 0.1

    # Partial NaN on one checkpoint row is imputed cleanly (finite output, unaffected sibling molecules identical)
    raw_nan = raw.copy()
    raw_nan[2, 3] = np.nan
    got_nan = MV.combine_stage1_ens4_cosines(raw_nan, row_mol, mode="zscore_mean")
    assert np.all(np.isfinite(got_nan))
    # Molecules 1..4 unaffected by mol 0's partial NaN
    assert float(np.max(np.abs(got_nan[40:] - ref[40:]))) < 1e-12


def test_assign_monotonic_inserted_scores_and_spectral_preserved():
    """Verify inserted `mass_vnp` rows receive strictly monotonic display `score`s between
    adjacent DB rows while preserving raw common-channel neural verifier `spectral` values."""
    from pipeline.isomer_rank import mass_vnp as MV

    # Case 1: two Tier-R2 insertions + one Tier-R3 insertion with raw neural > DB Rank 1
    rows = [
        {"rank": 1, "source": "index", "score": 24.0, "spectral": 20.0},
        {"rank": 2, "source": MV.MASS_VNP_SOURCE, "score": 31.4, "spectral": 31.4},
        {"rank": 3, "source": MV.MASS_VNP_SOURCE, "score": 28.1, "spectral": 28.1},
        {"rank": 4, "source": "index", "score": 21.0, "spectral": 18.0},
        {"rank": 5, "source": MV.MASS_VNP_SOURCE, "score": 22.5, "spectral": 22.5},
        {"rank": 6, "source": "index", "score": 19.5, "spectral": 17.0},
    ]
    MV.assign_monotonic_inserted_scores(rows)
    scores = [r["score"] for r in rows]
    # Strictly decreasing across all 6 rows
    assert all(scores[i] > scores[i + 1] for i in range(len(scores) - 1)), scores
    # Exact DB scores untouched
    assert rows[0]["score"] == 24.0 and rows[3]["score"] == 21.0 and rows[5]["score"] == 19.5
    # Exact raw neural spectral values preserved
    assert rows[1]["spectral"] == 31.4 and rows[2]["spectral"] == 28.1 and rows[4]["spectral"] == 22.5

    # Case 2: degenerate equal DB scores -> non-increasing (never inverted)
    rows_eq = [
        {"rank": 1, "source": "index", "score": 10.0, "spectral": 10.0},
        {"rank": 2, "source": MV.MASS_VNP_SOURCE, "score": 25.0, "spectral": 25.0},
        {"rank": 3, "source": "index", "score": 10.0, "spectral": 10.0},
    ]
    MV.assign_monotonic_inserted_scores(rows_eq)
    assert rows_eq[0]["score"] >= rows_eq[1]["score"] >= rows_eq[2]["score"]
    assert rows_eq[1]["spectral"] == 25.0


def test_per_molecule_failsafe_and_runtime_cache_cleanup(monkeypatch):
    """Verify bad-molecule enumeration isolation (`errors_out`) and thread-local cache cleanup."""
    from pipeline.isomer_rank import fusion
    from pipeline.isomer_rank import mass_vnp as MV

    # 1. Enumeration fail-safe: mol 0 raises, mol 1 still succeeds cleanly
    def _stub_enum(mi, mq, qe, allow_lib, hk, assets):
        if mi == 0:
            raise ValueError("simulated corrupt SMILES")
        return [{"mol_idx": mi, "smiles": "CCO", "formula_key": 1, "n_par": 1, "ps_modcos": 0.0, "best_logodds": 0.0}]

    monkeypatch.setattr(MV, "_enumerate_one_mol", _stub_enum)
    errs: list[int] = []
    got = MV.enumerate_eligible_molecules(
        [0, 1], {0: 200.0, 1: 200.0}, {0: [], 1: []}, True, {}, {}, workers=1, errors_out=errs,
    )
    assert errs == [0]
    assert len(got) == 1 and got[0]["mol_idx"] == 1

    # 2. Thread-local runtime cache bind, cleanup preserving anchor arrays across extra_hides, & GPU key release
    arr_fiora = np.array([0.42, 0.17], dtype=np.float64)
    arr_cv2 = np.array([12.3, 9.8], dtype=np.float64)
    fctx = {
        "_mass_vnp_cache": {
            "raw_fiora_v2_short": arr_fiora,
            "cv2_pre_w13c1_sp_short": arr_cv2,
            "ens4_rankers": ["heavy_model_obj"],
            "w13c1_scorer": "heavy_scorer_obj",
        }
    }
    fusion.set_active_mass_vnp_cache(fctx["_mass_vnp_cache"])
    assert fusion.get_active_mass_vnp_cache() is fctx["_mass_vnp_cache"]

    # Primary mode finishes -> cleanup drops heavy models & clears thread-local, keeps anchor arrays intact!
    fusion.cleanup_mass_vnp_after_mode(fctx["_mass_vnp_cache"])
    assert fusion.get_active_mass_vnp_cache() is None
    assert "ens4_rankers" not in fctx["_mass_vnp_cache"]
    assert "w13c1_scorer" not in fctx["_mass_vnp_cache"]
    np.testing.assert_array_equal(fctx["_mass_vnp_cache"]["raw_fiora_v2_short"], arr_fiora)
    np.testing.assert_array_equal(fctx["_mass_vnp_cache"]["cv2_pre_w13c1_sp_short"], arr_cv2)

    # Simulated second (extra_hides) mode sharing the same fctx still receives exact anchors!
    fusion.cleanup_mass_vnp_after_mode(fctx["_mass_vnp_cache"])
    np.testing.assert_array_equal(fctx["_mass_vnp_cache"]["raw_fiora_v2_short"], arr_fiora)
    np.testing.assert_array_equal(fctx["_mass_vnp_cache"]["cv2_pre_w13c1_sp_short"], arr_cv2)

    # 3. AssertionError inside place_mass_vnp_keep1 is NEVER swallowed as an ordinary per-molecule error
    src_mv = (ROOT / "pipeline" / "isomer_rank" / "mass_vnp.py").read_text(encoding="utf-8")
    i_place = src_mv.index("slots, pinfo = place_mass_vnp_keep1(")
    snippet = src_mv[i_place : i_place + 2000]
    assert "except AssertionError:\n                raise\n            except Exception as exc:" in snippet
    # 4. ZERO fork multiprocessing anywhere in mass_vnp.py (spawn-only after CUDA init!)
    assert 'get_context("fork")' not in src_mv and "get_context('fork')" not in src_mv


def test_stage1_featurize_pure_rdkit_bit_exact_parity_with_fast_chem(monkeypatch):
    """Exact bit-for-bit parity of `_featurize_stage1_safe` with `fast_chem.has_tier1_native=False`
    vs `True` on stereoisomeric, natural-product, repeated-substructure, empty, and invalid SMILES,
    covering both single-process and spawned multi-worker paths."""
    from pipeline import fast_chem
    from pipeline.isomer_rank import mass_vnp as MV

    smis_base = [
        "O=c1n(CCCN2CCN(c3cccc(Cl)c3)CC2)nc2ccccn12",
        "COc1cc(/C=C/C(=O)CC(=O)/C=C/c2ccc(O)c(OC)c2)ccc1O",
        "C[C@H](O)[C@@H](N)C(=O)O",
        "C[C@@H](O)[C@H](N)C(=O)O",
        "C[C@@H]1O[C@@H](O[C@H]2[C@H](O)[C@@H](O)[C@H](O)[C@@H](CO)O2)[C@H](O)[C@H](O)[C@H]1O",
        "CC1(C)CCC2(C(=O)O)CCC3(C)C(=CCC4C5(C)CCC(O)C(C)(C)C5CCC43C)C2C1",
        "INVALID_SMILES_NOT_A_MOL",
        "",
        "c1ccc(O)cc1",
    ]

    # Reference from native fast_chem (or fast_chem's own reference fallback if native not built)
    ref_lens, ref_idx, ref_cnt, ref_fp, ref_ok = MV._featurize_stage1_safe(smis_base, n_threads=2)

    # Force pure-RDKit fallback (exact Kaggle Linux cp313 path!)
    monkeypatch.setattr(fast_chem, "has_tier1_native", lambda: False)
    fb_lens, fb_idx, fb_cnt, fb_fp, fb_ok = MV._featurize_stage1_safe(smis_base, n_threads=1)
    assert np.array_equal(fb_lens, ref_lens)
    assert np.array_equal(fb_idx, ref_idx)
    assert np.array_equal(fb_cnt, ref_cnt)
    assert np.array_equal(fb_fp, ref_fp)
    assert np.array_equal(fb_ok, ref_ok)
    assert fb_idx.dtype == np.uint16 and fb_cnt.dtype == np.uint16

    # Also test spawned multi-worker path (len >= 512, n_threads=2)
    smis_big = smis_base * 64  # 576 SMILES -> triggers spawn pool when _can_spawn() is True
    sp_lens, sp_idx, sp_cnt, sp_fp, sp_ok = MV._featurize_stage1_safe(smis_big, n_threads=2)
    assert len(sp_lens) == len(smis_big)
    assert np.array_equal(sp_lens[: len(smis_base)], ref_lens)
    assert np.array_equal(sp_fp[: len(smis_base)], ref_fp)
    assert np.array_equal(sp_ok[: len(smis_base)], ref_ok)
    # Reconstruct offsets to verify first 9 SMILES sparse entries match bit-for-bit
    off_sp = np.r_[0, np.cumsum(np.maximum(sp_lens, 0))]
    assert np.array_equal(sp_idx[: off_sp[len(smis_base)]], ref_idx)
    assert np.array_equal(sp_cnt[: off_sp[len(smis_base)]], ref_cnt)


def test_compkeys_and_fp5286_score_fallback_parity_with_fast_chem(monkeypatch):
    """Exact parity of `_batch_competition_keys_safe` and `_score_fp5286_safe` with `fast_chem`
    disabled (`is_available=False`, `has_tier1_native=False`) vs native."""
    from pipeline import fast_chem
    from pipeline.isomer_rank import mass_vnp as MV

    smis = [
        "O=c1n(CCCN2CCN(c3cccc(Cl)c3)CC2)nc2ccccn12",
        "COc1cc(/C=C/C(=O)CC(=O)/C=C/c2ccc(O)c(OC)c2)ccc1O",
        "C[C@H](O)[C@@H](N)C(=O)O",
        "INVALID_SMILES_ZZZ",
        "",
    ]
    ref_cks = MV._batch_competition_keys_safe(smis, n_threads=2)
    _, _, _, fp_packed, _ = MV._featurize_stage1_safe(smis, n_threads=2)
    rng = np.random.default_rng(1919)
    q_logits = rng.normal(0.0, 0.5, size=5286).astype(np.float64)
    ref_scores = MV._score_fp5286_safe(fp_packed, q_logits, n_threads=2)

    monkeypatch.setattr(fast_chem, "is_available", lambda: False)
    monkeypatch.setattr(fast_chem, "has_tier1_native", lambda: False)
    fb_cks = MV._batch_competition_keys_safe(smis, n_threads=1)
    fb_scores = MV._score_fp5286_safe(fp_packed, q_logits, n_threads=1)

    assert fb_cks == ref_cks
    assert fb_cks[0] is not None and len(fb_cks[0]) == 14
    assert fb_cks[3] is None and fb_cks[4] is None
    assert float(np.max(np.abs(fb_scores - ref_scores))) < 1e-12


def test_ens4_densify_raw_parity_with_step3():
    """Verify `mass_vnp.densify_ens4_raw` matches `step3_enumerate_and_score.py` & `main`'s raw
    Morgan count densification bit-for-bit (0.0 diff) and yields exact < 1e-5 embeddings in `Ranker`."""
    from pipeline.isomer_rank import mass_vnp as MV

    smis = [
        "CCCCCCCCCCCCCCCC(=O)O",  # many repeated CH2 counts -> count >> 1
        "COc1cc(/C=C/C(=O)CC(=O)/C=C/c2ccc(O)c(OC)c2)ccc1O",
        "INVALID_MOL",
        "O=c1n(CCCN2CCN(c3cccc(Cl)c3)CC2)nc2ccccn12",
    ]
    e_lens, e_idx, e_cnt, _, _ = MV._featurize_stage1_rdkit_chunk(smis)
    e_ok = e_lens >= 0
    e_off = np.r_[0, np.cumsum(np.maximum(e_lens, 0))]

    got_dense = MV.densify_ens4_raw(e_off, e_idx, e_cnt, 0, len(smis))

    # Reference: exact loop from step3_enumerate_and_score.py:1063-1070 & main
    ref_dense = np.zeros((len(smis), 4096), dtype=np.float32)
    for loc in range(len(smis)):
        if e_ok[loc]:
            p0, p1 = int(e_off[loc]), int(e_off[loc + 1])
            if p1 > p0:
                ref_dense[loc, e_idx[p0:p1]] = e_cnt[p0:p1]

    assert got_dense.dtype == np.float32
    assert float(np.max(np.abs(got_dense - ref_dense))) == 0.0
    # Verify slice [1:4] also matches bit-for-bit
    assert float(np.max(np.abs(MV.densify_ens4_raw(e_off, e_idx, e_cnt, 1, 4) - ref_dense[1:4]))) == 0.0
    # Verify invalid SMILES row is all zeros and repeated-count row preserves exact raw count
    assert float(np.max(np.abs(got_dense[2]))) == 0.0
    assert float(e_cnt.max()) > 2.0
    assert float(got_dense[0].max()) == float(e_cnt[e_off[0] : e_off[1]].max())

    # Verify exact < 1e-5 embedding parity against live `contrastive.Ranker` when shipped checkpoint exists
    from pipeline.isomer_rank import RANKER_DIR, contrastive

    ckpt = RANKER_DIR / "sim67.pt"
    if ckpt.is_file():
        rk = contrastive.Ranker(ckpt, threads=2, device="cpu", log=lambda *_: None)
        emb_got = rk.embed_dense(got_dense, batch_size=4)
        emb_ref = rk.embed_dense(ref_dense, batch_size=4)
        valid = np.array([True, True, False, True])
        assert float(np.max(np.abs(emb_got[valid] - emb_ref[valid]))) < 1e-5


def test_stage1_chunking_parity_pure_rdkit_and_mode_hide_none(tmp_path, monkeypatch):
    """Verify Stage-1 chunking (`chunk_size=2` vs `chunk_size=100`) produces bit-exact `0.0` identical
    outputs with `fast_chem` mocked OFF (pure-RDKit Kaggle path) and `mode_hide=None`."""
    import json
    import pandas as pd
    import pyarrow as pa
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    from types import SimpleNamespace
    from clean.adducts import precursor_mz
    from pipeline import fast_chem
    from pipeline.formula import rules
    from pipeline.formula_to_isomer import structures as ST
    from pipeline.formula_to_isomer import virtual_np_grounded as VNG
    from pipeline.isomer_rank import mass_vnp as MV
    from pipeline.isomer_rank.fusion import MOLECULE_SCHEMA, RANKED_SCHEMA

    # Force pure-RDKit fallback everywhere (exact Kaggle cp313 environment!)
    monkeypatch.setattr(fast_chem, "is_available", lambda: False)
    monkeypatch.setattr(fast_chem, "has_tier1_native", lambda: False)

    def _fk_of(m_rd) -> int:
        cnts = np.array(
            [sum(1 for a in m_rd.GetAtoms() if a.GetSymbol() == el) + (sum(a.GetTotalNumHs() for a in m_rd.GetAtoms()) if el == "H" else 0)
             for el in rules.ELEMENTS],
            dtype=np.int64,
        )
        return int(rules.pack_keys(cnts[None, :])[0])

    # Synthetic clean asset dir with 2 parent phenols -> 1-step O-methylation products
    vdir = tmp_path / "mass_vnp_assets_chunk"
    vdir.mkdir()
    par_smis = ["Oc1ccccc1", "Cc1ccc(O)cc1"]
    q_smis = ["COc1ccccc1", "COc1ccc(C)cc1", "COc1ccccc1", "COc1ccc(C)cc1"]
    p_rows = []
    for ps in par_smis:
        m = Chem.MolFromSmiles(ps)
        ck = ST.competition_key(ps)
        p_rows.append({
            "exact_mass": float(Descriptors.ExactMolWt(m)),
            "formula_key": np.uint64(_fk_of(m)),
            "ik14": ck,
            "comp_key": ck,
            "smiles": ps,
            "in_coconut": True,
            "in_lib": True,
        })
    p_df = pd.DataFrame(p_rows).sort_values("exact_mass").reset_index(drop=True)
    p_df.to_parquet(vdir / "clean_parents.parquet", index=False)
    p_iks = [str(x).encode("ascii") for x in p_df["ik14"].tolist()]
    p_pmz = [precursor_mz(float(m), "[M+H]+") for m in p_df["exact_mass"].tolist()]
    np.savez(
        vdir / "lib_consensus.npz",
        comp_keys=np.array(p_iks, dtype="|S14"),
        adduct_names=np.array([a.encode("ascii") for a in MV.CONSENSUS_ADDUCTS], dtype="|S16"),
        key_offsets=np.array([0, 1, 2], dtype=np.int64),
        entry_key_idx=np.array([0, 1], dtype=np.int32),
        entry_adduct_id=np.array([0, 0], dtype=np.uint8),
        entry_prec_mz=np.array(p_pmz, dtype=np.float64),
        entry_n_spec=np.array([1, 1], dtype=np.int32),
        peak_offsets=np.array([0, 5, 10], dtype=np.int64),
        peak_mz=np.array([50.0, 65.0, 77.0, 81.0, 91.0] * 2, dtype=np.float32),
        peak_it=np.full(10, 1.0 / np.sqrt(5.0), dtype=np.float32),
    )
    (vdir / "rxn_logodds.json").write_text(json.dumps({"logodds": {r.name: 0.25 for r in VNG.CURATED_REACTIONS}}))

    molecules = ["m0", "m1", "m2", "m3"]
    pmz_list = [precursor_mz(float(Descriptors.ExactMolWt(Chem.MolFromSmiles(qs))), "[M+H]+") for qs in q_smis]
    fk_list = [_fk_of(Chem.MolFromSmiles(qs)) for qs in q_smis]
    spec = {
        "mol": np.arange(4, dtype=np.int64),
        "adduct": np.array(["[M+H]+"] * 4, dtype=object),
        "precursor_mz": np.array(pmz_list, dtype=np.float64),
        "off": np.array([0, 5, 10, 15, 20], dtype=np.int64),
        "mz": np.array([50.0, 65.0, 77.0, 81.0, 91.0] * 4, dtype=np.float64),
        "it": np.array([0.2, 0.2, 0.2, 0.2, 0.2] * 4, dtype=np.float64),
    }
    spec_pq = tmp_path / "spectra_chunk.parquet"
    pd.DataFrame([
        {"molecule_id": mid, "adduct": "[M+H]+", "precursor_mz": pmz,
         "ms2_mzs": [50.0, 65.0, 77.0, 81.0, 91.0], "ms2_normalized_intensities": [0.2] * 5,
         "instrument_type": "timsTOF", "collision_energy_ev": [35.0]}
        for mid, pmz in zip(molecules, pmz_list)
    ]).to_parquet(spec_pq, index=False)

    ranked_rows = []
    for mi, mid in enumerate(molecules):
        for rk, (k, smi, sc) in enumerate([("DB_TOP1", "CCc1ccccc1", 10.0), ("DB_TOP2", "CCCc1ccccc1", 5.0), ("DB_TOP3", "CCCCc1ccccc1", 4.0)], start=1):
            ranked_rows.append({
                "molecule_id": mid, "rank": rk, "key": k, "smiles": smi, "formula_key": fk_list[mi], "formula_rank": 1,
                "score": sc, "prior": 0.0, "formula": 0.0, "spectral": sc, "fragment": 0.0, "analogue": 0.0,
                "library_cosine": float("nan"), "library_spectra": 0, "promoted": False,
                "source": "index", "simulated": float("nan"),
            })
    ranked_in = pa.Table.from_pylist(ranked_rows, schema=RANKED_SCHEMA)
    mt_in = pa.Table.from_pylist([
        {"molecule_id": mid, "isomer_status": "ok", "status": "ranked", "n_spectra": 1, "n_candidates": 3,
         "n_with_reference": 0, "n_promoted": 0, "n_guesses": 3}
        for mid in molecules
    ], schema=MOLECULE_SCHEMA)

    # Deterministic stub ens4 rankers (2 checkpoints with distinct projections) to exercise full ens4 log1p + zscore_mean path!
    class _StubRanker:
        def __init__(self, seed: int):
            rng = np.random.default_rng(seed)
            self._w = rng.normal(0.0, 0.05, size=(4096, 16)).astype(np.float32)
            self._is_cuda = False
            self.device = "cpu"

        def embed_dense(self, dense: np.ndarray, batch_size: int = 2048) -> np.ndarray:
            v = dense @ self._w
            nrm = np.linalg.norm(v, axis=1, keepdims=True)
            return (v / np.maximum(nrm, 1e-6)).astype(np.float32)

    rng_q = np.random.default_rng(42)
    q_vecs = [rng_q.normal(0.0, 1.0, size=(4, 16)).astype(np.float32) for _ in range(2)]
    q_vecs = [q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-6) for q in q_vecs]
    mcache = {"ens4_rankers": [_StubRanker(101), _StubRanker(202)], "ens4_query_vectors": q_vecs}

    mol_arr = np.repeat(np.arange(4, dtype=np.int64), 3)
    keys_arr = pa.array(["DB_TOP1", "DB_TOP2", "DB_TOP3"] * 4, pa.string())
    fk_arr = np.repeat(np.array(fk_list, dtype=np.uint64), 3)
    lib_arr = np.full(12, np.nan, dtype=np.float64)
    cfg_min = SimpleNamespace(name="synth", scorers=(), weights={}, lam=0.0, ranker={"ranker_combine": "zscore_mean"}, glacier=None)

    def _run_with_chunk(cs: int):
        return MV.apply_mass_vnp_post_stage(
            ranked=ranked_in, mt=mt_in, molecules=molecules, mol=mol_arr, keys=keys_arr,
            col={"formula_key": fk_arr}, short=np.arange(12, dtype=np.int64),
            library=lib_arr, spec=spec, spectra_path=spec_pq, cfg=cfg_min,
            opts={"mass_vnp_dir": str(vdir), "mass_vnp_mode": "k1_r2r3_t30_k25", "ranker_combine": "zscore_mean"},
            mode_reference=object(), mode_hide=None, ranker=None, combiner_v2_cfg=None,
            cv2_new_sp_short=None, per_ckpt_cos=None, raw_ranker_cos_before_flare=None,
            raw_glacier_before_iceberg=None, raw_fiora_v2_short=None, raw_fl_v1_short=None,
            raw_fl_v2_short=None, raw_ice_short=None, eff_neg_null_energy="35ev",
            keep=25, threads=1, processes=1, bdn_cache={}, model_cache=mcache,
            stage1_chunk_size=cs, log=lambda *_: None,
        )

    rk_c2, mt_c2, tel_c2 = _run_with_chunk(2)
    rk_c100, mt_c100, tel_c100 = _run_with_chunk(100)

    assert tel_c2["fast_chem_tier1_native"] is False
    assert tel_c2["fast_chem_available"] is False
    assert tel_c2["stage1_chunks"] == 2 and tel_c100["stage1_chunks"] == 1
    assert tel_c2["n_mol_errors"] == 0 and tel_c100["n_mol_errors"] == 0
    assert tel_c2["rank1_locked_verified"] is True and tel_c100["rank1_locked_verified"] is True
    assert tel_c2["stage1_candidates_total"] == tel_c100["stage1_candidates_total"] >= 4
    assert tel_c2["stage2_candidates_scored"] == tel_c100["stage2_candidates_scored"] >= 4

    df2 = rk_c2.to_pandas()
    df100 = rk_c100.to_pandas()
    assert df2.shape == df100.shape
    for col_name in df2.columns:
        if pd.api.types.is_numeric_dtype(df2[col_name]):
            va = df2[col_name].to_numpy(dtype=np.float64)
            vb = df100[col_name].to_numpy(dtype=np.float64)
            both_nan = np.isnan(va) & np.isnan(vb)
            assert bool(np.all(both_nan | (va == vb))), f"Chunk parity mismatch in {col_name}"
        else:
            assert df2[col_name].astype(str).equals(df100[col_name].astype(str)), f"Chunk parity mismatch in {col_name}"


def test_kaggle_commit_smoke_selftest_read_only_and_guards(tmp_path, monkeypatch):
    """Verify the Kaggle commit-smoke 2-mol read-only self-test:
    1. Triggers ONLY when `KAGGLE_KERNEL_RUN_TYPE` is truthy AND `n_mol <= 12` AND `eligible == 0`.
    2. Executes Stage 1 + Stage 2 cleanly, logs `commit_selftest`, and returns bit-exact unchanged `ranked` & `mt`.
    3. Does NOT trigger when `KAGGLE_KERNEL_RUN_TYPE` is unset OR when `n_mol > 12` (hidden test set)."""
    import json
    import pandas as pd
    import pyarrow as pa
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    from types import SimpleNamespace
    from clean.adducts import precursor_mz
    from pipeline import fast_chem
    from pipeline.formula import rules
    from pipeline.formula_to_isomer import structures as ST
    from pipeline.formula_to_isomer import virtual_np_grounded as VNG
    from pipeline.isomer_rank import mass_vnp as MV
    from pipeline.isomer_rank.fusion import MOLECULE_SCHEMA, RANKED_SCHEMA

    monkeypatch.setattr(fast_chem, "is_available", lambda: False)
    monkeypatch.setattr(fast_chem, "has_tier1_native", lambda: False)

    def _fk_of(m_rd) -> int:
        cnts = np.array(
            [sum(1 for a in m_rd.GetAtoms() if a.GetSymbol() == el) + (sum(a.GetTotalNumHs() for a in m_rd.GetAtoms()) if el == "H" else 0)
             for el in rules.ELEMENTS],
            dtype=np.int64,
        )
        return int(rules.pack_keys(cnts[None, :])[0])

    vdir = tmp_path / "mass_vnp_selftest"
    vdir.mkdir()
    p_smi = "Oc1ccccc1"
    q_smi = "COc1ccccc1"
    p_mol = Chem.MolFromSmiles(p_smi)
    q_mol = Chem.MolFromSmiles(q_smi)
    p_mass = float(Descriptors.ExactMolWt(p_mol))
    q_mass = float(Descriptors.ExactMolWt(q_mol))
    p_ck = ST.competition_key(p_smi)
    q_fk = _fk_of(q_mol)
    pd.DataFrame([{
        "exact_mass": p_mass, "formula_key": np.uint64(_fk_of(p_mol)),
        "ik14": p_ck, "comp_key": p_ck, "smiles": p_smi, "in_coconut": True, "in_lib": True,
    }]).to_parquet(vdir / "clean_parents.parquet", index=False)
    pmz_p = precursor_mz(p_mass, "[M+H]+")
    pmz_q = precursor_mz(q_mass, "[M+H]+")
    np.savez(
        vdir / "lib_consensus.npz",
        comp_keys=np.array([p_ck.encode("ascii")], dtype="|S14"),
        adduct_names=np.array([a.encode("ascii") for a in MV.CONSENSUS_ADDUCTS], dtype="|S16"),
        key_offsets=np.array([0, 1], dtype=np.int64),
        entry_key_idx=np.array([0], dtype=np.int32),
        entry_adduct_id=np.array([0], dtype=np.uint8),
        entry_prec_mz=np.array([pmz_p], dtype=np.float64),
        entry_n_spec=np.array([1], dtype=np.int32),
        peak_offsets=np.array([0, 5], dtype=np.int64),
        peak_mz=np.array([50.0, 65.0, 77.0, 81.0, 91.0], dtype=np.float32),
        peak_it=np.full(5, 1.0 / np.sqrt(5.0), dtype=np.float32),
    )
    (vdir / "rxn_logodds.json").write_text(json.dumps({"logodds": {r.name: 0.25 for r in VNG.CURATED_REACTIONS}}))

    def _build_all_lib_matched(n_m: int):
        mols = [f"m{i}" for i in range(n_m)]
        spec = {
            "mol": np.arange(n_m, dtype=np.int64),
            "adduct": np.array(["[M+H]+"] * n_m, dtype=object),
            "precursor_mz": np.full(n_m, pmz_q, dtype=np.float64),
            "off": np.arange(0, 5 * (n_m + 1), 5, dtype=np.int64),
            "mz": np.array([50.0, 65.0, 77.0, 81.0, 91.0] * n_m, dtype=np.float64),
            "it": np.array([0.2, 0.2, 0.2, 0.2, 0.2] * n_m, dtype=np.float64),
        }
        spec_pq = tmp_path / f"spec_st_{n_m}.parquet"
        pd.DataFrame([
            {"molecule_id": mid, "adduct": "[M+H]+", "precursor_mz": pmz_q,
             "ms2_mzs": [50.0, 65.0, 77.0, 81.0, 91.0], "ms2_normalized_intensities": [0.2] * 5,
             "instrument_type": "timsTOF", "collision_energy_ev": [35.0]}
            for mid in mols
        ]).to_parquet(spec_pq, index=False)
        rk_rows = []
        for mid in mols:
            for rk, (k, smi, sc) in enumerate([("DB_TOP1", "CCc1ccccc1", 10.0), ("DB_TOP2", "CCCc1ccccc1", 5.0)], start=1):
                rk_rows.append({
                    "molecule_id": mid, "rank": rk, "key": k, "smiles": smi, "formula_key": q_fk, "formula_rank": 1,
                    "score": sc, "prior": 0.0, "formula": 0.0, "spectral": sc, "fragment": 0.0, "analogue": 0.0,
                    "library_cosine": (0.95 if rk == 1 else float("nan")),
                    "library_spectra": (1 if rk == 1 else 0),
                    "promoted": (rk == 1), "source": "known", "simulated": float("nan"),
                })
        rk_tbl = pa.Table.from_pylist(rk_rows, schema=RANKED_SCHEMA)
        mt_tbl = pa.Table.from_pylist([
            {"molecule_id": mid, "isomer_status": "ok", "status": "ranked", "n_spectra": 1, "n_candidates": 2,
             "n_with_reference": 1, "n_promoted": 1, "n_guesses": 2}
            for mid in mols
        ], schema=MOLECULE_SCHEMA)
        mol_a = np.repeat(np.arange(n_m, dtype=np.int64), 2)
        keys_a = pa.array(["DB_TOP1", "DB_TOP2"] * n_m, pa.string())
        fk_a = np.full(2 * n_m, q_fk, dtype=np.uint64)
        lib_a = np.array([0.95, np.nan] * n_m, dtype=np.float64)
        return mols, spec, spec_pq, rk_tbl, mt_tbl, mol_a, keys_a, fk_a, lib_a

    cfg_min = SimpleNamespace(name="synth", scorers=(), weights={}, lam=0.0, ranker=None, glacier=None)

    def _call(n_m: int):
        mols, spec, spec_pq, rk_tbl, mt_tbl, mol_a, keys_a, fk_a, lib_a = _build_all_lib_matched(n_m)
        out_rk, out_mt, tel = MV.apply_mass_vnp_post_stage(
            ranked=rk_tbl, mt=mt_tbl, molecules=mols, mol=mol_a, keys=keys_a,
            col={"formula_key": fk_a}, short=np.arange(2 * n_m, dtype=np.int64),
            library=lib_a, spec=spec, spectra_path=spec_pq, cfg=cfg_min,
            opts={"mass_vnp_dir": str(vdir), "mass_vnp_mode": "k1_r2r3_t30_k25"},
            mode_reference=object(), mode_hide=None, ranker=None, combiner_v2_cfg=None,
            cv2_new_sp_short=None, per_ckpt_cos=None, raw_ranker_cos_before_flare=None,
            raw_glacier_before_iceberg=None, raw_fiora_v2_short=None, raw_fl_v1_short=None,
            raw_fl_v2_short=None, raw_ice_short=None, eff_neg_null_energy="35ev",
            keep=25, threads=1, processes=1, bdn_cache={}, model_cache={}, log=lambda *_: None,
        )
        return rk_tbl, mt_tbl, out_rk, out_mt, tel

    # Case 1: KAGGLE_KERNEL_RUN_TYPE="Batch" + n_mol=4 <= 12 + eligible==0 -> TRIGGERS read-only 2-mol self-test!
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Batch")
    rk_in, mt_in, rk_out, mt_out, tel_k = _call(4)
    assert rk_out is rk_in and mt_out is mt_in  # 100% unchanged original tables!
    assert tel_k["molecules_eligible"] == 0 and tel_k["total_inserted"] == 0
    assert "commit_selftest" in tel_k
    cs = tel_k["commit_selftest"]
    assert cs["triggered"] is True
    assert cs["kaggle_run_type"] == "Batch"
    assert cs["selftest_mol_indices"] == [0, 1]
    assert cs["fast_chem_tier1_native"] is False
    assert cs["stage1_candidates_total"] >= 2
    assert cs["stage2_candidates_scored"] >= 2
    assert cs["n_mol_errors"] == 0
    assert cs["rank1_locked_verified"] is True
    assert cs["output_discarded_unchanged"] is True

    # Case 2: KAGGLE_KERNEL_RUN_TYPE unset -> does NOT trigger!
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    _, _, _, _, tel_local = _call(4)
    assert "commit_selftest" not in tel_local

    # Case 3: KAGGLE_KERNEL_RUN_TYPE="Batch" but n_mol=13 > 12 (hidden test) -> does NOT trigger!
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Batch")
    _, _, _, _, tel_big = _call(13)
    assert "commit_selftest" not in tel_big







