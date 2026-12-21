"""Unit tests for Top-K Differential Peak Duel (pipeline/isomer_rank/diff_duel.py)."""
from __future__ import annotations

import time

import numpy as np
import pytest

from pipeline.isomer_rank.diff_duel import (
    BELOW_PRECURSOR,
    DuelConfig,
    align_spectrum_candidates,
    duel_matrices_for_aligned,
    explain_pair_duel,
    pairwise_duel,
    score_molecule_duels,
)
from pipeline.isomer_rank.simulated import cosine as glacier_cosine, entropy_similarity as glacier_entropy


ALL_CONFIGS = [
    DuelConfig(norm="sqrt_l2", contrast="linear", miss_mode="l2", neg_weight=0.5, idf_mode="none", tau=0.0),
    DuelConfig(norm="sqrt_l2", contrast="linear", miss_mode="l1", neg_weight=0.5, idf_mode="log_df", tau=0.0),
    DuelConfig(norm="sqrt_l2", contrast="linear", miss_mode="l2", neg_weight=1.0, idf_mode="inv_mean", tau=0.02),
    DuelConfig(norm="entropy", contrast="entropy", miss_mode="l1", neg_weight=0.5, idf_mode="none", tau=0.0),
    DuelConfig(norm="entropy", contrast="entropy", miss_mode="l1", neg_weight=0.5, idf_mode="log_df", tau=0.0),
    DuelConfig(norm="entropy", contrast="entropy", miss_mode="l1", neg_weight=0.5, idf_mode="inv_mean", tau=0.05),
    DuelConfig(norm="l1", contrast="linear", miss_mode="l1", neg_weight=0.5, idf_mode="smooth_log_df", tau=0.02),
    DuelConfig(norm="max_sqrt", contrast="linear", miss_mode="l2", neg_weight=0.5, idf_mode="none", tau=0.0),
    DuelConfig(norm="unnorm", contrast="linear", miss_mode="l1", neg_weight=1.0, idf_mode="none", tau=0.0),
]


def _make_random_spec(rng: np.random.Generator, n: int, lo: float = 60.0, hi: float = 350.0) -> tuple[np.ndarray, np.ndarray]:
    mz = np.sort(rng.uniform(lo, hi, size=n))
    it = rng.exponential(scale=0.3, size=n) + 0.01
    return mz, it


@pytest.mark.parametrize("cfg", ALL_CONFIGS)
def test_exact_antisymmetry_and_zero_diagonal(cfg: DuelConfig):
    """M(A, B) == -M(B, A), M(A, A) == 0, and permutation of candidates preserves scores."""
    rng = np.random.default_rng(42)
    qmz, qit = _make_random_spec(rng, 25)
    k_cnt = 7
    sims = [_make_random_spec(rng, int(rng.integers(10, 35))) for _ in range(k_cnt)]
    # Add some near-identical peak m/z values across candidates to stress tie-breaking
    shared_mz = np.array([105.0340, 153.0188, 205.0501])
    for i in range(k_cnt):
        m, it = sims[i]
        sims[i] = (
            np.concatenate([m, shared_mz + rng.uniform(-0.003, 0.003, size=3)]),
            np.concatenate([it, np.array([0.8, 0.5, 0.5])]),
        )

    al = align_spectrum_candidates(qmz, qit, sims, cut=400.0, norm=cfg.norm)
    m_pos, m_neg, d_tot = duel_matrices_for_aligned(al, cfg)

    assert np.all(np.diag(m_pos) == 0.0)
    assert np.all(np.diag(m_neg) == 0.0)
    assert np.all(np.diag(d_tot) == 0.0)
    assert np.allclose(m_pos, -m_pos.T, atol=0.0, rtol=0.0)
    assert np.allclose(m_neg, -m_neg.T, atol=0.0, rtol=0.0)
    assert np.allclose(d_tot, d_tot.T, atol=0.0, rtol=0.0)
    assert np.all(d_tot >= 0.0)

    # Permute candidates and verify exact permutation equivariance (proving alignment has zero index bias!)
    perm = np.array([4, 1, 6, 0, 5, 2, 3])
    sims_p = [sims[i] for i in perm]
    al_p = align_spectrum_candidates(qmz, qit, sims_p, cut=400.0, norm=cfg.norm)
    mp_p, mn_p, dt_p = duel_matrices_for_aligned(al_p, cfg)
    assert np.allclose(mp_p, m_pos[np.ix_(perm, perm)], atol=1e-12)
    assert np.allclose(mn_p, m_neg[np.ix_(perm, perm)], atol=1e-12)
    assert np.allclose(dt_p, d_tot[np.ix_(perm, perm)], atol=1e-12)

    # Also test pairwise_duel(A, B) == -pairwise_duel(B, A)
    ab = pairwise_duel(qmz, qit, sims[0][0], sims[0][1], sims[1][0], sims[1][1], cfg=cfg, apply_query_filter=False)
    ba = pairwise_duel(qmz, qit, sims[1][0], sims[1][1], sims[0][0], sims[0][1], cfg=cfg, apply_query_filter=False)
    assert ab["pos_margin"] == pytest.approx(-ba["pos_margin"], abs=1e-13)
    assert ab["neg_margin"] == pytest.approx(-ba["neg_margin"], abs=1e-13)
    assert ab["net_margin"] == pytest.approx(-ba["net_margin"], abs=1e-13)
    assert ab["norm_margin"] == pytest.approx(-ba["norm_margin"], abs=1e-13)
    assert ab["disagreement"] == pytest.approx(ba["disagreement"], abs=1e-13)


def test_shared_scaffold_invariance_and_diagnostic_decision():
    """Adding 20 identical shared peaks to both A and B leaves unnormalized & max_sqrt
    differential margins bit-for-bit unchanged and cleanly lets the 1 diagnostic peak decide A > B."""
    # Query has 20 shared scaffold peaks + 1 diagnostic peak at m/z 175.050 (small intensity 0.05)
    shared_mz = np.linspace(80.0, 270.0, 20)
    shared_it = np.full(20, 1.0)
    diag_mz = np.array([175.050])

    qmz = np.concatenate([shared_mz, diag_mz])
    qit = np.concatenate([shared_it, np.array([0.05])])

    # Base case without the 20 shared peaks (just one common anchor peak at 300.0 + diagnostic peak for A)
    base_a_mz = np.array([175.050, 300.0])
    base_a_it = np.array([0.5, 1.0])
    base_b_mz = np.array([300.0])
    base_b_it = np.array([1.0])

    # With 20 shared scaffold peaks added identically to both A and B
    scaf_a_mz = np.concatenate([shared_mz, base_a_mz])
    scaf_a_it = np.concatenate([shared_it, base_a_it])
    scaf_b_mz = np.concatenate([shared_mz, base_b_mz])
    scaf_b_it = np.concatenate([shared_it, base_b_it])

    # 1. Exact bit-for-bit invariance under unnorm and max_sqrt
    for norm in ("unnorm", "max_sqrt"):
        cfg = DuelConfig(norm=norm, contrast="linear", miss_mode="l1", neg_weight=0.5, idf_mode="none", tau=0.0)
        r_base = pairwise_duel(
            np.array([175.050, 300.0]), np.array([0.05, 1.0]),
            base_a_mz, base_a_it, base_b_mz, base_b_it, cfg=cfg, apply_query_filter=False,
        )
        r_scaf = pairwise_duel(
            np.concatenate([qmz, [300.0]]), np.concatenate([qit, [1.0]]),
            scaf_a_mz, scaf_a_it, scaf_b_mz, scaf_b_it, cfg=cfg, apply_query_filter=False,
        )
        assert r_base["pos_margin"] > 0.0
        assert r_scaf["pos_margin"] == pytest.approx(r_base["pos_margin"], abs=1e-13)
        assert r_scaf["net_margin"] == pytest.approx(r_base["net_margin"], abs=1e-13)
        assert r_scaf["norm_margin"] == pytest.approx(r_base["norm_margin"], abs=1e-13)

    # 2. Demonstrate that global sqrt_l2 cosine ACTUALLY FAILS here (picks B due to L2 norm dilution),
    # while hard-threshold disagreement duel (tau=0.02) and IDF duel cleanly decide A > B!
    qmz_full = np.concatenate([qmz, [300.0]])
    qit_full = np.concatenate([qit, [1.0]])
    o = np.argsort(qmz_full)
    qmz_full, qit_full = qmz_full[o], qit_full[o]
    qw_l2 = np.sqrt(qit_full) / np.linalg.norm(np.sqrt(qit_full))
    oa, ob = np.argsort(scaf_a_mz), np.argsort(scaf_b_mz)
    cos_a = glacier_cosine(400.0, qmz_full, qw_l2, scaf_a_mz[oa], scaf_a_it[oa])
    cos_b = glacier_cosine(400.0, qmz_full, qw_l2, scaf_b_mz[ob], scaf_b_it[ob])
    assert cos_a < cos_b  # global L2 cosine fails on small diagnostic peak!

    # Hard-filtered disagreement strips the tiny norm-dilution drift on all 20 shared peaks -> A strictly beats B!
    cfg_tau = DuelConfig(norm="sqrt_l2", contrast="linear", miss_mode="l2", neg_weight=0.5, idf_mode="none", tau=0.02)
    r_tau = pairwise_duel(qmz_full, qit_full, scaf_a_mz, scaf_a_it, scaf_b_mz, scaf_b_it, cfg=cfg_tau, apply_query_filter=False)
    assert r_tau["pos_margin"] > 0.0
    assert r_tau["net_margin"] > 0.0

    # IDF weighting (log_df) zeroes all 21 shared peaks across both isomers -> A strictly beats B!
    cfg_idf = DuelConfig(norm="sqrt_l2", contrast="linear", miss_mode="l2", neg_weight=0.5, idf_mode="log_df", tau=0.0)
    r_idf = pairwise_duel(qmz_full, qit_full, scaf_a_mz, scaf_a_it, scaf_b_mz, scaf_b_it, cfg=cfg_idf, apply_query_filter=False)
    assert r_idf["pos_margin"] > 0.0
    assert r_idf["net_margin"] > 0.0


def test_missing_peak_negative_evidence():
    """When A and B match the exact same query peaks, but B predicts a huge missing peak
    absent from the query, A strictly beats B via missing-peak negative evidence."""
    qmz = np.array([100.0, 150.0, 200.0])
    qit = np.array([1.0, 0.6, 0.4])

    sim_a_mz = np.array([100.0, 150.0, 200.0])
    sim_a_it = np.array([1.0, 0.6, 0.4])

    # B has the exact same matched peaks PLUS a huge hallucinated peak at m/z 240.0
    sim_b_mz = np.array([100.0, 150.0, 200.0, 240.0])
    sim_b_it = np.array([1.0, 0.6, 0.4, 2.0])

    for norm, contrast, miss in [
        ("entropy", "entropy", "l1"),
        ("sqrt_l2", "linear", "l2"),
        ("sqrt_l2", "linear", "l1"),
        ("max_sqrt", "linear", "l1"),
        ("unnorm", "linear", "l1"),
    ]:
        cfg = DuelConfig(norm=norm, contrast=contrast, miss_mode=miss, neg_weight=0.5, idf_mode="none", tau=0.0)
        res = pairwise_duel(qmz, qit, sim_a_mz, sim_a_it, sim_b_mz, sim_b_it, cfg=cfg, apply_query_filter=False)
        assert res["neg_margin"] > 0.0, f"failed neg_margin for {norm}/{miss}"
        assert res["net_margin"] > 0.0, f"failed net_margin for {norm}/{miss}"

    # Verify pure missing-peak separation (equal base peak 1.0, extra missing peak 0.9 at 240.0 -> pos_margin == 0.0)
    sim_b2_it = np.array([1.0, 0.6, 0.4, 0.9])
    for norm in ("max_sqrt", "unnorm"):
        cfg = DuelConfig(norm=norm, contrast="linear", miss_mode="l1", neg_weight=0.5)
        r_pure = pairwise_duel(qmz, qit, sim_a_mz, sim_a_it, sim_b_mz, sim_b2_it, cfg=cfg, apply_query_filter=False)
        assert r_pure["pos_margin"] == pytest.approx(0.0, abs=1e-13)
        assert r_pure["neg_margin"] > 0.0
        assert r_pure["net_margin"] > 0.0
        al = align_spectrum_candidates(qmz, qit, [(sim_a_mz, sim_a_it), (sim_b_mz, sim_b2_it)], cut=300.0, norm=norm)
        top_p = explain_pair_duel(al, 0, 1, cfg, top_n=3)
        assert len(top_p) == 1
        assert top_p[0]["mz"] == pytest.approx(240.0, abs=1e-4)
        assert top_p[0]["kind"] == "sim_missing"
        assert top_p[0]["contrib"] > 0.0


def test_tolerance_15ppm_and_precursor_masking():
    """Exact max(0.01 Da, 15 ppm) matching and BELOW_PRECURSOR masking."""
    # Above m/z 666.7, 15 ppm > 0.01 Da: at m/z = 1000.0, 15 ppm = 0.015 Da!
    # A matches at +0.013 Da (inside 15 ppm, outside 0.01 Da); B is at +0.018 Da (outside 15 ppm).
    # Also include an intact precursor peak at 1050.0 (precursor_mz = 1050.5 -> cut = 1049.0)
    # where B matches the precursor peak strongly — precursor masking MUST strip it!
    qmz = np.array([1000.0, 1050.0])
    qit = np.array([0.5, 1.0])
    sim_a_mz = np.array([1000.013])
    sim_a_it = np.array([0.8])
    sim_b_mz = np.array([1000.018, 1050.0])
    sim_b_it = np.array([0.8, 1.0])

    cfg = DuelConfig(norm="entropy", contrast="entropy", miss_mode="l1", neg_weight=0.5)
    res = pairwise_duel(
        qmz, qit, sim_a_mz, sim_a_it, sim_b_mz, sim_b_it,
        cfg=cfg, precursor_mz=1050.5, apply_query_filter=True,
    )
    assert res["pos_margin"] > 0.0  # A matched at 13 ppm; B missed at 18 ppm and precursor peak was stripped!
    assert res["net_margin"] > 0.0

    # At low m/z (200.0), tol = max(0.01, 0.003) = 0.01 Da: +0.009 matches, +0.012 misses
    r_lo = pairwise_duel(
        np.array([200.0]), np.array([1.0]),
        np.array([200.009]), np.array([1.0]),
        np.array([200.012]), np.array([1.0]),
        cfg=cfg, precursor_mz=250.0, apply_query_filter=False,
    )
    assert r_lo["pos_margin"] > 0.0
    assert r_lo["net_margin"] > 0.0


def test_multi_spectrum_empty_sim_and_same_formula_tournament():
    """Multi-spectrum (pos + neg) aggregation, graceful empty-sim handling (empty sim never beats
    a simulated match), exact GLACIER cosine/entropy diagnostic parity, and same-formula restriction."""
    # Query has 1 pos spectrum ([M+H]+ 35 eV) and 1 neg spectrum ([M-H]- 35 eV)
    qmz_p = np.array([110.0, 165.0, 210.0])
    qit_p = np.array([0.5, 0.3, 0.2])
    qw_p = np.sqrt(qit_p) / np.linalg.norm(np.sqrt(qit_p))

    qmz_n = np.array([108.0, 163.0])
    qit_n = np.array([0.6, 0.4])
    qw_n = np.sqrt(qit_n) / np.linalg.norm(np.sqrt(qit_n))

    routed_spectra = [
        (300.0, qmz_p, qw_p, 0.0, "H", ((35.0, 1.0),), None, None),
        (300.0, qmz_n, qw_n, 0.0, "N", ((35.0, 1.0),), "[M-H]-", "timsTOF"),
    ]

    # 4 candidates:
    # c0 (formula 1): great match pos + neg
    # c1 (formula 1): mediocre match + hallucinated peaks
    # c2 (formula 1): EMPTY simulation (must NOT beat c0 or c1 via zero missing peaks!)
    # c3 (formula 2): lone candidate of formula 2 (same_formula_opponents == 0 -> margin 0.0, win_rate 0.5)
    smis = ["C0", "C1", "C2", "C3"]
    fkeys = np.array([1, 1, 1, 2], dtype=np.uint64)
    pos_sims = {
        35.0: {
            "C0": (np.array([110.0, 165.0, 210.0]), np.array([0.5, 0.3, 0.2])),
            "C1": (np.array([110.0, 250.0, 260.0]), np.array([0.3, 0.9, 0.8])),
            "C2": (np.zeros(0), np.zeros(0)),
            "C3": (np.array([165.0, 280.0]), np.array([0.4, 0.6])),
        }
    }
    neg_sims_by_key = {
        ("[M-H]-", 35.0, "timsTOF"): {
            "C0": (np.array([108.0, 163.0]), np.array([0.6, 0.4])),
            "C1": (np.array([108.0, 240.0]), np.array([0.3, 0.7])),
            "C2": (np.zeros(0), np.zeros(0)),
            "C3": (np.array([163.0]), np.array([0.4])),
        }
    }

    cfgs = {
        "ent_duel": DuelConfig(norm="entropy", contrast="entropy", miss_mode="l1", neg_weight=0.5, idf_mode="inv_mean"),
        "l2_duel": DuelConfig(norm="sqrt_l2", contrast="linear", miss_mode="l2", neg_weight=0.5, idf_mode="none"),
    }
    res = score_molecule_duels(
        routed_spectra, smis, pos_sims, cfgs,
        neg_sims_by_key=neg_sims_by_key, formula_keys=fkeys, compute_diagnostics=True,
    )

    ent = res["ent_duel"]
    assert ent["net_duel_margin"][0] > ent["net_duel_margin"][1] > ent["net_duel_margin"][2]
    assert ent["win_rate"][0] == pytest.approx(1.0)
    # Empty simulation C2 must lose to C0 and C1 even with missing-peak penalty active!
    assert ent["same_formula_net_margin"][0] > ent["same_formula_net_margin"][1] > ent["same_formula_net_margin"][2]
    # C3 is alone in formula 2 -> 0 same-formula opponents, neutral 0.0 margin and 0.5 win_rate
    assert ent["same_formula_opponents"][3] == 0
    assert ent["same_formula_net_margin"][3] == 0.0
    assert ent["same_formula_win_rate"][3] == 0.5
    assert ent["same_formula_opponents"][0] == 2

    # Verify diagnostics match simulated.py's exact glacier_cosine and glacier_entropy!
    diag = res["_diagnostics"]
    for idx, smi in enumerate(smis):
        exp_cos = 0.5 * (
            glacier_cosine(300.0, qmz_p, qw_p, *pos_sims[35.0][smi])
            + glacier_cosine(300.0, qmz_n, qw_n, *neg_sims_by_key[("[M-H]-", 35.0, "timsTOF")][smi])
        )
        exp_ent = 0.5 * (
            glacier_entropy(300.0, qmz_p, qw_p, *pos_sims[35.0][smi])
            + glacier_entropy(300.0, qmz_n, qw_n, *neg_sims_by_key[("[M-H]-", 35.0, "timsTOF")][smi])
        )
        assert diag["glacier_cosine"][idx] == pytest.approx(exp_cos, abs=1e-12)
        assert diag["glacier_entropy"][idx] == pytest.approx(exp_ent, abs=1e-12)
        assert diag["glacier_hybrid"][idx] == pytest.approx(0.5 * (exp_cos + exp_ent), abs=1e-12)

    assert diag["fwd_explained_intensity"][0] == pytest.approx(1.0)
    assert diag["rev_missing_intensity"][0] == pytest.approx(0.0)
    assert diag["rev_missing_intensity"][2] == pytest.approx(1.0)

    # Empty routed_spectra graceful handling
    empty = score_molecule_duels([], smis, pos_sims, cfgs, formula_keys=fkeys)
    assert np.all(empty["ent_duel"]["net_duel_margin"] == 0.0)


def test_speed_400_molecules_top15():
    """Verify top-15 tournament on 400 molecules runs in seconds on CPU."""
    rng = np.random.default_rng(123)
    k_cnt = 15
    # Pre-generate 600 simulated spectra and 400 query spectra (40 peaks query, 80 peaks sim)
    pool_smis = [f"S{i}" for i in range(600)]
    pos_sims = {35.0: {s: _make_random_spec(rng, 80, 60.0, 500.0) for s in pool_smis}}
    cfgs = {
        "ent_idf": DuelConfig(norm="entropy", contrast="entropy", miss_mode="l1", neg_weight=0.5, idf_mode="inv_mean"),
    }
    fkeys = np.ones(k_cnt, dtype=np.uint64)
    # Warm up Numba JIT once
    qmz0, qit0 = _make_random_spec(rng, 40, 60.0, 500.0)
    qw0 = np.sqrt(qit0) / np.linalg.norm(np.sqrt(qit0))
    spec0 = [(550.0, qmz0, qw0, 0.0, "H", ((35.0, 1.0),), None, None)]
    score_molecule_duels(spec0, pool_smis[:k_cnt], pos_sims, cfgs, formula_keys=fkeys, compute_diagnostics=True)

    # Time 400 molecules x 2 spectra x top-15
    t0 = time.perf_counter()
    for m in range(400):
        qmz1, qit1 = _make_random_spec(rng, 40, 60.0, 500.0)
        qw1 = np.sqrt(qit1) / np.linalg.norm(np.sqrt(qit1))
        qmz2, qit2 = _make_random_spec(rng, 40, 60.0, 500.0)
        qw2 = np.sqrt(qit2) / np.linalg.norm(np.sqrt(qit2))
        specs = [
            (550.0, qmz1, qw1, 0.0, "H", ((35.0, 1.0),), None, None),
            (550.0, qmz2, qw2, 0.0, "H", ((35.0, 1.0),), None, None),
        ]
        start = (m * 7) % (len(pool_smis) - k_cnt)
        smis_k = pool_smis[start:start + k_cnt]
        out = score_molecule_duels(specs, smis_k, pos_sims, cfgs, formula_keys=fkeys, compute_diagnostics=True)
        assert out["ent_idf"]["net_duel_margin"].shape == (k_cnt,)
    elapsed = time.perf_counter() - t0
    assert elapsed < 10.0, f"400 molecules top-15 took too long: {elapsed:.2f}s"
