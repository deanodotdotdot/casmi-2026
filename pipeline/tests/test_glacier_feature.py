"""The pure functions of pipeline/results/simulated_feature/scripts/glacier_feature.py: which query spectra are compared
with GLACIER's simulation and how, the re-ranking, the runner's assembly and the fit of c. No model and no real data."""
import numpy as np
import pytest

from pipeline.results.simulated_feature.scripts import glacier_feature as gf

PROTON = 1.007276
MZ = np.array([95.05, 123.04, 151.04, 179.03, 207.07])
IT = np.array([0.2, 1.0, 0.5, 0.3, 0.1])


def test_a_protonated_spectrum_equal_to_the_simulation_has_cosine_1():
    sp = gf.comparable(MZ, IT, 250.0, "[M+H]+")
    assert sp is not None and sp[3] == 0.0
    assert gf.candidate_cosine([sp], MZ, IT) == pytest.approx(1.0)


def test_a_negative_spectrum_is_compared_with_the_simulation_moved_by_two_protons():
    sp = gf.comparable(MZ - 2 * PROTON, IT, 250.0 - 2 * PROTON, "[M-H]-")
    assert sp is not None and sp[3] == pytest.approx(-2 * PROTON)
    assert gf.candidate_cosine([sp], MZ, IT) == pytest.approx(1.0)  # the [M+H]+ simulation, moved
    assert gf.candidate_cosine([sp], MZ + 5.0, IT) == 0.0


def test_sodium_and_potassium_spectra_are_not_compared():
    assert gf.comparable(MZ, IT, 250.0, "[M+Na]+") is None
    assert gf.comparable(MZ, IT, 250.0, "[M+K]+") is None


def test_peaks_at_or_above_the_cut_are_left_out():
    sp = gf.comparable(MZ, IT, 180.0, "[M+H]+")  # cut 178.5: 179.03 and 207.07 are left out of both sides
    assert gf.candidate_cosine([sp], MZ[:3], IT[:3]) == pytest.approx(1.0)


def test_an_empty_simulation_has_cosine_0_and_the_mean_is_over_spectra():
    a = gf.comparable(MZ, IT, 250.0, "[M+H]+")
    assert gf.candidate_cosine([a], [], []) == 0.0
    b = gf.comparable(MZ + 3.0, IT, 253.0, "[M+H]+")
    assert gf.candidate_cosine([a, b], MZ, IT) == pytest.approx(0.5)


def test_rerank_with_c_0_or_without_a_cosine_keeps_tier_1s_order():
    mol = np.array([0, 0, 0, 1, 1])
    rank = np.array([1, 2, 3, 1, 2])
    score = np.array([3.0, 2.0, 1.0, 5.0, 4.0])
    cos = np.array([0.1, 0.9, 0.5, np.nan, np.nan])
    assert gf.rerank(mol, rank, score, cos, 0.0).tolist() == [0, 1, 2, 3, 4]
    assert gf.rerank(mol, rank, score, cos, 10.0).tolist() == [1, 2, 0, 3, 4]  # molecule 1 has no cosine: unchanged
    assert gf.rerank(mol, rank, score, cos, np.array([10.0, 10.0, 10.0, 0.0, 0.0])).tolist() == [1, 2, 0, 3, 4]


def test_rerank_breaks_a_tie_by_tier_1s_rank():
    assert gf.rerank([0, 0], [1, 2], [2.0, 1.0], [0.0, 0.1], 10.0).tolist() == [0, 1]


def test_assemble_puts_the_promoted_candidates_first():
    t1 = {"m": ["a", "b", "c"], "n": ["x", "y"]}
    out = gf.assemble(t1, {"m": ["c", "z"]})
    assert out == {"m": ["c", "z", "a", "b"], "n": ["x", "y"]}


def test_log_prob_answer_is_a_softmax():
    lp = gf.log_prob_answer([0, 0, 1, 1], [0.0, 0.0, 1.0, 0.0], [0, 0, 0, 0], [True, False, False, True], 0.0, 2)
    assert np.exp(lp).tolist() == pytest.approx([0.5, 1 / (1 + np.e)])


def test_fit_c_is_positive_when_the_cosine_favours_the_answer_and_near_0_when_it_says_nothing():
    rng = np.random.default_rng(0)
    n, k = 300, 20
    mol = np.repeat(np.arange(n), k)
    score = rng.normal(size=n * k)
    ans = np.zeros(n * k, bool)
    ans[::k] = True
    informative = np.clip(rng.normal(0.3, 0.1, n * k) + 0.3 * ans, 0, 1)
    noise = np.clip(rng.normal(0.3, 0.1, n * k), 0, 1)
    up = gf.fit_c(mol, score, informative, ans, n)
    flat = gf.fit_c(mol, score, noise, ans, n)
    assert up["c"] > 3 and up["mean_log_prob_at_c"] > up["mean_log_prob_at_0"] and not up["at_bound"]
    assert abs(flat["c"]) < 3


def test_the_shipped_comparison_is_the_experiment_s():
    """pipeline/isomer_rank/simulated.py (shipped in code.zip) computes the experiment's values: its copy of the
    archive's comparison against the experiment's (pipeline/results/fiora/scripts/fiora_check.py), on random spectra of
    every adduct."""
    from pipeline.isomer_rank import simulated as SIM
    rng = np.random.default_rng(1)
    for adduct in ("[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-", "[M+Na]+", "[M+K]+"):
        for _ in range(20):
            n = int(rng.integers(1, 120))
            mz, it = rng.uniform(50, 400, n), rng.uniform(0, 1, n)
            prec = float(rng.uniform(150, 450))
            a, b = gf.comparable(mz, it, prec, adduct), SIM.comparable(mz, it, prec, adduct)
            assert (a is None) == (b is None)
            if a is None:
                continue
            assert a[0] == b[0] and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2]) and a[3] == b[3]
            sim_mz = np.sort(np.r_[rng.choice(mz, min(n, 30)) + rng.normal(0, 0.004, min(n, 30)), rng.uniform(50, 400, 200)])
            sim_it = rng.uniform(0, 1, len(sim_mz))
            assert gf.candidate_cosine([a], sim_mz, sim_it) == SIM.candidate_cosine([b], sim_mz, sim_it)
