"""predict/fragments.py: the fragment masses of small molecules computed by hand (ethanol, propanol with nested pairs
of acyclic cuts, toluene, cyclohexane, a fused ring, a ring with a substituent, the size limit), the ions and the
matching tolerance, the per-molecule features and the cache's round trip."""
import numpy as np
import pytest

from clean.adducts import PROTON
from predict import fragments as F

C, O, N = 12.0, 15.99491461957, 14.00307400443
H = F.H_ATOM


def mass(c=0, h=0, o=0, n=0) -> float:
    return c * C + h * H + o * O + n * N


def expected(*formulas) -> np.ndarray:
    return np.unique(np.array([mass(**f) for f in formulas], np.float32)).astype(np.float64)


def test_ethanol():
    # CCO: zero cuts C2H6O; C-C cut: CH3 (one heavy atom, dropped) + CH2OH; C-O cut: C2H5 + OH (dropped); the pair: three
    # single heavy atoms, all dropped
    got = F.fragment_masses("CCO")
    np.testing.assert_allclose(got, expected(dict(c=2, h=6, o=1), dict(c=1, h=3, o=1), dict(c=2, h=5)), atol=1e-6)


def test_propanol_nested_pairs():
    # CCCO: singles C2H5O, C2H5 + CH3O, C3H7; pairs (C1C2, C2C3) -> CH3O; (C1C2, C3O) -> C2H4; (C2C3, C3O) -> C2H5
    got = F.fragment_masses("CCCO")
    want = expected(dict(c=3, h=8, o=1), dict(c=2, h=5, o=1), dict(c=2, h=5), dict(c=1, h=3, o=1), dict(c=3, h=7), dict(c=2, h=4))
    np.testing.assert_allclose(got, want, atol=1e-6)


def test_toluene_keeps_the_aromatic_ring():
    # the methyl bond is the only cuttable one: C7H8 and C6H5 (CH3 dropped); aromatic bonds are never cut
    got = F.fragment_masses("Cc1ccccc1")
    np.testing.assert_allclose(got, expected(dict(c=7, h=8), dict(c=6, h=5)), atol=1e-6)


def test_cyclohexane_ring_pairs():
    # two cuts of a six-ring leave arcs of 1 + 5, 2 + 4 or 3 + 3 carbons (CH2 dropped)
    got = F.fragment_masses("C1CCCCC1")
    want = expected(dict(c=6, h=12), dict(c=5, h=10), dict(c=4, h=8), dict(c=3, h=6), dict(c=2, h=4))
    np.testing.assert_allclose(got, want, atol=1e-6)


def test_ring_with_substituent():
    # cyclopropanol OC1CC1: the C-O bond alone gives C3H5 (+ OH, dropped); a ring pair isolating a CH2 (dropped) leaves
    # CH(OH)-CH2, C2H4O; the pair at the carbinol carbon leaves CH(OH), CH2O, and CH2-CH2, C2H4
    got = F.fragment_masses("OC1CC1")
    want = expected(dict(c=3, h=6, o=1), dict(c=3, h=5), dict(c=1, h=2, o=1), dict(c=2, h=4), dict(c=2, h=4, o=1))
    np.testing.assert_allclose(got, want, atol=1e-6)


def test_fused_ring_pair_that_does_not_disconnect():
    # bicyclo[1.1.0]butane C1C2CC12 (atoms CH2, CH, CH2, CH; the CH-CH bond is shared by both rings): a pair with the
    # shared bond leaves the graph connected (nothing new); the pair of a ring's two other bonds isolates its CH2
    # (dropped) and leaves C3H4. So only C4H6 and C3H4
    got = F.fragment_masses("C1C2CC12")
    np.testing.assert_allclose(got, expected(dict(c=4, h=6), dict(c=3, h=4)), atol=1e-6)


def test_large_molecules_get_single_cuts_only():
    long = "C" * 70 + "O"  # 71 heavy atoms: no pairs, so no fragment lacks both ends
    got = F.fragment_masses(long)
    # singles of a linear chain: every prefix and suffix; a pair would give inner pieces of 2..68 carbons without O,
    # which are already prefixes; the inner pieces with O are suffixes. So count: zero cut + 69 + 70 - dropped
    n_frag = len(got)
    assert n_frag == len(np.unique(np.array([mass(c=i, h=2 * i + 1) for i in range(2, 71)] + [mass(c=i, h=2 * i + 1, o=1) for i in range(1, 70)]
                                             + [mass(c=70, h=142, o=1)], np.float32)))
    short = F.fragment_masses("C" * 10 + "O")
    assert any(np.isclose(short, np.float32(mass(c=4, h=8)), atol=1e-6))  # an inner piece: a pair of cuts


def test_unparsable():
    assert F.fragment_masses("not a smiles") is None
    assert np.isnan(F.candidate_features(None, [(np.array([30.0]), np.array([1.0]), True)])).all()


def test_matching_ions_and_tolerance():
    frags = F.fragment_masses("CCO")
    ch2oh = mass(c=1, h=3, o=1)
    pos = ch2oh + PROTON  # [CH2OH + H]+
    # a matched peak, a peak at k = -2, a peak 0.009 Da off (matched), one 0.011 Da off (not), one far away
    mz = np.array([pos - 2 * H, pos, pos + 0.009, ch2oh + PROTON + 3.5, 200.0])
    it = np.array([0.25, 1.0, 0.04, 0.36, 0.09])
    s = F.spectrum_shares(frags, [(mz, it, True)])[0]
    w = np.sqrt(it)
    np.testing.assert_allclose(s, [(w[0] + w[1] + w[2]) / w.sum(), 3 / 5])
    off = np.array([pos + 0.011])
    assert F.spectrum_shares(frags, [(off, np.array([1.0]), True)])[0, 1] == 0.0
    # negative mode: [CH2OH - H]- with k = -2 lies below every positive ion (2 PROTON and 2 H_ATOM differ by 1 mDa, so
    # the two polarities differ only at the ends of the -2..+2 range)
    neg = ch2oh - PROTON - 2 * H
    assert F.spectrum_shares(frags, [(np.array([neg]), np.array([1.0]), False)])[0, 1] == 1.0
    assert F.spectrum_shares(frags, [(np.array([neg]), np.array([1.0]), True)])[0, 1] == 0.0
    # at high mass the 20 ppm side applies: 0.015 Da at 1,000 Da is inside 20 ppm (0.02 Da)
    big = F.fragment_masses("C" * 69 + "O")
    top = big.max() + PROTON
    assert F.spectrum_shares(big, [(np.array([top + 0.015]), np.array([1.0]), True)])[0, 1] == 1.0
    assert F.spectrum_shares(big, [(np.array([top + 0.025]), np.array([1.0]), True)])[0, 1] == 0.0


def test_the_molecule_features():
    frags = F.fragment_masses("CCO")
    pos = mass(c=1, h=3, o=1) + PROTON
    one = (np.array([pos, 300.0]), np.array([1.0, 1.0]), True)
    two = (np.array([pos]), np.array([4.0]), True)
    empty = (np.zeros(0), np.zeros(0), True)
    f = F.candidate_features(frags, [one, two, empty, None])
    np.testing.assert_allclose(f, [(0.5 + 1.0) / 2, 1.0, (0.5 + 1.0) / 2, 1.0])
    assert np.isnan(F.candidate_features(frags, [empty])).all()


def test_prepared_spectra_match_direct_ion_distances():
    rng = np.random.default_rng(42)
    masses = np.array([30.0, 100.0, 1000.0])
    spectra = [None, (np.zeros(0), np.zeros(0), True)]
    for positive in (False, True, False, True):
        ions = (masses[:, None] + F.H_SHIFTS * H + (PROTON if positive else -PROTON)).ravel()
        # Close to both tolerance boundaries, duplicate and unordered peaks, mixed polarities and intensities.
        mz = np.concatenate([ions + delta for delta in (-0.025, -0.01, -0.009, 0.0, 0.009, 0.01, 0.025)])
        rng.shuffle(mz)
        spectra.append((mz, rng.uniform(-0.5, 1.0, len(mz)), positive))
    spectra.append((np.array([100.0]), np.zeros(1), False))
    prepared = F.PreparedSpectra(spectra)
    for candidate in (masses, masses[:1], np.zeros(0), None, masses):
        want = np.full((len(spectra), 2), np.nan)
        if candidate is not None:
            for i, sp in enumerate(spectra):
                if sp is None or len(sp[0]) == 0:
                    continue
                mz, it, positive = sp
                ions = (candidate[:, None] + F.H_SHIFTS * H + (PROTON if positive else -PROTON)).ravel()
                hit = (np.abs(mz[:, None] - ions) <= np.maximum(F.TOL_DA, F.TOL_PPM * 1e-6 * mz)[:, None]).any(axis=1)
                w = np.sqrt(np.clip(it, 0.0, None))
                want[i] = w[hit].sum() / w.sum() if w.sum() else 0.0, hit.mean()
        np.testing.assert_array_equal(F.spectrum_shares(candidate, prepared), want)
        s = want[~np.isnan(want[:, 0])]
        features = np.array([s[:, 0].mean(), s[:, 0].max(), s[:, 1].mean(), s[:, 1].max()]) if len(s) else np.full(4, np.nan)
        np.testing.assert_array_equal(F.candidate_features(candidate, prepared), features)


def test_spectrum_view():
    assert F.spectrum_view({"mz": [1.0], "it": [1.0], "adduct": "[M-H]-"})[2] is False
    assert F.spectrum_view({"mz": [1.0], "it": [1.0], "adduct": "[M+Na]+"})[2] is True
    assert F.spectrum_view({"mz": [1.0], "it": [1.0], "adduct": "[M+Xx]+"}) is None


def test_cache_round_trip(tmp_path):
    smiles = {"K1": "CCO", "K2": "Cc1ccccc1", "K3": "bad"}
    logs = []
    c = F.FragmentCache(tmp_path / "frag", log=logs.append)
    got = c.get(["K1", "K2", "K3"], smiles.get)
    assert got["K3"] is None and c.timing["computed"] == 3
    again = F.FragmentCache(tmp_path / "frag", log=logs.append)
    assert set(again.masses) == {"K1", "K2", "K3"}
    for k in ("K1", "K2"):
        np.testing.assert_array_equal(again.masses[k], got[k])  # float32 values survive the parquet round trip
    assert again.masses["K3"] is None
    more = again.get(["K1", "K4"], {"K4": "CCCO"}.get)
    assert again.timing["computed"] == 1 and len(list((tmp_path / "frag").glob("part-*.parquet"))) == 2
    np.testing.assert_allclose(more["K4"], F.fragment_masses("CCCO"))


@pytest.mark.parametrize("processes", [1, 2])
def test_fragment_many_matches_one_by_one(processes):
    smiles = ["CCO", "CCCO", "Cc1ccccc1", "C1CCCCC1", "bad"] * 50  # 250: enough for the pool when processes > 1
    got = F.fragment_many(smiles, processes)
    for s, g in zip(smiles, got):
        want = F.fragment_masses(s)
        assert (g is None and want is None) or np.array_equal(g, want)
