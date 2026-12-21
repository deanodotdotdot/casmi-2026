import numpy as np
import pandas as pd

from predict.scorers import Context, MoleculeInput, check_output
from predict.scorers import frag2 as F, fragdetail as D


def rows():
    return pd.DataFrame([dict(ms2_mzs=np.array([50.001, 80.009, 150.]),
                              ms2_normalized_intensities=np.array([1., .25, .04]),
                              precursor_mz=200., adduct="[M+H]+")])


def test_nearest_signed_errors():
    np.testing.assert_allclose(D.residuals(np.array([49.998, 80.009, 150.]), np.array([50., 80.])),
                               [-.002, .009, 70.])
    assert np.isnan(D.residuals(np.array([50.]), np.array([]))).all()


def test_hand_calculated_fragment_details():
    s = F.Structure("C2", np.array([50., 80.]) - F.PROTON, np.array([1, 3]),
                    np.empty((0, 2)), np.zeros(len(F.GROUPS)))
    sp = F.spectra_of(rows())[0]
    got = dict(zip(D.DETAIL, D.spectrum_detail(s, sp)))
    np.testing.assert_allclose([got["expl_lin"], got["tight_lin"], got["one_cut"], got["two_cut_only"]],
                               [1.25 / 1.29, 1 / 1.29, 1 / 1.29, .25 / 1.29])
    np.testing.assert_allclose([got["error_mean_mda"], got["error_signed_mda"]], [2.6, 2.6])
    assert got["unshifted_share"] == 1
    np.testing.assert_allclose(got["top3"], 2 / 3)


def test_individual_loss_capability():
    r = pd.DataFrame([dict(ms2_mzs=np.array([200. - F.LOSSES["H2O"][0]]),
                           ms2_normalized_intensities=np.array([1.]), precursor_mz=200., adduct="[M+H]+")])
    raw, _ = D.raw_features(r, ["CCO", "CCOC"])
    a, c = D.RAW.index("H2O_agree"), D.RAW.index("H2O_conflict")
    np.testing.assert_array_equal(raw[:, [a, c]], [[1, 0], [0, 1]])


def test_order_missing_and_scoring_parity():
    keys, smiles = ["a", "b", "bad"], ["CCCO", "CC(O)C", "invalid"]
    m = MoleculeInput("m", rows(), keys, smiles)
    got = check_output(D.SCORER, [m], D.SCORER.score([m], Context("benchmark")))["m"]
    raw, compositions = D.raw_features(m.rows, smiles)
    np.testing.assert_array_equal(got, D.centered(raw, compositions, keys))
    p = [2, 0, 1]
    shuffled = D.score_one(MoleculeInput("m", rows(), [keys[i] for i in p], [smiles[i] for i in p]))
    np.testing.assert_array_equal(shuffled, got[p])
    assert not np.isinf(got).any()
    assert np.isnan(got[2]).all()
    assert np.isnan(D.score_one(MoleculeInput("m", rows().iloc[:0], keys, smiles))).all()
    assert len(D.DETAIL_COLUMNS) == 28 and len(D.LOSS_COLUMNS) == 60
