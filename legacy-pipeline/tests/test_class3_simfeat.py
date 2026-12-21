"""rankers/class3_simfeat/: the GLACIER columns of the channel's candidates and the arms' feature lists and fit."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from rankers.class3_simfeat.features import ADDUCT, COLUMNS, ENERGY, h_spectra, molecule_columns, sim_key  # noqa: E402


def rows(adducts, precursor=301.0):
    mz = np.array([100.0, 150.0, 200.0, 250.0])
    it = np.array([1.0, 0.5, 0.25, 0.1])
    return pd.DataFrame({"ms2_mzs": [mz] * len(adducts), "ms2_normalized_intensities": [it] * len(adducts),
                         "precursor_mz": [precursor] * len(adducts), "adduct": list(adducts), "collision_energy_ev": [None] * len(adducts)})


def test_only_the_h_family_is_compared():
    sp = h_spectra(rows(["[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M+Na]+", "[M+K]+", "[M-H]-"]))
    assert len(sp) == 3 and all(s.adduct == ADDUCT for s in sp)
    assert h_spectra(rows(["[M+Na]+", "[M-H]-"])) == []
    assert h_spectra(None) == []


def test_the_cache_key_is_the_glacier_scorers():
    from predict.scorers.glacier._scorer import FIXED_ENERGY, _ekey
    assert ENERGY == FIXED_ENERGY and sim_key("CCO") == ("CCO", "[M+H]+", _ekey(FIXED_ENERGY))


def test_columns_mean_max_and_within_list():
    sp = h_spectra(rows(["[M+H]+", "[M+H]+"]))
    sp[1].w = sp[1].w[::-1].copy()  # a second spectrum with other weights
    same = (np.array([100.0, 150.0, 200.0, 250.0]), np.array([1.0, 0.5, 0.25, 0.1]))
    off = (np.array([120.0, 170.0]), np.array([1.0, 1.0]))
    half = (np.array([100.0, 170.0]), np.array([1.0, 1.0]))
    X = molecule_columns(sp, [same, off, None, half])
    assert X.shape == (4, len(COLUMNS))
    from predict.scorers.glacier._scorer import cosine
    v = [cosine(s, *same) for s in sp]
    assert X[0, 0] == pytest.approx(np.mean(v)) and X[0, 1] == pytest.approx(max(v))
    assert X[1, 0] == 0.0 and X[1, 1] == 0.0  # simulated, nothing matched: 0, not NaN
    assert np.isnan(X[2]).all()  # not simulated: NaN everywhere, never infinity
    assert X[0, 2] == 1 and X[3, 2] == 2 and X[1, 2] == 3  # rank among the simulated candidates
    assert X[0, 4] == pytest.approx(X[0, 0] - X[3, 0]) and X[1, 4] == pytest.approx(X[1, 0] - X[0, 0])
    assert np.isfinite(X[[0, 1, 3]]).all()


def test_no_spectrum_or_no_candidate_gives_nan():
    sim = (np.array([100.0]), np.array([1.0]))
    assert np.isnan(molecule_columns([], [sim, sim])).all()
    assert molecule_columns(h_spectra(rows(["[M+H]+"])), []).shape == (0, len(COLUMNS))


def test_one_candidate_has_no_rank_gap_or_z():
    X = molecule_columns(h_spectra(rows(["[M+H]+"])), [(np.array([100.0]), np.array([1.0]))])
    assert np.isfinite(X[0, :2]).all() and np.isnan(X[0, 2:]).all()


def test_arm_features_differ_only_by_the_glacier_columns():
    from predict.class3.channel import FEATURES
    from rankers.class3_simfeat.fit import arm_features
    assert arm_features(0) == tuple(FEATURES)
    assert arm_features(1) == tuple(FEATURES) + COLUMNS


def synthetic_table(n_mol=40, per=8, seed=0):
    from predict.class3.channel import FEATURES
    rng = np.random.default_rng(seed)
    recs = []
    for m in range(n_mol):
        ans = rng.integers(per)
        for c in range(per):
            recs.append({"molecule_id": f"m{m:03d}", "smiles": f"C{c}", "combos": '["a"]' if c % 2 else '["b"]', "is_answer": bool(c == ans)})
    df = pd.DataFrame(recs)
    for f in FEATURES:
        df[f] = rng.normal(size=len(df))
    df["edit_prior"] = np.nan
    for c in COLUMNS:
        df[c] = df["is_answer"] * 1.0 + rng.normal(scale=0.1, size=len(df))
    return df


def test_arm0_is_rankers_class3_fit_on_the_same_table():
    """Arm 0 through this package's train is rankers/class3/fit.py's train on the same rows (the same booster)."""
    pytest.importorskip("xgboost")
    from predict.class3.channel import FEATURES
    from rankers.class3 import fit as F
    from rankers.class3_simfeat.fit import arm_features, predict, train, with_prior
    from rankers.class3.common import prior_table
    df = synthetic_table()
    a = train(df, arm_features(0), 20, 3)
    b = F.train(df, 20, 3)
    pr, d = prior_table(df)
    X = with_prior(df, arm_features(0), pr, d)
    assert np.array_equal(predict(a, X, arm_features(0)), F.predict(b, F.with_prior(df, pr, d)))
    assert tuple(FEATURES) == arm_features(0)


def test_arms_share_folds_and_use_the_glacier_columns():
    pytest.importorskip("xgboost")
    from rankers.class3_simfeat.fit import arm_features, oof_and_final
    df = synthetic_table()
    p0, b0, _, _, f0 = oof_and_final(df, arm_features(0), 20)
    p1, b1, _, _, f1 = oof_and_final(df, arm_features(1), 20)
    assert f0 == f1 and np.isfinite(p0).all() and np.isfinite(p1).all()
    assert set(COLUMNS) & set(b1.get_score(importance_type="total_gain"))
    assert not set(COLUMNS) & set(b0.get_score(importance_type="total_gain"))


def test_cost_proxy_and_read_constants():
    from rankers.class3_simfeat.read import CONDITIONS, GROUPS, TOLERANCE
    assert CONDITIONS == ("exact", "r0.7") and GROUPS[0] == "all"
    assert TOLERANCE["mrr"] == 0.0010 and TOLERANCE["reach_molecules"] == 2
