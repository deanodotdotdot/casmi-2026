"""The batch's own analogues (pipeline/isomer_rank/batch_term.py): the relatives among a run's molecules, the term by
hand, its scope and first candidates from the first pass's order, and the sets of weights that turn it on."""
from __future__ import annotations

import copy

import numpy as np
import pytest

from pipeline.isomer_rank import analogue as A
from pipeline.isomer_rank import batch_term as BT
from pipeline.isomer_rank import combiner as CB
from pipeline.isomer_rank import weights as W

REFIT = "ranker-glacier-fragments-analogues"  # the default until 18 November 2026: the set these sets were fitted beside
SHIPPED_DEFAULT = "ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"  # the default since 21 November 2026 (public board 0.425)

BATCH_SET = "ranker-glacier-fragments-analogues-batch"


def spectrum(peaks, prec, adduct="[M+H]+"):
    rows = {"ms2_mzs": [np.array(peaks, float)], "ms2_normalized_intensities": [np.linspace(1.0, 0.4, len(peaks))], "precursor_mz": [prec],
            "adduct": [adduct]}
    return A.query_spectra(rows)


def test_the_relatives_by_hand():
    """Two molecules whose spectra match under the precursor difference are relatives, with analogue.py's entropy
    similarity; a spectrum of the other polarity, a neutral mass beyond WINDOW_DA and fewer than MIN_MATCHED matched
    peaks make none."""
    a = spectrum([100.0, 150.0, 200.0, 250.0], 300.0)
    b = spectrum([100.0, 150.0, 214.0, 264.0], 314.0)  # two peaks direct, two shifted by 14
    c = spectrum([100.0, 150.0, 200.0, 250.0], 298.0, "[M-H]-")
    d = spectrum([100.0, 150.0, 200.0, 250.0], 600.0)
    e = spectrum([100.0, 151.5, 207.0, 263.0], 314.0)  # one peak in common
    codes, sims, counts = BT.relatives([a, b, c, d, e])
    want = A.modified_cosine(a[0][0], a[0][1], 300.0, b[0][0], b[0][1], 314.0)
    assert want[2] == 4
    assert list(codes[0]) == [1] and list(codes[1]) == [0] and np.isclose(sims[0][0], want[1]) and np.isclose(sims[1][0], want[1])
    assert len(codes[2]) == 0 and len(codes[3]) == 0 and len(codes[4]) == 0
    assert counts["pairs_measured"] == 10 and counts["pairs_with_matched_peaks"] == 1
    codes2, sims2, _ = BT.relatives([a, b, c, d, e], processes=2)
    assert all(list(x) == list(y) for x, y in zip(codes, codes2)) and all(np.allclose(x, y) for x, y in zip(sims, sims2))


def test_the_term_by_hand():
    """K(c) = the mean of the POOL largest s^POWER * Tanimoto(c, first candidate of the relative) (1 for the same key, 0
    for an unreadable first candidate), centred as a log ratio against the mean of K over c's formula; zero for an
    unreadable candidate and without relatives."""
    smiles = ["CCCCC(=O)O", "CCOC(=O)CC", "CC(C)CC(=O)O", "c1ccccc1O", "not a smiles"]
    keys = np.array(["K0", "K1", "K2", "K3", "K4"], object)
    fk = np.array([1, 1, 1, 2, 1])
    f = [A.fingerprint(x) for x in smiles]
    valid = np.array([x is not None for x in f])
    fps = np.stack([x if x is not None else np.zeros(A.N_FP_BYTES, np.uint8) for x in f])
    rel = ["CCCCCC(=O)O", "CCCC(=O)O", "CCOC(=O)C", None]  # the relatives' first candidates; the last unreadable
    rel_fps = [A.fingerprint(x) if x else None for x in rel]
    rel_keys = ["R0", "R1", "K1", "R3"]  # the third relative's first candidate is candidate 1 itself
    sims = np.array([0.9, 0.6, 0.5, 0.95])
    out = BT.molecule_term(fps, valid, keys, fk, rel_fps, rel_keys, sims)
    Tm = A.tanimoto(fps, np.stack([x if x is not None else np.zeros(A.N_FP_BYTES, np.uint8) for x in rel_fps]))
    Tm[1, 2] = 1.0
    Tm[:, 3] = 0.0
    Tm[~valid] = 0.0
    V = Tm * sims[None, :] ** BT.POWER
    K = np.sort(V, axis=1)[:, ::-1][:, :BT.POOL].mean(1)
    v = np.array([0, 1, 2])
    assert np.allclose(out[v], np.log(BT.EPS + K[v]) - np.log(BT.EPS + K[v].mean()))
    assert out[3] == 0 and out[4] == 0 and out[0] > out[2]
    assert not BT.molecule_term(fps, valid, keys, fk, [], [], np.zeros(0)).any()


def test_the_scope_and_the_first_candidates_come_from_the_first_pass():
    """terms reads each molecule's first SCOPE rows of the first pass's order and each relative's first row of it; a
    row beyond the scope and a molecule without a relative get zero."""
    a = spectrum([100.0, 150.0, 200.0, 250.0], 300.0)
    b = spectrum([100.0, 150.0, 214.0, 264.0], 314.0)
    c = spectrum([100.0, 150.0, 200.0, 250.0], 600.0)
    smiles = np.array(["CCCCC(=O)O", "CC(C)CC(=O)O", "CCOC(=O)CC", "CCCCCC(=O)O", "c1ccccc1O", "CCCCCCCC(=O)O", "CCO"], object)
    mol = np.array([0, 0, 0, 1, 1, 2, 2])
    keys = np.array([f"K{i}" for i in range(7)], object)
    fk = np.array([1, 1, 1, 2, 3, 4, 4])
    s = A.modified_cosine(a[0][0], a[0][1], 300.0, b[0][0], b[0][1], 314.0)[1]
    fps0 = np.stack([A.fingerprint(x) for x in smiles[[1, 0]]])
    for perm, first in ((np.array([1, 0, 2, 3, 4, 5, 6]), 3), (np.array([1, 0, 2, 4, 3, 5, 6]), 4)):  # molecule 1's first: hexanoic acid, then phenol
        out, info = BT.terms(perm, mol, 3, keys, fk, lambda r: smiles[r], [a, b, c], scope=2, log=lambda *x: None)
        assert out[2] == 0 and not out[5:].any()  # beyond the scope of 2; molecule 2 has no relative
        want0 = BT.molecule_term(fps0, np.ones(2, bool), keys[[1, 0]], fk[[1, 0]], [A.fingerprint(smiles[first])], [keys[first]], np.array([s]))
        assert np.allclose(out[[1, 0]], want0)
        assert not out[[3, 4]].any()  # molecule 1's candidates are each alone in their formula: a ratio of 0
        if first == 3:
            assert out[0] > out[1] and info["molecules_with_a_term"] == 1  # pentanoic acid is closer to hexanoic acid than isovaleric acid is


def test_the_sets_that_weigh_the_batch_term(monkeypatch):
    """The default set does not compute the term; the batch set is the default set's weights and constants with ba,
    and is refused when its rule is not batch_term.RULE; the combiner puts ba * batch in the analogue column."""
    d = CB.configure(REFIT, ["m1"], 1 / 3)
    assert "batch" not in d.scorers and W.DEFAULT == SHIPPED_DEFAULT
    cfg = CB.configure(BATCH_SET, ["m1"], 1 / 3)
    assert cfg.scorers == (*d.scorers, "batch") and cfg.eps["batch"] == BT.EPS and cfg.weights["batch"] == W.COMBINER[BATCH_SET]["ba"]
    assert all(cfg.weights[k] == d.weights[k] for k in d.scorers) and cfg.lam == d.lam and cfg.centring == d.centring
    base = {k: v for k, v in W.COMBINER[REFIT].items() if k != "provenance"}
    assert {k: v for k, v in W.COMBINER[BATCH_SET].items() if k not in ("provenance", "ba", "batch_eps", "batch_rule")} == base
    other = copy.deepcopy(W.COMBINER)
    other[BATCH_SET]["batch_rule"] = "another rule"
    monkeypatch.setattr(W, "COMBINER", other)
    with pytest.raises(ValueError, match="another rule of the batch term"):
        CB.configure(BATCH_SET, ["m1"], 1 / 3)
    monkeypatch.undo()
    mol = np.array([0, 0, 0])
    scores = {k: np.array([0.1, 0.2, 0.3]) for k in d.scorers}
    scores["glacier"] = np.array([0.5, np.nan, 0.2])
    cols0, total0 = CB.combine(d, np.zeros(3), scores, mol)
    cols, total = CB.combine(cfg, np.zeros(3), {**scores, "batch": np.array([1.0, -1.0, 0.0])}, mol)
    assert np.allclose(cols["analogue"], cols0["analogue"] + cfg.weights["batch"] * np.array([1.0, -1.0, 0.0]))
    assert np.allclose(total, total0 + cfg.weights["batch"] * np.array([1.0, -1.0, 0.0]))
