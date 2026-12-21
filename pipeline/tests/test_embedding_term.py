"""pipeline/isomer_rank/embedding_term.py, the embedding-analogue scorer (17 November 2026), and the named set that weighs
it (ranker-glacier-fragments-analogues-embedding):

- the search: each molecule's best rows by their best cosine over its query spectra, equal to a brute force on random
  unit vectors, its hidden rows never among them, a molecule without a query spectrum without neighbours, the batches
  of any size giving the same result;
- the term on a toy molecule against a hand computation: the softmax weights of the neighbours' cosines (a negative
  cosine counted as 0), the Tanimoto of 1 for a candidate whose key is a neighbour's, a neighbour without a fingerprint
  counting 0, an unreadable candidate at 0 and left out of its formula's mean, the centring weights, a second formula
  centred on its own;
- the set: it holds the default set's every weight and constant unchanged plus e and the scorer's constants, the stage
  computes `emb` for it and for no other shipped set, and a set with e but without the constants is refused.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from pipeline.isomer_rank import analogue as A
from pipeline.isomer_rank import combiner
from pipeline.isomer_rank import embedding_term as ET
from pipeline.isomer_rank import weights as W

REFIT = "ranker-glacier-fragments-analogues"  # the default until 18 November 2026: the set these sets were fitted beside
SHIPPED_DEFAULT = "ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"  # the default since 21 November 2026 (public board 0.425)

NEW = "ranker-glacier-fragments-analogues-embedding"


def unit(rng, n, d=16):
    x = rng.standard_normal((n, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_the_search_is_the_brute_force_without_the_hidden_rows():
    rng = np.random.default_rng(0)
    E = unit(rng, 300)
    queries = [unit(rng, n) for n in (1, 3, 0, 2, 4, 1, 2)]
    hidden = [np.array(sorted(rng.choice(300, h, replace=False)), np.int64) for h in (0, 5, 2, 30, 1, 0, 7)]
    k = 12
    for batch in (1, 3, 64):
        got = ET.search(queries, E, hidden, k=k, batch=batch)
        for q, h, (rows, sims) in zip(queries, hidden, got):
            if not len(q):
                assert len(rows) == 0
                continue
            best = (q @ E.T).max(0)
            best[h] = -np.inf
            want = np.argsort(-best, kind="stable")[:k]
            assert set(rows.tolist()) == set(want.tolist()) and not set(rows.tolist()) & set(h.tolist())
            assert np.allclose(sims, best[rows], atol=1e-6) and (np.diff(sims) <= 1e-7).all()


def test_the_term_on_a_toy_molecule():
    smiles = ["CCO", "OCC", "CCN", "C1=CC=CC=C1", "not a smiles"]  # CCO and OCC are one structure, two keys here
    keys = np.array(["K1", "K2", "K3", "K4", "K5"], object)
    fk = np.array([1, 1, 1, 2, 1])
    fps = [A.fingerprint(s) for s in smiles]
    assert fps[4] is None
    n_keys = np.array(["K3", "L1", "L2"], object)
    n_smiles = ["CCN", "CCCO", "CC"]
    n_fps = np.stack([A.fingerprint(s) for s in n_smiles])
    n_found = np.array([True, True, False])  # L2 has no fingerprint in the structure table
    n_sims = np.array([0.9, 0.5, -0.2])
    centre = np.array([1.0, 2.0, 1.0, 1.0, 1.0])
    tau, eps = 0.1, 0.05
    got = ET.molecule_terms(centre, fk, keys, fps, n_keys, n_sims, n_fps, n_found, k=3, tau=tau, eps=eps)
    s = np.clip(n_sims, 0, None) / tau
    w = np.exp(s - s.max())
    w /= w.sum()
    cf = np.stack([f if f is not None else np.zeros(A.N_FP_BYTES, np.uint8) for f in fps])
    T = A.tanimoto(cf, n_fps)
    T[:, 2] = 0.0
    T[2, 0] = 1.0  # K3 is the neighbour K3
    K = T @ w
    want = np.zeros(5)
    v = np.array([0, 1, 2])  # formula 1, readable
    want[v] = np.log(eps + K[v]) - np.log(eps + (centre[v] / centre[v].sum()) @ K[v])
    want[3] = 0.0  # alone in formula 2: its own mean
    assert np.allclose(got, want) and got[4] == 0.0 and got[2] > got[0]
    assert np.isclose(got[0], got[1])  # one structure under two keys: the same term
    # k cuts the neighbours: with k = 1 only K3 counts
    one = ET.molecule_terms(centre, fk, keys, fps, n_keys, n_sims, n_fps, n_found, k=1, tau=tau, eps=eps)
    assert one[2] > 0 > one[0]
    # no neighbour: zero everywhere
    assert not ET.molecule_terms(centre, fk, keys, fps, n_keys[:0], n_sims[:0], n_fps[:0], n_found[:0]).any()


def test_the_set_extends_the_default_unchanged():
    new, default = W.COMBINER[NEW], W.COMBINER[REFIT]
    assert W.DEFAULT == SHIPPED_DEFAULT
    assert all(new[k] == v for k, v in default.items() if k != "provenance")
    assert set(new) - set(default) == {"e", *combiner.EMBEDDING_CONSTANTS}
    assert (new["embedding_k"], new["embedding_tau"], new["embedding_eps"]) == (ET.K, ET.TAU, ET.EPS) and new["e"] > 0
    cfg = combiner.configure(NEW, ["m"], 1 / 3, log=lambda *a: None)
    assert "emb" in cfg.scorers and cfg.eps["emb"] == {k: new[k] for k in combiner.EMBEDDING_CONSTANTS} and cfg.centring == "equal"
    with_e = {"ranker-mean-of-three-glacier-fragments-substructure-npflag-embedding",  # the sets of the combination (combined.md, round 2)
              "ranker-mean-of-three-glacier-fragments-substructure-npshare-before-embedding"}
    for name in W.COMBINER:
        if name != NEW:
            assert ("emb" in combiner.configure(name, ["m"], 1 / 3, log=lambda *a: None).scorers) == (name in with_e)


def test_a_set_with_e_and_without_its_constants_is_refused(monkeypatch):
    block = {k: v for k, v in W.COMBINER[NEW].items() if k != "embedding_tau"}
    monkeypatch.setattr(W, "COMBINER", {**W.COMBINER, "broken": block})
    with pytest.raises(ValueError, match="embedding_tau"):
        combiner.configure("broken", ["m"], 1 / 3, log=lambda *a: None)


def test_the_library_reads_its_rows_and_hides_by_observation_key(tmp_path):
    rng = np.random.default_rng(1)
    E = unit(rng, 5, 8)
    np.save(tmp_path / "embeddings.npy", E.astype(np.float16))
    np.save(tmp_path / "keys.npy", np.array([b"A", b"B", b"C", b"D", b"E"], "S14"))
    np.save(tmp_path / "observation_key.npy", np.array([b"o1", b"o2", b"o3", b"o4", b"o5"], "S20"))
    (tmp_path / "record.json").write_text(json.dumps({"rows": 5}))
    lib = ET.Library(tmp_path)
    assert lib.keys.tolist() == ["A", "B", "C", "D", "E"] and lib.E.dtype == np.float32
    assert lib.rows_of_observation_keys([b"o4", "o2", "nope"]).tolist() == [1, 3]
