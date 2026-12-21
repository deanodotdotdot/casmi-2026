"""predict.rerank.fragment_features memoises a candidate's fragment features by (the molecule's spectra, key, SMILES):
the memoised values equal a fresh computation, and a molecule with other spectra never reads another's
(results/rankers/perf/README.md)."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("rdkit")

import predict.rerank as R  # noqa: E402
from predict import fragments  # noqa: E402

SMILES = {"a": "CCOC(=O)c1ccccc1", "b": "OC(=O)CCc1ccc(O)cc1", "c": "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "d": "not a smiles"}


class Side:
    def smiles_of(self, k):
        return SMILES[k]


class Ctx:
    def __init__(self, spectra):
        self.spectra = spectra


def spectra(seed):
    rng = np.random.default_rng(seed)
    out = []
    for pos in (True, False):
        mz = np.sort(rng.uniform(50, 250, 12))
        out.append((mz, rng.uniform(0.01, 1.0, 12), pos))
    return out


def fresh(contexts, keys_of):
    cache = fragments.FragmentCache(None, log=lambda m: None)
    masses = cache.get(list(SMILES), Side().smiles_of)
    return {mid: {k: fragments.candidate_features(masses[k], fragments.PreparedSpectra(contexts[mid].spectra)) for k in ks}
            for mid, ks in keys_of.items()}


def test_memo_equals_fresh_across_calls(monkeypatch):
    monkeypatch.setattr(R, "_FEATURE_MEMO", {})
    cache = fragments.FragmentCache(None, log=lambda m: None)
    contexts = {"m1": Ctx(spectra(1)), "m2": Ctx(spectra(2))}
    first = R.fragment_features(cache, Side(), contexts, {"m1": ["a", "b", "d"], "m2": ["a", "c"]})
    assert len(R._FEATURE_MEMO) == 5
    again = R.fragment_features(cache, Side(), contexts, {"m1": ["b", "c", "a"], "m2": ["c", "a", "b"]})  # another condition's lists
    ref = fresh(contexts, {"m1": ["a", "b", "c", "d"], "m2": ["a", "b", "c"]})
    for out in (first, again):
        for mid, row in out.items():
            for k, v in row.items():
                assert np.array_equal(v, ref[mid][k], equal_nan=True)
    # the same molecule id with other spectra (another query set) is computed afresh
    other = {"m1": Ctx(spectra(3))}
    got = R.fragment_features(cache, Side(), other, {"m1": ["a"]})
    assert np.array_equal(got["m1"]["a"], fresh(other, {"m1": ["a"]})["m1"]["a"], equal_nan=True)
    assert len(R._FEATURE_MEMO) == 8  # 5, then c for m1 and b for m2, then a under the new spectra's digest
