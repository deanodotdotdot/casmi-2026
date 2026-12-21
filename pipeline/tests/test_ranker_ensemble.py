"""The sets that name several checkpoints of the ranker (pipeline/results/isomer_rank/ranker_ensemble.md): the set
`ranker-mean-of-three` and the set that extends it with the default set's GLACIER, fragment and analogue weights.
Neither is the default; the default set's configuration does not change. The ranker's cosine of such a set is the mean
of each checkpoint's cosine (scorers.checkpoint_mean); here it is read from stand-in caches, so no checkpoint is needed."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pipeline.isomer_rank import combiner as CB
from pipeline.isomer_rank import scorers as SR
from pipeline.isomer_rank import weights as W

REFIT = "ranker-glacier-fragments-analogues"  # the default until 18 November 2026: the set these sets were fitted beside
SHIPPED_DEFAULT = "ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"  # the default since 21 November 2026 (public board 0.425)

QUIET = {"log": lambda *a: None}
BASE_SET, EXTENDED_SET = "ranker-mean-of-three", "ranker-mean-of-three-glacier-fragments-analogues"


def test_the_sets_of_several_checkpoints():
    ids = ["m0", "m1"]
    base, ext, default = W.COMBINER[BASE_SET], W.COMBINER[EXTENDED_SET], W.COMBINER[REFIT]
    assert W.DEFAULT == SHIPPED_DEFAULT and "ranker_files" not in W.COMBINER["ranker"]
    assert base["ranker_files"] == ["sim67.pt", "sim50.pt", "final30.pt"] and base["ranker_combine"] == "mean"
    assert base["ranker_sha256s"][0] == W.COMBINER["ranker"]["ranker_sha256"]  # sim67, the shipped ranker set's checkpoint
    assert base["ranker_sha256"] == SR.ensemble_sha256(base["ranker_sha256s"])
    assert {k: base[k] for k in ("a", "lambda", "q", "pooling")} == {k: W.COMBINER["ranker"][k] for k in ("a", "lambda", "q", "pooling")}
    assert ext["extends"] == BASE_SET and not {"a", "lambda", "b"} & set(ext)
    held = ("c", "f", "l", "an", "centring", "shortlist", "glacier_sha256", "eps", "analogue_eps")
    assert {k: ext.get(k) for k in held} == {k: default.get(k) for k in held}
    cfg = CB.configure(EXTENDED_SET, ids, 1 / 3, **QUIET)
    assert cfg.scorers == ("formula", "cosine", "glacier", "frag", "loss", "ana") and cfg.weights["cosine"] == base["b"]
    assert cfg.shortlist_weights == {"a": base["a"], "lambda": base["lambda"], "b": base["b"]} and cfg.centring == default["centring"]
    assert cfg.ranker["ranker_files"] == base["ranker_files"] and cfg.ranker["ranker_sha256"] == base["ranker_sha256"]
    d = CB.configure(REFIT, ids, 1 / 3, **QUIET)  # the default until 18 November 2026: one checkpoint, as before
    now = CB.configure(None, ids, 1 / 3, **QUIET)  # the default since 21 November 2026: three checkpoints, final30B in place of final30
    assert now.name == SHIPPED_DEFAULT and now.ranker["ranker_files"] == ["sim67.pt", "sim50.pt", "final30B.pt"]
    assert now.ranker["ranker_sha256s"][:2] == base["ranker_sha256s"][:2] and now.ranker["ranker_sha256"] == SR.ensemble_sha256(now.ranker["ranker_sha256s"])
    assert now.weights["cosine"] == base["b"]  # nothing fitted: the weights of the set of 18 November 2026
    assert d.name == REFIT and "ranker_files" not in d.ranker and d.weights["cosine"] == W.COMBINER["ranker"]["b"]


class FakeCache:
    """A stand-in for cosine_cache.Cache: each directory's name is the cosine of every row."""
    checked: list = []

    def __init__(self, directory):
        self.path = Path(directory)
        self.value = float(self.path.name)

    def check(self, candidates, spectra, ranker_sha256=None):
        FakeCache.checked.append(ranker_sha256)

    def combine(self, table=None, pooling="weighted-mean"):
        return np.full(4, self.value)

    def describe(self):
        return {"path": str(self.path)}


def test_the_mean_of_the_checkpoints(monkeypatch, tmp_path):
    from pipeline.isomer_rank import cosine_cache
    monkeypatch.setattr(cosine_cache, "Cache", FakeCache)
    shas = ["a" * 64, "b" * 64, "c" * 64]
    setting = {"ranker_files": ["x.pt", "y.pt", "z.pt"], "ranker_sha256s": shas, "ranker_sha256": SR.ensemble_sha256(shas), "ranker_combine": "mean"}
    mol, rows = np.array([0, 0, 1, 1]), np.arange(4)
    caches = [tmp_path / "0.3", tmp_path / "0.6", tmp_path / "0.9"]
    FakeCache.checked = []
    cos, without, info = SR.ranker_cosine(setting, tmp_path, tmp_path / "spectra.parquet", ["m0", "m1"], mol, rows, rows, None, caches, 1, 1, QUIET["log"])
    assert np.allclose(cos, 0.6) and not without.any() and FakeCache.checked == shas  # each cache held to its checkpoint
    assert info["ranker_sha256"] == setting["ranker_sha256"] and [c["file"] for c in info["checkpoints"]] == setting["ranker_files"]
    with pytest.raises(ValueError, match="one cosine cache per checkpoint"):
        SR.ranker_cosine(setting, tmp_path, tmp_path, ["m0", "m1"], mol, rows, rows, None, caches[:2], 1, 1, QUIET["log"])
    with pytest.raises(ValueError, match="not the digest"):
        SR.ranker_cosine({**setting, "ranker_sha256": shas[0]}, tmp_path, tmp_path, ["m0", "m1"], mol, rows, rows, None, caches, 1, 1, QUIET["log"])


def _checkpoints():
    from pipeline.isomer_rank import RANKER_DIR
    return [RANKER_DIR / f for f in W.COMBINER[BASE_SET]["ranker_files"]]


@pytest.mark.slow
@pytest.mark.skipif(not all(p.exists() for p in _checkpoints()), reason="the three checkpoints are not installed (pipeline/isomer_rank/contrastive.py install)")
def test_the_fingerprints_shared_between_checkpoints():
    """contrastive.cosines_of_several gives each checkpoint the cosines contrastive.cosines gives it alone, bit for bit,
    with the candidates fingerprinted once (a SMILES that does not parse, a key held by two molecules, chunks of two)."""
    from pipeline.isomer_rank import contrastive
    smiles = ["CC(=O)O", "OC(=O)c1ccccc1O", "not a smiles", "c1ccc2ccccc2c1", "CCN(CC)CC"]
    mol = np.array([0, 0, 0, 1, 1, 2])
    codes = np.array([0, 1, 2, 1, 3, 4])
    rng = np.random.default_rng(0)
    mz = [np.sort(rng.uniform(50, 450, k)) for k in (12, 3, 40, 0, 7)]
    spectra = {"mol": np.array([0, 0, 1, 1, 2]), "adduct": ["[M+H]+", "[M+Na]+", "[M+NH4]+", "[M+H]+", "[M-H]-"],
               "precursor": [400.0, 410.0, 380.0, 300.0, 350.0], "instrument": ["timsTOF", None, "QTOF", None, "Orbitrap"],
               "energies": [[20.0, 40.0], None, [35.0], [], None], "off": np.r_[0, np.cumsum([len(x) for x in mz])], "mz": np.concatenate(mz),
               "it": rng.uniform(0.001, 1, sum(len(x) for x in mz))}
    rankers = [contrastive.Ranker(p, threads=2, log=lambda *a: None) for p in _checkpoints()[:2]]
    alone = [contrastive.cosines(r, mol, codes, lambda c: [smiles[i] for i in c], spectra, 3, processes=1, keys_per_chunk=2, log=lambda *a: None)["cosine"]
             for r in rankers]
    both = contrastive.cosines_of_several(rankers, mol, codes, lambda c: [smiles[i] for i in c], spectra, 3, processes=1, keys_per_chunk=2, log=lambda *a: None)
    for a, b in zip(alone, both):
        assert np.array_equal(a, b["cosine"], equal_nan=True) and np.isnan(a[2]) and np.isfinite(np.delete(a, 2)).all()
    assert not np.array_equal(alone[0], alone[1])


def test_the_readings_give_each_checkpoint_its_own_cosine_cache(tmp_path):
    """pipeline_readings.py's set_caches: a set of several checkpoints reads each checkpoint's own cache, found by the
    SHA-256 in the cache's record, whatever the order of the roots; a set with a checkpoint that has no cache gets none,
    so the stage computes its cosines and never reads another checkpoint's."""
    import json
    from pipeline.results.evaluation.scripts import pipeline_readings as PR
    old, new = W.COMBINER[BASE_SET]["ranker_sha256s"], CB.configure(None, [], 1 / 3, **QUIET).ranker["ranker_sha256s"]
    assert old[:2] == new[:2] and old[2] != new[2]  # final30 against final30B

    def cache(name, sha):
        (tmp_path / name).mkdir()
        (tmp_path / name / "record.json").write_text(json.dumps({"ranker": {"sha256": sha}}))
        return tmp_path / name
    sim67, final30, sim50 = cache("sim67", old[0]), cache("final30", old[2]), cache("sim50", old[1])
    roots = [sim67, final30, sim50]
    assert PR.set_caches("ranker-glacier", roots) == sim67 and PR.set_caches("ranker-glacier", []) is None
    assert PR.set_caches(PR.VENDOR_SET, roots) == [sim67, sim50, final30]
    assert PR.set_caches(PR.WATER_FINAL30B_SET, roots) is None
    final30b = cache("final30B", new[2])
    assert PR.set_caches(PR.WATER_FINAL30B_SET, roots + [final30b]) == [sim67, sim50, final30b]
    assert PR.set_caches(PR.VENDOR_SET, roots + [final30b]) == [sim67, sim50, final30]
