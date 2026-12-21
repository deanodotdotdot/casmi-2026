"""TreeModel.raw's compiled walk gives the numpy walk's margins bit for bit (results/rankers/perf/README.md): every
shipped model JSON, on rows built to sit on, just below and just above the split thresholds, with NaNs."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from predict.rerank import TreeModel, _tree_kernel

MODELS = sorted(p for p in (Path(__file__).resolve().parent.parent / "predict").glob("rerank_model*.json") if not p.name.endswith(".xgb.json"))  # ours, not XGBoost's own


def hard_rows(model: TreeModel, n: int, seed: int) -> np.ndarray:
    """Rows whose values are each feature's thresholds, their float32 neighbours, NaN and random values."""
    rng = np.random.default_rng(seed)
    d = len(model.features)
    th = {}
    for t in model.trees:
        inner = t["left"] >= 0
        for f, v in zip(t["feature"][inner], t["threshold"][inner]):
            th.setdefault(int(f), []).append(np.float32(v))
    X = rng.normal(size=(n, d)) * 10
    for f in range(d):
        vals = np.array(th.get(f, [0.0]), np.float32)
        pick = vals[rng.integers(len(vals), size=n)]
        kind = rng.integers(5, size=n)
        col = np.where(kind == 0, pick, np.where(kind == 1, np.nextafter(pick, np.float32(-np.inf)),
                       np.where(kind == 2, np.nextafter(pick, np.float32(np.inf)), X[:, f])))
        col = col.astype(np.float64)
        col[kind == 3] = np.nan
        X[:, f] = col
    X[rng.random(size=X.shape) < 0.01] += 1e-9  # float64 values that round to a threshold in float32
    return X


@pytest.mark.skipif(_tree_kernel() is None, reason="numba missing: raw is raw_numpy")
@pytest.mark.parametrize("path", MODELS, ids=[p.name for p in MODELS])
def test_compiled_equals_numpy(path):
    m = TreeModel.read(path)
    X = hard_rows(m, 3000, seed=len(path.name))
    a, b = m.raw(X), m.raw_numpy(X)
    assert a.dtype == b.dtype == np.float32
    assert np.array_equal(a, b)


def test_empty_and_shape_checks():
    m = TreeModel.read(MODELS[0])
    assert m.raw(np.zeros((0, len(m.features)))).shape == (0,)
    with pytest.raises(ValueError):
        m.raw(np.zeros((2, len(m.features) + 1)))
