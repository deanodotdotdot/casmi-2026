"""The prior as an explicit knob (results/rankers/gate/README.md, fix 2): final(candidate) = spectral(candidate) +
beta x prior(candidate), where spectral is a tree model trained on a declared subset of the re-ranker's columns without
any column that embeds S4's prior (rankers/stack.py --drop-features), prior is a fixed documentation term recorded in
the export (meta.prior), and beta is one number (the variant's rerank.prior_beta).

`served_model` is the one place the formula lives: predict.rerank.Reranker wraps its model with it at serving, and every
table reader (rankers/scope.py and rankers/regroup.py model_of, rankers/casmidiag/read_casmi.py through them,
rankers/skew.py, rankers/gate/curve.py) wraps the same export with it, so a reading computes exactly the served scores.

The export's meta (written by rankers/stack.py):
  feature_subset  {"dropped": [column, ...]}: the model reads the variant's columns (FEATURES plus its scorers' columns,
                  in that order) without these; absent: the model reads them all, as before
  prior           {"kind": "linear", "weights": {column: w, ...}, "fit": "<the record of the fit>"}: prior(c) =
                  sum_j w_j x_j over the candidate's columns, each read as float32 (the trees' precision, so that the
                  tables' float64 and the served float64 give the same terms), summed in float64 in the weights' order
  prior_beta      optional: beta for an export read outside a variant (an unregistered candidate at a chosen beta)
The variant's rerank.prior_beta, when given, must equal the export's prior_beta when that is given too. The adjusted
score is float64(model margin) + beta * prior, in float64, the order then reading it as it reads any margin.
"""
from __future__ import annotations

import numpy as np

KIND = "linear"


class DocumentationPrior:
    """prior(c) = sum_j w_j * float32(x_j) of the export's meta.prior."""

    def __init__(self, cfg: dict):
        if not isinstance(cfg, dict) or cfg.get("kind") != KIND:
            raise ValueError(f"prior kind {cfg.get('kind') if isinstance(cfg, dict) else cfg!r}: {KIND!r} is the one implemented")
        w = cfg.get("weights") or {}
        if not w or not all(np.isfinite(float(v)) for v in w.values()):
            raise ValueError("prior weights must be a non-empty map of finite numbers")
        self.columns = tuple(str(c) for c in w)
        self.weights = np.array([float(w[c]) for c in self.columns], np.float64)
        self.cfg = cfg

    def values(self, F: np.ndarray) -> np.ndarray:
        """(n,) float64: the prior of rows whose columns are self.columns, in that order (NaN reads as 0)."""
        F = np.nan_to_num(np.asarray(F, np.float64).astype(np.float32).astype(np.float64), nan=0.0)
        out = np.zeros(len(F))
        for j, w in enumerate(self.weights):
            out = out + w * F[:, j]
        return out


class PriorModel:
    """A tree model reading its own columns of the variant's matrix, plus beta x the documentation prior: `features` is
    the variant's whole column list (FEATURES plus its scorers' columns); raw(X) over that list."""

    def __init__(self, model, features, prior: DocumentationPrior | None, beta: float):
        features = tuple(features)
        missing = [f for f in model.features if f not in features] + ([c for c in prior.columns if c not in features] if prior else [])
        if missing:
            raise ValueError(f"the model or its prior reads columns the variant does not compute: {missing}")
        self.model, self.features, self.prior, self.beta = model, features, prior, float(beta)
        self.columns = np.array([features.index(f) for f in model.features], np.int64)
        self.prior_columns = np.array([features.index(c) for c in prior.columns], np.int64) if prior else np.zeros(0, np.int64)
        self.doc = getattr(model, "doc", None)
        self.objective = getattr(model, "objective", None)

    def margin(self, X: np.ndarray) -> np.ndarray:
        X = self._check(X)
        return np.asarray(self.model.raw(X[:, self.columns]), np.float32).astype(np.float64)

    def prior_values(self, X: np.ndarray) -> np.ndarray:
        X = self._check(X)
        return self.prior.values(X[:, self.prior_columns]) if self.prior is not None else np.zeros(len(X))

    def raw(self, X: np.ndarray) -> np.ndarray:
        """(n,) float64: the served score, the model's margin plus beta x the prior."""
        return adjusted(self.margin(X), self.prior_values(X), self.beta)

    def _check(self, X) -> np.ndarray:
        X = np.asarray(X, np.float64)
        if X.ndim != 2 or X.shape[1] != len(self.features):
            raise ValueError(f"X has shape {X.shape}; the variant computes {len(self.features)} columns")
        return X


def adjusted(margin: np.ndarray, prior: np.ndarray, beta: float) -> np.ndarray:
    """The served formula on precomputed parts: float64(margin) + beta * prior (beta 0: the margin alone)."""
    m = np.asarray(margin, np.float64)
    return m if float(beta) == 0.0 else m + float(beta) * np.asarray(prior, np.float64)


def meta_of(model) -> dict:
    return (getattr(model, "doc", None) or {}).get("meta") or {}


def beta_of(model, rcfg: dict | None = None) -> float | None:
    """beta: the variant's rerank.prior_beta, else the export's meta.prior_beta, else None; both given must agree."""
    meta = meta_of(model)
    v = None if rcfg is None or rcfg.get("prior_beta") is None else float(rcfg["prior_beta"])
    m = None if meta.get("prior_beta") is None else float(meta["prior_beta"])
    if v is not None and m is not None and v != m:
        raise ValueError(f"the variant's prior_beta {v} differs from its export's {m}")
    return v if v is not None else m


def served_model(model, features, rcfg: dict | None = None):
    """The model a variant (or a reader of its export) scores with: `model` itself when its export declares no feature
    subset and no prior (the caller's own check of its features then applies, as before); else a PriorModel over the
    variant's whole column list `features`, after checking that the model's features are exactly `features` without
    the declared dropped columns, and that a model with a prior has a beta (the variant's rerank.prior_beta or the
    export's meta.prior_beta)."""
    meta = meta_of(model)
    subset, prior_cfg = meta.get("feature_subset"), meta.get("prior")
    beta = beta_of(model, rcfg)
    if subset is None and prior_cfg is None:
        if beta is not None:
            raise ValueError("prior_beta given for an export without a prior (meta.prior)")
        return model
    features = tuple(features)
    if subset is not None:
        dropped = tuple(subset.get("dropped", ()))
        unknown = [c for c in dropped if c not in features]
        if unknown:
            raise ValueError(f"the export drops columns the variant does not compute: {unknown}")
        want = tuple(f for f in features if f not in dropped)
        if tuple(model.features) != want:
            raise ValueError(f"the model's features are not the variant's columns without the declared dropped ones {list(dropped)}")
    elif tuple(model.features) != features:
        raise ValueError("the model's features are not the variant's columns (and it declares no subset)")
    if prior_cfg is not None and beta is None:
        raise ValueError("the export carries a prior: give its beta (the variant's rerank.prior_beta, or the export's meta.prior_beta)")
    return PriorModel(model, features, DocumentationPrior(prior_cfg) if prior_cfg is not None else None, beta or 0.0)
