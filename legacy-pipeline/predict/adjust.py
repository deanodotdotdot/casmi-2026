"""The second stage of the two-stage re-ranker (results/rankers/twostage/README.md): GLACIER's evidence applied after the
trees, inside each list's same-formula groups, with weights fitted on the GLACIER-clean tier-2 molecules
(rankers/twostage.py fit). The same code serves the prediction path (predict.rerank.Reranker.lists: `Adjustment.lists`,
the hook after the model's raw scores and before the order) and the table readings (benchmark.merge_rerank.adjusted_score:
`Adjustment.table`); both call `Adjustment.one` on a list's rows in S4's order, so the two cannot drift.

Per list (one molecule's candidates in S4's order; in a table, one condition's rows of a molecule by position):
  scored   the candidates whose cosine column (`columns.cos`, glacier_cos) is not NaN: GLACIER's scope
  groups   the scored candidates of one heavy-atom composition (composition(): the computation of the GLACIER scorer and
           of the tables' `composition` column, benchmark.scorer.key_and_composition)
  terms    g = (cos, cos_max, cos * [n >= n_min]) of each scored candidate (TERMS)
  score    margin + s * (gamma . g - (the mean of gamma . g over the group)) for a scored candidate of a group of two or
           more; the margin itself for every other candidate (a group of one included). s is 1, or with
           margin_scale "list_sd" the population SD of the list's margins over all its rows (0 for a flat list): the
           order is then that of z + gamma . g - mean, z the margin standardised within the list
The centring leaves each group's mean score where the trees put it: the adjustment re-sorts candidates within their group
and moves no group as a whole against candidates of other formulas. The arithmetic is element by element in float64, in
the list's order, so a list gives the same scores on both paths.

The variant's parameters (merge_params.json, variants.<method>.rerank.adjust; absent: no adjustment, no change):
  {"kind": "glacier_groups", "columns": {"cos": "glacier_cos", "cos_max": "glacier_cos_max", "n": "glacier_n"},
   "n_min": 2, "weights": {"cos": .., "cos_max": .., "cos_multi": ..}, "margin_scale": "none" | "list_sd" (default none),
   "fit": "<the record of the fit>"}
The columns must be among the variant's extra scorers' columns (rerank.extra); the trees read a subset of the variant's
columns (`model_view`), so the extra scorer whose columns only the adjustment reads (GLACIER) stays out of the trees.
"""
from __future__ import annotations

import numpy as np

KIND = "glacier_groups"
TERMS = ("cos", "cos_max", "cos_multi")  # the per-candidate terms g, in the order of the weights
COLUMN_ROLES = ("cos", "cos_max", "n")  # the scorer columns the terms are made of
MARGIN_SCALES = ("none", "list_sd")  # the adjustment in margin units, or in units of the list's margin SD


def composition(smiles: str) -> str | None:
    """The heavy-atom composition of a SMILES ('C8N4O2'; None when it does not parse): the GLACIER scorer's groups
    (predict.scorers.glacier._scorer.composition) and the tables' `composition` (benchmark.scorer.key_and_composition)
    compute it the same way; tests/test_twostage.py checks the three agree."""
    from collections import Counter
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None:
        return None
    c = Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetAtomicNum() > 1)
    return "".join(f"{el}{c[el]}" for el in sorted(c))


class ModelView:
    """A tree model that reads a subset of the re-ranker's columns: `features` is the re-ranker's whole column list (the
    check in Reranker.__init__), `raw(X)` hands the model its own columns of X."""

    def __init__(self, model, features):
        missing = [f for f in model.features if f not in features]
        if missing:
            raise ValueError(f"the model reads columns the variant does not compute: {missing}")
        self.model, self.features = model, tuple(features)
        self.columns = np.array([self.features.index(f) for f in model.features], np.int64)
        self.doc = getattr(model, "doc", None)
        self.objective = getattr(model, "objective", None)

    def raw(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, np.float64)
        if X.ndim != 2 or X.shape[1] != len(self.features):
            raise ValueError(f"X has shape {X.shape}; the re-ranker computes {len(self.features)} columns")
        return self.model.raw(X[:, self.columns])


class Adjustment:
    """The second stage of one variant (the module docstring)."""

    def __init__(self, cfg: dict):
        if cfg.get("kind") != KIND:
            raise ValueError(f"rerank.adjust kind {cfg.get('kind')!r}: {KIND!r} is the one implemented")
        cols, w = cfg.get("columns", {}), cfg.get("weights", {})
        if set(cols) != set(COLUMN_ROLES) or set(w) != set(TERMS):
            raise ValueError(f"rerank.adjust needs columns {COLUMN_ROLES} and weights {TERMS}")
        self.columns = tuple(str(cols[r]) for r in COLUMN_ROLES)
        self.gamma = tuple(float(w[t]) for t in TERMS)
        if not all(np.isfinite(self.gamma)):
            raise ValueError("rerank.adjust weights must be finite")
        self.n_min = float(cfg.get("n_min", 2))
        self.margin_scale = str(cfg.get("margin_scale", "none"))
        if self.margin_scale not in MARGIN_SCALES:
            raise ValueError(f"rerank.adjust margin_scale {self.margin_scale!r}: one of {MARGIN_SCALES}")
        self.cfg = cfg
        self._comp: dict = {}

    # ------------------------------------------------------------------------------------------------------- the core

    def terms(self, F: np.ndarray) -> np.ndarray:
        """(len(F), 3) g of rows whose columns are (cos, cos_max, n) in that order."""
        F = np.asarray(F, np.float64)
        cos, cmax, n = F[:, 0], F[:, 1], F[:, 2]
        multi = np.where(np.nan_to_num(n, nan=0.0) >= self.n_min, cos, 0.0)
        return np.column_stack([cos, cmax, multi])

    def one(self, margin: np.ndarray, comps, F: np.ndarray) -> np.ndarray:
        """One list's adjusted scores (float64): `margin` the model's scores, `comps` each candidate's composition (None
        where unknown), F its (cos, cos_max, n) columns, all in the list's order. With margin_scale "list_sd" the rows
        must be the whole list (its SD is taken over them)."""
        out = np.asarray(margin, np.float64).copy()
        F = np.asarray(F, np.float64)
        idx = np.flatnonzero(~np.isnan(F[:, 0]))
        if len(idx) < 2:
            return out
        g = self.terms(F[idx])
        a, b, c = self.gamma
        t = g[:, 0] * a + g[:, 1] * b + g[:, 2] * c  # element by element, the same on every path
        if self.margin_scale == "list_sd":
            t = t * float(np.std(out))  # the list's margins in its order; 0 for a flat list: no adjustment
        by: dict = {}
        for j, i in enumerate(idx):
            if comps[i] is not None:
                by.setdefault(comps[i], []).append(j)
        for js in by.values():
            if len(js) < 2:
                continue
            js = np.asarray(js, np.int64)
            tj = t[js]
            out[idx[js]] = out[idx[js]] + (tj - tj.mean())
        return out

    # ------------------------------------------------------------------------------------------------------ the paths

    def composition_of(self, smiles: str) -> str | None:
        if smiles not in self._comp:
            self._comp[smiles] = composition(smiles)
        return self._comp[smiles]

    def lists(self, raw: np.ndarray, X: np.ndarray, features, keys_of: list, smiles_of) -> np.ndarray:
        """The prediction path (Reranker.lists): `raw` the model's scores of the stacked rows `X` (columns `features`),
        the molecules' keys in S4's order stacked in that order (`keys_of`), their SMILES through `smiles_of`."""
        features = list(features)
        missing = [c for c in self.columns if c not in features]
        if missing:
            raise ValueError(f"rerank.adjust reads {missing}, which the variant's extra scorers do not compute")
        cols = [features.index(c) for c in self.columns]
        out = np.asarray(raw, np.float64).copy()
        start = 0
        for keys in keys_of:
            sl = slice(start, start + len(keys))
            start += len(keys)
            F = np.asarray(X[sl][:, cols], np.float64)
            scored = ~np.isnan(F[:, 0])
            if scored.sum() < 2:
                continue
            comps = [self.composition_of(smiles_of(k)) if s else None for k, s in zip(keys, scored)]
            out[sl] = self.one(out[sl], comps, F)
        if start != len(out):
            raise ValueError(f"{start} keys against {len(out)} scores")
        return out

    def table(self, margin: np.ndarray, group: np.ndarray, position: np.ndarray, comps, F: np.ndarray) -> np.ndarray:
        """The table readings (benchmark.merge_rerank.adjusted_score): rows of many lists (`group` the list of each row,
        `position` its place in S4's order); each list with two or more scored rows is passed whole, by position, to
        `one` (whose scored rows are then those the serving path sees, in the same order)."""
        out = np.asarray(margin, np.float64).copy()
        F = np.asarray(F, np.float64)
        comps = np.asarray(comps, dtype=object)
        group, position = np.asarray(group), np.asarray(position)
        scored = ~np.isnan(F[:, 0])
        if scored.sum() < 2:
            return out
        lists, n_scored = np.unique(group[scored], return_counts=True)
        rows = np.flatnonzero(np.isin(group, lists[n_scored >= 2]))
        o = rows[np.lexsort((position[rows], group[rows]))]
        g = group[o]
        cuts = np.flatnonzero(np.r_[True, g[1:] != g[:-1], True])
        for s, e in zip(cuts[:-1], cuts[1:]):
            r = o[s:e]
            out[r] = self.one(out[r], list(comps[r]), F[r])
        return out

    def model_view(self, model, features):
        """`model` reading its own columns among the variant's `features` (the model itself when it reads them all)."""
        if tuple(model.features) == tuple(features):
            return model
        return ModelView(model, features)


def from_config(cfg: dict | None) -> Adjustment | None:
    """The variant's adjustment (rerank.adjust), or None when the variant has none (every variant but the two-stage ones)."""
    if not cfg:
        return None
    return Adjustment(cfg)
