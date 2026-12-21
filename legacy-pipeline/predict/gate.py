"""Molecule-level gate columns of the tree re-ranker (results/rankers/gate/README.md, fix 1): per list (one molecule's
candidates under one condition), a few numbers computed from the assembled feature matrix that say which population the
molecule looks like (its answer a documented tier-A row, or an undocumented tier-B one), constant over the list's rows.
Alone they change nothing under rank:ndcg; the trees can split on them before weighing the candidate columns.

One pure function, `molecule_gate`, serves both paths: predict/scorers/gate.py calls it on the columns INPUTS of a
molecule's rows, which the prediction path takes from the feature matrix the re-ranker has assembled so far
(predict.rerank.Reranker.extra_features: FEATURES, then the preceding scorers' columns) and the table path from the
candidate table and the preceding scorers' score tables (rankers/score.py). Every input is cast to float32 first (the
score tables store float32; the trees read float32), so that both paths compute on the same numbers; the rows are put in
S4's order (`s4_rank`, unique within a list) before anything is summed, so the values never depend on the rows' order.

The tier is the list's own (`tier_b`, the feature): in a regrouped table the retiered answer is a tier-B row, and the
gate sees it as one, as predict/scorers/poolprior.py does.

Per list, over the first FIRST keys of S4's order (s4_rank <= FIRST):
  physics      a fixed sum of z-scores of PHYSICS, each z over the rows where the column exists (population SD; a
               column with fewer than two values, or a flat one, adds 0), a missing value adding 0: the order the
               spectra alone give, without the tier, the documentation or S4's position
  rho          the Spearman correlation between S4's order and the physics order (average ranks for ties; NaN below
               three rows or for a flat physics score)
  margin_ab    the physics score of the best tier-A row minus that of the best tier-B row (NaN when a tier is absent);
               the reverse margin is its negative, the same split for a tree
  phys_top_a   whether the physics top row is tier A (the share of tier A among rows tied at the top)
  s4top_rank   the physics rank of S4's top row (1 + the rows strictly above it)
  share_a100   the tier-A share of the first FIRST rows
  share_a_list the tier-A share of the whole list (S4's first `top` keys at the variant's scope: the part of the window
               the re-ranker sees; the window's own composition is not in the matrix)
  n_near       the rows within NEAR of the physics best (the best included)
"""
from __future__ import annotations

import numpy as np

FIRST = 100  # the gate reads S4's first 100 keys
NEAR = 1.0  # n_near's margin, in physics units (a sum of z-scores)
PHYSICS = ("ranker_wmean", "frag2_precision", "frag2_weighted", "glacier_cos", "analogue_ap")
# ranker_wmean is the contrastive ranker's adduct-weighted mean cosine before the tier prior (ranker_z and ranker_score
# carry the tier factor 0.6, so they are not physics-only); GLACIER's cosine exists only for its scope's same-formula
# groups and adds 0 elsewhere; no frag2 loss column (their table is fitted per fold on tier 2, rankers/folds.py)
INPUTS = ("s4_rank", "tier_b") + PHYSICS  # the matrix columns the gate reads, in this order
COLUMNS = ("rho", "margin_ab", "phys_top_a", "s4top_rank", "share_a100", "share_a_list", "n_near")


def _z(v: np.ndarray) -> np.ndarray:
    """z over the values present (population SD), 0 where missing; all 0 for fewer than two values or a flat column."""
    out = np.zeros(len(v))
    ok = ~np.isnan(v)
    if ok.sum() < 2:
        return out
    x = v[ok]
    sd = float(np.std(x))
    if not sd > 0:
        return out
    out[ok] = (x - float(np.mean(x))) / sd
    return out


def _ranks(v: np.ndarray) -> np.ndarray:
    """1-based average ranks of v ascending (ties share their mean rank)."""
    o = np.argsort(v, kind="stable")
    s = v[o]
    r = np.empty(len(v))
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s[j] == s[i]:
            j += 1
        r[o[i:j]] = (i + j + 1) / 2.0
        i = j
    return r


def physics(M: np.ndarray) -> np.ndarray:
    """The physics score of rows whose columns are INPUTS (already in S4's order, already float32-rounded)."""
    k = len(INPUTS) - len(PHYSICS)
    return np.sum([_z(M[:, k + j]) for j in range(len(PHYSICS))], axis=0) if len(M) else np.zeros(0)


def molecule_gate(M) -> np.ndarray:
    """(len(COLUMNS),) float64: the gate of one list, M its rows (any order) with the columns INPUTS."""
    M = np.asarray(M, np.float64)
    if M.ndim != 2 or M.shape[1] != len(INPUTS):
        raise ValueError(f"the gate reads {len(INPUTS)} columns {INPUTS}; got shape {M.shape}")
    out = np.full(len(COLUMNS), np.nan)
    if len(M) == 0:
        return out
    M = M.astype(np.float32).astype(np.float64)
    rank = M[:, 0]
    if np.isnan(rank).any() or len(np.unique(rank)) != len(rank):
        raise ValueError("s4_rank must be defined and unique within a list")
    M = M[np.argsort(rank, kind="stable")]
    tier_a = ~(M[:, 1] > 0.5)
    col = {c: i for i, c in enumerate(COLUMNS)}
    out[col["share_a_list"]] = tier_a.mean()
    first = M[:, 0] <= FIRST
    F, A = M[first], tier_a[first]
    if len(F) == 0:
        return out
    out[col["share_a100"]] = A.mean()
    p = physics(F)
    best = p.max()
    top = p == best
    out[col["phys_top_a"]] = A[top].mean()
    out[col["s4top_rank"]] = 1.0 + float((p > p[0]).sum())  # F[0] is S4's top row (the smallest s4_rank)
    out[col["n_near"]] = float((p >= best - NEAR).sum())
    if A.any() and (~A).any():
        out[col["margin_ab"]] = p[A].max() - p[~A].max()
    if len(F) >= 3 and np.ptp(p) > 0:
        a, b = _ranks(-F[:, 0]), _ranks(p)  # S4's preference (a lower position is better) against the physics score
        a, b = a - a.mean(), b - b.mean()
        den = float(np.sqrt((a * a).sum() * (b * b).sum()))
        out[col["rho"]] = float((a * b).sum()) / den if den > 0 else np.nan
    return out


def gate_rows(M) -> np.ndarray:
    """(len(M), len(COLUMNS)): the list's gate on every row."""
    g = molecule_gate(M)
    return np.tile(g, (len(np.asarray(M)), 1))
