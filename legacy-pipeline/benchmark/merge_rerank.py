"""The tree re-ranker over S4's first 100 candidates (docs/merges/merge_reranker.md, section 2): the fragmentation feature's
own reading, the model chosen by grouped cross-validation on tier 2 and read on tier 1, its JSON export, the readings
(plain, re-tiered, the np slice, the linked subset), the permutation importances and the ablations.

  .venv/bin/python -I benchmark/merge_rerank.py               # results/merge/reranker.json and predict/rerank_model.json
  .venv/bin/python -I benchmark/merge_rerank.py --end-to-end  # merge_rerank's end-to-end run next to the tables (reranker.json, end_to_end)
  .venv/bin/python -I benchmark/merge_rerank.py --tables      # the README tables, from reranker.json

The tables are benchmark/rerank_features.py's (build/merge/rerank_t{1,2}.parquet and rerank_t1_retier.parquet): per tier,
condition and molecule the first 100 keys of S4's order with predict.rerank.FEATURES and is_answer. A list's reciprocal
rank is read from the table: the rows re-ordered (by the model's score descending, ties by S4's position; variant B keeps
S4's first key first when it is a promoted library hit) and the first accepted row within 25 (a list cut at 25 never
reaches beyond the first 100, so the table holds every row it can list). S4 is the table in S4's order, which reproduces
the end-to-end merge_prior@poolAB molecule by molecule (results/merge/rerank_features.json, s4_check); S0 is the
end-to-end merge@poolAB. A mix is the per-molecule w1 rr(class1) + w2 rr(class2) with class 3 as 0 (the feature tables'
convention; the end-to-end reading has class 3 as measured), its interval a bootstrap over molecules; paired differences
by benchmark.scorer.paired_difference (1,000 resamples, seed 0).

The model: XGBoost (the user's choice of 30 October 2026, replacing scikit-learn's HistGradientBoostingClassifier of the
brief), two objectives: `binary:logistic` on is_answer with row weights, and `rank:ndcg` with one query per condition
and molecule (qid) and the same weights per query; eta 0.05, subsample and colsample_bytree 0.8, the hist method, seed
0; at most 400 rounds, the number chosen on a grouped validation split (20 % of the training molecules,
GroupShuffleSplit with seed 0: the round of the best validation metric, the weighted log-loss for binary:logistic and
ndcg@25 for rank:ndcg, over all 400 rounds), then refit on all the training rows with that number; a grid over
max_depth (3, 4) and min_child_weight (10, 50); weights so that the class-2 rows weigh twice the four class-1 conditions
together (class2 2, each class-1 condition 0.25; "2:1"), the even weighting (class2 1) as a variant. Selection by 5-fold
GroupKFold over tier 2's molecules (every molecule scored by the fold that did not train on it), the 20/40/40 mix of
class1 and class2, over the objectives, the grid, the weightings and the two order variants (A the full re-rank, B
leader-safe). The chosen model is refit on all of tier 2 and read on tier 1; its trees are exported to our JSON
(predict.rerank.export_xgb, read by predict.rerank.TreeModel with numpy) and checked against XGBoost's own predict on the
tier-1 table; XGBoost's own JSON (save_model) is kept beside it. One scikit-learn HistGradientBoostingClassifier point
(the brief's first model: 2:1, max_depth 4, min_samples_leaf 200, the best of the grid points its interrupted run
reached) is read the same way, as a reference line.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from benchmark import BUILD as BENCH_BUILD, RESULTS as BENCH_RESULTS, ROOT  # noqa: E402
from benchmark.run import MIXES  # noqa: E402
from benchmark.scorer import bootstrap_ci, paired_difference  # noqa: E402
from predict.rerank import FEATURES  # noqa: E402

from labtools.paths import input_path, output_path

MERGE_BUILD = input_path("build/merge")
RESULTS = output_path("results/merge")
OUT = RESULTS / "reranker.json"
MODEL = output_path("predict/rerank_model.json")
LINKED = ROOT / "build" / "ranker" / "linked_answers_t{tier}.txt"
METRIC_KEYS = input_path("build/rankers/hygiene/candidate_metric_keys.parquet")  # benchmark/hygiene.py metric-keys
CONDITIONS = ("class1", "class1_k1", "class1_k3", "class1_k10", "class2")
TOP = 25
WEIGHTINGS = {"2:1": 2.0, "even": 1.0}  # the class-2 rows' weight; each class-1 condition 0.25
GRID = [{"max_depth": d, "min_child_weight": c} for d in (3, 4) for c in (10, 50)]
OBJECTIVES = ("binary:logistic", "rank:ndcg")
METRIC = {"binary:logistic": ("logloss", min), "rank:ndcg": ("ndcg@25", max)}
XGB_FIXED = {"eta": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "tree_method": "hist", "seed": 0, "nthread": 16}
SKLEARN_REFERENCE = {"weighting": "2:1", "setting": {"max_depth": 4, "min_samples_leaf": 200}}
MODEL_XGB = ROOT / "predict" / "rerank_model.xgb.json"  # XGBoost's own save_model, the fallback inference path
VARIANTS = ("A", "B")
FOLDS = 5
MAX_ITER, LEARNING_RATE, INNER_VALIDATION = 400, 0.05, 0.2  # rounds, eta, the validation share
SHORT = {"even": "even", "mostly known (50/30/20)": "50/30/20", "mostly new (20/40/40)": "20/40/40", "classes 1 and 2 only (60/40/0)": "60/40/0"}
S0_LABEL, S4_LABEL, S5_LABEL = "merge@poolAB", "merge_prior@poolAB", "merge_rerank@poolAB"
ABLATIONS = {"without the fragmentation features": {"drop": ("frag_explained_mean", "frag_explained_max", "frag_peaks_mean", "frag_peaks_max")},
             "without pop": {"drop": ("pop", "pop_pmid", "pop_patent", "order_score")},
             "without the library cosines": {"drop": ("lib_best_cosine", "lib_mean_cosine", "lib_matching_share", "lib_n_rows", "lib_rank", "lib_above_cutoff")},
             "with library_visible": {"add": ("library_visible",)},
             "without the tier flags (an addition)": {"drop": ("tier_b", "tier_factor")}}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------------------- the data

class Tier:
    """One table as arrays: rows grouped by (condition, molecule), the features, the labels, S4's positions."""

    def __init__(self, tier: int, retier: bool = False):
        name = f"rerank_t{tier}_retier.parquet" if retier else f"rerank_t{tier}.parquet"
        df = pd.read_parquet(MERGE_BUILD / name)
        a = pd.read_parquet(BENCH_BUILD / f"tier{tier}_answers.parquet", columns=["molecule_id", "slice"])
        a["molecule_id"] = a["molecule_id"].astype(str)
        self.tier, self.retier = tier, retier
        self.ids = np.array(sorted(df["molecule_id"].unique())) if retier else np.array(sorted(a["molecule_id"]))
        code = pd.Series(np.arange(len(self.ids)), index=self.ids)
        self.mol = code.reindex(df["molecule_id"].astype(str)).to_numpy(np.int64)
        if (self.mol < 0).any():
            raise ValueError("a table molecule outside the answers")
        self.cond = df["condition"].astype(str).to_numpy()
        self.cond_code = np.array([CONDITIONS.index(c) for c in self.cond], np.int64)
        self.group = self.cond_code * len(self.ids) + self.mol
        self.position = df["position"].to_numpy(np.int64)
        self.y = df["is_answer"].to_numpy(bool)
        self.X = df[list(FEATURES)].to_numpy(np.float64)
        self.visible = df["library_visible"].to_numpy(bool).astype(np.float64)
        self.keys = df["candidate_key"].astype(str).to_numpy(object)
        self.slice = dict(zip(a["molecule_id"], a["slice"]))
        self.n = len(df)
        self.metric_key = candidate_metric_keys(self.keys)

    def matrix(self, features) -> np.ndarray:
        cols = [self.X[:, FEATURES.index(f)] if f in FEATURES else self.visible for f in features]
        return np.column_stack(cols)

    def weights(self, class2: float) -> np.ndarray:
        return np.where(self.cond == "class2", class2, 0.25)

    def subsets(self) -> dict[str, np.ndarray]:
        """Molecule masks over self.ids: the np slice and the linked subset (tier 1)."""
        if self.tier != 1:
            return {}
        linked = set(Path(str(LINKED).format(tier=1)).read_text().split())
        return {"np": np.array([self.slice[m] == "np" for m in self.ids]), "linked": np.array([m in linked for m in self.ids])}


_METRIC_KEYS: dict = {}


def candidate_metric_keys(keys) -> np.ndarray | None:
    """The metric key of each candidate key's pool SMILES (METRIC_KEYS, built by benchmark/hygiene.py metric-keys over
    every candidate table), or None, with a line on stderr, when the cache is missing or lacks a key: order_key then
    reads the lists without the one-guess-per-metric-key rule that serving applies, and rankers/skew.py says so."""
    if not _METRIC_KEYS:
        if not METRIC_KEYS.exists():
            print(f"benchmark.merge_rerank: {METRIC_KEYS} is missing; the tables are read without the metric-key dedup", file=sys.stderr)
            return None
        d = pd.read_parquet(METRIC_KEYS)
        _METRIC_KEYS.update(zip(d["candidate_key"], d["metric_key"]))
    missing = sum(1 for k in keys if k not in _METRIC_KEYS)
    if missing:
        print(f"benchmark.merge_rerank: {missing} candidate keys have no metric key in {METRIC_KEYS}; the table is read without the dedup", file=sys.stderr)
        return None
    return np.array([_METRIC_KEYS[k] for k in keys], dtype=object)


def would_be_groups(ids: np.ndarray) -> dict[str, np.ndarray]:
    from benchmark.merge_build_report import would_be_tiers
    wb = would_be_tiers()
    return {g: np.array([wb.get(m) == g for m in ids]) for g in ("A", "B")}


# ------------------------------------------------------------------------------------------------------------ the lists

def new_ranks(group: np.ndarray, position: np.ndarray, key: np.ndarray) -> np.ndarray:
    """1-based position within each group by `key` descending, ties by S4's position."""
    o = np.lexsort((position, -key, group))
    g = group[o]
    new = np.r_[True, g[1:] != g[:-1]] if len(g) else np.zeros(0, bool)
    start = np.flatnonzero(new)
    r = np.empty(len(o), np.int64)
    r[o] = np.arange(len(o)) - start[np.cumsum(new) - 1] + 1
    return r


def order_key(t: Tier, score: np.ndarray | None, variant: str, threshold: float | None = None) -> np.ndarray:
    """The re-ranking key of each row: the model's score (None: S4's order); variant B puts a promoted first key first:
    S4's first key when it is a library hit whose mean cosine reaches the cutoff (`lib_above_cutoff`), or, with
    `threshold` (predict.rerank's `rerank.leader_threshold`, rankers-regroup2), reaches `threshold` (a hit: `lib_rank`
    defined), as predict.rerank.rerank_order keeps it.
    A model's order keeps one row per metric key, as serving does (predict.merge.dedup_by_metric_key in
    predict.rerank.Reranker.lists): in the order by key descending (ties by S4's position) a row whose metric key an
    earlier row of its list has gets -inf, behind every other row, which leaves the rest in place; so does a row
    without a metric key, which serving leaves out (since 3 November 2026; such a row is never an answer). S4's order
    is read as listed (merge_prior's own list is not deduplicated)."""
    if score is None:
        return -t.position.astype(np.float64)
    key = np.asarray(score, np.float64).copy()
    if variant == "B":
        if threshold is None:
            lead = (t.position == 1) & (t.X[:, FEATURES.index("lib_above_cutoff")] > 0)
        else:
            lead = (t.position == 1) & ~np.isnan(t.X[:, FEATURES.index("lib_rank")]) & (t.X[:, FEATURES.index("lib_mean_cosine")] >= threshold)
        key[lead] = np.inf
    mk = getattr(t, "metric_key", None)
    if mk is not None and len(key):
        o = np.lexsort((t.position, -key, t.group))
        d = pd.DataFrame({"g": t.group[o], "k": mk[o]})
        keyed = d["k"].notna().to_numpy()
        dup = (d.duplicated(["g", "k"]).to_numpy() & keyed) | ~keyed  # a repeated metric key, or none (left out by serving)
        key[o[dup]] = -np.inf
    return key


_COMPOSITIONS: dict = {}


def candidate_compositions(keys) -> np.ndarray:
    """The heavy-atom composition of each candidate key (the `composition` column of the candidate tables
    build/merge/rerank_t*.parquet, benchmark.scorer.key_and_composition of the key's pool SMILES), for the two-stage
    variant's groups (adjusted_score). Raises when a key is in no table or has two compositions."""
    if not _COMPOSITIONS:
        parts = [pd.read_parquet(p, columns=["candidate_key", "composition"]).drop_duplicates() for p in sorted(MERGE_BUILD.glob("rerank_t*.parquet"))]
        d = pd.concat(parts, ignore_index=True).drop_duplicates()
        d["candidate_key"] = d["candidate_key"].astype(str)
        dup = d["candidate_key"].duplicated(keep=False)
        _COMPOSITIONS.update(zip(d.loc[~dup, "candidate_key"], d.loc[~dup, "composition"]))
        _COMPOSITIONS.update({k: "<two compositions>" for k in d.loc[dup, "candidate_key"]})
    out = np.array([_COMPOSITIONS.get(str(k), "<missing>") for k in keys], dtype=object)
    bad = [k for k, c in zip(keys, out) if c in ("<missing>", "<two compositions>")]
    if bad:
        raise ValueError(f"{len(bad)} candidate keys without one composition in {MERGE_BUILD}/rerank_t*.parquet, e.g. {bad[:3]}")
    return np.array([None if (c is None or (isinstance(c, float) and np.isnan(c))) else c for c in out], dtype=object)


def adjusted_score(t: Tier, score: np.ndarray, adjust: dict | None) -> np.ndarray:
    """A two-stage variant's second stage on a table's rows, the mirror of the hook in predict.rerank.Reranker.lists
    (predict/adjust.py, Adjustment.table: the same per-list computation): `score` (the model's margin per row) with
    GLACIER's terms added inside each list's same-formula groups. `adjust` is the variant's rerank.adjust; None (every
    other variant) returns `score` unchanged. `t` must carry the adjustment's columns (rankers.stack.StackTier with the
    glacier scorer among its scorers); the groups' compositions come from candidate_compositions."""
    if not adjust:
        return score
    from predict.adjust import from_config
    a = from_config(adjust)
    extra = getattr(t, "extra", {})
    missing = [c for c in a.columns if c not in extra]
    if missing:
        raise ValueError(f"the table lacks the adjustment's columns {missing} (load it with the scorer that computes them)")
    F = np.column_stack([extra[c] for c in a.columns])
    scored = ~np.isnan(F[:, 0])
    comps = np.full(t.n, None, dtype=object)
    comps[scored] = candidate_compositions(t.keys[scored])
    return a.table(np.asarray(score, np.float64), t.group, t.position, comps, F)


def rr_by_condition(t: Tier, key: np.ndarray, rows: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """{condition: (n_molecules,) reciprocal rank}, the first accepted row within 25 of the re-ordered lists; `rows`
    restricts to a subset of the table's rows (the order is computed within it)."""
    sel = np.arange(t.n) if rows is None else rows
    r = new_ranks(t.group[sel], t.position[sel], key[sel])
    ok = t.y[sel] & (r <= TOP)
    best = np.full(len(CONDITIONS) * len(t.ids), TOP + 1)
    np.minimum.at(best, t.group[sel][ok], r[ok])
    rr = np.where(best <= TOP, 1.0 / best, 0.0).reshape(len(CONDITIONS), len(t.ids))
    present = set(t.cond_code[sel])
    return {c: rr[i] for i, c in enumerate(CONDITIONS) if i in present}


def mix(rr: dict, name: str) -> np.ndarray:
    w1, w2, _ = MIXES[name]
    return w1 * rr["class1"] + w2 * rr["class2"]


def r4(x) -> float:
    return round(float(x), 4)


def interval(v) -> list:
    return [r4(x) for x in bootstrap_ci(np.asarray(v, float))]


def paired(a, b, ids) -> dict:
    d = paired_difference(pd.DataFrame({"molecule_id": ids, "rr": a}), pd.DataFrame({"molecule_id": ids, "rr": b}))
    return {"n": d["n"], "difference": r4(d["difference"]), "ci95": [r4(x) for x in d["ci95"]], "share_positive": round(d["share_positive"], 3)}


def reading(rr: dict, ids, with_intervals: bool = True, keep: np.ndarray | None = None) -> dict:
    """Per condition MRR@25 (with intervals) and the four mixes, over the molecules `keep` (all when None)."""
    k = np.ones(len(ids), bool) if keep is None else keep
    out = {"n": int(k.sum()), "conditions": {}, "mixes": {}}
    for c, v in rr.items():
        out["conditions"][c] = {"mrr": r4(v[k].mean())} | ({"ci95": interval(v[k])} if with_intervals else {})
    if "class1" in rr and "class2" in rr:
        for name in MIXES:
            v = mix(rr, name)[k]
            out["mixes"][SHORT[name]] = {"mrr": r4(v.mean())} | ({"ci95": interval(v)} if with_intervals else {})
    return out


def paired_reading(rr_a: dict, rr_b: dict, ids, keep: np.ndarray | None = None) -> dict:
    k = np.ones(len(ids), bool) if keep is None else keep
    out = {c: paired(rr_a[c][k], rr_b[c][k], ids[k]) for c in rr_a if c in rr_b}
    if "class1" in rr_a and "class2" in rr_a:
        out.update({SHORT[n]: paired(mix(rr_a, n)[k], mix(rr_b, n)[k], ids[k]) for n in MIXES})
    return out


def end_to_end_rr(label: str, tier: int, ids) -> dict[str, np.ndarray]:
    out = {}
    for c in CONDITIONS:
        p = BENCH_RESULTS / f"{label}_t{tier}_{c}.per_molecule.csv"
        out[c] = pd.read_csv(p, dtype={"molecule_id": str}).set_index("molecule_id")["rr"].reindex(ids).fillna(0.0).to_numpy(np.float64)
    return out


# ------------------------------------------------------------------------------------------------------------ the model

def logloss(y: np.ndarray, raw: np.ndarray, w: np.ndarray) -> float:
    """Weighted binary log-loss from raw scores (log-odds)."""
    return float(np.average(np.logaddexp(0.0, -raw) * y + np.logaddexp(0.0, raw) * (1 - y), weights=w))


def dmatrix(X: np.ndarray, y: np.ndarray, w: np.ndarray, qid: np.ndarray, objective: str, features):
    """An XGBoost DMatrix: row weights for binary:logistic; for rank:ndcg the rows sorted by query (qid: the condition
    and molecule) with one weight per query (its rows' weight). Returns (DMatrix, the row order used)."""
    import xgboost as xgb
    names = list(features)
    if objective == "binary:logistic":
        return xgb.DMatrix(X, label=y, weight=w, feature_names=names), np.arange(len(y))
    o = np.argsort(qid, kind="stable")
    q = qid[o]
    first = np.r_[True, q[1:] != q[:-1]]
    d = xgb.DMatrix(X[o], label=y[o], qid=q, feature_names=names)
    d.set_weight(w[o][first])
    return d, o


class Fitted:
    """A fitted model's margin: an XGBoost booster, or (the reference) a scikit-learn classifier."""

    def __init__(self, model, features, kind: str = "xgboost"):
        self.model, self.features, self.kind = model, list(features), kind

    def raw(self, X: np.ndarray) -> np.ndarray:
        if self.kind == "sklearn":
            return self.model.decision_function(X)
        import xgboost as xgb
        return self.model.predict(xgb.DMatrix(X, feature_names=self.features), output_margin=True)


def fit(X: np.ndarray, y: np.ndarray, w: np.ndarray, groups: np.ndarray, qid: np.ndarray, setting: dict, objective: str, features) -> tuple:
    """(the model refit on all rows, the rounds chosen, the best validation metric): the validation curve of 400 rounds
    on a grouped split of the training molecules, its best round, then a refit on all the rows with that many rounds."""
    import xgboost as xgb
    from sklearn.model_selection import GroupShuffleSplit
    tr, va = next(GroupShuffleSplit(n_splits=1, test_size=INNER_VALIDATION, random_state=0).split(X, y, groups))
    metric, best = METRIC[objective]
    params = {"objective": objective, "eval_metric": metric, **XGB_FIXED, **setting}
    dtr, _ = dmatrix(X[tr], y[tr], w[tr], qid[tr], objective, features)
    dva, _ = dmatrix(X[va], y[va], w[va], qid[va], objective, features)
    hist: dict = {}
    xgb.train(params, dtr, MAX_ITER, evals=[(dva, "val")], evals_result=hist, verbose_eval=False)
    curve = np.asarray(hist["val"][metric])
    n_best = int(np.argmin(curve) if best is min else np.argmax(curve)) + 1
    dall, _ = dmatrix(X, y, w, qid, objective, features)
    booster = xgb.train(params, dall, n_best)
    return Fitted(booster, features), n_best, round(float(curve[n_best - 1]), 6)


def fit_sklearn(X: np.ndarray, y: np.ndarray, w: np.ndarray, groups: np.ndarray, setting: dict) -> tuple:
    """The reference: scikit-learn's HistGradientBoostingClassifier (the brief's first model), learning rate 0.05, the
    iterations chosen by the staged weighted log-loss on the same grouped split, refit on all rows."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupShuffleSplit
    tr, va = next(GroupShuffleSplit(n_splits=1, test_size=INNER_VALIDATION, random_state=0).split(X, y, groups))
    kw = {"learning_rate": LEARNING_RATE, "early_stopping": False, "random_state": 0, **setting}
    clf = HistGradientBoostingClassifier(max_iter=MAX_ITER, **kw).fit(X[tr], y[tr], sample_weight=w[tr])
    curve = [logloss(y[va], raw, w[va]) for raw in clf.staged_decision_function(X[va])]
    n_best = int(np.argmin(curve)) + 1
    final = HistGradientBoostingClassifier(max_iter=n_best, **kw).fit(X, y, sample_weight=w)
    return Fitted(final, FEATURES, "sklearn"), n_best, round(float(min(curve)), 6)


def cross_validate(t2: Tier, features, setting: dict, class2: float, objective: str = "binary:logistic", sklearn: bool = False,
                   test_matrix: np.ndarray | None = None) -> tuple[np.ndarray, list]:
    """The out-of-fold scores of every tier-2 row (5-fold GroupKFold over molecules) and the folds' rounds. `test_matrix`
    (rows and features as t2.matrix(features)), when given, is what each fold's test rows are scored on (rankers/stack.py:
    the frag2 columns of the per-fold loss tables, rankers/folds.py); the fits read t2.matrix(features)."""
    from sklearn.model_selection import GroupKFold
    X, y, w = t2.matrix(features), t2.y.astype(int), t2.weights(class2)
    Xt = X if test_matrix is None else test_matrix
    if Xt.shape != X.shape:
        raise ValueError(f"test_matrix {Xt.shape} against {X.shape}")
    score = np.full(t2.n, np.nan)
    iters = []
    for tr, te in GroupKFold(n_splits=FOLDS).split(X, y, t2.mol):
        if sklearn:
            m, n_best, _ = fit_sklearn(X[tr], y[tr], w[tr], t2.mol[tr], setting)
        else:
            m, n_best, _ = fit(X[tr], y[tr], w[tr], t2.mol[tr], t2.group[tr], setting, objective, features)
        score[te] = m.raw(Xt[te])
        iters.append(n_best)
    return score, iters


def variant_readings(t: Tier, score: np.ndarray, with_intervals: bool = False) -> dict:
    return {v: reading(rr_by_condition(t, order_key(t, score, v)), t.ids, with_intervals) for v in VARIANTS}


def select(grid_records: list) -> dict:
    """The objective, grid point, weighting and variant with the best tier-2 out-of-fold 20/40/40 mix (unrounded; the
    first in grid order on an exact tie)."""
    cands = [(r, v) for r in grid_records for v in VARIANTS]
    r, v = max(cands, key=lambda rv: (rv[0]["_mix"][rv[1]], -cands.index(rv)))
    return {"objective": r["objective"], "max_depth": r["setting"]["max_depth"], "min_child_weight": r["setting"]["min_child_weight"],
            "weighting": r["weighting"], "variant": v, "t2_cv_20/40/40": r4(r["_mix"][v])}


# ------------------------------------------------------------------------------------------------- the fragment check

def fragments_alone(t: Tier, seed: int = 0) -> dict:
    """Class 2: S4's first 100 ordered by each fragment feature alone (ties by S4's position), by the ranker's score
    alone, at random (one seeded permutation per molecule), and in S4's order; MRR@25. Plus the feature's distribution
    for answers and non-answers and, within molecules, the share of (answer, non-answer) pairs the answer wins."""
    rows = np.flatnonzero(t.cond == "class2")
    out = {"orders": {}, "distribution": {}}
    rng = np.random.default_rng(seed)
    keys = {"S4's order": None, "random": rng.random(t.n), "ranker_score": t.X[:, FEATURES.index("ranker_score")]}
    for f in ("frag_explained_mean", "frag_explained_max", "frag_peaks_mean", "frag_peaks_max"):
        keys[f] = np.nan_to_num(t.X[:, FEATURES.index(f)], nan=-1.0)
    for name, k in keys.items():
        rr = rr_by_condition(t, order_key(t, k, "A"), rows)["class2"]
        out["orders"][name] = {"mrr": r4(rr.mean()), "ci95": interval(rr), "_rr": rr}
    base = out["orders"]["random"]["_rr"]
    for name in keys:
        out["orders"][name]["vs_random"] = paired(out["orders"][name]["_rr"], base, t.ids)
        out["orders"][name]["vs_ranker"] = paired(out["orders"][name]["_rr"], out["orders"]["ranker_score"]["_rr"], t.ids)
    for f in ("frag_explained_mean", "frag_peaks_mean"):
        x = t.X[rows, FEATURES.index(f)]
        y = t.y[rows]
        d = {}
        for lab, m in (("answers", y), ("non-answers", ~y)):
            v = x[m & ~np.isnan(x)]
            d[lab] = {"n": int(m.sum()), "mean": r4(v.mean()), "quartiles": [r4(q) for q in np.percentile(v, [25, 50, 75])], "nan": int((m & np.isnan(x)).sum())}
        # within-molecule pairs: for each molecule with an answer row, the share of its non-answer rows below the answer
        mol = t.mol[rows]
        wins = []
        for i in np.unique(mol[y]):
            g = mol == i
            a, b = x[g & y], x[g & ~y]
            a, b = a[~np.isnan(a)], b[~np.isnan(b)]
            if len(a) and len(b):
                wins.append(((a[:, None] > b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean()))
        d["answer_wins_within_molecule"] = r4(np.mean(wins))
        d["molecules_with_answer"] = len(wins)
        out["distribution"][f] = d
    return out


# ------------------------------------------------------------------------------------------------------------- the run

def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, list):
        return [strip(v) for v in o]
    return o


def tier1_readings(t1: Tier, t1r: Tier, score1: np.ndarray, score1r: np.ndarray, variant: str) -> dict:
    """Tier 1: plain (the five conditions, the mixes, the np slice and the linked subset, paired against S4 and S0) and
    re-tiered (class 2 on the would-be-A molecules from the plain table, on the would-be-B ones from the re-tiered table,
    paired against S4)."""
    s5 = rr_by_condition(t1, order_key(t1, score1, variant))
    s4 = rr_by_condition(t1, order_key(t1, None, variant))
    s0 = end_to_end_rr(S0_LABEL, 1, t1.ids)
    out = {"S5": reading(s5, t1.ids), "S4": reading(s4, t1.ids), "S0": reading(s0, t1.ids), "S5 - S4": paired_reading(s5, s4, t1.ids),
           "S5 - S0": paired_reading(s5, s0, t1.ids), "subsets": {}}
    for g, keep in t1.subsets().items():
        out["subsets"][g] = {"S5": reading(s5, t1.ids, keep=keep), "S4": reading(s4, t1.ids, keep=keep), "S0": reading(s0, t1.ids, keep=keep),
                             "S5 - S4": paired_reading(s5, s4, t1.ids, keep), "S5 - S0": paired_reading(s5, s0, t1.ids, keep)}
    wb = would_be_groups(t1.ids)
    a5, a4 = s5["class2"][wb["A"]], s4["class2"][wb["A"]]
    b5 = rr_by_condition(t1r, order_key(t1r, score1r, variant))["class2"]
    b4 = rr_by_condition(t1r, order_key(t1r, None, variant))["class2"]
    order_b = pd.Series(np.arange(len(t1r.ids)), index=t1r.ids)
    ids_b = t1.ids[wb["B"]]
    missing = [m for m in ids_b if m not in order_b.index]  # no accepted answer in its windows: nothing to re-tier, the plain rows hold
    idx = order_b.reindex(ids_b).to_numpy()
    p5, p4 = s5["class2"][wb["B"]], s4["class2"][wb["B"]]
    b5 = np.array([b5[int(i)] if not np.isnan(i) else p for i, p in zip(idx, p5)])
    b4 = np.array([b4[int(i)] if not np.isnan(i) else p for i, p in zip(idx, p4)])
    out["retier"] = {"would_be_A": {"n": int(wb["A"].sum()), "S5": r4(a5.mean()), "S4": r4(a4.mean()), "S5 - S4": paired(a5, a4, t1.ids[wb["A"]])},
                     "would_be_B": {"n": len(ids_b), "without_rows": len(missing), "S5": r4(b5.mean()), "S4": r4(b4.mean()), "S5 - S4": paired(b5, b4, ids_b)},
                     "plain_would_be_B": {"S5": r4(s5["class2"][wb["B"]].mean()), "S4": r4(s4["class2"][wb["B"]].mean())}}
    out["_rr"] = {"S5": s5, "S4": s4}
    return out


def importances(model, t1: Tier, features, variant: str, repeats: int = 3) -> list:
    """Permutation importances on tier 1: the drop of the 20/40/40 mix (class1 and class2 rows) when one feature's column
    is shuffled across those rows, the mean over `repeats` seeds; and the weighted log-loss's rise (of the margin read
    as log-odds, meaningful for binary:logistic)."""
    rows = np.flatnonzero(np.isin(t1.cond, ("class1", "class2")))
    X = t1.matrix(features)[rows]
    y, w = t1.y[rows].astype(int), t1.weights(2.0)[rows]
    base_raw = model.raw(X)
    full = np.zeros(t1.n)
    full[rows] = base_raw
    base_mix = float(mix(rr_by_condition(t1, order_key(t1, full, variant), rows), "mostly new (20/40/40)").mean())
    base_ll = logloss(y, base_raw, w)
    out = []
    for j, f in enumerate(features):
        drops, lls = [], []
        for s in range(repeats):
            Xp = X.copy()
            Xp[:, j] = np.random.default_rng(s).permutation(Xp[:, j])
            raw = model.raw(Xp)
            full[rows] = raw
            drops.append(base_mix - float(mix(rr_by_condition(t1, order_key(t1, full, variant), rows), "mostly new (20/40/40)").mean()))
            lls.append(logloss(y, raw, w) - base_ll)
        out.append({"feature": f, "mix_drop": r4(np.mean(drops)), "mix_drop_sd": r4(np.std(drops)), "logloss_rise": round(float(np.mean(lls)), 5)})
    return sorted(out, key=lambda d: -d["mix_drop"])


def xgb_version() -> str:
    import xgboost
    return xgboost.__version__


def expectation(doc: dict) -> dict:
    """The expectation rule of docs/merges/merge_reranker.md, section 4, items 1 to 4 (item 5 is the dry run's, item 6 the
    reviewer's), on the tables' readings at the chosen variant."""
    t1, t2 = doc["t1"], doc["t2_cv"]
    d1 = t1["S5 - S4"]["20/40/40"]
    wa, wb = t1["retier"]["would_be_A"]["S5 - S4"], t1["retier"]["would_be_B"]["S5 - S4"]
    d2 = t2["S5 - S4"]["20/40/40"]
    dnp = t1["subsets"]["np"]["S5 - S4"]["20/40/40"]
    excl = lambda d: d["ci95"][0] > 0 or d["ci95"][1] < 0  # noqa: E731
    return {"1": {"rule": "tier 1, 20/40/40, paired S5 - S4 above +0.011 with the 95 % interval excluding zero", "value": d1,
                  "holds": bool(d1["difference"] > 0.011 and d1["ci95"][0] > 0)},
            "2": {"rule": "tier 1 re-tiered class 2: S5 - S4 at least -0.005 on the would-be-A group and at least 0 on the would-be-B group",
                  "would_be_A": wa, "would_be_B": wb, "holds": bool(wa["difference"] >= -0.005 and wb["difference"] >= 0)},
            "3": {"rule": "tier 2 grouped CV, 20/40/40: S5 - S4 above +0.004 with the interval excluding zero", "value": d2,
                  "holds": bool(d2["difference"] > 0.004 and d2["ci95"][0] > 0)},
            "4": {"rule": "the np slice's 20/40/40 reading does not fall by more than 0.056", "value": dnp, "holds": bool(dnp["difference"] >= -0.056)},
            "note": "the values are the tables' readings; the end-to-end run reproduces them (end_to_end); item 5 is the dry run's, item 6 the reviewer's",
            "interval_excludes_zero": {"1": excl(d1), "3": excl(d2)}}


def main_run(args) -> None:
    t_all = time.time()
    doc = {"definition": {"features": list(FEATURES), "model": "XGBoost " + xgb_version(), "objectives": list(OBJECTIVES), "grid": GRID, "fixed": XGB_FIXED,
                          "weightings": {k: {"class2": v, "each_class1_condition": 0.25} for k, v in WEIGHTINGS.items()},
                          "max_rounds": MAX_ITER, "inner_validation": INNER_VALIDATION, "early_stopping_metric": {k: v[0] for k, v in METRIC.items()}, "folds": FOLDS,
                          "selection": "tier 2 out-of-fold 20/40/40 mix of class1 and class2 (class 3 as 0), over the objectives, the grid, the weightings and the variants",
                          "variants": {"A": "the full re-rank of S4's first 100", "B": "leader-safe: S4's first key kept when it is a library hit at or above the cutoff"}}}
    feat_doc = json.loads((RESULTS / "rerank_features.json").read_text())
    doc["tables"] = {k: {kk: v[kk] for kk in ("rows", "molecules", "answer_in_top100", "answer_in_top25", "lists_shorter_than_100", "s4_check", "fragments", "retier")
                         if kk in v} for k, v in feat_doc.items() if k.startswith("t")}
    t0 = time.time()
    t1, t2, t1r = Tier(1), Tier(2), Tier(1, retier=True)
    log(f"tables: t1 {t1.n:,} rows, t2 {t2.n:,}, t1 re-tiered {t1r.n:,} ({time.time() - t0:.0f} s)")
    # the fragment check alone
    doc["fragments"] = {"cost": {k: feat_doc[k]["fragments"] for k in ("t1", "t2") if k in feat_doc},
                        "alone": {"t1": fragments_alone(t1), "t2": fragments_alone(t2)}}
    log("fragments alone: " + ", ".join(f"t{t} {doc['fragments']['alone'][f't{t}']['orders']['frag_explained_mean']['mrr']}" for t in (1, 2)))
    # the grid
    grid = []
    for objective in OBJECTIVES:
        for wname, c2 in WEIGHTINGS.items():
            for setting in GRID:
                t0 = time.time()
                score, iters = cross_validate(t2, FEATURES, setting, c2, objective)
                rec = {"objective": objective, "setting": setting, "weighting": wname, "n_iter_by_fold": iters, "variants": variant_readings(t2, score),
                       "seconds": round(time.time() - t0, 1)}
                rec["_mix"] = {v: float(mix(rr_by_condition(t2, order_key(t2, score, v)), "mostly new (20/40/40)").mean()) for v in VARIANTS}
                rec["_score"] = score
                grid.append(rec)
                log(f"CV {objective} {wname} {setting}: 20/40/40 A {rec['_mix']['A']:.4f} B {rec['_mix']['B']:.4f}, rounds {iters} ({rec['seconds']} s)")
    s4_t2 = rr_by_condition(t2, order_key(t2, None, "A"))
    doc["cv"] = {"S4": reading(s4_t2, t2.ids, with_intervals=False), "grid": grid}
    choice = select(grid)
    doc["cv"]["choice"] = choice
    log(f"chosen: {choice}")
    objective = choice["objective"]
    setting = {"max_depth": choice["max_depth"], "min_child_weight": choice["min_child_weight"]}
    c2, variant = WEIGHTINGS[choice["weighting"]], choice["variant"]
    rec = next(r for r in grid if r["objective"] == objective and r["setting"] == setting and r["weighting"] == choice["weighting"])
    s5_t2 = rr_by_condition(t2, order_key(t2, rec["_score"], variant))
    s0_t2 = end_to_end_rr(S0_LABEL, 2, t2.ids)
    doc["t2_cv"] = {"S5": reading(s5_t2, t2.ids), "S4": reading(s4_t2, t2.ids), "S0": reading(s0_t2, t2.ids), "S5 - S4": paired_reading(s5_t2, s4_t2, t2.ids),
                    "S5 - S0": paired_reading(s5_t2, s0_t2, t2.ids), "other_variant": {v: reading(rr_by_condition(t2, order_key(t2, rec["_score"], v)), t2.ids, False)
                                                                                     for v in VARIANTS if v != variant}}
    # the final model, its exports and their check
    t0 = time.time()
    model, n_best, val = fit(t2.matrix(FEATURES), t2.y.astype(int), t2.weights(c2), t2.mol, t2.group, setting, objective, FEATURES)
    doc["model"] = {"objective": objective, "setting": setting, "weighting": choice["weighting"], "variant": variant, "n_rounds": n_best,
                    "inner_validation_metric": {METRIC[objective][0]: val}, "training_rows": t2.n, "training_molecules": len(t2.ids), "seconds": round(time.time() - t0, 1),
                    "path": str(MODEL.relative_to(ROOT)) if MODEL.is_relative_to(ROOT) else str(MODEL),
                    "xgboost_path": str(MODEL_XGB.relative_to(ROOT)) if MODEL_XGB.is_relative_to(ROOT) else str(MODEL_XGB), "xgboost": xgb_version()}
    from predict.rerank import TreeModel, export_xgb
    model.model.save_model(str(MODEL_XGB))
    model_doc = export_xgb(model.model, FEATURES, {"brief": "docs/merges/merge_reranker.md", "trained_on": "tier 2, all five conditions (build/merge/rerank_t2.parquet)",
                                                    "weighting": choice["weighting"], "variant": variant, "selection": choice, "xgboost": xgb_version(),
                                                    "script": "benchmark/merge_rerank.py"})
    MODEL.write_text(json.dumps(model_doc) + "\n")
    jm = TreeModel.read(MODEL)
    X1 = t1.matrix(FEATURES)
    xm = model.raw(X1)
    jr = jm.raw(X1)
    check = {"rows": int(len(X1)), "max_abs_difference_margin": float(np.abs(xm.astype(np.float64) - jr.astype(np.float64)).max()), "tolerance": 1e-6}
    if objective == "binary:logistic":
        import xgboost as xgb
        p_x = model.model.predict(xgb.DMatrix(X1, feature_names=list(FEATURES)))
        check["max_abs_difference_proba"] = float(np.abs(p_x.astype(np.float64) - jm.proba(X1)).max())
    check["pass"] = all(check[k] <= 1e-6 for k in check if k.startswith("max_abs"))
    doc["model"]["json_check"] = check
    log(f"model: {doc['model']}")
    if not check["pass"]:
        raise SystemExit("the JSON predictor disagrees with XGBoost's predict")
    score1 = xm.astype(np.float64)
    score1r = model.raw(t1r.matrix(FEATURES)).astype(np.float64)
    doc["t1"] = tier1_readings(t1, t1r, score1, score1r, variant)
    doc["t1"]["other_variant"] = {v: reading(rr_by_condition(t1, order_key(t1, score1, v)), t1.ids, False) for v in VARIANTS if v != variant}
    log(f"tier 1: S5 - S4 20/40/40 {doc['t1']['S5 - S4']['20/40/40']}; re-tiered {doc['t1']['retier']}")
    # the scikit-learn reference line
    t0 = time.time()
    ref = SKLEARN_REFERENCE
    sc_ref, it_ref = cross_validate(t2, FEATURES, ref["setting"], WEIGHTINGS[ref["weighting"]], sklearn=True)
    m_ref, n_ref, _ = fit_sklearn(t2.matrix(FEATURES), t2.y.astype(int), t2.weights(WEIGHTINGS[ref["weighting"]]), t2.mol, ref["setting"])
    r_ref = tier1_readings(t1, t1r, m_ref.raw(X1), m_ref.raw(t1r.matrix(FEATURES)), variant)
    import sklearn
    doc["sklearn_reference"] = {**ref, "variant": variant, "sklearn": sklearn.__version__, "cv_iterations_by_fold": it_ref, "n_iter": n_ref,
                                "t2_cv": reading(rr_by_condition(t2, order_key(t2, sc_ref, variant)), t2.ids, False),
                                "t1": {k: r_ref[k] for k in ("S5", "S5 - S4", "retier")}, "seconds": round(time.time() - t0, 1)}
    log(f"scikit-learn reference: {doc['sklearn_reference']['t2_cv']['mixes']['20/40/40']}, t1 {r_ref['S5']['mixes']['20/40/40']}")
    # importances
    t0 = time.time()
    doc["importances"] = importances(model, t1, FEATURES, variant)
    log(f"importances ({time.time() - t0:.0f} s): {doc['importances'][:10]}")
    # ablations
    doc["ablations"] = {}
    for name, spec in ABLATIONS.items():
        t0 = time.time()
        feats = [f for f in FEATURES if f not in spec.get("drop", ())] + list(spec.get("add", ()))
        score, iters = cross_validate(t2, feats, setting, c2, objective)
        a_t2 = rr_by_condition(t2, order_key(t2, score, variant))
        m, nb, _ = fit(t2.matrix(feats), t2.y.astype(int), t2.weights(c2), t2.mol, t2.group, setting, objective, feats)
        r1 = tier1_readings(t1, t1r, m.raw(t1.matrix(feats)).astype(np.float64), m.raw(t1r.matrix(feats)).astype(np.float64), variant)
        doc["ablations"][name] = {"features": feats, "n_iter": nb, "cv_n_iter_by_fold": iters, "t2_cv": reading(a_t2, t2.ids, False),
                                  "t2_cv_minus_S5": paired_reading(a_t2, s5_t2, t2.ids), "t1": {k: r1[k] for k in ("S5", "S5 - S4", "retier")},
                                  "t1_minus_S5": paired_reading(r1["_rr"]["S5"], doc["t1"]["_rr"]["S5"], t1.ids),
                                  "t1_np": {k: r1["subsets"]["np"][k] for k in ("S5", "S5 - S4")}, "seconds": round(time.time() - t0, 1)}
        log(f"ablation {name}: t1 20/40/40 {r1['S5']['mixes']['20/40/40']['mrr']}, re-tiered B {r1['retier']['would_be_B']}, t2 {doc['ablations'][name]['t2_cv']['mixes']['20/40/40']} ({time.time() - t0:.0f} s)")
    doc["expectation"] = expectation(doc)
    doc["seconds"] = round(time.time() - t_all, 1)
    if OUT.exists():
        old = json.loads(OUT.read_text())
        for k in ("end_to_end", "dry_run", "formula_group_check", "review"):  # the readings of --end-to-end, --dry-run, --checks and the review
            if k in old:
                doc[k] = old[k]
    OUT.write_text(json.dumps(strip(doc), indent=1) + "\n")
    log(f"wrote {OUT}, {MODEL} and {MODEL_XGB} ({doc['seconds']} s)")


SPLIT_CAUSES = (  # a composition with more than one group size, by the spread of its candidates' pool masses (Da)
    (1e-6, "one mass, read against two windows"),  # a fill-only candidate, a hit outside the window, tier B between 5 and 10 ppm
    (2e-4, "masses below 0.2 mDa apart"),  # PubChem's five-decimal masses and isotope table against RDKit's
    (1.5e-3, "electron masses apart"),  # charged structures: PubChem's masses carry the electron, the base rows' (RDKit) do not
    (np.inf, "different formulas"),  # one heavy-atom composition, different hydrogen counts
)


def pool_masses(keys) -> dict:
    """{key: (exact_mass, base row)} from the pool (base: a library or COCONUT row, whose mass is RDKit's)."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from predict import POOL
    f = pq.ParquetFile(POOL)
    vs = pa.array(sorted(set(keys)), pa.large_string())
    out = {}
    for i in range(f.num_row_groups):
        t = f.read_row_group(i, columns=["molecule_key", "exact_mass", "in_library", "in_coconut"])
        m = pc.is_in(t.column("molecule_key"), value_set=vs)
        if pc.any(m).as_py():
            d = t.filter(m).to_pandas()
            out.update(zip(d["molecule_key"], zip(d["exact_mass"], d["in_library"] | d["in_coconut"])))
    return out


def formula_group_check() -> dict:
    """The formula-group feature (the window's candidates of the candidate's exact mass to 1e-5 Da) against the scorer's
    heavy-atom compositions on the tables' class-2 rows: within each molecule's first 100, the share of compositions whose
    candidates all have one group size, and the pairs of different compositions that share both a group size and a mass
    error (to 1e-6 ppm). The compositions with more than one group size are classed by the spread of their candidates'
    pool masses (SPLIT_CAUSES), for all of them and for the answers' compositions (the answers are library rows, whose
    masses are RDKit's, while most other candidates are PubChem rows: a split there is a membership artifact)."""
    out = {}
    for tier in (1, 2):
        df = pd.read_parquet(MERGE_BUILD / f"rerank_t{tier}.parquet", columns=["condition", "molecule_id", "candidate_key", "composition", "formula_group",
                                                                              "mass_error_ppm", "is_answer"])
        df = df[df["condition"] == "class2"].dropna(subset=["composition"])
        per = df.groupby(["molecule_id", "composition"])["formula_group"].nunique()
        df["me"] = df["mass_error_ppm"].round(6)
        shared = df.drop_duplicates(["molecule_id", "composition"]).groupby(["molecule_id", "formula_group", "me"])["composition"].nunique()
        rec = {"compositions": int(len(per)), "with_one_group_size": int((per == 1).sum()), "share": round(float((per == 1).mean()), 5),
               "mass_and_group_shared_by_two_compositions": int((shared > 1).sum())}
        split = per[per > 1].reset_index()[["molecule_id", "composition"]]
        rows = df.merge(split, on=["molecule_id", "composition"])
        masses = pool_masses(rows["candidate_key"])
        rows["mass"] = rows["candidate_key"].map(lambda k: masses[k][0])
        spread = rows.groupby(["molecule_id", "composition"])["mass"].agg(lambda m: float(m.max() - m.min()))
        cause = spread.map(lambda x: next(name for lim, name in SPLIT_CAUSES if x < lim))
        answers = df[df["is_answer"]][["molecule_id", "composition"]].drop_duplicates()
        a_split = answers.merge(split, on=["molecule_id", "composition"])
        a_cause = cause.reindex(pd.MultiIndex.from_frame(a_split))
        rec["split_by_cause"] = {name: int((cause == name).sum()) for _, name in SPLIT_CAUSES}
        rec["answer_compositions"] = int(len(answers))
        rec["answer_compositions_split"] = int(len(a_split))
        rec["answer_split_by_cause"] = {name: int((a_cause == name).sum()) for _, name in SPLIT_CAUSES}
        rec["other_compositions_split"] = int(len(split) - len(a_split))
        rec["other_compositions"] = int(len(per) - len(answers))
        out[f"t{tier}"] = rec
    out["note"] = ("the answers' compositions split more often than the others' (answer_compositions_split / answer_compositions against "
                   "other_compositions_split / other_compositions), mostly by electron masses and window reads; formula_group's permutation "
                   "importance is about 0 (importances), so the artifact moves no reading")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tables", action="store_true")
    ap.add_argument("--end-to-end", action="store_true")
    ap.add_argument("--checks", action="store_true", help="the formula-group check, into reranker.json")
    ap.add_argument("--dry-run", action="store_true", help="merge_rerank's dry run (results/kaggle/dry_run.json) and the rule's item 5, into reranker.json")
    args = ap.parse_args()
    if args.dry_run:
        doc = json.loads(OUT.read_text())
        d = json.loads((ROOT / "results" / "kaggle" / "dry_run.json").read_text())["merge_rerank"]
        doc["dry_run"] = {"ran": d["ran"], "git_commit": d["git_commit"], "code_dataset_built": d["code_dataset_built"], "kernel_s": d["kernel_s"],
                          "predict_total_s": d["predict_total_s"], "rerank_s": d["stages_s"].get("rerank"), "placeholder": d["placeholder"],
                          "placeholder_mrr": d["placeholder"]["mrr"], "holds": bool(d["placeholder"]["mrr"] >= 0.99),
                          "rule": "item 5: the dry run passes with the placeholder MRR at or above 0.99 for the chosen variant",
                          "variant": json.loads((ROOT / "predict" / "merge_params.json").read_text())["variants"]["merge_rerank"]["rerank"]["variant"]}
        doc["expectation"]["5"] = {"rule": doc["dry_run"]["rule"], "value": doc["dry_run"]["placeholder_mrr"], "holds": doc["dry_run"]["holds"]}
        OUT.write_text(json.dumps(doc, indent=1) + "\n")
        print(doc["dry_run"])
        return
    if args.checks:
        doc = json.loads(OUT.read_text())
        doc["formula_group_check"] = formula_group_check()
        OUT.write_text(json.dumps(doc, indent=1) + "\n")
        print(doc["formula_group_check"])
        return
    if args.tables:
        from benchmark.merge_rerank_tables import tables
        print(tables(json.loads(OUT.read_text())))
        return
    if args.end_to_end:
        from benchmark.merge_rerank_tables import end_to_end
        doc = json.loads(OUT.read_text())
        doc["end_to_end"] = end_to_end(doc)
        OUT.write_text(json.dumps(doc, indent=1) + "\n")
        return
    main_run(args)


if __name__ == "__main__":
    main()
