"""The tree re-ranker over S4's candidates (docs/merges/merge_reranker.md, sections 2 and 3): the method merge_rerank (S5).

Per molecule: S4's order (predict/merge.py, merge_prior: the promoted library hits, the window by z(score) + 0.15 pop,
the other hits, the fill) read to its first TOP (100) keys (a variant's rerank block may set `top` and `keep`, the
kept window candidates, scope_of; and `scorer_extra`, options passed to its scorers through Context.extra, such as
GLACIER's `glacier_top_positions`; without them the scope is TOP and KEEP_RERANK, as before); the fragment check of predict/fragments.py on those
candidates; one feature vector per candidate (`features`, the one function the benchmark's table
benchmark/rerank_features.py and the method both call, so that training and serving cannot drift); the gradient-boosted
trees' score (`TreeModel`, a numpy predictor of our JSON export of an XGBoost booster, so that inference needs
neither XGBoost nor a version match); the variant's order; one guess per metric key (a key whose SMILES has the
metric key of an earlier one is left out, predict.merge.dedup_by_metric_key, since 2 November 2026; `rerank.dedup` false
turns it off); no guess without a metric key (a SMILES RDKit or InChI cannot take, since 3 November 2026, whatever
`rerank.dedup` says); the cut at 25 (the fallback guess when the list is empty, as for every merge method). A two-stage variant
(rerank.adjust, predict/adjust.py; absent for every other variant, which it leaves unchanged) adds GLACIER's terms to the
trees' scores inside each list's same-formula groups before the order, its trees reading the columns other than GLACIER's. Candidates beyond the first TOP keep S4's order behind them; a list cut
at 25 never reaches them, since the first TOP fill it whenever S4's list is that long. An export may read a declared
subset of the variant's columns and carry a documentation prior (predict/prior.py, results/rankers/gate/README.md); its
variant then sets rerank.prior_beta, and the order reads the trees' margin plus prior_beta times the prior. A matrix
scorer (predict/scorers/gate.py) reads columns of the matrix the earlier scorers have assembled.

The variants (merge_params.json, variants.merge_rerank.rerank.variant):
  A  the full re-rank: the first TOP by the model's score descending (ties by S4's position)
  B  leader-safe: S4's first key stays first when it is a library hit whose mean cosine reaches the cutoff (or the
     variant's rerank.leader_threshold, when given; rankers-regroup2); the rest of the first TOP is re-ranked

The features (FEATURES, in the model's column order; NaN where a value does not exist, which the trees route as they
learned to). Per candidate:
  ranker_score       the ranker's combined score as S4 orders it (the adduct-weighted mean cosine, tier B times 0.6)
  ranker_z           its z over the window S4 ordered it in (predict.merge.standardise: the main window, or the fill
                     window for a candidate only the fill holds; 0 for a flat window or a window of one)
  order_score        S4's window order score, ranker_z + 0.15 pop
  s4_rank            its position in S4's order (1 = first)
  window_margin      the window's best score minus its second (NaN below two candidates)
  window_size        the window's candidates
  formula_group      the window's candidates of the candidate's formula (its exact mass to 1e-5 Da: one heavy-atom
                     composition in a window narrower than a hydrogen is one formula)
  mass_error_ppm     |the candidate's exact mass - the consensus mass| / the consensus mass, in ppm
  tier_b, tier_factor  1 and 0.6 for a tier-B candidate, 0 and 1 for tier A and for a tier-C row (predict/merge.py step
                     4b: the trees see an undocumented tier-A-like row; results/rankers/tierc/README.md)
  pop, pop_pmid, pop_patent, n_taxa   log1p(PubMed articles) + log1p(patents), its two terms, log1p(organisms)
  lib_best_cosine, lib_mean_cosine     the library hit's best and mean cosine (0 for a candidate that is not a hit)
  lib_matching_share the share of the molecule's spectra whose best cosine to the candidate is above 0
  lib_n_rows         the molecule's spectra with a visible same-adduct row of the candidate
  lib_rank           its rank among the hits by mean cosine (ties by key; NaN for a candidate that is not a hit)
  lib_above_cutoff   its mean cosine reaches the cutoff (a promoted hit)
  ranker_max, ranker_min, ranker_wmean the largest and smallest per-spectrum cosine and the adduct-weighted mean before
                     the tier prior
  frag_*             predict/fragments.py's four: the explained intensity share and peak share, mean and max over spectra
Per molecule: n_spectra (its usable spectra) and positive_share (their share in positive mode).

Library membership is not a feature (no in_library, no visible-library flag, nothing from the pool's flags); the cosine
evidence is, and is 0 when no row matched.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from predict import adjust as second_stage
from predict import fragments
from predict import prior as prior_knob
from predict.merge import Hit, MergeRanker, MoleculeQuery, PoolCounts, dedup_by_metric_key, prefetch_metric_keys
from predict.submission import MAX_GUESSES

TOP = 100  # the re-ranker's scope: the first TOP keys of S4's order
KEEP_RERANK = 150  # window candidates kept per molecule, so that the first TOP of the order exist after promoted hits
FILL_BELOW_RERANK = KEEP_RERANK  # a fill window for every window that may not reach TOP keys by itself
VARIANT = "merge_rerank"
FEATURES = ("ranker_score", "ranker_z", "order_score", "s4_rank", "window_margin", "window_size", "formula_group", "mass_error_ppm",
            "tier_b", "tier_factor", "pop", "pop_pmid", "pop_patent", "n_taxa", "lib_best_cosine", "lib_mean_cosine", "lib_matching_share",
            "lib_n_rows", "lib_rank", "lib_above_cutoff", "ranker_max", "ranker_min", "ranker_wmean", *fragments.FEATURES, "n_spectra",
            "positive_share")
MODEL_FORMAT = "xgb-json-1"
PREFETCH_EXTRA = 5  # metric keys computed ahead beyond the cut, for the duplicates the cut skips (any further key is computed when read)


@dataclass
class MoleculeContext:
    """What the features need of one molecule besides the ranker's side: its ranker query, the fragment check's view of
    its spectra, the consensus mass, its spectrum count and positive share."""
    query: MoleculeQuery
    spectra: list
    n_spectra: int
    positive_share: float


def scope_of(rcfg: dict | None = None) -> tuple[int, int]:
    """(top, keep) of a variant's rerank block: `top`, the first keys of S4's order the re-ranker and its scorers see
    (TOP when absent), and `keep`, the window candidates kept per molecule (KEEP_RERANK when absent; it must exceed
    `top` by the promoted hits a list may hold, as KEEP_RERANK exceeds TOP). Without the two keys a variant's scope is
    exactly that of before (results/rankers/scope/README.md)."""
    rcfg = rcfg or {}
    top, keep = int(rcfg.get("top", TOP)), int(rcfg.get("keep", KEEP_RERANK))
    if keep < top:
        raise ValueError(f"rerank keep {keep} below top {top}: the first {top} keys of S4's order need at least as many kept window candidates")
    return top, keep


def side_kwargs(rcfg: dict | None = None) -> dict:
    """MergeRanker's arguments for the re-ranker's side (S4's side read to TOP with the detail the features need); with a
    variant's rerank block, its `keep` (scope_of) as the kept window candidates and the fill threshold, as
    FILL_BELOW_RERANK = KEEP_RERANK (without the key: KEEP_RERANK and FILL_BELOW_RERANK, as before)."""
    if rcfg is None or "keep" not in rcfg:
        return {"keep": KEEP_RERANK, "detail": True, "fill_below": FILL_BELOW_RERANK}
    keep = scope_of(rcfg)[1]
    return {"keep": keep, "detail": True, "fill_below": keep}


def molecule_context(query: MoleculeQuery, specs: list[dict]) -> MoleculeContext:
    """`specs`: the ranker's dicts of the molecule's usable spectra (mz, it, precursor, adduct), as for molecule_query."""
    views = [fragments.spectrum_view(s) for s in specs]
    pos = [v[2] for v in views if v is not None]
    return MoleculeContext(query, [v for v in views if v is not None and len(v[0])], len(specs), float(np.mean(pos)) if pos else float("nan"))


def top_keys(side: MergeRanker, molecule_id: str, hits: dict | None, forbidden=frozenset(), variant: str = VARIANT, top: int = TOP) -> list[str]:
    """S4's order of one molecule read to its first `top` keys (MergeRanker.keys of the prior order with a limit)."""
    return side.keys(variant, molecule_id, hits, forbidden, limit=top)


_FEATURE_MEMO: dict = {}  # (the spectra's digest, key, SMILES) -> (4,) fragment features, across calls (benchmark conditions)
FEATURE_MEMO_MAX = 2_000_000  # entries; cleared when full


def _spectra_digest(spectra: list) -> bytes:
    """A digest of a molecule's spectra as the fragment check reads them: every (m/z, intensity, polarity), in order."""
    import hashlib
    h = hashlib.blake2b(digest_size=16)
    for mz, it, pos in spectra:
        a, b = np.ascontiguousarray(mz, np.float64), np.ascontiguousarray(it, np.float64)
        h.update(len(a).to_bytes(8, "little"))
        h.update(a.tobytes())
        h.update(b.tobytes())
        h.update(b"+" if pos else b"-")
    return h.digest()


def fragment_features(cache: fragments.FragmentCache, side: MergeRanker, contexts: dict, keys_of: dict, processes: int = 1) -> dict:
    """{molecule_id: {key: (4,) fragment features}} for every molecule's keys: the fragment masses of the union of the
    keys through `cache` (computed for the keys it lacks), matched against each molecule's spectra. A candidate's
    features are a function of its fragment masses (of its SMILES) and the molecule's spectra only, so they are memoised
    by (the spectra's digest, key, SMILES) across calls: the benchmark's conditions share molecules and most of their
    candidates (results/rankers/perf/README.md); a memoised value is the computed one."""
    union = list(dict.fromkeys(k for ks in keys_of.values() for k in ks))
    masses = cache.get(union, side.smiles_of, processes)
    if len(_FEATURE_MEMO) > FEATURE_MEMO_MAX:
        _FEATURE_MEMO.clear()
    out = {}
    for mid, ks in keys_of.items():
        digest = _spectra_digest(contexts[mid].spectra)
        spectra = None
        row = {}
        for k in dict.fromkeys(ks):
            mk = (digest, k, side.smiles_of(k))
            f = _FEATURE_MEMO.get(mk)
            if f is None:
                if spectra is None:
                    spectra = fragments.PreparedSpectra(contexts[mid].spectra)
                f = _FEATURE_MEMO[mk] = fragments.candidate_features(masses[k], spectra)
            row[k] = f
        out[mid] = row
    return out


def _hit_columns(keys, hits: dict | None, n_spectra: int, cutoff: float) -> np.ndarray:
    """(n, 6): lib_best_cosine, lib_mean_cosine, lib_matching_share, lib_n_rows, lib_rank, lib_above_cutoff."""
    out = np.zeros((len(keys), 6))
    out[:, 4] = np.nan
    if not hits:
        return out
    rank = {k: i + 1 for i, k in enumerate(sorted(hits, key=lambda k: (-hits[k].mean, k)))}  # merge_list's order of the hits
    for j, k in enumerate(keys):
        h: Hit | None = hits.get(k)
        if h is None:
            continue
        out[j] = h.best, h.mean, h.n_matching / max(n_spectra, 1), h.n_rows, rank[k], float(h.mean >= cutoff)
    return out


def features(side: MergeRanker, ctx: MoleculeContext, keys: list[str], hits: dict | None, frag: dict, counts: PoolCounts, params: dict,
             cfg: dict) -> np.ndarray:
    """(len(keys), len(FEATURES)) float64: the feature vector of each of a molecule's candidates, `keys` in S4's order
    (the module docstring defines each column). `side` must hold the molecule's windows with detail (MergeRanker with
    detail=True); `frag` maps each key to its four fragment features; `cfg` is the variant's parameters (its
    prior_weight)."""
    mid = ctx.query.molecule_id
    n = len(keys)
    X = np.full((n, len(FEATURES)), np.nan)
    if n == 0:
        return X
    col = {c: i for i, c in enumerate(FEATURES)}
    w, f = side.window[mid], side.fill.get(mid)
    if w.detail is None:
        raise ValueError("the re-ranker needs the ranker side's detail (MergeRanker(..., detail=True))")
    prior, lam, cutoff = float(params["tier_prior"]), float(cfg["prior_weight"]), float(params["cutoff"])
    iw = {k: i for i, k in enumerate(w.keys)}
    jf = {k: i for i, k in enumerate(f.keys)} if f is not None else {}
    score, wmean, smax, smin, mass = (np.full(n, np.nan) for _ in range(5))
    tier_b, z, group = np.zeros(n), np.full(n, np.nan), np.full(n, np.nan)

    def from_window(win, idx: list, pos: list) -> None:
        d = win.detail
        if not idx:
            return
        idx, pos = np.array(idx), np.array(pos)
        for arr, name in ((score, "score"), (wmean, "wmean"), (smax, "smax"), (smin, "smin"), (mass, "mass")):
            arr[pos] = d[name][idx]
        tier_b[pos] = (win.tiers[idx] == "B").astype(float)
        z[pos] = (d["score"][idx] - d["mean"]) / d["sd"] if d["sd"] > 0 else 0.0
        group[pos] = group_size(d, d["mass"][idx])

    in_w, in_f, rest = ([], []), ([], []), []
    for j, k in enumerate(keys):
        if k in iw:
            in_w[0].append(iw[k]); in_w[1].append(j)
        elif k in jf:
            in_f[0].append(jf[k]); in_f[1].append(j)
        else:
            rest.append(j)
    from_window(w, *in_w)
    if f is not None:
        from_window(f, *in_f)
    if rest:  # library hits outside the kept windows: tier A, scored from their own embedding; z by the main window
        hd = side.hit_detail(ctx.query, [keys[j] for j in rest])
        r = np.array(rest)
        for arr, name in ((score, "score"), (wmean, "wmean"), (smax, "smax"), (smin, "smin"), (mass, "mass")):
            arr[r] = hd[name]
        d = w.detail
        z[r] = np.where(np.isnan(hd["score"]), np.nan, (hd["score"] - d["mean"]) / d["sd"] if d["sd"] > 0 else 0.0)
        group[r] = np.where(np.isnan(hd["mass"]), np.nan, group_size(d, np.nan_to_num(hd["mass"])))
    pop = counts.pop(keys)
    X[:, col["ranker_score"]] = score
    X[:, col["ranker_z"]] = z
    X[:, col["order_score"]] = z + lam * pop
    X[:, col["s4_rank"]] = np.arange(1, n + 1)
    X[:, col["window_margin"]] = w.detail["margin"]
    X[:, col["window_size"]] = w.size
    X[:, col["formula_group"]] = group
    m0 = ctx.query.mass
    X[:, col["mass_error_ppm"]] = np.abs(mass - m0) / m0 * 1e6
    X[:, col["tier_b"]] = tier_b
    X[:, col["tier_factor"]] = np.where(tier_b > 0, prior, 1.0)
    X[:, col["pop"]] = pop
    X[:, [col["pop_pmid"], col["pop_patent"], col["n_taxa"]]] = counts.parts(keys)
    lib = ["lib_best_cosine", "lib_mean_cosine", "lib_matching_share", "lib_n_rows", "lib_rank", "lib_above_cutoff"]
    X[:, [col[c] for c in lib]] = _hit_columns(keys, hits, ctx.n_spectra, cutoff)
    X[:, col["ranker_max"]] = smax
    X[:, col["ranker_min"]] = smin
    X[:, col["ranker_wmean"]] = wmean
    X[:, [col[c] for c in fragments.FEATURES]] = np.array([frag[k] for k in keys])
    X[:, col["n_spectra"]] = ctx.n_spectra
    X[:, col["positive_share"]] = ctx.positive_share
    return X


def group_size(detail: dict, masses) -> np.ndarray:
    """The window's candidates per exact mass (rounded to 1e-5 Da) of each mass: its formula group."""
    gm, gc = detail["group_mass"], detail["group_count"]
    q = np.round(np.asarray(masses, np.float64) * 1e5).astype(np.int64)
    if len(gm) == 0:
        return np.zeros(len(q))
    j = np.clip(np.searchsorted(gm, q), 0, len(gm) - 1)
    return np.where(gm[j] == q, gc[j], 0).astype(np.float64)


# ------------------------------------------------------------------------------------------------------------ the model

class TreeModel:
    """The JSON export of a fitted XGBoost booster (export_xgb), read with numpy only: the margin is the base margin plus
    one leaf value per tree, accumulated in float32 tree after tree from the base margin as XGBoost's CPU predictor does;
    a node sends a row to its default child when the feature is NaN, and left when the float32 feature is below the
    node's float32 split condition (XGBoost's strict comparison). For binary:logistic the probability is the logistic
    of the margin; for rank:ndcg the margin is the ranking score. `raw` walks the trees row by row in a compiled loop
    (_tree_margins, numba when available) with the same float32 comparisons and the same float32 sums in the same tree
    order as the vectorised numpy walk `raw_numpy`, so the two give the same bits (tests/test_rerank_trees.py); without
    numba `raw` is `raw_numpy` (results/rankers/perf/README.md)."""

    def __init__(self, doc: dict):
        if doc.get("format") != MODEL_FORMAT:
            raise ValueError(f"not a {MODEL_FORMAT} model")
        self.doc = doc
        self.features = tuple(doc["features"])
        self.objective = doc["objective"]
        self.base_margin = np.float32(doc["base_margin"])
        self.trees = [{k: np.asarray(t[k], dt) for k, dt in (("feature", np.int64), ("threshold", np.float32), ("default_left", bool),
                                                              ("left", np.int64), ("right", np.int64), ("value", np.float32))}
                      for t in doc["trees"]]
        sizes = np.array([len(t["left"]) for t in self.trees], np.int64)
        self._offsets = np.r_[0, np.cumsum(sizes)].astype(np.int64)  # the trees' nodes, concatenated for the compiled walk
        flat = {k: np.concatenate([t[k] for t in self.trees]) if self.trees else np.zeros(0, dt)
                for k, dt in (("feature", np.int64), ("threshold", np.float32), ("default_left", bool), ("left", np.int64),
                              ("right", np.int64), ("value", np.float32))}
        self._flat = (flat["feature"], flat["threshold"], flat["default_left"], flat["left"], flat["right"], flat["value"])

    @classmethod
    def read(cls, path) -> "TreeModel":
        return cls(json.loads(Path(path).read_text()))

    def raw(self, X: np.ndarray) -> np.ndarray:
        """(n,) float32: the margin (log-odds for binary:logistic) of each row of X (columns in self.features' order)."""
        kernel = _tree_kernel()
        if kernel is None:
            return self.raw_numpy(X)
        X = np.asarray(X, np.float64)
        if X.ndim != 2 or X.shape[1] != len(self.features):
            raise ValueError(f"X has shape {X.shape}; the model reads {len(self.features)} features")
        X = np.ascontiguousarray(X.astype(np.float32))
        return kernel(X, self.base_margin, self._offsets, *self._flat)

    def raw_numpy(self, X: np.ndarray) -> np.ndarray:
        """`raw` by a vectorised numpy walk, tree after tree (the reference the compiled walk reproduces)."""
        X = np.asarray(X, np.float64)
        if X.ndim != 2 or X.shape[1] != len(self.features):
            raise ValueError(f"X has shape {X.shape}; the model reads {len(self.features)} features")
        X = X.astype(np.float32)
        out = np.full(len(X), self.base_margin, np.float32)
        rows = np.arange(len(X))
        for t in self.trees:
            node = np.zeros(len(X), np.int64)
            active = t["left"][node] >= 0
            while active.any():
                a = rows[active]
                nd = node[a]
                x = X[a, t["feature"][nd]]
                left = np.where(np.isnan(x), t["default_left"][nd], x < t["threshold"][nd])
                node[a] = np.where(left, t["left"][nd], t["right"][nd])
                active[a] = t["left"][node[a]] >= 0
            out = (out + t["value"][node]).astype(np.float32)
        return out

    def proba(self, X: np.ndarray) -> np.ndarray:
        if self.objective != "binary:logistic":
            raise ValueError(f"{self.objective} gives scores, not probabilities")
        return 1.0 / (1.0 + np.exp(-self.raw(X).astype(np.float64)))


def _tree_margins(X, base, offsets, feature, threshold, default_left, left, right, value):
    """TreeModel.raw's walk for numba: per row, from the base margin, each tree's leaf value added in float32 in tree
    order; at a node, a NaN feature goes to the default child, otherwise left when the float32 feature is below the
    float32 threshold."""
    n = X.shape[0]
    out = np.empty(n, np.float32)
    n_trees = len(offsets) - 1
    for i in range(n):
        acc = np.float32(base)
        for t in range(n_trees):
            o = offsets[t]
            node = 0
            while left[o + node] >= 0:
                x = X[i, feature[o + node]]
                if np.isnan(x):
                    go_left = default_left[o + node]
                else:
                    go_left = x < threshold[o + node]
                node = left[o + node] if go_left else right[o + node]
            acc = np.float32(acc + value[o + node])
        out[i] = acc
    return out


_TREE_KERNEL = False  # not yet compiled; None when numba is missing


def _tree_kernel():
    """The compiled _tree_margins (numba, cached next to this file), or None without numba."""
    global _TREE_KERNEL
    if _TREE_KERNEL is False:
        try:
            from numba import njit
            _TREE_KERNEL = njit(cache=True)(_tree_margins)
        except ImportError:  # the walk in numpy (raw_numpy)
            _TREE_KERNEL = None
    return _TREE_KERNEL


def base_margin(objective: str, base_score: float) -> float:
    """XGBoost's base score as a margin: the logit for binary:logistic, the score itself for the ranking objectives."""
    if objective == "binary:logistic":
        return float(np.float32(np.log(np.float64(base_score) / (1.0 - np.float64(base_score)))))
    if objective.startswith("rank:") or objective.startswith("reg:squarederror"):
        return float(np.float32(base_score))
    raise ValueError(f"objective {objective!r} is not exported")


def export_xgb(booster, feature_names, meta: dict | None = None) -> dict:
    """Our JSON document of a fitted XGBoost booster (one output, numerical splits): per tree the nodes' feature index,
    split condition (float32), default direction, children (-1 at a leaf) and leaf value, from the booster's own JSON
    model; the base margin; the objective; the feature names; the booster's configuration; `meta`."""
    model = json.loads(bytearray(booster.save_raw("json")).decode())
    learner = model["learner"]
    objective = learner["objective"]["name"]
    if int(learner["learner_model_param"].get("num_target", "1")) != 1 or learner["gradient_booster"]["name"] != "gbtree":
        raise ValueError("one-output gbtree boosters only")
    base_score = float(str(learner["learner_model_param"]["base_score"]).strip("[]"))
    trees = []
    for t in learner["gradient_booster"]["model"]["trees"]:
        if any(t["split_type"]) or t["categories"]:
            raise ValueError("categorical splits are not exported")
        left = np.asarray(t["left_children"], np.int64)
        cond = np.asarray(t["split_conditions"], np.float32)
        leaf = left < 0
        trees.append({"feature": [int(v) for v in t["split_indices"]], "threshold": [float(v) for v in np.where(leaf, 0.0, cond).astype(np.float32)],
                      "default_left": [bool(v) for v in t["default_left"]], "left": left.tolist(), "right": [int(v) for v in t["right_children"]],
                      "value": [float(v) for v in np.where(leaf, cond, 0.0).astype(np.float32)]})
    return {"format": MODEL_FORMAT, "features": list(feature_names), "objective": objective, "base_score": base_score,
            "base_margin": base_margin(objective, base_score), "trees": trees, "n_trees": len(trees),
            "config": json.loads(booster.save_config()), "meta": meta or {}}


# ------------------------------------------------------------------------------------------------------------ the order

def rerank_order(keys: list[str], raw: np.ndarray, hits: dict | None, cutoff: float, variant: str) -> list[str]:
    """The re-ranked keys: by `raw` descending, ties by S4's position (the order of `keys`); variant B keeps S4's first
    key first when it is a library hit whose mean cosine reaches the cutoff."""
    if not keys:
        return []
    raw = np.asarray(raw, np.float64)
    start = 1 if variant == "B" and hits and keys[0] in hits and hits[keys[0]].mean >= cutoff else 0
    if variant not in ("A", "B"):
        raise ValueError(f"re-rank variant {variant!r}: A or B")
    rest = np.arange(start, len(keys))
    o = rest[np.lexsort((rest, -raw[start:]))]
    return keys[:start] + [keys[i] for i in o]


class Reranker:
    """merge_rerank's re-ranker: the model, the variant, the counts (with n_taxa) and the fragment cache."""

    def __init__(self, params: dict, counts: PoolCounts, model: TreeModel | None = None, cache: fragments.FragmentCache | None = None,
                 processes: int = 1, variant_name: str = VARIANT, log=print):
        self.params, self.cfg = params, params["variants"][variant_name]
        self.rcfg = self.cfg["rerank"]
        self.variant_name = variant_name
        self.top, self.keep = scope_of(self.rcfg)  # the scope: S4's first `top` keys, `keep` window candidates (side_kwargs)
        self.scorer_extra = dict(self.rcfg.get("scorer_extra", {}))  # options the variant passes to its scorers (Context.extra)
        self.leader_threshold = float(self.rcfg.get("leader_threshold", params["cutoff"]))  # variant B's leader (default the cutoff)
        self.dedup = bool(self.rcfg.get("dedup", True))  # one guess per metric key in the re-ranked list (2 November 2026)
        self.model = model if model is not None else TreeModel.read(model_path(self.rcfg))
        self.extras = extra_scorers(self.rcfg)
        self.features = FEATURES + tuple(c for s in self.extras for c in s.columns)
        self.adjust = second_stage.from_config(self.rcfg.get("adjust"))  # the two-stage variant's second stage (predict/adjust.py); absent: None
        if self.adjust is not None:  # its trees read a subset of the columns: those only the adjustment reads (GLACIER's) stay out of them
            if "prior_beta" in self.rcfg or prior_knob.meta_of(self.model).get("prior") is not None:
                raise ValueError(f"{variant_name}: a two-stage variant with a prior is not implemented")
            self.model = self.adjust.model_view(self.model, self.features)
        else:  # an export on a declared feature subset and/or with the documentation prior times rerank.prior_beta (predict/prior.py)
            self.model = prior_knob.served_model(self.model, self.features, self.rcfg)
        if tuple(self.model.features) != self.features:
            raise ValueError(f"the model's features are not predict.rerank.FEATURES plus the columns of {[s.name for s in self.extras]}")
        if counts.taxa is None:
            raise ValueError("the re-ranker needs the pool's n_taxa with its counts (a pool or a pool_counts.parquet with the column)")
        self.counts, self.cache, self.processes, self.log = counts, cache or fragments.FragmentCache(None, log=log), processes, log
        self.timing = {"top_s": 0.0, "fragments_s": 0.0, "features_s": 0.0, "model_s": 0.0} | {f"extra_{s.name}_s": 0.0 for s in self.extras}
        self.channel = None  # the class-3 channel (rerank.class3, predict/class3/channel.py): candidates for molecules in no database
        if self.rcfg.get("class3"):
            from predict.class3.channel import Channel
            self.channel = Channel(self.rcfg["class3"], log=log)
            self.timing["class3_s"] = 0.0

    def lists(self, side: MergeRanker, contexts: dict, hits_of: dict, forbidden=frozenset(), limit: int = MAX_GUESSES, rows_of: dict | None = None,
              scorer_context=None) -> dict[str, list[str]]:
        """{molecule_id: the re-ranked keys, at most `limit`} for the molecules of `contexts` (MoleculeContext by id) with
        their hits (`hits_of`, None values for no library). A variant with extra scorers (rerank.extra) also needs
        `rows_of` (molecule_id -> its raw spectra, a DataFrame in test.parquet's schema) and `scorer_context` (a
        predict.scorers.Context: the library rows this run may see)."""
        if "keep" in self.rcfg and (side.keep or 0) < self.keep:  # a variant with its own scope needs a side built with it (side_kwargs)
            raise ValueError(f"{self.variant_name} keeps {self.keep} window candidates; the side keeps {side.keep}: build it with side_kwargs(the variant's rerank block)")
        t0 = time.time()
        tops = {mid: top_keys(side, mid, hits_of.get(mid), forbidden, self.variant_name, self.top) for mid in contexts}
        trace = getattr(self, "trace", None)
        if trace:
            for mid, keys in tops.items():
                trace.keys(mid, "ranking_candidates", keys, side.smiles_of)
        t1 = time.time()
        frag = fragment_features(self.cache, side, contexts, tops, self.processes)
        t2 = time.time()
        out = {}
        mats = {mid: features(side, contexts[mid], keys, hits_of.get(mid), frag[mid], self.counts, self.params, self.cfg) for mid, keys in tops.items()}
        if self.extras:
            mats = self.extra_features(side, tops, mats, rows_of, scorer_context)
        t3 = time.time()
        variant = self.rcfg["variant"]
        mids = list(tops)
        sizes = [len(tops[m]) for m in mids]
        stacked = np.vstack([mats[m] for m in mids]) if mids else np.zeros((0, len(self.features)))
        raw_all = self.model.raw(stacked).astype(np.float64) if len(stacked) else np.zeros(0)  # one pass over every molecule's rows
        if self.adjust is not None:  # the second stage: GLACIER's terms inside same-formula groups (predict/adjust.py; mirrored by benchmark.merge_rerank.adjusted_score)
            raw_all = self.adjust.lists(raw_all, stacked, self.features, [tops[m] for m in mids], side.smiles_of)
        room = len(self.channel.slots) if self.channel is not None else 0  # the channel's candidates push the pool's last keys out
        orders = {mid: rerank_order(tops[mid], raw_all[a:b], hits_of.get(mid), self.leader_threshold, variant)
                  for mid, a, b in zip(mids, np.r_[0, np.cumsum(sizes)][:-1], np.cumsum(sizes))}
        t_keys = time.time()  # the metric keys the cut at limit will read, computed on the workers first (a memo: the lists are unchanged)
        prefetch_metric_keys([side.smiles_of(k) for o in orders.values() for k in o[:limit + room + PREFETCH_EXTRA]], self.processes)
        self.timing["metric_keys_s"] = self.timing.get("metric_keys_s", 0.0) + time.time() - t_keys
        for mid in mids:
            # one guess per metric key, and none without one (predict.merge.dedup_by_metric_key; benchmark.merge_rerank.order_key mirrors it)
            out[mid] = dedup_by_metric_key(orders[mid], side.smiles_of, limit + room, dedup=self.dedup)
        t4 = time.time()
        for k, v in zip(("top_s", "fragments_s", "features_s", "model_s"), (t1 - t0, t2 - t1, t3 - t2, t4 - t3)):
            self.timing[k] += v
        if trace:
            for mid, keys in out.items():
                trace.keys(mid, "pre_insertion", keys[:limit], side.smiles_of)
        if self.channel is not None:  # the class-3 channel: generated candidates at fixed slots after the pool's leader
            if rows_of is None or scorer_context is None:
                raise ValueError(f"{self.variant_name}'s class-3 channel needs rows_of and scorer_context")
            self.channel.trace = trace
            out = self.channel.lists(out, side, contexts, hits_of, forbidden, rows_of, scorer_context, float(self.params["cutoff"]), limit, self.dedup)
            self.timing["class3_s"] += time.time() - t4
        return {mid: keys[:limit] for mid, keys in out.items()}


    def extra_features(self, side: MergeRanker, tops: dict, mats: dict, rows_of: dict | None, ctx) -> dict:
        """`mats` with each extra scorer's columns appended (predict/scorers): the scorers see each molecule's raw rows,
        its first TOP keys, their SMILES and their tiers (the `tier_b` column of `mats`), and `ctx`."""
        from predict.scorers import MoleculeInput, check_output
        if rows_of is None or ctx is None:
            raise ValueError(f"variant {self.variant_name} has extra scorers {[s.name for s in self.extras]}: pass rows_of and scorer_context")
        import pandas as pd
        empty = pd.DataFrame()
        tb = FEATURES.index("tier_b")  # each candidate's tier as the list holds it, for the scorers (MoleculeInput.tier_b)
        inputs = [MoleculeInput(mid, rows_of.get(mid, empty), list(keys), [side.smiles_of(k) for k in keys], tier_b=mats[mid][:, tb].copy())
                  for mid, keys in tops.items()]
        out = dict(mats)
        import dataclasses
        if self.scorer_extra:  # the variant's scorer options (e.g. glacier_top_positions), on top of the caller's
            ctx = dataclasses.replace(ctx, extra={**(ctx.extra or {}), **self.scorer_extra})
        names = list(FEATURES)  # the matrix's columns so far
        for s in self.extras:
            t = time.time()
            s.prepare(ctx)
            batch = inputs
            if s.matrix_inputs:  # a matrix scorer reads its columns of the matrix assembled so far (predict/scorers/__init__.py)
                idx = matrix_columns(s, names)
                batch = [dataclasses.replace(m, matrix=out[m.molecule_id][:, idx].copy()) for m in inputs]
            cols = check_output(s, batch, s.score(batch, ctx))
            out = {mid: np.hstack([out[mid], cols[mid]]) for mid in out}
            names += list(s.columns)
            self.timing[f"extra_{s.name}_s"] += time.time() - t
        return out


def matrix_columns(scorer, names) -> list[int]:
    """The indices in `names` (the matrix's columns so far) of a matrix scorer's inputs; raises when one is missing (a
    scorer it reads must come before it in rerank.extra)."""
    names = list(names)
    missing = [c for c in scorer.matrix_inputs if c not in names]
    if missing:
        raise ValueError(f"scorer {scorer.name} reads {missing}, which neither FEATURES nor an earlier scorer of rerank.extra computes")
    return [names.index(c) for c in scorer.matrix_inputs]


def extra_scorers(rcfg: dict) -> list:
    """The re-ranker's extra scorers named by the variant's rerank.extra (predict/scorers), in order."""
    names = list(rcfg.get("extra", []))
    if not names:
        return []
    from predict.scorers import load
    return [load(n) for n in names]


def model_path(rcfg: dict) -> Path:
    """The model JSON named by the variant's parameters, relative to predict/."""
    p = Path(rcfg["model"])
    return p if p.is_absolute() else Path(__file__).resolve().parent / p
