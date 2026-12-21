"""The two-stage re-ranker (results/rankers/twostage/README.md): the second stage (predict/adjust.py) on hand-made lists,
its hook in predict.rerank.Reranker.lists, the table mirror (benchmark.merge_rerank.adjusted_score) against the serving
path, and every existing variant's lists unchanged by the hook."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import benchmark.merge_rerank as MR
from predict import adjust as A
from predict import merge as M
from predict import rerank as R
from predict import scorers as S
from tests.test_merge_method import MASSES, POOL_ROWS, spec
from tests.test_rerank import PARAMS, counts_with_taxa, side  # noqa: F401  (side: the fixture)

GLACIER_COLUMNS = ("glacier_cos", "glacier_cos_max", "glacier_cos_rank", "glacier_cos_gap", "glacier_cos_z", "glacier_n", "glacier_na_cos")
CFG = {"kind": "glacier_groups", "columns": {"cos": "glacier_cos", "cos_max": "glacier_cos_max", "n": "glacier_n"}, "n_min": 2,
       "weights": {"cos": 2.0, "cos_max": 0.5, "cos_multi": 1.0}}


def test_composition_is_the_scorers_and_the_tables():
    from benchmark.scorer import key_and_composition
    from predict.scorers.glacier._scorer import composition as glacier_composition
    for smi in ("CCO", "OC(=O)c1ccccc1", "[Na+].[O-]C(=O)C", "[2H]C([2H])([2H])O", "C[N+](C)(C)C.[Cl-]", "c1ccc2[nH]ccc2c1", "not a smiles", ""):
        assert A.composition(smi) == glacier_composition(smi) == key_and_composition(smi)[1]


def test_one_list():
    a = A.Adjustment(CFG)
    nan = np.nan
    # rows: two groups (X: 3 scored, Y: 1 scored + 1 unscored), an unscored row, a composition-less scored row
    margin = np.array([1.0, 0.5, 0.2, 0.9, 0.3, 0.1, 0.0])
    comps = ["X", "X", "X", "Y", "Y", "Z", None]
    F = np.array([[0.2, 0.3, 3], [0.8, 0.9, 3], [0.5, 0.5, 3], [0.7, 0.7, 1], [nan, nan, nan], [nan, nan, nan], [0.9, 0.9, 1]], float)
    out = a.one(margin, comps, F)
    t = 2.0 * F[:3, 0] + 0.5 * F[:3, 1] + 1.0 * F[:3, 0]  # n >= 2: the multi term is the cosine
    assert np.allclose(out[:3], margin[:3] + t - t.mean())
    assert np.isclose(out[:3].mean(), margin[:3].mean())  # the group's mean score stays where the trees put it
    assert np.array_equal(out[3:], margin[3:])  # a group of one, unscored rows and a row without composition keep their margin
    # n below n_min: no multi term
    F2 = F.copy()
    F2[:3, 2] = 1
    t2 = 2.0 * F2[:3, 0] + 0.5 * F2[:3, 1]
    assert np.allclose(a.one(margin, comps, F2)[:3], margin[:3] + t2 - t2.mean())
    # a group of two: the order flips only when the GLACIER gap outweighs the margin gap (continuous, not a switch)
    m2, c2 = np.array([0.30, 0.0]), ["X", "X"]
    F3 = np.array([[0.4, 0.4, 1], [0.6, 0.6, 1]], float)  # the gamma . g gap 2.5 * 0.2 = 0.5 exceeds the margin gap 0.3: B moves above A
    o3 = a.one(m2, c2, F3)
    assert o3[1] > o3[0] and np.isclose(o3[1] - o3[0], 2.5 * 0.2 - 0.30)
    F4 = np.array([[0.45, 0.45, 1], [0.5, 0.5, 1]], float)  # gap 0.125 < 0.3: the trees' order holds
    o4 = a.one(m2, c2, F4)
    assert o4[0] > o4[1]
    zero = A.Adjustment({**CFG, "weights": {"cos": 0.0, "cos_max": 0.0, "cos_multi": 0.0}})
    assert np.array_equal(zero.one(margin, comps, F), margin)


def test_config():
    assert A.from_config(None) is None and A.from_config({}) is None
    with pytest.raises(ValueError):
        A.Adjustment({**CFG, "kind": "z"})
    with pytest.raises(ValueError):
        A.Adjustment({**CFG, "weights": {"cos": 1.0}})
    with pytest.raises(ValueError):
        A.Adjustment({**CFG, "weights": {"cos": np.nan, "cos_max": 0.0, "cos_multi": 0.0}})


def lists_and_table(seed: int = 0, n_lists: int = 30, n: int = 12):
    """Random lists: margins, compositions among three, GLACIER columns on the first 8 rows (some NaN)."""
    rng = np.random.default_rng(seed)
    keys_of, comps, F, margin = [], [], [], []
    for i in range(n_lists):
        keys = [f"K{i}_{j}" for j in range(n)]
        keys_of.append(keys)
        c = rng.choice(["C10O2", "C10O3", "C11"], n)
        cos = np.where(np.arange(n) < 8, rng.random(n), np.nan)
        cos[rng.random(n) < 0.15] = np.nan
        nn = np.full(n, float(rng.integers(1, 4)))
        F.append(np.column_stack([cos, np.where(np.isnan(cos), np.nan, np.maximum(cos, rng.random(n))), np.where(np.isnan(cos), np.nan, nn)]))
        comps += list(c)
        margin.append(rng.normal(size=n).astype(np.float32).astype(np.float64))
    return keys_of, np.array(comps, dtype=object), np.vstack(F), np.concatenate(margin)


def test_serving_and_table_paths_agree(monkeypatch):
    a = A.Adjustment(CFG)
    keys_of, comps, F, margin = lists_and_table()
    flat = [k for ks in keys_of for k in ks]
    comp_of = dict(zip(flat, comps))
    monkeypatch.setattr(a, "composition_of", lambda smi: comp_of[smi])  # the SMILES stand for themselves here
    # serving: the variant's columns hold the GLACIER columns among others
    features = list(R.FEATURES) + ["glacier_cos", "glacier_cos_max", "glacier_cos_rank", "glacier_cos_gap", "glacier_cos_z", "glacier_n", "glacier_na_cos"]
    X = np.full((len(flat), len(features)), 7.0)
    X[:, features.index("glacier_cos")], X[:, features.index("glacier_cos_max")], X[:, features.index("glacier_n")] = F[:, 0], F[:, 1], F[:, 2]
    served = a.lists(margin, X, features, keys_of, lambda k: k)
    # the table: the same rows shuffled, two conditions' copies, read through benchmark.merge_rerank.adjusted_score
    n = len(flat)
    pos = np.tile(np.arange(1, 13), len(keys_of))
    lst = np.repeat(np.arange(len(keys_of)), 12)
    o = np.random.default_rng(1).permutation(2 * n)
    rows = np.r_[np.arange(n), np.arange(n)][o]
    group = np.r_[lst, lst + len(keys_of)][o]
    t = SimpleNamespace(n=2 * n, keys=np.array(flat, dtype=object)[rows], group=group, position=pos[rows],
                        extra={"glacier_cos": F[rows, 0], "glacier_cos_max": F[rows, 1], "glacier_n": F[rows, 2]})
    monkeypatch.setattr(MR, "candidate_compositions", lambda keys: np.array([comp_of[k] for k in keys], dtype=object))
    tab = MR.adjusted_score(t, margin[rows], CFG)
    assert np.array_equal(tab, served[rows])  # bit for bit
    assert not np.array_equal(served, margin)  # the adjustment moved something
    assert MR.adjusted_score(t, margin[rows], None) is not None and np.array_equal(MR.adjusted_score(t, margin[rows], None), margin[rows])
    with pytest.raises(ValueError):
        MR.adjusted_score(SimpleNamespace(**{**vars(t), "extra": {}}), margin[rows], CFG)


def test_candidate_compositions_from_the_tables(tmp_path, monkeypatch):
    pd.DataFrame({"candidate_key": ["K1", "K2", "K1"], "composition": ["C2O1", "C3", "C2O1"]}).to_parquet(tmp_path / "rerank_t1.parquet")
    pd.DataFrame({"candidate_key": ["K2", "K3"], "composition": ["C3", "C4"]}).to_parquet(tmp_path / "rerank_t2.parquet")
    monkeypatch.setattr(MR, "MERGE_BUILD", tmp_path)
    monkeypatch.setattr(MR, "_COMPOSITIONS", {})
    assert list(MR.candidate_compositions(["K3", "K1", "K2"])) == ["C4", "C2O1", "C3"]
    with pytest.raises(ValueError):
        MR.candidate_compositions(["K9"])


class FakeGlacier(S.Scorer):
    """GLACIER's columns from fixed per-SMILES values (cosine, max, n); NaN for the SMILES it does not list."""
    name = "glacier"
    columns = GLACIER_COLUMNS

    def __init__(self, values: dict):
        self.values = values

    def prepare(self, ctx):
        pass

    def score(self, molecules, ctx):
        out = {}
        for m in molecules:
            X = np.full((len(m.keys), len(self.columns)), np.nan)
            for i, smi in enumerate(m.smiles):
                if smi in self.values:
                    c, cm, n = self.values[smi]
                    X[i, 0], X[i, 1], X[i, 5] = c, cm, n
            out[m.molecule_id] = X
        return out


def stump_over(features, feature: str, threshold: float) -> R.TreeModel:
    j = list(features).index(feature)
    return R.TreeModel({"format": R.MODEL_FORMAT, "features": list(features), "objective": "binary:logistic", "base_margin": 0.0,
                        "trees": [{"feature": [j, 0, 0], "threshold": [threshold, 0, 0], "default_left": [True, False, False],
                                   "left": [1, -1, -1], "right": [2, -1, -1], "value": [0.0, 0.0, 1.0]}]})


def test_reranker_hook(side, monkeypatch):  # noqa: F811
    s, q, _, _ = side
    ctx = {"m": R.molecule_context(q, [spec("[M+H]+", MASSES["KEY_A"])])}
    hits = {"m": None}
    smiles = {r[0]: r[1] for r in POOL_ROWS}
    # GLACIER prefers KEY_A strongly within the C19O1 group (A, B, E, F); KEY_D and KEY_C are of other formulas
    values = {smiles["KEY_A"]: (0.9, 0.95, 3), smiles["KEY_B"]: (0.1, 0.2, 3), smiles["KEY_F"]: (0.3, 0.3, 3), smiles["KEY_D"]: (0.99, 0.99, 3)}
    fake = FakeGlacier(values)
    monkeypatch.setattr(R, "extra_scorers", lambda rcfg: [fake] if "glacier" in rcfg.get("extra", []) else [])
    params = json.loads(json.dumps(PARAMS))
    params["variants"]["merge_rerank"]["rerank"].update(extra=["glacier"], adjust=CFG)
    model = stump_over(R.FEATURES, "ranker_score", 0.55)  # the trees read FEATURES only
    rr = R.Reranker(params, counts_with_taxa(), model=model)
    assert isinstance(rr.model, A.ModelView) and rr.model.features == R.FEATURES + GLACIER_COLUMNS
    rows = {"m": pd.DataFrame({"ionization_mode": ["positive"]})}
    sc = S.Context("serve", smiles_of=s.smiles_of)
    out = rr.lists(s, ctx, hits, rows_of=rows, scorer_context=sc)["m"]
    # by hand: the stump's margins, the adjustment inside C19O1 among the scored keys, the order, one guess per metric key
    keys = R.top_keys(s, "m", None)
    mats = R.features(s, ctx["m"], keys, None, R.fragment_features(rr.cache, s, ctx, {"m": keys})["m"], rr.counts, params, rr.cfg)
    raw = model.raw(mats).astype(np.float64)
    adj = A.Adjustment(CFG)
    F = np.array([[values[smiles[k]][0], values[smiles[k]][1], values[smiles[k]][2]] if smiles[k] in values else [np.nan] * 3 for k in keys])
    want = adj.one(raw, [A.composition(smiles[k]) for k in keys], F)
    assert not np.array_equal(want, raw)
    assert out == M.dedup_by_metric_key(R.rerank_order(keys, want, None, float(params["cutoff"]), "A"), s.smiles_of)
    assert out.index("KEY_A") < out.index("KEY_F")  # GLACIER's preference inside the group moved A above F
    plain = R.Reranker(json.loads(json.dumps(PARAMS)), counts_with_taxa(), model=model).lists(s, ctx, hits)["m"]
    assert plain.index("KEY_F") < plain.index("KEY_A")  # the trees alone put F first
    # the model must still read only columns the variant computes
    with pytest.raises(ValueError):
        R.Reranker(params, counts_with_taxa(), model=stump_over(list(R.FEATURES) + ["mist_x"], "ranker_score", 0.5))


def test_every_existing_variant_is_unchanged(side, monkeypatch):  # noqa: F811
    """Every re-rank variant of the shipped merge_params.json without rerank.adjust: no adjustment, the model not wrapped,
    and Reranker.lists equal to the path of before the hook (the trees' order, one guess per metric key, the cut)."""
    s0, q, scorer, tmp = side
    ctx = {"m": R.molecule_context(q, [spec("[M+H]+", MASSES["KEY_A"])])}
    hits = {"m": {"KEY_C": M.Hit(0.75, 0.8, 1, 1)}}
    shipped = M.load_params()
    rng = np.random.default_rng(0)

    class Fake(S.Scorer):
        def __init__(self, name, columns):
            self.name, self.columns = name, tuple(columns)

        def prepare(self, ctx):
            pass

        def score(self, molecules, ctx):
            return {m.molecule_id: np.random.default_rng(len(m.keys)).random((len(m.keys), len(self.columns))) for m in molecules}

    fakes = {}
    monkeypatch.setattr(R, "extra_scorers", lambda rcfg: [fakes.setdefault(n, Fake(n, S.load(n).columns)) for n in rcfg.get("extra", [])])
    checked = 0
    for name, cfg in shipped["variants"].items():
        if "rerank" not in cfg:
            continue
        assert "adjust" not in cfg["rerank"] or name.startswith("merge_rerank_leakfree"), f"{name} has a second stage"
        if "adjust" in cfg["rerank"]:
            continue
        if "class3" in cfg["rerank"]:  # the class-3 channel's variants change the lists by design (tests/test_class3.py)
            continue
        if M.TIER_C_BLOCK in cfg:  # a tier-C variant changes the windows by design and needs a side with its tier C (tests/test_tierc.py)
            continue
        s = s0
        if "keep" in cfg["rerank"]:  # a variant of another scope (rankers/scope.py) is served by a side built with its own scope
            s = M.MergeRanker.for_variant(scorer, PARAMS, "merge_rerank", tmp / "pool.parquet", pool_counts=counts_with_taxa(), **R.side_kwargs(cfg["rerank"]))
            s.prepare([q])
        feats = R.FEATURES + tuple(c for n in cfg["rerank"].get("extra", []) for c in S.load(n).columns)
        model = stump_over(feats, feats[int(rng.integers(len(feats)))], 0.5)
        rr = R.Reranker(shipped, counts_with_taxa(), model=model, variant_name=name)
        assert rr.adjust is None and rr.model is model
        rows = {"m": pd.DataFrame({"ionization_mode": ["positive"]})}
        sc = S.Context("serve", smiles_of=s.smiles_of)
        out = rr.lists(s, ctx, hits, rows_of=rows, scorer_context=sc)["m"]
        # the path of before the hook
        tops = {"m": R.top_keys(s, "m", hits["m"], frozenset(), name, rr.top)}
        frag = R.fragment_features(rr.cache, s, ctx, tops)
        mats = {"m": R.features(s, ctx["m"], tops["m"], hits["m"], frag["m"], rr.counts, shipped, rr.cfg)}
        if rr.extras:
            mats = rr.extra_features(s, tops, mats, rows, sc)
        raw = model.raw(mats["m"]).astype(np.float64)
        ordered = R.rerank_order(tops["m"], raw, hits["m"], float(shipped["cutoff"]), cfg["rerank"]["variant"])
        want = M.dedup_by_metric_key(ordered, s.smiles_of, 25) if cfg["rerank"].get("dedup", True) else ordered[:25]
        assert out == want, name
        checked += 1
    assert checked >= 10


def test_pairs_and_the_fit():
    import rankers.twostage as T
    nan = np.nan
    # one plain class-2 list (answer A in group X with rivals B, C; group Y unscored-answerless) and its regrouped copy
    rows = []
    for table in ("plain", "retier"):
        for key, comp, ans, m, cos, n in (("A", "X", True, 0.1, 0.9, 3), ("B", "X", False, 0.5, 0.2, 3), ("C", "X", False, 0.2, nan, nan),
                                          ("D", "X", False, 0.0, 0.4, 3), ("E", "Y", False, 0.3, 0.5, 3), ("F", "Y", False, 0.1, 0.6, 3)):
            rows.append({"table": table, "condition": "class2", "molecule_id": "b2_1", "candidate_key": key, "composition": comp, "is_answer": ans,
                         "margin": m, "glacier_cos": cos, "glacier_cos_max": cos, "glacier_n": n})
    rows.append({**rows[0], "condition": "class1"})  # class-1 lists make no pairs
    d = pd.DataFrame(rows)
    d["list"] = d["table"] + "|" + d["condition"] + "|" + d["molecule_id"]
    p = T.pairs_of(d).sort_values(["table", "candidate_key_r"]).reset_index(drop=True)
    assert list(p["candidate_key_r"]) == ["B", "D", "B", "D"]  # the scored rivals of the answer's group only
    assert np.allclose(p["weight"], [0.5, 0.5, 0.125, 0.125])  # the list's weight (1 plain, 0.25 regrouped) over answers x rivals
    assert np.allclose(p["d_margin"], [-0.4, 0.1, -0.4, 0.1]) and np.allclose(p["d_cos_multi"], p["d_cos"])
    # the fit recovers known weights from simulated pairs
    rng = np.random.default_rng(0)
    n = 20000
    D = np.column_stack([rng.normal(0, 1, n), rng.normal(0, 0.3, n), rng.normal(0, 0.3, n), rng.normal(0, 0.3, n)])
    beta = np.array([1.5, 3.0, -1.0, 1.5])
    flip = rng.random(n) > 1 / (1 + np.exp(-D @ beta))
    D[flip] = -D[flip]  # a pair is (answer - rival): where the other member is the answer, the difference turns
    sim = pd.DataFrame(D, columns=list(T.PAIR_COLUMNS))
    sim["weight"], sim["molecule_id"], sim["list"], sim["table"] = 1.0, [f"m{i % 500}" for i in range(n)], [f"l{i % 500}" for i in range(n)], "plain"
    fit = T.fit_pairs(sim)
    got = np.array([fit["beta"][c] for c in T.PAIR_COLUMNS])
    assert np.allclose(got, beta, rtol=0.1, atol=0.1), got
    assert np.allclose([fit["gamma"][k] for k in ("cos", "cos_max", "cos_multi")], beta[1:] / beta[0], rtol=0.15, atol=0.1)
    cfg = T.config_of(fit["gamma"], "x")
    assert A.Adjustment(cfg).gamma == tuple(fit["gamma"][k] for k in ("cos", "cos_max", "cos_multi"))


CFG_SD = {**CFG, "weights": {"cos": 0.0, "cos_max": 1.5, "cos_multi": 0.0}, "margin_scale": "list_sd"}


def test_list_sd_one_list():
    a = A.Adjustment(CFG_SD)
    nan = np.nan
    margin = np.array([2.0, 0.5, 0.1, -1.0, 0.3])
    comps = ["X", "X", "X", "Y", None]
    F = np.array([[0.2, 0.6, 1], [0.1, 0.2, 1], [0.5, 0.9, 1], [nan, nan, nan], [nan, nan, nan]], float)
    out = a.one(margin, comps, F)
    sd = np.std(margin)  # over the whole list, every row
    t = 1.5 * F[:3, 1]
    assert np.allclose(out[:3], margin[:3] + sd * (t - t.mean())) and np.array_equal(out[3:], margin[3:])
    # the order within the list is that of the standardised margin plus gamma times the centred max cosine
    z = (margin - margin.mean()) / sd
    zt = z[:3] + (t - t.mean())
    assert list(np.argsort(-out[:3])) == list(np.argsort(-zt))
    flat = np.full(5, 0.7)
    assert np.array_equal(a.one(flat, comps, F), flat)  # a flat list (SD 0) is not adjusted
    with pytest.raises(ValueError):
        A.Adjustment({**CFG_SD, "margin_scale": "rank"})


def test_list_sd_serving_and_table_paths_agree(monkeypatch):
    a = A.Adjustment(CFG_SD)
    keys_of, comps, F, margin = lists_and_table(seed=3)
    flat = [k for ks in keys_of for k in ks]
    comp_of = dict(zip(flat, comps))
    monkeypatch.setattr(a, "composition_of", lambda smi: comp_of[smi])
    features = list(R.FEATURES) + list(GLACIER_COLUMNS)
    X = np.full((len(flat), len(features)), 7.0)
    X[:, features.index("glacier_cos")], X[:, features.index("glacier_cos_max")], X[:, features.index("glacier_n")] = F[:, 0], F[:, 1], F[:, 2]
    served = a.lists(margin, X, features, keys_of, lambda k: k)
    n = len(flat)
    pos = np.tile(np.arange(1, 13), len(keys_of))
    lst = np.repeat(np.arange(len(keys_of)), 12)
    o = np.random.default_rng(2).permutation(2 * n)
    rows = np.r_[np.arange(n), np.arange(n)][o]
    t = SimpleNamespace(n=2 * n, keys=np.array(flat, dtype=object)[rows], group=np.r_[lst, lst + len(keys_of)][o], position=pos[rows],
                        extra={"glacier_cos": F[rows, 0], "glacier_cos_max": F[rows, 1], "glacier_n": F[rows, 2]})
    monkeypatch.setattr(MR, "candidate_compositions", lambda keys: np.array([comp_of[k] for k in keys], dtype=object))
    tab = MR.adjusted_score(t, margin[rows], CFG_SD)
    assert np.array_equal(tab, served[rows]) and not np.array_equal(served, margin)


def test_fit_selected_is_merge_rerank_fit_when_every_row_validates():
    import rankers.twostage as T
    rng = np.random.default_rng(0)
    n_q, per = 60, 10
    X = rng.normal(size=(n_q * per, 3))
    y = np.zeros(n_q * per, int)
    y[np.arange(n_q) * per + rng.integers(0, per, n_q)] = 1
    X[y == 1, 0] += 1.0
    qid = np.repeat(np.arange(n_q), per)
    mol = qid // 2
    w = np.ones(len(y))
    feats = ["a", "b", "c"]
    old = MR.MAX_ITER, dict(MR.XGB_FIXED)
    try:
        MR.MAX_ITER, MR.XGB_FIXED["nthread"] = 30, 1
        m1, n1, v1 = MR.fit(X, y, w, mol, qid, {"max_depth": 2, "min_child_weight": 1}, "rank:ndcg", feats)
        m2, n2, v2 = T.fit_selected(X, y, w, mol, qid, np.ones(len(y), bool), {"max_depth": 2, "min_child_weight": 1}, feats)
        assert (n1, v1) == (n2, v2) and np.array_equal(m1.raw(X), m2.raw(X))
        _, n3, v3 = T.fit_selected(X, y, w, mol, qid, qid % 2 == 0, {"max_depth": 2, "min_child_weight": 1}, feats)  # half the queries validate
        assert 1 <= n3 <= 30
    finally:
        MR.MAX_ITER, MR.XGB_FIXED = old[0], old[1]


def test_second_pairs():
    import rankers.twostage as T
    rows = []
    for table, cond in (("plain", "class2"), ("plain", "class1_k1"), ("retier", "class2")):
        for key, comp, ans, m, cmax in (("A", "X", True, 1.0, 0.9), ("B", "X", False, 3.0, 0.2), ("C", "Y", False, -1.0, 0.5), ("D", "X", False, 0.0, np.nan)):
            rows.append({"table": table, "condition": cond, "molecule_id": "b2_1", "candidate_key": key, "composition": comp, "is_answer": ans,
                         "margin": m, "glacier_cos": cmax, "glacier_cos_max": cmax, "glacier_n": 1})
    flat = [{**r, "condition": "class1", "margin": 0.5} for r in rows[:4]]  # a flat list: SD 0, left out
    d = pd.DataFrame(rows + flat)
    d["list"] = d["table"] + "|" + d["condition"] + "|" + d["molecule_id"]
    p = T.pairs_of2(d).sort_values(["table", "condition"]).reset_index(drop=True)
    m = np.array([1.0, 3.0, -1.0, 0.0])
    z = (m - m.mean()) / m.std()
    assert len(p) == 3 and set(p["candidate_key_r"]) == {"B"}  # the scored rival of the answer's group; the flat list has no pair
    assert np.allclose(p["d_z"], z[0] - z[1]) and np.allclose(p["d_cos_max"], 0.7)
    assert np.allclose(p["weight"], [0.125, 1.0, 0.25])  # class1_k1, class2, regrouped
