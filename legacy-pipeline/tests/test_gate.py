"""predict/gate.py, predict/scorers/gate.py and predict/prior.py with their plumbing (results/rankers/gate/README.md):
the gate by hand, its order invariance, its reading of the list's own tier (a retiered row is tier B to it), its float32
inputs, the scorer's contract, the table path (rankers/score.py: the candidate table and the earlier scorers' score
tables joined by key) and the serving path (predict.rerank.Reranker.extra_features: the matrix assembled so far) giving
the same columns; the documentation prior, the declared feature subset, beta, and the served formula read the same way
by the Reranker and by the table readers."""
import json

import numpy as np
import pandas as pd
import pytest

from predict import gate as G
from predict import prior as P
from predict import rerank as R
from predict import scorers as S
from predict.scorers import Context, MoleculeInput, check_output, load

IDX = {c: i for i, c in enumerate(G.INPUTS)}
COL = {c: i for i, c in enumerate(G.COLUMNS)}


def toy(n: int = 300, seed: int = 0) -> np.ndarray:
    """A list of n rows with the gate's inputs: S4's order 1..n, random tiers, physics columns with some NaN."""
    rng = np.random.default_rng(seed)
    M = np.full((n, len(G.INPUTS)), np.nan)
    M[:, IDX["s4_rank"]] = np.arange(1, n + 1)
    M[:, IDX["tier_b"]] = (rng.random(n) < 0.6).astype(float)
    for c in G.PHYSICS:
        v = rng.normal(size=n)
        v[rng.random(n) < (0.7 if c == "glacier_cos" else 0.1)] = np.nan
        M[:, IDX[c]] = v
    return M


def test_gate_by_hand():
    M = np.full((4, len(G.INPUTS)), np.nan)
    M[:, IDX["s4_rank"]] = [1, 2, 3, 4]
    M[:, IDX["tier_b"]] = [0, 1, 0, 1]
    v = np.array([0.1, 0.4, 0.2, 0.3], np.float32).astype(np.float64)
    M[:, IDX["ranker_wmean"]] = v  # the only physics column present: physics = its z
    z = (v - v.mean()) / v.std()
    g = G.molecule_gate(M)
    a, b = np.array([4.0, 3, 2, 1]), np.array([1.0, 4, 2, 3])  # S4's preference and the physics order, as ranks
    assert g[COL["rho"]] == pytest.approx(np.corrcoef(a, b)[0, 1])
    assert g[COL["margin_ab"]] == pytest.approx(z[2] - z[1])  # the best tier-A row (0.2) against the best tier-B row (0.4)
    assert g[COL["phys_top_a"]] == 0.0 and g[COL["s4top_rank"]] == 4.0
    assert g[COL["share_a100"]] == 0.5 and g[COL["share_a_list"]] == 0.5
    assert g[COL["n_near"]] == float((z >= z.max() - G.NEAR).sum())
    # beyond the first 100: only the whole-list share sees the rows
    M2 = np.vstack([M, M + np.array([200] + [0] * (len(G.INPUTS) - 1))])
    M2[4:, IDX["tier_b"]] = 1.0
    g2 = G.molecule_gate(M2)
    np.testing.assert_array_equal(np.delete(g2, COL["share_a_list"]), np.delete(g, COL["share_a_list"]))
    assert g2[COL["share_a_list"]] == 0.25
    # one tier only: no margin; fewer than three rows: no correlation; no row: all NaN
    one = M[[0, 2]]
    g3 = G.molecule_gate(one)
    assert np.isnan(g3[COL["margin_ab"]]) and np.isnan(g3[COL["rho"]]) and g3[COL["share_a100"]] == 1.0
    assert np.isnan(G.molecule_gate(np.zeros((0, len(G.INPUTS))))).all()
    with pytest.raises(ValueError):
        G.molecule_gate(M[:, :3])
    with pytest.raises(ValueError):  # S4's order must be a permutation
        G.molecule_gate(np.vstack([M, M[:1]]))


def test_gate_is_order_invariant_and_reads_float32():
    M = toy()
    g = G.molecule_gate(M)
    assert np.isfinite(g).all()
    for seed in range(5):
        perm = np.random.default_rng(seed).permutation(len(M))
        np.testing.assert_array_equal(G.molecule_gate(M[perm]), g)  # bit for bit, whatever the rows' order
    noisy = M.copy()
    noisy[:, 2:] = noisy[:, 2:] * (1 + 1e-12)  # below float32's resolution: the inputs as the tables store them
    np.testing.assert_array_equal(G.molecule_gate(noisy), g)
    rows = G.gate_rows(M)
    assert rows.shape == (len(M), len(G.COLUMNS)) and (rows == g).all()


def test_gate_reads_the_lists_own_tier():
    """A regrouped table holds the retiered answer as a tier-B row: the gate sees that tier, nothing about the pool."""
    M = toy(120, seed=3)
    p = G.physics(M[np.argsort(M[:, 0])][M[:, 0] <= G.FIRST].astype(np.float32).astype(np.float64))
    best = int(np.argmax(p))  # rows are already in S4's order
    M[best, IDX["tier_b"]] = 0.0
    a = G.molecule_gate(M)
    M[best, IDX["tier_b"]] = 1.0  # the same candidate retiered
    b = G.molecule_gate(M)
    assert a[COL["phys_top_a"]] == 1.0 and b[COL["phys_top_a"]] == 0.0
    assert b[COL["share_a100"]] == pytest.approx(a[COL["share_a100"]] - 0.01) and b[COL["share_a_list"]] == pytest.approx(a[COL["share_a_list"]] - 1 / 120)
    assert a[COL["margin_ab"]] > 0 and b[COL["margin_ab"]] < 0
    for c in ("rho", "s4top_rank", "n_near"):  # the physics order itself does not read the tier
        assert a[COL[c]] == b[COL[c]]


def test_gate_scorer_contract():
    s = load("gate")
    assert s.columns == tuple(f"gate_{c}" for c in G.COLUMNS) and s.matrix_inputs == G.INPUTS and not s.uses_library
    M = toy(30)
    keys = [f"K{i}" for i in range(30)]
    m = MoleculeInput("m", pd.DataFrame(), keys, [""] * 30, tier_b=M[:, 1], matrix=M)
    out = check_output(s, [m], s.score([m], Context("benchmark")))["m"]
    np.testing.assert_array_equal(out, G.gate_rows(M))
    with pytest.raises(ValueError):
        s.score([MoleculeInput("m", pd.DataFrame(), keys, [""] * 30)], Context("benchmark"))
    assert s.score([MoleculeInput("e", pd.DataFrame(), [], [], matrix=np.zeros((0, len(G.INPUTS))))], Context("benchmark"))["e"].shape == (0, len(G.COLUMNS))


def fake_scorer(name: str, seed: int):
    """A stand-in for frag2, glacier or analogue with the real columns: values from a hash of the key (order-free)."""
    cols = load(name).columns

    class Fake(S.Scorer):
        pass

    f = Fake()
    f.name, f.columns = name, cols

    def score(molecules, ctx):
        out = {}
        for m in molecules:
            h = np.array([(hash((seed, k)) % 10_007) / 10_007.0 for k in m.keys])
            v = np.column_stack([h * (j + 1) for j in range(len(cols))])
            if name == "glacier":
                v[::3] = np.nan  # GLACIER's scope leaves rows without a value
            out[m.molecule_id] = v
        return out

    f.score = score
    return f


def test_table_path_equals_the_matrix(tmp_path, monkeypatch):
    """rankers/score.py for a matrix scorer: the candidate table's FEATURES columns and the earlier scorers' score
    tables joined by key (whatever their row order), the gate computed per list from them as served."""
    from rankers import score as driver
    rng = np.random.default_rng(0)
    rows = []
    for mid in ("m1", "m2", "m3"):
        for cond in ("class1", "class2"):
            n = int(rng.integers(5, 40))
            for j in range(n):
                rows.append({"condition": cond, "molecule_id": mid, "candidate_key": f"{mid}K{j}", "position": j + 1, "s4_rank": float(j + 1),
                             "tier_b": float(rng.random() < 0.5), "ranker_wmean": float(rng.normal())})
    table = pd.DataFrame(rows)
    table.sample(frac=1.0, random_state=1).to_parquet(tmp_path / "rerank_t1.parquet", index=False)
    deps = {}
    for name in ("frag2", "glacier", "analogue"):
        cols = list(load(name).columns)
        sc = table[["condition", "molecule_id", "candidate_key"]].copy()
        v = rng.normal(size=(len(sc), len(cols))).astype(np.float32)
        sc[cols] = v
        deps[name] = sc
        (tmp_path / name).mkdir()
        sc.sample(frac=1.0, random_state=2).to_parquet(tmp_path / name / "scores_t1.parquet", index=False)
    monkeypatch.setattr(driver, "candidate_table", lambda tier, retier=False, columns=None, variant=None, top=None, tag=None:
                        pd.read_parquet(tmp_path / "rerank_t1.parquet", columns=columns))
    monkeypatch.setattr(driver, "MERGE_BUILD", tmp_path)
    monkeypatch.setattr(driver, "raw_rows", lambda tier: {})
    monkeypatch.setattr(driver, "key_smiles", lambda: {k: "C" for k in table["candidate_key"]})
    monkeypatch.setattr(driver, "git_commit", lambda: "test")
    monkeypatch.setattr(driver, "log", lambda s: None)
    monkeypatch.setattr(driver, "score_path", lambda name, tier, retier=False, limit=None, variant=None, fold=None, top=None, tag=None:
                        tmp_path / name / f"scores_t1{f'_limit{limit}' if limit else ''}.parquet")
    got = driver.score_table("gate", 1, processes=1)
    man = json.loads((tmp_path / "gate" / "scores_t1.json").read_text())
    assert set(man["scope"]["matrix_inputs"]) == {"candidate table", "frag2", "glacier", "analogue"}
    full = table.copy()
    for name, sc in deps.items():
        full = full.merge(sc, on=["condition", "molecule_id", "candidate_key"])
    for (cond, mid), g in full.groupby(["condition", "molecule_id"]):
        exp = G.molecule_gate(g[list(G.INPUTS)].to_numpy(np.float64)).astype(np.float32)
        out = got[(got["condition"] == cond) & (got["molecule_id"] == mid)][list(load("gate").columns)].to_numpy(np.float32)
        assert len(out) == len(g) and (out == exp).all()
    with pytest.raises(SystemExit):  # a score table missing rows of the table
        deps["frag2"].iloc[:-1].to_parquet(tmp_path / "frag2" / "scores_t1.parquet", index=False)
        (tmp_path / "gate" / "scores_t1.parquet").unlink()
        driver.score_table("gate", 1, processes=1)


def serving_side():
    import tempfile
    from pathlib import Path
    from tests.test_merge_method import MASSES, spec, write_pool
    from tests.test_rerank import DetailScorer, mol, rerank_side
    d = Path(tempfile.mkdtemp())
    write_pool(d / "pool.parquet")
    scorer = DetailScorer()
    q = mol(scorer, [spec("[M+H]+", MASSES["KEY_A"])])
    side = rerank_side(scorer, d / "pool.parquet")
    side.prepare([q])
    return side, {"m": R.molecule_context(q, [spec("[M+H]+", MASSES["KEY_A"])])}


def zero_model(features) -> R.TreeModel:
    """A model reading `features` whose margin is 0 everywhere (one leaf)."""
    return R.TreeModel({"format": R.MODEL_FORMAT, "features": list(features), "objective": "rank:ndcg", "base_margin": 0.0,
                        "trees": [{"feature": [0], "threshold": [0.0], "default_left": [True], "left": [-1], "right": [-1], "value": [0.0]}]})


def test_serving_path_passes_the_assembled_matrix(monkeypatch):
    """The re-ranker hands the gate the columns of the matrix it has assembled (FEATURES, then frag2, glacier and
    analogue) and appends the gate's columns: equal to the gate computed on that matrix; a gate listed before a scorer
    it reads is refused."""
    from tests.test_rerank import PARAMS, counts_with_taxa
    side, ctx = serving_side()
    extras = [fake_scorer("frag2", 1), fake_scorer("glacier", 2), fake_scorer("analogue", 3), load("gate")]
    monkeypatch.setattr(R, "extra_scorers", lambda rcfg: list(extras))
    params = json.loads(json.dumps(PARAMS))
    params["variants"]["merge_rerank"]["rerank"]["extra"] = [s.name for s in extras]
    feats = R.FEATURES + tuple(c for s in extras for c in s.columns)
    rr = R.Reranker(params, counts_with_taxa(), model=zero_model(feats))
    tops = {"m": R.top_keys(side, "m", None)}
    frag = R.fragment_features(rr.cache, side, ctx, tops)
    mats = {"m": R.features(side, ctx["m"], tops["m"], None, frag["m"], rr.counts, rr.params, rr.cfg)}
    out = rr.extra_features(side, tops, mats, {"m": pd.DataFrame()}, S.Context("serve", smiles_of=side.smiles_of))["m"]
    assert out.shape == (len(tops["m"]), len(feats))
    names = list(feats)
    M = out[:, [names.index(c) for c in G.INPUTS]]
    gate = out[:, [names.index(c) for c in load("gate").columns]]
    np.testing.assert_array_equal(gate, G.gate_rows(M))
    assert np.isfinite(gate[0, COL["share_a100"]])
    monkeypatch.setattr(R, "extra_scorers", lambda rcfg: [load("gate")] + extras[:3])
    params["variants"]["merge_rerank"]["rerank"]["extra"] = ["gate", "frag2", "glacier", "analogue"]
    feats2 = R.FEATURES + tuple(c for s in [load("gate")] + extras[:3] for c in s.columns)
    bad = R.Reranker(params, counts_with_taxa(), model=zero_model(feats2))
    with pytest.raises(ValueError, match="earlier scorer"):
        bad.extra_features(side, tops, mats, {"m": pd.DataFrame()}, S.Context("serve", smiles_of=side.smiles_of))


# ------------------------------------------------------------------------------------------------- the prior's knob

DROP = ("tier_b", "tier_factor", "pop", "pop_pmid", "pop_patent", "n_taxa", "s4_rank", "order_score", "ranker_score", "ranker_z", "window_margin")
PRIOR = {"kind": "linear", "weights": {"pop": 0.7, "tier_b": -1.5}, "fit": "a test"}


def spectral_model(meta: dict) -> R.TreeModel:
    """A stump on ranker_wmean over FEATURES without DROP: 1 at or above 0.5, else 0."""
    feats = [f for f in R.FEATURES if f not in DROP]
    j = feats.index("ranker_wmean")
    return R.TreeModel({"format": R.MODEL_FORMAT, "features": feats, "objective": "rank:ndcg", "base_margin": 0.0, "meta": meta,
                        "trees": [{"feature": [j, 0, 0], "threshold": [0.5, 0, 0], "default_left": [True, False, False],
                                   "left": [1, -1, -1], "right": [2, -1, -1], "value": [0.0, 0.0, 1.0]}]})


def test_documentation_prior_and_served_model():
    pr = P.DocumentationPrior(PRIOR)
    F = np.array([[np.log1p(3.0), 0.0], [0.0, 1.0], [np.nan, 1.0]])
    exp = 0.7 * F[:, 0].astype(np.float32).astype(np.float64) - 1.5 * F[:, 1]
    exp[2] = -1.5
    np.testing.assert_array_equal(pr.values(F), exp)
    for bad in ({"kind": "logit", "weights": {"pop": 1}}, {"kind": "linear", "weights": {}}, {"kind": "linear", "weights": {"pop": float("nan")}}):
        with pytest.raises(ValueError):
            P.DocumentationPrior(bad)
    meta = {"feature_subset": {"dropped": list(DROP)}, "prior": PRIOR}
    m = spectral_model(meta)
    with pytest.raises(ValueError, match="beta"):  # a prior without its beta
        P.served_model(m, R.FEATURES)
    sm = P.served_model(m, R.FEATURES, {"prior_beta": 0.25})
    assert isinstance(sm, P.PriorModel) and sm.features == R.FEATURES and sm.beta == 0.25
    X = np.random.default_rng(0).random((20, len(R.FEATURES)))
    margin = m.raw(X[:, [R.FEATURES.index(f) for f in m.features]]).astype(np.float64)
    pv = pr.values(X[:, [R.FEATURES.index("pop"), R.FEATURES.index("tier_b")]])
    np.testing.assert_array_equal(sm.raw(X), margin + 0.25 * pv)
    np.testing.assert_array_equal(P.served_model(m, R.FEATURES, {"prior_beta": 0.0}).raw(X), margin)  # beta 0: the trees alone
    np.testing.assert_array_equal(P.served_model(spectral_model({**meta, "prior_beta": 0.25}), R.FEATURES).raw(X), sm.raw(X))  # an export at a chosen beta
    with pytest.raises(ValueError, match="differs"):
        P.served_model(spectral_model({**meta, "prior_beta": 0.25}), R.FEATURES, {"prior_beta": 0.5})
    with pytest.raises(ValueError, match="dropped"):  # the subset must be exactly the variant's columns without the declared ones
        P.served_model(spectral_model({"feature_subset": {"dropped": list(DROP[:-1])}}), R.FEATURES)
    with pytest.raises(ValueError):  # a dropped column the variant does not compute
        P.served_model(spectral_model({"feature_subset": {"dropped": list(DROP) + ["nope"]}}), R.FEATURES)
    plain = zero_model(R.FEATURES)
    assert P.served_model(plain, R.FEATURES) is plain  # no subset, no prior: the model itself, as before
    with pytest.raises(ValueError):
        P.served_model(plain, R.FEATURES, {"prior_beta": 1.0})
    sub = P.served_model(spectral_model({"feature_subset": {"dropped": list(DROP)}}), R.FEATURES)  # a subset without a prior: beta 0
    np.testing.assert_array_equal(sub.raw(X), margin)


@pytest.mark.parametrize("beta", [0.0, 0.3, 50.0])
def test_reranker_serves_margin_plus_beta_prior_and_the_readers_agree(beta, tmp_path, monkeypatch):
    """The Reranker accepts the declared subset and orders by margin + beta x prior (the variant's rerank.prior_beta);
    the table readers (rankers.scope.model_of, through which read_casmi reads) wrap the same export identically."""
    from predict import merge as M
    from rankers import scope as SC
    from tests.test_rerank import PARAMS, counts_with_taxa
    side, ctx = serving_side()
    meta = {"feature_subset": {"dropped": list(DROP)}, "prior": PRIOR, "scorers": []}
    model = spectral_model(meta)
    params = json.loads(json.dumps(PARAMS))
    params["variants"]["merge_rerank"]["rerank"]["prior_beta"] = beta
    rr = R.Reranker(params, counts_with_taxa(), model=model)
    assert isinstance(rr.model, P.PriorModel) and rr.model.features == R.FEATURES
    out = rr.lists(side, ctx, {"m": None})["m"]
    keys = R.top_keys(side, "m", None)
    frag = R.fragment_features(rr.cache, side, ctx, {"m": keys})
    X = R.features(side, ctx["m"], keys, None, frag["m"], rr.counts, rr.params, rr.cfg)
    margin = model.raw(X[:, [R.FEATURES.index(f) for f in model.features]]).astype(np.float64)
    score = margin + beta * P.DocumentationPrior(PRIOR).values(X[:, [R.FEATURES.index("pop"), R.FEATURES.index("tier_b")]]) if beta else margin
    exp = M.dedup_by_metric_key(R.rerank_order(keys, score, None, rr.leader_threshold, "A"), side.smiles_of)
    assert out == exp
    if beta == 50.0:  # the prior dominates: the order is the prior's
        pv = P.DocumentationPrior(PRIOR).values(X[:, [R.FEATURES.index("pop"), R.FEATURES.index("tier_b")]])
        assert out[0] == keys[int(np.argmax(pv))] and len(set(np.round(pv, 6))) > 1
    path = tmp_path / "rerank_model_spectral_test.json"
    path.write_text(json.dumps({**model.doc, "meta": {**meta, "prior_beta": beta}}))
    monkeypatch.setitem(SC.MODEL_FILES, "spectral_test", str(path))
    m2, scorers = SC.model_of("spectral_test")
    assert scorers == [] and m2.features == R.FEATURES
    np.testing.assert_array_equal(m2.raw(X), rr.model.raw(X))
    del params["variants"]["merge_rerank"]["rerank"]["prior_beta"]
    with pytest.raises(ValueError, match="beta"):  # the variant must say beta
        R.Reranker(params, counts_with_taxa(), model=model)
