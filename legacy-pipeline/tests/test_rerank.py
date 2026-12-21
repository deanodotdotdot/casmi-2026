"""predict/rerank.py and the re-ranker's side of predict/merge.py on the hand-written pool of tests/test_merge_method.py:
the windows' detail (scores before and after the tier prior, per-spectrum statistics, masses, the window's mean, sd,
margin and formula groups), the re-tiering hook, S4's order read to 100 with its fill, the feature vector of each
candidate (window, fill-only and out-of-window library hits), the pool counts with n_taxa, our JSON export of an XGBoost
booster against XGBoost's predict, the two variants' orders, and the re-ranker's
lists."""
import json

import numpy as np
import pytest

from predict import merge as M
from predict import rerank as R
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from clean.adducts import precursor_mz
from predict import run as predict_run
from predict.submission import FALLBACK_GUESS, read_submission, validate_submission
from tests.test_merge_method import COUNTS, MASSES, POOL_ROWS, SMILES, FakeScorer, hit, mol, spec, write_pool
from tests.test_predict import PEAKS_A, PEAKS_C, write_library

PARAMS = M.load_params()
TAXA = {"KEY_B": 3, "KEY_C": 1}
C = {c: i for i, c in enumerate(R.FEATURES)}


class DetailScorer(FakeScorer):
    """FakeScorer with the pool's masses and key index, which the re-ranker's detail reads."""

    def __init__(self):
        super().__init__()
        self.pool.mass = self.mass
        self.pool.index = {k: i for i, k in enumerate(self.pool.keys)}


def counts_with_taxa() -> M.PoolCounts:
    keys = [r[0] for r in POOL_ROWS]
    return M.PoolCounts(keys, [COUNTS.get(k, (0, 0))[0] for k in keys], [COUNTS.get(k, (0, 0))[1] for k in keys], [TAXA.get(k, 0) for k in keys])


def rerank_side(scorer, pool_path, **kw):
    return M.MergeRanker.for_variant(scorer, PARAMS, "merge_rerank", pool_path, pool_counts=counts_with_taxa(), keep=R.KEEP_RERANK, detail=True,
                                     fill_below=R.FILL_BELOW_RERANK, **kw)


@pytest.fixture
def side(tmp_path):
    write_pool(tmp_path / "pool.parquet")
    scorer = DetailScorer()
    q = mol(scorer, [spec("[M+H]+", MASSES["KEY_A"])])
    s = rerank_side(scorer, tmp_path / "pool.parquet")
    s.prepare([q])
    return s, q, scorer, tmp_path


def test_window_detail(side):
    s, q, _, _ = side
    w = s.window["m"]
    # merge_rerank's side is merge_prior's: tier A within 10 ppm (A, B, D), tier B within 5 ppm (E, times 0.6)
    assert s.spec == M.side_spec(PARAMS["variants"]["merge_prior"]) and w.size == 4
    d = dict(zip(w.keys, range(len(w.keys))))
    score = {"KEY_A": 0.5, "KEY_B": 0.8, "KEY_D": 0.3, "KEY_E": 0.54}
    for k, v in score.items():
        assert w.detail["score"][d[k]] == pytest.approx(v, abs=1e-6)
    assert w.detail["wmean"][d["KEY_E"]] == pytest.approx(0.9, abs=1e-6)  # before the tier prior
    assert w.detail["smax"][d["KEY_E"]] == pytest.approx(0.9) and w.detail["smin"][d["KEY_B"]] == pytest.approx(0.8)  # one spectrum
    assert w.detail["mass"][d["KEY_D"]] == pytest.approx(MASSES["KEY_A"] + 0.0005)
    s4 = np.array(list(score.values()))
    assert w.detail["mean"] == pytest.approx(s4.mean()) and w.detail["sd"] == pytest.approx(s4.std(ddof=1))
    assert w.detail["margin"] == pytest.approx(0.8 - 0.54, abs=1e-6)
    assert R.group_size(w.detail, [MASSES["KEY_A"], MASSES["KEY_A"] + 0.0005, 123.0]).tolist() == [2.0, 1.0, 0.0]  # A and B share a formula
    # the fill window (the main window holds fewer than FILL_BELOW_RERANK) adds F, tier B within 10 ppm
    assert s.fill["m"] is not None and "KEY_F" in set(s.fill["m"].keys)


def test_top_keys_and_features(side):
    s, q, scorer, _ = side
    hits = {"KEY_C": M.Hit(0.75, 0.8, 1, 1)}  # promoted, outside the window (300.6 Da)
    keys = R.top_keys(s, "m", hits)
    assert keys[0] == "KEY_C" and keys[-1] == "KEY_F" and len(keys) == 6  # the promoted hit, the window, the fill's F
    assert keys[:5] == ["KEY_C"] + list(s.window["m"].keys)
    assert s.keys("merge_prior", "m", hits) == keys[:6]  # S4's own list is the same order
    ctx = R.molecule_context(q, [spec("[M+H]+", MASSES["KEY_A"])])
    frag = {k: np.array([0.1, 0.2, 0.3, 0.4]) * (i + 1) for i, k in enumerate(keys)}
    X = R.features(s, ctx, keys, hits, frag, counts_with_taxa(), PARAMS, PARAMS["variants"]["merge_rerank"])
    assert X.shape == (6, len(R.FEATURES))
    row = dict(zip(keys, X))
    w = s.window["m"].detail
    # a window candidate: z over the window, S4's order score, the tier, the counts
    b = row["KEY_B"]
    assert b[C["ranker_z"]] == pytest.approx((0.8 - w["mean"]) / w["sd"]) and b[C["order_score"]] == pytest.approx(b[C["ranker_z"]])  # B has no counts
    assert b[C["n_taxa"]] == pytest.approx(np.log1p(3)) and b[C["formula_group"]] == 2 and b[C["tier_b"]] == 0 and b[C["tier_factor"]] == 1
    e = row["KEY_E"]
    assert e[C["tier_b"]] == 1 and e[C["tier_factor"]] == pytest.approx(0.6) and e[C["ranker_wmean"]] == pytest.approx(0.9)
    d = row["KEY_D"]
    assert d[C["pop"]] == pytest.approx(np.log1p(1000) + np.log1p(50)) and d[C["pop_pmid"]] == pytest.approx(np.log1p(1000))
    assert d[C["order_score"]] == pytest.approx(d[C["ranker_z"]] + 0.15 * d[C["pop"]])
    assert d[C["mass_error_ppm"]] == pytest.approx(0.0005 / MASSES["KEY_A"] * 1e6, rel=1e-4)
    # the out-of-window hit: scored from its own embedding (0.1 under [M+H]+), z by the main window, its library evidence
    c = row["KEY_C"]
    assert c[C["ranker_score"]] == pytest.approx(0.1) and c[C["ranker_z"]] == pytest.approx((0.1 - w["mean"]) / w["sd"])
    assert c[C["formula_group"]] == 0 and c[C["mass_error_ppm"]] == pytest.approx(0.5 / MASSES["KEY_A"] * 1e6, rel=1e-4)
    assert [c[C[f]] for f in ("lib_best_cosine", "lib_mean_cosine", "lib_matching_share", "lib_n_rows", "lib_rank", "lib_above_cutoff")] == [0.8, 0.75, 1.0, 1, 1, 1]
    assert np.isnan(b[C["lib_rank"]]) and b[C["lib_n_rows"]] == 0 and b[C["lib_mean_cosine"]] == 0
    # the fill-only F: z over the fill window
    f = s.fill["m"].detail
    fs = row["KEY_F"]
    assert fs[C["ranker_score"]] == pytest.approx(0.95 * 0.6, abs=1e-6) and fs[C["ranker_z"]] == pytest.approx((0.57 - f["mean"]) / f["sd"], abs=1e-6)
    assert list(X[:, C["s4_rank"]]) == [1, 2, 3, 4, 5, 6] and (X[:, C["window_size"]] == 4).all()
    assert (X[:, C["n_spectra"]] == 1).all() and (X[:, C["positive_share"]] == 1).all()
    np.testing.assert_allclose(X[:, [C[c] for c in R.fragments.FEATURES]], np.array([frag[k] for k in keys]))


def test_retier(tmp_path):
    write_pool(tmp_path / "pool.parquet")
    scorer = DetailScorer()
    q = mol(scorer, [spec("[M+H]+", MASSES["KEY_A"])])
    s = rerank_side(scorer, tmp_path / "pool.parquet", retier={"m": {"KEY_A"}})
    s.prepare([q])
    w = s.window["m"]
    i = list(w.keys).index("KEY_A")
    assert w.tiers[i] == "B" and w.detail["score"][i] == pytest.approx(0.3) and w.detail["wmean"][i] == pytest.approx(0.5) and w.size == 4
    assert s.smiles_of("KEY_A") == scorer.smiles_of["KEY_A"]


def test_pool_counts_with_taxa(tmp_path):
    c = counts_with_taxa()
    assert len(c) == 5  # A, C, D, F by their counts, B by its taxa; E has none
    np.testing.assert_allclose(c.parts(["KEY_B", "KEY_E", "KEY_D"]), [[0, 0, np.log1p(3)], [0, 0, 0], [np.log1p(1000), np.log1p(50), 0]])
    assert c.pop(["KEY_B"])[0] == 0.0  # taxa are not part of pop
    c.write(tmp_path / "counts.parquet")
    back = M.PoolCounts.read(tmp_path / "counts.parquet")
    np.testing.assert_allclose(back.parts(["KEY_B", "KEY_D"]), c.parts(["KEY_B", "KEY_D"]))
    with pytest.raises(ValueError):
        M.PoolCounts(["K"], [1], [0]).parts(["K"])


@pytest.mark.parametrize("objective", ["binary:logistic", "rank:ndcg"])
def test_export_matches_xgboost(tmp_path, objective):
    import xgboost as xgb
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, len(R.FEATURES)))
    X[rng.random(X.shape) < 0.15] = np.nan
    y = (np.nan_to_num(X[:, 0]) + 0.5 * np.nan_to_num(X[:, 3]) + rng.normal(size=len(X)) > 1.5).astype(int)
    params = {"objective": objective, "eta": 0.05, "max_depth": 3, "min_child_weight": 10, "subsample": 0.8, "colsample_bytree": 0.8, "tree_method": "hist", "seed": 0, "nthread": 1}
    if objective == "binary:logistic":
        d = xgb.DMatrix(X, label=y, weight=np.where(rng.random(len(X)) < 0.5, 2.0, 0.25), feature_names=list(R.FEATURES), nthread=1)
    else:
        d = xgb.DMatrix(X, label=y, qid=np.repeat(np.arange(30), 100), feature_names=list(R.FEATURES), nthread=1)
    booster = xgb.train(params, d, 40)
    doc = R.export_xgb(booster, R.FEATURES, {"note": "test"})
    (tmp_path / "m.json").write_text(json.dumps(doc))
    m = R.TreeModel.read(tmp_path / "m.json")
    Xt = rng.normal(size=(500, len(R.FEATURES)))
    Xt[rng.random(Xt.shape) < 0.2] = np.nan
    dt = xgb.DMatrix(Xt, feature_names=list(R.FEATURES), nthread=1)
    np.testing.assert_array_equal(m.raw(Xt), booster.predict(dt, output_margin=True))  # float32, tree after tree, from the base margin
    np.testing.assert_array_equal(m.raw(Xt[:7]), m.raw(Xt)[:7])  # row by row: scoring molecules together or apart gives the same margins
    if objective == "binary:logistic":
        np.testing.assert_allclose(m.proba(Xt), booster.predict(dt), atol=1e-6)
    else:
        with pytest.raises(ValueError):
            m.proba(Xt)
    assert doc["n_trees"] == 40 and doc["objective"] == objective


def test_rerank_order():
    keys = ["H", "W1", "W2", "W3"]
    raw = np.array([0.1, 0.5, 0.5, 0.9])
    assert R.rerank_order(keys, raw, {}, 0.7, "A") == ["W3", "W1", "W2", "H"]  # ties by S4's position
    assert R.rerank_order(keys, raw, {"H": hit(0.8)}, 0.7, "B") == ["H", "W3", "W1", "W2"]  # the promoted leader stays
    assert R.rerank_order(keys, raw, {"H": hit(0.6)}, 0.7, "B") == ["W3", "W1", "W2", "H"]  # below the cutoff: re-ranked
    assert R.rerank_order([], np.zeros(0), None, 0.7, "A") == []
    with pytest.raises(ValueError):
        R.rerank_order(keys, raw, {}, 0.7, "C")


def stump(feature: str, threshold: float) -> R.TreeModel:
    """One tree: rows with `feature` at or above `threshold` score 1, the others 0 (NaN goes left)."""
    return R.TreeModel({"format": R.MODEL_FORMAT, "features": list(R.FEATURES), "objective": "binary:logistic", "base_margin": 0.0,
                        "trees": [{"feature": [R.FEATURES.index(feature), 0, 0], "threshold": [threshold, 0, 0], "default_left": [True, False, False],
                                   "left": [1, -1, -1], "right": [2, -1, -1], "value": [0.0, 0.0, 1.0]}]})


def test_reranker_lists(side):
    s, q, _, _ = side
    ctx = {"m": R.molecule_context(q, [spec("[M+H]+", MASSES["KEY_A"])])}
    hits = {"m": {"KEY_C": M.Hit(0.75, 0.8, 1, 1)}}
    params = json.loads(json.dumps(PARAMS))
    rr = R.Reranker(params, counts_with_taxa(), model=stump("ranker_score", 0.55))
    out = rr.lists(s, ctx, hits)
    s4 = R.top_keys(s, "m", hits["m"])
    # A: the candidates scoring above 0.55 (B 0.8, F 0.57) first in S4's order, then the rest in S4's order
    high = [k for k in s4 if k in ("KEY_B", "KEY_F")]
    assert out["m"] == M.dedup_by_metric_key(high + [k for k in s4 if k not in high], s.smiles_of)
    assert "KEY_E" in s4 and "KEY_E" not in out["m"]  # E is B's structure written another way: one guess per metric key
    params["variants"]["merge_rerank"]["rerank"]["dedup"] = False
    assert R.Reranker(params, counts_with_taxa(), model=stump("ranker_score", 0.55)).lists(s, ctx, hits)["m"] == high + [k for k in s4 if k not in high]
    del params["variants"]["merge_rerank"]["rerank"]["dedup"]
    params["variants"]["merge_rerank"]["rerank"]["variant"] = "B"
    rb = R.Reranker(params, counts_with_taxa(), model=stump("ranker_score", 0.55))
    assert rb.lists(s, ctx, hits)["m"][0] == "KEY_C"  # the promoted leader stays first
    with pytest.raises(ValueError):
        R.Reranker(params, counts_with_taxa(), model=R.TreeModel({**stump("ranker_score", 0.5).doc, "features": ["x"]}))


def test_cli_merge_rerank(tmp_path):
    write_library(tmp_path / "lib.parquet")
    write_pool(tmp_path / "pool.parquet")
    pool = pd.read_parquet(tmp_path / "pool.parquet")
    pool["n_taxa"] = np.array([TAXA.get(k, 0) for k in pool["molecule_key"]], np.int32)  # the column the re-ranker reads
    pool.to_parquet(tmp_path / "pool.parquet", index=False)
    (tmp_path / "model.json").write_text(json.dumps(stump("ranker_score", 0.55).doc))
    raw = pa.table({"molecule_id": ["m1", "m1", "m2", "m3", "m4"], "spectrum_id": ["s1", "s2", "s3", "s4", "s5"],
                    "adduct": ["[M+H]+", "M+H", "[M-H]-", "[M+Fe]+", "[M+H]+"],
                    "precursor_mz": [precursor_mz(MASSES["KEY_A"], "[M+H]+")] * 2 + [precursor_mz(MASSES["KEY_C"], "[M-H]-"), 500.0, 800.0],
                    "ms2_mzs": [list(PEAKS_A[0]) + [320.0], list(PEAKS_A[0]), list(PEAKS_C[0]), [100.0], [100.0, 200.0]],
                    "ms2_normalized_intensities": [list(PEAKS_A[1] * 1000) + [5000.0], list(PEAKS_A[1]), list(PEAKS_C[1]), [1.0], [1.0, 0.5]],
                    "instrument_type": ["timsTOF"] * 5, "collision_energy_ev": [[20.0, 40.0], [40.0], [20.0], None, [60.0]]})
    pq.write_table(raw, tmp_path / "test.parquet")
    first = {}
    for variant in ("A", "B"):
        params = json.loads(json.dumps(PARAMS))
        params["variants"]["merge_rerank"]["rerank"].update(model=str(tmp_path / "model.json"), variant=variant)
        (tmp_path / f"params_{variant}.json").write_text(json.dumps(params))
        out = tmp_path / f"sub_{variant}.csv"
        rec = predict_run.predict(tmp_path / "test.parquet", tmp_path / "lib.parquet", tmp_path / "pool.parquet", "merge_rerank", out, log=lambda s: None,
                                  scorer=DetailScorer(), merge_params=tmp_path / f"params_{variant}.json", timing_json=tmp_path / "timing.json",
                                  fragment_cache=tmp_path / "frag")
        sub = validate_submission(read_submission(out))
        assert list(sub) == ["m1", "m2", "m3", "m4"] and sub["m3"] == [FALLBACK_GUESS] and sub["m4"] == [FALLBACK_GUESS]
        assert rec["stages_s"]["rerank"]["fragmented"] >= 0 and len(list((tmp_path / "frag").glob("part-*.parquet"))) >= 1
        first[variant] = sub["m1"]
    # S4 lists KEY_A first (a library hit at cosine 1.0); the stump prefers B (0.8) and F (0.57): A demotes the leader, B keeps it
    assert first["A"][0] == SMILES["KEY_B"] and SMILES["KEY_A"] in first["A"]
    assert first["B"][0] == SMILES["KEY_A"] and first["B"][1] == SMILES["KEY_B"]
