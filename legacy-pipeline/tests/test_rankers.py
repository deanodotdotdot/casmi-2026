"""The rankers harness (rankers/README.md): the scorer contract (predict/scorers), the re-ranker's extra columns on the
prediction path (predict/rerank.py, predict/run.py), the report's orders, the Kaggle lock and the code.zip contents."""
import json

import numpy as np
import pandas as pd
import pytest

from predict import merge as M
from predict import rerank as R
from predict import run as predict_run
from predict import scorers as S
from predict.submission import read_submission, validate_submission
from tests.test_merge_method import MASSES, SMILES, spec
from tests.test_rerank import PARAMS, counts_with_taxa, side  # noqa: F401  (side: the fixture)

EX = S.load("example").columns


def stump_on(features, feature: str, threshold: float) -> R.TreeModel:
    """One tree over `features`: rows with `feature` at or above `threshold` score 1, the others 0 (NaN goes left)."""
    j = list(features).index(feature)
    return R.TreeModel({"format": R.MODEL_FORMAT, "features": list(features), "objective": "binary:logistic", "base_margin": 0.0,
                        "trees": [{"feature": [j, 0, 0], "threshold": [threshold, 0, 0], "default_left": [True, False, False],
                                   "left": [1, -1, -1], "right": [2, -1, -1], "value": [0.0, 0.0, 1.0]}]})


def with_extra(params: dict, names) -> dict:
    p = json.loads(json.dumps(params))
    p["variants"]["merge_rerank"]["rerank"]["extra"] = list(names)
    return p


def test_load_contract():
    s = S.load("example")
    assert s.name == "example" and all(c.startswith("example_") for c in s.columns)
    with pytest.raises(ModuleNotFoundError):
        S.load("no_such_scorer")


def test_check_output_shapes():
    s = S.load("example")
    m = S.MoleculeInput("m", pd.DataFrame({"ionization_mode": ["positive"]}), ["K1", "K2"], ["CCO", "CCCO"])
    out = S.check_output(s, [m], s.score([m], S.Context("benchmark")))
    assert out["m"].shape == (2, 3) and out["m"][1, 0] == 4.0 and out["m"][0, 2] == 1.0
    with pytest.raises(ValueError):
        S.check_output(s, [m], {"m": np.zeros((3, 3))})


def test_reranker_extra_columns(side):  # noqa: F811
    s, q, _, _ = side
    ctx = {"m": R.molecule_context(q, [spec("[M+H]+", MASSES["KEY_A"])])}
    hits = {"m": None}
    params = with_extra(PARAMS, ["example"])
    feats = R.FEATURES + EX
    rr = R.Reranker(params, counts_with_taxa(), model=stump_on(feats, "example_heavy", 1e9))  # nothing passes: S4's order
    with pytest.raises(ValueError):
        rr.lists(s, ctx, hits)  # the extra scorer needs the raw rows and a context
    rows = {"m": pd.DataFrame({"ionization_mode": ["positive"]})}
    sc = S.Context("serve", smiles_of=s.smiles_of)
    assert rr.lists(s, ctx, hits, rows_of=rows, scorer_context=sc)["m"] == M.dedup_by_metric_key(R.top_keys(s, "m", None), s.smiles_of)  # one guess per metric key
    heavy = {k: S.load("example").heavy(s.smiles_of(k)) for k in R.top_keys(s, "m", None)}
    cut = sorted(set(heavy.values()))[-1]  # the heaviest candidates first, the rest in S4's order
    rr2 = R.Reranker(params, counts_with_taxa(), model=stump_on(feats, "example_heavy", cut))
    out = rr2.lists(s, ctx, hits, rows_of=rows, scorer_context=sc)["m"]
    s4 = R.top_keys(s, "m", None)
    top = [k for k in s4 if heavy[k] >= cut]
    assert out == M.dedup_by_metric_key(top + [k for k in s4 if k not in top], s.smiles_of) and rr2.timing["extra_example_s"] >= 0
    with pytest.raises(ValueError):  # a model without the extra columns
        R.Reranker(params, counts_with_taxa(), model=stump_on(R.FEATURES, "ranker_score", 0.5))


def test_cli_with_extra_scorer(tmp_path):
    from tests.test_rerank import DetailScorer, TAXA
    from tests.test_merge_method import write_pool
    from tests.test_predict import PEAKS_A, write_library
    import pyarrow as pa
    import pyarrow.parquet as pq
    from clean.adducts import precursor_mz
    write_library(tmp_path / "lib.parquet")
    write_pool(tmp_path / "pool.parquet")
    pool = pd.read_parquet(tmp_path / "pool.parquet")
    pool["n_taxa"] = np.array([TAXA.get(k, 0) for k in pool["molecule_key"]], np.int32)
    pool.to_parquet(tmp_path / "pool.parquet", index=False)
    feats = R.FEATURES + EX
    (tmp_path / "model.json").write_text(json.dumps(stump_on(feats, "example_positive_share", 0.5).doc))
    params = with_extra(PARAMS, ["example"])
    params["variants"]["merge_rerank"]["rerank"]["model"] = str(tmp_path / "model.json")
    (tmp_path / "params.json").write_text(json.dumps(params))
    raw = pa.table({"molecule_id": ["m1"], "spectrum_id": ["s1"], "adduct": ["[M+H]+"], "precursor_mz": [precursor_mz(MASSES["KEY_A"], "[M+H]+")],
                    "ms2_mzs": [list(PEAKS_A[0])], "ms2_normalized_intensities": [list(PEAKS_A[1])], "ionization_mode": ["positive"],
                    "instrument_type": ["timsTOF"], "collision_energy_ev": [[20.0]]})
    pq.write_table(raw, tmp_path / "test.parquet")
    out = tmp_path / "sub.csv"
    rec = predict_run.predict(tmp_path / "test.parquet", tmp_path / "lib.parquet", tmp_path / "pool.parquet", "merge_rerank", out, log=lambda s: None,
                              scorer=DetailScorer(), merge_params=tmp_path / "params.json", timing_json=tmp_path / "timing.json")
    sub = validate_submission(read_submission(out))
    assert list(sub) == ["m1"] and SMILES["KEY_A"] in sub["m1"] and "extra_example_s" in rec["stages_s"]["rerank"]


def test_report_orders():
    from rankers.report import order_rank, within_formula
    df = pd.DataFrame({"molecule_id": ["a"] * 3 + ["b"] * 2, "position": [1, 2, 3, 1, 2], "s": [0.1, np.nan, 0.5, 0.2, 0.2],
                       "is_answer": [False, True, False, False, True], "composition": ["X", "Y", "Y", "Z", "Z"]})
    df["mol"] = pd.factorize(df["molecule_id"])[0]
    assert order_rank(df, "s").tolist() == [2, 3, 1, 1, 2]  # NaN last; a tie keeps S4's position
    assert order_rank(df, "s", higher=False).tolist() == [1, 3, 2, 1, 2]
    wf = within_formula(df, "s")  # a's isomers: Y at 2 (NaN) and 3 (0.5): the answer second; b: tie, second by position
    assert wf.to_dict() == {"a": 0.5, "b": 0.5}


def test_kaggle_lock(tmp_path, monkeypatch):
    import rankers.kaggle_lock as KL
    monkeypatch.setattr(KL, "LOCK", tmp_path / "kaggle.lock")
    assert KL.holder() is None and KL.acquire("one", "x") and KL.acquire("one", "x")
    assert not KL.acquire("two", "y") and KL.holder()["owner"] == "one"
    assert not KL.release("two") and KL.release("one") and KL.holder() is None


def test_code_zip_ships_scorers_and_models():
    from deploy import kaggle as K
    files = K.code_files()
    assert "predict/scorers/__init__.py" in files and "predict/scorers/example.py" in files and "predict/rerank_model.json" in files
    assert K.variant_kaggle("merge_rerank") == {}


def test_methods_follow_merge_params():
    from predict.methods import MERGE_METHODS
    assert list(M.VARIANTS) == MERGE_METHODS == list(M.load_params()["variants"])


def test_scorer_rows_are_cleaned_like_the_pipeline(tmp_path):
    """The extra scorers see the raw test file cleaned exactly as load_views cleans it (the benchmark's query sets are
    already cleaned), and a cleaned file passes through unchanged."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from clean.adducts import precursor_mz
    from tests.test_predict import PEAKS_A
    prec = precursor_mz(MASSES["KEY_A"], "[M+H]+")
    raw = pa.table({"molecule_id": ["m1", "m1", "m2"], "spectrum_id": ["s1", "s2", "s3"], "adduct": ["M+H", "[M+H]+", "[M+Fe]+"],
                    "precursor_mz": [prec, prec, 500.0],
                    "ms2_mzs": [list(PEAKS_A[0]) + [prec + 5.0], list(PEAKS_A[0]), [100.0]],
                    "ms2_normalized_intensities": [list(PEAKS_A[1] * 1000) + [5000.0], list(PEAKS_A[1]), [1.0]],
                    "ionization_mode": ["positive"] * 3, "instrument_type": ["timsTOF"] * 3, "collision_energy_ev": [[20.0], [40.0], [20.0]]})
    pq.write_table(raw, tmp_path / "test.parquet")
    rows = predict_run.scorer_rows(tmp_path / "test.parquet", cleaned=False)
    _, _, specs, _ = predict_run.load_views(tmp_path / "test.parquet", cleaned=False)
    assert set(rows) == {"m1"} and list(rows["m1"]["adduct"]) == ["[M+H]+", "[M+H]+"]  # the unknown adduct's molecule has no row
    for (_, r), s in zip(rows["m1"].iterrows(), specs["m1"]):
        assert np.allclose(r["ms2_mzs"], s["mz"]) and np.allclose(r["ms2_normalized_intensities"], s["it"])
    same = predict_run.scorer_rows(tmp_path / "test.parquet", cleaned=True)
    assert list(same["m1"]["adduct"]) == ["M+H", "[M+H]+"] and len(same["m1"].iloc[0]["ms2_mzs"]) == len(PEAKS_A[0]) + 1
