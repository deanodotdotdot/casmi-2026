"""The re-ranker on another ranker checkpoint (results/rankers/b75/README.md): the tagged table names (every untagged name
as before), a variant's ranker block (absent: the caller's checkpoint and embeddings, so every existing variant is
unchanged; present: its files found locally or under $KAGGLE_ROOT/input, never a silent fallback to final30), the
query-embedding caches that never overwrite final30's, the scope caches of a tag, and rankers/scope.py compare pairing
two sides by their table tags."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from predict import ranker as PR
from rankers import common as RC
from rankers import scope as SC

PARAMS = json.loads((RC.ROOT / "predict" / "merge_params.json").read_text())


# ------------------------------------------------------------------------------------------- the tagged table path

def test_tagged_table_names_and_the_untagged_ones_unchanged():
    assert RC.table_name(1, top=300, tag="b75") == "t1_top300_b75"
    assert RC.table_name(1, True, top=300, tag="b75") == "t1_retier_top300_b75"
    assert RC.table_name(1, True, "resample", 300, "b75") == "t1_retier_resample_top300_b75"
    assert RC.table_name(2, True, "resample", 300, "b75") == "t2_retier_resample_top300_b75"
    assert RC.table_name(1, top=300) == "t1_top300" and RC.table_name(1, top=300, tag=None) == "t1_top300" and RC.table_name(2) == "t2"
    assert RC.score_path("frag2", 2, top=300, tag="b75").name == "scores_t2_top300_b75.parquet"
    assert RC.score_path("frag2", 2, True, None, "resample", 4, 300, "b75").name == "scores_t2_retier_resample_top300_b75_fold4.parquet"
    assert RC.score_path("glacier", 1, True, variant="resample", top=300).name == "scores_t1_retier_resample_top300.parquet"
    from benchmark.rerank_features import table_path
    assert table_path(1, False, None, 300, "b75").name == "rerank_t1_top300_b75.parquet"
    assert table_path(1, True, "resample", 300, "b75").name == "rerank_t1_retier_resample_top300_b75.parquet"
    assert table_path(1, True, None, 300).name == "rerank_t1_retier_top300.parquet" and table_path(2).name == "rerank_t2.parquet"
    from rankers import folds as FO
    assert FO.fold_score_path(2, 0, True, "resample", 300, "b75").name == "scores_t2_retier_resample_top300_b75_fold0.parquet"
    assert FO.fold_score_path(2, 0, top=300).name == "scores_t2_top300_fold0.parquet"
    for bad in ("B75", "b_75", "75b", "", "b-75"):
        with pytest.raises(ValueError):
            RC.table_name(1, top=300, tag=bad)


def test_query_embeddings_of_another_ranker_never_overwrite_final30s(tmp_path, monkeypatch):
    """benchmark.baselines.merge_query_embeddings with a tag's cache: a mismatched or missing file is re-embedded into the
    tag's file by an atomic replace (a new inode: a hard link to another file is never written through); final30's
    file is untouched."""
    import benchmark.baselines as BL
    from benchmark import ROOT
    assert BL.query_embeddings_path(1) == BL.MERGE_BUILD / "query_embeddings_t1.npy"
    assert BL.query_embeddings_path(2, "b75") == ROOT / "build" / "rankers" / "b75" / "query_embeddings_t2.npy"
    bench = tmp_path / "bench"
    bench.mkdir()
    pd.DataFrame({"molecule_id": ["m1", "m2"]}).to_parquet(bench / "tier1_answers.parquet")
    monkeypatch.setattr(BL, "BUILD", bench)
    monkeypatch.setattr(BL, "ROOT", tmp_path)
    queries = {"m1": [{"x": 1}, {"x": 2}], "m2": [{"x": 3}]}

    class Scorer:
        def embed(self, specs):
            return np.array([[float(s["x"]), 1.0] for s in specs], np.float32)

    other = tmp_path / "other.npy"
    np.save(other, np.zeros((3, 2), np.float32))
    cache = tmp_path / "rankers" / "b75" / "query_embeddings_t1.npy"
    cache.parent.mkdir(parents=True)
    os.link(other, cache)  # a hard link to another file: the write must not go through it
    emb, info = BL.merge_query_embeddings(Scorer(), 1, queries, lambda *_: None, cache)
    assert np.array_equal(emb["m1"], [[1, 1], [2, 1]]) and np.array_equal(emb["m2"], [[3, 1]])
    assert "embedded_s" in info and np.array_equal(np.load(other), np.zeros((3, 2)))
    assert os.stat(cache).st_ino != os.stat(other).st_ino
    emb2, info2 = BL.merge_query_embeddings(Scorer(), 1, queries, lambda *_: None, cache)
    assert info2.get("reused") and np.array_equal(emb2["m1"], emb["m1"])


def test_use_tag_points_the_writable_caches_at_the_tag(monkeypatch):
    for name in ("FRAGMENTS", "KEY_PARTS", "KEY_PARTS_READ", "FINGERPRINTS", "FINGERPRINTS_READ", "METRIC_KEYS", "METRIC_KEYS_BASE"):
        monkeypatch.setattr(SC, name, getattr(SC, name))  # restored after the test
    before = (SC.FRAGMENTS, SC.KEY_PARTS, SC.METRIC_KEYS)
    assert SC.use_tag(None) is None and (SC.FRAGMENTS, SC.KEY_PARTS, SC.METRIC_KEYS) == before
    d = SC.use_tag("b75")
    assert d == RC.BUILD / "b75"
    assert SC.FRAGMENTS == d / "fragments" and SC.KEY_PARTS == d / "key_cache" and SC.FINGERPRINTS == d / "fingerprints"
    assert SC.METRIC_KEYS == d / "candidate_metric_keys.parquet" and SC.METRIC_KEYS_BASE == SC.SCOPE_BUILD / "candidate_metric_keys.parquet"
    assert SC.KEY_PARTS_READ == (SC.SCOPE_BUILD / "key_cache",) and SC.FINGERPRINTS_READ == (SC.SCOPE_BUILD / "fingerprints",)


def test_tagged_keys_and_compositions_read_the_scopes_parts_and_write_only_the_tags(monkeypatch, tmp_path):
    import benchmark.scorer as BS
    shared = tmp_path / "shared.parquet"
    pd.DataFrame({"smiles": ["CCO"], "key": ["LFQSCWFLJHTTHZ"], "composition": ["C2O1"]}).to_parquet(shared)
    scope_parts, own = tmp_path / "scope_parts", tmp_path / "own"
    scope_parts.mkdir()
    pd.DataFrame({"smiles": ["CCN"], "key": ["QUSNBJAOOMFDIB"], "composition": ["C2N1"]}).to_parquet(scope_parts / "part-00000.parquet")
    monkeypatch.setattr(BS, "KEY_CACHE", shared)
    monkeypatch.setattr(SC, "ALIAS_KEY_PARTS", tmp_path / "none")
    monkeypatch.setattr(SC, "KEY_PARTS_READ", (scope_parts,))
    monkeypatch.setattr(SC, "KEY_PARTS", own)
    before = sorted(p.name for p in scope_parts.iterdir())
    out = SC.keys_and_compositions(["CCO", "CCN", "CCC"], processes=1, log=lambda *_: None)
    assert out["CCO"][0] == "LFQSCWFLJHTTHZ" and out["CCN"][0] == "QUSNBJAOOMFDIB" and out["CCC"][1] == "C3"
    assert SC.keys_and_compositions.last_counts["computed"] == 1
    assert sorted(p.name for p in scope_parts.iterdir()) == before and len(list(own.glob("part-*.parquet"))) == 1


# ------------------------------------------------------------------------------------------------ the ranker block

def test_every_variant_without_a_ranker_block_keeps_the_callers_ranker():
    """No variant registered before this branch has a ranker block, and variant_ranker hands their checkpoint and
    embeddings back unchanged (predict.run and benchmark/baselines.py: final30 by default, the kernel's dataset copies
    on Kaggle)."""
    from predict import CHECKPOINT, POOL_EMBEDDINGS
    for name, cfg in PARAMS["variants"].items():
        if name.endswith("_b75"):
            continue
        assert PR.RANKER_BLOCK not in cfg, name
        assert PR.variant_ranker(cfg, CHECKPOINT, POOL_EMBEDDINGS) == (CHECKPOINT, POOL_EMBEDDINGS, None)
        assert PR.variant_ranker(cfg, "x/ranker.pt", "x/pool_A_embeddings") == ("x/ranker.pt", "x/pool_A_embeddings", None)


def _dataset(d):
    d.mkdir(parents=True)
    for n in ("ranker.pt", "pool_A_embeddings.npy", "pool_A_embeddings_keys.parquet"):
        (d / n).write_bytes(b"x")
    return d


def test_a_ranker_block_resolves_locally_then_under_the_kaggle_input(tmp_path, monkeypatch):
    import predict
    monkeypatch.setattr(predict, "ROOT", tmp_path / "repo")
    block = {"checkpoint": "mass-spec-ranker-b75/ranker.pt", "pool_embeddings": "mass-spec-ranker-b75/pool_A_embeddings",
             "local": "build/rankers/b75/kaggle_dataset", "tag": "b75"}
    cfg = {"ranker": block}
    monkeypatch.setenv("KAGGLE_ROOT", str(tmp_path / "kaggle"))
    with pytest.raises(FileNotFoundError):  # neither local nor attached: never final30's files
        PR.variant_ranker(cfg, "final/best.pt", "pool_A_embeddings", log=lambda *_: None)
    k = _dataset(tmp_path / "kaggle" / "input" / "datasets" / "user" / "mass-spec-ranker-b75")
    _dataset(tmp_path / "kaggle" / "input" / "datasets" / "user" / "mass-spec-pipeline")  # the pipeline dataset's own ranker.pt is not taken
    ckpt, stem, tag = PR.variant_ranker(cfg, "final/best.pt", "pool_A_embeddings", log=lambda *_: None)
    assert (ckpt, stem, tag) == (k / "ranker.pt", k / "pool_A_embeddings", "b75")
    loc = _dataset(tmp_path / "repo" / "build" / "rankers" / "b75" / "kaggle_dataset")
    ckpt, stem, tag = PR.variant_ranker(cfg, "final/best.pt", "pool_A_embeddings", log=lambda *_: None)
    assert (ckpt, stem) == (loc / "ranker.pt", loc / "pool_A_embeddings")
    (loc / "pool_A_embeddings_keys.parquet").unlink()
    with pytest.raises(FileNotFoundError):
        PR.variant_ranker(cfg, "final/best.pt", "pool_A_embeddings", log=lambda *_: None)


def test_the_registered_b75_variant_differs_from_s1_only_by_its_ranker_model_and_dataset():
    name = "merge_rerank_combined3_regroup_top300_b75"
    if name not in PARAMS["variants"]:
        pytest.skip("not registered (the rule of results/rankers/b75/README.md decides)")
    s1, b75 = PARAMS["variants"]["merge_rerank_combined3_regroup_top300"], PARAMS["variants"][name]
    assert b75["ranker"] == {"checkpoint": "mass-spec-ranker-b75/ranker.pt", "pool_embeddings": "mass-spec-ranker-b75/pool_A_embeddings",
                             "local": "build/rankers/b75/kaggle_dataset", "tag": "b75"}
    assert {k: v for k, v in b75["rerank"].items() if k != "model"} == {k: v for k, v in s1["rerank"].items() if k != "model"}
    assert b75["rerank"]["model"] == "rerank_model_combined3_regroup_top300_b75.json"
    assert b75["kaggle"]["datasets"] == s1["kaggle"]["datasets"] + [{"slug": "mass-spec-ranker-b75", "local": "build/rankers/b75/kaggle_dataset"}]
    assert {k: v for k, v in b75.items() if k not in ("ranker", "rerank", "kaggle", "submission")} == \
           {k: v for k, v in s1.items() if k not in ("rerank", "kaggle", "submission")}


# ------------------------------------------------------------------------------------- compare by table tag

def test_compare_pairs_two_sides_by_their_table_tags(monkeypatch):
    assert SC.parse_scope("300:b75") == (300, "b75") and SC.parse_scope("300") == (300, None) and SC.parse_scope("100") == (None, None)
    with pytest.raises(ValueError):
        SC.parse_scope("300:B")
    assert SC.side_name("x", 300, "b75") == "x@top300:b75" and SC.side_name("y", None) == "y@top100"
    import rankers.realistic as RL
    ids = np.array([f"m{i}" for i in range(40)])
    monkeypatch.setattr(RL, "dev_mask", lambda i: np.ones(len(i), bool))
    monkeypatch.setattr(RL, "group_masks", lambda i: {"refs >= 1": np.arange(len(i)) % 2 == 0, "would-be A": np.arange(len(i)) % 2 == 1,
                                                      "would-be B": np.arange(len(i)) % 3 == 0, "would-be 3": np.zeros(len(i), bool)})
    monkeypatch.setattr(SC, "use_metric_keys", lambda: None)
    monkeypatch.setattr(SC, "use_tag", lambda tag: seen.setdefault("use_tag", tag))
    monkeypatch.setattr(SC, "model_record", lambda label: {"model": label, "md5": "0"})
    seen = {}
    rng = np.random.default_rng(0)
    level = {"a": 0.6, "b": 0.5}

    def model_rr(label, top, keep, tag=None):
        seen.setdefault("calls", []).append((label, top, tag))
        v = level[label] + 0.0 * rng.random(len(ids))
        rr = {c: np.full(len(ids), v) for c in ("class1", "class1_k1", "class1_k3", "class1_k10", "class2")}
        model_rr.resample = (ids[:10], np.full(10, level[label]))
        return ids, rr, ids[:10], np.full(10, level[label]), ["frag2"]

    monkeypatch.setattr(SC, "model_rr", model_rr)
    doc = SC.compare([("a", 300, "b", 300, "b75", None)], None, rules=True)
    assert seen["use_tag"] == "b75" and seen["calls"] == [("a", 300, "b75"), ("b", 300, None)]
    name = "a@top300:b75 - b@top300"
    assert list(doc["pairs"]) == [name] and doc["pairs"][name]["a"]["table_tag"] == "b75" and "table_tag" not in doc["pairs"][name]["b"]
    p = doc["pairs"][name]["realistic"]["paired"][name]
    assert p[RL.CLASS1]["difference"] == pytest.approx(0.1) and p[RL.CLASS2A]["difference"] == pytest.approx(0.1)
    b = doc["pairs"][name]["boards"]["mean of kept and resampled"]["0.2"]["delta"]
    assert b == pytest.approx(0.19 * 0.1 + 0.28 * 0.1 + 0.2 * 0.1)
    assert doc["pairs"][name]["rule_amended"]["adopted"]
    with pytest.raises(SystemExit):  # one tag per run: its metric-key file layers the scope's
        SC.compare([("a", 300, "b", 300, "b75", "c75")], None)


def test_compare_pairs_the_tier2_out_of_fold_files(tmp_path, monkeypatch):
    rows = []
    for lab, v in (("a", 0.7), ("b", 0.5)):
        for c in ("class1", "class1_k1", "class1_k3", "class1_k10", "class2"):
            rows.append(pd.DataFrame({"model": "stacked", "table": "plain", "condition": c, "molecule_id": ["1", "2", "3"], "rr": v}))
        rows.append(pd.DataFrame({"model": "base", "table": "plain", "condition": "class2", "molecule_id": ["1", "2", "3"], "rr": 0.0}))
        rows.append(pd.DataFrame({"model": "stacked", "table": "retier", "condition": "class2", "molecule_id": ["1", "2"], "rr": v / 2}))
        pd.concat(rows[-7:], ignore_index=True).to_parquet(tmp_path / f"oof_{lab}.parquet")
    monkeypatch.setitem(SC.OOF_FILES, "a", tmp_path / "oof_a.parquet")
    monkeypatch.setitem(SC.OOF_FILES, "b", tmp_path / "oof_b.parquet")
    out = SC.oof_pairing("a", "b", {"1", "2", "3"})
    assert out["plain"]["n"] == 3 and out["plain"]["paired"]["class2"]["difference"] == pytest.approx(0.2)
    import benchmark.merge_rerank as MR
    w1, w2, _ = MR.MIXES["mostly new (20/40/40)"]
    assert out["plain"]["paired"]["20/40/40"]["difference"] == pytest.approx((w1 + w2) * 0.2)  # class 3 reads 0 in the mix
    assert out["retier"]["n"] == 2 and out["retier"]["paired"]["class2"]["difference"] == pytest.approx(0.1)
    assert SC.oof_pairing("a", "missing", None) is None


def test_folds_find_their_table_when_the_recorded_worktree_is_gone(tmp_path, monkeypatch):
    """build/rankers/hygiene/folds_t2.json names its table by the absolute path of the worktree that wrote it; once that
    worktree is removed, rankers.folds.folds reads the same file through this checkout's build/merge/, md5 still checked."""
    from rankers import folds as FO
    merge = tmp_path / "merge"
    merge.mkdir()
    (merge / "rerank_t2.parquet").write_bytes(b"table")
    doc = {"table": str(tmp_path / "gone" / "build" / "merge" / "rerank_t2.parquet"), "table_md5": FO.md5(merge / "rerank_t2.parquet"), "folds": {"0": ["a"], "1": ["b"]}}
    f = tmp_path / "folds_t2.json"
    f.write_text(json.dumps(doc))
    monkeypatch.setattr(FO, "FOLDS_FILE", f)
    monkeypatch.setattr(FO, "MERGE_BUILD", merge)
    FO.folds.cache_clear()
    try:
        assert FO.folds() == {0: ["a"], 1: ["b"]}
        (merge / "rerank_t2.parquet").write_bytes(b"another table")
        FO.folds.cache_clear()
        with pytest.raises(ValueError):
            FO.folds()
    finally:
        FO.folds.cache_clear()


REAL = os.environ.get("B75_REAL_DATA") == "1"
HAVE = (RC.ROOT / "build" / "benchmark" / "submissions" / "merge_rerank_combined3_regroup_top300@poolAB_t1_class2.csv").exists() and \
    (RC.BUILD / "b75" / "fragments").is_dir()


@pytest.mark.skipif(not (REAL and HAVE), reason="opt-in (B75_REAL_DATA=1; loads the library, the ranker and the scorers, about 25 GB): "
                                                "needs main's end-to-end S1 submissions and rankers/scope.py seed --tag b75")
def test_s1_served_lists_unchanged_on_a_sample(monkeypatch):
    """merge_rerank_combined3_regroup_top300's served lists on a seeded sample of dev molecules, by this branch's serving
    code, equal the lists of main's end-to-end run (rankers/scope.py check-unchanged --method
    merge_rerank_combined3_regroup_top300 --tag b75; its record results/rankers/b75/unchanged_s1.json)."""
    for name in ("FRAGMENTS", "KEY_PARTS", "KEY_PARTS_READ", "FINGERPRINTS", "FINGERPRINTS_READ", "METRIC_KEYS", "METRIC_KEYS_BASE"):
        monkeypatch.setattr(SC, name, getattr(SC, name))
    from predict.scorers.glacier._scorer import SIM_CACHE, SIM_CACHE_ENV
    monkeypatch.setenv(SIM_CACHE_ENV, str(SIM_CACHE))
    SC.use_tag("b75")
    doc = SC.check_unchanged("merge_rerank_combined3_regroup_top300", n=8, conditions=("class2",), log=lambda *_: None)
    assert doc["pass"], doc["conditions"]
