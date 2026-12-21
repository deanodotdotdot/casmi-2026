"""The wider candidate scope (rankers/scope.py; results/rankers/scope/README.md): the variants without scope keys keep
exactly the side, the lists and GLACIER's candidates of before; a variant's scope widens S4's list as a prefix-consistent
extension; the scorers get the variant's options through Context.extra; the table names; the caches that never write
the shared build/ (hard-linked parts, layered metric keys and fingerprints); a plain table read at another path as
benchmark.merge_rerank.Tier reads its own."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from predict import merge as M
from predict import rerank as R
from predict import scorers as S
from predict.scorers.glacier import _scorer as GS
from rankers import common as RC
from rankers import scope as SC
from tests.test_merge_method import MASSES, spec
from tests.test_rerank import PARAMS, counts_with_taxa, side, stump  # noqa: F401  (side: the fixture)


def test_side_kwargs_and_scope_defaults():
    assert R.side_kwargs() == {"keep": R.KEEP_RERANK, "detail": True, "fill_below": R.FILL_BELOW_RERANK} == {"keep": 150, "detail": True, "fill_below": 150}
    for v in ("merge_rerank", "merge_rerank_combined3"):  # the variants of before: no scope keys, the same side and scope
        rc = PARAMS["variants"][v]["rerank"]
        assert "keep" not in rc and R.side_kwargs(rc) == R.side_kwargs() and R.scope_of(rc) == (100, 150)
    assert R.side_kwargs({"top": 300, "keep": 350}) == {"keep": 350, "detail": True, "fill_below": 350}
    assert R.scope_of({"top": 300, "keep": 350}) == (300, 350) and SC.keep_for(300) == 350 and SC.keep_for(100) == R.KEEP_RERANK
    with pytest.raises(ValueError):
        R.scope_of({"top": 300, "keep": 200})


def test_lists_unchanged_without_scope_keys_and_prefix_consistent_with_them(side):  # noqa: F811
    s, q, _, _ = side
    ctx = {"m": R.molecule_context(q, [spec("[M+H]+", MASSES["KEY_A"])])}
    hits = {"m": {"KEY_C": M.Hit(0.75, 0.8, 1, 1)}}
    params = json.loads(json.dumps(PARAMS))
    before = R.Reranker(params, counts_with_taxa(), model=stump("ranker_score", 0.55)).lists(s, ctx, hits)
    params["variants"]["merge_rerank"]["rerank"].update({"top": 100, "keep": 150})  # the defaults written out: the same lists
    assert R.Reranker(params, counts_with_taxa(), model=stump("ranker_score", 0.55)).lists(s, ctx, hits) == before
    params["variants"]["merge_rerank"]["rerank"].update({"top": 3, "keep": 150})  # a narrower scope: S4's first 3 re-ranked
    out = R.Reranker(params, counts_with_taxa(), model=stump("ranker_score", 0.55)).lists(s, ctx, hits)["m"]
    assert set(out) <= set(R.top_keys(s, "m", hits["m"], top=3))
    assert R.top_keys(s, "m", hits["m"], top=3) == R.top_keys(s, "m", hits["m"])[:3]  # S4's order read further is the same order
    params["variants"]["merge_rerank"]["rerank"].update({"top": 300, "keep": 350})
    with pytest.raises(ValueError):  # a side built for KEEP_RERANK cannot serve a variant that keeps 350
        R.Reranker(params, counts_with_taxa(), model=stump("ranker_score", 0.55)).lists(s, ctx, hits)


class Probe(S.Scorer):
    name, columns = "probe", ("probe_x",)

    def __init__(self):
        self.seen = []

    def score(self, molecules, ctx):
        self.seen.append(dict(ctx.extra))
        return {m.molecule_id: np.zeros((len(m.keys), 1)) for m in molecules}


def test_scorer_extra_reaches_the_scorers(side, monkeypatch):  # noqa: F811
    s, q, _, _ = side
    probe = Probe()
    monkeypatch.setattr(R, "extra_scorers", lambda rcfg: [probe])
    params = json.loads(json.dumps(PARAMS))
    rc = params["variants"]["merge_rerank"]["rerank"]
    rc["extra"] = ["probe"]
    feats = R.FEATURES + ("probe_x",)
    model = R.TreeModel({**stump("ranker_score", 0.55).doc, "features": list(feats)})
    ctx = {"m": R.molecule_context(q, [spec("[M+H]+", MASSES["KEY_A"])])}
    sc = S.Context("serve", smiles_of=s.smiles_of, extra={"caller": 1})
    R.Reranker(params, counts_with_taxa(), model=model).lists(s, ctx, {"m": None}, rows_of={"m": pd.DataFrame()}, scorer_context=sc)
    assert probe.seen[-1] == {"caller": 1}  # without scorer_extra the caller's context as it is
    rc["scorer_extra"] = {GS.TOP_POSITIONS_KEY: 200}
    R.Reranker(params, counts_with_taxa(), model=model).lists(s, ctx, {"m": None}, rows_of={"m": pd.DataFrame()}, scorer_context=sc)
    assert probe.seen[-1] == {"caller": 1, GS.TOP_POSITIONS_KEY: 200} and sc.extra == {"caller": 1}  # the caller's context untouched


def test_glacier_scope_and_cache_directory(monkeypatch, tmp_path):
    g = GS.GlacierScorer()
    many = S.MoleculeInput("m", None, [f"K{i}" for i in range(120)], ["CCO"] * 39 + ["CCC"] + ["COC"] * 5 + ["CCCC"] * 75)
    assert g.chosen(many) == g.chosen(many, GS.TOP_POSITIONS) == list(range(39))  # the default: the first 40
    assert g.chosen(many, 100) == list(range(39)) + list(range(40, 100))  # C3 still alone; C2O1 and C4 groups among the first 100
    assert GS.top_positions(S.Context("serve")) == 40 and GS.top_positions(S.Context("serve", extra={GS.TOP_POSITIONS_KEY: 200})) == 200
    monkeypatch.delenv(GS.SIM_CACHE_ENV, raising=False)
    assert GS.sim_cache_dir() == GS.SIM_CACHE
    monkeypatch.setenv(GS.SIM_CACHE_ENV, str(tmp_path / "sims"))
    assert GS.sim_cache_dir() == tmp_path / "sims"
    monkeypatch.delenv(GS.MAX_THREADS_ENV, raising=False)
    assert GS.max_threads() == 4
    monkeypatch.setenv(GS.MAX_THREADS_ENV, "12")
    assert GS.max_threads() == 12


def test_table_names():
    assert RC.table_name(1) == "t1" and RC.table_name(1, top=100) == "t1" and RC.table_name(1, top=None) == "t1"
    assert RC.table_name(1, top=300) == "t1_top300" and RC.table_name(1, True, top=300) == "t1_retier_top300"
    assert RC.table_name(2, True, "resample", 300) == "t2_retier_resample_top300" and RC.table_name(1, top=0) == "t1_topall"
    assert RC.score_path("frag2", 2, fold=3, top=300).name == "scores_t2_top300_fold3.parquet"
    assert RC.score_path("frag2", 2, fold=3).name == "scores_t2_fold3.parquet"
    from benchmark.rerank_features import table_path
    assert table_path(1).name == "rerank_t1.parquet" and table_path(1, True, None, 300).name == "rerank_t1_retier_top300.parquet"


def test_link_parts_are_hard_links(tmp_path):
    src, dst = tmp_path / "shared", tmp_path / "mine"
    src.mkdir()
    for i in range(3):
        (src / f"part-{i:05d}.parquet").write_bytes(b"x" * (i + 1))
    rec = SC.link_parts(src, dst)
    assert rec["linked_now"] == 3 and all(os.stat(src / p.name).st_ino == os.stat(p).st_ino for p in dst.glob("part-*.parquet"))
    (src / "part-00003.parquet").write_bytes(b"new")
    assert SC.link_parts(src, dst)["linked_now"] == 1
    (dst / "part-00003.parquet").unlink()
    (dst / "part-00003.parquet").write_bytes(b"other")
    with pytest.raises(SystemExit):
        SC.link_parts(src, dst)


def test_layered_metric_keys_never_write_the_shared_caches(monkeypatch, tmp_path):
    import benchmark.scorer as BS
    shared = tmp_path / "key_cache.parquet"
    pd.DataFrame({"smiles": ["CCO"], "key": ["SHAREDKEY00000"], "composition": ["C2O1"]}).to_parquet(shared, index=False)
    alias = tmp_path / "alias"
    alias.mkdir()
    pd.DataFrame({"smiles": ["CCC"], "key": ["ALIASKEY000000"], "composition": ["C3"]}).to_parquet(alias / "part-00000.parquet", index=False)
    monkeypatch.setattr(BS, "KEY_CACHE", shared)
    monkeypatch.setattr(SC, "ALIAS_KEY_PARTS", alias)
    monkeypatch.setattr(SC, "KEY_PARTS", tmp_path / "own")
    before = {p: p.read_bytes() for p in (shared, alias / "part-00000.parquet")}
    kc = SC.keys_and_compositions(["CCO", "CCC", "COC", "CCO"], 1, log=lambda *_: None)
    assert kc["CCO"] == ("SHAREDKEY00000", "C2O1") and kc["CCC"] == ("ALIASKEY000000", "C3")  # read from the caches as they are
    assert kc["COC"] == BS.key_and_composition("COC")  # computed
    assert {p: p.read_bytes() for p in before} == before and len(list((tmp_path / "own").glob("part-*.parquet"))) == 1
    assert SC.keys_and_compositions(["COC"], 1, log=lambda *_: None)["COC"] == kc["COC"] and SC.keys_and_compositions.last_counts["computed"] == 0


def test_scope_fingerprints_keep_new_ones_in_their_own_file(monkeypatch, tmp_path):
    from ranker.structures import FingerprintSet
    shared = tmp_path / "pool_B_t1.parquet"
    FingerprintSet.compute(["K1"], ["CCO"], 1).write(shared)
    raw = shared.read_bytes()
    monkeypatch.setattr(SC, "FINGERPRINTS", tmp_path / "own")
    fp = SC.ScopeFingerprints(object())
    smiles = {0: "CCO", 1: "CCCN"}
    got = fp.fingerprints(["K1", "K2"], lambda pos: [smiles[i] for i in pos], shared, 1, log=lambda *_: None)
    assert "K1" in got.index and "K2" in got.index and fp.computed == 1 and shared.read_bytes() == raw
    own = FingerprintSet.read(tmp_path / "own" / shared.name)
    assert list(own.index) == ["K2"]
    again = SC.ScopeFingerprints(object()).fingerprints(["K1", "K2"], lambda pos: [smiles[i] for i in pos], shared, 1, log=lambda *_: None)
    assert set(again.index) == {"K1", "K2"}


def test_plain_table_at_another_path_reads_like_tier(monkeypatch, tmp_path):
    import benchmark.merge_rerank as MR
    rows = []
    for mid in ("a", "b"):
        for cond in MR.CONDITIONS:
            for pos in (1, 2, 3):
                rows.append({"condition": cond, "molecule_id": mid, "candidate_key": f"{mid}{pos}", "position": pos, "is_answer": pos == 2,
                             "library_visible": False, **{f: float(pos) for f in R.FEATURES}})
    df = pd.DataFrame(rows)
    (tmp_path / "merge").mkdir()
    df.to_parquet(tmp_path / "merge" / "rerank_t2.parquet", index=False)
    df.to_parquet(tmp_path / "merge" / "rerank_t2_top300.parquet", index=False)
    (tmp_path / "bench").mkdir()
    pd.DataFrame({"molecule_id": ["a", "b", "c"], "slice": ["gnps"] * 3}).to_parquet(tmp_path / "bench" / "tier2_answers.parquet", index=False)
    monkeypatch.setattr(MR, "MERGE_BUILD", tmp_path / "merge")
    monkeypatch.setattr(MR, "BENCH_BUILD", tmp_path / "bench")
    monkeypatch.setattr(MR, "candidate_metric_keys", lambda keys: None)
    t, u = MR.Tier(2), MR.Tier.__new__(MR.Tier)
    SC.init_plain_tier(u, 2, tmp_path / "merge" / "rerank_t2_top300.parquet")
    for a in ("ids", "mol", "cond", "cond_code", "group", "position", "y", "X", "visible", "keys"):
        np.testing.assert_array_equal(getattr(t, a), getattr(u, a))
    assert list(u.ids) == ["a", "b", "c"] and t.n == u.n and t.slice == u.slice  # c has no rows and reads 0, as Tier reads it


REAL = os.environ.get("SCOPE_REAL_DATA") == "1"
HAVE = (RC.ROOT / "build" / "benchmark" / "submissions" / "merge_rerank_combined3@poolAB_t1_class2.csv").exists() and SC.FRAGMENTS.is_dir()


@pytest.mark.skipif(not (REAL and HAVE), reason="opt-in (SCOPE_REAL_DATA=1; loads the library, the ranker and the scorers, about 25 GB): "
                                                "needs main's end-to-end combined3 submissions and rankers/scope.py seed")
def test_combined3_served_lists_unchanged_on_a_sample():
    """merge_rerank_combined3's served lists on a seeded sample of dev molecules, by this branch's serving code, equal
    the lists of main's end-to-end run (rankers/scope.py check-unchanged; its record results/rankers/scope/unchanged_combined3.json)."""
    doc = SC.check_unchanged("merge_rerank_combined3", n=8, conditions=("class2",), log=lambda *_: None)
    assert doc["pass"], doc["conditions"]


SI_CATION = "CC1=CC(=C(C(=C1)C)[Si+]2C3=C(C4CCC3CC4)C5=C(C6CCC5CC6)C7=C2C8CCC7CC8)C"  # RDKit parses it; InChI raises (cannot kekulize)


def test_metric_key_of_a_structure_inchi_cannot_take():
    """A pool SMILES RDKit parses but whose InChI raises (S4's whole lists hold one, results/rankers/scope/README.md): no
    metric key and no crash; the served list leaves it out (and every key without a metric key: an unparseable SMILES,
    none at all), with or without the dedup, and fills its slot from the next candidates; the scope's keying gives no
    metric key, its composition."""
    M.METRIC_KEYS.pop(SI_CATION, None)
    assert M.metric_key(SI_CATION) is None
    smiles = {"K1": SI_CATION, "K2": "CCO", "K3": "not a smiles", "K5": "OCC", "K6": "CCN"}.get  # K4 has no SMILES; K5 is K2
    keys = ["K1", "K2", "K3", "K4", "K5", "K6"]
    assert M.dedup_by_metric_key(keys, smiles, limit=2) == ["K2", "K6"]
    assert M.dedup_by_metric_key(keys, smiles, limit=25, dedup=False) == ["K2", "K5", "K6"]
    assert SC.safe_key_and_composition(SI_CATION) == (None, "C33Si1") and SC.safe_key_and_composition("CCO")[1] == "C2O1"


def test_served_lists_leave_out_a_candidate_without_a_metric_key(side, monkeypatch):  # noqa: F811
    """predict.rerank.Reranker.lists: a candidate whose SMILES has no metric key is never served, with or without
    `rerank.dedup`, and the next candidate takes its slot before the cut."""
    s, q, _, _ = side
    ctx = {"m": R.molecule_context(q, [spec("[M+H]+", MASSES["KEY_A"])])}
    hits = {"m": {"KEY_C": M.Hit(0.75, 0.8, 1, 1)}}
    params = json.loads(json.dumps(PARAMS))
    rr = R.Reranker(params, counts_with_taxa(), model=stump("ranker_score", 0.55))
    full = rr.lists(s, ctx, hits)["m"]
    assert full[:2] == ["KEY_B", "KEY_F"] and "KEY_E" not in full  # E is B's structure written another way (test_reranker_lists)
    assert len(full) >= 4 and rr.lists(s, ctx, hits, limit=2)["m"] == full[:2]
    gone = "KEY_F"  # a candidate with no other row of its metric key
    monkeypatch.setitem(M.METRIC_KEYS, s.smiles_of(gone), None)  # as metric_key gives for SI_CATION
    rest = [k for k in full if k != gone]
    assert rr.lists(s, ctx, hits)["m"] == rest and rr.lists(s, ctx, hits, limit=2)["m"] == rest[:2] == ["KEY_B", full[2]]
    params["variants"]["merge_rerank"]["rerank"]["dedup"] = False
    assert gone not in R.Reranker(params, counts_with_taxa(), model=stump("ranker_score", 0.55)).lists(s, ctx, hits)["m"]


def test_table_mirror_leaves_out_a_row_without_a_metric_key():
    """benchmark.merge_rerank.order_key puts a row without a metric key behind every other row, so the first accepted
    rank equals the served list's: here the answer, 26th by the model's score behind an unkeyed first row, is served 25th."""
    from types import SimpleNamespace
    import benchmark.merge_rerank as MR
    keys = [f"K{i}" for i in range(26)]
    smiles = {"K0": SI_CATION} | {f"K{i}": "C" * i + "O" for i in range(1, 26)}  # 25 distinct alcohols; K25 the answer
    raw = np.linspace(2.0, 1.0, 26)  # the model's order is S4's
    served = M.dedup_by_metric_key(R.rerank_order(keys, raw, None, 0.7, "A"), smiles.get, limit=25)
    assert served == keys[1:] and served.index("K25") == 24
    t = SimpleNamespace(n=26, position=np.arange(1, 27), y=np.arange(26) == 25, ids=np.array(["m"]),
                        cond_code=np.full(26, MR.CONDITIONS.index("class2")), metric_key=np.array([M.metric_key(smiles[k]) for k in keys], object))
    t.group = t.cond_code * 1
    assert t.metric_key[0] is None
    assert MR.rr_by_condition(t, MR.order_key(t, raw, "A"))["class2"][0] == 1 / 25
    t.metric_key = None  # without the keys the tables read the list as it was: the answer 26th, a miss
    assert MR.rr_by_condition(t, MR.order_key(t, raw, "A"))["class2"][0] == 0.0


def test_presimulated_parts_have_glacier_s_own_format(tmp_path):
    import pyarrow.parquet as pq
    sims = {("CCO", "[M+H]+", 35.0): (np.array([10.0, 20.0]), np.array([0.5, 1.0])), ("CCC", "[M+Na]+", 35.0): None}
    g = GS.GlacierScorer()
    g.cache_dir = tmp_path / "theirs"
    g.sims, g.new = dict(sims), list(sims)
    g.flush()
    SC.write_sim_part(list(sims), sims, tmp_path / "ours")
    a, b = pq.read_table(tmp_path / "theirs" / "part-00000.parquet"), pq.read_table(tmp_path / "ours" / "part-00000.parquet")
    assert a.schema == b.schema and a.to_pylist() == b.to_pylist()
    assert SC.cached_pairs(tmp_path / "ours") == set(sims)


def test_compare_reads_a_label_from_another_file(tmp_path, monkeypatch):
    """rankers/scope.py compare --model LABEL=PATH (an export of main's, e.g. C2): the label's model comes from PATH, with
    the features' check and its md5 in the record; other labels stay predict/rerank_model_<label>.json."""
    import hashlib
    import shutil
    from rankers.regroup import model_of
    src = RC.ROOT / "predict" / "rerank_model_combined3.json"
    f = tmp_path / "rerank_model_other.json"
    shutil.copy(src, f)
    monkeypatch.setitem(SC.MODEL_FILES, "other", f)
    assert SC.model_file("other") == f and SC.model_file("combined3") == src
    m, scorers = SC.model_of("other")
    m0, scorers0 = model_of("combined3")
    assert scorers == scorers0 == ["frag2", "glacier", "analogue"] and list(m.features) == list(m0.features)
    assert SC.model_record("other") == {"model": str(f), "md5": hashlib.md5(f.read_bytes()).hexdigest()}
