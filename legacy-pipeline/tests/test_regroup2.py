"""Branch rankers-regroup2 (results/rankers/regroup2/README.md): tier 1's re-tier map with the resample override's
keys, the layered metric keys, the second regrouped table in rankers/realistic.py, rankers/stack.py and
rankers/regroup.py compare (the mean board term), the rule of Part A, stack.py's --max-rounds, and tier 1's resample
table against the kept one."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import benchmark.merge_rerank as MR
import rankers.realistic as RL
from rankers import regroup
from tests.test_rankers_realistic import synthetic


# ------------------------------------------------------------------------------------------- tier 1's re-tier map

def test_t1_retier_map_moves_the_tier_a_rows_and_excludes_every_accepted_donor(tmp_path):
    rows = [("m1", "K1", "A", True), ("m1", "K1T", "B", True), ("m1", "D1", "A", False), ("m2", "K2", "A", True), ("m3", "K3T", "B", True),
            ("m4", "D4", "B", False)]
    df = pd.DataFrame(rows, columns=["molecule_id", "candidate_key", "pool_tier", "retier_b"])
    path = tmp_path / "windows_t1_AB.parquet"
    pq.write_table(pa.table({"molecule_id": pa.array(df["molecule_id"]).dictionary_encode(), "candidate_key": pa.array(df["candidate_key"]),
                             "pool_tier": pa.array(df["pool_tier"]).dictionary_encode(), "retier_b": pa.array(df["retier_b"])}), path)
    moved, accepted, rec = regroup.t1_retier_map(path, ["m1", "m3", "m4"])
    assert moved == {"m1": {"K1"}} and accepted == {"m1": {"K1", "K1T"}, "m3": {"K3T"}}  # m2 not asked, m4 has no retier_b row
    assert rec["molecules_without_a_tier_A_row"] == ["m3"] and rec["retier_b_rows_by_pool_tier"] == {"A": 1, "B": 2}


def test_layered_metric_keys(tmp_path, monkeypatch):
    shared, own = tmp_path / "shared.parquet", tmp_path / "own.parquet"
    pd.DataFrame({"candidate_key": ["K1", "K2"], "smiles": ["C", "CC"], "metric_key": ["M1", "M2"]}).to_parquet(shared, index=False)
    monkeypatch.setattr(MR, "METRIC_KEYS", shared)
    monkeypatch.setattr(regroup, "REGROUP2_METRIC_KEYS", own)
    regroup._LAYERED_METRIC_KEYS.clear()
    assert regroup.metric_keys(["K1", "K3"]) is None  # K3 in neither file
    pd.DataFrame({"candidate_key": ["K3", "K1"], "smiles": ["CCC", "C"], "metric_key": ["M3", "OTHER"]}).to_parquet(own, index=False)
    regroup._LAYERED_METRIC_KEYS.clear()
    assert list(regroup.metric_keys(["K1", "K3", "K2"])) == ["M1", "M3", "M2"]  # the shared file wins
    regroup._LAYERED_METRIC_KEYS.clear()


# ------------------------------------------------------------------------------------- the second regrouped table

def test_realistic_reads_both_regrouped_tables_and_the_board_takes_their_mean():
    ids, masks, rr, ids_r, rrr, keep, keep_r = synthetic()
    rrs = {"new": np.array([1.0, 0.5, 0.5, 1.0]), "old": np.array([0, 0, 0.5, 0.0])}  # resampled: m4 +1, m5 +0.5, m6 0 (m7 not kept)
    r = RL.realistic(rr, ids, masks, keep, rrr, ids_r, keep_r, pairs=[("new", "old")], rr_resampled=rrs, ids_resampled=ids_r, keep_resampled=keep_r)
    assert r["n"][RL.REGROUPED] == r["n"][RL.REGROUPED_RESAMPLED] == 3
    p = r["paired"]["new - old"]
    assert p[RL.REGROUPED]["difference"] == pytest.approx(0.5 / 3, abs=1e-4) and p[RL.REGROUPED_RESAMPLED]["difference"] == pytest.approx(0.5, abs=1e-4)
    old = RL.realistic(rr, ids, masks, keep, rrr, ids_r, keep_r, pairs=[("new", "old")])
    assert r["expected_board"] == old["expected_board"]  # the old key keeps its meaning (the kept table's term), interval included
    for k in ("0", "0.1", "0.2", "0.3"):
        base = RL.P1 * (1 / 6) + RL.P2A * (0.5 / 4)
        assert r["expected_board_resampled"]["new - old"][k]["delta"] == pytest.approx(base + float(k) * 0.5, abs=1e-4)
        m = r["expected_board_mean"]["new - old"][k]
        assert m["delta"] == pytest.approx(base + float(k) * (0.5 / 3 + 0.5) / 2, abs=1e-4) and m["ci95"][0] <= m["delta"] <= m["ci95"][1]
    md = "\n".join(RL.markdown(r))
    assert "counts resampled" in md and "counts kept" in md and "(mean of the two)" in md
    assert "counts resampled" not in "\n".join(RL.markdown(old))  # a record without the second table renders as before


def test_stack_readings_with_the_resampled_table(monkeypatch):
    import rankers.stack as ST
    ids = np.array(["d1", "d2", "d3", "d4"])
    rows = [(c, i, pos) for c in range(len(MR.CONDITIONS)) for i in range(len(ids)) for pos in (1, 2, 3)]
    cond_code = np.array([r[0] for r in rows]); mol = np.array([r[1] for r in rows]); position = np.array([r[2] for r in rows])
    y = position == 2
    X = np.zeros((len(rows), len(ST.FEATURES)))
    t1 = SimpleNamespace(ids=ids, mol=mol, cond_code=cond_code, group=cond_code * len(ids) + mol, position=position, y=y, n=len(rows), X=X)
    rrows = np.flatnonzero((cond_code == MR.CONDITIONS.index("class2")) & np.isin(ids[mol], ["d3", "d4"]))
    rid = np.array(["d3", "d4"])
    rmol = np.array([list(rid).index(m) for m in ids[mol[rrows]]])
    t1r = SimpleNamespace(ids=rid, mol=rmol, cond_code=cond_code[rrows], group=cond_code[rrows] * len(rid) + rmol, position=position[rrows],
                          y=y[rrows], n=len(rrows), X=X[rrows])
    t1rr = SimpleNamespace(**vars(t1r))
    t1rr.y = position[rrows] == 3  # the answer one place lower in the resampled table
    up, low = np.where(y, 1.0, 0.0), -position.astype(float)
    scores = {"stacked": (up, up[rrows], np.where(t1rr.y, 1.0, 0.0)), "base": (low, low[rrows], low[rrows]), "S5 shipped": (low, low[rrows], low[rrows])}
    masks = {"would-be A": np.array([1, 1, 0, 0], bool), "would-be B": np.array([0, 0, 1, 1], bool), "would-be 3": np.zeros(4, bool), "refs >= 1": np.ones(4, bool)}
    monkeypatch.setattr(RL, "group_masks", lambda _ids: masks)
    out = ST.readings(t1, t1r, scores, {"would-be A": masks["would-be A"]}, t1rr=t1rr)
    assert out["regrouped_resampled_would_be_B_class2"]["n"] == 2 and out["regrouped_resampled_would_be_B_class2"]["stacked"] == 1.0
    assert out["regrouped_resampled_would_be_B_class2"]["base"] == pytest.approx(1 / 3, abs=1e-4)
    r = out["realistic"]
    assert r["paired"]["stacked - base"][RL.REGROUPED_RESAMPLED]["difference"] == pytest.approx(2 / 3, abs=1e-4)
    assert r["paired"]["stacked - base"][RL.REGROUPED]["difference"] == pytest.approx(0.5, abs=1e-4)
    assert out["molecules_read"]["regrouped_resampled"] == 2 and "expected_board_mean" in r
    no = ST.readings(t1, t1r, {k: v[:2] for k, v in scores.items()}, {})  # two-tuples, no resampled table: as before
    assert "regrouped_resampled_would_be_B_class2" not in no and RL.REGROUPED_RESAMPLED not in no["realistic"]["n"]
    doc = {"scorers": ["x"], "label": "x", "keep_ids": None, "limit": None, "git_commit": "c", "molecules": {}, "seconds": 1,
           "tier2_out_of_fold": {"base": {"mixes": {"20/40/40": {"mrr": 0.1}}}, "stacked - base": {"20/40/40": {}}}, **out}
    assert "Regrouped would-be-B, counts resampled" in ST.markdown(doc)


def test_joint_board_mean_of_two_tables():
    ids = np.array([f"m{i}" for i in range(6)])
    z = {"class1": np.zeros(6), "class2": np.zeros(6)}
    rids = ids[3:]
    kept = regroup.joint_board(z, z, np.ones(3), np.zeros(3), ids, rids, np.ones(6, bool), np.ones(6, bool), 0.2)
    two = regroup.joint_board(z, z, np.ones(3), np.zeros(3), ids, rids, np.ones(6, bool), np.ones(6, bool), 0.2, more=[(rids, np.full(3, 0.5), np.zeros(3))])
    assert kept["delta"] == pytest.approx(0.2) and two["delta"] == pytest.approx(0.2 * 0.75)


def compare_doc(reg=(0.06, 0.01), res=(0.07, 0.02), wa=-0.015, c1=-0.005, t2=-0.005):
    name = "c - c0"
    d = lambda x, lo=None: {"difference": x, "ci95": [x - 0.03 if lo is None else lo, x + 0.03]}  # noqa: E731
    return {"a": "c", "b": "c0", "regrouped_would_be_B_class2": {name: d(reg[0], reg[1])}, "regrouped_resampled_would_be_B_class2": {name: d(res[0], res[1])},
            "paired": {"would-be A": {name: {"class2": d(wa)}}, "refs != 0": {name: {"class1": d(c1)}}},
            "tier2_out_of_fold": {"plain": {name: {"20/40/40": d(t2)}}}, "board_mean": [{"p2B": 0.2, "delta": 0.02, "ci95": [0.01, 0.03]}]}


def test_rule2():
    assert regroup.rule2(compare_doc())["all"]
    for kw in ({"reg": (0.06, -0.001)}, {"res": (0.04, 0.01)}, {"wa": -0.021}, {"c1": -0.011}, {"t2": -0.0101}):
        r = regroup.rule2(compare_doc(**kw))
        assert not r["all"], kw
    no_res = compare_doc()
    del no_res["regrouped_resampled_would_be_B_class2"]
    assert not regroup.rule2(no_res)["all"]  # both tables are required
    assert "All hold: yes" in regroup.rule2_markdown(regroup.rule2(compare_doc()))


def test_max_rounds_is_read_at_call_time(monkeypatch):
    rng = np.random.default_rng(0)
    n = 200
    X = rng.normal(size=(n, 3))
    y = (X[:, 0] + 0.3 * rng.normal(size=n) > 0).astype(int)
    mol = np.repeat(np.arange(20), 10)
    monkeypatch.setattr(MR, "MAX_ITER", 7)
    monkeypatch.setitem(MR.XGB_FIXED, "nthread", 1)
    _, n_best, _ = MR.fit(X, y, np.ones(n), mol, mol, {"max_depth": 2, "min_child_weight": 1}, "rank:ndcg", ["a", "b", "c"])
    assert 1 <= n_best <= 7


# ------------------------------------------------------------------------------------------- the built tables

def test_t1_resample_table_against_the_kept_one():
    path = MR.MERGE_BUILD / "rerank_t1_retier_resample.parquet"
    rec_path = regroup.REGROUP2_RESULTS / "tables.json"
    if not path.exists() or not (MR.MERGE_BUILD / "rerank_t1_retier.parquet").exists() or not rec_path.exists():
        pytest.skip("tier 1's resample table is not built")
    rec = json.loads(rec_path.read_text())["t1_retier_resample"]["against_the_kept_table"]
    assert rec["pass"] and rec["molecules"]["resample"] == rec["molecules"]["kept"] == rec["molecules"]["common"]
    allowed = set(regroup.COUNT_FEATURES) | set(regroup.POSITION_FEATURES) | {"position"}
    assert all(c in allowed for c, v in rec["shared_rows_by_column"].items() if v["rows_differing_beyond_float_noise"])
    assert all(v["unmoved_rows_differing_beyond_float_noise"] == 0 for c, v in rec["shared_rows_by_column"].items() if c in regroup.COUNT_FEATURES)


# ------------------------------------------------------------------------------------------- the class-1 guard

def test_rerank_order_threshold_and_its_table_mirror():
    from predict import merge as M
    from predict import rerank as R
    keys = ["H", "W1", "W2", "W3"]
    raw = np.array([0.1, 0.5, 0.5, 0.9])
    hits = {"H": M.Hit(0.85, 0.9, 1, 1)}  # mean 0.85
    for t, first in ((0.7, "H"), (0.85, "H"), (0.9, "W3"), (1.0, "W3")):
        assert R.rerank_order(keys, raw, hits, t, "B")[0] == first
    # the table's mirror: the same lists as rows, one group
    X = np.zeros((4, len(R.FEATURES)))
    X[:, R.FEATURES.index("lib_rank")] = [1, np.nan, np.nan, np.nan]
    X[:, R.FEATURES.index("lib_mean_cosine")] = [0.85, 0, 0, 0]
    X[:, R.FEATURES.index("lib_above_cutoff")] = [1, 0, 0, 0]
    t = SimpleNamespace(position=np.arange(1, 5), group=np.zeros(4, np.int64), X=X, metric_key=None)
    for th, first in ((None, 0), (0.7, 0), (0.85, 0), (0.9, 3), (1.0, 3)):
        key = MR.order_key(t, raw, "B", threshold=th)
        assert int(np.argmax(key)) == first, th
    assert np.array_equal(MR.order_key(t, raw, "A"), MR.order_key(t, raw, "A", threshold=0.9))  # A ignores it
    lead = regroup.forced_leads(t, 0.8)
    assert lead.tolist() == [True, False, False, False] and regroup.lists_changed(t, raw, 0.8) == 1


def test_reranker_reads_the_leader_threshold(monkeypatch):
    from predict import merge as M
    from predict import rerank as R
    from tests.test_rerank import PARAMS, counts_with_taxa, stump
    params = json.loads(json.dumps(PARAMS))
    params["variants"]["merge_rerank"]["rerank"]["variant"] = "B"
    assert R.Reranker(params, counts_with_taxa(), model=stump("ranker_score", 0.55)).leader_threshold == float(params["cutoff"])
    params["variants"]["merge_rerank"]["rerank"]["leader_threshold"] = 0.9
    assert R.Reranker(params, counts_with_taxa(), model=stump("ranker_score", 0.55)).leader_threshold == 0.9


def test_guard_choice_rule():
    """guard_pick's tie-breaks: the highest 20/40/40 at four decimals, then class 1, then the higher t."""
    r = lambda mix, c1: {"mixes": {"20/40/40": {"mrr": mix}}, "conditions": {"class1": {"mrr": c1}}}  # noqa: E731
    assert regroup.guard_pick({"0.7": r(0.46, 0.8), "0.9": r(0.45, 0.9)}) == "0.7"
    assert regroup.guard_pick({"0.7": r(0.45, 0.8), "0.9": r(0.45, 0.81), "1": r(0.45, 0.81)}) == "1"
    assert regroup.guard_pick({"0.7": r(0.45001, 0.82), "0.9": r(0.45, 0.81)}) == "0.7"  # equal mixes at four decimals: class 1 decides


def test_register_as_keeps_the_old_export(tmp_path, monkeypatch):
    from tests.test_rerank import stump
    (tmp_path / "predict").mkdir()
    doc = stump("ranker_score", 0.5).doc
    for lab in ("new_run", "target"):
        (tmp_path / "predict" / f"rerank_model_{lab}.json").write_text(json.dumps({**doc, "meta": {"scorers": [], "label": lab}}))
        (tmp_path / "predict" / f"rerank_model_{lab}.xgb.json").write_text(lab)
    params = {"variants": {"merge_rerank": {"tiers": "AB", "rerank": {"model": "rerank_model.json", "top": 100, "variant": "A"}},
                           "merge_rerank_src": {"kaggle": {"datasets": [{"slug": "s", "local": "l"}], "gpu": False, "pip": []}}}}
    (tmp_path / "predict" / "merge_params.json").write_text(json.dumps(params))
    monkeypatch.setattr(regroup, "ROOT", tmp_path)
    monkeypatch.setattr(regroup, "PARAMS", tmp_path / "predict" / "merge_params.json")
    rec = regroup.register_as("new_run", "target", "merge_rerank_src")
    p = tmp_path / "predict"
    assert json.loads((p / "rerank_model_target_v1.json").read_text())["meta"]["label"] == "target" and (p / "rerank_model_target_v1.xgb.json").read_text() == "target"
    assert json.loads((p / "rerank_model_target.json").read_text())["meta"]["label"] == "new_run" and (p / "rerank_model_target.xgb.json").read_text() == "new_run"
    v = json.loads((p / "merge_params.json").read_text())["variants"]["merge_rerank_target"]
    assert v["rerank"] == {"model": "rerank_model_target.json", "top": 100, "variant": "A", "extra": []} and v["kaggle"] == params["variants"]["merge_rerank_src"]["kaggle"]
    assert rec["method"] == "merge_rerank_target" and len(rec["moved"]) == 2
    with pytest.raises(SystemExit):  # a second registration would overwrite the _v1 copy
        regroup.register_as("new_run", "target", "merge_rerank_src")


def test_keep_ids_check():
    if not regroup.DEV_GLACIER_CLEAN.exists() or not regroup.GLACIER_CLEAN.exists():
        pytest.skip("no keep-id lists")
    rec = regroup.check_keep_ids()
    assert rec["slice_md5"] == regroup.SLICE_MD5 and rec["list_equals_clean_without_the_slice"] and rec["slice_molecules_in_the_list"] == 0


def test_plain_validation_fit(monkeypatch):
    """fit_plain_validation is benchmark.merge_rerank.fit when every row is plain; with copies, the curve's metric reads
    only the plain rows of the validation molecules, and the refit still uses every row."""
    rng = np.random.default_rng(1)
    n_mol, per = 40, 6
    mol = np.repeat(np.arange(n_mol), per)
    X = rng.normal(size=(len(mol), 3))
    y = (X[:, 0] + 0.5 * rng.normal(size=len(mol)) > 0.8).astype(int)
    monkeypatch.setattr(MR, "MAX_ITER", 30)
    monkeypatch.setitem(MR.XGB_FIXED, "nthread", 1)
    s = {"max_depth": 2, "min_child_weight": 1}
    a, na, ma = MR.fit(X, y, np.ones(len(y)), mol, mol, s, "rank:ndcg", ["a", "b", "c"])
    b, nb, mb = regroup.fit_plain_validation(X, y, np.ones(len(y)), mol, mol, s, "rank:ndcg", ["a", "b", "c"], np.ones(len(y), bool))
    assert na == nb and ma == mb and np.array_equal(a.raw(X), b.raw(X))
    # copies: a second query per molecule (its own qid) whose rows are not plain
    Xc, yc = np.vstack([X, X[:, ::-1]]), np.r_[y, y]
    molc, qid = np.r_[mol, mol], np.r_[mol, mol + n_mol]
    plain = np.r_[np.ones(len(y), bool), np.zeros(len(y), bool)]
    c, nc, _ = regroup.fit_plain_validation(Xc, yc, np.ones(len(yc)), molc, qid, s, "rank:ndcg", ["a", "b", "c"], plain)
    full, nf, _ = MR.fit(Xc, yc, np.ones(len(yc)), molc, qid, s, "rank:ndcg", ["a", "b", "c"])
    assert 1 <= nc <= 30 and 1 <= nf <= 30 and c.model.num_boosted_rounds() == nc


def test_decide_the_users_rule(tmp_path, monkeypatch):
    """decide: the conditions against the control bound the candidates; the highest board delta at 0.2 against the
    shipped model wins, ties at 0.3, then the candidates' order."""
    monkeypatch.setattr(regroup, "REGROUP2_RESULTS", tmp_path)
    d = lambda x: {"difference": x, "ci95": [x - 0.01, x + 0.01]}  # noqa: E731

    def write(c, wa, c1, t2, b2, b3):
        n0, ns = f"{c} - c0", f"{c} - ship"
        (tmp_path / f"compare_{c}_vs_c0.json").write_text(json.dumps({
            "paired": {"would-be A": {n0: {"class2": d(wa)}}, "refs != 0": {n0: {"class1": d(c1)}}}, "tier2_out_of_fold": {"plain": {n0: {"20/40/40": d(t2)}}}}))
        board = [{"p2B": p, "delta": v, "ci95": [v - 0.01, v + 0.01]} for p, v in ((0.0, 0.0), (0.1, 0.0), (0.2, b2), (0.3, b3))]
        (tmp_path / f"compare_{c}_vs_ship.json").write_text(json.dumps({
            "paired": {"refs != 0": {ns: {"class1": d(0)}}, "would-be A": {ns: {"class2": d(0)}}, "would-be B": {ns: {"class2": d(0)}}},
            "regrouped_would_be_B_class2": {ns: d(0.1)}, "regrouped_resampled_would_be_B_class2": {ns: d(0.1)},
            "board_mean": board, "board": board, "board_resampled": board}))
    write("a", -0.029, 0.0, 0.0, 0.03, 0.04)   # eligible
    write("b", -0.031, 0.0, 0.0, 0.05, 0.06)   # the best board but fails would-be A
    write("c", 0.0, 0.0, -0.005, 0.03, 0.045)  # ties a at 0.2, wins at 0.3
    write("d", 0.0, 0.0, -0.011, 0.09, 0.09)   # fails tier 2
    r = regroup.decide(["a", "b", "c", "d"], "c0", "ship")
    assert [x["eligible"] for x in r["candidates"]] == [True, False, True, False] and r["winner"] == "c" and r["tied_with_the_winner"] == ["c"]
    write("e", 0.0, 0.0, 0.0, 0.03, 0.045)  # the same trees as c: a tie at both shares goes to the first listed
    assert regroup.decide(["a", "c", "e"], "c0", "ship")["winner"] == "c" and regroup.decide(["e", "c"], "c0", "ship")["winner"] == "e"
    assert "Winner: c" in regroup.decide_markdown(r)
