"""rankers/regroup.py and the regrouped options of rankers/common.py, rankers/stack.py and benchmark/rerank_features.py:
the retier-all map against the answer rows, the resample override (only the retiered keys of one molecule change, never
another molecule's window), the weight share, both copies of a molecule in one fold, the out-of-fold reading without
training on the regrouped lists equal to benchmark.merge_rerank.cross_validate's, --keep-ids on the copies, the table
names, the read-only caches, and the exported regrouped models loading in predict/rerank.py's Reranker."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import benchmark.merge_rerank as MR
from predict import merge as M
from predict import rerank as R
from rankers import common, regroup
from tests.test_merge_method import MASSES, POOL_ROWS, mol, spec, write_pool
from tests.test_rerank import PARAMS, DetailScorer, counts_with_taxa

C = {c: i for i, c in enumerate(R.FEATURES)}


# ------------------------------------------------------------------------------------------------------------ the map

def write_windows(path):
    """A windows_t2_AB.parquet in benchmark/merge_features_ab.py's columns: m1 has its own key (tier A) and a tautomer
    (tier B) accepted, m2 its key accepted by the key only, m3 nothing, m4 only a tier-B accepted row."""
    rows = [("m1", "K1", "A", True, True, True), ("m1", "K1T", "B", True, False, True), ("m1", "D1", "A", False, False, True),
            ("m2", "K2", "A", False, True, False), ("m2", "D2", "B", False, False, True), ("m3", "D3", "A", False, False, True),
            ("m4", "K4T", "B", True, False, True)]
    df = pd.DataFrame(rows, columns=["molecule_id", "candidate_key", "pool_tier", "is_answer", "is_answer_key", "in_5ppm"])
    t = pa.table({"molecule_id": pa.array(df["molecule_id"]).dictionary_encode(), "candidate_key": pa.array(df["candidate_key"]),
                  "pool_tier": pa.array(df["pool_tier"]).dictionary_encode(), "retier_b": pa.array([False] * len(df)),
                  "is_answer": pa.array(df["is_answer"]), "is_answer_key": pa.array(df["is_answer_key"]), "in_5ppm": pa.array(df["in_5ppm"])})
    pq.write_table(t, path)
    return df


def test_retier_all_map_is_the_answer_rows(tmp_path):
    df = write_windows(tmp_path / "w.parquet")
    rows = regroup.accepted_rows(tmp_path / "w.parquet")
    acc = df[df["is_answer"] | df["is_answer_key"]]
    assert sorted(zip(rows["molecule_id"], rows["candidate_key"])) == sorted(zip(acc["molecule_id"], acc["candidate_key"]))
    moved, accepted = regroup.retier_all_map(rows)
    assert moved == {"m1": {"K1"}, "m2": {"K2"}}  # the accepted tier-A rows per molecule; m4's only accepted row is tier B already
    assert accepted == {"m1": {"K1", "K1T"}, "m2": {"K2"}, "m4": {"K4T"}}
    assert regroup.retier_all_map(rows, ["m2"])[0] == {"m2": {"K2"}}


# -------------------------------------------------------------------------------------------- the resample override

def donor_counts() -> M.PoolCounts:
    """counts_with_taxa with KEY_E (tier B, inside KEY_A's 5 ppm) documented: 7 articles, 2 organisms."""
    keys = [r[0] for r in POOL_ROWS]
    base = {"KEY_A": (10, 0, 0), "KEY_C": (2, 0, 1), "KEY_D": (1000, 50, 0), "KEY_F": (5, 5, 0), "KEY_B": (0, 0, 3), "KEY_E": (7, 0, 2)}
    return M.PoolCounts(keys, [base.get(k, (0, 0, 0))[0] for k in keys], [base.get(k, (0, 0, 0))[1] for k in keys], [base.get(k, (0, 0, 0))[2] for k in keys])


def sides(tmp_path, counts):
    write_pool(tmp_path / "pool.parquet")
    scorer = DetailScorer()
    qs = [mol(scorer, [spec("[M+H]+", MASSES["KEY_A"])], mid) for mid in ("m1", "m2")]
    kw = dict(pool_counts=counts, keep=R.KEEP_RERANK, detail=True, fill_below=R.FILL_BELOW_RERANK, retier={"m1": {"KEY_A"}})
    keep = M.MergeRanker.for_variant(scorer, PARAMS, "merge_rerank", tmp_path / "pool.parquet", **kw)
    res = regroup.ResampleRanker.for_variant(scorer, PARAMS, "merge_rerank", tmp_path / "pool.parquet", **kw)
    keep.prepare(qs)
    res.prepare(qs)
    return keep, res, qs


def test_donor_is_seeded_per_molecule():
    c = ["B3", "B1", "B2", "B2"]
    assert regroup.donor("m1", c) == regroup.donor("m1", list(reversed(c))) and regroup.donor("m1", c) in {"B1", "B2", "B3"}
    assert regroup.donor("m1", []) is None
    assert len({regroup.donor(f"m{i}", c) for i in range(40)}) == 3  # different molecules draw differently


def test_resample_changes_only_the_retiered_keys_of_one_molecule(tmp_path):
    counts = donor_counts()
    keep, res, qs = sides(tmp_path, counts)
    assert res.donor == {"m1": "KEY_E"}  # the one tier-B candidate of m1's 5 ppm window
    lam = PARAMS["variants"]["merge_rerank"]["prior_weight"]
    for side in (keep, res):  # the retier itself is the same: A leaves tier A and joins tier B with its score times 0.6
        w = side.window["m1"]
        assert w.tiers[list(w.keys).index("KEY_A")] == "B"
        w2 = side.window["m2"]
        assert w2.tiers[list(w2.keys).index("KEY_A")] == "A"
    wk, wr = keep.window["m1"], res.window["m1"]
    ik, ir = list(wk.keys).index("KEY_A"), list(wr.keys).index("KEY_A")
    assert wr.detail["score"][ir] == pytest.approx(wk.detail["score"][ik])  # the ranker's score is untouched
    assert wk.scores[ik] - wr.scores[ir] == pytest.approx(lam * (counts.pop(["KEY_A"])[0] - counts.pop(["KEY_E"])[0]))  # only pop moves
    for k in wk.keys:  # every other key of m1 keeps its order score
        if k != "KEY_A":
            assert wr.scores[list(wr.keys).index(k)] == pytest.approx(wk.scores[list(wk.keys).index(k)])
    # m2's window (the same pool rows, KEY_A tier A) is exactly the plain one
    for a, b in ((keep.window["m2"], res.window["m2"]), (keep.fill["m2"], res.fill["m2"])):
        assert list(a.keys) == list(b.keys) and np.array_equal(a.scores, b.scores) and list(a.tiers) == list(b.tiers)
    # the features read the per-molecule counts: KEY_A carries KEY_E's counts in m1 and its own in m2
    ctx = {m.molecule_id: R.molecule_context(m, [spec("[M+H]+", MASSES["KEY_A"])]) for m in qs}
    for mid in ("m1", "m2"):
        keys = R.top_keys(res, mid, None)
        frag = {k: np.zeros(4) for k in keys}
        X = R.features(res, ctx[mid], keys, None, frag, res.counts_of(mid), PARAMS, PARAMS["variants"]["merge_rerank"])
        Xk = R.features(keep, ctx[mid], R.top_keys(keep, mid, None), None, frag, counts, PARAMS, PARAMS["variants"]["merge_rerank"])
        a = dict(zip(keys, X))
        b = dict(zip(R.top_keys(keep, mid, None), Xk))
        donor_row = counts.parts(["KEY_E"])[0] if mid == "m1" else counts.parts(["KEY_A"])[0]
        np.testing.assert_allclose(a["KEY_A"][[C["pop_pmid"], C["pop_patent"], C["n_taxa"]]], donor_row)
        for k in set(a) & set(b) - ({"KEY_A"} if mid == "m1" else set()):
            np.testing.assert_allclose(a[k][[C["pop"], C["n_taxa"], C["ranker_score"]]], b[k][[C["pop"], C["n_taxa"], C["ranker_score"]]])
        if mid == "m2":
            assert keys == R.top_keys(keep, mid, None)
            np.testing.assert_allclose(X, Xk)


def test_resample_without_a_tier_b_candidate_keeps_the_counts(tmp_path):
    rows = [r for r in POOL_ROWS if r[0] != "KEY_E"]  # no tier-B row inside KEY_A's 5 ppm
    write_pool(tmp_path / "pool.parquet", rows)
    scorer = DetailScorer()
    q = mol(scorer, [spec("[M+H]+", MASSES["KEY_A"])], "m1")
    s = regroup.ResampleRanker.for_variant(scorer, PARAMS, "merge_rerank", tmp_path / "pool.parquet", pool_counts=counts_with_taxa(), keep=R.KEEP_RERANK,
                                           detail=True, fill_below=R.FILL_BELOW_RERANK, retier={"m1": {"KEY_A"}})
    s.prepare([q])
    assert s.donor == {"m1": None} and s.counts_of("m1") is s.base_counts


def test_alias_counts():
    c = donor_counts()
    a = regroup.AliasCounts(c, {"KEY_A": "KEY_E"})
    np.testing.assert_allclose(a.parts(["KEY_A", "KEY_D"]), c.parts(["KEY_E", "KEY_D"]))
    assert a.pop(["KEY_A"])[0] == c.pop(["KEY_E"])[0] and c.pop(["KEY_A"])[0] == pytest.approx(np.log1p(10)) and len(a) == len(c)


# ------------------------------------------------------------------------------------------------- the training rows

class FakeTier:
    """The interface of benchmark.merge_rerank.Tier that the folds, the fits and restrict read."""

    def __init__(self, ids, rows: list[tuple], seed: int = 0):
        self.ids = np.array(ids)
        code = {m: i for i, m in enumerate(self.ids)}
        self.mol = np.array([code[r[0]] for r in rows], np.int64)
        self.cond = np.array([r[1] for r in rows])
        self.cond_code = np.array([MR.CONDITIONS.index(c) for c in self.cond], np.int64)
        self.group = self.cond_code * len(self.ids) + self.mol
        self.position = np.array([r[2] for r in rows], np.int64)
        self.y = np.array([r[3] for r in rows], bool)
        rng = np.random.default_rng(seed)
        self.X = np.column_stack([self.y + rng.normal(0, 1.0, len(rows)), rng.normal(0, 1, len(rows))])
        self.visible = np.zeros(len(rows))
        self.keys = np.array([f"k{r[2]}" for r in rows], object)
        self.n = len(rows)
        self.slice = {}

    def matrix(self, features):
        return self.X[:, [int(f[1:]) for f in features]]

    def weights(self, class2):
        return np.where(self.cond == "class2", class2, 0.25)


def lists(mids, conds, n=6, answer_at=None):
    rows = []
    for i, m in enumerate(mids):
        for c in conds:
            a = (i % n) + 1 if answer_at is None else answer_at
            rows += [(m, c, p, p == a) for p in range(1, n + 1)]
    return rows


def tiers(n_mol=30):
    ids = [f"b2_{i:03d}" for i in range(n_mol)]
    plain = FakeTier(ids, lists(ids, ("class1", "class2")))
    rids = ids[::2]  # half the molecules have a regrouped list
    retier = FakeTier(rids, lists(rids, ("class2",), answer_at=3), seed=1)
    return plain, retier


def test_weight_share():
    w = regroup.retier_weight(0.20, 2.0)
    assert w == pytest.approx(0.5) and w / (2.0 + w) == pytest.approx(0.20)
    assert regroup.retier_weight(0.5, 2.0) == pytest.approx(2.0)
    for bad in (0.0, 1.0, -0.1):
        with pytest.raises(ValueError):
            regroup.retier_weight(bad, 2.0)
    plain, retier = tiers()
    aug = regroup.Augmented(plain, retier, 0.20)
    w = aug.weights(2.0)
    assert np.allclose(w[:plain.n], plain.weights(2.0)) and np.allclose(w[plain.n:], 0.5)
    assert np.allclose(regroup.Augmented(plain, retier, None).weights(2.0)[plain.n:], 0.0)


def test_both_copies_in_one_fold_and_own_queries():
    from sklearn.model_selection import GroupKFold
    plain, retier = tiers()
    aug = regroup.Augmented(plain, retier, 0.2)
    # a regrouped list has its own query, never a plain one, and its molecule's group
    assert not set(aug.group[plain.n:]) & set(aug.group[:plain.n])
    assert len(set(aug.group[plain.n:])) == len(retier.ids)
    assert [aug.plain.ids[m] for m in aug.mol[plain.n:]] == list(retier.ids[retier.mol])
    fs = regroup.folds(aug)
    ref = list(GroupKFold(n_splits=MR.FOLDS).split(plain.X, plain.y, plain.mol))
    seen = np.zeros(aug.n, int)
    for (tr, te), (_, te_ref) in zip(fs, ref):
        assert np.array_equal(te[te < plain.n], te_ref)  # the plain rows' folds are GroupKFold's on the plain rows
        test_mols = set(aug.mol[te])
        assert not test_mols & set(aug.mol[tr])  # both copies of a molecule on one side
        assert test_mols == set(plain.mol[te_ref])
        seen[te] += 1
    assert (seen == 1).all()
    # without training on them, the regrouped rows are never in a training fold
    for tr, _ in regroup.folds(regroup.Augmented(plain, retier, None)):
        assert (tr < plain.n).all()


def test_eval_only_reading_is_the_plain_cross_validation(monkeypatch):
    import xgboost as xgb
    monkeypatch.setitem(MR.XGB_FIXED, "nthread", 1)  # one thread, DMatrix construction included: torch's OpenMP runtime may be loaded
    plain, retier = tiers(40)
    feats = ("f0", "f1")
    setting = {"max_depth": 2, "min_child_weight": 1}
    with xgb.config_context(nthread=1):
        ref, it_ref = MR.cross_validate(plain, feats, setting, 2.0, "rank:ndcg")
        score, it = regroup.cross_validate(regroup.Augmented(plain, retier, None), feats, setting, 2.0, "rank:ndcg")
        trained, _ = regroup.cross_validate(regroup.Augmented(plain, retier, 0.2), feats, setting, 2.0, "rank:ndcg")
    assert np.array_equal(score[:plain.n], ref) and it == it_ref and not np.isnan(score[plain.n:]).any()
    assert not np.array_equal(trained[:plain.n], ref)  # the regrouped lists change the fits


def write_table(path, rows):
    df = pd.DataFrame({"condition": [r[1] for r in rows], "molecule_id": [r[0] for r in rows], "candidate_key": [f"k{r[2]}" for r in rows],
                       "position": np.array([r[2] for r in rows], np.int16), "library_visible": False, "is_answer": [r[3] for r in rows]})
    for i, f in enumerate(R.FEATURES):
        df[f] = float(i)
    df.to_parquet(path, index=False)


def test_keep_ids_restrict_the_regrouped_copies(tmp_path, monkeypatch):
    from rankers.stack import restrict
    ids = [f"b2_{i:03d}" for i in range(6)]
    pd.DataFrame({"molecule_id": ids, "slice": "tier2"}).to_parquet(tmp_path / "tier2_answers.parquet")
    monkeypatch.setattr(MR, "BENCH_BUILD", tmp_path)
    write_table(tmp_path / "r.parquet", lists(ids[1:4], ("class2",)))
    t = SimpleNamespace()
    regroup.init_tier(t, 2, tmp_path / "r.parquet")
    assert list(t.ids) == ids[1:4] and t.n == 18 and (t.cond == "class2").all()
    keep = {ids[0], ids[2], ids[3], ids[5]}
    r = restrict(t, keep)
    assert list(r.ids) == [ids[2], ids[3]] and r.n == 12 and set(r.keys) == {f"k{p}" for p in range(1, 7)}
    plain = restrict(FakeTier(ids, lists(ids, ("class1", "class2"))), keep)
    aug = regroup.Augmented(plain, r, 0.2)
    assert set(plain.ids[aug.mol[plain.n:]]) == {ids[2], ids[3]}


def test_init_tier_matches_the_t1_retier_table():
    path = MR.MERGE_BUILD / "rerank_t1_retier.parquet"
    if not path.exists():
        pytest.skip("no build/merge/rerank_t1_retier.parquet")
    ref = MR.Tier(1, True)
    t = SimpleNamespace()
    regroup.init_tier(t, 1, path)
    for a in ("ids", "mol", "cond", "cond_code", "group", "position", "y", "X", "visible", "keys"):
        assert np.array_equal(getattr(t, a), getattr(ref, a), equal_nan=a == "X"), a
    assert (t.metric_key is None and ref.metric_key is None) or np.array_equal(t.metric_key, ref.metric_key)
    assert t.n == ref.n and t.slice == ref.slice


# ------------------------------------------------------------------------------------------------- names and caches

def test_table_name_variants():
    assert common.table_name(2) == "t2" and common.table_name(1, True) == "t1_retier"
    assert common.table_name(2, True, "resample") == "t2_retier_resample" and common.table_name(2, True, "keep") == "t2_retier_keep"
    assert common.score_path("frag2", 2, True, variant="keep").name == "scores_t2_retier_keep.parquet"
    assert common.score_path("frag2", 1, True).name == "scores_t1_retier.parquet"
    from benchmark.rerank_features import table_path
    assert table_path(2, True, "resample").name == "rerank_t2_retier_resample.parquet" and table_path(1, True).name == "rerank_t1_retier.parquet"
    for bad in ((2, False, "keep"), (2, True, "other")):
        with pytest.raises(ValueError):
            common.table_name(*bad)


def test_read_only_fingerprints(tmp_path):
    from ranker.structures import FingerprintSet
    cache = tmp_path / "fp.parquet"
    FingerprintSet.compute(["K1", "K2", "bad"], ["CCO", "CCCO", "not a smiles"]).write(cache)
    before = cache.read_bytes()
    wrapped = regroup.ReadOnlyFingerprints(SimpleNamespace(pool="the pool"))
    smiles = {0: "CCO", 1: "CCCO", 2: "CCCCO"}
    fps = wrapped.fingerprints(["K1", "K2", "K3", "bad"], lambda pos: [smiles[i] for i in pos], cache, 1, log=lambda m: None)
    assert set(fps.index) == {"K1", "K2", "K3"} and fps.failures == ["bad"] and wrapped.computed == 1 and cache.read_bytes() == before
    assert wrapped.pool == "the pool"


def test_layered_key_cache(tmp_path, monkeypatch):
    import benchmark.scorer as BS
    shared = tmp_path / "key_cache.parquet"
    pd.DataFrame({"smiles": ["CCO"], "key": ["SHAREDKEY"], "composition": ["C2O1"]}).to_parquet(shared, index=False)
    before = shared.read_bytes()
    monkeypatch.setattr(BS, "KEY_CACHE", shared)
    own = tmp_path / "own" / "key_cache.parquet"
    kc = regroup.keys_and_compositions(["CCO", "CCCO"], 1, own)
    assert kc["CCO"] == ("SHAREDKEY", "C2O1") and kc["CCCO"] == BS.key_and_composition("CCCO") and shared.read_bytes() == before
    assert list(pd.read_parquet(own)["smiles"]) == ["CCCO"]
    regroup.keys_and_compositions(["CCCO", "CCCCO"], 1, own)
    assert sorted(pd.read_parquet(own)["smiles"]) == ["CCCCO", "CCCO"]


# --------------------------------------------------------------------------------------------- the exported models

REGROUP_MODELS = ["combined3_plain_dev", "combined3_regroup", "combined3_regroup_keep", "frag2_analogue_plain_dev", "frag2_analogue_regroup"]


@pytest.mark.parametrize("label", REGROUP_MODELS)
def test_exported_models_keep_the_feature_list(label):
    path = R.Path(R.__file__).resolve().parent / f"rerank_model_{label}.json"
    if not path.exists():
        pytest.skip(f"{path.name} not exported")
    model, scorers = regroup.model_of(label)  # FEATURES plus the scorers' columns, in order
    params = M.load_params()
    if f"merge_rerank_{label}" in params["variants"]:
        rr = R.Reranker(params, counts_with_taxa(), variant_name=f"merge_rerank_{label}")  # its feature check passes
        assert tuple(rr.model.features) == rr.features and list(params["variants"][f"merge_rerank_{label}"]["rerank"]["extra"]) == scorers
    meta = json.loads(path.read_text())["meta"]
    assert meta["retier_train"] in (None, "keep", "resample")


def test_oof_pairing(tmp_path):
    def write(path, ids, rids, shift):
        rows = [pd.DataFrame({"model": "stacked", "table": "plain", "condition": c, "molecule_id": ids, "rr": np.linspace(0, 1, len(ids)) + shift})
                for c in ("class1", "class2")]
        rows.append(pd.DataFrame({"model": "stacked", "table": "retier", "condition": "class2", "molecule_id": rids, "rr": np.full(len(rids), 0.5 + shift)}))
        pd.concat(rows).to_parquet(path)
    ids = [f"b2_{i}" for i in range(10)]
    write(tmp_path / "a.parquet", ids, ids[:5], 0.1)
    write(tmp_path / "b.parquet", ids, ids[:5], 0.0)
    out = regroup.oof_paired(tmp_path / "a.parquet", tmp_path / "b.parquet", "a - b")
    assert out["plain"]["same_molecules"] and out["plain"]["a - b"]["20/40/40"]["difference"] == pytest.approx(0.06)
    assert out["retier"]["a - b"]["class2"]["difference"] == pytest.approx(0.1)
    assert "retier" not in regroup.oof_paired(tmp_path / "a.parquet", tmp_path / "b.parquet", "a - b", regrouped=False)
    write(tmp_path / "c.parquet", ids[:6], ids[:3], 0.0)  # another run's molecules: paired on the common ones, flagged
    assert not regroup.oof_paired(tmp_path / "a.parquet", tmp_path / "c.parquet", "a - c")["plain"]["same_molecules"]
