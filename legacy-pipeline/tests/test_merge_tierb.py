"""The tier-B evaluation's pieces on small hand-made inputs: the windowed pool reader on a synthetic mass-sorted parquet
with several row groups (pool/windows.py), the answer re-tiering of the A and AB readings, the share curve and its
breakeven, the two-stage orders, the AB table's kept-rows rule with R5's window fit counted back, and another
checkpoint's tagged path: the output names, the options, the caches it reads without writing, and its T1 and T6 paired
against final30's on synthetic windows (benchmark/merge_features_ab.py, benchmark/merge_tierb.py)."""
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from benchmark import merge_features_ab as fab
from benchmark import merge_tierb as mt
from benchmark.merge_experiments import Table, fit_r5, mrr_of, rule_order
from benchmark.merge_features_ab import candidate_tier, deep_keep, ranks_within
from benchmark.merge_tierb import breakeven, curve, drop_rows, fit_r5_ab, retier_a, share_score, two_stage_positions
from pool.windows import WindowedPool, cached_windows, in_intervals, read_windows, window_intervals

# ------------------------------------------------------------------------------------------------- the reader


@pytest.fixture
def pool_file(tmp_path):
    """60 rows sorted by mass in 6 row groups of 10, masses 100.0, 100.5, ..., 129.5 Da, tiers alternating in runs."""
    mass = 100.0 + 0.5 * np.arange(60)
    tier = np.array(["A" if (i // 3) % 2 == 0 else "B" for i in range(60)])
    t = pa.table({"molecule_key": pa.array([f"K{i:03d}" for i in range(60)], pa.large_string()), "smiles": pa.array([f"C{i}" for i in range(60)], pa.large_string()),
                  "exact_mass": pa.array(mass), "tier": pa.array(tier), "cid": pa.array(np.arange(60, dtype=np.int64))})
    path = tmp_path / "pool.parquet"
    pq.write_table(t, path, row_group_size=10)
    return path, mass, tier


def brute(mass, tier, m, ppm, tiers="AB"):
    lo, hi = m * (1 - ppm * 1e-6), m * (1 + ppm * 1e-6)
    return {i for i in range(len(mass)) if lo <= mass[i] < hi and tier[i] in tiers}


def test_window_intervals_merge_and_membership():
    s, e = window_intervals([100.0, 100.001, 200.0], 10.0)  # the first two overlap
    assert len(s) == 2 and s[0] == pytest.approx(100.0 * (1 - 1e-5)) and e[0] == pytest.approx(100.001 * (1 + 1e-5))
    v = np.array([99.0, 100.0, 100.0015, 199.999, 200.0021])
    assert in_intervals(v, s, e).tolist() == [False, True, True, True, False]


def test_reader_rows_within_each_window_and_none_outside(pool_file):
    path, mass, tier = pool_file
    ppm = 12000.0  # +-1.2 % of ~110 Da: a few rows per window
    masses = np.array([104.6, 114.9, 129.0])  # 114.9: its window spans row groups 2 and 3 (masses 110.0-114.5 and 115.0-119.5)
    st = {}
    t = read_windows(path, masses, ppm, "AB", stats=st)
    got = {int(k[1:]) for k in t.column("molecule_key").to_pylist()}
    want = set().union(*[brute(mass, tier, m, ppm) for m in masses])
    assert got == want
    assert st["rows_kept"] == len(want)
    groups = {i // 10 for i in brute(mass, tier, 114.9, ppm)}
    assert groups == {2, 3}  # the window spans two row groups
    wp = WindowedPool(t)
    for m in masses:  # every window drawn from the union is exactly the pool's window
        rows = wp.window_rows(m, ppm)
        assert {int(k[1:]) for k in wp.keys[rows]} == brute(mass, tier, m, ppm)
    assert (np.diff(wp.mass) >= 0).all()
    assert t.schema.field("molecule_key").type == pa.string()


def test_reader_tiers_filter_and_skipped_groups(pool_file):
    path, mass, tier = pool_file
    st = {}
    t = read_windows(path, [101.0], 6000.0, "B", stats=st)
    got = {int(k[1:]) for k in t.column("molecule_key").to_pylist()}
    assert got == brute(mass, tier, 101.0, 6000.0, "B") and got and all(tier[i] == "B" for i in got)
    assert st["row_groups_opened"] == 1 and st["row_groups_skipped"] == 5  # only the first group's statistics meet the window


def test_reader_empty_window(pool_file):
    path, mass, tier = pool_file
    st = {}
    t = read_windows(path, [140.0], 10.0, "AB", stats=st)  # beyond every row group's maximum
    assert t.num_rows == 0 and st["row_groups_opened"] == 0
    t = read_windows(path, [100.25, 110.0], 10.0, "AB")  # 100.25 falls between two rows: an empty window next to a full one
    wp = WindowedPool(t)
    lo, hi = wp.window_bounds(np.array([100.25, 110.0]), 10.0)
    assert (hi - lo).tolist() == [0, 1]


def test_window_bounds_match_the_ranker_pool(pool_file):
    from ranker.negatives import PoolArrays
    path, mass, tier = pool_file
    full = pq.read_table(path)
    full = pa.table({"molecule_key": full.column("molecule_key").cast(pa.string()), "smiles": full.column("smiles").cast(pa.string()),
                     "exact_mass": full.column("exact_mass"), "tier": full.column("tier")})
    masses = np.array([100.0, 107.25, 115.0, 129.5])
    a = PoolArrays(full).window_bounds(masses, 5000.0)
    b = WindowedPool(full).window_bounds(masses, 5000.0)
    assert (a[0] == b[0]).all() and (a[1] == b[1]).all()


def test_cached_windows_serves_narrower_requests(pool_file, tmp_path):
    path, mass, tier = pool_file
    cache = tmp_path / "cache.parquet"
    masses = np.array([104.6, 120.0])
    t1 = cached_windows(cache, path, masses, 20000.0, "AB")
    st = {}
    t2 = cached_windows(cache, path, masses, 10000.0, "B", stats=st)  # narrower, one tier: from the cache, filtered
    assert "cache" in st and set(t2.column("tier").to_pylist()) == {"B"}
    wp = WindowedPool(t2)
    for m in masses:
        assert {int(k[1:]) for k in wp.keys[wp.window_rows(m, 10000.0)]} == brute(mass, tier, m, 10000.0, "B")
    st = {}
    cached_windows(cache, path, masses, 30000.0, "AB", stats=st)  # wider than the cache: read again
    assert "cache" not in st and st["rows_kept"] >= t1.num_rows


# --------------------------------------------------------------------------------------------- the re-tiering

def make_table(rows: list[dict], n_mol: int) -> Table:
    rows = sorted(rows, key=lambda r: (r["mol"], r["key"]))
    col = lambda name, default: np.array([r.get(name, default) for r in rows])  # noqa: E731
    in_window = col("in_window", False).astype(bool)
    mol = col("mol", 0).astype(np.int64)
    aiw = np.zeros(n_mol, bool)
    aiw[mol[in_window & col("is_answer", False).astype(bool)]] = True
    wsize = np.bincount(mol[in_window], minlength=n_mol)
    margin = np.array([r.get("margin", 0.05) for r in rows], float)
    mol_margin = np.full(n_mol, np.nan)
    mol_margin[mol] = margin
    return Table(tier=1, condition="class2", n_mol=n_mol, molecule_ids=np.array([f"m{i}" for i in range(n_mol)], dtype=object), mol=mol,
                 key=col("key", 0).astype(np.int64), in_window=in_window, hit=col("hit", False).astype(bool), visible=col("visible", False).astype(bool),
                 is_answer=col("is_answer", False).astype(bool), cos=col("cos", 0.0).astype(float), sum_cos=col("cos", 0.0).astype(float),
                 n_rows=col("n_rows", 1).astype(np.int64), n_match=col("n_match", 1).astype(np.int64), n_q=col("n_q", 1).astype(np.int64),
                 lib_rank=col("lib_rank", 0).astype(np.int64), r_rank=col("r_rank", 0).astype(np.int64), r_mean=col("r_mean", np.nan).astype(float),
                 r_max=col("r_mean", np.nan).astype(float), margin=margin, window_size=wsize[mol], comp=col("comp", 0).astype(np.int64),
                 window_index=col("r_rank", 0).astype(np.int64) - 1, mol_slice=np.array(["gnps"] * n_mol, dtype=object),
                 mol_ion_modes=np.array(["positive"] * n_mol, dtype=object), mol_n_adducts=np.ones(n_mol, int), mol_linked=np.zeros(n_mol, bool),
                 mol_margin=mol_margin, mol_window_size=wsize, mol_aiw=aiw, mol_aiw_key=aiw, mol_confident=np.zeros(n_mol, bool), mol_best=np.zeros(n_mol))


def test_retiering_removes_only_the_would_be_b_answers():
    # molecule 0 would-be A (answer at rank 2), molecule 1 would-be B (answer at rank 1, a second accepted row at rank 3)
    rows = [{"mol": 0, "key": 1, "in_window": True, "r_rank": 1, "r_mean": 0.9}, {"mol": 0, "key": 2, "in_window": True, "r_rank": 2, "r_mean": 0.8, "is_answer": True},
            {"mol": 1, "key": 3, "in_window": True, "r_rank": 1, "r_mean": 0.9, "is_answer": True}, {"mol": 1, "key": 4, "in_window": True, "r_rank": 2, "r_mean": 0.7},
            {"mol": 1, "key": 5, "in_window": True, "r_rank": 3, "r_mean": 0.6, "is_answer": True}]
    ab = make_table(rows, 2)
    wbb = np.array([False, True])
    a = retier_a(ab, wbb)
    assert sorted(a.key.tolist()) == [1, 2, 4]  # both accepted rows of molecule 1 left; molecule 0 untouched
    assert not (a.is_answer & (a.mol == 1)).any() and not a.mol_aiw[1] and a.mol_aiw[0]
    assert mrr_of(a, rule_order(a, "R0"))["rr"].tolist() == [0.5, 0.0]
    assert mrr_of(ab, rule_order(ab, "R0"))["rr"].tolist() == [0.5, 1.0]  # in the AB reading they stay
    assert drop_rows(ab, np.zeros(len(ab.mol), bool)).key.tolist() == ab.key.tolist()


def test_candidate_tier_relabels_class2_only():
    pool = np.array(["A", "A", "B"], dtype=object)
    retier = np.array([True, False, False])
    assert candidate_tier("class2", pool, retier).tolist() == ["B", "A", "B"]
    assert candidate_tier("class1_k1", pool, retier).tolist() == ["A", "A", "B"]


# ------------------------------------------------------------------------------------------- the share curve

def test_share_curve_and_breakeven():
    assert share_score(0.5, 0.2, 0.25) == pytest.approx(0.75 * 0.5 + 0.25 * 0.2)
    c = curve(0.5, 0.0, 0.4, 0.3, shares=(0.0, 0.25, 0.5, 1.0))
    assert c["reference"] == [0.5, 0.375, 0.25, 0.0] and c["x"] == [0.4, 0.375, 0.35, 0.3]
    assert c["breakeven"] == {"share": pytest.approx(0.25), "kind": "above"}  # -0.1 + 0.4 s = 0
    m = curve(0.5, 0.0, 0.4, 0.3, c1_ref=0.6, c1_x=0.55, w=(0.2, 0.4), shares=(0.0, 1.0))
    assert m["reference"] == [pytest.approx(0.32), pytest.approx(0.12)] and m["x"] == [pytest.approx(0.27), pytest.approx(0.23)]
    assert m["breakeven"]["share"] == pytest.approx(0.05 / 0.16)  # d0 = 0.2 (-0.05) + 0.4 (-0.1); d1 = -0.01 + 0.12
    assert breakeven(-0.1, -0.05) == {"share": None, "kind": "never"}
    assert breakeven(0.0, 0.2) == {"share": 0.0, "kind": "always"}
    assert breakeven(0.1, -0.1) == {"share": pytest.approx(0.5), "kind": "below"}


# ------------------------------------------------------------------------------------------- the two-stage orders

def two_stage_case():
    # molecule 0: tiers A B A B B, scores 0.9 0.95 0.5 0.8 0.1 (whole-window order: 1, 0, 3, 2, 4); molecule 1: tier B only
    mol = np.array([0, 0, 0, 0, 0, 1, 1])
    tb = np.array([False, True, False, True, True, True, True])
    score = np.array([0.9, 0.95, 0.5, 0.8, 0.1, 0.7, 0.6])
    tie = np.arange(7)
    win = np.ones(7, bool)
    r_ab = ranks_within(mol, score, tie, win)
    r_a = ranks_within(mol, score, tie, win & ~tb)
    r_b = ranks_within(mol, score, tie, win & tb)
    n_a = np.bincount(mol[~tb], minlength=2)
    top_a = np.array([0.9, -np.inf])
    return mol, tb, score, tie, win, r_ab, r_a, r_b, n_a, top_a


def order(pos, mol, m):
    rows = np.flatnonzero((mol == m) & (pos > 0))
    return rows[np.argsort(pos[rows])].tolist()


def test_two_stage_orders():
    mol, tb, score, tie, win, r_ab, r_a, r_b, n_a, top_a = two_stage_case()
    run = lambda v, p=None: two_stage_positions(mol, tb, r_ab, r_a, r_b, n_a, v, p, top_a=top_a, score=score, tie=tie, win=win)  # noqa: E731
    assert order(r_ab, mol, 0) == [1, 0, 3, 2, 4]
    assert order(run("a"), mol, 0) == [0, 2, 1, 3, 4]  # tier A first, tier B in the slots left
    assert order(run("a"), mol, 1) == [5, 6]  # an empty tier-A window: tier B only
    assert order(run("b", 0.95), mol, 0) == [1, 0, 3, 2, 4]  # top tier-A score 0.9 below the threshold: the whole window
    assert order(run("b", 0.5), mol, 0) == [0, 2, 1, 3, 4]  # above it: tier A first
    assert order(run("b", -np.inf), mol, 1) == [5, 6]  # "empty only" still fires on the empty tier-A window
    assert order(run("c", 0.5), mol, 0) == [0, 2, 1, 3, 4]  # 0.95 x 0.5 = 0.475 < 0.5
    assert order(run("c", 0.9), mol, 0) == [0, 1, 3, 2, 4]  # 0.95 x 0.9 = 0.855 falls below 0.9; 0.8 x 0.9 = 0.72 stays above 0.5
    assert order(run("c", 1.0), mol, 0) == order(r_ab, mol, 0)
    assert order(run("d", 1), mol, 0) == [1, 0, 2, 3, 4]  # one tier-B slot: the second tier-B candidate waits for the tier-A ones
    assert order(run("d", 25), mol, 0) == order(r_ab, mol, 0)


# ------------------------------------------------------------------------------------------- the kept rows and R5

def test_ranks_and_deep_keep():
    mol = np.array([0] * 6 + [1] * 2)
    score = np.array([0.1, 0.5, 0.5, 0.9, 0.3, 0.2, 0.4, 0.8])
    r = ranks_within(mol, score, np.arange(8), np.ones(8, bool))
    assert r.tolist() == [6, 2, 3, 1, 4, 5, 2, 1]  # ties by window order
    never = np.array([True, True, True, True, False, True, True, True])
    k = deep_keep(mol, r, np.ones(8, bool), never, top=2)
    # molecule 0 below rank 2: ranks 3 (never demoted), 4 (may be), 5 (never), 6 (never): rows with fewer than 2 never-demoted rows before them
    assert k.tolist() == [False, False, True, False, True, True, False, False]


def test_r5_window_fit_counts_back_the_dropped_rows():
    rng = np.random.default_rng(0)
    rows = []
    for m in range(12):
        ans = int(rng.integers(1, 30))
        for r in range(1, 41):
            rows.append({"mol": m, "key": r, "in_window": True, "r_rank": r, "r_mean": 1.0 - r / 100, "is_answer": r == ans, "margin": 0.01 * (m + 1)})
    hit = [{"mol": 0, "key": 100, "hit": True, "cos": 0.8, "lib_rank": 1, "margin": 0.01}]
    whole = make_table(rows + hit, 12)
    drop = whole.in_window & (whole.r_rank > 25) & ~whole.is_answer
    trunc = drop_rows(whole, drop)
    trunc.mol_n_dropped = np.bincount(whole.mol[drop], minlength=12)
    tables = {c: whole for c in ("class1", "class1_k1", "class1_k3", "class1_k10")}
    a = fit_r5({**tables, "class2": whole}, 2.0)
    b = fit_r5_ab({**tables, "class2": trunc}, 2.0)
    assert np.allclose(a["p_window"], b["p_window"]) and np.allclose(a["p_window_count"], b["p_window_count"])
    plain = fit_r5({**tables, "class2": trunc}, 2.0)
    assert not np.allclose(a["p_window"], plain["p_window"])  # without the dropped rows the "> 25" bin is off


# ------------------------------------------------------------------------------- another checkpoint: the tagged path

def test_tagged_paths_leave_the_untagged_names_unchanged():
    b = fab.MERGE_BUILD
    assert fab.windows_ab_path(1) == b / "windows_t1_AB.parquet" and fab.features_ab_path(1) == b / "features_t1_AB.parquet"
    assert fab.features_ab_path(2, 3.0) == b / "features_t2_AB_3ppm.parquet" and fab.features_ab_path(2, 10.0) == b / "features_t2_AB_10ppm.parquet"
    assert fab.spectrum_scores_ab_path(2) == b / "spectrum_scores_t2_AB.parquet" and fab.query_embeddings_path(1) == b / "query_embeddings_t1.npy"
    assert fab.counts_path() == fab.COUNTS and mt.experiments_path() == mt.OUT
    assert fab.windows_ab_path(1, "final30B") == b / "windows_t1_AB_final30B.parquet"
    assert fab.features_ab_path(1, 5.0, "final30B") == b / "features_t1_AB_final30B.parquet"
    assert fab.features_ab_path(2, 3.0, "final30B") == b / "features_t2_AB_3ppm_final30B.parquet"
    assert fab.query_embeddings_path(2, "final30B") == b / "query_embeddings_t2_final30B.npy"
    assert fab.counts_path("final30B") == fab.RESULTS / "features_counts_final30B.json" and mt.experiments_path("final30B") == mt.RESULTS / "experiments_final30B.json"
    for bad in ("", "3ppm", "10ppm", "a/b", "a.b", "_x", None):  # a tag starting with a digit could name an untagged table (`_3ppm`)
        with pytest.raises(ValueError):
            fab.check_tag(bad)
    assert fab.tag_suffix(None) == "" and fab.tag_suffix("final30B") == "_final30B"


def test_checkpoint_options_go_together():
    a = fab.parse_args([])
    assert a.tag is None and a.checkpoint is None and a.pool_embeddings is None and a.ppm == 5.0
    a = fab.parse_args(["--checkpoint", "c.pt", "--pool-embeddings", "stem", "--tag", "final30B", "--ppm", "5", "--tiers", "1"])
    assert (a.checkpoint, a.pool_embeddings, a.tag, a.tiers) == ("c.pt", "stem", "final30B", [1])
    for argv in (["--tag", "x"], ["--checkpoint", "c.pt"], ["--checkpoint", "c.pt", "--tag", "x"], ["--checkpoint", "c.pt", "--pool-embeddings", "s", "--tag", "3ppm"],
                 ["--checkpoint", "c.pt", "--pool-embeddings", "s", "--tag", "x", "--feasibility"]):
        with pytest.raises(SystemExit):
            fab.parse_args(argv)
    assert mt.parse_args([]).tag is None and mt.parse_args(["--tables"]).tables
    a = mt.parse_args(["--tag", "final30B", "--tables"])
    assert a.tag == "final30B" and a.tables
    for argv in (["--tag", "x", "--reader-check"], ["--tag", "9x"]):
        with pytest.raises(SystemExit):
            mt.parse_args(argv)


def test_tagged_query_embeddings_are_cached_under_the_model_digest(tmp_path):
    calls = []

    def compute(v):
        calls.append(v)
        return np.full((3, 2), v, np.float32)

    path = tmp_path / "query_embeddings_t1_x.npy"
    e = fab.cached_query_embeddings(path, 3, "d1", lambda: compute(1.0))
    assert path.exists() and json.loads(path.with_suffix(".json").read_text())["model_digest"] == "d1" and (e == 1.0).all()
    timing = {}
    e = fab.cached_query_embeddings(path, 3, "d1", lambda: compute(2.0), timing)
    assert calls == [1.0] and (e == 1.0).all() and timing == {"query_embeddings": "reused"}  # the same model: reused
    e = fab.cached_query_embeddings(path, 3, "d2", lambda: compute(3.0))
    assert calls == [1.0, 3.0] and (np.load(path) == 3.0).all()  # another model: recomputed and rewritten
    with pytest.raises(ValueError):
        fab.cached_query_embeddings(path, 4, "d2", lambda: compute(4.0))  # 3 rows for 4 spectra


def test_model_digest_follows_the_weights():
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    a = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.LayerNorm(3))
    b = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.LayerNorm(3))
    b.load_state_dict(a.state_dict())
    assert fab.model_digest(a) == fab.model_digest(b)
    with torch.no_grad():
        b[0].weight[0, 0] += 1e-6
    assert fab.model_digest(a) != fab.model_digest(b)


def test_readonly_keys_read_the_scorer_cache_and_never_write_it(tmp_path, monkeypatch):
    from benchmark import scorer
    cache = tmp_path / "key_cache.parquet"
    pd.DataFrame({"smiles": ["CCO"], "key": ["CACHEDKEY"], "composition": ["C2O1"]}).to_parquet(cache, index=False)
    before = cache.read_bytes()
    monkeypatch.setattr(scorer, "KEY_CACHE", cache)
    stats = {}
    kc = fab.keys_and_compositions_readonly(["CCO", "c1ccccc1", "CCO", None, ""], processes=1, stats=stats)
    assert kc["CCO"] == ("CACHEDKEY", "C2O1")  # from the cache
    assert kc["c1ccccc1"] == scorer.key_and_composition("c1ccccc1") and set(kc) == {"CCO", "c1ccccc1"}
    assert stats == {"keys_computed_not_cached": 1} and cache.read_bytes() == before


def test_tier_b_fingerprints_readonly_leaves_the_cache_unwritten(tmp_path, monkeypatch):
    keys = np.array(["K0", "K1", "K2"], dtype=object)
    smiles = ["CCO", "c1ccccc1", "CCN"]
    monkeypatch.setattr(fab, "FINGERPRINTS", tmp_path)
    monkeypatch.setattr(fab, "_KEYS", keys)
    rows = np.array([0, 2])
    timing = {}
    fps = fab.tier_b_fingerprints(1, keys[rows], lambda r: [smiles[i] for i in r], rows, 1, timing, write=False)
    assert "K0" in fps and "K2" in fps and "K1" not in fps and timing["fingerprints_computed"] == 2
    assert not (tmp_path / "pool_B_t1.parquet").exists()
    fab.tier_b_fingerprints(1, keys[rows], lambda r: [smiles[i] for i in r], rows, 1, {})  # the untagged build writes it
    assert (tmp_path / "pool_B_t1.parquet").exists()


def test_record_differences():
    a = {"x": 1, "y": [0.5, {"z": float("nan")}], "s": "A"}
    assert mt.record_differences(a, json.loads(json.dumps(a))) == []
    assert mt.record_differences(a, {**a, "x": 2}) == ["/x"]
    assert mt.record_differences({"v": 0.1}, {"v": 0.1 + 1e-9}, tol=1e-6) == []
    assert mt.record_differences({"v": [1, 2]}, {"v": [1]}) == ["/v (length 2 against 1)"]
    assert mt.record_differences({"v": 1}, {"w": 1}) == ["/v (missing)", "/w (missing)"]


# tier 1: molecules 0 and 1 would-be A, 2 would-be B (its answer re-tiered to B), 3 would-be 3; tier 2: molecule 2 has no window row.
# (molecule, union row, pool tier, score, is_answer, retier_b)
WINDOW_ROWS = {1: [(0, 0, "A", 0.90, False, False), (0, 1, "A", 0.80, True, False), (0, 2, "B", 0.95, False, False),
                   (1, 10, "A", 0.70, True, False), (1, 11, "B", 0.60, False, False),
                   (2, 20, "A", 0.50, True, True), (2, 21, "B", 0.90, False, False), (2, 22, "A", 0.40, False, False),
                   (3, 30, "A", 0.30, False, False), (3, 31, "B", 0.35, True, False)],
               2: [(0, 0, "A", 0.50, True, False), (0, 1, "B", 0.60, False, False), (1, 5, "A", 0.40, False, False), (1, 6, "A", 0.45, True, False)]}
N_MOL = {1: 4, 2: 3}


def write_synthetic_windows(tier: int, tag=None, raise_answer: float | None = None) -> None:
    """The windows table of benchmark/merge_features_ab.py for WINDOW_ROWS[tier]; `raise_answer` sets the score of
    tier 1's molecule-0 answer (rank 3 in AB and 2 in A at 0.80)."""
    rows = WINDOW_ROWS[tier]
    mol = np.array([r[0] for r in rows], np.int64)
    urow = np.array([r[1] for r in rows], np.int64)
    score = np.array([r[3] for r in rows], np.float32)
    if raise_answer is not None and tier == 1:
        score[1] = raise_answer
    is_answer = np.array([r[4] for r in rows])
    W = {"mean": score, "max": score + np.float32(0.01), "s1": score}
    fab.write_windows(tier, [f"m{i}" for i in range(N_MOL[tier])], mol, urow, np.array([f"K{u}" for u in urow], dtype=object),
                      np.array([r[2] for r in rows], dtype=object), np.array([r[5] for r in rows]), W, {5.0: np.ones(len(rows), bool)},
                      np.ones(len(rows), bool), is_answer, is_answer.copy(), tag)


def synthetic_groups():
    g1 = {"all": np.ones(4, bool), "would_be_A": np.array([True, True, False, False]), "would_be_B": np.array([False, False, True, False]),
          "would_be_3": np.array([False, False, False, True])}
    return {1: g1, 2: {"all": np.ones(3, bool)}}, {t: np.array([f"m{i}" for i in range(N_MOL[t])], dtype=object) for t in (1, 2)}


def test_windows_read_the_tagged_table_with_the_molecule_count(tmp_path, monkeypatch):
    monkeypatch.setattr(fab, "MERGE_BUILD", tmp_path)
    write_synthetic_windows(2, "new")
    assert (tmp_path / "windows_t2_AB_new.parquet").exists() and not (tmp_path / "windows_t2_AB.parquet").exists()
    assert mt.Windows(2, "new").n_mol == 2  # the last molecule has no window row
    w = mt.Windows(2, "new", n_mol=3)
    assert w.n_mol == 3 and mt.r0_rank(w, "AB").tolist() == [2, 1, 0]
    with pytest.raises(ValueError):
        mt.Windows(2, "new", n_mol=1)


def test_checkpoint_readings_against_final30(tmp_path, monkeypatch):
    monkeypatch.setattr(fab, "MERGE_BUILD", tmp_path)
    groups, ids = synthetic_groups()
    for tier in (1, 2):
        write_synthetic_windows(tier)  # final30's, untagged
        write_synthetic_windows(tier, "same")
        write_synthetic_windows(tier, "better", raise_answer=0.99)
    R = {t: mt.Windows(t, None, N_MOL[t]) for t in (1, 2)}
    # the same windows: every paired difference is 0 and the readings are final30's
    S = {t: mt.Windows(t, "same", N_MOL[t]) for t in (1, 2)}
    doc = mt.checkpoint_readings(S, R, groups, ids)
    assert mt.record_differences(mt.jsonable(doc["t1_ranker"]), mt.jsonable(doc["final30"]["t1_ranker"])) == []
    assert mt.record_differences(mt.jsonable(doc["t6_confidence"]), mt.jsonable(doc["final30"]["t6_confidence"])) == []
    for tier, by_c in doc["minus_final30"].items():
        for c, by_pool in by_c.items():
            for pool, by_g in by_pool.items():
                for g, d in by_g.items():
                    assert d["difference"] == 0.0 and d["ci95"] == [0.0, 0.0], (tier, c, pool, g)
    assert all(v == 0 for t in doc["molecules_whose_rank_differs"].values() for c in t.values() for v in c.values())
    chk = mt.window_checks(S, R)
    assert chk["t1"]["same_rows"] and chk["t1"]["mean_max_abs_difference"] == 0.0 and chk["t2"]["window_rows"] == 4
    # the readings themselves: tier 1, mean, AB ranks 3, 1, 2, 1; A (re-tiered) ranks 2, 1, 0 (the would-be-B answer is not tier A), 0
    t1 = doc["t1_ranker"]["t1"]["mean"]
    assert t1["AB"]["would_be_A"]["mrr"] == pytest.approx((1 / 3 + 1) / 2, abs=1e-4) and t1["A"]["would_be_A"]["mrr"] == pytest.approx(0.75)
    assert t1["AB"]["would_be_B"]["mrr"] == 0.5 and t1["A"]["would_be_B"]["mrr"] == 0.0 and t1["AB"]["all"]["hit@1"] == 0.5
    assert doc["t6_confidence"]["t1"]["would_be_A"]["top_score_AB_minus_A"]["share_top_from_tier_B"] == 0.5  # molecule 0's AB top is tier B
    # a checkpoint that puts molecule 0's answer first: +(1 - 1/3) / 2 on AB and +(1 - 1/2) / 2 on A for the would-be-A molecules
    B = {t: mt.Windows(t, "better", N_MOL[t]) for t in (1, 2)}
    doc = mt.checkpoint_readings(B, R, groups, ids)
    d = doc["minus_final30"]["t1"]["mean"]
    assert d["AB"]["would_be_A"]["difference"] == pytest.approx(round((1 - 1 / 3) / 2, 4)) and d["A"]["would_be_A"]["difference"] == pytest.approx(0.25)
    assert d["AB"]["would_be_B"]["difference"] == 0.0 and doc["minus_final30"]["t2"]["mean"]["AB"]["all"]["difference"] == 0.0
    assert doc["molecules_whose_rank_differs"]["t1"]["mean"] == {"A": 1, "AB": 1}
    assert mt.window_checks(B, R)["t1"]["mean_max_abs_difference"] == pytest.approx(0.19, abs=1e-6)
    # the tables print from the record as it reads back
    rec = mt.jsonable({"meta": {"tag": "better", "checkpoint": "ckpt.pt", "embeddings": "stem", "final30": {"windows": ["w1", "w2"]}},
                       "checks": {"windows": mt.window_checks(B, R), "would_be": {f"t{t}": {"molecules": N_MOL[t], "differ_from_final30": 0} for t in (1, 2)}},
                       **doc, "timing_s": {"t1_s": 0.1}})
    txt = mt.checkpoint_tables(rec)
    assert "| mean | t1 would-be A | 2 |" in txt and "better − final30" in txt and "| t1 would-be A, AB | 2 | 0.667 | 1.000 | +0.333" in txt
    assert "per decile of the top score, t2 all" in txt and "| experiments: t1 | 0.1 |" in txt
