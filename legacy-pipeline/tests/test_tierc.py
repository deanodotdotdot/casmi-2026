"""Tier C (predict/merge.py step 4b, results/rankers/tierc/README.md) on the hand-written pool of tests/test_merge_method.py:
inert when a variant has no tier_c block, a tier-C row within 5 ppm entering the main window (not the fill) under its
TIER_C_PREFIX key with its score times the factor and read as an undocumented tier-A-like row by the re-ranker's
features, the drop rule of the benchmark's twins (left out unless their pool row is hidden), one guess per metric key,
the variant rankers/tierc/register.py writes (the one submitted as kernel v17; not registered on main), and the built
tables against their record."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from predict import merge as M
from predict import rerank as R
from tests.test_merge_method import COSINES, MASSES, POOL_ROWS, SMILES, FakeScorer, mol, spec, write_pool
from tests.test_rerank import counts_with_taxa, stump

PARAMS = M.load_params()
ROOT = Path(M.__file__).resolve().parent.parent
G_SMILES = "CCCCCCCCCCCCCCCC(=O)OC"  # a structure in no pool row
KEY_G, KEY_D = M.metric_key(G_SMILES), M.metric_key(SMILES["KEY_D"])
# the tier-C rows: G within 5 ppm of KEY_A's mass, H within 10 ppm but not 5, I the twin of the pool row KEY_D, J far away
TC_ROWS = [("tc:" + KEY_G, G_SMILES, MASSES["KEY_A"] + 0.0001, None), ("tc:HHHHHHHHHHHHHH", "CCCCCCCCCCCCCCCC(=O)OCC", MASSES["KEY_A"] + 0.0020, None),
           ("tc:" + KEY_D, SMILES["KEY_D"], MASSES["KEY_A"] + 0.0002, "KEY_D"), ("tc:JJJJJJJJJJJJJJ", "CCCCCCCCCCCCCCCCCCCCCCCC(=O)O", 500.0, None)]
COS_C = {"tc:" + KEY_G: 0.7, "tc:HHHHHHHHHHHHHH": 0.99, "tc:" + KEY_D: 0.6, "tc:JJJJJJJJJJJJJJ": 0.95}
BLOCK = {"table": "mass-spec-tierc/tierc.parquet", "factor": 1.0}


def write_tierc(path, rows=TC_ROWS):
    df = pd.DataFrame([(k.removeprefix("tc:"), s, m, p) for k, s, m, p in rows], columns=["molecule_key", "smiles", "exact_mass", "pool_key"])
    df["tier"] = "C"
    df.sort_values("exact_mass").to_parquet(path, index=False)
    return path


def scorer_c():
    s = FakeScorer(POOL_ROWS + [(k, smi, m, "C") for k, smi, m, _ in TC_ROWS], {**COSINES, "[M+H]+": {**COSINES["[M+H]+"], **COS_C}})
    s.pool.mass = s.mass
    s.pool.index = {k: i for i, k in enumerate(s.pool.keys)}
    return s


def side_of(scorer, tmp_path, params=PARAMS, tier_c=None):
    return M.MergeRanker.for_variant(scorer, params, "merge_rerank", tmp_path / "pool.parquet", pool_counts=counts_with_taxa(), tier_c=tier_c,
                                     keep=R.KEEP_RERANK, detail=True, fill_below=R.FILL_BELOW_RERANK)


@pytest.fixture
def files(tmp_path):
    write_pool(tmp_path / "pool.parquet")
    write_tierc(tmp_path / "tierc.parquet")
    return tmp_path


def test_inert_when_absent(files):
    """No registered variant has the block (the tier-C variant is not registered on main: rankers/tierc/register.py); without
    it the side reads no tier C and its spec, windows and lists are those of before; a tier-C table without a row in the
    window leaves the windows as they were."""
    for name, cfg in PARAMS["variants"].items():
        assert (M.TIER_C_BLOCK in cfg) == name.endswith("_tierc"), name
        assert M.side_spec(cfg)[-1] != ("tier_c", 1.0) or name.endswith("_tierc")
    scorer = scorer_c()
    q = mol(scorer, [spec("[M+H]+", MASSES["KEY_A"])])
    plain = side_of(scorer, files)
    assert plain.tier_c is None and plain.spec == M.side_spec(PARAMS["variants"]["merge_rerank"]) and len(plain.spec) == 3
    plain.prepare([q])
    far = M.TierC(write_tierc(files / "far.parquet", [r for r in TC_ROWS if r[2] > 400]), 1.0)
    params_c = M.with_tier_c(PARAMS, "merge_rerank", BLOCK)
    with_far = side_of(scorer, files, params_c, far)
    with_far.prepare([q])
    a, b = plain.window["m"], with_far.window["m"]
    assert list(a.keys) == list(b.keys) and np.array_equal(a.scores, b.scores) and list(a.tiers) == list(b.tiers) and a.size == b.size
    assert all(np.array_equal(np.asarray(a.detail[k]), np.asarray(b.detail[k]), equal_nan=True) for k in a.detail)
    assert plain.keys("merge_rerank", "m", None) == with_far.keys("merge_rerank", "m", None)  # each side under its own variant
    with pytest.raises(ValueError):  # a side with tier C under a variant without the block
        side_of(scorer, files, PARAMS, far)
    with pytest.raises(ValueError):  # a side without tier C serves no variant with the block
        M.MergeRanker(scorer, params_c, "AB", files / "pool.parquet", prior_weight=0.15, pool_counts=counts_with_taxa(), window_ppm_a=10.0).keys("merge_rerank", "m", None)
    with pytest.raises(FileNotFoundError):  # the block's table is neither local nor under $KAGGLE_ROOT/input
        side_of(scorer, files, params_c)
    assert M.with_tier_c(params_c, "merge_rerank", None) == PARAMS


def test_row_enters_the_main_window_and_is_keyed(files):
    scorer = scorer_c()
    q = mol(scorer, [spec("[M+H]+", MASSES["KEY_A"])])
    tc = M.TierC(files / "tierc.parquet", 1.0)
    assert tc.n == 3 and tc.duplicates_left_out == 1 and "tc:" + KEY_D not in set(tc.keys)  # I's pool row KEY_D is visible
    s = side_of(scorer, files, M.with_tier_c(PARAMS, "merge_rerank", BLOCK), tc)
    assert s.spec == M.side_spec(PARAMS["variants"]["merge_rerank"]) + (("tier_c", 1.0),)
    s.prepare([q])
    w = s.window["m"]
    d = dict(zip(w.keys, range(len(w.keys))))
    # G joins the window at 5 ppm (tier C, score times 1.0); H (6.7 ppm) is in neither the window nor the fill; J is far
    assert w.size == 5 and set(w.keys) == {"KEY_A", "KEY_B", "KEY_D", "KEY_E", "tc:" + KEY_G}
    assert w.tiers[d["tc:" + KEY_G]] == "C" and w.detail["score"][d["tc:" + KEY_G]] == pytest.approx(0.7, abs=1e-6)
    assert w.detail["wmean"][d["tc:" + KEY_G]] == pytest.approx(0.7, abs=1e-6) and w.detail["mass"][d["tc:" + KEY_G]] == pytest.approx(MASSES["KEY_A"] + 0.0001)
    s4 = np.array([0.5, 0.8, 0.3, 0.54, 0.7])
    assert w.detail["mean"] == pytest.approx(s4.mean()) and w.detail["sd"] == pytest.approx(s4.std(ddof=1))  # z over the window with G
    assert s.fill["m"] is not None and not any(str(k).startswith("tc:") for k in s.fill["m"].keys)  # the fill holds no tier C
    assert s.smiles_of("tc:" + KEY_G) == G_SMILES and M.metric_key(s.smiles_of("tc:" + KEY_G)) == KEY_G
    assert s.counts["tier_C_rows"] == 1 and "tc:" + KEY_G in scorer.fingerprinted
    # S4's order and the re-ranker's features: an undocumented tier-A-like row
    hits = {"KEY_C": M.Hit(0.75, 0.8, 1, 1)}
    keys = R.top_keys(s, "m", hits)
    assert "tc:" + KEY_G in keys and "tc:HHHHHHHHHHHHHH" not in keys
    ctx = R.molecule_context(q, [spec("[M+H]+", MASSES["KEY_A"])])
    frag = {k: np.zeros(4) for k in keys}
    X = R.features(s, ctx, keys, hits, frag, counts_with_taxa(), PARAMS, PARAMS["variants"]["merge_rerank"])
    g = dict(zip(keys, X))["tc:" + KEY_G]
    C = {c: i for i, c in enumerate(R.FEATURES)}
    assert g[C["tier_b"]] == 0 and g[C["tier_factor"]] == 1 and g[C["pop"]] == 0 and g[C["n_taxa"]] == 0 and g[C["ranker_wmean"]] == pytest.approx(0.7)
    assert g[C["ranker_z"]] == pytest.approx((0.7 - s4.mean()) / s4.std(ddof=1))
    # the re-ranker's list: one guess per metric key, G's SMILES among them
    rr = R.Reranker(M.with_tier_c(PARAMS, "merge_rerank", BLOCK), counts_with_taxa(), model=stump("ranker_score", 0.55))
    out = rr.lists(s, {"m": ctx}, {"m": hits})["m"]
    assert "tc:" + KEY_G in out and len({M.metric_key(s.smiles_of(k)) for k in out}) == len(out)


def test_twin_kept_when_its_pool_row_is_hidden(files):
    """The benchmark's class 3: a twin stays when its pool row is hidden, and the forbidden pool row leaves the list."""
    scorer = scorer_c()
    q = mol(scorer, [spec("[M+H]+", MASSES["KEY_A"])])
    tc = M.TierC(files / "tierc.parquet", 1.0, hidden={"KEY_D"})
    assert tc.n == 4 and tc.duplicates_left_out == 0
    s = side_of(scorer, files, M.with_tier_c(PARAMS, "merge_rerank", BLOCK), tc)
    s.prepare([q])
    assert "tc:" + KEY_D in set(s.window["m"].keys) and "KEY_D" in set(s.window["m"].keys)
    keys = s.keys("merge_rerank", "m", None, forbidden={"KEY_D"}, limit=100)
    assert "tc:" + KEY_D in keys and "KEY_D" not in keys
    assert M.dedup_by_metric_key(["KEY_D", "tc:" + KEY_D], s.smiles_of) == ["KEY_D"]  # with both proposed, one guess per metric key


def test_for_variant_reads_the_block(files):
    params = M.with_tier_c(PARAMS, "merge_rerank", {**BLOCK, "local": str(files)})
    s = M.MergeRanker.for_variant(scorer_c(), params, "merge_rerank", files / "pool.parquet", pool_counts=counts_with_taxa(), log=lambda *_: None)
    assert s.tier_c is not None and s.tier_c.path == files / "tierc.parquet" and s.tier_c.n == 3
    with pytest.raises(ValueError):
        M.tier_c_spec({"table": "x", "factor": 0})
    with pytest.raises(ValueError):
        M.tier_c_spec({"table": "x", "other": 1})


def test_registered_variant():
    """rankers/tierc/register.py's variant: P's recipe plus the tier_c block and the dataset mass-spec-tierc, the same trees
    and scorers; exactly the variant submitted as kernel v17 (results/kaggle/v17/timing.json) but for the submission string,
    which states the probe and its score. It is not registered on main: predict/merge_params.json is pinned by
    champion.json and tier C is not kept."""
    from rankers.tierc import BASE, RESULTS, VARIANT
    from rankers.tierc.register import variant
    assert VARIANT not in PARAMS["variants"]
    text = (RESULTS / "submission_string.txt").read_text().strip()
    assert "58005366" in text and "public score 0.401" in text and text.startswith("NOT A SUBMISSION CANDIDATE")
    base = PARAMS["variants"][BASE]
    v = variant(base, text)
    submitted = json.loads((ROOT / "results" / "kaggle" / "v17" / "timing.json").read_text())["variant"]
    assert {k: x for k, x in v.items() if k != "submission"} == {k: x for k, x in submitted.items() if k != "submission"}
    assert v["rerank"] == base["rerank"] and {k: x for k, x in v.items() if k not in ("tier_c", "kaggle", "submission")} == \
        {k: x for k, x in base.items() if k not in ("kaggle", "submission")}
    assert v["tier_c"] == {"table": "mass-spec-tierc/tierc.parquet", "local": "build/rankers/tierc/kaggle_dataset", "factor": 1.0}
    assert v["kaggle"]["datasets"] == base["kaggle"]["datasets"] + [{"slug": "mass-spec-tierc", "local": "build/rankers/tierc/kaggle_dataset"}]
    assert M.side_spec(v) == M.side_spec(base) + (("tier_c", 1.0),)


def test_built_tables_match_their_record():
    from rankers.tierc import BENCHMARK, RESULTS, SERVING
    rec_path = RESULTS / "table.json"
    if not (SERVING.exists() and BENCHMARK.exists() and rec_path.exists()):
        pytest.skip("the tier-C tables are not built (rankers/tierc/build_table.py)")
    rec = json.loads(rec_path.read_text())
    for name, path in (("serving", SERVING), ("benchmark", BENCHMARK)):
        assert hashlib.md5(path.read_bytes()).hexdigest() == rec[name]["md5"], name
    assert rec["serving"]["rows"] == 72256 and rec["benchmark"]["rows"] == 73460 and rec["benchmark"]["with_pool_key"] == 1204
    assert M.TierC(SERVING).n == 72256 and M.TierC(BENCHMARK).n == 72256  # with nothing hidden the benchmark's table serves the serving rows
