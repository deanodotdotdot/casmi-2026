"""The merge method (predict/merge.py) on the hand-written library and pool of tests/test_predict.py, with a tiny fake
ranker whose cosines are fixed: every structure is a one-hot vector and every query spectrum's embedding is the row of
cosines it should have, so the real matrix products of predict.merge return exactly the table below. Covered: the
library hits' mean cosine, the order of each step (promoted hits, window, other hits, fill), a hit also in the window
listed once, the cutoff, the tier prior, the adduct weights, the fill, the fallback, the five variants, the
parameters file read once, the documentation prior of merge_prior (the pool's counts, z over the whole window, the
order and the truncation by z + weight * pop, the ranker side a variant needs) and the end-to-end CLI writing a valid
submission for every molecule."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from clean.adducts import precursor_mz
from predict import merge as M
from predict import run as predict_run
from predict.methods import MERGE_METHODS, METHODS
from predict.search import Library, cosine_exact, queries
from predict.submission import FALLBACK_GUESS, read_submission, validate_submission
from tests.test_predict import MASSES, PEAKS_A, PEAKS_C, SMILES, write_library

PARAMS = M.load_params()
# the pool: test_predict's four tier-A molecules plus two tier-B ones; E inside A's 5 ppm window, F only inside 10 ppm
POOL_ROWS = [("KEY_A", SMILES["KEY_A"], MASSES["KEY_A"], "A"), ("KEY_B", SMILES["KEY_B"], MASSES["KEY_B"], "A"),
             ("KEY_D", SMILES["KEY_D"], MASSES["KEY_A"] + 0.0005, "A"), ("KEY_E", "CCCCCCCCCCCCCCCCCC(O)C", MASSES["KEY_A"] + 0.0003, "B"),
             ("KEY_F", "CCCCCCCCCCCCCCCCC(C)CO", MASSES["KEY_A"] + 0.0025, "B"), ("KEY_C", SMILES["KEY_C"], MASSES["KEY_C"], "A")]
# fixed cosines per query adduct: the ranker's opinion of each candidate
COSINES = {"[M+H]+": {"KEY_A": 0.5, "KEY_B": 0.8, "KEY_C": 0.1, "KEY_D": 0.3, "KEY_E": 0.9, "KEY_F": 0.95},
           "[M-H]-": {"KEY_A": 0.2, "KEY_B": 0.1, "KEY_C": 0.6, "KEY_D": 0.4, "KEY_E": 0.0, "KEY_F": 0.0},
           "[M+Na]+": {"KEY_A": 1.0, "KEY_B": 0.0, "KEY_C": 0.0, "KEY_D": 0.0, "KEY_E": 0.0, "KEY_F": 0.0}}
ALL_KEYS = [r[0] for r in POOL_ROWS]
# the pool's PubMed and patent counts (merge_prior's pop); KEY_B and KEY_E have none
COUNTS = {"KEY_A": (10, 0), "KEY_C": (2, 0), "KEY_D": (1000, 50), "KEY_F": (5, 5)}


class FakeScorer:
    """predict.ranker.RankerScorer's interface over the pool above with the cosines above."""

    def __init__(self, pool_rows=POOL_ROWS, cosines=COSINES):
        a = sorted((r for r in pool_rows if r[3] == "A"), key=lambda r: r[2])
        self.mass = np.array([r[2] for r in a])
        self.pool = SimpleNamespace(keys=np.array([r[0] for r in a], dtype=object))
        self.smiles_of = {r[0]: r[1] for r in a}
        self.col = {k: i for i, k in enumerate(r[0] for r in pool_rows)}
        self.cosines = cosines
        self.fingerprinted = []

    def onehot(self, keys) -> np.ndarray:
        out = np.zeros((len(keys), len(self.col)), np.float32)
        for i, k in enumerate(keys):
            out[i, self.col[k]] = 1.0
        return out

    def embed(self, specs) -> np.ndarray:
        out = np.zeros((len(specs), len(self.col)), np.float32)
        for i, s in enumerate(specs):
            for k, c in self.cosines.get(s["adduct"], {}).items():
                out[i, self.col[k]] = c
        return out

    def window_rows(self, mass, ppm):
        lo, hi = np.searchsorted(self.mass, [mass * (1 - ppm * 1e-6), mass * (1 + ppm * 1e-6)])
        return np.arange(lo, hi)

    def scores(self, q, keys):
        return q @ self.onehot(list(keys)).T

    def fingerprints(self, keys, smiles_for, cache=None, processes=1, log=print):
        smiles = smiles_for(list(range(len(keys))))
        assert len(smiles) == len(keys) and all(isinstance(s, str) for s in smiles)
        self.fingerprinted += list(keys)
        return SimpleNamespace(index={k: i for i, k in enumerate(keys)})

    def embed_fingerprints(self, fps, keys):
        return self.onehot(list(keys))


def write_pool(path, rows=POOL_ROWS, counts=COUNTS):
    df = pd.DataFrame(rows, columns=["molecule_key", "smiles", "exact_mass", "tier"])
    if counts is not None:  # the pool's own count columns, as build/pool/pool.parquet has them
        df["pmid_count"] = np.array([counts.get(k, (0, 0))[0] for k in df["molecule_key"]], np.int32)
        df["patent_count"] = np.array([counts.get(k, (0, 0))[1] for k in df["molecule_key"]], np.int32)
    df.sort_values("exact_mass").to_parquet(path, index=False)


def counts_of(rows=POOL_ROWS, counts=COUNTS) -> M.PoolCounts:
    keys = [r[0] for r in rows]
    return M.PoolCounts(keys, [counts.get(k, (0, 0))[0] for k in keys], [counts.get(k, (0, 0))[1] for k in keys])


def spec(adduct, mass, peaks=PEAKS_A):
    return {"mz": np.asarray(peaks[0], float), "it": np.asarray(peaks[1], float), "precursor": precursor_mz(mass, adduct), "adduct": adduct,
            "instrument": "timsTOF", "energies": [20.0]}


def mol(scorer, specs, mid="m"):
    return M.molecule_query(mid, specs, scorer.embed(specs), PARAMS)


def lib_query(adduct, mass, peaks):
    return queries(["q"], [adduct], [precursor_mz(mass, adduct)], [peaks[0]], [peaks[1]])["q"]


@pytest.fixture
def files(tmp_path):
    write_library(tmp_path / "lib.parquet")
    write_pool(tmp_path / "pool.parquet")
    lib = Library(tmp_path / "lib.parquet")
    return tmp_path, lib, lib.index()


def test_params():
    p = M.load_params()
    assert p is M.load_params()  # read once
    assert p["cutoff"] == 0.7 and p["tier_prior"] == 0.6 and p["window_ppm"] == 5.0 and p["fill_ppm"] == 10.0 and p["library_ppm"] == 10.0
    assert p["library_score"] == "mean" and p["combine"] == "weighted_mean"
    assert p["adduct_weights"]["[M+H]+"] == 1.0 and p["adduct_weights"]["[M+Na]+"] == 0.2 and len(p["adduct_weights"]) == 10
    base = {"merge": "AB", "merge_tierA": "A", "merge_nolib": "AB", "merge_random": "A", "merge_prior": "AB", "merge_rerank": "AB"}
    assert {v: c["tiers"] for v, c in p["variants"].items() if v in base} == base
    for v, c in p["variants"].items():  # every other variant is a re-rank variant with extra scorers (rankers/README.md)
        assert v in base or (v.startswith("merge_rerank_") and c["rerank"].get("extra")
                             and M.side_spec({k: x for k, x in c.items() if k != M.TIER_C_BLOCK}) == M.side_spec(p["variants"]["merge_rerank"]))  # tier C: tests/test_tierc.py
    assert M.side_spec(p["variants"]["merge_rerank"]) == M.side_spec(p["variants"]["merge_prior"])  # S5 re-ranks S4's order
    assert p["variants"]["merge_prior"]["order"] == "prior" and p["variants"]["merge_prior"]["library"]
    assert M.side_spec(p["variants"]["merge"]) == ("AB", None, None) and M.side_spec(p["variants"]["merge_prior"])[1] == p["variants"]["merge_prior"]["prior_weight"]
    sweep = Path(M.__file__).resolve().parent.parent / "results" / "merge" / "prior.json"  # the parameters' provenance
    if sweep.exists():
        method = json.loads(sweep.read_text())["method"]
        assert p["variants"]["merge_prior"]["prior_weight"] == method["lambda"]
        assert p["variants"]["merge_prior"].get("window_ppm_A") == (10.0 if method["window"] == "A 10 ppm + B 5 ppm" else None)
    assert list(M.VARIANTS) == MERGE_METHODS and set(MERGE_METHODS) <= set(METHODS)


def test_params_file_read_once(tmp_path):
    f = tmp_path / "p.json"
    f.write_text('{"cutoff": 0.5}')
    first = M.load_params(f)
    f.write_text('{"cutoff": 0.9}')
    assert M.load_params(f) is first and first["cutoff"] == 0.5


def test_library_hits_mean(files):
    _, lib, index = files
    weak = (np.array([150.10, 400.0, 410.0, 420.0]), np.array([0.3, 1.0, 1.0, 1.0]))
    specs = lib_query("[M+H]+", MASSES["KEY_A"], PEAKS_A) + lib_query("[M+H]+", MASSES["KEY_A"], weak) + lib_query("[M-H]-", MASSES["KEY_C"], PEAKS_C)
    hits = M.library_hits(specs, lib, index, 10.0)
    c_weak = max(cosine_exact(weak[0], weak[1], *lib.peaks(r)) for r in (0, 1))  # A's two rows
    assert hits["KEY_A"].n_rows == 2 and hits["KEY_A"].best == pytest.approx(1.0)
    assert hits["KEY_A"].mean == pytest.approx((1.0 + c_weak) / 2) and hits["KEY_A"].n_matching == 2
    assert hits["KEY_B"].n_rows == 2 and hits["KEY_B"].mean == pytest.approx(0.0) and hits["KEY_B"].n_matching == 0  # rows in the window, cosine 0 counts
    assert hits["KEY_C"].n_rows == 1 and hits["KEY_C"].mean == pytest.approx(1.0)  # one spectrum has a row of C: the mean is over that one
    assert "KEY_C" not in M.library_hits(specs, lib, index, 10.0, forbidden={"KEY_C"})
    assert set(M.library_hits(specs, lib, index, 10.0, keep={"KEY_A"})) == {"KEY_A"}


def hit(mean):
    return M.Hit(mean, mean, 1, 1)


def test_merge_list_order():
    hits = {"H1": hit(0.9), "H2": hit(0.75), "H0": hit(0.7), "H3": hit(0.5), "H4": hit(0.3)}
    window = M.Ranked(["W1", "H3", "H2", "W2"])
    out = M.merge_list(hits, window, M.Ranked(["F1", "W1"]), cutoff=0.7)
    # promoted (>= 0.7) by mean, the window without H2 (already listed, its better position), the other hits without H3, then the fill
    assert out == ["H1", "H2", "H0", "W1", "H3", "W2", "H4", "F1"]
    assert len(out) == len(set(out))
    assert M.merge_list(hits, window, M.Ranked([]), cutoff=0.95)[:6] == ["W1", "H3", "H2", "W2", "H1", "H0"]  # nothing promoted
    assert M.merge_list(None, window, M.Ranked([]), cutoff=0.7) == ["W1", "H3", "H2", "W2"]  # no library
    assert M.merge_list({"T1": hit(0.8), "T2": hit(0.8)}, M.Ranked([]), M.Ranked([]), 0.7) == ["T1", "T2"]  # ties by key
    assert M.merge_list(hits, window, M.Ranked([]), 0.7, forbidden={"H1", "W1"}) == ["H2", "H0", "H3", "W2", "H4"]


def test_merge_list_cut_and_truncation():
    window = M.Ranked([f"W{i:02d}" for i in range(40)])
    out = M.merge_list({"H": hit(0.8)}, window, M.Ranked(["F"]), 0.7)
    assert len(out) == 25 and out[0] == "H" and out[1:] == [f"W{i:02d}" for i in range(24)] and "F" not in out
    with pytest.raises(RuntimeError):  # a truncated window cannot fill the slots
        M.merge_list(None, M.Ranked(["W1"], complete=False), M.Ranked([]), 0.7)
    with pytest.raises(RuntimeError):  # nor a fill window that was not computed
        M.merge_list(None, M.Ranked(["W1"]), M.Ranked([], complete=False), 0.7)
    assert M.merge_list(None, M.Ranked([f"W{i}" for i in range(30)], complete=False), M.Ranked([], complete=False), 0.7)[-1] == "W24"


def test_adduct_weights_and_combine(capsys):
    w = M.adduct_weights(["[M+H]+", "[M+Na]+", "[M+Fe]+"], PARAMS, log=print)
    assert list(w) == pytest.approx([1.0, 0.2, 1.0])
    assert "[M+Fe]+" in capsys.readouterr().out
    sims = np.array([[0.2, 0.5], [1.0, 0.5]], np.float32)
    assert M.combine(sims, np.array([1.0, 0.2], np.float32)) == pytest.approx([(0.2 + 0.2) / 1.2, 0.5], abs=1e-6)
    assert list(M.adduct_weights(["[M+Na]+"], {**PARAMS, "combine": "mean"})) == [1.0]


def test_windows_prior_and_tiers(tmp_path):
    write_pool(tmp_path / "pool.parquet")
    scorer = FakeScorer()
    q = mol(scorer, [spec("[M+H]+", MASSES["KEY_A"])])
    side = M.MergeRanker(scorer, PARAMS, "AB", tmp_path / "pool.parquet")
    side.prepare([q])
    w = side.window["m"]
    # 5 ppm: A 0.5, B 0.8, D 0.3 (tier A) and E 0.9 x 0.6 = 0.54 (tier B); F is outside 5 ppm
    assert list(w.keys) == ["KEY_B", "KEY_E", "KEY_A", "KEY_D"] and list(w.tiers) == ["A", "B", "A", "A"] and w.size == 4
    assert w.scores == pytest.approx([0.8, 0.54, 0.5, 0.3], abs=1e-6)
    f = side.fill["m"]  # a small window: the 10 ppm window adds F at 0.95 x 0.6 = 0.57
    assert list(f.keys) == ["KEY_B", "KEY_F", "KEY_E", "KEY_A", "KEY_D"] and f.scores[1] == pytest.approx(0.57, abs=1e-6)
    assert side.smiles_of("KEY_E") == POOL_ROWS[3][1] and side.smiles_of("KEY_A") == SMILES["KEY_A"]
    assert set(scorer.fingerprinted) == {"KEY_E", "KEY_F"}  # only tier B is fingerprinted
    # merge: no hit, the window, then the fill's F
    assert side.keys("merge", "m", {}) == ["KEY_B", "KEY_E", "KEY_A", "KEY_D", "KEY_F"]
    assert side.keys("merge_nolib", "m", {"KEY_C": hit(0.99)}) == ["KEY_B", "KEY_E", "KEY_A", "KEY_D", "KEY_F"]  # the library is ignored
    with pytest.raises(ValueError):
        side.keys("merge_tierA", "m", {})  # a tier-A variant on an A+B ranker side
    # tier A alone: no E, no F
    side_a = M.MergeRanker(scorer, PARAMS, "A")
    side_a.prepare([q])
    assert side_a.keys("merge_tierA", "m", {"KEY_C": hit(0.75), "KEY_A": hit(0.3)}) == ["KEY_C", "KEY_B", "KEY_A", "KEY_D"]


def test_adduct_weighted_window(tmp_path):
    scorer = FakeScorer()
    q = mol(scorer, [spec("[M+H]+", MASSES["KEY_A"]), spec("[M+Na]+", MASSES["KEY_A"])])
    side = M.MergeRanker(scorer, PARAMS, "A")
    side.prepare([q])
    w = side.window["m"]
    # [M+H]+ weight 1, [M+Na]+ weight 0.2: A (0.5 + 0.2 x 1.0) / 1.2, B 0.8 / 1.2, D 0.3 / 1.2
    assert dict(zip(w.keys, w.scores)) == pytest.approx({"KEY_A": 0.7 / 1.2, "KEY_B": 0.8 / 1.2, "KEY_D": 0.3 / 1.2}, abs=1e-6)
    assert list(w.keys) == ["KEY_B", "KEY_A", "KEY_D"]


def test_random_variant(tmp_path):
    scorer = FakeScorer()
    qs = [mol(scorer, [spec("[M+H]+", MASSES["KEY_A"])], "m1"), mol(scorer, [spec("[M+H]+", MASSES["KEY_A"])], "m2")]
    side = M.MergeRanker(scorer, PARAMS, "A")
    side.prepare(qs, pool_order=True)
    assert sorted(side.window["m1"].pool_keys) == ["KEY_A", "KEY_B", "KEY_D"]
    runs = []
    for _ in range(2):
        rngs = M.random_generators(PARAMS)
        runs.append([side.keys("merge_random", m, {"KEY_C": hit(0.8)}, rngs=rngs) for m in ("m1", "m2")])
    assert runs[0] == runs[1]  # seeded, consumed in molecule order
    rng = np.random.default_rng(0)  # the window's permutation is formula_random's draw
    expect = [["KEY_A", "KEY_B", "KEY_D"][i] for i in rng.permutation(3)]
    assert runs[0][0] == ["KEY_C"] + expect
    assert "KEY_C" not in side.keys("merge_random", "m1", {"KEY_C": hit(0.8)}, forbidden={"KEY_C"}, rngs=M.random_generators(PARAMS))


def test_fallback_and_empty_window():
    scorer = FakeScorer()
    side = M.MergeRanker(scorer, PARAMS, "A")
    q = mol(scorer, [spec("[M+H]+", 500.0)])  # nothing within 10 ppm
    side.prepare([q])
    assert side.window["m"].size == 0 and side.fill["m"].size == 0
    assert side.keys("merge_tierA", "m", {}) == []
    from predict.methods import guesses
    assert guesses([], {}) == [FALLBACK_GUESS]


def test_cli_end_to_end(files):
    tmp_path, *_ = files
    raw = pa.table({"molecule_id": ["m1", "m1", "m2", "m3", "m4"], "spectrum_id": ["s1", "s2", "s3", "s4", "s5"],
                    "adduct": ["[M+H]+", "M+H", "[M-H]-", "[M+Fe]+", "[M+H]+"],  # m3: not an adduct we know; m4: nothing in its windows
                    "precursor_mz": [precursor_mz(MASSES["KEY_A"], "[M+H]+")] * 2 + [precursor_mz(MASSES["KEY_C"], "[M-H]-"), 500.0, 800.0],
                    "ms2_mzs": [list(PEAKS_A[0]) + [320.0], list(PEAKS_A[0]), list(PEAKS_C[0]), [100.0], [100.0, 200.0]],
                    "ms2_normalized_intensities": [list(PEAKS_A[1] * 1000) + [5000.0], list(PEAKS_A[1]), list(PEAKS_C[1]), [1.0], [1.0, 0.5]],
                    "instrument_type": ["timsTOF"] * 5, "collision_energy_ev": [[20.0, 40.0], [40.0], [20.0], None, [60.0]]})
    pq.write_table(raw, tmp_path / "test.parquet")
    out = tmp_path / "sub.csv"
    for method in [m for m in MERGE_METHODS if "rerank" not in PARAMS["variants"][m]]:  # the re-rank variants' CLI: tests/test_rerank.py, tests/test_rankers.py
        scorer = FakeScorer()
        rec = predict_run.predict(tmp_path / "test.parquet", tmp_path / "lib.parquet", tmp_path / "pool.parquet", method, out, log=lambda s: None,
                                  scorer=scorer, timing_json=tmp_path / "timing.json")
        sub = validate_submission(read_submission(out))
        assert list(sub) == ["m1", "m2", "m3", "m4"] and rec["n_molecules"] == 4 and rec["pool_tiers"] == PARAMS["variants"][method]["tiers"]
        assert sub["m3"] == [FALLBACK_GUESS] and sub["m4"] == [FALLBACK_GUESS] and rec["fallback_molecules"] == 2
        if method in ("merge", "merge_tierA", "merge_random", "merge_prior"):
            assert sub["m1"][0] == SMILES["KEY_A"] and sub["m2"][0] == SMILES["KEY_C"]  # the library's hits at cosine 1.0 come first
        if method == "merge_prior":  # the window by z + weight * pop over B, E, A, D (the pool file's own counts), then the fill's F
            keys, s = ["KEY_B", "KEY_E", "KEY_A", "KEY_D"], np.array([0.8, 0.54, 0.5, 0.3])
            o = M.standardise(s) + PARAMS["variants"]["merge_prior"]["prior_weight"] * counts_of().pop(keys)
            smiles = dict(SMILES, KEY_E=POOL_ROWS[3][1], KEY_F=POOL_ROWS[4][1])
            assert sub["m1"] == [SMILES["KEY_A"]] + [smiles[keys[i]] for i in np.lexsort((keys, -o)) if keys[i] != "KEY_A"] + [smiles["KEY_F"]]
            assert rec["pool_counts"]["keys"] == 4
        elif method == "merge_nolib":  # the ranker's order, tier B behind the prior: B 0.8, E 0.54, A 0.5, D 0.3, then the fill's F 0.57
            assert sub["m1"] == [SMILES["KEY_B"], POOL_ROWS[3][1], SMILES["KEY_A"], SMILES["KEY_D"], POOL_ROWS[4][1]]
        if method == "merge":
            assert sub["m1"] == [SMILES["KEY_A"], SMILES["KEY_B"], POOL_ROWS[3][1], SMILES["KEY_D"], POOL_ROWS[4][1]]
        if method == "merge_tierA":
            assert sub["m1"] == [SMILES["KEY_A"], SMILES["KEY_B"], SMILES["KEY_D"]]


# ------------------------------------------------------------------------------------------ the documentation prior

def test_pool_counts(tmp_path):
    write_pool(tmp_path / "pool.parquet")
    c = M.PoolCounts.read(tmp_path / "pool.parquet", "AB")
    assert sorted(c.keys) == ["KEY_A", "KEY_C", "KEY_D", "KEY_F"]  # only the keys with a count are held
    assert c.pop(["KEY_D", "KEY_B", "NOT_IN_POOL"]) == pytest.approx([np.log1p(1000) + np.log1p(50), 0.0, 0.0])
    assert sorted(M.PoolCounts.read(tmp_path / "pool.parquet", "A").keys) == ["KEY_A", "KEY_C", "KEY_D"]  # tier B's F left out
    c.write(tmp_path / "pool_counts.parquet")
    d = M.PoolCounts.read(tmp_path / "pool_counts.parquet", "AB")  # the small file has no tier column: every row
    assert list(d.keys) == list(c.keys) and d.values == pytest.approx(c.values)
    pq.write_table(pa.table({"molecule_key": ["X", "Y", "Z"], "pmid_count": pa.array([None, 3, -2], pa.int32()),
                             "patent_count": pa.array([0, None, 4], pa.int32())}), tmp_path / "odd.parquet")
    assert M.PoolCounts.read(tmp_path / "odd.parquet").pop(["X", "Y", "Z"]) == pytest.approx([0.0, np.log1p(3), np.log1p(4)])  # null and negative as 0
    write_pool(tmp_path / "bare.parquet", counts=None)
    with pytest.raises(ValueError):
        M.PoolCounts.read(tmp_path / "bare.parquet", "AB")
    with pytest.raises(ValueError):
        M.PoolCounts(["X", "X"], [1, 2], [0, 0])


def test_standardise():
    assert list(M.standardise([0.4])) == [0.0] and len(M.standardise([])) == 0  # a window of one (or none)
    assert list(M.standardise([0.3, 0.3, 0.3])) == [0.0, 0.0, 0.0]  # a flat window
    s = np.array([0.8, 0.54, 0.5, 0.3])
    assert M.standardise(s) == pytest.approx((s - s.mean()) / s.std(ddof=1))
    keys = ["KEY_B", "KEY_E", "KEY_A", "KEY_D"]
    assert M.prior_scores(s, keys, counts_of(), 0.2) == pytest.approx(M.standardise(s) + 0.2 * np.array([0, 0, np.log1p(10), np.log1p(1000) + np.log1p(50)]))


def prior_side(scorer, pool_path, variant="merge_prior", params=PARAMS):
    return M.MergeRanker.for_variant(scorer, params, variant, pool_path, pool_counts=counts_of())


def test_prior_window(tmp_path, monkeypatch):
    write_pool(tmp_path / "pool.parquet")
    scorer = FakeScorer()
    q = mol(scorer, [spec("[M+H]+", MASSES["KEY_A"])])
    params = {**PARAMS, "variants": {**PARAMS["variants"], "merge_prior": {**PARAMS["variants"]["merge_prior"], "prior_weight": 0.15}}}
    params["variants"]["merge_prior"].pop("window_ppm_A", None)
    side = prior_side(scorer, tmp_path / "pool.parquet", params=params)
    assert side.spec == ("AB", 0.15, None)
    side.prepare([q])
    w = side.window["m"]
    # the 5 ppm window's combined scores (tier B's E times 0.6) as in test_windows_prior_and_tiers, then z + 0.15 pop
    keys = ["KEY_B", "KEY_E", "KEY_A", "KEY_D"]
    s = np.array([0.8, 0.54, 0.5, 0.3])
    order_score = M.standardise(s) + 0.15 * counts_of().pop(keys)
    assert dict(zip(w.keys, w.scores)) == pytest.approx(dict(zip(keys, order_score)), abs=1e-6)
    # B 1.29, D -1.14 + 0.15 x 10.84 = 0.48, A -0.17 + 0.15 x 2.40 = 0.19, E 0.02: D, documented, passes A and E
    assert list(w.keys) == ["KEY_B", "KEY_D", "KEY_A", "KEY_E"] and w.size == 4
    assert side.keys("merge_prior", "m", {}) == ["KEY_B", "KEY_D", "KEY_A", "KEY_E", "KEY_F"]  # then the 10 ppm fill's F
    assert side.keys("merge_prior", "m", {"KEY_C": hit(0.75), "KEY_E": hit(0.71)})[:3] == ["KEY_C", "KEY_E", "KEY_B"]  # S0's library rule
    # the truncation keeps the best by the order score, not by the ranker's score (D is last by the score)
    monkeypatch.setattr(M, "KEEP", 2)
    small = prior_side(scorer, tmp_path / "pool.parquet", params=params)
    small.prepare([q])
    assert list(small.window["m"].keys) == ["KEY_B", "KEY_D"] and small.smiles_of("KEY_D") == SMILES["KEY_D"]
    # a variant's lists come only from the side it needs
    with pytest.raises(ValueError):
        side.keys("merge", "m", {})
    plain = M.MergeRanker(scorer, params, "AB", tmp_path / "pool.parquet")
    plain.prepare([q])
    with pytest.raises(ValueError):
        plain.keys("merge_prior", "m", {})
    with pytest.raises(ValueError):
        M.MergeRanker(scorer, params, "AB", tmp_path / "pool.parquet", prior_weight=0.15)  # the prior needs the counts


def test_prior_fill_fix(tmp_path):
    """merge_prior reads tier A at 10 ppm inside the order (window_ppm_A) and tier B at 5 ppm."""
    rows = POOL_ROWS + [("KEY_G", "CCCCCCCCCCCCCCCCCC(C)CC", MASSES["KEY_A"] + 0.0022, "A")]  # tier A, 7.3 ppm from A: only inside 10 ppm
    cosines = {a: dict(c, KEY_G=0.7 if a == "[M+H]+" else 0.0) for a, c in COSINES.items()}
    write_pool(tmp_path / "pool.parquet", rows)
    scorer = FakeScorer(rows, cosines)
    q = mol(scorer, [spec("[M+H]+", MASSES["KEY_A"])])
    cfg = PARAMS["variants"]["merge_prior"]
    assert cfg["window_ppm_A"] == 10.0 and M.side_spec(cfg) == ("AB", cfg["prior_weight"], 10.0)
    side = M.MergeRanker.for_variant(scorer, PARAMS, "merge_prior", tmp_path / "pool.parquet", pool_counts=counts_of(rows))
    side.prepare([q])
    w = side.window["m"]
    keys, s = ["KEY_B", "KEY_E", "KEY_A", "KEY_D", "KEY_G"], np.array([0.8, 0.54, 0.5, 0.3, 0.7])  # G inside the order; F (tier B, 8.3 ppm) is not
    o = M.standardise(s) + cfg["prior_weight"] * counts_of(rows).pop(keys)
    assert w.size == 5 and dict(zip(w.keys, w.scores)) == pytest.approx(dict(zip(keys, o)), abs=1e-6)
    order = [keys[i] for i in np.lexsort((keys, -o))]
    assert side.keys("merge_prior", "m", {}) == order + ["KEY_F"]  # the 10 ppm fill (both tiers) adds F after the window
    plain = M.MergeRanker(scorer, PARAMS, "AB", tmp_path / "pool.parquet")  # S0: G only through the fill
    plain.prepare([q])
    assert "KEY_G" not in list(plain.window["m"].keys) and plain.keys("merge", "m", {})[-2:] == ["KEY_G", "KEY_F"]


def test_cli_prior_counts_file(files):
    """merge_prior reads the counts from --pool-counts when the pool file has none, and stops when neither has them."""
    tmp_path, *_ = files
    raw = pa.table({"molecule_id": ["m1"], "spectrum_id": ["s1"], "adduct": ["[M+H]+"], "precursor_mz": [precursor_mz(MASSES["KEY_A"], "[M+H]+")],
                    "ms2_mzs": [list(PEAKS_A[0])], "ms2_normalized_intensities": [list(PEAKS_A[1])], "instrument_type": ["timsTOF"], "collision_energy_ev": [[20.0]]})
    pq.write_table(raw, tmp_path / "one.parquet")
    write_pool(tmp_path / "bare.parquet", counts=None)
    run = lambda pool, out, **kw: predict_run.predict(tmp_path / "one.parquet", tmp_path / "lib.parquet", pool, "merge_prior", out, log=lambda s: None,  # noqa: E731
                                                      scorer=FakeScorer(), **kw)
    with pytest.raises(ValueError):
        run(tmp_path / "bare.parquet", tmp_path / "a.csv")
    counts_of().write(tmp_path / "pool_counts.parquet")
    rec = run(tmp_path / "bare.parquet", tmp_path / "b.csv", pool_counts=tmp_path / "pool_counts.parquet")
    run(tmp_path / "pool.parquet", tmp_path / "c.csv")  # the pool's own columns
    assert read_submission(tmp_path / "b.csv").equals(read_submission(tmp_path / "c.csv")) and rec["pool_counts"]["keys"] == 4
