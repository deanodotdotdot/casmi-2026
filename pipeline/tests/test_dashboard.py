"""The query dashboard (pipeline/dashboard): the order with the library on, rebuilt from the two runs; the nearest
training molecule, computed faster than closeness.nearest and equal to it; the server's helpers."""
import json
import math

import numpy as np
import pandas as pd
import pytest

from pipeline.dashboard import prepare, server
from pipeline.evaluation.answers_at_places_2_to_25 import closeness
from pipeline.isomer_rank import score as S


def ranked_frame(rows):
    """Rows of (molecule, rank, key, score, formula_rank) as the library-off run writes them."""
    r = pd.DataFrame(rows, columns=["molecule_id", "rank", "key", "score", "formula_rank"])
    r["smiles"], r["formula_key"], r["source"] = "C", 1, "index"
    return r


def twins_frame(rows):
    """Rows of (molecule, key, library cosine) as the twins run writes them."""
    t = pd.DataFrame(rows, columns=["molecule_id", "key", "library_cosine"])
    t["library_spectra"], t["smiles"], t["formula_key"], t["formula_rank"], t["source"] = 1, "C", 1, 1, "index"
    return t


def test_promoted_candidates_go_first_by_cosine_then_the_library_off_order():
    ranked = ranked_frame([("m", 1, "a", 9.0, 1), ("m", 2, "b", 8.0, 1), ("m", 3, "c", 7.0, 1), ("m", 4, "d", 6.0, 1)])
    twins = twins_frame([("m", "c", 0.8), ("m", "d", 0.9), ("m", "a", 0.5), ("m", "b", np.nan)])
    r = prepare.kaggle_order(ranked, twins, 0.7)
    assert r.key.tolist() == ["d", "c", "a", "b"]
    assert r.place.tolist() == [1, 2, 3, 4]
    assert r.place_library_off.tolist() == [4, 3, 1, 2]
    assert r.promoted.tolist() == [True, True, False, False]


def test_an_exact_tie_of_cosines_is_broken_by_the_set_s_score():
    ranked = ranked_frame([("m", 1, "a", 9.0, 1), ("m", 2, "b", 8.0, 1), ("m", 3, "c", 7.0, 1)])
    twins = twins_frame([("m", "c", 0.9), ("m", "b", 0.9)])
    assert prepare.kaggle_order(ranked, twins, 0.7).key.tolist() == ["b", "c", "a"]


def test_a_promoted_candidate_past_the_first_100_is_added_without_a_score():
    ranked = ranked_frame([("m", 1, "a", 9.0, 1), ("m", 2, "b", 8.0, 1), ("n", 1, "x", 5.0, 1)])
    twins = twins_frame([("m", "z", 0.95), ("m", "a", 0.2)])  # z is not among the library-off run's rows
    r = prepare.kaggle_order(ranked, twins, 0.7)
    m = r[r.molecule_id == "m"]
    assert m.key.tolist() == ["z", "a", "b"]
    assert m.scored.tolist() == [False, True, True]
    assert math.isnan(m.place_library_off.iloc[0]) and math.isnan(m.score.iloc[0])
    assert r[r.molecule_id == "n"].place.tolist() == [1]


def test_the_order_agrees_with_the_stage_s_rule():
    """The rebuilt order is score.order's with the library cosine: the stage's own rule (combiner.ORDER_RULE)."""
    rng = np.random.default_rng(0)
    n = 60
    mol = np.repeat(np.arange(3), n // 3)
    sc = np.round(rng.normal(size=n), 1)  # ties on purpose
    fr = rng.integers(1, 4, n)
    lib = np.where(rng.random(n) < 0.3, np.round(rng.uniform(0.5, 1.0, n), 1), np.nan)
    perm, _ = S.order(mol, sc, fr, lib, 0.7)
    off, _ = S.order(mol, sc, fr, None, 0.7)
    rank = np.empty(n, int)
    for m in range(3):
        rows = off[mol[off] == m]
        rank[rows] = np.arange(1, len(rows) + 1)
    keys = [f"k{i}" for i in range(n)]
    ranked = ranked_frame([(f"m{mol[i]}", rank[i], keys[i], sc[i], fr[i]) for i in range(n)])
    twins = twins_frame([(f"m{mol[i]}", keys[i], lib[i]) for i in range(n)])
    r = prepare.kaggle_order(ranked, twins, 0.7)
    assert r.key.tolist() == [keys[i] for i in perm]


def test_the_fast_nearest_search_equals_closeness(tmp_path):
    rng = np.random.default_rng(1)
    bits = closeness.BITS
    lib = np.packbits((rng.random((500, bits)) < 0.05).astype(np.uint8), axis=1, bitorder="little").view(np.uint64)
    lib[37] = lib[12]  # an exact duplicate: the first row wins a tie
    q = np.packbits((rng.random((40, bits)) < 0.05).astype(np.uint8), axis=1, bitorder="little").view(np.uint64)
    q[3] = lib[12]
    q[5] = 0  # an empty fingerprint
    np.save(tmp_path / "measured.npy", lib)
    want_best, want_arg = closeness.nearest(q, "measured", directory=tmp_path)
    kernel = prepare._nearest_kernel(parallel=False)  # no thread pool in the test process (the GLACIER test reads bit for bit)
    best, arg = kernel(np.ascontiguousarray(q), lib, np.bitwise_count(lib).sum(axis=1, dtype=np.int64))
    assert np.array_equal(np.nan_to_num(best, nan=-9), np.nan_to_num(want_best, nan=-9))
    assert arg.tolist() == want_arg.tolist()
    assert arg[3] == 12 and best[3] == 1.0 and arg[5] == -1


def test_matched_peaks_use_the_tolerance():
    a = np.array([100.0, 200.0, 500.0])
    b = np.array([100.009, 200.02, 500.007])
    assert server.matched(a, b, None).tolist() == [True, False, True]
    assert server.matched(a, b, 15.0).tolist() == [True, False, True]  # 15 ppm of 500 is 0.0075
    assert server.matched(np.array([1000.0]), np.array([1000.014]), 15.0).tolist() == [True]  # 15 ppm of 1000 is 0.015
    assert server.matched(a, np.array([]), None).tolist() == [False, False, False]


def test_clean_makes_json():
    obj = {"a": np.float64("nan"), "b": np.int64(3), "c": [np.bool_(True), float("inf")], "d": np.array([1.5, np.nan]), "e": pd.NA}
    assert json.loads(json.dumps(server.clean(obj), allow_nan=False)) == {"a": None, "b": 3, "c": [True, None], "d": [1.5, None], "e": None}


def test_structure_svg_draws_and_survives_a_bad_smiles():
    pytest.importorskip("rdkit")
    assert server.structure_svg("CCO", 120, 90, False).lstrip().startswith(("<?xml", "<svg"))
    assert "<svg" in server.structure_svg("C1CC", 120, 90, True)
