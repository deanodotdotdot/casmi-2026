"""The pure functions of pipeline/results/simulated_finetune/scripts/compare_checkpoints.py: the readings, the
ranker-alone place and its tie rule, the strata, the paired bootstrap, and the swap of tier 1's order into the
evaluation runner's assembly. No model and no real data: tiny arrays and tables written here."""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pipeline.results.evaluation.scripts import pipeline_readings as readings
from pipeline.results.simulated_finetune.scripts import compare_checkpoints as cc


def test_reciprocal_rank_and_hit_cut_at_25():
    p = [1, 2, 25, 26, np.nan]
    assert np.allclose(cc.reciprocal_rank(p), [1, 0.5, 0.04, 0, 0])
    assert cc.hit(p).tolist() == [1, 1, 1, 0, 0]


def test_board_like_scores_an_unreachable_molecule_0():
    d = pd.DataFrame({"place_t1_twins": [1.0, 2.0, 3.0], "place_t1_nolib": [5.0, 5.0, 5.0], "place_ranker_alone": [9.0, np.nan, 30.0],
                      "reachable": [True, False, True]})
    rr, h = cc.reading_values(d, "tier1_board_like")
    assert rr.tolist() == [1.0, 0.0, pytest.approx(1 / 3)] and h.tolist() == [1, 0, 1]
    rr, h = cc.reading_values(d, "tier1_twins_hidden")
    assert rr.tolist() == [1.0, 0.5, pytest.approx(1 / 3)]
    assert cc.reading_values(d, "tier1_library_off")[0].tolist() == [0.2] * 3
    rr, h = cc.reading_values(d, "ranker_alone")
    assert rr.tolist() == [pytest.approx(1 / 9), 0.0, 0.0] and h.tolist() == [1, 0, 0]


def test_answer_place_by_score():
    mol = np.array([0, 0, 0, 1, 1])
    score = np.array([0.9, 0.5, 0.7, 0.1, 0.3])
    ans = np.array([False, False, True, True, False])
    place, tied = cc.answer_places(mol, score, ans, 2)
    assert place.tolist() == [2.0, 2.0] and tied.tolist() == [0, 0]


def test_a_tie_counts_against_the_answer():
    mol = np.zeros(4, int)
    place, tied = cc.answer_places(mol, np.array([0.5, 0.5, 0.5, 0.2]), np.array([False, True, False, False]), 1)
    assert place.tolist() == [3.0] and tied.tolist() == [2]
    # a model that gives every candidate the same cosine earns the worst place, whatever the rows' order
    for a in range(5):
        ans = np.zeros(5, bool)
        ans[a] = True
        assert cc.answer_places(np.zeros(5, int), np.full(5, 0.4), ans, 1)[0].tolist() == [5.0]


def test_the_first_of_several_accepted_answers_counts():
    mol = np.zeros(4, int)
    place, tied = cc.answer_places(mol, np.array([0.9, 0.8, 0.7, 0.6]), np.array([False, True, False, True]), 1)
    assert place.tolist() == [2.0]
    # another accepted answer tied with the best is not a candidate above it
    place, tied = cc.answer_places(mol, np.array([0.8, 0.8, 0.7, 0.6]), np.array([True, True, False, False]), 1)
    assert place.tolist() == [1.0] and tied.tolist() == [0]


def test_no_place_without_an_answer_or_without_a_cosine():
    mol = np.array([0, 0, 1, 1])
    place, tied = cc.answer_places(mol, np.array([0.5, 0.4, np.nan, np.nan]), np.array([False, False, True, False]), 3)
    assert np.isnan(place).all() and tied.tolist() == [0, 0, 0]  # 0: no answer; 1: no cosine (scored as tier 0); 2: no rows


def test_polarity_of_the_spectra_the_stage_reads():
    assert cc.polarity_of(["[M+H]+", "[M+Na]+"]) == "positive_only"
    assert cc.polarity_of(["[M-H]-"]) == "negative_only"
    assert cc.polarity_of(["[M+H]+", "[M+CH2O2-H]-"]) == "both_polarities"
    assert cc.polarity_of(["[M-H]-", "not an adduct"]) == "negative_only"  # an adduct the stage does not know is left out
    assert cc.polarity_of([]) == "none"


def test_in_the_list_when_any_accepted_answer_is():
    assert cc.in_list({"a": {"K1", "K2"}, "b": {"K3"}, "c": set()}, ["K2", "K9"]) == {"a": True, "b": False, "c": False}


def test_strata_masks():
    d = pd.DataFrame({"trained_on": [True, False, False, False], "in_simulated_list": [False, True, False, True],
                      "polarity": ["positive_only", "negative_only", "both_polarities", "none"], "pubchem_only": [True, False, False, True],
                      "pm": ["0", "1-9", "100+", "0"]})
    s = cc.strata(d)
    assert s["all"].all()
    assert s["final30_never_seen"].tolist() == [False, True, True, True]
    assert s["in_simulated_list"].tolist() == [False, True, False, True]
    assert s["never_seen_in_simulated_list"].tolist() == [False, True, False, True]
    assert s["never_seen_not_in_simulated_list"].tolist() == [False, False, True, False]
    assert s["positive_only"].tolist() == [True, False, False, False] and s["both_polarities"].tolist() == [False, False, True, False]
    assert s["annotated"].tolist() == [False, True, True, False]
    assert s["pubmed_0"].tolist() == [True, False, False, True] and s["pubmed_10-99"].sum() == 0
    assert set(cc.strata(d[["pm"]])) == {"all", *(f"pubmed_{p}" for p in cc.PM)}  # a stratum needs its column
    assert set(s) <= set(cc.STRATA)


def test_paired_bootstrap_is_the_stated_resampling():
    rng = np.random.default_rng(5)
    x, y = rng.random(37), rng.random(37)
    r = cc.paired_bootstrap({"a": x, "b": y}, "a")
    idx = np.random.default_rng(0).integers(0, 37, size=(2000, 37))
    for name, v in (("a", x), ("b", y)):
        lo, hi = np.percentile(v[idx].mean(1), [2.5, 97.5])
        assert r["checkpoints"][name] == {"mean": round(v.mean(), 4), "interval": [round(lo, 4), round(hi, 4)]}
    lo, hi = np.percentile((y - x)[idx].mean(1), [2.5, 97.5])
    assert r["minus_base"] == {"b": {"mean": round((y - x).mean(), 4), "interval": [round(lo, 4), round(hi, 4)]}}
    assert cc.paired_bootstrap({"a": x, "b": y}, "a") == r  # seeded: the same every call


def test_paired_differences_of_one_checkpoint_under_two_names_are_zero():
    x = np.random.default_rng(1).random(50)
    r = cc.paired_bootstrap({"one": x, "again": x.copy()}, "one")
    assert r["minus_base"]["again"] == {"mean": 0.0, "interval": [0.0, 0.0]}
    shifted = cc.paired_bootstrap({"one": x, "shifted": x + 0.25}, "one")
    assert shifted["minus_base"]["shifted"] == {"mean": 0.25, "interval": [0.25, 0.25]}  # paired: the noise cancels
    with pytest.raises(ValueError):
        cc.paired_bootstrap({"one": x, "short": x[:-1]}, "one")


def test_compare_skips_small_strata_and_pairs_by_molecule():
    n = 12
    base = pd.DataFrame({"dataset": "d", "place_t1_twins": np.arange(1, n + 1, dtype=float), "place_t1_nolib": 1.0, "place_ranker_alone": 3.0,
                         "reachable": True, "trained_on": [True] * 2 + [False] * 10, "pubchem_only": False, "pm": "0"},
                        index=pd.Index([f"m{i}" for i in range(n)], name="case_id"))
    per = pd.concat([base.assign(checkpoint="a"), base.iloc[::-1].assign(checkpoint="b")])  # same molecules, another row order
    r = cc.compare(per, ["a", "b"], "a")["d"]
    assert set(r["tier1_board_like"]) == {"all", "final30_never_seen", "annotated", "pubmed_0"}  # 10 never seen: kept; 2 trained on: skipped
    assert r["tier1_board_like"]["all"]["molecules"] == n
    assert r["tier1_board_like"]["all"]["mrr@25"]["minus_base"]["b"] == {"mean": 0.0, "interval": [0.0, 0.0]}


def _ranked(path, rows):
    path.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=pa.schema([("molecule_id", pa.string()), ("rank", pa.int32()), ("key", pa.string()),
                                                                 ("promoted", pa.bool_())])), path / "ranked.parquet")


def test_tier1_from_swaps_only_tier_1s_order_and_cuts_it_to_the_runners_100(tmp_path):
    src, run = tmp_path / "evaluation_run", tmp_path / "this_checkpoint"
    _ranked(src / "isomer_rank_t0_nolib", [{"molecule_id": "m", "rank": 1, "key": "T0", "promoted": False}])
    _ranked(src / "isomer_rank_t0_twins", [{"molecule_id": "m", "rank": 1, "key": "LIB", "promoted": True},
                                           {"molecule_id": "m", "rank": 2, "key": "T0", "promoted": False}])
    _ranked(src / "isomer_rank_t0_noref", [{"molecule_id": "m", "rank": 1, "key": "T0", "promoted": False}])
    _ranked(src / "isomer_rank_t1_nolib", [{"molecule_id": "m", "rank": 1, "key": "OLD", "promoted": False}])
    _ranked(run / "isomer_rank_t1_nolib", [{"molecule_id": "m", "rank": i, "key": f"K{i}", "promoted": False} for i in range(1, 151)])
    original = readings.ranked
    with cc.tier1_from(run):
        o = readings.orders(src, **readings.OLD_NAMES)
    assert readings.ranked is original
    assert o["t1_nolib"]["m"] == [f"K{i}" for i in range(1, 101)]
    assert o["t1_twins"]["m"] == ["LIB"] + [f"K{i}" for i in range(1, 101)]
    assert o["t1_noref"]["m"] == o["t1_nolib"]["m"] and o["t0_nolib"]["m"] == ["T0"]
    assert readings.orders(src, **readings.OLD_NAMES)["t1_nolib"]["m"] == ["OLD"]


def test_isomer_strata_split_listed_answers_from_their_formulas():
    from pipeline.formula_to_isomer.structures import neutral_form
    ethanol, dme, propanol = "CCO", "COC", "CCCO"
    answers = pd.DataFrame({"case_id": ["a", "a", "b", "c"], "metric_key": ["K1", "K2", "K3", "K4"], "answer_smiles": [ethanol, ethanol, dme, propanol]})
    iso = {"keys": {"K2"}, "formulas": {int(neutral_form(dme).formula_key)}}  # dimethyl ether is listed: C2H6O
    cols = cc.isomer_columns(answers, iso)
    assert cols.loc["a"].tolist() == [True, True] and cols.loc["b"].tolist() == [False, True] and cols.loc["c"].tolist() == [False, False]
    s = cc.strata(cols.assign(in_isomer_list=cols.in_isomer_list, isomer_formula=cols.isomer_formula))
    assert s["in_isomer_list"].tolist() == [True, False, False] and s["isomer_formula_answer_not_listed"].tolist() == [False, True, False]
    assert s["no_isomer_formula"].tolist() == [False, False, True]
