"""The merge experiments' list rules on hand-made feature tables (benchmark/merge_experiments.py): each rule's order
(a hit also in the window appears once, the cut at 25, a molecule with no candidate), the binned calibration, the
fusion score, the mix arithmetic, the paired difference, formula hedging; and the ranker adapter's lazy torch import."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from benchmark.merge_experiments import (CONDITIONS, Table, calibration_weights, first_answer, fit_r5, hedged_rank, mix_values, mrr_of, paired, positions,
                                         probability, rr_from_rank, rule_order)
from benchmark.run import MIXES

ROOT = Path(__file__).resolve().parent.parent


def make_table(rows: list[dict], n_mol: int, tier: int = 2, margins=None) -> Table:
    """rows: dicts with mol, key and any of in_window, hit, cos, lib_rank, r_rank, r_mean, is_answer, visible, comp."""
    rows = sorted(rows, key=lambda r: (r["mol"], r["key"]))
    col = lambda name, default: np.array([r.get(name, default) for r in rows])  # noqa: E731
    in_window = col("in_window", False).astype(bool)
    margin_mol = np.array(margins if margins is not None else [np.nan] * n_mol, float)
    mol = col("mol", 0).astype(np.int64)
    aiw = np.zeros(n_mol, bool)
    aiw[mol[in_window & col("is_answer", False).astype(bool)]] = True
    wsize = np.bincount(mol[in_window], minlength=n_mol)
    return Table(tier=tier, condition="class2", n_mol=n_mol, molecule_ids=np.array([f"m{i}" for i in range(n_mol)], dtype=object), mol=mol,
                 key=col("key", 0).astype(np.int64), in_window=in_window, hit=col("hit", False).astype(bool), visible=col("visible", False).astype(bool),
                 is_answer=col("is_answer", False).astype(bool), cos=col("cos", 0.0).astype(float), sum_cos=col("cos", 0.0).astype(float),
                 n_rows=col("n_rows", 1).astype(np.int64), n_match=col("n_match", 1).astype(np.int64), n_q=col("n_q", 1).astype(np.int64),
                 lib_rank=col("lib_rank", 0).astype(np.int64), r_rank=col("r_rank", 0).astype(np.int64), r_mean=col("r_mean", np.nan).astype(float),
                 r_max=col("r_mean", np.nan).astype(float), margin=margin_mol[mol], window_size=wsize[mol], comp=col("comp", 0).astype(np.int64),
                 window_index=col("r_rank", 0).astype(np.int64) - 1, mol_slice=np.array(["np"] * n_mol, dtype=object),
                 mol_ion_modes=np.array(["positive"] * n_mol, dtype=object), mol_n_adducts=np.ones(n_mol, int), mol_linked=np.zeros(n_mol, bool),
                 mol_margin=margin_mol, mol_window_size=wsize, mol_aiw=aiw, mol_aiw_key=aiw, mol_confident=np.zeros(n_mol, bool), mol_best=np.zeros(n_mol))


def order_of(t: Table, keys: tuple, mol: int) -> list[int]:
    pos = positions(t, keys)
    rows = [i for i in range(len(t.mol)) if t.mol[i] == mol and pos[i] > 0]
    return [int(t.key[i]) for i in sorted(rows, key=lambda i: pos[i])]


@pytest.fixture
def one():
    """Molecule 0: window candidates 10 (rank 1), 11 (rank 2), 12 (rank 3); hits 20 (cos 0.9, not in window), 11 (cos 0.8,
    in the window at rank 2), 21 (cos 0.4, not in window). Molecule 1 has no candidate at all."""
    rows = [dict(mol=0, key=10, in_window=True, r_rank=1, r_mean=0.5),
            dict(mol=0, key=11, in_window=True, r_rank=2, r_mean=0.4, hit=True, cos=0.8, lib_rank=2),
            dict(mol=0, key=12, in_window=True, r_rank=3, r_mean=0.3),
            dict(mol=0, key=20, hit=True, cos=0.9, lib_rank=1),
            dict(mol=0, key=21, hit=True, cos=0.4, lib_rank=3, is_answer=True)]
    return make_table(rows, n_mol=2, margins=[0.1, np.nan])


def test_r0_is_the_window_alone(one):
    assert order_of(one, rule_order(one, "R0"), 0) == [10, 11, 12]


def test_r1_promotes_hits_once_and_keeps_the_rest(one):
    # cutoff 0.7: hits 20 and 11 first by cosine; 11 is not repeated in the window part; 21 after the window
    assert order_of(one, rule_order(one, "R1", c=0.7), 0) == [20, 11, 10, 12, 21]
    # cutoff 0.85: only 20 first; 11 keeps its window position (better than the tail)
    assert order_of(one, rule_order(one, "R1", c=0.85), 0) == [20, 10, 11, 12, 21]
    # nothing promoted: the window, then every hit outside it in cosine order
    assert order_of(one, rule_order(one, "R1", c=0.95), 0) == [10, 11, 12, 20, 21]
    r = mrr_of(one, rule_order(one, "R1", c=0.7))
    assert r["rr"].tolist() == [1 / 5, 0.0]  # the empty molecule scores 0 and counts in the mean
    assert r["mrr"] == pytest.approx(0.1)


def test_r2_needs_the_ranker_to_agree(one):
    # 20 is not in the window: never promoted by R2; 11 at ranker rank 2
    assert order_of(one, rule_order(one, "R2", c=0.7, k=1), 0) == [10, 11, 12, 20, 21]
    assert order_of(one, rule_order(one, "R2", c=0.7, k=3), 0) == [11, 10, 12, 20, 21]
    assert order_of(one, rule_order(one, "R2", c=0.7, k="window"), 0) == [11, 10, 12, 20, 21]
    # margin variant: an unsure window (margin 0.1 < 0.2) also promotes hits above the second cutoff
    assert order_of(one, rule_order(one, "R2m", c=0.95, k=1, m=0.2, c2=0.5), 0) == [20, 11, 10, 12, 21]
    assert order_of(one, rule_order(one, "R2m", c=0.95, k=1, m=0.05, c2=0.5), 0) == [10, 11, 12, 20, 21]


def test_r3_insertion_ladder(one):
    # a slot is the number of ranker candidates ahead of the hit: 20 (0.9 >= a) before the ranker's top 1; 11 (0.8 >= b)
    # after the ranker's top 1 (and behind 20); 21 (0.4 < c) after the ranker's top 10, here the end
    assert order_of(one, rule_order(one, "R3", a=0.85, b=0.75, c=0.6), 0) == [20, 10, 11, 12, 21]
    assert order_of(one, rule_order(one, "R3", a=0.75, b=0.7, c=0.6), 0) == [20, 11, 10, 12, 21]
    # 20 at rank 4 (behind the ranker's top 3); 11 keeps its better window position 2
    assert order_of(one, rule_order(one, "R3", a=0.95, b=0.92, c=0.85), 0) == [10, 11, 12, 20, 21]
    # the variant inserts only hits the ranker has within 25: 20 and 21 go after the window
    assert order_of(one, rule_order(one, "R3", a=0.75, b=0.6, c=0.5, variant=True), 0) == [11, 10, 12, 20, 21]


def test_r3_inserts_inside_a_long_window():
    rows = [dict(mol=0, key=100 + r, in_window=True, r_rank=r, r_mean=1 - r / 100) for r in range(1, 31)]
    rows += [dict(mol=0, key=1, hit=True, cos=0.62, lib_rank=1), dict(mol=0, key=2, hit=True, cos=0.3, lib_rank=2)]
    t = make_table(rows, n_mol=1)
    o = order_of(t, rule_order(t, "R3", a=0.9, b=0.8, c=0.6), 0)
    assert o.index(1) == 3  # rank 4: behind the ranker's top 3
    assert o.index(2) == 11  # after the ranker's top 10 (one inserted hit ahead of it)
    o = order_of(t, rule_order(t, "R3", a=0.9, b=0.8, c=0.6, after=None), 0)
    assert o[-1] == 2  # "never": the hit below the last threshold goes after the window


def test_cut_at_25():
    rows = [dict(mol=0, key=r, in_window=True, r_rank=r, r_mean=1 - r / 100, is_answer=(r == 25)) for r in range(1, 41)]
    rows += [dict(mol=1, key=r, in_window=True, r_rank=r, r_mean=1 - r / 100, is_answer=(r == 26)) for r in range(1, 41)]
    t = make_table(rows, n_mol=2)
    rank = first_answer(t, positions(t, rule_order(t, "R0")))
    assert rank.tolist() == [25, 0]
    assert rr_from_rank(rank).tolist() == [pytest.approx(1 / 25), 0.0]


def test_fusion_score():
    # one molecule: A a hit (lib rank 1) at ranker rank 3, B a window candidate at rank 1, C a hit (lib rank 2) outside
    rows = [dict(mol=0, key=1, hit=True, cos=0.9, lib_rank=1, in_window=True, r_rank=3, r_mean=0.1),
            dict(mol=0, key=2, in_window=True, r_rank=1, r_mean=0.5),
            dict(mol=0, key=3, hit=True, cos=0.5, lib_rank=2),
            dict(mol=0, key=4, in_window=True, r_rank=2, r_mean=0.3)]
    t = make_table(rows, n_mol=1)
    w, k0 = 2.0, 1
    score = {1: w / 2 + 1 / 4, 2: w / 27 + 1 / 2, 3: w / 3 + 1 / 27, 4: w / 27 + 1 / 3}
    keys = rule_order(t, "R4", w=w, k0=k0)
    assert np.allclose(-keys[0], [score[int(k)] for k in t.key])
    assert order_of(t, keys, 0) == sorted(score, key=lambda k: -score[k])


def tiny_tables():
    """Five conditions over two molecules for the calibration: under class 1 the hit of cosine 0.95 (ranker rank 1) is
    the answer for molecule 0 and wrong for molecule 1; under class 2 the same hits are always wrong."""
    out = {}
    for c in CONDITIONS:
        rows = []
        for m in (0, 1):
            right = c != "class2" and m == 0
            rows += [dict(mol=m, key=1, hit=True, cos=0.95, lib_rank=1, in_window=True, r_rank=1, r_mean=0.9, is_answer=right),
                     dict(mol=m, key=2, in_window=True, r_rank=2, r_mean=0.5, is_answer=(not right and m == 0)),
                     dict(mol=m, key=3, in_window=True, r_rank=3, r_mean=0.1)]
        out[c] = make_table(rows, n_mol=2, margins=[0.4, 0.4])
    return out


def test_calibration_weights():
    tabs = tiny_tables()
    w = calibration_weights(tabs, 2.0)
    assert w["class2"] / w["class1"] == pytest.approx(8.0)  # class 2 twice class 1 in all, class 1 split over four conditions
    n = {c: int(tabs[c].hit.sum()) for c in CONDITIONS}
    assert sum(w[c] * n[c] for c in CONDITIONS) / sum(n.values()) == pytest.approx(1.0)


def test_binned_calibration_on_a_tiny_table():
    tabs = tiny_tables()
    for ratio in (1.0, 2.0):
        model = fit_r5(tabs, ratio)
        ph = np.asarray(model["p_hit"])
        # the only hit cell: cosine bin of 0.95 (index 1 + 9), agreement bin "rank 1" (0); answers: class 1 molecule 0 only
        w1, w2 = 1.0 / 4, ratio
        expected = (4 * w1 * 1) / (4 * w1 * 2 + w2 * 2)
        assert ph[10, 0] == pytest.approx(expected)
        # p_window from class 2: rank 1 never the answer (0 of 2), rank 2 the answer for molecule 0 (1 of 2)
        pw = np.asarray(model["p_window"])
        assert pw[0].max() == pytest.approx(0.0) and pw[1].max() == pytest.approx(0.5)
        t = tabs["class1"]
        p = probability(t, model)
        # the hit in the window gets the larger of its two probabilities; the others their window share
        assert p[(t.mol == 0) & (t.key == 1)][0] == pytest.approx(max(expected, 0.0))
        assert p[(t.mol == 0) & (t.key == 2)][0] == pytest.approx(0.5)
    # the demotion multiplies the window probability of visible candidates whose cosine is below x
    t = tabs["class2"].copy(visible=np.ones(len(tabs["class2"].mol), bool))
    p = probability(t, fit_r5(tabs, 1.0), demote=(0.5, 0.1))
    assert p[(t.mol == 0) & (t.key == 2)][0] == pytest.approx(0.05)


def test_smoothing_backs_off_to_the_parent():
    tabs = tiny_tables()
    ph = np.asarray(fit_r5(tabs, 1.0)["p_hit"])
    # an empty cell takes its cosine bin's share; an empty cosine bin the overall share
    assert ph[10, 3] == pytest.approx(ph[10, 0])
    assert ph[2, 0] == pytest.approx(ph[10, 0])


def test_mix_arithmetic():
    rr = {"class1": np.array([1.0, 0.5]), "class2": np.array([0.0, 0.25])}
    assert mix_values(rr, "mostly new (20/40/40)").tolist() == pytest.approx([0.2, 0.2])
    assert mix_values(rr, "even").tolist() == pytest.approx([1 / 3, 0.25])
    w1, w2, w3 = MIXES["classes 1 and 2 only (60/40/0)"]
    assert mix_values(rr, "classes 1 and 2 only (60/40/0)").mean() == pytest.approx(w1 * 0.75 + w2 * 0.125)


def test_paired_difference_against_hand_computed_values():
    a, b = np.array([1.0, 0.5, 0.0, 0.25]), np.array([0.5, 0.5, 0.25, 0.0])
    d = paired(a, b, np.array(["a", "b", "c", "d"], dtype=object))
    assert d["n"] == 4
    assert d["difference"] == pytest.approx(0.125, abs=1e-4)
    assert d["ci95"][0] <= 0.125 <= d["ci95"][1]
    same = paired(a, a, np.array(["a", "b", "c", "d"], dtype=object))
    assert same["difference"] == 0 and same["share_positive"] == 0


def test_formula_hedging():
    # window: compositions 0,0,0,0 then 1 (the answer, ranker rank 5) and 2; hedging at k=2 inserts 1 and 2 after the 2nd guess
    comps = [0, 0, 0, 0, 1, 2]
    rows = [dict(mol=0, key=r, in_window=True, r_rank=r, r_mean=1 - r / 10, comp=comps[r - 1], is_answer=(r == 5)) for r in range(1, 7)]
    t = make_table(rows, n_mol=1)
    keys = rule_order(t, "R0")
    assert first_answer(t, positions(t, keys)).tolist() == [5]
    assert hedged_rank(t, keys, 2).tolist() == [3]
    assert hedged_rank(t, keys, 4).tolist() == [5]
    assert hedged_rank(t, keys, 5).tolist() == [5]  # the leading composition never reaches 5 guesses: no change


def test_ranker_adapter_imports_torch_lazily():
    code = "import sys; import predict.ranker, predict.methods; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_sweep_helpers():
    from benchmark.merge_sweeps import Grid, mix_weights_for_ratio, with_library_score
    assert mix_weights_for_ratio(2.0) == pytest.approx((1 / 3, 2 / 3))  # proportional to 20/40/40's (0.2, 0.4)
    tabs = tiny_tables()
    # the library score as the best times the matching share: here 1 spectrum of 1, so the score and the cosine order stay
    t = with_library_score(tabs, "best_x_share")["class1"]
    assert np.allclose(t.cos[t.hit], tabs["class1"].cos[tabs["class1"].hit]) and (t.lib_rank[t.hit] == 1).all()
    # a grid choice with molecule weights: the hit (cosine 0.95, ranker rank 3) is the answer of molecule 0 under class 1
    # and wrong for molecule 1, whose answer is the ranker's top candidate; promoting it (c 0.9) helps molecule 0 only
    tabs = {}
    for c in CONDITIONS:
        rows = []
        for m in (0, 1):
            right = c != "class2" and m == 0
            rows += [dict(mol=m, key=1, in_window=True, r_rank=1, r_mean=0.9, is_answer=(m == 1)),
                     dict(mol=m, key=2, in_window=True, r_rank=2, r_mean=0.5),
                     dict(mol=m, key=3, hit=True, cos=0.95, lib_rank=1, in_window=True, r_rank=3, r_mean=0.1, is_answer=right)]
        tabs[c] = make_table(rows, n_mol=2)
    g = Grid(tabs, "R1", [{"c": 0.99}, {"c": 0.9}])
    assert g.choose((1.0, 0.0), mol_weight=np.array([1.0, 0.0]))[0] == {"c": 0.9}
    assert g.choose((1.0, 0.0), mol_weight=np.array([0.0, 1.0]))[0] == {"c": 0.99}
    assert g.choose((0.0, 1.0))[0] == {"c": 0.99}
