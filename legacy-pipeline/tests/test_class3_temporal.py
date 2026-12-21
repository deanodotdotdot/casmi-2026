"""benchmark/class3_temporal: the panel's rule pieces, the views, the diagnostics' kernel and the read's statistics, on
hand-made inputs (no pool, library or network)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from benchmark.class3_temporal import panel as P
from benchmark.class3_temporal import read as R
from benchmark.class3_temporal.views import View


def test_pick_queries_prefers_timstof_then_round_robin_over_adducts():
    g = pd.DataFrame({
        "observation_key": ["o1", "o2", "o3", "o4", "o5", "o6"],
        "instrument_class": ["Orbitrap", "timsTOF", "timsTOF", "timsTOF", "QTOF", "Orbitrap"],
        "adduct": ["[M+H]+", "[M+Na]+", "[M+H]+", "[M+H]+", "[M-H]-", "[M+H]+"],
    })
    # timsTOF first: [M+H]+ (o3, o4) and [M+Na]+ (o2) round robin in TEST_ADDUCTS order, then the others
    assert P.pick_queries(g) == ["o3", "o2", "o4", "o1", "o5", "o6"]
    assert P.pick_queries(g, 2) == ["o3", "o2"]


def test_split_groups_keeps_groups_whole_and_is_seeded():
    keys = [f"k{i}" for i in range(100)]
    groups = [f"g{i // 4}" for i in range(100)]
    s = P.split_groups(keys, groups)
    assert s == P.split_groups(keys, groups)
    by = {}
    for k, g in zip(keys, groups):
        by.setdefault(g, set()).add(s[k])
    assert all(len(v) == 1 for v in by.values())
    n_dev = sum(v == "dev" for v in s.values())
    assert 70 <= n_dev <= 74


def test_generic_scaffold():
    assert P.generic_scaffold("CCCCCC(=O)O") == ""
    assert P.generic_scaffold("not a smiles") is None
    # stereochemistry and atom types do not matter
    assert P.generic_scaffold("O[C@H]1CCNCC1") == P.generic_scaffold("OC1CCOCC1") == "C1CCCCC1"


def test_alias_work_finds_tautomers_and_stereo_drawings_only():
    key = "keto"
    rows = [
        ("enol", "CC(O)=CC(=O)C", 5, False, "B"),  # a tautomer under its own key: an alias
        ("keto", "CC(=O)CC(=O)C", 1, False, "A"),  # the molecule's own row: skipped
        ("other", "CCC(=O)C(=O)C", 7, False, "B"),  # an isomer: not an alias
    ]
    k, out, n, matched = P._alias_work((key, "CC(=O)CC(=O)C", rows))
    assert k == key and n == 3
    assert [a[0] for a in out] == ["enol"] and out[0][1] == 5
    # a stereo drawing of a flat answer is hashed without its stereochemistry
    k, out, _, _ = P._alias_work(("x", "CC(O)CC(N)=O", [("y", "C[C@H](O)C=C(N)O", 3, False, "B")]))
    assert [a[0] for a in out] == ["y"]


def test_deposition_cid_and_eligibility():
    c = pd.DataFrame({"molecule_key": ["a", "b", "c", "d", "e"], "cid": [200, 200, 200, 50, 200]})
    conn = {"a": {"min_cid": 150}, "b": {"min_cid": 90}, "c": {"min_cid": None}}
    assert P.deposition_cids(c, conn).tolist() == [150, 90, 200, 50, 200]
    aliases = {"c": [["al", 80, False, "B"]], "e": [["al2", 120, False, "B"]]}
    e = P.eligible(c, 100, conn, aliases, final_keys={"e"})
    assert e["excluded"].tolist() == ["", "earlier same-connectivity CID", "alias created by T or in COCONUT", "pool CID <= T", "final slice"]


def test_views_hide_what_the_rule_says():
    v = View("asof", frozenset({"p", "sib"}), frozenset({"p", "alias"}), T=100, pool_cid_exempt=frozenset({"old"}))
    keys = ["p", "alias", "late", "late_coconut", "early", "old", "nodb"]
    cid = [150, 90, 101, 120, 99, 130, -1]
    coco = [False, False, False, True, False, False, False]
    assert v.pool_hidden(keys, cid, coco).tolist() == [True, True, True, False, False, False, False]
    assert v.library_visible(["p", "sib", "x"]).tolist() == [False, False, True]
    exact = View("exact", frozenset({"p"}), frozenset({"p", "alias"}))
    assert exact.pool_hidden(keys, cid, coco).tolist() == [True, True, False, False, False, False, False]
    assert exact.forbidden == frozenset({"p", "alias"})


def test_max_tanimoto_matches_a_reference():
    from benchmark.class3_temporal.novelty import max_tanimoto
    rng = np.random.default_rng(0)
    Q = rng.integers(0, 2**63, (5, 32), dtype=np.uint64) & rng.integers(0, 2**63, (5, 32), dtype=np.uint64)
    B = rng.integers(0, 2**63, (40, 32), dtype=np.uint64) & rng.integers(0, 2**63, (40, 32), dtype=np.uint64)
    vis = rng.random(40) > 0.3
    best, arg = max_tanimoto(Q, B, vis)

    def bits(x):
        return np.unpackbits(x.view(np.uint8)).astype(bool)
    for i in range(5):
        a = bits(Q[i])
        t = np.array([(a & bits(B[j])).sum() / (a | bits(B[j])).sum() for j in range(40)])
        t[~vis] = -1
        assert best[i] == pytest.approx(t.max())
        assert vis[arg[i]] and t[arg[i]] == pytest.approx(t.max())


def test_cluster_boot_and_power():
    v = np.r_[np.ones(10), np.zeros(30)]
    g = np.arange(40)
    m, lo, hi = R.cluster_boot(v, g, n=500)
    assert m == 0.25 and lo < 0.25 < hi
    # one cluster holding every 1: the interval widens
    g2 = np.r_[np.zeros(10), np.arange(1, 31)]
    _, lo2, hi2 = R.cluster_boot(v, g2, n=500)
    assert hi2 - lo2 > hi - lo
    p = R.power(0.2, 1.0, 0.03)
    assert p["n_one_sample"] == int(np.ceil(((1.959964 + 0.841621) * 0.2 / 0.03) ** 2))
    assert p["n_two_channels"] > p["n_one_sample"]


def test_max_tanimoto_skips_each_querys_own_rows():
    from benchmark.class3_temporal.novelty import max_tanimoto, skip_rows
    B = np.zeros((4, 32), np.uint64)
    B[0, 0], B[1, 0], B[2, 0], B[3, 0] = 0b1111, 0b0111, 0b0011, 0b1111
    Q = B[[0, 2]].copy()
    vis = np.array([True, True, True, False])
    best, arg = max_tanimoto(Q, B, vis)
    assert arg.tolist() == [0, 2] and best.tolist() == [1.0, 1.0]
    skip = skip_rows([frozenset({"a"}), frozenset({"c", "zz"})], {"a": 0, "b": 1, "c": 2, "d": 3})
    assert skip.tolist() == [[0], [2]]
    best, arg = max_tanimoto(Q, B, vis, skip)
    assert arg.tolist() == [1, 1] and best == pytest.approx([0.75, 2 / 3])
