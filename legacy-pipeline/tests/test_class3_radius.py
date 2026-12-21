"""The novelty-radius class-3 condition (benchmark/class3_radius/, results/evaluation/class3-radius/).

Synthetic fixtures: the exact condition hides nothing beyond the standard set and reproduces the channel's choice; a
smaller threshold t (a wider novelty radius) hides a superset; the post-filter keeps order; the pool-row check equals
predict.class3.channel.select when the radius hides no row. The real sample (run when the private build and the shared
inputs exist): the exact condition's relatives, candidates and P equal the standard search's.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("rdkit")

from benchmark.class3_radius.core import (BY_NAME, CONDITIONS, RADII, Condition, filter_analogues, fingerprint, fp64,  # noqa: E402
                                          generic_scaffold, hidden, reciprocal_rank, same_scaffold, select_radius, tanimoto_one)
from predict.class3.generate import Candidate  # noqa: E402

SMILES = ["OCC1OC(Oc2ccc(O)cc2)C(O)C(O)C1O", "COc1ccc(C=CC(=O)O)cc1O", "Oc1ccc(cc1)C1CC(=O)c2c(O)cc(O)cc2O1", "CCCCCCCCCC(=O)O",
          "COc1ccc(cc1)C1CC(=O)c2c(O)cc(O)cc2O1", "Oc1ccc(cc1)C1CC(=O)c2c(O)cc(OC3OC(CO)C(O)C(O)C3O)cc2O1", "c1ccc2[nH]ccc2c1",
          "CC(=O)Nc1ccccc1", "OC(=O)c1ccccc1O", "CC(C)=CCc1c(O)cc(O)cc1"]


def test_conditions_and_exact_hides_nothing():
    assert [c.name for c in CONDITIONS] == ["exact", "r0.9", "r0.8", "r0.7", "r0.6", "r0.5", "scaffold"]
    sims = np.array([1.0, 0.95, 0.5, 0.1, np.nan])
    assert not hidden(BY_NAME["exact"], sims, np.ones(5, bool)).any()
    assert BY_NAME["exact"].exact and not BY_NAME["r0.5"].exact and not BY_NAME["scaffold"].exact


def test_wider_radius_hides_a_superset():
    rng = np.random.default_rng(0)
    sims = np.r_[rng.random(500), 0.5, 0.7, 0.9, np.nan]
    same = rng.random(len(sims)) < 0.1
    prev = hidden(BY_NAME["exact"], sims, same)
    for cond in sorted(RADII, key=lambda c: -c.t):  # 0.9, 0.8, ..., 0.5: each hides a superset of the previous
        h = hidden(cond, sims, same)
        assert (h | prev).tolist() == h.tolist()
        assert h[np.nan_to_num(sims, nan=-1) >= cond.t].all() and not h[np.nan_to_num(sims, nan=-1) < cond.t].any()
        prev = h
    hs = hidden(BY_NAME["scaffold"], sims, same)
    assert hs.tolist() == same.tolist()


def test_scaffold_of_an_acyclic_answer_hides_nothing():
    assert generic_scaffold("CCCCCCCCCC(=O)O") == ""
    assert generic_scaffold("not a smiles") is None
    a = generic_scaffold(SMILES[2])
    assert a and a == generic_scaffold(SMILES[4])  # a methyl ether shares the flavanone's generic scaffold
    assert not same_scaffold("", ["", "", "C1CCCCC1"]).any()
    assert same_scaffold(a, [a, generic_scaffold(SMILES[0]), ""]).tolist() == [True, False, False]


def test_tanimoto_matches_the_analogue_scorer():
    from predict.scorers.analogue import tanimoto
    fps = np.stack([fingerprint(s) for s in SMILES])
    want = tanimoto(fps[:1], fps)[0]
    got = tanimoto_one(fp64(fps[:1])[0], fp64(fps))
    assert np.allclose(want, got) and got[0] == 1.0


def test_post_filter_keeps_order_and_depth():
    deep = {f"k{i}": (1.0 - i / 1000, 0.5, 0.5, 10.0) for i in range(300)}
    assert list(filter_analogues(deep, set(), 100)) == [f"k{i}" for i in range(100)]
    hide = {f"k{i}" for i in range(0, 300, 3)}
    f = filter_analogues(deep, hide, 100)
    assert len(f) == 100 and all(k not in hide for k in f)
    assert list(f) == [k for k in deep if k not in hide][:100]
    assert filter_analogues(dict(list(deep.items())[:30]), hide, 100) == {k: v for k, v in list(deep.items())[:30] if k not in hide}


def _cands():
    out = []
    for i, s in enumerate(SMILES):
        c = Candidate(s, 100.0 + i, key=f"KEY{i}", inchikey14=f"IK{i}")
        out.append((c, 0.9 - 0.05 * i))
    return out


def test_exact_choice_is_the_channels_select():
    from predict.class3.channel import select
    scored = _cands()
    rows_plain = {"KEY0": [100.0], "IK2": [102.0], "KEY3": [500.0], "KEY4": [104.0], "KEY6": [106.00001]}
    rows_radius = {k: [(m, j) for j, m in enumerate(v)] for k, v in rows_plain.items()}
    for forbidden in (frozenset(), frozenset({"KEY4"}), frozenset({"KEY0", "IK2"})):
        for thr, n in ((0.02, 3), (0.5, 5), (0.7, 2)):
            want = [c.smiles for c in select(scored, thr, n, rows_plain, forbidden)]
            got = [c.smiles for c in select_radius(scored, thr, n, rows_radius, forbidden, None)]
            assert got == want
    # the radius hides KEY0's row: the candidate is no longer the pool's and the channel may take it
    got = [c.key for c in select_radius(scored, 0.02, 3, rows_radius, frozenset(), lambda r: True)]
    assert got[0] == "KEY0"
    plain = [c.key for c in select_radius(scored, 0.02, 3, rows_radius, frozenset(), lambda r: False)]
    assert "KEY0" not in plain


def test_reciprocal_rank():
    acc = [("A", "C8"), ("B", "C8")]
    assert reciprocal_rank([("X", "C8"), ("A", "C8")], acc, (2, 5, 10)) == (0.2, 5)
    assert reciprocal_rank([("A", "C9")], acc, (2, 5, 10)) == (0.0, 0)
    assert reciprocal_rank([(None, "C8"), ("B", "C8")], acc, (2, 5, 10)) == (0.2, 5)
    assert reciprocal_rank([], acc, (2,)) == (0.0, 0)


# ---------------------------------------------------------------------------------------------- the real sample

def _real_inputs() -> bool:
    from benchmark.class3_radius import BUILD, inp
    need = [BUILD / "analogues_deep.parquet", BUILD / "library.parquet", inp("build/clean/combined.parquet"), inp("build/benchmark/tier1_queries.parquet"),
            ROOT / "build" / "ranker" / "checkpoints" / "final" / "best.pt", ROOT / "build" / "ranker" / "pool_A.parquet"]
    return all(Path(p).exists() for p in need)


@pytest.mark.skipif(not _real_inputs(), reason="the private build/radius and the shared inputs are not here")
def test_real_sample_exact_reproduces_the_standard_condition():
    """Six dev molecules: the standard search (N_ANALOGUES 100, class-3 mask) against the deep list filtered by the exact
    condition: the same analogues, relatives, candidates and P; and a wider radius hides a superset of library keys."""
    import pandas as pd
    import predict.scorers.analogue as AN
    from benchmark import COMBINED
    from benchmark.baselines import raw_query_rows
    from benchmark.class3_radius.dump import deep_lists, hidden_library_keys
    from benchmark.class3_radius.structures import Library as Structs, answers_t1
    from benchmark.conditions import library_mask
    from predict.class3.channel import FEATURES, ChannelModel, relatives_of
    from predict.scorers import Context, MoleculeInput
    from predict.search import Library
    from rankers.class3 import table as T
    from rankers.class3.common import candidates_of
    ans = answers_t1()
    deep = deep_lists()
    ids = [m for m in ans["molecule_id"] if len(deep.get(m, {})) >= 150][:: 211][:6]
    lib = Library(COMBINED)
    rows_of = raw_query_rows(1)
    visible = library_mask(lib.molecule_key, lib.observation_key, 1, "class3")
    ctx = Context("benchmark", library=lib, index=None, visible=visible, processes=len(os.sched_getaffinity(0)), log=lambda *a: None, key=(1, "class3", "test"))
    assert AN.N_ANALOGUES == 100
    std = AN.SCORER.find([MoleculeInput(m, rows_of[m], [], []) for m in ids], ctx)
    exact = BY_NAME["exact"]
    T._init(T.RELATIVES, T.MAX_CANDIDATES, T.PAIRS)
    smiles_of = T._W["smiles"].get
    model = ChannelModel.read(ROOT / "predict" / "class3" / "channel_c3.json")
    a = ans.set_index("molecule_id")
    structs = Structs()
    for m in ids:
        post = filter_analogues(deep[m], hidden_library_keys(exact, a.at[m, "fp"], a.at[m, "scaffold"], structs))
        assert list(post.items()) == list(std[m].items())
        assert relatives_of(post, smiles_of) == relatives_of(std[m], smiles_of)
        out = []
        for an in (std[m], post):
            mid, smi, masses, provs, X, lab, _, _ = T._work((m, an, 0.0 + float(a.at[m, "exact_mass"]), rows_of[m], len(rows_of[m]), None))
            df = pd.DataFrame(X, columns=list(FEATURES)).assign(smiles=smi, mass=masses, provenance=[__import__("json").dumps(p) for p in provs])
            p = model.proba(df[list(FEATURES)].to_numpy(np.float64), candidates_of(df)) if len(df) else np.zeros(0)
            out.append((smi, np.nan_to_num(X, nan=-9.0), p))
        assert out[0][0] == out[1][0] and np.array_equal(out[0][1], out[1][1]) and np.array_equal(out[0][2], out[1][2])
        prev = set()
        for t in (0.9, 0.8, 0.7, 0.6, 0.5):
            h = hidden_library_keys(Condition(f"r{t}", t), a.at[m, "fp"], a.at[m, "scaffold"], structs)
            assert prev <= h
            prev = h


# ------------------------------------------------------------------------------------------------ the calibration

def test_bins_and_merge():
    from benchmark.class3_radius.calibrate import merged_bins
    from benchmark.class3_radius.novelty import bin_of, distribution
    assert bin_of([0.0, 0.29, 0.3, 0.5, 0.69, 0.7, 0.849, 0.85, 1.0, np.nan]).tolist() == [0, 0, 1, 2, 2, 3, 3, 4, 4, -1]
    assert merged_bins(np.array([3, 50, 40, 10, 30])).tolist() == [0, 0, 1, 2, 2]
    assert merged_bins(np.array([30, 30, 30, 30, 5])).tolist() == [0, 1, 2, 3, 3]
    assert merged_bins(np.array([1, 1, 1, 1, 1])).tolist() == [0, 0, 0, 0, 0]
    d = distribution([0.1, 0.4, 0.6, 0.6, np.nan])
    assert d["n"] == 4 and d["[0.5, 0.7)"] == 0.5 and d["median"] == 0.5


def test_post_stratification_reweights_within_bin_means():
    import pandas as pd
    from benchmark.class3_radius.calibrate import Strata, calibrated, cell_table
    rows = []
    for i in range(200):  # bin 2 molecules read 0.5 half the time, bin 4 molecules always 0.5, bin 1 never
        for b, rr in ((1, 0.0), (2, 0.5 * (i % 2)), (4, 0.5)):
            rows.append((f"m{i}", b, rr))
    obs = pd.DataFrame(rows, columns=["molecule_id", "bin", "rr"])
    st = Strata(cell_table(obs), np.array(sorted(obs["molecule_id"].unique())))
    m, s, n = st.means()
    assert st.merge.tolist() == [0, 0, 1, 2, 2]  # the empty bins 0 and 3 join their neighbours
    assert np.allclose(m, [0.0, 0.25, 0.5]) and n.tolist() == [200, 200, 200]
    ref = np.r_[np.full(30, 0.9), np.full(70, 0.4)]  # 30 % in [0.85, 1], 70 % in [0.3, 0.5)
    c = calibrated(st, ref, boot=50)
    assert abs(c["mrr"] - (0.3 * 0.5 + 0.7 * 0.0)) < 1e-9 and c["ci95"][0] <= c["mrr"] <= c["ci95"][1]
