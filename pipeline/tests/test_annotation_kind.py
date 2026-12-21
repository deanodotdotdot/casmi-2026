"""The annotated class's share divided by the kind of annotation (pipeline/isomer_rank/annotation_kind.py) and the set
that weighs it, ranker-glacier-fragments-analogues-npflag: the flag, the division that keeps each class's share, and
the set written from its record with every other number the default set's."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline.isomer_rank import annotation_kind as AK
from pipeline.isomer_rank import score as S
from pipeline.isomer_rank import weights as W

REFIT = "ranker-glacier-fragments-analogues"  # the default until 18 November 2026: the set these sets were fitted beside
SHIPPED_DEFAULT = "ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"  # the default since 21 November 2026 (public board 0.425)

ROOT = Path(__file__).resolve().parents[2]
NEW_SET = "ranker-glacier-fragments-analogues-npflag"
QUIET = {"log": lambda *a: None}


def test_the_flag_and_the_division_keep_each_class_s_share():
    """in_coconut or in_taxonomy, a null flag False; inside the annotated class a flagged candidate gets exp(w) times
    the share of one without the flag; each class keeps its share exactly; the PubChem-only class is divided equally as
    before; w = 0 is the default's prior."""
    col = {"in_coconut": np.array([True, None, False, False, True, False], object), "in_taxonomy": np.array([False, True, None, False, False, False], object)}
    fl = AK.flagged(col)
    assert fl.tolist() == [True, True, False, False, True, False]
    mol = np.array([0, 0, 0, 0, 1, 1])
    ann = np.array([True, True, True, False, True, False])
    w = np.log(30)
    sp = AK.spread(ann, fl, w)
    assert np.allclose(sp, [30, 30, 1, 1, 30, 1])
    p = S.prior(ann, mol, np.zeros(6), np.zeros(6), 0.0, 1 / 3, 2, spread=sp)
    for m in (0, 1):
        assert np.isclose(np.exp(p[(mol == m) & ann]).sum(), 2 / 3) and np.isclose(np.exp(p[(mol == m) & ~ann]).sum(), 1 / 3)
    assert np.isclose(p[0] - p[2], w) and np.isclose(p[0], p[1])
    flat = S.prior(ann, mol, np.zeros(6), np.zeros(6), 0.0, 1 / 3, 2)
    assert np.allclose(p[~ann], flat[~ann])
    assert np.allclose(S.prior(ann, mol, np.zeros(6), np.zeros(6), 0.0, 1 / 3, 2, spread=AK.spread(ann, fl, 0.0)), flat)
    with pytest.raises(ValueError):
        AK.spread(ann, fl, np.inf)


def test_the_npflag_set_is_the_default_set_and_its_record_s_weight():
    """The set holds the default set's block entry for entry and npflag, the record's chosen cap (log 30), after the
    shortlist; it computes the default's scorers and npflag; the default set computes no npflag."""
    from pipeline.isomer_rank import combiner as CB
    rec = json.loads((ROOT / "pipeline/results/isomer_rank/annotated_subclass.json").read_text())
    ch = rec["choice"]
    assert ch["chosen"] == "npf|cap30|flat" and ch["form"] == "after the shortlist" and rec["external"]["variant"] == ch["chosen"]
    new = json.loads(W.set_file(NEW_SET).read_text())
    base = json.loads(W.set_file(REFIT).read_text())
    assert {k: v for k, v in new.items() if k not in ("provenance", "npflag", "npflag_before_shortlist")} == {k: v for k, v in base.items() if k != "provenance"}
    assert new["npflag"] == pytest.approx(np.log(30), abs=1e-12) and new["npflag_before_shortlist"] is False
    assert all(abs(x - new["npflag"]) < 1e-3 for x in rec["development"]["variants"][ch["chosen"]]["weights_all_folds"])
    cfg = CB.configure(NEW_SET, ["m1"], 1 / 3, **QUIET)
    default = CB.configure(REFIT, ["m1"], 1 / 3, **QUIET)
    assert cfg.scorers == default.scorers + ("npflag",) and "npflag" not in default.scorers
    assert cfg.info["npflag_before_shortlist"] is False and cfg.weights["npflag"] == new["npflag"]
    assert W.DEFAULT == SHIPPED_DEFAULT


def test_a_weights_file_may_not_name_npflag(tmp_path):
    from pipeline.isomer_rank import combiner as CB
    pd.DataFrame({"molecule_id": ["m1"], "a": 1.0, "lambda": 0.1, "b": 2.0, "q": 1 / 3, "npflag": 1.0}).to_parquet(tmp_path / "w.parquet", index=False)
    with pytest.raises(ValueError, match="shipped set's"):
        CB.configure(tmp_path / "w.parquet", ["m1"], 1 / 3, **QUIET)


def test_the_obtainable_column_and_its_set(tmp_path):
    """The table's keys mark the obtainable candidates; the two spreads multiply inside the annotated class and the
    classes keep their shares; the set -npflag-obtainable is -npflag's block and npobt = log 3 from the record."""
    import pyarrow as pa

    from pipeline.isomer_rank import combiner as CB
    pd.DataFrame({"key": ["BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"]}).to_parquet(tmp_path / "t.parquet", index=False)
    keys = pa.array(["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC", "DDDDDDDDDDDDDD"])
    ob = AK.obtainable(keys, tmp_path / "t.parquet")
    assert ob.tolist() == [False, True, True, False] and AK.obtainable(["CCCCCCCCCCCCCC"], tmp_path / "t.parquet").tolist() == [True]
    ann = np.array([True, True, True, False])
    fl = np.array([True, True, False, False])
    mol = np.zeros(4, int)
    sp = AK.spread(ann, fl, np.log(30)) * AK.spread(ann, ob, np.log(3))
    assert np.allclose(sp, [30, 90, 3, 1])
    p = S.prior(ann, mol, np.zeros(4), np.zeros(4), 0.0, 1 / 3, 1, spread=sp)
    assert np.isclose(np.exp(p[ann]).sum(), 2 / 3) and np.isclose(np.exp(p[~ann]).sum(), 1 / 3)
    rec = json.loads((ROOT / "pipeline/results/isomer_rank/coconut_fields.json").read_text())
    assert rec["last_reading"]["external"]["columns"] == ["coll2_and_obtainable"]
    new = json.loads(W.set_file(f"{NEW_SET}-obtainable").read_text())
    base = json.loads(W.set_file(NEW_SET).read_text())
    assert {k: v for k, v in new.items() if k not in ("provenance", "npobt")} == {k: v for k, v in base.items() if k != "provenance"}
    assert new["npobt"] == pytest.approx(np.log(3), abs=1e-12)
    cfg = CB.configure(f"{NEW_SET}-obtainable", ["m1"], 1 / 3, **QUIET)
    assert cfg.scorers == CB.configure(NEW_SET, ["m1"], 1 / 3, **QUIET).scorers + ("npobt",) and cfg.info["npflag_before_shortlist"] is False
