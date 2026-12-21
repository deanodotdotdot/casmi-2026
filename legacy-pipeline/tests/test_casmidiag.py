"""rankers/casmidiag: the recall diagnostic's stage rule, the external-table registry and the score tool's argument
check, and the CASMI tier reader on a synthetic table (the one-guess-per-metric-key rule and the scorer join)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rankers.casmidiag import BUILD, EXTERNAL, NAME, TABLE, external_spec  # noqa: E402
from rankers.casmidiag.diagnostic import STAGES, classify  # noqa: E402


def test_classify_walks_the_pipeline():
    assert classify(False, None, 0.0, False, np.inf, 0) == "not in pool"
    assert classify(True, "B", 7.0, False, np.inf, 0) == "outside window (mass)"  # tier B: 5 ppm
    assert classify(True, "A", 7.0, False, np.inf, 0) == "in range, absent from list"  # tier A: 10 ppm
    assert classify(True, "A", 12.0, False, np.inf, 0) == "outside window (mass)"
    assert classify(True, "B", np.nan, False, np.inf, 0) == "outside window (mass)"
    assert classify(True, "B", 1.0, True, 301, 0) == "in list, below 300"
    assert classify(True, "B", 1.0, True, 300, 0) == "within 300, out of 25"
    assert classify(True, "B", 1.0, True, 12, 3) == "within 25"
    # a molecule without a usable spectrum (no query, absent from the positions table) is not a mass loss
    assert classify(True, "A", np.nan, False, np.inf, 0, usable_spectrum=False) == "no usable spectrum"
    assert classify(False, None, np.nan, False, np.inf, 0, usable_spectrum=False) == "no usable spectrum"
    assert STAGES[0] == "no usable spectrum" and set(STAGES) >= {"not in pool", "within 25"}


def test_external_registry_names_the_casmi_table():
    spec = EXTERNAL["casmi"]
    assert spec["name"] == NAME == "casmi_top300"
    assert spec["table"] == TABLE and spec["conditions"] == ("class2",) and spec["cleaned"] is False
    tagged = external_spec("casmi_b75")
    assert tagged["name"] == "casmi_top300_b75" and tagged["table"] == BUILD / "rerank_casmi_top300_b75.parquet" and tagged["tag"] == "b75"
    with pytest.raises(ValueError):
        external_spec("casmi_B-75")
    with pytest.raises(KeyError):
        external_spec("tier1")


def test_score_tool_needs_a_tier_or_an_external_table():
    r = subprocess.run([sys.executable, "-I", "rankers/score.py", "--scorer", "example"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode != 0 and "give --tier or --external" in (r.stderr + r.stdout)
    r = subprocess.run([sys.executable, "-I", "rankers/score.py", "--scorer", "example", "--tier", "1", "--external", "casmi"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode != 0 and "give --tier or --external" in (r.stderr + r.stdout)


def test_casmi_tier_reads_a_model_order_with_the_dedup_rule(tmp_path, monkeypatch):
    """A synthetic two-molecule table: the model's order puts a repeated metric key second, which the rule drops, so the
    answer behind it moves up; a molecule without rows reads 0; a scorer's column joins in row order."""
    import benchmark.merge_rerank as MR
    from predict.rerank import FEATURES
    from predict.scorers import Scorer
    from rankers.casmidiag import read_casmi as RC
    rows = []
    for mid, keys, ans in (("m1", ["k1", "k2", "k3"], "k3"), ("m2", ["k4", "k5"], "k5")):
        for i, k in enumerate(keys):
            rows.append({"condition": "class2", "molecule_id": mid, "candidate_key": k, "position": i + 1, "is_answer": k == ans, "library_visible": False,
                         **{f: float(i) for f in FEATURES}})
    df = pd.DataFrame(rows)
    df.to_parquet(tmp_path / "table.parquet", index=False)
    mk = pd.DataFrame({"candidate_key": ["k1", "k2", "k3", "k4", "k5"], "smiles": ["C"] * 5, "metric_key": ["A", "A", "B", "C", "D"]})
    mk.to_parquet(tmp_path / "metric_keys.parquet", index=False)
    monkeypatch.setattr(MR, "METRIC_KEYS", tmp_path / "metric_keys.parquet")
    MR._METRIC_KEYS.clear()
    (tmp_path / "example").mkdir()
    pd.DataFrame({"condition": "class2", "molecule_id": ["m1", "m1", "m1", "m2", "m2"], "candidate_key": ["k1", "k2", "k3", "k4", "k5"],
                  "example_heavy": [5.0, 4.0, 3.0, 2.0, 1.0]}).to_parquet(tmp_path / "example" / "scores_x.parquet", index=False)

    class Ex(Scorer):
        name, columns = "example", ("example_heavy",)
    monkeypatch.setattr("predict.scorers.load", lambda name: Ex())
    t = RC.CasmiTier(["example"], table=tmp_path / "table.parquet", ids=["m1", "m2", "m3"], score_dir=tmp_path, name="x")
    assert t.n == 5 and list(t.ids) == ["m1", "m2", "m3"]
    assert t.matrix(["example_heavy"])[:, 0].tolist() == [5.0, 4.0, 3.0, 2.0, 1.0]
    # a score that puts k1 first, k2 second (the same metric key A: dropped), k3 third: the answer k3 reads rank 2
    score = np.array([3.0, 2.0, 1.0, 1.0, 2.0])
    rr = MR.rr_by_condition(t, MR.order_key(t, score, "A"))["class2"]
    assert rr.tolist() == pytest.approx([0.5, 1.0, 0.0])
    MR._METRIC_KEYS.clear()
