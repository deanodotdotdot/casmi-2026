"""stack3 (results/rankers/stack3/README.md): glacier2's presimulation reads the tagged tables it is given, and the CASMI
reader pairs a model against a recorded table read's per-molecule file without reading that model again."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_presimulate_reads_the_tagged_tables(monkeypatch):
    """pairs_of passes the table tag to the candidate table and to the key-SMILES lookup; without a tag, None as before."""
    import rankers.common as C
    from rankers import scope as SC
    from rankers.glacier2 import presimulate as P
    seen = {"tables": [], "smiles": []}
    table = pd.DataFrame({"condition": ["class2"] * 3, "molecule_id": ["m1"] * 3, "candidate_key": ["k1", "k2", "k3"], "position": [1, 2, 3],
                          "composition": ["C6H6", "C6H6", "C7H8"]})

    def fake_table(tier, retier, columns, variant, top, tag=None):
        seen["tables"].append((tier, retier, variant, top, tag))
        return table[columns]

    def fake_smiles(tier, retier, variant, top, tag=None):
        seen["smiles"].append(tag)
        return {"k1": "c1ccccc1", "k2": "C1=CC=CC=C1", "k3": "Cc1ccccc1"}

    class Spec:
        label, energies = "[M+H]+", (35.0,)
    monkeypatch.setattr(C, "candidate_table", fake_table)
    monkeypatch.setattr(C, "raw_rows", lambda tier: {"m1": None})
    monkeypatch.setattr(SC, "key_smiles", fake_smiles)
    from predict.scorers.glacier2 import _scorer as S
    monkeypatch.setattr(S, "spectra_of", lambda rows: [Spec()])
    pairs, per = P.pairs_of(300, 100, ["t1_retier_resample"], None, "b75")
    assert seen["tables"] == [(1, True, "resample", 300, "b75")] and seen["smiles"] == ["b75"]
    assert pairs == {("c1ccccc1", "[M+H]+", 35.0), ("C1=CC=CC=C1", "[M+H]+", 35.0)}  # k3 has no same-composition rival
    assert per["t1_retier_resample"]["molecules"] == 1
    P.pairs_of(300, 100, ["t2"], None)
    assert seen["tables"][-1] == (2, False, None, 300, None) and seen["smiles"][-1] is None


def test_recorded_read_is_paired_in_the_order_of_the_ids(tmp_path):
    from rankers.casmidiag.read_casmi import recorded_rr
    pd.DataFrame({"molecule_id": ["c22_b", "c22_a", "c22_c"], "rr": [0.5, 1.0, 0.0]}).to_csv(tmp_path / "x.rr.csv", index=False)
    assert recorded_rr(tmp_path / "x.rr.csv", np.array(["c22_a", "c22_b"])).tolist() == [1.0, 0.5]
    with pytest.raises(SystemExit):
        recorded_rr(tmp_path / "x.rr.csv", np.array(["c22_a", "c22_d"]))


def test_the_registered_variant_is_p_with_the_b75_ranker_and_glacier2():
    """If the rule adopted C: its variant is P's with C's trees, glacier2 among the scorers, the ranker block naming the
    b75 dataset (table tag b75) and that dataset in the kaggle block; marked not a submission candidate; glacier2's
    variant stays last (its own test re-registers it byte for byte)."""
    import json
    from rankers.stack3 import stack3 as S3
    params = json.loads((ROOT / "predict" / "merge_params.json").read_text())
    if S3.METHOD not in params["variants"]:
        pytest.skip("not registered (results/rankers/stack3/rule.md decides)")
    p, c = params["variants"][S3.P], params["variants"][S3.METHOD]
    assert c["submission"].startswith("NOT A SUBMISSION CANDIDATE: do not submit")
    assert c["ranker"] == {"checkpoint": "mass-spec-ranker-b75/ranker.pt", "pool_embeddings": "mass-spec-ranker-b75/pool_A_embeddings",
                           "local": "build/rankers/stack3/kaggle_dataset", "tag": "b75"}
    assert c["rerank"]["extra"] == ["frag2", "glacier", "glacier2", "analogue", "poolstruct"]
    assert c["rerank"]["model"] == f"rerank_model_{S3.LABEL}.json" and (ROOT / "predict" / c["rerank"]["model"]).exists()
    assert {k: v for k, v in c["rerank"].items() if k not in ("model", "extra")} == {k: v for k, v in p["rerank"].items() if k not in ("model", "extra")}
    assert c["kaggle"]["datasets"] == p["kaggle"]["datasets"] + [{"slug": "mass-spec-ranker-b75", "local": "build/rankers/stack3/kaggle_dataset"}]
    assert {k: v for k, v in c.items() if k not in ("ranker", "rerank", "kaggle", "submission")} == \
           {k: v for k, v in p.items() if k not in ("rerank", "kaggle", "submission")}
    assert list(params["variants"])[-1] == S3.GLACIER2
    meta = json.loads((ROOT / "predict" / c["rerank"]["model"]).read_text())["meta"]
    assert meta["scorers"] == c["rerank"]["extra"] and meta["top"] == 300 and meta["table_tag"] == "b75"
