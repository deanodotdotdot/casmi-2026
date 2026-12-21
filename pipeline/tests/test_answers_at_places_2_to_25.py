"""The dataset "Answers at places 2 to 25" (pipeline/evaluation/answers_at_places_2_to_25): the capture's arithmetic,
the closeness functions, and the built dataset's own invariants when a build is here."""
import hashlib
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from pipeline.evaluation import QUERY_COLUMNS
from pipeline.evaluation import answers_at_places_2_to_25 as D
from pipeline.evaluation.answers_at_places_2_to_25 import capture, closeness


def test_places_follow_the_stage_order():
    mol = np.array([0, 0, 0, 1, 1])
    perm = np.array([2, 0, 1, 4, 3])  # the stage's order: molecule 0's rows 2, 0, 1; molecule 1's rows 4, 3
    assert capture.places(mol, perm).tolist() == [2, 3, 1, 2, 1]


def test_answer_rows_match_the_key_within_the_molecule_only():
    names = np.array(["a", "b"], object)
    code = np.array([0, 0, 1, 1])
    keys = pa.chunked_array([pa.array(["K1", "K2", "K1", "K3"], pa.large_string())])
    got = capture.answer_rows(code, names, keys, {"a": {"K1"}, "b": {"K3", "K9"}})
    assert got.tolist() == [True, False, False, True]  # K1 is molecule a's answer, not molecule b's


def test_molecule_codes_keep_the_row_order():
    col = pa.chunked_array([pa.array(["x", "x", "y"]), pa.array(["y", "z"])])
    code, names = capture.molecule_codes(col)
    assert names[code].tolist() == ["x", "x", "y", "y", "z"]


def test_per_molecule_counts_and_the_answers_standing():
    code = np.array([0, 0, 0, 0, 1, 1])
    t = {"rank": np.array([3, 1, 2, 4, 1, 2]), "is_answer": np.array([True, False, False, True, False, False]),
         "shortlisted": np.array([True, True, True, False, True, True]), "annotated": np.array([True, True, False, False, False, False]),
         "formula_key": np.array([7, 7, 8, 7, 5, 5], np.uint64), "raw_cosine": np.array([0.5, 0.9, 0.7, 0.1, 0.2, 0.3])}
    m = capture.per_molecule(code, 2, t)
    assert m.n_candidates.tolist() == [4, 2] and m.n_formulas.tolist() == [2, 1] and m.n_annotated.tolist() == [2, 0]
    assert m.found.tolist() == [True, False] and m.place.tolist() == [3, -1]  # the better-placed of the two accepted answers
    assert m.n_same_formula.tolist() == [3, -1] and m.n_same_formula_annotated.tolist() == [2, -1]
    assert m.cosine_place.tolist() == [3, -1] and m.cosine_place_same_formula.tolist() == [2, -1]


def _packed(bits):
    a = np.zeros((len(bits), closeness.BITS), np.uint8)
    for i, b in enumerate(bits):
        a[i, list(b)] = 1
    return np.packbits(a, axis=1, bitorder="little").view(np.uint64)


def test_tanimoto_and_nearest(tmp_path):
    lib = _packed([{1, 2, 3, 4}, {1, 2}, {100, 2000}])
    np.save(tmp_path / "measured.npy", lib)
    q = _packed([{1, 2, 3}, {100, 2000}, set()])
    assert np.allclose(closeness.tanimoto(q[:2], lib[:2]), [3 / 4, 0.0])
    best, arg = closeness.nearest(q, "measured", directory=tmp_path)
    assert np.allclose(best[:2], [3 / 4, 1.0]) and arg.tolist() == [0, 2, -1] and np.isnan(best[2])
    other, _ = closeness.nearest(q[1:2], "measured", masked=[np.array([2])], directory=tmp_path)  # without the molecule itself
    assert other[0] == 0.0


def test_fingerprints_read_a_structure_and_refuse_a_bad_one():
    pytest.importorskip("rdkit")
    fp, charge, ok = closeness.fingerprints(["CCO", "not a structure", "C[N+](C)(C)C"])
    assert ok.tolist() == [True, False, True] and charge.tolist() == [0, 0, 1]
    assert closeness.tanimoto(fp[:1], fp[:1])[0] == 1.0


@pytest.fixture(scope="module")
def built():
    d = D.directory()
    if not (d / "record.json").exists():
        pytest.skip(f"the dataset {D.ID} is not here ({d}): pipeline/evaluation/answers_at_places_2_to_25/build.py")
    return d


@pytest.mark.slow
def test_the_built_dataset_keeps_its_rule(built):
    rec = json.loads((built / "record.json").read_text())
    assert rec["weights_set"] == D.SET and rec["library"] == "off" and all(rec["checks"].values())
    for name, digest in rec["files"].items():
        assert hashlib.sha256((built / name).read_bytes()).hexdigest() == digest, name
    m = pd.read_parquet(built / "molecules.parquet")
    k = pd.read_parquet(built / "candidates.parquet", columns=["molecule_id", "key", "place", "is_answer", "ahead_of_answer", "score"])
    assert m.molecule_id.is_unique and m.place.between(D.FIRST, D.LAST).all() and len(m) == rec["members"]["molecules"]
    best = k[k.is_answer].groupby("molecule_id").place.min()
    assert (best.reindex(m.molecule_id).values == m.place.values).all()
    assert (k[k.ahead_of_answer].groupby("molecule_id").size().reindex(m.molecule_id).values == m.place.values - 1).all()
    q = pd.read_parquet(built / "queries.parquet")
    assert list(q.columns) == QUERY_COLUMNS and set(q.molecule_id) == set(m.molecule_id)
    every = pd.read_parquet(built / "all_molecules.parquet")
    assert set(every.molecule_id[every.member]) == set(m.molecule_id)
