"""The kernel's placeholder subset run (deploy/notebook.py): the placeholder is recognised by its sha256 and only its
40-molecule subset is predicted; any other test file is predicted in full."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

REPO = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO / "deploy" / "notebook.py"
TEST_PARQUET = REPO / "data" / "competition" / "test.parquet"


def notebook(**overrides) -> dict:
    """deploy/notebook.py's definitions, without running main(), with `overrides` applied to its globals."""
    source = NOTEBOOK.read_text()
    assert source.rstrip().endswith("\nmain()")
    ns: dict = {"__name__": "notebook"}
    exec(compile(source.rstrip()[: -len("main()")], str(NOTEBOOK), "exec"), ns)
    ns.update(overrides)
    return ns


def tiny_test(path: Path) -> Path:
    pq.write_table(pa.table({"molecule_id": ["m_a", "m_a", "m_b", "m_c"], "spectrum_id": ["s1", "s2", "s3", "s4"]}), path)
    return path


def test_the_placeholder_constants_match_the_competition_file():
    ns = notebook()
    source_md = (REPO / "data" / "competition" / "SOURCE.md").read_text()
    assert re.search(rf"\| test\.parquet \|[^|]*\| {ns['PLACEHOLDER_SHA256']} \|", source_md)
    assert len(ns["PLACEHOLDER_SUBSET"]) == 40 and len(set(ns["PLACEHOLDER_SUBSET"])) == 40
    if not TEST_PARQUET.exists():
        pytest.skip("data/competition/test.parquet is absent")
    assert hashlib.sha256(TEST_PARQUET.read_bytes()).hexdigest() == ns["PLACEHOLDER_SHA256"]
    ids = list(dict.fromkeys(pq.read_table(TEST_PARQUET, columns=["molecule_id"]).column("molecule_id").to_pylist()))
    rule = np.random.default_rng(0).choice(ids, size=40, replace=False).tolist()  # rankers/perf/serve.py subset --n 40 --seed 0
    assert sorted(rule) == list(ns["PLACEHOLDER_SUBSET"])


def test_only_the_placeholder_is_predicted_in_part(tmp_path):
    test = tiny_test(tmp_path / "test.parquet")
    digest = hashlib.sha256(test.read_bytes()).hexdigest()
    assert notebook(PLACEHOLDER_SUBSET=("m_a", "m_c"))["placeholder_subset"](test) is None  # another file: in full
    ns = notebook(PLACEHOLDER_SHA256=digest, PLACEHOLDER_SUBSET=("m_a", "m_c"))
    assert ns["placeholder_subset"](test) == ["m_a", "m_c"]
    assert notebook(PLACEHOLDER_SHA256=digest, PLACEHOLDER_RUN="full")["placeholder_subset"](test) is None


def test_the_subset_run_writes_a_complete_submission(tmp_path):
    test = tiny_test(tmp_path / "test.parquet")
    ns = notebook()
    sub = ns["write_subset"](test, ["m_a", "m_c"], tmp_path / "local" / "subset.parquet")
    assert pq.read_table(sub).column("spectrum_id").to_pylist() == ["s1", "s2", "s4"]
    with pytest.raises(AssertionError):
        ns["write_subset"](test, ["m_a", "m_z"], tmp_path / "local" / "bad.parquet")
    out = tmp_path / "submission.csv"
    pd.DataFrame({"molecule_id": ["m_a", "m_c"], "smiles": ["CCO;CCN", "c1ccccc1"]}).to_csv(out, index=False)
    ids = pq.read_table(test).column("molecule_id").to_pylist()
    ns["pad_submission"](out, ids, ["m_a", "m_c"])
    df = pd.read_csv(out, dtype=str)
    assert df.to_dict("list") == {"molecule_id": ["m_a", "m_c", "m_b"], "smiles": ["CCO;CCN", "c1ccccc1", "C"]}
    record = json.loads((tmp_path / ns["SUBSET_RECORD"]).read_text())
    assert record["predicted"] == ["m_a", "m_c"] and record["padded"] == 1


def test_full_placeholder_is_baked_into_the_kernel_source():
    from deploy import kaggle as K
    method = K.METHODS[0]
    assert 'PLACEHOLDER_RUN = "subset"' in K.notebook_source(method)
    full = K.notebook_source(method, full_placeholder=True)
    assert 'PLACEHOLDER_RUN = "full"' in full and 'PLACEHOLDER_RUN = "subset"' not in full
    assert K.SUBSET_RECORD == notebook()["SUBSET_RECORD"]
