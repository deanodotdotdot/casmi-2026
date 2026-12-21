"""The spectra step (pipeline/spectra/): a raw file cleaned once with clean/peaks.py, row for row, every other column
and the row order kept; a cleaned file passed through untouched; resolve() giving the file the step names and refusing
one whose content changed."""
from __future__ import annotations

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from clean.peaks import clean_peaks
from pipeline.spectra import CONTRACT, resolve, sha256
from pipeline.spectra import stage as SP

QUIET = {"log": lambda *a: None}


def write_raw(path):
    """Four spectra in test.parquet's schema (large strings, list<element: double>): an ordinary one out of m/z order,
    one with points within 20 ppm (merged by cleaning), one whose only peaks lie above the precursor + 2 Da (emptied),
    one without peaks."""
    rows = [("a", "s0", [150.0, 100.0, 120.0], [10.0, 40.0, 0.01], "[M+H]+", 200.00004),
            ("a", "s1", [100.0, 100.0005, 130.0], [5.0, 10.0, 20.0], "[M+Na]+", 222.0),
            ("b", "s2", [300.0, 310.0], [1.0, 2.0], "[M-H]-", 250.1234),
            ("c", "s3", [], [], "[M+H]+", 180.0)]
    lst = pa.list_(pa.field("element", pa.float64()))
    t = pa.table({"molecule_id": pa.array([r[0] for r in rows], pa.large_string()), "spectrum_id": pa.array([r[1] for r in rows], pa.large_string()),
                  "ms2_mzs": pa.array([r[2] for r in rows], lst), "ms2_normalized_intensities": pa.array([r[3] for r in rows], lst),
                  "adduct": pa.array([r[4] for r in rows], pa.large_string()), "precursor_mz": pa.array([r[5] for r in rows], pa.float64()),
                  "instrument_type": pa.array(["timsTOF"] * 4, pa.large_string())})
    pq.write_table(t, path)
    return path, rows


def test_clean_spectrum_is_clean_peaks_once():
    mz, it = np.array([150.0, 100.0, 120.0]), np.array([10.0, 40.0, 0.01])
    a, b, changed, emptied = SP.clean_spectrum(mz, it, 200.0)
    want = clean_peaks(mz, it, 200.0)
    assert np.array_equal(a, want[0]) and np.array_equal(b, want[1]) and changed and not emptied
    assert SP.clean_spectrum(a, b, 200.0)[2] is False  # this spectrum, once cleaned, is left as it is by a second pass
    a, b, changed, emptied = SP.clean_spectrum([300.0], [1.0], 250.0)
    assert len(a) == len(b) == 0 and changed and emptied
    a, b, changed, emptied = SP.clean_spectrum(None, None, 250.0)
    assert len(a) == 0 and not changed and not emptied


def test_a_raw_file_is_cleaned_once(tmp_path):
    path, rows = write_raw(tmp_path / "raw.parquet")
    rec = SP.run(path, tmp_path / "out", "raw", **QUIET)
    out = tmp_path / "out" / "spectra.parquet"
    assert rec["contract"] == CONTRACT and rec["output"] == {"spectra": "spectra.parquet", "written": True, "sha256": sha256(out)}
    assert rec["input"]["sha256"] == sha256(path) and rec["config"]["state"] == "raw"
    assert rec["counts"]["changed_by_cleaning"] == 3 and rec["counts"]["emptied_by_cleaning"] == 1 and rec["counts"]["without_peaks_before_cleaning"] == 1
    assert rec["counts"]["without_peaks_after_cleaning"] == 2 and rec["counts"]["rows"] == 4 and rec["counts"]["molecules"] == 3
    a, b = pq.read_table(path), pq.read_table(out)
    assert a.schema == b.schema  # the input's own types, list<element: double> included
    for c in a.column_names:
        if c not in SP.PEAKS:
            assert a.column(c).equals(b.column(c)), c  # molecule_id, adduct, precursor_mz and the rest as read, in order
    got = b.to_pylist()
    for r, (mid, sid, mz, it, adduct, prec) in zip(got, rows):
        want = clean_peaks(np.array(mz), np.array(it), prec) if mz else None
        if want is None:
            assert r["ms2_mzs"] == [] and r["ms2_normalized_intensities"] == []
        else:
            assert np.array_equal(r["ms2_mzs"], want[0]) and np.array_equal(r["ms2_normalized_intensities"], want[1])
    assert len(got[1]["ms2_mzs"]) == 2  # the two points 5 ppm apart merged into one
    assert resolve(tmp_path / "out") == out
    assert json.loads((tmp_path / "out" / "record.json").read_text())["outputs"] == ["spectra.parquet", "record.json"]
    # a file changed after the step wrote it is refused
    pq.write_table(b.slice(1), out)
    with pytest.raises(ValueError, match="SHA-256 differs"):
        resolve(tmp_path / "out")


def test_a_cleaned_file_is_passed_through(tmp_path):
    path, _ = write_raw(tmp_path / "cleaned.parquet")
    before = path.read_bytes()
    rec = SP.run(path, tmp_path / "out", "cleaned", **QUIET)
    assert rec["output"] == {"spectra": str(path.resolve()), "written": False, "sha256": sha256(path)} and rec["config"]["state"] == "cleaned"
    assert not (tmp_path / "out" / "spectra.parquet").exists() and path.read_bytes() == before
    assert resolve(tmp_path / "out") == path.resolve() and resolve(path) == path  # a file is taken as it is
    with pytest.raises(ValueError, match="spectra state"):
        SP.run(path, tmp_path / "x", "maybe", **QUIET)
    pq.write_table(pq.read_table(path).drop_columns(["precursor_mz"]), tmp_path / "bad.parquet")
    with pytest.raises(ValueError, match="lacks the columns"):
        SP.run(tmp_path / "bad.parquet", tmp_path / "y", "raw", **QUIET)
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        resolve(tmp_path / "empty")
