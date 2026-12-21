"""predict.search.Library's memory-mapped array cache: identical to an uncached load, shared, and keyed by the table."""
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import predict.search as S


def write_library(path, n=50, seed=0):
    rng = np.random.default_rng(seed)
    mzs = [np.sort(rng.uniform(50, 900, rng.integers(0, 12))).tolist() for _ in range(n)]
    its = [(rng.random(len(m)) / max(len(m), 1)).tolist() for m in mzs]
    pq.write_table(pa.table({"molecule_key": [f"k{i % 17}" for i in range(n)], "adduct": [["[M+H]+", "[M-H]-"][i % 2] for i in range(n)],
                             "precursor_mz": rng.uniform(150, 1000, n), "ms2_mzs": mzs, "ms2_normalized_intensities": its,
                             "observation_key": [f"o{i}" for i in range(n)]}), path)


def mapped(x):
    """True when the array's memory is a file mapping (shared between processes through the page cache)."""
    while x is not None:
        if isinstance(x, np.memmap):
            return True
        x = getattr(x, "base", None)
    return False


def same(a, b):
    for name in ("precursor", "adduct_code", "off", "fm", "fi", "norm", "molecule_key", "observation_key"):
        assert np.array_equal(np.asarray(getattr(a, name)), np.asarray(getattr(b, name))), name
    assert a.adducts == b.adducts and a.n == b.n and a.X.shape == b.X.shape
    assert (a.X != b.X).nnz == 0
    assert a.index().keys() == b.index().keys()


def test_cached_library_equals_uncached_and_is_mapped(tmp_path, monkeypatch):
    monkeypatch.setenv("MASS_SPEC_LIBRARY_CACHE", "on")  # tables under the temporary directory are cached only when asked
    monkeypatch.setattr(S, "LIBRARY_CACHE", tmp_path / "cache")
    path = tmp_path / "library.parquet"
    write_library(path)
    plain = S.Library(path, cache=False)
    first = S.Library(path)  # builds, writes and maps the cache
    second = S.Library(path)  # maps the existing cache
    for lib in (first, second):
        same(plain, lib)
        assert all(mapped(a) for a in (lib.fm, lib.fi, lib.off, lib.precursor, lib.X.data, lib.X.indices, lib.X.indptr))
    assert not any(mapped(a) for a in (plain.fm, plain.X.data))
    assert len(list((tmp_path / "cache").iterdir())) == 1
    os.utime(path, ns=(0, 1))  # another table (modification time): another cache
    S.Library(path)
    assert len([p for p in (tmp_path / "cache").iterdir() if not p.name.startswith(".")]) == 2


def test_cache_off_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "LIBRARY_CACHE", tmp_path / "cache")
    path = tmp_path / "library.parquet"
    write_library(path)
    S.Library(path)  # the test environment sets MASS_SPEC_LIBRARY_CACHE=off
    assert not (tmp_path / "cache").exists()


def test_temporary_tables_are_not_cached(tmp_path, monkeypatch):
    monkeypatch.delenv("MASS_SPEC_LIBRARY_CACHE")
    monkeypatch.setattr(S, "LIBRARY_CACHE", tmp_path / "cache")
    path = tmp_path / "library.parquet"
    write_library(path)
    S.Library(path)
    assert not (tmp_path / "cache").exists()
