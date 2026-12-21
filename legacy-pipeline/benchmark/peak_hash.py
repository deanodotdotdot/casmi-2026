"""The twins of the benchmark's query spectra: library rows that are a query spectrum under another observation key
(results/benchmark/hygiene/README.md, F2). benchmark.conditions.library_mask hides them under every condition.

  .venv/bin/python -I benchmark/peak_hash.py [--processes 4]     # both caches below (about a minute)

build/benchmark/peak_hash.parquet: per observation key of the cleaned table (build/clean/combined.parquet) the hash of its
peak list, blake2b-128 of "mz:intensity;..." with both written to DECIMALS decimals (Python's "%.4f", the reviewer's
rule).

build/benchmark/peak_twins.parquet: per tier, the pairs (query spectrum, twin row) of the same molecule key where the
twin is not a query spectrum and either
  hash        the two peak lists have the same hash, or
  tolerance   they have the same number of peaks and every m/z and every intensity (in m/z order) within TOLERANCE.
The tolerance rule catches the copies the hash splits at a rounding boundary: the same acquisition exported at 4, 5
or 6 decimals (175.1115 against 175.11145) writes differently at 4 decimals. Both caches record the source table's
size and modification time; the readers refuse a cache built from another table.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from benchmark import BUILD, COMBINED  # noqa: E402

PATH = BUILD / "peak_hash.parquet"
TWINS = BUILD / "peak_twins.parquet"
DECIMALS = 4
TOLERANCE = 1e-4
BATCH = 100_000
META_KEY = b"peak_hash"


def peak_hash(mz, it) -> str:
    """The hash of one peak list: blake2b-128 of "mz:intensity;..." at DECIMALS decimals."""
    text = ";".join(f"{a:.{DECIMALS}f}:{b:.{DECIMALS}f}" for a, b in zip(np.asarray(mz, np.float64), np.asarray(it, np.float64)))
    return hashlib.blake2b(text.encode(), digest_size=16).hexdigest()


def _batch_hashes(args) -> list[str]:
    path, row_group, start, stop = args
    t = pq.ParquetFile(path).read_row_group(row_group, columns=["ms2_mzs", "ms2_normalized_intensities"]).slice(start, stop - start)
    return [peak_hash(m, i) for m, i in zip(t.column("ms2_mzs").to_pylist(), t.column("ms2_normalized_intensities").to_pylist())]


def source_stamp(path=COMBINED) -> dict:
    st = os.stat(path)
    return {"source": str(Path(path).name), "bytes": st.st_size, "mtime_ns": st.st_mtime_ns}


def _write(df: pd.DataFrame, out: Path, meta: dict) -> None:
    table = pa.Table.from_pandas(df, preserve_index=False)
    table = table.replace_schema_metadata({**(table.schema.metadata or {}), META_KEY: json.dumps(meta).encode()})
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, out)


def meta(path=PATH) -> dict:
    return json.loads(pq.read_schema(path).metadata[META_KEY])


def _check_stamp(path: Path, source) -> dict:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} is missing: run .venv/bin/python -I benchmark/peak_hash.py")
    m = meta(path)
    if Path(source).exists():
        s = source_stamp(source)
        if (m["bytes"], m["mtime_ns"]) != (s["bytes"], s["mtime_ns"]):
            raise ValueError(f"{path} was built from another {s['source']} ({m['bytes']} bytes, mtime {m['mtime_ns']}): rerun benchmark/peak_hash.py")
    return m


def build_hashes(path=None, out=None, processes: int = 4, log=print) -> pd.DataFrame:
    """Hash every row of `path` (in parallel over row-group slices) and write `out` (observation_key, peak_hash)."""
    path, out = Path(path or COMBINED), Path(out or PATH)
    t0 = time.time()
    f = pq.ParquetFile(path)
    keys = pq.read_table(path, columns=["observation_key"]).column(0).to_pylist()
    jobs = []
    for g in range(f.num_row_groups):
        n = f.metadata.row_group(g).num_rows
        jobs += [(str(path), g, s, min(n, s + BATCH)) for s in range(0, n, BATCH)]
    if processes > 1 and len(jobs) > 1:
        with get_context("spawn").Pool(processes) as pool:
            parts = pool.map(_batch_hashes, jobs)
    else:
        parts = [_batch_hashes(j) for j in jobs]
    hashes = [h for p in parts for h in p]
    if len(hashes) != len(keys) or len(set(keys)) != len(keys):
        raise ValueError(f"{len(hashes)} hashes for {len(keys)} rows ({len(set(keys))} distinct observation keys)")
    df = pd.DataFrame({"observation_key": keys, "peak_hash": hashes})
    m = {**source_stamp(path), "rows": len(df), "decimals": DECIMALS, "hash": 'blake2b-128 of "mz:intensity;..." at "%.4f"',
         "built": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.time() - t0, 1), "processes": processes}
    _write(df, Path(out), m)
    log(f"peak hashes of {len(df):,} rows ({df['peak_hash'].nunique():,} distinct) in {m['seconds']} s on {processes} processes: {out}")
    return df


def near(a_mz, a_it, b_mz, b_it, tol: float = TOLERANCE) -> bool:
    """Same peak count and every m/z and intensity within `tol`, both lists in m/z order."""
    a_mz, a_it, b_mz, b_it = (np.asarray(x, np.float64) for x in (a_mz, a_it, b_mz, b_it))
    if len(a_mz) != len(b_mz):
        return False
    oa, ob = np.argsort(a_mz, kind="stable"), np.argsort(b_mz, kind="stable")
    return bool(np.all(np.abs(a_mz[oa] - b_mz[ob]) <= tol) and np.all(np.abs(a_it[oa] - b_it[ob]) <= tol))


def find_twins(rows: pd.DataFrame, query_keys: set) -> pd.DataFrame:
    """The (query, twin) pairs among `rows` (observation_key, molecule_key, peak_hash, ms2_mzs, ms2_normalized_intensities,
    adduct, instrument_class): same molecule key, the twin not a query, same hash or within TOLERANCE."""
    r = rows.copy()
    r["n_peaks"] = [len(x) for x in r["ms2_mzs"]]
    is_q = r["observation_key"].isin(query_keys)
    q, rest = r[is_q], r[~is_q]
    pairs = q.merge(rest, on=["molecule_key", "n_peaks"], suffixes=("", "_twin"))
    out = []
    for p in pairs.itertuples(index=False):
        same_hash = p.peak_hash == p.peak_hash_twin
        tol = near(p.ms2_mzs, p.ms2_normalized_intensities, p.ms2_mzs_twin, p.ms2_normalized_intensities_twin)
        if same_hash or tol:
            out.append({"query_observation_key": p.observation_key, "twin_observation_key": p.observation_key_twin, "molecule_key": p.molecule_key,
                        "n_peaks": int(p.n_peaks), "rule": "both" if same_hash and tol else "hash" if same_hash else "tolerance",
                        "same_adduct": p.adduct == p.adduct_twin, "same_instrument_class": p.instrument_class == p.instrument_class_twin})
    cols = ["query_observation_key", "twin_observation_key", "molecule_key", "n_peaks", "rule", "same_adduct", "same_instrument_class"]
    return pd.DataFrame(out, columns=cols)


def build_twins(path=None, out=None, hash_path=None, log=print) -> pd.DataFrame:
    """peak_twins.parquet for both tiers, from the hash cache and the tier molecules' rows of the cleaned table."""
    from benchmark.conditions import molecule_keys, query_observation_keys
    path, out = Path(path or COMBINED), Path(out or TWINS)
    t0 = time.time()
    h = hashes(hash_path, path)
    wanted = molecule_keys(1) | molecule_keys(2)
    cols = ["observation_key", "molecule_key", "adduct", "instrument_class", "ms2_mzs", "ms2_normalized_intensities"]
    rows = pq.read_table(path, columns=cols, filters=[("molecule_key", "in", sorted(wanted))]).to_pandas()
    rows["peak_hash"] = rows["observation_key"].map(h)
    parts = []
    for tier in (1, 2):
        qk = query_observation_keys(tier)
        missing = qk - set(rows["observation_key"])
        if missing:
            raise ValueError(f"tier {tier}: {len(missing)} query spectra not in {path}")
        tw = find_twins(rows[rows["molecule_key"].isin(molecule_keys(tier))], qk)
        tw.insert(0, "tier", tier)
        parts.append(tw)
        log(f"tier {tier}: {tw['twin_observation_key'].nunique():,} twin rows of {tw['query_observation_key'].nunique():,} query spectra in "
            f"{tw['molecule_key'].nunique():,} molecules ({dict(tw['rule'].value_counts())})")
    df = pd.concat(parts, ignore_index=True)
    _write(df, Path(out), {**source_stamp(path), "tolerance": TOLERANCE, "decimals": DECIMALS, "built": time.strftime("%Y-%m-%d %H:%M:%S"),
                           "seconds": round(time.time() - t0, 1)})
    return df


@lru_cache(maxsize=2)
def hashes(path=None, source=None) -> pd.Series:
    """observation_key -> peak hash of the cached table (PATH, built from COMBINED, when not given)."""
    path, source = Path(path or PATH), Path(source or COMBINED)
    _check_stamp(path, source)
    df = pd.read_parquet(path)
    return pd.Series(df["peak_hash"].to_numpy(object), index=pd.Index(df["observation_key"].to_numpy(object)))


@lru_cache(maxsize=4)
def twins(path=None, source=None) -> pd.DataFrame:
    """The cached (tier, query, twin) pairs (TWINS, built from COMBINED, when not given)."""
    path, source = Path(path or TWINS), Path(source or COMBINED)
    _check_stamp(path, source)
    return pd.read_parquet(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    a = ap.parse_args()
    build_hashes(processes=a.processes)
    hashes.cache_clear()
    build_twins()
    twins.cache_clear()


if __name__ == "__main__":
    main()
