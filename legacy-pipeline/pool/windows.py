"""The windowed pool reader: the pool rows within ppm windows of a set of neutral masses, read in one streaming pass
over the mass-sorted pool file (build/pool/pool.parquet, 93 M rows in row groups of 1,048,576 with min/max statistics
on `exact_mass`). Only the row groups whose mass range meets a window are opened, only their mass (and tier) columns
are read in full, and only the rows inside a window are kept, so the whole pool is never in memory. Reusable by the
submission, which needs the same windows around the test's molecules.

  read_windows(path, masses, ppm, tiers="AB")      the union of the windows' rows (molecule_key, smiles, exact_mass,
                                                    tier), in pool order (mass-sorted)
  WindowedPool(table)                              that union as arrays, with the window arithmetic of
                                                    ranker.negatives.PoolArrays.window_bounds
  cached_windows(cache, path, masses, ppm, tiers)  read_windows through a parquet cache that records the masses, the
                                                    ppm and the tiers it holds

The window of a neutral mass m at `ppm` holds the rows with m (1 - ppm 1e-6) <= exact_mass < m (1 + ppm 1e-6), the
searchsorted arithmetic of PoolArrays.window_bounds and predict.methods.Pool.window; a narrower window drawn from a
cached union is therefore exactly the window drawn from the pool. numpy and pyarrow only (no torch, no RDKit).
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

COLUMNS = ("molecule_key", "smiles", "exact_mass", "tier")
MASS = "exact_mass"


def window_intervals(masses, ppm: float) -> tuple[np.ndarray, np.ndarray]:
    """The windows [m (1 - ppm 1e-6), m (1 + ppm 1e-6)) of `masses`, sorted and merged where they overlap or touch:
    (starts, ends), disjoint half-open intervals in increasing order."""
    m = np.sort(np.asarray(masses, dtype=np.float64).ravel())
    if len(m) == 0:
        return np.zeros(0), np.zeros(0)
    lo, hi = m * (1 - ppm * 1e-6), m * (1 + ppm * 1e-6)
    starts, ends = [lo[0]], [hi[0]]
    for a, b in zip(lo[1:], hi[1:]):
        if a <= ends[-1]:
            ends[-1] = max(ends[-1], b)
        else:
            starts.append(a)
            ends.append(b)
    return np.array(starts), np.array(ends)


def in_intervals(values: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Whether each value lies in one of the disjoint sorted half-open intervals [starts, ends)."""
    values = np.asarray(values, dtype=np.float64)
    if len(starts) == 0:
        return np.zeros(len(values), bool)
    j = np.searchsorted(starts, values, side="right") - 1
    ok = j >= 0
    ok[ok] = values[ok] < ends[j[ok]]
    return ok


def group_meets(mn: float, mx: float, starts: np.ndarray, ends: np.ndarray) -> bool:
    """Whether a row group whose masses lie in [mn, mx] meets one of the intervals."""
    k = int(np.searchsorted(ends, mn, side="right"))  # the first interval ending after mn
    return k < len(starts) and starts[k] <= mx


def read_windows(path, masses, ppm: float, tiers: str = "AB", columns=COLUMNS, log=None, stats: dict | None = None) -> pa.Table:
    """The rows of the pool at `path` within `ppm` of any of `masses` whose tier is one of `tiers` (a string of tier
    letters; a file without a `tier` column keeps every row), in file order. One pass over the row groups: a group is
    opened only when its `exact_mass` statistics meet a window (a group without statistics is always opened). `stats`,
    when given, receives the counts of groups opened and skipped, rows scanned and kept, and the seconds."""
    t0 = time.time()
    starts, ends = window_intervals(masses, ppm)
    f = pq.ParquetFile(path)
    names = f.schema_arrow.names
    has_tier = "tier" in names
    cols = [c for c in columns if c in names]
    mass_col = names.index(MASS)
    want = pa.array(sorted(set(tiers)), pa.string())
    parts, opened, skipped, scanned = [], 0, 0, 0
    for i in range(f.num_row_groups):
        st = f.metadata.row_group(i).column(mass_col).statistics
        if st is not None and st.has_min_max and not group_meets(float(st.min), float(st.max), starts, ends):
            skipped += 1
            continue
        opened += 1
        head = f.read_row_group(i, columns=[MASS] + (["tier"] if has_tier else []))
        scanned += head.num_rows
        keep = in_intervals(head.column(MASS).to_numpy(), starts, ends)
        if has_tier:
            keep &= pc.is_in(head.column("tier"), value_set=want).to_numpy(zero_copy_only=False)
        if not keep.any():
            continue
        rg = f.read_row_group(i, columns=cols)
        parts.append(rg.filter(pa.array(keep)))
    if parts:
        t = pa.concat_tables(parts)
    else:
        t = pa.table({c: pa.array([], f.schema_arrow.field(c).type) for c in cols})
    mass = t.column(MASS).to_numpy()
    if len(mass) > 1 and (np.diff(mass) < 0).any():  # the pool is mass-sorted; keep the file's order among equal masses
        t = t.take(pc.sort_indices(t, sort_keys=[(MASS, "ascending")]))
    out = {}
    for c in cols:
        col = t.column(c)
        out[c] = pc.cast(col, pa.string()) if pa.types.is_large_string(col.type) else col
    t = pa.table(out)
    secs = round(time.time() - t0, 1)
    if stats is not None:
        stats.update({"row_groups": f.num_row_groups, "row_groups_opened": opened, "row_groups_skipped": skipped, "rows_scanned": scanned,
                      "rows_kept": t.num_rows, "intervals": int(len(starts)), "seconds": secs})
    if log:
        log(f"pool windows: {t.num_rows:,} rows within {ppm:g} ppm of {len(np.asarray(masses).ravel()):,} masses, tiers {tiers} "
            f"({opened} of {f.num_row_groups} row groups opened, {scanned:,} rows scanned, {secs} s)")
    return t


class WindowedPool:
    """A window union (read_windows's table) as arrays: masses (sorted), keys, tiers, the SMILES as an Arrow array,
    and the window arithmetic of ranker.negatives.PoolArrays."""

    def __init__(self, table: pa.Table):
        self.mass = table.column(MASS).to_numpy().astype(np.float64)
        self.keys = np.array(table.column("molecule_key").to_pylist(), dtype=object)
        self.smiles = table.column("smiles").combine_chunks() if "smiles" in table.column_names else None
        self.tier = (np.array(table.column("tier").to_pylist(), dtype="U1") if "tier" in table.column_names else np.full(len(self.mass), "A", dtype="U1"))
        self.n = len(self.mass)

    def window_bounds(self, masses, ppm: float) -> tuple[np.ndarray, np.ndarray]:
        """(lo, hi) row bounds of each mass's window, as PoolArrays.window_bounds."""
        masses = np.asarray(masses, dtype=np.float64)
        return np.searchsorted(self.mass, masses * (1 - ppm * 1e-6)), np.searchsorted(self.mass, masses * (1 + ppm * 1e-6))

    def window_rows(self, mass: float, ppm: float) -> np.ndarray:
        lo, hi = self.window_bounds(np.array([mass]), ppm)
        return np.arange(int(lo[0]), int(hi[0]))

    def smiles_at(self, rows) -> list[str]:
        return self.smiles.take(pa.array(np.asarray(rows, dtype=np.int64))).to_pylist()


def masses_digest(masses) -> str:
    """A digest of a set of query masses (order-free, rounded to 1e-9 Da), recorded in a cache's metadata."""
    m = np.round(np.sort(np.asarray(masses, dtype=np.float64).ravel()), 9)
    return hashlib.sha256(m.tobytes()).hexdigest()


def cached_windows(cache, path, masses, ppm: float, tiers: str = "AB", log=None, stats: dict | None = None) -> pa.Table:
    """read_windows through a parquet cache. The cache serves a request when it was read for the same masses, at a ppm
    at least as wide and for tiers including the requested ones; the caller then draws the (narrower) windows with
    WindowedPool.window_bounds. Rows of tiers not requested are filtered out of a cache read for more tiers."""
    cache = Path(cache)
    digest = masses_digest(masses)
    if cache.exists():
        meta = {k.decode(): v.decode() for k, v in (pq.read_schema(cache).metadata or {}).items()}
        if meta.get("masses_digest") == digest and float(meta.get("ppm", -1)) >= ppm and set(tiers) <= set(meta.get("tiers", "")):
            t = pq.read_table(cache)
            if set(tiers) != set(meta["tiers"]):
                t = t.filter(pc.is_in(t.column("tier"), value_set=pa.array(sorted(set(tiers)), pa.string())))
            if stats is not None:
                stats.update({"cache": str(cache), "cache_ppm": float(meta["ppm"]), "rows_kept": t.num_rows})
            if log:
                log(f"pool windows: {t.num_rows:,} rows from the cache {cache.name} ({meta['ppm']} ppm, tiers {meta['tiers']})")
            return t
    t = read_windows(path, masses, ppm, tiers, log=log, stats=stats)
    cache.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(t.replace_schema_metadata({"masses_digest": digest, "ppm": repr(float(ppm)), "tiers": "".join(sorted(set(tiers))),
                                              "pool": str(path), "n_masses": str(len(np.asarray(masses).ravel()))}), cache, compression="zstd")
    return t
