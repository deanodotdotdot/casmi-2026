"""The reference spectra filed by the competition's identity key and adduct: built once, offline, from the cleaned
reference table (build/clean/combined.parquet), and read memory-mapped by the stage (design: pipeline/docs/
isomer-reranking.md, section 3).

  .venv/bin/python -I pipeline/isomer_rank/reference.py [--table build/clean/combined.parquet]
        [--out build/isomer_rank/reference] [--key-check 5000] [--processes 28]

The key. A reference spectrum is filed under the competition's identity key of its molecule, the key the isomer index
gives its candidates (pipeline.formula_to_isomer.structures.competition_key), so that a candidate's key finds its
spectra. The table carries its own `molecule_key`; the build first computes competition_key on a sample of the table's
distinct SMILES (--key-check N, seed 0; 0 checks every one) and files under the table's column only when every key of
the sample equals it, and refuses otherwise. The record says which was done and on how many SMILES. RDKit is imported
by that check alone; reading the file needs numpy and pyarrow only.

Every row of the table is kept, under its own adduct (any adduct of clean.adducts; the stage reads only the rows
under a query spectrum's own adduct), with its peaks exactly as the table holds them: the table's rows are cleaned
(clean/peaks.py) and are never cleaned again. Rows are sorted by key, then adduct, then observation key.

Files under --out (numpy .npy, memory-mappable; record.json written last, so a directory without it holds no complete
reference):
  keys.npy                    the distinct keys, sorted (S14)
  group_codes.npy             one per (key, adduct) present: key's position in keys.npy * len(adducts) + the adduct's
                              position in record.json's `adducts` (sorted), sorted (int64)
  group_starts.npy            the first spectrum of each group, and the number of spectra last (int64)
  spectrum_key.npy            per spectrum: its key's position in keys.npy (int32)
  spectrum_adduct.npy         per spectrum: its adduct's position in `adducts` (int16)
  spectrum_observation_key.npy  per spectrum: the table's observation_key (S20): what a dev reading's hide file names
  spectrum_precursor_mz.npy   per spectrum: the precursor m/z (float64)
  spectrum_peak_starts.npy    per spectrum: its first peak in peak_*.npy, and the number of peaks last (int64)
  peak_mz.npy, peak_intensity.npy  every spectrum's peaks, m/z ascending within a spectrum (float64)
  record.json                 the source table (path, size, SHA-256), the key check, the counts, the adducts, each
                              file's SHA-256, the times and versions, the git commit
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402

from pipeline.formula_rank.stage import sha256  # noqa: E402
from pipeline.isomer_rank import BUILD, CLEANED_TABLE, REFERENCE_DIR  # noqa: E402

REFERENCE_OUT = BUILD / "reference"  # where the builder writes: this checkout's build/, not the shared file the stage reads

VERSION = "1"
RECORD_FILE = "record.json"
MARKER = "peak_mz.npy"  # the file the Kaggle notebook finds the reference's directory by
ARRAYS = ("keys", "group_codes", "group_starts", "spectrum_key", "spectrum_adduct", "spectrum_observation_key", "spectrum_precursor_mz",
          "spectrum_peak_starts", "peak_mz", "peak_intensity")
MAPPED = ("spectrum_key", "spectrum_adduct", "spectrum_observation_key", "spectrum_precursor_mz", "spectrum_peak_starts", "peak_mz", "peak_intensity")
COLUMNS = ["molecule_key", "normalized_smiles", "adduct", "observation_key", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
EXTRA_COLUMNS = ["molecule_key", "adduct", "observation_key", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
KEY_LENGTH, OBSERVATION_KEY_LENGTH = 14, 20
KEY_CHECK = 5000
PROCESSES = min(28, os.cpu_count() or 1)


def _competition_keys(smiles: list[str]) -> list[str | None]:
    from pipeline.formula_to_isomer.structures import batch_competition_keys
    return batch_competition_keys(smiles)


def git_commit() -> str | None:
    from pipeline.formula_to_isomer.index import git_commit as commit
    return commit()


def check_keys(smiles: np.ndarray, keys: np.ndarray, sample: int, processes: int, log=print) -> dict:
    """Compute competition_key on `sample` of the distinct SMILES (seed 0; 0 = all) and count where the table's key
    differs."""
    rng = np.random.default_rng(0)
    pick = np.arange(len(smiles)) if sample <= 0 or sample >= len(smiles) else np.sort(rng.choice(len(smiles), sample, replace=False))
    todo = smiles[pick].tolist()
    t0 = time.time()
    use_fast = False
    try:
        from pipeline import fast_chem

        use_fast = fast_chem.is_available()
    except Exception:  # noqa: BLE001
        use_fast = False
    if use_fast:
        from pipeline.formula_to_isomer.structures import batch_competition_keys

        got = batch_competition_keys(todo, n_threads=fast_chem.default_n_threads(processes if processes > 1 else None))
    elif processes > 1 and len(todo) > 1000:
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context
        chunks = [todo[i:i + 2000] for i in range(0, len(todo), 2000)]
        with ProcessPoolExecutor(processes, mp_context=get_context("spawn")) as ex:
            got = [k for part in ex.map(_competition_keys, chunks) for k in part]
    else:
        got = _competition_keys(todo)
    want = keys[pick]
    differ = [i for i, (a, b) in enumerate(zip(got, want)) if a != b]
    out = {"function": "pipeline.formula_to_isomer.structures.competition_key", "distinct_smiles": int(len(smiles)), "checked": int(len(todo)),
           "sample": "every distinct SMILES" if len(todo) == len(smiles) else f"{len(todo):,} distinct SMILES drawn with numpy default_rng(0)",
           "differ": len(differ), "examples": [{"smiles": todo[i], "table_key": str(want[i]), "competition_key": got[i]} for i in differ[:10]],
           "seconds": round(time.time() - t0, 1)}
    log(f"key check: competition_key on {len(todo):,} of {len(smiles):,} distinct SMILES, {len(differ)} differ from the table's molecule_key ({out['seconds']} s)")
    return out


def build(table=CLEANED_TABLE, out=REFERENCE_OUT, key_check: int = KEY_CHECK, processes: int = PROCESSES, log=print) -> dict:
    """The reference file from the cleaned table; returns its record."""
    import pyarrow.parquet as pq
    t0 = time.time()
    table, out = Path(table), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / RECORD_FILE).unlink(missing_ok=True)  # a directory without a record holds no complete reference
    t = pq.read_table(table, columns=COLUMNS)
    n = t.num_rows
    log(f"read {n:,} spectra of {table} ({time.time() - t0:.0f} s)")
    for c in ("molecule_key", "adduct", "observation_key"):
        if t.column(c).null_count:
            raise RuntimeError(f"{table}: {t.column(c).null_count} rows without a {c}")
    lengths = pc.min_max(pc.utf8_length(t.column("molecule_key"))).as_py()
    olengths = pc.min_max(pc.utf8_length(t.column("observation_key"))).as_py()
    if lengths != {"min": KEY_LENGTH, "max": KEY_LENGTH} or olengths != {"min": OBSERVATION_KEY_LENGTH, "max": OBSERVATION_KEY_LENGTH}:
        raise RuntimeError(f"{table}: keys of {lengths} characters, observation keys of {olengths}; expected {KEY_LENGTH} and {OBSERVATION_KEY_LENGTH}")
    if pc.count_distinct(t.column("observation_key")).as_py() != n:
        raise RuntimeError(f"{table}: an observation_key names two rows")

    # the key: the table's column, after a check against competition_key
    pairs = pa.table({"s": t.column("normalized_smiles"), "k": t.column("molecule_key")}).group_by(["s", "k"]).aggregate([])
    if pc.count_distinct(pairs.column("s")).as_py() != pairs.num_rows:
        raise RuntimeError(f"{table}: a SMILES carries two molecule_keys")
    check = check_keys(np.array(pairs.column("s").to_pylist(), object), np.array(pairs.column("k").to_pylist(), object), key_check, processes, log)
    if check["differ"]:
        raise RuntimeError(f"the table's molecule_key differs from competition_key for {check['differ']} of {check['checked']} SMILES "
                           f"(e.g. {check['examples'][:3]}); the reference would have to be filed under computed keys")
    check["filed_under"] = "the table's molecule_key column (equal to competition_key on every SMILES checked)"

    # sort by key, adduct, observation key
    t1 = time.time()
    order = pc.sort_indices(t.select(["molecule_key", "adduct", "observation_key"]),
                            sort_keys=[("molecule_key", "ascending"), ("adduct", "ascending"), ("observation_key", "ascending")])
    t = t.take(order)
    del order
    key = np.array(t.column("molecule_key").to_pylist(), dtype=f"S{KEY_LENGTH}")
    adduct_strings = t.column("adduct").to_pylist()
    adducts = sorted(set(adduct_strings))
    code = {a: i for i, a in enumerate(adducts)}
    spectrum_adduct = np.array([code[a] for a in adduct_strings], np.int16)
    keys, spectrum_key = np.unique(key, return_inverse=True)
    spectrum_key = spectrum_key.astype(np.int32).ravel()
    gcode = spectrum_key.astype(np.int64) * len(adducts) + spectrum_adduct
    first = np.r_[True, gcode[1:] != gcode[:-1]]
    group_codes = gcode[first]
    if (np.diff(group_codes) <= 0).any():
        raise RuntimeError("the groups are not in order")
    group_starts = np.r_[np.flatnonzero(first), n].astype(np.int64)
    mz_col, it_col = t.column("ms2_mzs").combine_chunks(), t.column("ms2_normalized_intensities").combine_chunks()
    if mz_col.null_count or it_col.null_count:
        raise RuntimeError(f"{table}: rows without a peak list")
    starts = mz_col.offsets.to_numpy().astype(np.int64)
    if not np.array_equal(starts, it_col.offsets.to_numpy()):
        raise RuntimeError(f"{table}: a row's m/z and intensity lists differ in length")
    starts = starts - starts[0]
    peak_mz = np.ascontiguousarray(mz_col.flatten().to_numpy(zero_copy_only=False), np.float64)
    peak_it = np.ascontiguousarray(it_col.flatten().to_numpy(zero_copy_only=False), np.float64)
    lens = np.diff(starts)
    if not (np.isfinite(peak_mz).all() and np.isfinite(peak_it).all() and (peak_it > 0).all() and (peak_mz > 0).all()):
        raise RuntimeError(f"{table}: a peak with a non-finite or non-positive m/z or intensity; the table is not the cleaned one")
    down = np.flatnonzero(np.diff(peak_mz) < 0) + 1  # a position whose m/z is below the one before it
    down = down[~np.isin(down, starts)]  # not a spectrum's first peak
    unsorted = np.unique(np.searchsorted(starts, down, "right") - 1)
    if len(unsorted):
        peak_mz, peak_it = peak_mz.copy(), peak_it.copy()
    for r in unsorted:  # none in the cleaned table of 29 October 2026; sorted here if there are any
        a, b = starts[r], starts[r + 1]
        o = np.argsort(peak_mz[a:b], kind="stable")
        peak_mz[a:b], peak_it[a:b] = peak_mz[a:b][o], peak_it[a:b][o]
    arrays = {"keys": keys, "group_codes": group_codes, "group_starts": group_starts, "spectrum_key": spectrum_key, "spectrum_adduct": spectrum_adduct,
              "spectrum_observation_key": np.array(t.column("observation_key").to_pylist(), dtype=f"S{OBSERVATION_KEY_LENGTH}"),
              "spectrum_precursor_mz": t.column("precursor_mz").to_numpy().astype(np.float64), "spectrum_peak_starts": starts,
              "peak_mz": peak_mz, "peak_intensity": peak_it}
    log(f"sorted and laid out ({time.time() - t1:.0f} s): {len(keys):,} keys, {len(group_codes):,} (key, adduct) groups, {len(peak_mz):,} peaks")
    t2 = time.time()
    for name in ARRAYS:
        np.save(out / f"{name}.npy", arrays[name])
    files = {f"{name}.npy": {"bytes": (out / f"{name}.npy").stat().st_size, "sha256": sha256(out / f"{name}.npy")} for name in ARRAYS}
    per_group = np.diff(group_starts)
    st = table.stat()
    record = {
        "what": "the reference spectra of the cleaned table, filed by competition key and adduct (pipeline/isomer_rank/reference.py)",
        "version": VERSION,
        "source": {"path": str(table), "bytes": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": sha256(table), "rows": n},
        "key": check, "adducts": adducts,
        "counts": {"spectra": n, "keys": int(len(keys)), "groups": int(len(group_codes)), "peaks": int(len(peak_mz)),
                   "spectra_without_peaks": int((lens == 0).sum()), "spectra_whose_peaks_were_not_sorted": int(len(unsorted)),
                   "spectra_per_key": {"median": float(np.median(np.diff(np.r_[np.flatnonzero(np.r_[True, spectrum_key[1:] != spectrum_key[:-1]]), n]))),
                                       "max": int(np.diff(np.r_[np.flatnonzero(np.r_[True, spectrum_key[1:] != spectrum_key[:-1]]), n]).max())},
                   "spectra_per_group": {"median": float(np.median(per_group)), "p99": float(np.percentile(per_group, 99)), "max": int(per_group.max())},
                   "spectra_by_adduct": {a: int(c) for a, c in zip(adducts, np.bincount(spectrum_adduct, minlength=len(adducts)))}},
        "files": files, "bytes": int(sum(f["bytes"] for f in files.values())),
        "timing_s": {"total": round(time.time() - t0, 1), "write_and_hash": round(time.time() - t2, 1)},
        "versions": {"numpy": np.__version__, "pyarrow": pa.__version__}, "git_commit": git_commit()}
    (out / RECORD_FILE).write_text(json.dumps(record, indent=1) + "\n")
    log(f"wrote {out}: {n:,} spectra of {len(keys):,} keys, {record['bytes'] / 2**30:.2f} GiB, {record['timing_s']['total']} s")
    return record


class Reference:
    """The reference file opened for reading: the small arrays loaded, the per-spectrum and per-peak arrays
    memory-mapped (nothing of them is read until touched)."""

    def __init__(self, path=REFERENCE_DIR):
        t0 = time.time()
        self.path = Path(path)
        if not (self.path / RECORD_FILE).exists():
            raise FileNotFoundError(f"{self.path} holds no complete reference file (no {RECORD_FILE}); build it with pipeline/isomer_rank/reference.py")
        self.record = json.loads((self.path / RECORD_FILE).read_text())
        if self.record["version"] != VERSION:
            raise RuntimeError(f"{self.path}: a reference file of version {self.record['version']}, not {VERSION}; rebuild it")
        self.adducts = list(self.record["adducts"])
        self.adduct_code = {a: i for i, a in enumerate(self.adducts)}
        self.keys = np.load(self.path / "keys.npy")
        self.group_codes = np.load(self.path / "group_codes.npy")
        self.group_starts = np.load(self.path / "group_starts.npy")
        for name in MAPPED:
            setattr(self, name, np.load(self.path / f"{name}.npy", mmap_mode="r"))
        n = len(self.spectrum_key)
        if (len(self.group_starts) != len(self.group_codes) + 1 or int(self.group_starts[-1]) != n or len(self.spectrum_peak_starts) != n + 1
                or int(self.spectrum_peak_starts[-1]) != len(self.peak_mz) or len(self.peak_intensity) != len(self.peak_mz)
                or n != self.record["counts"]["spectra"] or len(self.keys) != self.record["counts"]["keys"]):
            raise RuntimeError(f"{self.path}: the reference files do not agree with each other or with {RECORD_FILE}")
        self.n = n
        self._key_array = pa.array(self.keys.astype(f"U{KEY_LENGTH}"), pa.string())
        self._observation_order = None
        self.extra_parquet_info: dict | None = None
        self.seconds_to_open = round(time.time() - t0, 2)

    @classmethod
    def from_parquet(cls, parquet_path: Path | str) -> Reference:
        """Build an in-memory `Reference` directly from a cleaned schema parquet (`EXTRA_COLUMNS`).

        Pure NumPy + PyArrow (zero RDKit import); builds ~40k spectra in < 1 s.
        """
        import pyarrow.parquet as pq

        t0 = time.time()
        p = Path(parquet_path)
        if not p.is_file():
            raise FileNotFoundError(f"{p}: reference parquet does not exist")
        schema_names = set(pq.read_schema(p).names)
        missing_cols = [c for c in EXTRA_COLUMNS if c not in schema_names]
        if missing_cols:
            raise ValueError(f"{p}: missing required column(s): {missing_cols}")

        t = pq.read_table(p, columns=EXTRA_COLUMNS)
        n = int(t.num_rows)
        st_bytes = int(p.stat().st_size)
        file_sha = sha256(p)

        if n == 0:
            out = cls.__new__(cls)
            out.path = p
            out.adducts = []
            out.adduct_code = {}
            out.keys = np.empty(0, dtype=f"S{KEY_LENGTH}")
            out.group_codes = np.empty(0, dtype=np.int64)
            out.group_starts = np.zeros(1, dtype=np.int64)
            out.spectrum_key = np.empty(0, dtype=np.int32)
            out.spectrum_adduct = np.empty(0, dtype=np.int16)
            out.spectrum_observation_key = np.empty(0, dtype=f"S{OBSERVATION_KEY_LENGTH}")
            out.spectrum_precursor_mz = np.empty(0, dtype=np.float64)
            out.spectrum_peak_starts = np.zeros(1, dtype=np.int64)
            out.peak_mz = np.empty(0, dtype=np.float64)
            out.peak_intensity = np.empty(0, dtype=np.float64)
            out.n = 0
            out._key_array = pa.array([], pa.string())
            out._observation_order = None
            info = {
                "path": str(p.resolve()), "bytes": st_bytes, "sha256": file_sha,
                "spectra": 0, "keys": 0, "seconds": round(time.time() - t0, 3),
            }
            out.extra_parquet_info = info
            out.record = {
                "what": "in-memory reference built from parquet (pipeline/isomer_rank/reference.py)",
                "version": VERSION,
                "source": {"path": str(p.resolve()), "bytes": st_bytes, "sha256": file_sha, "rows": 0},
                "key": {},
                "adducts": [],
                "counts": {"spectra": 0, "keys": 0, "groups": 0, "peaks": 0},
                "files": {},
            }
            out.seconds_to_open = round(time.time() - t0, 2)
            return out

        for c in EXTRA_COLUMNS:
            if t.column(c).null_count:
                raise ValueError(f"{p}: {t.column(c).null_count} rows with null {c}")

        mk_col = t.column("molecule_key").combine_chunks().cast(pa.string())
        ok_col = t.column("observation_key").combine_chunks().cast(pa.string())
        ad_col = t.column("adduct").combine_chunks().cast(pa.string())
        for cname, col, want in (("molecule_key", mk_col, KEY_LENGTH), ("observation_key", ok_col, OBSERVATION_KEY_LENGTH)):
            ulen = pc.min_max(pc.utf8_length(col)).as_py()
            blen = pc.min_max(pc.binary_length(col)).as_py()
            if ulen != {"min": want, "max": want} or blen != {"min": want, "max": want}:
                raise ValueError(f"{p}: {cname} lengths utf8={ulen} bytes={blen}; expected exact length {want}")
        if pc.count_distinct(ok_col).as_py() != n:
            raise ValueError(f"{p}: duplicate observation_key in parquet")

        ad_list = ad_col.to_pylist()
        if any(not a for a in ad_list):
            raise ValueError(f"{p}: empty adduct string")

        t = t.sort_by([("molecule_key", "ascending"), ("adduct", "ascending"), ("observation_key", "ascending")])
        mzs_col = t.column("ms2_mzs").combine_chunks()
        its_col = t.column("ms2_normalized_intensities").combine_chunks()
        lens = pc.list_value_length(mzs_col).to_numpy(zero_copy_only=False).astype(np.int64)
        it_lens = pc.list_value_length(its_col).to_numpy(zero_copy_only=False).astype(np.int64)
        if not np.array_equal(lens, it_lens):
            raise ValueError(f"{p}: ms2_mzs/ms2_normalized_intensities length mismatch")

        adducts = sorted(set(t.column("adduct").to_pylist()))
        adduct_code = {a: i for i, a in enumerate(adducts)}
        key_bytes = np.array(t.column("molecule_key").to_pylist(), dtype=f"S{KEY_LENGTH}")
        keys, spectrum_key = np.unique(key_bytes, return_inverse=True)
        spectrum_key = spectrum_key.astype(np.int32)
        spectrum_adduct = np.array([adduct_code[a] for a in t.column("adduct").to_pylist()], dtype=np.int16)
        spectrum_obs = np.array(t.column("observation_key").to_pylist(), dtype=f"S{OBSERVATION_KEY_LENGTH}")
        spectrum_prec = t.column("precursor_mz").to_numpy(zero_copy_only=False).astype(np.float64)

        gcode = spectrum_key.astype(np.int64) * len(adducts) + spectrum_adduct.astype(np.int64)
        first = np.r_[True, gcode[1:] != gcode[:-1]]
        group_codes = gcode[first]
        group_starts = np.r_[np.flatnonzero(first), n].astype(np.int64)

        peak_starts = np.r_[0, np.cumsum(lens)].astype(np.int64)
        peak_mz = mzs_col.values.to_numpy(zero_copy_only=False).astype(np.float64, copy=True)
        peak_it = its_col.values.to_numpy(zero_copy_only=False).astype(np.float64, copy=True)
        unsorted = np.flatnonzero(
            np.add.reduceat(
                np.r_[False, peak_mz[1:] < peak_mz[:-1]] & (np.arange(len(peak_mz)) > 0),
                np.minimum(peak_starts[:-1], max(len(peak_mz) - 1, 0)),
            )
            - np.r_[False, peak_mz[1:] < peak_mz[:-1]][np.minimum(peak_starts[:-1], max(len(peak_mz) - 1, 0))]
        ) if len(peak_mz) else np.empty(0, np.int64)
        for r in unsorted:
            a, b = int(peak_starts[r]), int(peak_starts[r + 1])
            o = np.argsort(peak_mz[a:b], kind="stable")
            peak_mz[a:b], peak_it[a:b] = peak_mz[a:b][o], peak_it[a:b][o]

        out = cls.__new__(cls)
        out.path = p
        out.adducts = adducts
        out.adduct_code = adduct_code
        out.keys = keys
        out.group_codes = group_codes
        out.group_starts = group_starts
        out.spectrum_key = spectrum_key
        out.spectrum_adduct = spectrum_adduct
        out.spectrum_observation_key = spectrum_obs
        out.spectrum_precursor_mz = spectrum_prec
        out.spectrum_peak_starts = peak_starts
        out.peak_mz = peak_mz
        out.peak_intensity = peak_it
        out.n = n
        out._key_array = pa.array(keys.astype(f"U{KEY_LENGTH}"), pa.string())
        out._observation_order = None
        elapsed = round(time.time() - t0, 3)
        info = {
            "path": str(p.resolve()), "bytes": st_bytes, "sha256": file_sha,
            "spectra": n, "keys": int(len(keys)), "seconds": elapsed,
        }
        out.extra_parquet_info = info
        out.record = {
            "what": "in-memory reference built from parquet (pipeline/isomer_rank/reference.py)",
            "version": VERSION,
            "source": {"path": str(p.resolve()), "bytes": st_bytes, "sha256": file_sha, "rows": n},
            "key": {},
            "adducts": adducts,
            "counts": {"spectra": n, "keys": int(len(keys)), "groups": int(len(group_codes)), "peaks": int(len(peak_mz))},
            "files": {},
        }
        out.seconds_to_open = round(time.time() - t0, 2)
        return out

    def with_extra_parquet(self, extra_parquet: Path | str) -> Reference:
        """Return a new in-memory `Reference` overlaying `extra_parquet` onto `self`, bit-for-bit identical to
        `Reference(build(base + extra_parquet))`. Pure NumPy + PyArrow (zero RDKit import); copies base peaks in
        contiguous block slices so overlaying ~1,000 spectra onto 2.24M base spectra runs in < 5 s."""
        import pyarrow.parquet as pq

        t0 = time.time()
        extra_path = Path(extra_parquet)
        if not extra_path.is_file():
            raise FileNotFoundError(f"{extra_path}: extra reference parquet does not exist")
        schema_names = set(pq.read_schema(extra_path).names)
        missing_cols = [c for c in EXTRA_COLUMNS if c not in schema_names]
        if missing_cols:
            raise ValueError(f"{extra_path}: missing required column(s): {missing_cols}")

        t = pq.read_table(extra_path, columns=EXTRA_COLUMNS)
        n_extra = int(t.num_rows)
        st_bytes = int(extra_path.stat().st_size)
        file_sha = sha256(extra_path)

        if n_extra == 0:
            out = Reference.__new__(Reference)
            out.path = self.path
            out.adducts = list(self.adducts)
            out.adduct_code = dict(self.adduct_code)
            out.keys = self.keys
            out.group_codes = self.group_codes
            out.group_starts = self.group_starts
            out.spectrum_key = self.spectrum_key
            out.spectrum_adduct = self.spectrum_adduct
            out.spectrum_observation_key = self.spectrum_observation_key
            out.spectrum_precursor_mz = self.spectrum_precursor_mz
            out.spectrum_peak_starts = self.spectrum_peak_starts
            out.peak_mz = self.peak_mz
            out.peak_intensity = self.peak_intensity
            out.n = self.n
            out._key_array = self._key_array
            out._observation_order = None
            info = {
                "path": str(extra_path.resolve()), "bytes": st_bytes, "sha256": file_sha,
                "added_spectra": 0, "added_keys": 0, "seconds": round(time.time() - t0, 3),
            }
            out.extra_parquet_info = info
            rec = copy.deepcopy(self.record)
            rec.setdefault("extra_parquets", []).append(info)
            out.record = rec
            out.seconds_to_open = round(time.time() - t0, 2)
            return out

        for c in EXTRA_COLUMNS:
            if t.column(c).null_count:
                raise ValueError(f"{extra_path}: {t.column(c).null_count} rows with null {c}")

        mk_col = t.column("molecule_key").combine_chunks().cast(pa.string())
        ok_col = t.column("observation_key").combine_chunks().cast(pa.string())
        ad_col = t.column("adduct").combine_chunks().cast(pa.string())
        for cname, col, want in (("molecule_key", mk_col, KEY_LENGTH), ("observation_key", ok_col, OBSERVATION_KEY_LENGTH)):
            ulen = pc.min_max(pc.utf8_length(col)).as_py()
            blen = pc.min_max(pc.binary_length(col)).as_py()
            if ulen != {"min": want, "max": want} or blen != {"min": want, "max": want}:
                raise ValueError(f"{extra_path}: {cname} lengths utf8={ulen} bytes={blen}; expected exact length {want}")
        if pc.count_distinct(ok_col).as_py() != n_extra:
            raise ValueError(f"{extra_path}: duplicate observation_key within extra parquet")

        extra_adduct_strings = ad_col.to_pylist()
        if any(not a for a in extra_adduct_strings):
            raise ValueError(f"{extra_path}: empty adduct string")

        extra_obs = np.array(ok_col.to_pylist(), dtype=f"S{OBSERVATION_KEY_LENGTH}")
        if self.n > 0:
            base_obs_arr = np.ascontiguousarray(self.spectrum_observation_key)
            base_fsb = pa.FixedSizeBinaryArray.from_buffers(
                pa.binary(OBSERVATION_KEY_LENGTH), self.n, [None, pa.py_buffer(base_obs_arr)],
            )
            extra_fsb = pa.FixedSizeBinaryArray.from_buffers(
                pa.binary(OBSERVATION_KEY_LENGTH), n_extra, [None, pa.py_buffer(np.ascontiguousarray(extra_obs))],
            )
            if pc.any(pc.is_in(base_fsb, value_set=extra_fsb)).as_py():
                raise ValueError(f"{extra_path}: observation_key collides with base reference {self.path}")

        extra_prec = t.column("precursor_mz").to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        if not (np.isfinite(extra_prec).all() and (extra_prec > 0).all()):
            raise ValueError(f"{extra_path}: non-finite or non-positive precursor_mz")

        mz_col = t.column("ms2_mzs").combine_chunks()
        it_col = t.column("ms2_normalized_intensities").combine_chunks()
        extra_starts = mz_col.offsets.to_numpy().astype(np.int64)
        if not np.array_equal(extra_starts, it_col.offsets.to_numpy()):
            raise ValueError(f"{extra_path}: a row's m/z and intensity lists differ in length")
        extra_starts = extra_starts - extra_starts[0]
        extra_peak_mz = np.ascontiguousarray(mz_col.flatten().to_numpy(zero_copy_only=False), np.float64)
        extra_peak_it = np.ascontiguousarray(it_col.flatten().to_numpy(zero_copy_only=False), np.float64)
        if len(extra_peak_mz) > 0:
            if not (np.isfinite(extra_peak_mz).all() and np.isfinite(extra_peak_it).all() and (extra_peak_it > 0).all() and (extra_peak_mz > 0).all()):
                raise ValueError(f"{extra_path}: a peak with a non-finite or non-positive m/z or intensity")
            down = np.flatnonzero(np.diff(extra_peak_mz) < 0) + 1
            down = down[~np.isin(down, extra_starts)]
            unsorted = np.unique(np.searchsorted(extra_starts, down, "right") - 1)
            if len(unsorted):
                extra_peak_mz, extra_peak_it = extra_peak_mz.copy(), extra_peak_it.copy()
            for r in unsorted:
                a, b = int(extra_starts[r]), int(extra_starts[r + 1])
                o = np.argsort(extra_peak_mz[a:b], kind="stable")
                extra_peak_mz[a:b], extra_peak_it[a:b] = extra_peak_mz[a:b][o], extra_peak_it[a:b][o]

        new_adducts = sorted(set(self.adducts) | set(extra_adduct_strings))
        new_adduct_code = {a: i for i, a in enumerate(new_adducts)}
        n_adducts = len(new_adducts)
        base_adduct_remap = np.array([new_adduct_code[a] for a in self.adducts], dtype=np.int16)
        extra_adduct_raw = np.array([new_adduct_code[a] for a in extra_adduct_strings], dtype=np.int16)

        extra_keys_s14 = np.array(mk_col.to_pylist(), dtype=f"S{KEY_LENGTH}")
        new_keys = np.union1d(self.keys, extra_keys_s14)
        base_key_remap = np.searchsorted(new_keys, self.keys).astype(np.int32)
        extra_key_raw = np.searchsorted(new_keys, extra_keys_s14).astype(np.int32)
        added_keys = int(len(new_keys) - len(self.keys))

        extra_order = np.lexsort((extra_obs, extra_adduct_raw, extra_key_raw))
        ek_s = extra_key_raw[extra_order]
        ea_s = extra_adduct_raw[extra_order]
        eobs_s = extra_obs[extra_order]
        eprec_s = extra_prec[extra_order]

        n_base = self.n
        n_total = n_base + n_extra
        if n_base == 0:
            insert_pos = np.zeros(n_extra, dtype=np.int64)
        else:
            old_n_add = len(self.adducts)
            base_gk = self.group_codes // old_n_add
            base_ga = self.group_codes % old_n_add
            remapped_gc = base_key_remap[base_gk].astype(np.int64) * n_adducts + base_adduct_remap[base_ga].astype(np.int64)
            extra_gc = ek_s.astype(np.int64) * n_adducts + ea_s.astype(np.int64)
            gi = np.searchsorted(remapped_gc, extra_gc)
            insert_pos = np.empty(n_extra, dtype=np.int64)
            n_groups = len(remapped_gc)
            for j in range(n_extra):
                g = int(gi[j])
                if g < n_groups and remapped_gc[g] == extra_gc[j]:
                    s0, s1 = int(self.group_starts[g]), int(self.group_starts[g + 1])
                    insert_pos[j] = s0 + int(np.searchsorted(self.spectrum_observation_key[s0:s1], eobs_s[j]))
                else:
                    insert_pos[j] = int(self.group_starts[g])

        new_spectrum_key = np.empty(n_total, dtype=np.int32)
        new_spectrum_adduct = np.empty(n_total, dtype=np.int16)
        new_spectrum_obs = np.empty(n_total, dtype=f"S{OBSERVATION_KEY_LENGTH}")
        new_spectrum_prec = np.empty(n_total, dtype=np.float64)
        total_peaks = int(self.spectrum_peak_starts[-1]) + int(extra_starts[-1])
        new_peak_starts = np.empty(n_total + 1, dtype=np.int64)
        new_peak_mz = np.empty(total_peaks, dtype=np.float64)
        new_peak_it = np.empty(total_peaks, dtype=np.float64)

        run_starts = np.r_[0, np.flatnonzero(insert_pos[1:] != insert_pos[:-1]) + 1, n_extra]
        b_cur = 0
        out_spec = 0
        out_peak = 0
        base_sk, base_sa = self.spectrum_key, self.spectrum_adduct
        base_so, base_sp = self.spectrum_observation_key, self.spectrum_precursor_mz
        base_ps, base_pmz, base_pit = self.spectrum_peak_starts, self.peak_mz, self.peak_intensity

        def _copy_base(b0: int, b1: int) -> None:
            nonlocal out_spec, out_peak
            cnt = b1 - b0
            if cnt <= 0:
                return
            new_spectrum_key[out_spec : out_spec + cnt] = base_key_remap[base_sk[b0:b1]]
            new_spectrum_adduct[out_spec : out_spec + cnt] = base_adduct_remap[base_sa[b0:b1]]
            new_spectrum_obs[out_spec : out_spec + cnt] = base_so[b0:b1]
            new_spectrum_prec[out_spec : out_spec + cnt] = base_sp[b0:b1]
            bp0, bp1 = int(base_ps[b0]), int(base_ps[b1])
            npk = bp1 - bp0
            new_peak_starts[out_spec : out_spec + cnt] = base_ps[b0:b1] + (out_peak - bp0)
            if npk > 0:
                new_peak_mz[out_peak : out_peak + npk] = base_pmz[bp0:bp1]
                new_peak_it[out_peak : out_peak + npk] = base_pit[bp0:bp1]
            out_spec += cnt
            out_peak += npk

        for r in range(len(run_starts) - 1):
            e0, e1 = int(run_starts[r]), int(run_starts[r + 1])
            p = int(insert_pos[e0])
            _copy_base(b_cur, p)
            b_cur = p
            ecnt = e1 - e0
            new_spectrum_key[out_spec : out_spec + ecnt] = ek_s[e0:e1]
            new_spectrum_adduct[out_spec : out_spec + ecnt] = ea_s[e0:e1]
            new_spectrum_obs[out_spec : out_spec + ecnt] = eobs_s[e0:e1]
            new_spectrum_prec[out_spec : out_spec + ecnt] = eprec_s[e0:e1]
            for j in range(e0, e1):
                orig = int(extra_order[j])
                ep0, ep1 = int(extra_starts[orig]), int(extra_starts[orig + 1])
                epk = ep1 - ep0
                new_peak_starts[out_spec] = out_peak
                if epk > 0:
                    new_peak_mz[out_peak : out_peak + epk] = extra_peak_mz[ep0:ep1]
                    new_peak_it[out_peak : out_peak + epk] = extra_peak_it[ep0:ep1]
                out_spec += 1
                out_peak += epk
        _copy_base(b_cur, n_base)
        new_peak_starts[n_total] = out_peak

        gcode = new_spectrum_key.astype(np.int64) * n_adducts + new_spectrum_adduct.astype(np.int64)
        first = np.r_[True, gcode[1:] != gcode[:-1]]
        new_group_codes = gcode[first]
        new_group_starts = np.r_[np.flatnonzero(first), n_total].astype(np.int64)

        out = Reference.__new__(Reference)
        out.path = self.path
        out.adducts = new_adducts
        out.adduct_code = new_adduct_code
        out.keys = new_keys
        out.group_codes = new_group_codes
        out.group_starts = new_group_starts
        out.spectrum_key = new_spectrum_key
        out.spectrum_adduct = new_spectrum_adduct
        out.spectrum_observation_key = new_spectrum_obs
        out.spectrum_precursor_mz = new_spectrum_prec
        out.spectrum_peak_starts = new_peak_starts
        out.peak_mz = new_peak_mz
        out.peak_intensity = new_peak_it
        out.n = n_total
        out._key_array = pa.array(new_keys.astype(f"U{KEY_LENGTH}"), pa.string())
        out._observation_order = None
        elapsed = round(time.time() - t0, 3)
        info = {
            "path": str(extra_path.resolve()), "bytes": st_bytes, "sha256": file_sha,
            "added_spectra": n_extra, "added_keys": added_keys, "seconds": elapsed,
        }
        out.extra_parquet_info = info
        rec = copy.deepcopy(self.record)
        rec["adducts"] = new_adducts
        rec["counts"]["spectra"] = n_total
        rec["counts"]["keys"] = int(len(new_keys))
        rec["counts"]["groups"] = int(len(new_group_codes))
        rec["counts"]["peaks"] = int(total_peaks)
        rec.setdefault("extra_parquets", []).append(info)
        out.record = rec
        out.seconds_to_open = round(time.time() - t0, 2)
        return out

    def key_index(self, keys) -> np.ndarray:
        """(n,) int64: each key's position in keys.npy, -1 for a key without a reference spectrum."""
        if isinstance(keys, (pa.Array, pa.ChunkedArray)):
            arr = keys.cast(pa.string()) if keys.type != pa.string() else keys
        else:
            arr = pa.array(list(keys), pa.string())
        return pc.fill_null(pc.index_in(arr, value_set=self._key_array), -1).to_numpy(zero_copy_only=False).astype(np.int64)

    def groups(self, key_index, adduct_code) -> tuple[np.ndarray, np.ndarray]:
        """The spectra of each (key position, adduct code): (start, stop) arrays, (0, 0) for a pair without one."""
        k = np.asarray(key_index, np.int64)
        a = np.asarray(adduct_code, np.int64)
        code = k * len(self.adducts) + a
        i = np.searchsorted(self.group_codes, code)
        ok = (k >= 0) & (a >= 0) & (i < len(self.group_codes))
        ok[ok] &= self.group_codes[i[ok]] == code[ok]
        start, stop = np.zeros(len(k), np.int64), np.zeros(len(k), np.int64)
        start[ok], stop[ok] = self.group_starts[i[ok]], self.group_starts[i[ok] + 1]
        return start, stop

    def spectra_of_observation_keys(self, observation_keys) -> np.ndarray:
        """(n,) int64: the spectrum each observation key names, -1 for one the file does not hold."""
        if self._observation_order is None:
            names = np.asarray(self.spectrum_observation_key)
            self._observation_order = np.argsort(names, kind="stable")
            self._sorted_observation = names[self._observation_order]
        q = np.asarray([str(k).encode() for k in observation_keys], dtype=f"S{OBSERVATION_KEY_LENGTH}")
        out = np.full(len(q), -1, np.int64)
        if len(q) == 0 or self.n == 0:
            return out
        i = np.minimum(np.searchsorted(self._sorted_observation, q), self.n - 1)
        ok = self._sorted_observation[i] == q
        out[ok] = self._observation_order[i[ok]]
        return out

    def spectra_of_keys(self, key_index) -> np.ndarray:
        """Every spectrum filed under the given key positions (any adduct)."""
        want = np.zeros(len(self.keys) + 1, bool)
        k = np.asarray(key_index, np.int64)
        want[k[k >= 0]] = True
        return np.flatnonzero(want[np.asarray(self.spectrum_key, np.int64)])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--table", default=str(CLEANED_TABLE), help="the cleaned reference table (default %(default)s)")
    ap.add_argument("--out", default=str(REFERENCE_OUT), help="the output directory (default %(default)s)")
    ap.add_argument("--key-check", type=int, default=KEY_CHECK, help="distinct SMILES whose competition key is checked against the table's (0: all)")
    ap.add_argument("--processes", type=int, default=PROCESSES, help="processes for the key check (default %(default)s)")
    a = ap.parse_args()
    build(a.table, a.out, a.key_check, a.processes)


if __name__ == "__main__":
    main()
