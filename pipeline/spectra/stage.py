"""The spectra step, the pipeline's first: the query spectra cleaned once, as the references were, into the one file
every later stage reads (pipeline/spectra/README.md).

  .venv/bin/python -I pipeline/spectra/stage.py --spectra data/competition/test.parquet --state raw --out <out>/spectra
  .venv/bin/python -I pipeline/spectra/stage.py --spectra build/benchmark/tier1_queries.parquet --state cleaned --out <out>/spectra

Input: a file in test.parquet's schema (molecule_id, adduct, precursor_mz, ms2_mzs, ms2_normalized_intensities, and
any other columns, which are kept). --state is required:
  raw      the competition's files. Each row's peaks go through clean.peaks.clean_peaks(mz, intensities, precursor_mz)
           once, exactly as clean/clean_source.py cleaned every row of the reference table and the competition's test
           file: sorted by m/z, non-finite and non-positive points dropped, peaks above the precursor + 2 Da dropped,
           points within 20 ppm merged, peaks under 0.1 % of the base peak dropped, at most 300 kept, divided by the
           base peak. A row that cleaning empties (or that has no peaks) is kept with empty peak lists. Only the two
           peak columns change: the row order, molecule_id, adduct, precursor_mz and every other column are written as
           read. Written to <out>/spectra.parquet.
  cleaned  rows of the cleaned table already (the dev tiers' query files): passed through untouched, because cleaning is
           not idempotent (a second pass changes 40 tier-1 and 1 tier-2 query spectra,
           pipeline/results/isomer_rank/query_state.json). Nothing is written but the record, which names the input
           file itself as the file to read.

Output (contract spectra/v1), under --out:
  spectra.parquet  the cleaned file (state raw only)
  record.json      written last: the state; the input (path, SHA-256, rows, molecules); the output (the file every
                   later stage reads, whether this step wrote it, its SHA-256); the cleaning (clean.peaks.PARAMS); the
                   counts (rows changed by cleaning, emptied by it, without peaks before it; peaks before and after);
                   the seconds; the git commit

Later stages take this directory (or a cleaned file) as --spectra and read it through pipeline.spectra.resolve; no
stage cleans spectra itself.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from clean.peaks import PARAMS, clean_peaks  # noqa: E402
from pipeline.spectra import CONTRACT, RECORD_FILE, SPECTRA_FILE, sha256  # noqa: E402
from pipeline.paths import writes  # noqa: E402 (one writer per output directory)

VERSION = "1"
STATES = {"raw": "cleaned here once with clean.peaks.clean_peaks, as every reference spectrum was",
          "cleaned": "already cleaned (rows of the cleaned table): passed through untouched"}
PEAKS = ("ms2_mzs", "ms2_normalized_intensities")
OUTPUTS = (SPECTRA_FILE, RECORD_FILE)


def clean_spectrum(mz, it, precursor_mz) -> tuple[np.ndarray, np.ndarray, bool, bool]:
    """One raw spectrum cleaned once: (m/z, intensities, changed by cleaning, emptied by it). A spectrum without peaks,
    or one that nothing of survives, comes back empty."""
    mz = np.asarray(mz if mz is not None else [], np.float64)
    it = np.asarray(it if it is not None else [], np.float64)
    res = clean_peaks(mz, it, precursor_mz) if len(mz) else None
    if res is None:
        new_mz, new_it = np.zeros(0), np.zeros(0)
    else:
        new_mz, new_it = np.asarray(res[0], np.float64), np.asarray(res[1], np.float64)
    changed = len(new_mz) != len(mz) or not (np.array_equal(new_mz, mz) and np.array_equal(new_it, it))
    return new_mz, new_it, changed, res is None and len(mz) > 0


def _list_column(values: list[np.ndarray], like: pa.DataType) -> pa.Array:
    """A list column of `like`'s type (list or large_list of float64) from per-row arrays, never null."""
    lengths = np.fromiter((len(v) for v in values), np.int64, len(values))
    offsets = np.r_[0, np.cumsum(lengths)]
    flat = pa.array(np.concatenate(values) if values else np.zeros(0), pa.float64())
    if pa.types.is_large_list(like):
        arr = pa.LargeListArray.from_arrays(pa.array(offsets, pa.int64()), flat)
    else:
        arr = pa.ListArray.from_arrays(pa.array(offsets, pa.int32()), flat)
    return arr.cast(like)  # the input's own list type, its item field's name included


@writes("out")  # another run writing the same directory stops at once (pipeline/paths.py, lock)
def run(spectra, out, state: str, log=print) -> dict:
    """The step over `spectra` into `out`; returns the record."""
    t0 = time.time()
    if state not in STATES:
        raise ValueError(f"spectra state {state!r}: one of {sorted(STATES)} (raw: clean once; cleaned: rows of the cleaned table, passed through)")
    spectra, out = Path(spectra), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for old in OUTPUTS:  # a previous run's outputs must not survive beside a failed one
        (out / old).unlink(missing_ok=True)
    names = pq.read_schema(spectra).names
    missing = [c for c in ("molecule_id", "adduct", "precursor_mz", *PEAKS) if c not in names]
    if missing:
        raise ValueError(f"{spectra} lacks the columns {missing} of test.parquet's schema")
    in_sha = sha256(spectra)
    t = pq.read_table(spectra, columns=None if state == "raw" else ["molecule_id"])  # a cleaned file is not read beyond its ids
    counts = {"rows": t.num_rows, "molecules": len(set(t.column("molecule_id").to_pylist()))}
    if state == "raw":
        mz_col, it_col = t.column(PEAKS[0]).combine_chunks(), t.column(PEAKS[1]).combine_chunks()
        peaks_in = counts["peaks_in"] = int(len(mz_col.flatten()))
        mzs, its, prec = mz_col.to_pylist(), it_col.to_pylist(), t.column("precursor_mz").to_pylist()
        new_mz, new_it, changed, emptied = [], [], 0, 0
        without = 0
        for mz, it, p in zip(mzs, its, prec):
            if not mz:
                without += 1
            a, b, c, e = clean_spectrum(mz, it, p)
            new_mz.append(a); new_it.append(b); changed += c; emptied += e
        for name, values in zip(PEAKS, (new_mz, new_it)):
            i = t.schema.get_field_index(name)
            t = t.set_column(i, t.schema.field(name), _list_column(values, t.schema.field(name).type))
        target = out / SPECTRA_FILE
        pq.write_table(t, target, compression="zstd")
        counts.update({"changed_by_cleaning": int(changed), "emptied_by_cleaning": int(emptied), "without_peaks_before_cleaning": int(without),
                       "without_peaks_after_cleaning": int(sum(1 for x in new_mz if len(x) == 0)), "peaks_out": int(sum(len(x) for x in new_mz))})
        output = {"spectra": SPECTRA_FILE, "written": True, "sha256": sha256(target)}
        log(f"spectra step: {t.num_rows:,} spectra of {counts['molecules']:,} molecules cleaned once; {changed:,} changed by cleaning, "
            f"{emptied} emptied, {without} without peaks before it; {peaks_in:,} peaks in, {counts['peaks_out']:,} out")
    else:
        output = {"spectra": str(spectra.resolve()), "written": False, "sha256": in_sha}
        log(f"spectra step: {t.num_rows:,} spectra of {counts['molecules']:,} molecules already cleaned, passed through untouched ({spectra})")
    record = {"stage": "spectra", "contract": CONTRACT, "version": VERSION,
              "config": {"state": state, "state_means": STATES[state], "cleaning": "clean.peaks.clean_peaks(mz, intensities, precursor_mz), once per row",
                         "params": PARAMS, "unchanged": "row order, molecule_id, adduct, precursor_mz and every column but the two peak lists"},
              "input": {"spectra": str(spectra), "sha256": in_sha},
              "output": output, "counts": counts, "timing_s": {"total": round(time.time() - t0, 2)},
              "git_commit": _git_commit(), "outputs": list(OUTPUTS) if state == "raw" else [RECORD_FILE]}
    (out / RECORD_FILE).write_text(json.dumps(record, indent=1) + "\n")
    return record


def _git_commit() -> str | None:
    from pipeline.formula_to_isomer.index import git_commit
    return git_commit()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--spectra", required=True, help="a file in test.parquet's schema")
    ap.add_argument("--state", required=True, choices=sorted(STATES), help="raw: clean it once (test.parquet); cleaned: rows of the cleaned table (the dev tiers), passed through")
    ap.add_argument("--out", required=True, help="the output directory")
    a = ap.parse_args()
    run(a.spectra, a.out, a.state)


if __name__ == "__main__":
    main()
