"""The mass -> formula stage, per query molecule: the neutral mass of each of its spectra from the adduct label the
competition gives, a window around each (+-PPM, widened by half of the recorded precursor's last decimal: a label
written to two decimals places its true value anywhere within +-0.005 Da, about 15 ppm at 350 Da, while the
competition's own four-decimal files get 0.05 mDa, nothing. A float keeps no trailing zeros, so a label ending in zeros
reads as fewer decimals than it was written with; the stage therefore takes, per molecule, the most decimals any of
its spectra shows (molecule_decimals), and --precision-decimals declares the input's precision outright, 4 for the
competition's files. PRECISION_CAP_DA bounds the term for a label without decimals), their union, and every formula
of pipeline/formula/decompose.py inside it
(pipeline/docs/per-query-formula-enumeration.md; the decisions of 9 November 2026). One table row per
(molecule, formula). Nothing is ranked, capped, weighted or filtered beyond the physical rules of pipeline/formula/rules.py:
the windows are the only cut, and the table is the stage's only output. Recall is its first consumer
(pipeline/formula/recall.py); filters are designed later on the validation sets. Not wired into serving.

  .venv/bin/python -I pipeline/formula/stage.py --spectra build/benchmark/tier1_queries.parquet --out build/formula/tier1
        [--ppm 10] [--elements CHNOPSFClBrI] [--exclude legacy-pipeline/benchmark/frozen/final_slice_t1.txt] [--molecules FILE]
        [--processes N] [--no-precision-term] [--precision-decimals K] [--chunk-rows 1000000]

Input: the spectra step's output directory (pipeline/spectra/stage.py, contract spectra/v1: the file it names), or a
cleaned file in test.parquet's schema, read as it is (pipeline.spectra.resolve); only molecule_id, adduct and
precursor_mz are read, and the spectra step never changes them. Adduct spellings go through
clean.adducts.norm_adduct, which leaves the canonical names alone; a spectrum whose adduct is not an ion of the intact
molecule, or whose window falls outside the enumerator's range (0, decompose.TABLE_MAX] (a precursor below its adduct's
own mass, or a multiply charged or multimer label whose neutral mass lies beyond the table), is dropped and counted,
its molecule keeps its other spectra, and a molecule left without any has a summary row and no formulas. The neutral
mass is the legacy predict.search.neutral_mass's arithmetic (clean.adducts.ADDUCTS: m/z times the charge, minus the adduct's
shift, over the number of molecules in the ion). --exclude drops the molecules listed
in a file (one id per line: the final slice, whose answers the reading must never see); --molecules keeps only those.

Output, under --out:
  formulas/part-NNNNN.parquet   the table, in parts written by the workers themselves (nothing is sent back to the
                     parent but counts): molecule_id, formula_key (uint64: the ten counts packed,
                     pipeline.formula.rules.pack_keys, KEY_LAYOUT; the join and membership key, and the one way the
                     formula is named here, since formatting a Hill string costs 60 times the key and the counts are
                     the formula; rules.formula_strings renders Hill strings for display), C H N O P S F Cl Br I
                     (int16), mass, rdbe (int16), ppm (the formula's mass against the consensus mass, the median of the
                     spectra's neutral masses, in ppm), ppm_nearest (against the nearest spectrum's), n_spectra (the
                     spectra whose window holds the formula). A part holds whole molecules, each contiguous, in
                     molecule_id order, or one slice of a large molecule's window: the work is planned from an estimate
                     of each molecule's rows (estimate_rows, a fit to the measured counts) so that every part is about
                     CHUNK_ROWS rows, small molecules grouped and large windows cut into equal mass slices across
                     parts. Rows within a molecule follow the enumerator's order (a pure function of the windows), not
                     a sort. read_formulas(out) reads the whole table; a reader filtering by molecule_id can use each
                     part's statistics
  molecules.parquet  one row per molecule of the input (dropped spectra included): molecule_id, n_spectra (usable),
                     n_dropped, consensus_mass, half_widths_da (each usable spectrum's half-width, in input order),
                     window_lo and window_hi (the merged windows, lists), n_formulas, n_parts, seconds
  record.json        the configuration, the input (the spectra file with its SHA-256, which the scoring stage checks
                     its own spectra file against), the counts, the timing, the git commit, the versions

In process: enumerate_molecule(pairs, ppm, limits, precision) for one molecule's (adduct, precursor_mz) pairs, and
run(...). Every multiprocessing entry has a main guard; the workers import this module and nothing large.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from clean.adducts import ADDUCTS, norm_adduct  # noqa: E402
from pipeline.formula import decompose, rules  # noqa: E402
from pipeline.formula.decompose import enumerate_window_masses, limits_for  # noqa: E402
from pipeline.formula.rules import ELEMENTS, INDEX, KEY_LAYOUT, pack_keys  # noqa: E402
from pipeline.spectra import resolve  # noqa: E402
from pipeline.paths import writes  # noqa: E402 (one writer per output directory)

VERSION = "3"  # 3: parts written by the workers, large windows split, evidence in numba; 2: the precision term
PPM = 10.0  # the decision of 9 November 2026: +-10 ppm around each spectrum's neutral mass, no calibration
MAX_DECIMALS = 6  # a precursor written with more decimals than this gets no precision term (it would be under 5e-7 Da)
PRECISION_CAP_DA = 0.05  # the precision term of a label without decimals is capped at one decimal's half-interval
ELEMENT_SET = "".join(ELEMENTS)  # the ten elements; a smaller set drops elements (limits_for)
CHUNK_ROWS = 1_000_000  # the rows a part aims at: windows estimated above it are cut into slices, molecules below it grouped
MAX_SLICES = 256  # the most slices one window is cut into
PARTS = "formulas"
COLUMNS = ["molecule_id", "formula_key", *ELEMENTS, "mass", "rdbe", "ppm", "ppm_nearest", "n_spectra"]
SCHEMA = pa.schema([("molecule_id", pa.string()), ("formula_key", pa.uint64()), *[(e, pa.int16()) for e in ELEMENTS], ("mass", pa.float64()),
                    ("rdbe", pa.int16()), ("ppm", pa.float64()), ("ppm_nearest", pa.float64()), ("n_spectra", pa.int16())])
MOLECULE_SCHEMA = pa.schema([("molecule_id", pa.string()), ("n_spectra", pa.int32()), ("n_dropped", pa.int32()), ("consensus_mass", pa.float64()),
                             ("half_widths_da", pa.list_(pa.float64())), ("window_lo", pa.list_(pa.float64())), ("window_hi", pa.list_(pa.float64())),
                             ("n_formulas", pa.int64()), ("n_parts", pa.int32()), ("seconds", pa.float64())])
_HEAVY_X = [INDEX[e] for e in ("F", "Cl", "Br", "I")]


# ----------------------------------------------------------------------------------------------------------- windows

def neutral_mass(mz: float, adduct: str) -> float:
    """The legacy predict.search.neutral_mass's arithmetic, without its imports (pipeline/tests/test_formula_stage.py checks they agree)."""
    z, n_m, shift = ADDUCTS[adduct]
    return (float(mz) * abs(z) - shift) / n_m


def decimals_of(mz: float) -> int | None:
    """How many decimals the recorded precursor m/z was written with: the smallest k <= MAX_DECIMALS with
    round(mz, k) == mz (a float parsed from a k-decimal string satisfies it); None for a value with more. A float keeps
    no trailing zeros, so a label whose last written digits are zeros reads as fewer decimals (350.1200 as 2)."""
    mz = float(mz)
    for k in range(MAX_DECIMALS + 1):
        if round(mz, k) == mz:
            return k
    return None


def molecule_decimals(mzs) -> int | None:
    """The precision of a molecule's labels: the most decimals any of its recorded precursor m/z values shows (its
    spectra come from one export, so a value ending in zeros is written with the others' decimals); None when some
    value has more than MAX_DECIMALS, or there is none."""
    ks = [decimals_of(mz) for mz in mzs]
    if not ks or any(k is None for k in ks):
        return None
    return max(ks)


def half_width(mz: float, adduct: str, ppm: float = PPM, precision: bool = True, decimals: int | None = None) -> float:
    """The half-width, in Da of neutral mass, of a spectrum's window: ppm of its neutral mass, plus (with `precision`)
    half of the label's last decimal (`decimals` when given, the molecule's or the declared precision; else the value's
    own, decimals_of; a precision above MAX_DECIMALS adds nothing), scaled to the neutral mass by |z| / n_M and the
    m/z term capped at PRECISION_CAP_DA."""
    z, n_m, _ = ADDUCTS[adduct]
    w = neutral_mass(mz, adduct) * ppm * 1e-6
    if precision:
        k = decimals_of(mz) if decimals is None else decimals
        if k is not None and k <= MAX_DECIMALS:
            w += min(0.5 * 10.0 ** (-k), PRECISION_CAP_DA) * abs(z) / n_m
    return w


def in_range(mz: float, adduct: str, ppm: float = PPM, precision: bool = True, decimals: int | None = None) -> bool:
    """Whether the spectrum's window [neutral - w, neutral + w) lies inside the enumerator's range (0,
    decompose.TABLE_MAX]: windows_of's arithmetic, so a spectrum kept here never makes the enumerator raise."""
    n, w = neutral_mass(mz, adduct), half_width(mz, adduct, ppm, precision, decimals)
    return n - w > 0.0 and n + w <= decompose.TABLE_MAX


def merge_windows(lo, hi) -> tuple[np.ndarray, np.ndarray]:
    """Disjoint half-open intervals covering the union of the windows [lo_i, hi_i), in increasing order (the arithmetic
    of pool.windows.window_intervals, for windows of unequal widths)."""
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    if len(lo) == 0:
        return np.zeros(0), np.zeros(0)
    order = np.argsort(lo, kind="stable")
    lo, hi = lo[order], hi[order]
    starts, ends = [lo[0]], [hi[0]]
    for a, b in zip(lo[1:], hi[1:]):
        if a <= ends[-1]:
            ends[-1] = max(ends[-1], b)
        else:
            starts.append(a)
            ends.append(b)
    return np.array(starts), np.array(ends)


@dataclass
class Windows:
    """One molecule's windows: its spectra's neutral masses and half-widths (input order), the merged windows, the
    consensus mass (the median of the neutral masses; NaN without a spectrum)."""
    neutral: np.ndarray
    half: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    consensus: float


def windows_of(pairs: list, ppm: float = PPM, precision: bool = True, decimals: int | None = None, raw_mzs=None) -> Windows:
    """A molecule's windows from its (adduct, precursor m/z) pairs: the precision term from `decimals` (the declared
    precision) or from molecule_decimals; the merged windows clamped to the enumerator's range (0, TABLE_MAX].
    When `raw_mzs` is given (unshifted recorded precursor m/z values aligned with `pairs`), decimals are always
    inferred strictly from `raw_mzs` and never from shifted precursor m/z values."""
    neutral = np.array([neutral_mass(mz, a) for a, mz in pairs], np.float64)
    if raw_mzs is not None:
        k = decimals if decimals is not None else molecule_decimals(raw_mzs)
        if k is not None:
            half = np.array([half_width(mz, a, ppm, precision, k) for a, mz in pairs], np.float64)
        else:
            half = np.array([
                half_width(mz, a, ppm, precision and (dk is not None), dk)
                for (a, mz), rmz in zip(pairs, raw_mzs)
                for dk in (decimals_of(rmz),)
            ], np.float64)
    else:
        k = decimals if decimals is not None else molecule_decimals([mz for _, mz in pairs])
        half = np.array([half_width(mz, a, ppm, precision, k) for a, mz in pairs], np.float64)
    if len(neutral) == 0:
        return Windows(neutral, half, np.zeros(0), np.zeros(0), float("nan"))
    starts, ends = merge_windows(np.maximum(neutral - half, 1e-9), np.minimum(neutral + half, decompose.TABLE_MAX))
    keep = ends > starts
    return Windows(neutral, half, starts[keep], ends[keep], float(np.median(neutral)))


# ------------------------------------------------------------------------------------------------- the row estimate

# formulas per milli-Dalton of window under the physical rules, fitted to the measured +-10 ppm counts (77 at 348 Da,
# 548 at 500, 6,100 at 700, 280,552 at 900, 4,086,476 at 1,100; pipeline/results/formula/README.md): two exponentials
_DENSITY_KNOTS = ((348.0, 11.0, 0.0104), (700.0, 436.0, 0.01515))


def density_per_mda(mass: float) -> float:
    m0, d0, k = _DENSITY_KNOTS[0] if mass <= _DENSITY_KNOTS[1][0] else _DENSITY_KNOTS[1]
    return d0 * math.exp(k * (mass - m0))


def estimate_rows(starts, ends) -> float:
    """A rough number of formulas the windows hold, for planning the work only (never a bound on the result)."""
    return float(sum((b - a) * 1e3 * density_per_mda(0.5 * (a + b)) for a, b in zip(starts, ends)))


def plan_parts(mols: dict, chunk_rows: int = CHUNK_ROWS) -> list[list[tuple[str, list[tuple[float, float]]]]]:
    """The parts, in order: each a list of (molecule_id, [(lo, hi), ...]) items. Molecules in molecule_id order; a
    molecule estimated above `chunk_rows` has each merged window cut into equal slices (at most MAX_SLICES), one part
    per slice; smaller molecules are grouped until a part's estimate reaches `chunk_rows`. Deterministic."""
    parts, group, group_est = [], [], 0.0
    for mid in sorted(mols):
        w = mols[mid]
        if len(w.starts) == 0:
            continue
        est = estimate_rows(w.starts, w.ends)
        if est > chunk_rows:
            if group:
                parts.append(group)
                group, group_est = [], 0.0
            for a, b in zip(w.starts, w.ends):
                k = int(min(MAX_SLICES, max(1, math.ceil(estimate_rows([a], [b]) / chunk_rows))))
                edges = np.linspace(a, b, k + 1)
                for i in range(k):
                    parts.append([(mid, [(float(edges[i]), float(edges[i + 1]))])])
            continue
        group.append((mid, [(float(a), float(b)) for a, b in zip(w.starts, w.ends)]))
        group_est += est
        if group_est >= chunk_rows:
            parts.append(group)
            group, group_est = [], 0.0
    if group:
        parts.append(group)
    return parts


# ------------------------------------------------------------------------------------------------------- the columns

def _evidence_py(mass, neutral, half, out_nearest, out_n):
    for i in range(len(mass)):
        best, bi, n = 1e300, 0, 0
        for s in range(len(neutral)):
            d = abs(mass[i] - neutral[s])
            if d < best:
                best, bi = d, s
            if neutral[s] - half[s] <= mass[i] < neutral[s] + half[s]:
                n += 1
        out_nearest[i] = (mass[i] - neutral[bi]) / neutral[bi] * 1e6
        out_n[i] = n


try:
    from numba import njit
    _evidence = njit(cache=True)(_evidence_py)
except ImportError:  # pragma: no cover
    _evidence = _evidence_py


def evidence(mass: np.ndarray, w: Windows) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ppm against the consensus mass, ppm against the nearest spectrum's neutral mass, spectra whose window holds the
    formula) for the formulas' masses."""
    n = len(mass)
    nearest, count = np.zeros(n, np.float64), np.zeros(n, np.int16)
    if n and len(w.neutral):
        _evidence(mass, w.neutral, w.half, nearest, count)
    return (mass - w.consensus) / w.consensus * 1e6, nearest, count


def rdbe_of(counts: np.ndarray) -> np.ndarray:
    """2 RDBE = 2 C - (H + X) + (N + P) + 2, an even number under the parity rule, as int16 RDBE."""
    c = counts.astype(np.int64)
    twice = 2 * c[:, INDEX["C"]] - c[:, INDEX["H"]] - c[:, _HEAVY_X].sum(axis=1) + c[:, INDEX["N"]] + c[:, INDEX["P"]] + 2
    return (twice // 2).astype(np.int16)


def table_of(molecule_id: str, counts: np.ndarray, mass: np.ndarray, w: Windows) -> pa.Table:
    """The table rows of one molecule's formulas (SCHEMA)."""
    n = len(mass)
    ppm, nearest, n_spectra = evidence(mass, w)
    cols = {"molecule_id": pa.repeat(pa.scalar(molecule_id, pa.string()), n), "formula_key": pa.array(pack_keys(counts), pa.uint64())}
    for i, e in enumerate(ELEMENTS):
        cols[e] = pa.array(counts[:, i].astype(np.int16), pa.int16())
    cols["mass"] = pa.array(mass, pa.float64())
    cols["rdbe"] = pa.array(rdbe_of(counts) if n else np.zeros(0, np.int16), pa.int16())
    cols["ppm"] = pa.array(ppm, pa.float64())
    cols["ppm_nearest"] = pa.array(nearest, pa.float64())
    cols["n_spectra"] = pa.array(n_spectra, pa.int16())
    return pa.table(cols, schema=SCHEMA)


def enumerate_windows(windows, lim) -> tuple[np.ndarray, np.ndarray]:
    parts = [enumerate_window_masses(lo, hi, lim) for lo, hi in windows]
    if not parts:
        return np.zeros((0, len(ELEMENTS)), np.int32), np.zeros(0)
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


@dataclass
class MoleculeFormulas:
    """One molecule's result in process: the formulas (counts in ELEMENTS order) with their masses and evidence, and its
    windows."""
    counts: np.ndarray  # (n, 10) int32
    mass: np.ndarray  # (n,)
    ppm: np.ndarray  # (n,) against the consensus mass
    ppm_nearest: np.ndarray  # (n,) against the nearest spectrum's neutral mass
    n_spectra: np.ndarray  # (n,) int16: spectra whose window holds the formula
    neutral: np.ndarray  # the spectra's neutral masses, in input order
    half: np.ndarray  # the spectra's half-widths, in Da, in input order
    starts: np.ndarray  # the merged windows
    ends: np.ndarray
    consensus: float
    seconds: float


def enumerate_molecule(pairs: list, ppm: float = PPM, limits=None, precision: bool = True, decimals: int | None = None) -> MoleculeFormulas:
    """The stage for one molecule: `pairs` its usable spectra's (canonical adduct, precursor m/z). The window of each
    spectrum's neutral mass (half_width: +-ppm, plus the precision term with `precision`), merged where they overlap,
    each enumerated (decompose.enumerate_window_masses, so a formula appears once: the merged windows are disjoint),
    the rows in enumeration order, window by window."""
    t0 = time.time()
    lim = limits_for(limits) if not isinstance(limits, np.ndarray) else limits
    w = windows_of(pairs, ppm, precision, decimals)
    counts, mass = enumerate_windows(list(zip(w.starts, w.ends)), lim)
    ppm_c, nearest, n_spectra = evidence(mass, w) if len(w.neutral) else (np.zeros(0), np.zeros(0), np.zeros(0, np.int16))
    return MoleculeFormulas(counts, mass, ppm_c, nearest, n_spectra, w.neutral, w.half, w.starts, w.ends, w.consensus, time.time() - t0)


# ----------------------------------------------------------------------------------------------------------- the run

def _validate_timstof_offset(timstof_ppm_offset) -> float:
    if isinstance(timstof_ppm_offset, (bool, np.bool_)):
        raise ValueError(f"timstof_ppm_offset {timstof_ppm_offset!r}: finite float in [-100, 100]")
    try:
        off = float(timstof_ppm_offset)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"timstof_ppm_offset {timstof_ppm_offset!r}: finite float in [-100, 100]") from exc
    if not np.isfinite(off) or not (-100.0 <= off <= 100.0):
        raise ValueError(f"timstof_ppm_offset {timstof_ppm_offset!r}: finite float in [-100, 100]")
    return off


def read_spectra(path, exclude: set | None = None, keep: set | None = None, ppm: float = PPM, precision: bool = True,
                 timstof_ppm_offset: float = 0.0, raw_mzs_out: dict | None = None) -> tuple[dict, dict, dict]:
    """({molecule_id: [(canonical adduct, precursor m/z), ...] in file order}, {molecule_id: dropped spectra},
    counts). Every molecule of the file (after --exclude and --molecules) has an entry, possibly empty. A spectrum whose
    window (`ppm`, `precision`) is outside the enumerator's range is dropped and counted (in_range). When
    `timstof_ppm_offset != 0.0`, spectra whose `instrument_type` contains 'timstof' (case-insensitive) have their
    precursor m/z shifted by `mz / (1 + offset * 1e-6)` while recording raw m/z values in `raw_mzs_out` so precision
    decimals are always inferred from the unshifted recorded m/z."""
    off = _validate_timstof_offset(timstof_ppm_offset)
    cols = ["molecule_id", "adduct", "precursor_mz"]
    has_inst = off != 0.0 and "instrument_type" in pq.read_schema(path).names
    if has_inst:
        cols.append("instrument_type")
    t = pq.read_table(path, columns=cols)
    ids = [str(x) for x in t.column("molecule_id").to_pylist()]
    adducts, prec = t.column("adduct").to_pylist(), t.column("precursor_mz").to_pylist()
    insts = t.column("instrument_type").to_pylist() if has_inst else [None] * t.num_rows
    pairs: dict[str, list] = {}
    dropped: dict[str, int] = {}
    counts = {"spectra_in_file": t.num_rows, "spectra": 0, "unknown_adduct": 0, "bad_precursor": 0, "out_of_range": 0, "molecules_excluded": 0}
    if off != 0.0:
        counts["spectra_timstof_calibrated"] = 0
    skipped = set()
    for mid, a, mz, ins in zip(ids, adducts, prec, insts):
        if (exclude and mid in exclude) or (keep is not None and mid not in keep):
            skipped.add(mid)
            continue
        counts["spectra"] += 1
        pairs.setdefault(mid, [])
        dropped.setdefault(mid, 0)
        if raw_mzs_out is not None:
            raw_mzs_out.setdefault(mid, [])
        c = norm_adduct(a)
        if c is None or c not in ADDUCTS:
            counts["unknown_adduct"] += 1
            dropped[mid] += 1
            continue
        if mz is None or not np.isfinite(float(mz)) or float(mz) <= 0:
            counts["bad_precursor"] += 1
            dropped[mid] += 1
            continue
        raw_mz = float(mz)
        mz_use = raw_mz
        if off != 0.0 and ins is not None and "timstof" in str(ins).lower():
            mz_use = raw_mz / (1.0 + off * 1e-6)
            dec_raw = decimals_of(raw_mz)
            if not in_range(mz_use, c, ppm, precision and (dec_raw is not None), decimals=dec_raw):
                counts["out_of_range"] += 1
                dropped[mid] += 1
                continue
            counts["spectra_timstof_calibrated"] += 1
        else:
            if not in_range(mz_use, c, ppm, precision):
                counts["out_of_range"] += 1
                dropped[mid] += 1
                continue
        pairs[mid].append((c, mz_use))
        if raw_mzs_out is not None:
            raw_mzs_out[mid].append(raw_mz)
    counts["molecules_excluded"] = len(skipped)
    counts["molecules"] = len(pairs)
    return pairs, dropped, counts


def write_part(path, items: list, mols: dict, lim: np.ndarray) -> list[tuple[str, int, float]]:
    """One part: enumerate each item's windows, build its rows, write the file; returns (molecule_id, rows, seconds)
    per item."""
    tables, stats = [], []
    for mid, windows in items:
        t0 = time.time()
        counts, mass = enumerate_windows(windows, lim)
        t = table_of(mid, counts, mass, mols[mid])
        tables.append(t)
        stats.append((mid, t.num_rows, time.time() - t0))
    table = pa.concat_tables(tables) if tables else SCHEMA.empty_table()
    pq.write_table(table, path, compression="zstd", compression_level=1, use_dictionary=["molecule_id"])
    return stats


def _work(args):
    path, items, mols, lim = args
    return write_part(path, items, mols, lim)


def part_files(out) -> list[Path]:
    return sorted(Path(out, PARTS).glob("part-*.parquet"))


def read_formulas(out, columns=None) -> pa.Table:
    """The whole table of a stage output (its parts in order), optionally some columns."""
    files = part_files(out)
    if not files:
        return SCHEMA.empty_table() if columns is None else SCHEMA.empty_table().select(columns)
    return pa.concat_tables([pq.read_table(f, columns=columns) for f in files])


def git_commit(root: Path) -> str | None:
    """HEAD's hash, with "-dirty" when tracked files are modified or untracked files are present (as the repository's
    other records stamp a run from an uncommitted tree); None outside a repository."""
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return None


@writes("out")  # another run writing the same directory stops at once (pipeline/paths.py, lock)
def run(spectra, out, ppm: float = PPM, elements: str = ELEMENT_SET, exclude=None, molecules=None, processes: int | None = None, log=print,
        precision: bool = True, chunk_rows: int = CHUNK_ROWS, precision_decimals: int | None = None,
        timstof_ppm_offset: float = 0.0) -> dict:
    """The stage over a spectra file: formulas/part-*.parquet, molecules.parquet and record.json under `out`; returns
    the record. `exclude` and `molecules` are files of molecule ids (one per line) or sets; `precision` False drops
    the precision term from every window (the plain +-ppm windows); `precision_decimals` declares the input's
    precision instead of inferring it per molecule; `chunk_rows` sizes the parts; `timstof_ppm_offset` optionally
    removes a positive measured precursor m/z bias (in ppm) strictly on timsTOF spectra while preserving raw decimals."""
    t0 = time.time()
    if isinstance(ppm, (bool, np.bool_)):
        raise ValueError(f"ppm {ppm}: a positive half-width up to 1000 ppm")
    try:
        ppm_f = float(ppm)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"ppm {ppm}: a positive half-width up to 1000 ppm") from exc
    if not np.isfinite(ppm_f) or not (0 < ppm_f <= 1000):
        raise ValueError(f"ppm {ppm}: a positive half-width up to 1000 ppm")
    ppm = ppm_f
    timstof_ppm_offset = _validate_timstof_offset(timstof_ppm_offset)
    if int(chunk_rows) < 1:
        raise ValueError(f"chunk_rows {chunk_rows}: at least 1")
    if precision_decimals is not None and int(precision_decimals) < 0:
        raise ValueError(f"precision_decimals {precision_decimals}: 0 or more")
    out = Path(out)
    spectra = resolve(spectra)  # the spectra step's cleaned file, or a cleaned file as given
    parts_dir = out / PARTS
    parts_dir.mkdir(parents=True, exist_ok=True)
    for old in parts_dir.glob("part-*.parquet"):
        old.unlink()
    for old in ("molecules.parquet", "record.json"):  # a previous run's summary must not survive beside new parts
        (out / old).unlink(missing_ok=True)
    lim = limits_for(elements)
    ex = set(Path(exclude).read_text().split()) if isinstance(exclude, (str, Path)) else (set(exclude) if exclude else None)
    keep = set(Path(molecules).read_text().split()) if isinstance(molecules, (str, Path)) else (set(molecules) if molecules is not None else None)
    raw_mzs: dict | None = {} if timstof_ppm_offset != 0.0 else None
    pairs, dropped, counts = read_spectra(spectra, ex, keep, ppm, precision, timstof_ppm_offset=timstof_ppm_offset, raw_mzs_out=raw_mzs)
    cal_note = f", timsTOF ppm offset {timstof_ppm_offset:+g} ({counts.get('spectra_timstof_calibrated', 0):,} spectra)" if timstof_ppm_offset != 0.0 else ""
    log(f"formula stage: {counts['spectra']:,} spectra of {counts['molecules']:,} molecules ({counts['molecules_excluded']:,} molecules excluded; "
        f"{counts['unknown_adduct']} spectra of an unknown adduct, {counts['bad_precursor']} without a precursor and {counts['out_of_range']} outside "
        f"the enumerator's mass range dropped); +-{ppm:g} ppm "
        f"{'plus the precision term' if precision else 'without the precision term'}, elements {elements}{cal_note}")
    if raw_mzs is not None:
        mols = {
            mid: windows_of(p, ppm, precision, precision_decimals, raw_mzs=raw_mzs[mid])
            for mid, p in pairs.items()
        }
    else:
        mols = {mid: windows_of(p, ppm, precision, precision_decimals) for mid, p in pairs.items()}
    plan = plan_parts(mols, chunk_rows)
    processes = processes or len(os.sched_getaffinity(0)) or 1
    tasks = [(str(parts_dir / f"part-{i:05d}.parquet"), items, {mid: mols[mid] for mid, _ in items}, lim) for i, items in enumerate(plan)]
    log(f"  {len(tasks):,} parts planned (about {chunk_rows:,} rows each) on {processes} processes")
    t1 = time.time()
    n_formulas: dict[str, int] = {mid: 0 for mid in pairs}
    n_parts: dict[str, int] = {mid: 0 for mid in pairs}
    seconds: dict[str, float] = {mid: 0.0 for mid in pairs}
    if processes > 1 and len(tasks) > 1:
        from multiprocessing import get_context
        with get_context("spawn").Pool(min(processes, len(tasks))) as pool:
            results = pool.imap_unordered(_work, tasks, chunksize=1)
            done = 0
            for stats in results:
                for mid, n, s in stats:
                    n_formulas[mid] += n
                    n_parts[mid] += 1
                    seconds[mid] += s
                done += 1
                if done % 200 == 0:
                    log(f"  {done:,} / {len(tasks):,} parts, {sum(n_formulas.values()):,} formulas ({time.time() - t1:.1f} s)")
    else:
        for task in tasks:
            for mid, n, s in _work(task):
                n_formulas[mid] += n
                n_parts[mid] += 1
                seconds[mid] += s
    t_parts = time.time() - t1
    mol_rows = [{"molecule_id": mid, "n_spectra": len(pairs[mid]), "n_dropped": dropped[mid], "consensus_mass": mols[mid].consensus,
                 "half_widths_da": mols[mid].half.tolist(), "window_lo": mols[mid].starts.tolist(), "window_hi": mols[mid].ends.tolist(),
                 "n_formulas": int(n_formulas[mid]), "n_parts": int(n_parts[mid]), "seconds": seconds[mid]} for mid in sorted(pairs)]
    pq.write_table(pa.Table.from_pylist(mol_rows, schema=MOLECULE_SCHEMA), out / "molecules.parquet", compression="zstd")
    sizes = np.array([m["n_formulas"] for m in mol_rows]) if mol_rows else np.zeros(1)
    total = int(sizes.sum())
    with open(spectra, "rb") as f:  # the scoring stage refuses a spectra file with another content
        spectra_sha256 = hashlib.file_digest(f, "sha256").hexdigest()
    record = {"stage": "formula", "version": {"stage": VERSION, "decompose": decompose.VERSION, "rules": rules.VERSION, "key_layout": KEY_LAYOUT, "compiled": decompose.COMPILED},
              "config": {"ppm": float(ppm), "elements": elements, "limits": {e: (None if int(v) >= decompose.UNBOUNDED else int(v)) for e, v in zip(ELEMENTS, lim)},
                         "rules": ["element set", "carbon >= 1", "even-electron parity", "RDBE >= 0"],
                         "window": "union over the spectra of [neutral - w, neutral + w), w = ppm of the neutral mass" + (
                             " plus half of the recorded precursor's last decimal (scaled by |z|/n_M, at most precision_cap_da)" if precision else ""),
                         "precision_term": bool(precision), "precision_cap_da": PRECISION_CAP_DA, "max_decimals": MAX_DECIMALS,
                         "precision_decimals": (None if precision_decimals is None else int(precision_decimals)),
                         "precision_inference": "declared" if precision_decimals is not None else "per molecule: the most decimals any of its spectra shows",
                         **({"timstof_ppm_offset": timstof_ppm_offset} if timstof_ppm_offset != 0.0 else {}),
                         "adducts": ("the labels as given (clean.adducts.norm_adduct), no calibration" if timstof_ppm_offset == 0.0
                                     else f"the labels as given (clean.adducts.norm_adduct); timsTOF precursor m/z divided by 1 + {timstof_ppm_offset:g}e-6"),
                         "cap": None, "prior": None, "chunk_rows": int(chunk_rows)},
              "input": {"spectra": str(spectra), "spectra_sha256": spectra_sha256, "exclude": str(exclude) if isinstance(exclude, (str, Path)) else (sorted(ex) if ex else None),
                        "molecules": str(molecules) if isinstance(molecules, (str, Path)) else None},
              "counts": {**counts, "formulas": total, "parts": len(tasks), "molecules_without_spectra": int(sum(1 for m in mol_rows if m["n_spectra"] == 0)),
                         "formulas_per_molecule": {"median": float(np.median(sizes)), "p90": float(np.percentile(sizes, 90)), "max": int(sizes.max())}},
              "timing_s": {"total": round(time.time() - t0, 1), "parts_wall": round(t_parts, 1), "enumeration_cpu": round(sum(seconds.values()), 1), "processes": processes},
              "git_commit": git_commit(Path(__file__).resolve().parents[2]), "outputs": [f"{PARTS}/part-*.parquet", "molecules.parquet", "record.json"]}
    (out / "record.json").write_text(json.dumps(record, indent=1) + "\n")
    log(f"wrote {out}: {total:,} formulas for {len(mol_rows):,} molecules in {len(tasks):,} parts (median {record['counts']['formulas_per_molecule']['median']:g} per molecule, "
        f"max {record['counts']['formulas_per_molecule']['max']:,}); {record['timing_s']['total']} s on {processes} processes ({t_parts:.1f} s in the parts)")
    return record


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--spectra", required=True, help="the spectra step's output directory, or a cleaned file in test.parquet's schema")
    ap.add_argument("--out", required=True, help="the output directory")
    ap.add_argument("--ppm", type=float, default=PPM)
    ap.add_argument("--timstof-ppm-offset", type=float, default=0.0,
                    help="opt-in: measured positive precursor m/z bias (in ppm) to remove strictly on timsTOF spectra (default %(default)s)")
    ap.add_argument("--elements", default=ELEMENT_SET, help=f"the element set, e.g. CHNOPS (default {ELEMENT_SET})")
    ap.add_argument("--exclude", default=None, help="a file of molecule ids to leave out (legacy-pipeline/benchmark/frozen/final_slice_t1.txt)")
    ap.add_argument("--molecules", default=None, help="a file of molecule ids to keep")
    ap.add_argument("--processes", type=int, default=None, help="default: the CPUs this process may use")
    ap.add_argument("--no-precision-term", action="store_true", help="plain +-ppm windows, without the recorded precursor's rounding half-interval")
    ap.add_argument("--precision-decimals", type=int, default=None, help="the decimals the input's precursor m/z is written with (4 for the competition's files); default: inferred per molecule")
    ap.add_argument("--chunk-rows", type=int, default=CHUNK_ROWS, help="the rows a part aims at (default %(default)s)")
    a = ap.parse_args()
    run(a.spectra, a.out, a.ppm, a.elements, a.exclude, a.molecules, a.processes, precision=not a.no_precision_term, chunk_rows=a.chunk_rows,
        precision_decimals=a.precision_decimals, timstof_ppm_offset=a.timstof_ppm_offset)


if __name__ == "__main__":
    main()
