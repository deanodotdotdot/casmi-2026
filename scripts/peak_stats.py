"""Peak-list statistics of train.parquet (per source library) and of every raw library under data/, on one footing.

For each source a random sample of up to N spectra gives: peaks per spectrum (median, p90, max), the share
of spectra with more than 500 points, the median number of peaks at or above 1% of the base peak ("real
peaks") and the median number of peaks that hold 95% of the intensity. Reads the files as data only.

Run: .venv/bin/python -I scripts/peak_stats.py [--n 2500] [--markdown]  (from the repository root)
"""
from __future__ import annotations

import argparse
import gzip
import io
import re
import sys
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PAIR = re.compile(r"\s*([0-9]+\.?[0-9]*(?:[eE][+-]?\d+)?)[\s:,;\t]+([0-9]+\.?[0-9]*(?:[eE][+-]?\d+)?)")
READ_LIMIT = 150_000_000  # bytes of text read per file; enough for thousands of spectra


def mgf(text: str):
    """(mz, intensity) arrays from MGF text."""
    peaks, inside = [], False
    for line in text.splitlines():
        if line.startswith("BEGIN IONS"):
            peaks, inside = [], True
        elif line.startswith("END IONS"):
            if peaks:
                yield np.array(peaks)
            inside = False
        elif inside and line[:1].isdigit():
            m = PAIR.match(line)
            if m:
                peaks.append((float(m.group(1)), float(m.group(2))))


def msp(text: str):
    """(mz, intensity) arrays from MSP text."""
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].lower().startswith("num peaks"):
            n = int(re.search(r"(\d+)", lines[i]).group(1))
            peaks = []
            for j in range(i + 1, min(i + 1 + n, len(lines))):
                m = PAIR.match(lines[j])
                if m:
                    peaks.append((float(m.group(1)), float(m.group(2))))
            if peaks:
                yield np.array(peaks)
            i += n + 1
        else:
            i += 1


def read(path: Path, member: str | None = None) -> str:
    """Text of a file, a gzip file, or an archive member, up to READ_LIMIT bytes."""
    if member is not None:
        if path.suffix == ".zip":
            with zipfile.ZipFile(path) as z, z.open(member) as f:
                return f.read(READ_LIMIT).decode("utf-8", "replace")
        with tarfile.open(path) as t:
            return t.extractfile(member).read(READ_LIMIT).decode("utf-8", "replace")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as f:
        return f.read(READ_LIMIT).decode("utf-8", "replace")


def stats(spectra, n_max: int) -> dict | None:
    """Summarise an iterable of (mz, intensity) arrays."""
    n_peaks, above1, for95, dense = [], [], [], 0
    for s in spectra:
        if len(n_peaks) >= n_max:
            break
        if s is None or len(s) < 2:
            continue
        it = np.asarray(s[:, 1], dtype=float)
        base = it.max()
        if not np.isfinite(base) or base <= 0:
            continue
        n_peaks.append(len(it))
        above1.append(int((it >= 0.01 * base).sum()))
        order = np.sort(it)[::-1]
        for95.append(int(np.searchsorted(np.cumsum(order) / order.sum(), 0.95) + 1))
        dense += len(it) > 500
    if not n_peaks:
        return None
    return {"n": len(n_peaks), "p50": int(np.median(n_peaks)), "p90": int(np.percentile(n_peaks, 90)), "max": int(max(n_peaks)),
            "gt500": dense / len(n_peaks), "real": int(np.median(above1)), "for95": int(np.median(for95))}


def train_sources(n_max: int, seed: int = 0):
    """A random sample of up to n_max rows per ingest library of train.parquet."""
    pf = pq.ParquetFile(DATA / "competition" / "train.parquet")
    lib = pf.read(columns=["ingest_lib"]).column("ingest_lib").to_numpy(zero_copy_only=False)
    offsets = np.concatenate([[0], np.cumsum([pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)])])
    rng = np.random.default_rng(seed)
    counts = {name: int((lib == name).sum()) for name in np.unique(lib)}
    for name in sorted(counts, key=counts.get, reverse=True):
        idx = np.flatnonzero(lib == name)
        idx = np.sort(rng.choice(idx, size=min(n_max, len(idx)), replace=False))
        spectra = []
        for rg in np.unique(np.searchsorted(offsets, idx, side="right") - 1):
            local = idx[(idx >= offsets[rg]) & (idx < offsets[rg + 1])] - offsets[rg]
            t = pf.read_row_group(int(rg), columns=["ms2_mzs", "ms2_normalized_intensities"]).take(pa.array(local)).to_pandas()
            spectra += [np.column_stack([m, i]) for m, i in zip(t.ms2_mzs, t.ms2_normalized_intensities) if m is not None and len(m)]
        yield f"train: {name} ({counts[name]:,} rows)", iter(spectra)


def zip_members(path: Path, suffix: str) -> list[str]:
    """Members of a zip with the given suffix."""
    with zipfile.ZipFile(path) as z:
        return [m for m in z.namelist() if m.endswith(suffix)]


def sirius_ms(text: str):
    """(mz, intensity) array of one SIRIUS .ms file: the peaks of its >ms2 / >collision blocks."""
    peaks, inside = [], False
    for line in text.splitlines():
        if line.startswith(">"):
            inside = line.startswith((">ms2", ">collision"))
        elif inside and line[:1].isdigit():
            m = PAIR.match(line)
            if m:
                peaks.append((float(m.group(1)), float(m.group(2))))
    return np.array(peaks) if peaks else None


def massbank_human_spectra(dirpath: Path, n_zips: int = 4):
    """Spectra from the first few HSA*.zip files (one SIRIUS .ms file per spectrum)."""
    for z in sorted(dirpath.glob("HSA*.zip"))[:n_zips]:
        with zipfile.ZipFile(z) as zz:
            for name in zz.namelist():
                if name.endswith(".ms"):
                    yield sirius_ms(zz.open(name).read().decode("utf-8", "replace"))


def mzvault_spectra(path: Path):
    """Spectra of an mzVault SQLite library: blobMass and blobIntensity are little-endian float64 arrays."""
    import sqlite3
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    for bm, bi in con.execute("select blobMass, blobIntensity from SpectrumTable"):
        if bm and bi:
            yield np.column_stack([np.frombuffer(bm, dtype="<f8"), np.frombuffer(bi, dtype="<f8")])
    con.close()


def r_objects():
    """The `rdata` package when installed (run with `uv run --with rdata`), else None."""
    try:
        import rdata
        return rdata
    except ImportError:
        print("R libraries skipped: run with `uv run --with rdata --no-sync python -I scripts/peak_stats.py`", file=sys.stderr)
        return None


def snyder_spectra(path: Path, rdata):
    """Spectra of a metid databaseClass .rda: spectra.data -> polarity -> compound -> energy -> data.frame(mz, intensity)."""
    obj = next(iter(rdata.conversion.convert(rdata.parser.parse_file(path)).values()))
    for polarity in getattr(obj, "spectra.data").values():
        for compound in polarity.values():
            for df in compound.values():
                yield np.column_stack([np.asarray(df["mz"], float), np.asarray(df["intensity"], float)])


def margherita_spectra(path: Path, rdata):
    """Spectra of margheRita's mRlib_peaks_list.rds: one entry per library spectrum with a (n, 3) peaks array."""
    with tarfile.open(path) as t:
        member = next(m for m in t.getmembers() if m.name.endswith("mRlib_peaks_list.rds"))
        lib = rdata.conversion.convert(rdata.parser.parse_data(t.extractfile(member).read()))
    for entry in lib.values():
        peaks = np.asarray(entry["peaks"], float)
        if peaks.ndim == 2 and peaks.shape[1] >= 2:
            yield peaks[:, :2]


def parquet_list_spectra(table, n_max: int):
    """Spectra from a parquet table with peak-list columns named like `*mzs` and `*intensities`, stored either as
    arrow lists or as JSON strings (TIMS-Bench uses both)."""
    import json
    cols = table.schema.names
    mz_col = next(c for c in cols if c.lower().endswith("mzs"))
    it_col = next(c for c in cols if "intens" in c.lower())
    for m, i in zip(table.column(mz_col).to_pylist()[:n_max], table.column(it_col).to_pylist()[:n_max]):
        m = json.loads(m) if isinstance(m, str) else m
        i = json.loads(i) if isinstance(i, str) else i
        if m and i:
            yield np.column_stack([np.asarray(m, float), np.asarray(i, float)])


def tims_bench_sources(path: Path, n_max: int):
    """(name, spectra) for TIMS-Bench's spike-in library, its REFRAME library and two of its study MGFs."""
    with zipfile.ZipFile(path) as z:
        for member in ("data_clean_tmp/library_spectra/plant_spikein_lib.pq", "data_clean_tmp/library_spectra/reframe_spikein_lib.pq"):
            table = pq.read_table(io.BytesIO(z.open(member).read()))
            yield f"tims_bench: {Path(member).name}", list(parquet_list_spectra(table, n_max))
        mgfs = [m for m in z.namelist() if m.endswith("_iimn_fbmn.mgf")]
        for m in mgfs[:2]:
            yield f"tims_bench study: {Path(m).name}", list(mgf(z.open(m).read(READ_LIMIT).decode("utf-8", "replace")))


def new_sources():
    """(name, spectra iterator) for every raw library under data/ with a text peak format."""
    d = DATA
    if (d / "massbank_2026.03/MassBank_NISTformat.msp").exists():
        yield "massbank_2026.03", msp(read(d / "massbank_2026.03/MassBank_NISTformat.msp"))
    if (d / "gnps_library/GNPS-LIBRARY.mgf").exists():
        yield "gnps_library", mgf(read(d / "gnps_library/GNPS-LIBRARY.mgf"))
    for f in sorted((d / "gnps_small_libraries").glob("*.mgf")):
        yield f"gnps_small_libraries: {f.stem}", mgf(read(f))
    for f in sorted((d / "gnps_reframe_orbitrap").glob("*.mgf")):
        yield f"gnps_reframe_orbitrap: {f.stem}", mgf(read(f))
    for name, rel in [("multims2", "multims2/multims2_spectra.mgf"), ("boku_flavonoids", "boku_flavonoids/in-house_MSMS_library.mgf"),
                      ("utrecht_endogenous", "utrecht_endogenous/UU_QE_Metabolomics_Standards_Lib_noRT_public.mgf")]:
        if (d / rel).exists():
            yield name, mgf(read(d / rel))
    for name, rel in [("expolib: ESI+", "expolib/ExpoLib1.0_ESI+.msp"), ("expolib: ESI-", "expolib/ExpoLib1.0_ESI-.msp"),
                      ("cbio_inhouse", "cbio_inhouse/CBIO_Standards.msp")]:
        if (d / rel).exists():
            yield name, msp(read(d / rel))
    tgz = d / "casmi2022/casmi_2022.tgz"
    if tgz.exists():
        with tarfile.open(tgz) as t:
            members = [m for m in t.getnames() if m.endswith(".msp")]
        yield "casmi2022 (all runs)", (s for m in members for s in msp(read(tgz, m)))
    cz = d / "cembio_oxylipins/MSMS_libraries.zip"
    if cz.exists():
        for m in zip_members(cz, ".mgf"):
            yield f"cembio_oxylipins: {Path(m).name}", mgf(read(cz, m))
    for z in sorted((d / "mona_natural_products").glob("*-msp.zip")):
        yield f"mona_natural_products: {z.name.replace('MoNA-export-', '').replace('-msp.zip', '')}", msp(read(z, zip_members(z, ".msp")[0]))
    clead = d / "clead/Library .msp.zip"
    if clead.exists() and zipfile.is_zipfile(clead):
        for m in zip_members(clead, ".msp"):
            yield f"clead: {Path(m).name}", msp(read(clead, m))
    if (d / "massbank_human").exists():
        yield "massbank_human (SIRIUS .ms, first 4 zips)", massbank_human_spectra(d / "massbank_human")
    for name, rel in [("luebeck_ms2 (mzVault)", "luebeck_ms2/MS2_library.db"),
                      ("plant_metabolite_library (mzVault)", "plant_metabolite_library/Creation of a Plant Metabolite Spectral Library for Untargeted and targeted Metabolomics.db")]:
        if (d / rel).exists():
            yield name, mzvault_spectra(d / rel)
    rdata = r_objects()
    if rdata is not None:
        for f in sorted((d / "snyder_ms2").glob("*.rda")):
            yield f"snyder_ms2: {f.stem}", snyder_spectra(f, rdata)
        if (d / "margherita/margheRita-0.6.tar.gz").exists():
            yield "margherita: mRlib_peaks_list", margherita_spectra(d / "margherita/margheRita-0.6.tar.gz", rdata)
    tb = d / "tims_bench/data_clean_2026-06-23.zip"
    if tb.exists() and zipfile.is_zipfile(tb):
        yield from tims_bench_sources(tb, 2500)
    # enveda180_public: the filtered parquet carries metadata only (no peak lists); its spectra are train's enveda-180 rows


def main() -> None:
    """Print the table."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=2500, help="spectra sampled per source")
    ap.add_argument("--markdown", action="store_true", help="markdown table instead of aligned text")
    args = ap.parse_args()
    rows = []
    for name, spectra in list(train_sources(args.n)) + list(new_sources()):
        try:
            r = stats(spectra, args.n)
        except Exception as e:  # noqa: BLE001 - report and continue
            print(f"{name}: ERROR {type(e).__name__}: {str(e)[:100]}", file=sys.stderr)
            continue
        if r:
            rows.append((name, r))
    if args.markdown:
        print("| source | spectra sampled | peaks p50 | p90 | max | share > 500 peaks | real peaks (≥ 1% of base) | peaks for 95% of intensity |")
        print("|---|---|---|---|---|---|---|---|")
        for name, r in rows:
            print(f"| {name} | {r['n']:,} | {r['p50']} | {r['p90']} | {r['max']:,} | {r['gt500']:.1%} | {r['real']} | {r['for95']} |")
    else:
        print(f"{'source':58s} {'n':>5s} {'p50':>5s} {'p90':>5s} {'max':>6s} {'>500':>6s} {'real':>5s} {'95%':>5s}")
        for name, r in rows:
            print(f"{name:58s} {r['n']:5d} {r['p50']:5d} {r['p90']:5d} {r['max']:6d} {r['gt500']:6.1%} {r['real']:5d} {r['for95']:5d}")


if __name__ == "__main__":
    main()
