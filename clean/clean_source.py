"""Clean one source into build/clean/<name>.parquet and report the counts per step in results/clean/<name>.json.

Run: .venv/bin/python -I clean/clean_source.py <source> [--processes N]      (names: --list)
     .venv/bin/python -I clean/clean_source.py train                         (row groups in parallel)
     .venv/bin/python -I clean/clean_source.py test                          (peak cleaning of test.parquet only)
     uv run --with rdata --no-sync python -I clean/clean_source.py snyder_ms2  (the R-format sources)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import argparse
import json
import pickle
import shutil
import time
from collections import Counter
from multiprocessing import get_context

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from clean import BUILD, DATA, RESULTS
from clean import readers as R
from clean.chem import normalize_many
from clean.convert import STAGES, Context, convert, relative_intensities
from clean.peaks import PARAMS, clean_peaks
from clean.schema import SCHEMA, to_table, validate
from clean.sources import SOURCES, Source, output_name

_READERS = {"mgf": (R.iter_mgf, R.mgf_fields), "msp": (R.iter_msp, R.msp_fields)}


# ---- file sources ----
def load_records(src: Source) -> list[dict]:
    """Every record of the source's files as a raw record dict (fields, peaks, meta, provenance)."""
    recs = []
    for path, member, fmt in src.files:
        if fmt in _READERS:
            it, default_fields = _READERS[fmt]
            records = it(R.read_text(path, member))
        elif fmt == "tims":
            records, default_fields = R.iter_tims_bench_plant(path), None
        elif fmt == "snyder":
            records, default_fields = R.iter_snyder(path), None
        elif fmt == "margherita":
            records, default_fields = R.iter_margherita(path), None
        elif fmt == "casmi2022":
            from clean.casmi2022 import iter_casmi2022
            records, default_fields = iter_casmi2022(path), None
        else:
            raise ValueError(fmt)
        fields = src.fields or default_fields
        for i, (meta, peaks) in enumerate(records):
            rec = fields(meta)
            rec.update(meta=meta, peaks=peaks, file=str(path), source_id=src.source_id(meta, i, str(path)), flags=[])
            rec["licence"] = src.licence(rec) if callable(src.licence) else src.licence
            rec["ingest_lib"] = src.ingest_lib(rec) if callable(src.ingest_lib) else src.ingest_lib
            recs.append(rec)
    return recs


def run_file_source(src: Source, processes: int) -> dict:
    t0 = time.time()
    recs = load_records(src)
    rel = src.relative_intensities if src.relative_intensities is not None else relative_intensities(recs)
    chem = normalize_many([r.get("smiles") or r.get("inchi") for r in recs], processes)
    lookup = None
    if src.structure_lookup:
        from clean.lookup import resolver
        lookup = resolver()
    ctx = Context(chem, lookup, rel)
    rows = [row for row in (convert(r, src, ctx) for r in recs) if row is not None]
    table = to_table(rows)
    out = BUILD / f"{output_name(src.name)}.parquet"
    BUILD.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out, compression="zstd")
    report = _report(src, len(recs), ctx, table, time.time() - t0)
    report["relative_intensities"] = rel
    report["structures"] = {"distinct_strings": len(chem), "parsed": sum(v is not None for v in chem.values())}
    return report


# ---- train: row groups in parallel ----
_W: dict = {}


def _train_init(chem_path: str):
    with open(chem_path, "rb") as f:
        _W["chem"] = pickle.load(f)


def _train_rows(table: pa.Table, start: int):
    """Raw record dicts of a slice of train.parquet; peaks taken through the list offsets, not Python lists."""
    cols = {c: table.column(c).to_pylist() for c in table.schema.names if c not in ("ms2_mzs", "ms2_normalized_intensities")}
    mzs, its = table.column("ms2_mzs").combine_chunks(), table.column("ms2_normalized_intensities").combine_chunks()
    off = mzs.offsets.to_numpy()
    fm, fi = mzs.flatten().to_numpy(zero_copy_only=False), its.flatten().to_numpy(zero_copy_only=False)
    for i in range(table.num_rows):
        pk = np.column_stack([fm[off[i]:off[i + 1]], fi[off[i]:off[i + 1]]]) if off[i + 1] > off[i] else None
        yield {"smiles": cols["normalized_smiles"][i], "inchi": None, "inchikey": cols["inchikey"][i], "name": None, "precursor_mz": cols["precursor_mz"][i],
               "adduct": cols["adduct"][i], "adduct_orig": cols["adduct_orig"][i], "polarity": cols["ionization_mode"][i], "instrument": cols["instrument_type"][i],
               "ce": cols["collision_energy_orig"][i], "ev": cols["collision_energy_ev"][i], "ce_units": cols["collision_energy_orig_units"][i],
               "activation": None, "ms_level": 2.0, "peaks": pk, "base_peak": cols["base_peak_intensity"][i], "source_id": f"train:{start + i}",
               "licence": "competition", "ingest_lib": cols["ingest_lib"][i], "flags": [], "meta": {}}


def _train_worker(rg: int) -> dict:
    pf = pq.ParquetFile(DATA / "competition" / "train.parquet")
    start = sum(pf.metadata.row_group(i).num_rows for i in range(rg))
    table = pf.read_row_group(rg)
    src = SOURCES["train"]
    ctx = Context(_W["chem"], None, False)
    rows = []
    for s in range(0, table.num_rows, 20000):
        rows += [row for row in (convert(r, src, ctx) for r in _train_rows(table.slice(s, 20000), start + s)) if row is not None]
    part = BUILD / "train_parts" / f"part-{rg:03d}.parquet"
    part.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(to_table(rows), part, compression="zstd")
    return {"rg": rg, "read": table.num_rows, "kept": len(rows), "dropped": dict(ctx.dropped), "unmapped": dict(ctx.unmapped),
            "polarity_conflicts": ctx.polarity_conflicts}


def run_train(processes: int) -> dict:
    t0 = time.time()
    src = SOURCES["train"]
    pf = pq.ParquetFile(DATA / "competition" / "train.parquet")
    smiles = pf.read(columns=["normalized_smiles"]).column(0).unique().to_pylist()
    print(f"train: {pf.metadata.num_rows:,} rows, {len(smiles):,} distinct structures; normalising", file=sys.stderr, flush=True)
    chem = normalize_many(smiles, processes)
    BUILD.mkdir(parents=True, exist_ok=True)
    chem_path = BUILD / "train_chem.pkl"
    with open(chem_path, "wb") as f:
        pickle.dump(chem, f)
    print(f"structures done in {time.time() - t0:.0f}s; converting {pf.num_row_groups} row groups", file=sys.stderr, flush=True)
    with get_context("spawn").Pool(processes, initializer=_train_init, initargs=(str(chem_path),)) as pool:
        parts = pool.map(_train_worker, range(pf.num_row_groups), chunksize=1)
    ctx = Context(chem, None, False)
    for p in parts:
        ctx.dropped.update(p["dropped"]); ctx.unmapped.update(p["unmapped"]); ctx.polarity_conflicts += p["polarity_conflicts"]
    out = BUILD / "train.parquet"
    with pq.ParquetWriter(out, SCHEMA, compression="zstd") as w:
        for rg in range(pf.num_row_groups):
            w.write_table(pq.read_table(BUILD / "train_parts" / f"part-{rg:03d}.parquet"))
    shutil.rmtree(BUILD / "train_parts")
    chem_path.unlink()
    table = pq.read_table(out)
    report = _report(src, pf.metadata.num_rows, ctx, table, time.time() - t0)
    report["structures"] = {"distinct_strings": len(chem), "parsed": sum(v is not None for v in chem.values()),
                            "inchikey14_changed": None, "molecule_key_differs_from_inchikey14": int(sum(1 for v in chem.values() if v and v["molecule_key"] != v["inchikey14"]))}
    return report


# ---- test.parquet: the peak cleaning only ----
def run_test() -> dict:
    t0 = time.time()
    t = pq.read_table(DATA / "competition" / "test.parquet")
    mzs, its = t.column("ms2_mzs").combine_chunks(), t.column("ms2_normalized_intensities").combine_chunks()
    off = mzs.offsets.to_numpy()
    fm, fi = mzs.flatten().to_numpy(zero_copy_only=False), its.flatten().to_numpy(zero_copy_only=False)
    prec = t.column("precursor_mz").to_pylist()
    new_mz, new_it, n_raw, disc, n_peaks, empty = [], [], [], [], [], 0
    for i in range(t.num_rows):
        res = clean_peaks(fm[off[i]:off[i + 1]], fi[off[i]:off[i + 1]], prec[i]) if off[i + 1] > off[i] else None
        if res is None:
            empty += 1
            new_mz.append(np.array([])); new_it.append(np.array([])); n_raw.append(int(off[i + 1] - off[i])); disc.append(1.0); n_peaks.append(0)
        else:
            new_mz.append(res[0]); new_it.append(res[1]); n_raw.append(res[2]); disc.append(res[3]); n_peaks.append(len(res[0]))
    from clean.schema import _list_column
    t = t.drop_columns(["ms2_mzs", "ms2_normalized_intensities"]).append_column("ms2_mzs", _list_column(new_mz)).append_column("ms2_normalized_intensities", _list_column(new_it))
    t = t.append_column("num_peaks", pa.array(n_peaks, pa.int64())).append_column("peak_discarded_share", pa.array(disc, pa.float64())).append_column("peak_count_raw", pa.array(n_raw, pa.int64()))
    BUILD.mkdir(parents=True, exist_ok=True)
    pq.write_table(t, BUILD / "test.parquet", compression="zstd")
    return {"source": "test", "rows": t.num_rows, "empty_after_cleaning": empty, "peaks_median_raw": float(np.median(n_raw)), "peaks_median_clean": float(np.median(n_peaks)),
            "discarded_share_median": float(np.median(disc)), "params": PARAMS, "elapsed_s": round(time.time() - t0, 1)}


# ---- report ----
def _report(src: Source, n_read: int, ctx: Context, table: pa.Table, elapsed: float) -> dict:
    dropped = ctx.dropped
    by_stage = Counter()
    for k, v in dropped.items():
        by_stage[k.split(":")[0]] += v
    counts, remaining = {"read": n_read}, n_read
    for stage in STAGES[1:-1]:
        remaining -= by_stage.get(stage, 0)
        counts[f"after_{stage}"] = remaining
    counts["final"] = table.num_rows
    libs = Counter(table.column("ingest_lib").to_pylist())
    return {"source": src.name, "group": src.group, "files": [str(Path(p).relative_to(DATA)) + (f"::{m}" if m else "") for p, m, _ in src.files],
            "counts": counts, "dropped": dict(sorted(dropped.items())), "adducts_unmapped": dict(ctx.unmapped.most_common(60)),
            "adducts_inferred": dict(ctx.inferred_adducts), "polarity_conflicts": ctx.polarity_conflicts, "rows_by_ingest_lib": dict(libs),
            "adducts": dict(Counter(table.column("adduct").to_pylist()).most_common(25)), "instrument_classes": dict(Counter(table.column("instrument_class").to_pylist())),
            "activation": dict(Counter(table.column("activation").to_pylist())), "energy_units": dict(Counter(table.column("collision_energy_orig_units").to_pylist())),
            "licences": dict(Counter(table.column("licence").to_pylist())), "flags": dict(Counter(f for s in table.column("label_flags").to_pylist() if s for f in s.split(","))),
            "validation": validate(table), "peak_params": PARAMS, "elapsed_s": round(elapsed, 1), "notes": src.notes}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("source", nargs="?")
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list or not args.source:
        for k, s in SOURCES.items():
            print(f"{s.group:8s} {k}")
        return
    if args.source == "test":
        report = run_test()
    elif args.source == "train":
        report = run_train(args.processes)
    else:
        report = run_file_source(SOURCES[args.source], args.processes)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{output_name(args.source)}.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    c = report.get("counts", report)
    print(json.dumps({k: c[k] for k in c} if "counts" in report else report, default=str))
    if "validation" in report:
        print("validation:", json.dumps(report["validation"]))


if __name__ == "__main__":
    main()
