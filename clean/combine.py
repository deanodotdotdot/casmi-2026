"""Combine the cleaned train and the cleaned sources into one deduplicated table.

A row is dropped when a row of higher precedence has the same molecule key, adduct and instrument class and either
the same peak fingerprint or a cosine >= 0.99 (0.01 Da bins, 50 strongest peaks, square-root intensities).
Precedence: train, then the sources in ingestion order (clean.sources.YES_ORDER, then FLAGGED_ORDER); within a
source a row with a known energy beats one without, then file order. Writes build/clean/combined.parquet and
results/clean/combined.json (per-source drop counts, the observation-key check, the precursor re-check, the
acceptance checks). With --include-flagged the outputs are combined_flagged.*.

Run: .venv/bin/python -I clean/combine.py [--include-flagged] [--processes N]
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import argparse
import json
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import scipy.sparse as sp

from clean import BUILD, RESULTS
from clean import adducts as A
from clean.chem import normalize_many
from clean.peaks import fingerprint
from clean.schema import SCHEMA, validate
from clean.sources import FLAGGED_ORDER, YES_ORDER, output_name

COSINE_DUPLICATE = 0.99
TOP_PEAKS = 50


def _vectors(table: pa.Table) -> sp.csr_matrix:
    """Unit sparse vectors: 0.01 Da bins of the 50 strongest peaks, square-root intensities."""
    mzs, its = table.column("ms2_mzs").combine_chunks(), table.column("ms2_normalized_intensities").combine_chunks()
    off = mzs.offsets.to_numpy()
    fm, fi = mzs.flatten().to_numpy(zero_copy_only=False), its.flatten().to_numpy(zero_copy_only=False)
    rows, cols, vals, fps = [], [], [], []
    for i in range(table.num_rows):
        m, w = fm[off[i]:off[i + 1]], fi[off[i]:off[i + 1]]
        fps.append(fingerprint(m, w))
        if len(m) > TOP_PEAKS:
            top = np.argsort(-w, kind="stable")[:TOP_PEAKS]
            m, w = m[top], w[top]
        w = np.sqrt(w)
        b = np.round(m * 100).astype(np.int64)
        acc = defaultdict(float)
        for bb, ww in zip(b, w):
            acc[int(bb)] += ww
        norm = np.sqrt(sum(v * v for v in acc.values()))
        for bb, ww in acc.items():
            rows.append(i); cols.append(bb); vals.append(ww / norm)
    return sp.csr_matrix((vals, (rows, cols)), shape=(table.num_rows, 300000)), fps


def dedup(table: pa.Table, source_of: np.ndarray, rank: np.ndarray):
    """Keep mask and per-row (keeper source, rule) for the dropped rows."""
    key = pd.Series(table.column("molecule_key").to_pylist()).astype(str) + "|" + pd.Series(table.column("adduct").to_pylist()) + "|" + pd.Series(table.column("instrument_class").to_pylist())
    group = pd.factorize(key)[0]
    X, fps = _vectors(table)
    df = pd.DataFrame({"group": group, "fp": fps, "rank": rank, "idx": np.arange(table.num_rows)})
    df = df.sort_values(["group", "rank", "idx"]).reset_index(drop=True)
    keep = np.ones(table.num_rows, bool)
    dropped_by = {}
    # 1. exact fingerprint duplicates within a group: the best-ranked row keeps
    first = df.drop_duplicates(["group", "fp"], keep="first").set_index(["group", "fp"])["idx"]
    keeper = first.reindex(pd.MultiIndex.from_frame(df[["group", "fp"]])).to_numpy()
    for i, k in zip(df["idx"].to_numpy(), keeper):
        if i != k:
            keep[i] = False
            dropped_by[i] = (int(k), "fingerprint")
    # 2. cosine >= 0.99 among the survivors of a group, in rank order
    surv = df[keep[df["idx"].to_numpy()]]
    for g, members in surv.groupby("group")["idx"]:
        idx = members.to_numpy()
        if len(idx) < 2:
            continue
        sub = X[idx]
        s = (sub @ sub.T).toarray()
        kept_local = []
        for j in range(len(idx)):
            hit = next((i for i in kept_local if s[i, j] >= COSINE_DUPLICATE), None)
            if hit is None:
                kept_local.append(j)
            else:
                keep[idx[j]] = False
                dropped_by[int(idx[j])] = (int(idx[hit]), "cosine")
    return keep, dropped_by


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--include-flagged", action="store_true")
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    args = ap.parse_args()
    t0 = time.time()
    order = ["train"] + YES_ORDER + (FLAGGED_ORDER if args.include_flagged else [])
    tables, source_of, rank = [], [], []
    missing = [n for n in order if not (BUILD / f"{output_name(n)}.parquet").exists()]
    if missing:
        print("missing cleaned sources (run clean_source first):", missing, file=sys.stderr)
        order = [n for n in order if n not in missing]
    for s, name in enumerate(order):
        t = pq.read_table(BUILD / f"{output_name(name)}.parquet")
        n = t.num_rows
        energy_known = np.array([v is not None for v in t.column("collision_energy_ev").to_pylist()])
        rank.append(s * 10 ** 12 + (~energy_known).astype(np.int64) * 10 ** 9 + np.arange(n))
        source_of += [name] * n
        tables.append(t)
        print(f"{name}: {n:,} rows", file=sys.stderr, flush=True)
    table = pa.concat_tables(tables)
    source_of, rank = np.array(source_of), np.concatenate(rank)
    print(f"combined input {table.num_rows:,} rows; deduplicating", file=sys.stderr, flush=True)
    keep, dropped_by = dedup(table, source_of, rank)
    ingest = np.array(table.column("ingest_lib").to_pylist())
    report_sources = {}
    for name in order:
        m = source_of == name
        d = Counter()
        for i in np.flatnonzero(m & ~keep):
            k, rule = dropped_by[int(i)]
            d[f"{rule}:{source_of[k]}"] += 1
        report_sources[name] = {"rows_in": int(m.sum()), "kept": int((m & keep).sum()), "dropped": int((m & ~keep).sum()), "dropped_by": dict(d.most_common())}
    train_libs = {}
    for lib in sorted(set(ingest[source_of == "train"])):
        m = (source_of == "train") & (ingest == lib)
        train_libs[lib] = {"rows_in": int(m.sum()), "dropped": int((m & ~keep).sum())}
    out = table.filter(pa.array(keep))
    # observation keys unique?
    okeys = out.column("observation_key").to_pylist()
    dup_keys = len(okeys) - len(set(okeys))
    # the audit's precursor check, re-run on the combined table
    smiles = out.column("normalized_smiles").to_pylist()
    chem = normalize_many(set(smiles), args.processes)
    adduct, pm = out.column("adduct").to_pylist(), out.column("precursor_mz").to_numpy()
    ppm = np.array([A.ppm_error(p, chem[s]["exact_mass"], a) if chem.get(s) else np.nan for s, a, p in zip(smiles, adduct, pm)])
    precursor = {"rows": len(ppm), "within_20ppm": int((np.abs(ppm) <= 20).sum()), "share": float((np.abs(ppm) <= 20).mean()),
                 "median_abs_ppm": float(np.nanmedian(np.abs(ppm)))}
    stem = "combined_flagged" if args.include_flagged else "combined"
    pq.write_table(out, BUILD / f"{stem}.parquet", compression="zstd")
    report = {"inputs": order, "rows_in": table.num_rows, "rows_out": out.num_rows, "dropped": int((~keep).sum()),
              "rule": {"group": "molecule_key + adduct + instrument_class", "exact": "same 20-peak fingerprint", "cosine": f">= {COSINE_DUPLICATE}, 0.01 Da bins, {TOP_PEAKS} strongest peaks, sqrt intensities"},
              "sources": report_sources, "train_by_ingest_lib": train_libs, "observation_key_duplicates": dup_keys, "precursor_check": precursor,
              "rows_by_ingest_lib": dict(Counter(out.column("ingest_lib").to_pylist()).most_common()),
              "distinct_molecule_keys": len(set(out.column("molecule_key").to_pylist())), "validation": validate(out), "elapsed_s": round(time.time() - t0, 1)}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{stem}.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("rows_in", "rows_out", "dropped", "observation_key_duplicates", "precursor_check", "distinct_molecule_keys", "elapsed_s")}))
    print("validation:", json.dumps(report["validation"]))
    for name, r in report_sources.items():
        print(f"  {name:70s} in {r['rows_in']:>9,}  kept {r['kept']:>9,}  dropped {r['dropped']:>7,}  {dict(list(r['dropped_by'].items())[:4])}")


if __name__ == "__main__":
    main()
