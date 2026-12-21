"""GLACIER's simulated spectra as a training table for the ranker's trainer.

The experiment (12 November 2026): does the contrastive ranker rank better when simulated [M+H]+ spectra of annotated
structures without a measured spectrum are mixed into its training? This script turns the simulator's store
(build/glacier/simulations/, contract `simulations/v1`; pipeline/glacier/README.md) into rows the archived trainer reads
as it reads the cleaned table (legacy: ranker/data.py, LIBRARY_COLUMNS).

  .venv/bin/python -I pipeline/results/simulated_finetune/scripts/training_table.py [--processes N] [--limit-shards N]

Per structure, four spectra: the simulations at 20, 35 and 60 eV, and their sum (each scaled to its base peak and added
per 0.01 Da bin, the archive's `summed`), which stands for a spectrum merged over the three energies. Every spectrum is

  1. cleaned with clean/peaks.py's `clean_peaks`, exactly as every reference and query spectrum is (peaks above the
     precursor + 2 Da dropped, points within 20 ppm merged, the 0.1 % floor, at most 300 peaks, base peak 1.0);
  2. cut to its 100 most intense peaks, the cut the trainer's `preprocess_spectrum` makes on every spectrum, so the
     model sees the same input as from the uncut list.

The precursor is `clean.adducts.precursor_mz(exact_mass, "[M+H]+")` on the list's mass of the structure as drawn. Left
out: a structure GLACIER did not simulate at all three energies, and a structure with a net formal charge (it is not
seen as [M+H]+). Nothing is added to make a simulation look measured (no noise, no dropped peaks).

Writes build/simulated_finetune/simulated_v1.parquet (the spectra: molecule_key, adduct, instrument_class,
collision_energy_ev, precursor_mz, ms2_mzs, ms2_normalized_intensities, and `variant`: 20, 35, 60 or sum),
build/simulated_finetune/simulated_v1_molecules.parquet (molecule_key, smiles, exact_mass) and the record
pipeline/results/simulated_finetune/training_table.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from clean.adducts import precursor_mz  # noqa: E402
from clean.peaks import clean_peaks  # noqa: E402

SIMS = ROOT / "build" / "glacier" / "simulations"
STRUCTURES = ROOT / "build" / "glacier" / "structures.parquet"
OUT = ROOT / "build" / "simulated_finetune"
RESULTS = ROOT / "pipeline" / "results" / "simulated_finetune"
ENERGIES = (20.0, 35.0, 60.0)
ADDUCT, INSTRUMENT_CLASS, N_PEAKS = "[M+H]+", "QTOF", 100
SCHEMA = pa.schema([("molecule_key", pa.string()), ("adduct", pa.string()), ("instrument_class", pa.string()),
                    ("collision_energy_ev", pa.list_(pa.float64())), ("precursor_mz", pa.float64()),
                    ("ms2_mzs", pa.list_(pa.float32())), ("ms2_normalized_intensities", pa.list_(pa.float32())), ("variant", pa.string())])


def summed(sims: list) -> tuple[np.ndarray, np.ndarray]:
    """Simulations at several energies summed: each scaled to its own base peak, intensities added per 0.01 Da bin, the
    m/z of the bin's strongest contribution (legacy: predict/scorers/glacier2/_scorer.py, `summed`)."""
    mz = np.concatenate([s[0] for s in sims])
    it = np.concatenate([s[1] / s[1].max() for s in sims])
    b = np.floor(mz * (149999 / 1500.0)).astype(np.int64)
    o = np.lexsort((-it, b))
    b, mz, it = b[o], mz[o], it[o]
    first = np.r_[True, b[1:] != b[:-1]]
    return mz[first], np.add.reduceat(it, np.flatnonzero(first))


def model_input_peaks(mz, it, precursor: float):
    """clean_peaks, then the trainer's cut to the N_PEAKS most intense in ascending m/z; None when nothing survives."""
    c = clean_peaks(mz, it, precursor)
    if c is None:
        return None
    mz, it = c[0], c[1]
    if len(mz) > N_PEAKS:
        keep = np.sort(np.argsort(it)[-N_PEAKS:])  # ranker/data.py, preprocess_spectrum
        mz, it = mz[keep], it[keep]
    return mz.astype(np.float32), it.astype(np.float32)


def net_charge(smiles: str):
    from rdkit import Chem
    m = Chem.MolFromSmiles(smiles)
    return None if m is None else Chem.GetFormalCharge(m)


def shard(k: int) -> dict:
    """Shard k of the three sets (the same structures in the same order) -> one part of the table and its counts."""
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    name = f"part-{k:05d}.parquet"
    parts = [pq.read_table(SIMS / f"MH_{e:g}eV" / name, columns=["molecule_key", "smiles", "glacier_smiles", "mz", "intensity"]).to_pydict() for e in ENERGIES]
    keys = parts[0]["molecule_key"]
    if any(p["molecule_key"] != keys for p in parts):
        raise RuntimeError(f"{name}: the three sets do not hold the same structures in the same order")
    mass = MASS  # molecule_key -> exact mass, set in the worker's initializer
    rows, mols = [], []
    c = {"structures": len(keys), "not_simulated": 0, "net_charged": 0, "emptied": 0, "kept": 0, "precursor_peak_at_20": 0,
         "peaks": {v: [] for v in ("20", "35", "60", "sum")}, "real_peaks": {v: [] for v in ("20", "35", "60", "sum")}}
    for i, key in enumerate(keys):
        if any(p["glacier_smiles"][i] is None or len(p["mz"][i]) == 0 for p in parts):
            c["not_simulated"] += 1
            continue
        smiles = parts[0]["smiles"][i]
        if net_charge(smiles) != 0:
            c["net_charged"] += 1
            continue
        pmz = precursor_mz(mass[key], ADDUCT)
        raw = [(np.asarray(p["mz"][i], np.float64), np.asarray(p["intensity"][i], np.float64)) for p in parts]
        variants = [(f"{e:g}", [e], r) for e, r in zip(ENERGIES, raw)] + [("sum", list(ENERGIES), summed(raw))]
        out = [(v, ev, model_input_peaks(r[0], r[1], pmz)) for v, ev, r in variants]
        if any(pk is None for _, _, pk in out):
            c["emptied"] += 1
            continue
        c["kept"] += 1
        c["precursor_peak_at_20"] += int(np.abs(raw[0][0] - pmz).min() <= 0.01)
        mols.append((key, smiles, mass[key]))
        for v, ev, (mz, it) in out:
            rows.append((key, ADDUCT, INSTRUMENT_CLASS, ev, pmz, mz, it, v))
            c["peaks"][v].append(len(mz))
            c["real_peaks"][v].append(int((it >= 0.01).sum()))
    t = pa.table({n: pa.array([r[j] for r in rows], SCHEMA.field(n).type) for j, n in enumerate(SCHEMA.names)}, schema=SCHEMA)
    (OUT / "parts").mkdir(parents=True, exist_ok=True)
    tmp = OUT / "parts" / (name + ".tmp")
    pq.write_table(t, tmp, compression="zstd")
    tmp.rename(OUT / "parts" / name)
    for kind in ("peaks", "real_peaks"):
        c[kind] = {v: [int(np.sum(x)), len(x), int(np.median(x)) if x else 0] for v, x in c[kind].items()}
    return {"k": k, "counts": c, "molecules": mols}


MASS: dict = {}


def _init() -> None:
    global MASS
    t = pq.read_table(STRUCTURES, columns=["molecule_key", "exact_mass"])
    MASS = dict(zip(t["molecule_key"].to_pylist(), t["exact_mass"].to_pylist()))


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--limit-shards", type=int, default=None, help="the first N shards only (a trial; writes simulated_trial.parquet)")
    args = ap.parse_args()
    t0 = time.time()
    n = len(list((SIMS / "MH_35eV").glob("part-*.parquet")))
    ks = list(range(n if args.limit_shards is None else min(n, args.limit_shards)))
    with get_context("spawn").Pool(args.processes, initializer=_init) as pool:
        res = sorted(pool.imap_unordered(shard, ks), key=lambda r: r["k"])
    name = "simulated_v1" if args.limit_shards is None else "simulated_trial"
    writer = pq.ParquetWriter(OUT / f"{name}.parquet", SCHEMA, compression="zstd")
    rows = 0
    for k in ks:
        t = pq.read_table(OUT / "parts" / f"part-{k:05d}.parquet")
        writer.write_table(t)
        rows += t.num_rows
    writer.close()
    mols = [m for r in res for m in r["molecules"]]
    pq.write_table(pa.table({"molecule_key": pa.array([m[0] for m in mols], pa.string()), "smiles": pa.array([m[1] for m in mols], pa.string()),
                             "exact_mass": pa.array([m[2] for m in mols], pa.float64())}), OUT / f"{name}_molecules.parquet", compression="zstd")
    for k in ks:
        (OUT / "parts" / f"part-{k:05d}.parquet").unlink()
    tot = {key: sum(r["counts"][key] for r in res) for key in ("structures", "not_simulated", "net_charged", "emptied", "kept", "precursor_peak_at_20")}
    stats = {}
    for v in ("20", "35", "60", "sum"):
        s = sum(r["counts"]["peaks"][v][0] for r in res)
        cnt = sum(r["counts"]["peaks"][v][1] for r in res)
        real = sum(r["counts"]["real_peaks"][v][0] for r in res)
        stats[v] = {"spectra": cnt, "peaks_kept_mean": round(s / max(cnt, 1), 1), "peaks_at_or_above_1pct_of_base_mean": round(real / max(cnt, 1), 1),
                    "peaks_kept_median_of_shard_medians": int(np.median([r["counts"]["peaks"][v][2] for r in res]))}
    doc = {"what": "GLACIER's simulated [M+H]+ spectra as a training table for the ranker's trainer", "written": time.strftime("%Y-%m-%d %H:%M"),
           "git_commit": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
           "energies_ev": list(ENERGIES), "variants": ["20", "35", "60", "sum"], "adduct": ADDUCT, "instrument_class": INSTRUMENT_CLASS, "peaks_cut": N_PEAKS,
           "shards": len(ks), "counts": tot, "spectra_rows": rows, "by_variant": stats,
           "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in (OUT / f"{name}.parquet", OUT / f"{name}_molecules.parquet")},
           "seconds": round(time.time() - t0, 1)}
    print(json.dumps(doc, indent=1))
    if args.limit_shards is None:
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / "training_table.json").write_text(json.dumps(doc, indent=1) + "\n")


if __name__ == "__main__":
    main()
