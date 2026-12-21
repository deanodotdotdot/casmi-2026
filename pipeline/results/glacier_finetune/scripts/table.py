"""The training table of the GLACIER fine-tune: measured spectra of the cleaned table, as GLACIER's term reads a
spectrum, without the molecules that must stay out of training.

  .venv/bin/python -I pipeline/results/glacier_finetune/scripts/table.py [--processes 8]

Reads the main checkout's build/clean/combined.parquet (a parquet file, read with a parser). Writes this checkout's
build/glacier_finetune/table/: spectra.parquet (one row per spectrum, no peaks), peaks_mz.npy and peaks_w.npy (the
peaks of all spectra, one after another), offsets.npy (row i's peaks are [offsets[i], offsets[i + 1])), record.json.

What a row is:
- a spectrum whose adduct GLACIER has a slot for (ADDUCTS: our name -> GLACIER's), with at least one collision energy
  above 0 eV, of a molecule GLACIER can read (its elements, at most 100 heavy atoms);
- its peaks are the ones the term compares (pipeline/isomer_rank/simulated.py, peaks_of): at or above 0.5 % of the
  base peak, at or below the compared ion minus 1.5 Da, the 60 strongest, square-rooted and scaled to unit length;
  for [M+Na]+ and [M+K]+, which the term does not compare, the same rule with the precursor as the compared ion;
- at least MIN_PEAKS peaks are left.

Left out of training: every molecule of legacy-pipeline/benchmark/frozen/exclude_keys.txt (the 5,806 keys the ranker's
training left out: every molecule of the first dev sets, which hold the evaluation datasets' never-seen molecules and
the held-out list) and exclude_alias_keys.txt, by the molecule's key and by its InChIKey's first block.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.isomer_rank import simulated as S  # noqa: E402

CLEAN = INPUTS / "clean" / "combined.parquet"
FROZEN = ROOT / "legacy-pipeline" / "benchmark" / "frozen"
TABLE = OUT / "glacier_finetune" / "table"
ADDUCTS = {"[M+H]+": "[M+H]+", "[M+Na]+": "[M+Na]+", "[M+K]+": "[M+K]+", "[M+NH4]+": "[M+NH4]+", "[M-H2O+H]+": "[M-H2O+H]+",
           "[M-2H2O+H]+": "[M+H-2H2O]+", "[M-H]-": "[M-H]-", "[M+Cl]-": "[M+Cl]-", "[M+CH2O2-H]-": "[M+CHO2]-", "[M-H2O-H]-": "[M-H2O-H]-"}
INSTRUMENT = {"timsTOF": "QTOF", "QTOF": "QTOF", "Orbitrap": "Orbitrap"}  # any other class: "Unknown"
MIN_PEAKS = 3
MAX_ENERGY = 200.0


def excluded() -> set:
    keys = set()
    for name in ("exclude_keys.txt", "exclude_alias_keys.txt"):
        keys |= {x.strip() for x in (FROZEN / name).read_text().split() if x.strip() and not x.startswith("#")}
    return keys


def _normalize(smiles: list) -> list:
    from rdkit import Chem
    from pipeline.glacier._chem import normalize_smiles
    out = []
    for s in smiles:
        c = normalize_smiles(s)
        if c is None:
            out.append((None, 0, False))
            continue
        m = Chem.MolFromSmiles(c)
        elements = {a.GetSymbol() for a in m.GetAtoms()}
        out.append((c, m.GetNumAtoms(), elements <= {"C", "O"}))
    return out


def target(mz, it, precursor_mz, adduct):
    """The peaks GLACIER's term compares: (cut, m/z, unit sqrt weights), or None."""
    if adduct in S.FAMILY:
        return S.peaks_of(mz, it, precursor_mz, adduct)
    return S.peaks_of(mz, it, precursor_mz, "[M+H]+")  # [M+Na]+, [M+K]+: the same rule, the precursor as the compared ion


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=8)
    args = ap.parse_args()
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    t0 = time.time()
    ex = excluded()
    cols = ["ingest_lib", "normalized_smiles", "inchikey14", "molecule_key", "adduct", "instrument_class", "precursor_mz",
            "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"]
    f = pq.ParquetFile(CLEAN)
    counts = {"rows": 0, "adduct_without_a_slot": 0, "no_energy": 0, "left_out_molecule": 0, "glacier_cannot_read": 0, "too_few_peaks": 0, "kept": 0}
    meta = {k: [] for k in ("ingest_lib", "molecule_key", "smiles", "adduct", "instrument", "energies", "precursor_mz", "cut", "heavy_atoms", "cho_only")}
    all_mz, all_w, lengths = [], [], []
    canon: dict = {}
    with mp.Pool(args.processes) as pool:
        for batch in f.iter_batches(batch_size=100_000, columns=cols):
            d = batch.to_pydict()
            n = len(d["adduct"])
            counts["rows"] += n
            todo = sorted({s for s in d["normalized_smiles"] if s is not None and s not in canon})
            if todo:
                parts = [todo[i:i + 500] for i in range(0, len(todo), 500)]
                for part, res in zip(parts, pool.map(_normalize, parts)):
                    canon.update(zip(part, res))
            for i in range(n):
                a = d["adduct"][i]
                if a not in ADDUCTS:
                    counts["adduct_without_a_slot"] += 1
                    continue
                e = [float(x) for x in (d["collision_energy_ev"][i] or []) if x is not None and np.isfinite(x) and 0 < x <= MAX_ENERGY]
                if not e:
                    counts["no_energy"] += 1
                    continue
                if d["molecule_key"][i] in ex or d["inchikey14"][i] in ex:
                    counts["left_out_molecule"] += 1
                    continue
                c = canon.get(d["normalized_smiles"][i], (None, 0, False))
                if c[0] is None:
                    counts["glacier_cannot_read"] += 1
                    continue
                p = target(d["ms2_mzs"][i], d["ms2_normalized_intensities"][i], d["precursor_mz"][i], a)
                if p is None or len(p[1]) < MIN_PEAKS:
                    counts["too_few_peaks"] += 1
                    continue
                counts["kept"] += 1
                meta["ingest_lib"].append(d["ingest_lib"][i]); meta["molecule_key"].append(d["molecule_key"][i]); meta["smiles"].append(c[0])
                meta["adduct"].append(ADDUCTS[a]); meta["instrument"].append(INSTRUMENT.get(d["instrument_class"][i], "Unknown"))
                meta["energies"].append(sorted(set(e))); meta["precursor_mz"].append(float(d["precursor_mz"][i])); meta["cut"].append(float(p[0]))
                meta["heavy_atoms"].append(int(c[1])); meta["cho_only"].append(bool(c[2]))
                all_mz.append(p[1].astype(np.float64)); all_w.append(p[2].astype(np.float32)); lengths.append(len(p[1]))
            print(f"{counts['rows']:,} rows read, {counts['kept']:,} kept, {time.time() - t0:.0f} s", flush=True)
    TABLE.mkdir(parents=True, exist_ok=True)
    np.save(TABLE / "peaks_mz.npy", np.concatenate(all_mz))
    np.save(TABLE / "peaks_w.npy", np.concatenate(all_w))
    np.save(TABLE / "offsets.npy", np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64))
    table = pa.table({"ingest_lib": pa.array(meta["ingest_lib"]).dictionary_encode(), "molecule_key": meta["molecule_key"], "smiles": meta["smiles"],
                      "adduct": pa.array(meta["adduct"]).dictionary_encode(), "instrument": pa.array(meta["instrument"]).dictionary_encode(),
                      "energies": pa.array(meta["energies"], pa.list_(pa.float32())), "precursor_mz": meta["precursor_mz"], "cut": meta["cut"],
                      "heavy_atoms": pa.array(meta["heavy_atoms"], pa.int16()), "cho_only": meta["cho_only"]})
    pq.write_table(table, TABLE / "spectra.parquet")
    by = lambda col: {str(k): int(v) for k, v in zip(*np.unique(np.asarray(meta[col]), return_counts=True))}  # noqa: E731
    keys = np.asarray(meta["molecule_key"]); cho = np.asarray(meta["cho_only"])
    record = {"source": str(CLEAN), "counts": counts, "left_out_keys": len(ex), "molecules": int(len(set(keys))),
              "molecules_cho_only": int(len(set(keys[cho]))), "spectra_cho_only": int(cho.sum()), "by_adduct": by("adduct"), "by_instrument": by("instrument"),
              "peaks": int(sum(lengths)), "rule": "peaks as GLACIER's term compares them (simulated.peaks_of); energies above 0 eV",
              "left_out": "exclude_keys.txt and exclude_alias_keys.txt of legacy-pipeline/benchmark/frozen, by molecule_key and by inchikey14",
              "seconds": round(time.time() - t0, 1)}
    (TABLE / "record.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
