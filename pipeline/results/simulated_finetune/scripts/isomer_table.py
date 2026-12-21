"""The simulated isomers as training rows, and the table of run A: simulated_v1 plus the isomers, every simulated
molecule with its formula (pipeline/docs/isomer-synthetic-data.md).

  .venv/bin/python -I pipeline/results/simulated_finetune/scripts/isomer_table.py \
      --v1 <build/simulated_finetune/simulated_v1.parquet> [--isomers build/glacier/isomers] [--out build/simulated_finetune]

1. The isomers (`<isomers>/selected.parquet`, simulated as `<isomers>/simulations/MH_{20,35,60}eV/`), exactly as
   simulated_v1's structures were (training_table.shard): the three energies and their sum (training_table.summed),
   each cleaned with clean/peaks.py and cut to the 100 peaks the model reads (training_table.model_input_peaks), the
   precursor the [M+H]+ of the structure's exact mass; variants "20", "35", "60" and "sum". A structure GLACIER did not
   simulate at every energy, with a net charge, or with a spectrum the cleaning empties, is left out. The same four
   rows as the annotated structures, so that the energy of a spectrum does not tell an annotated positive from a
   PubChem-only one (the review of 12 November 2026).
2. simulated_v2.parquet: simulated_v1's rows, then the isomers'. simulated_v2_molecules.parquet: every molecule with
   molecule_key, smiles, exact_mass, formula_key (the isomer index's, structures.neutral_form), source ("annotated" for
   simulated_v1's, "pubchem_only" for the isomers) and np_likeness (the isomers'; null for simulated_v1's).

Records pipeline/results/simulated_finetune/isomer_table.json (--record).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from clean.adducts import precursor_mz  # noqa: E402
from training_table import ADDUCT, ENERGIES, INSTRUMENT_CLASS, SCHEMA, model_input_peaks, net_charge, summed  # noqa: E402

RESULTS = ROOT / "pipeline" / "results" / "simulated_finetune"


def _mass_and_formula(smiles: str) -> tuple[float, int]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    from pipeline.formula_to_isomer.structures import neutral_form
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    f = neutral_form(smiles)
    return (float(Descriptors.ExactMolWt(m)) if m is not None else float("nan")), (0 if f.drop else int(f.formula_key))


def _rows(task: tuple) -> tuple[list, dict]:
    """(keys, smiles, masses, per energy (mz lists, intensity lists)) of a shard -> the training rows of the structures
    that survive, four per structure, and the counts (training_table.shard's rule)."""
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    keys, smiles, masses, sims = task
    out, c = [], {"structures": len(keys), "not_simulated": 0, "net_charged": 0, "emptied": 0, "kept": 0}
    for i, k in enumerate(keys):
        if any(mz[i] is None or len(mz[i]) == 0 for mz, _ in sims) or not np.isfinite(masses[i]):
            c["not_simulated"] += 1
            continue
        if net_charge(smiles[i]) != 0:
            c["net_charged"] += 1
            continue
        pmz = precursor_mz(masses[i], ADDUCT)
        raw = [(np.asarray(mz[i], np.float64), np.asarray(it[i], np.float64)) for mz, it in sims]
        variants = [(f"{e:g}", [e], r) for e, r in zip(ENERGIES, raw)] + [("sum", list(ENERGIES), summed(raw))]
        pks = [(v, ev, model_input_peaks(r[0], r[1], pmz)) for v, ev, r in variants]
        if any(pk is None for _, _, pk in pks):
            c["emptied"] += 1
            continue
        c["kept"] += 1
        out += [(k, ADDUCT, INSTRUMENT_CLASS, ev, pmz, pk[0], pk[1], v) for v, ev, pk in pks]
    return out, c


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--v1", required=True, help="simulated_v1.parquet (its _molecules.parquet beside it)")
    ap.add_argument("--isomers", default=str(ROOT / "build" / "glacier" / "isomers"))
    ap.add_argument("--out", default=str(ROOT / "build" / "simulated_finetune"))
    ap.add_argument("--processes", type=int, default=24)
    ap.add_argument("--record", default=str(RESULTS / "isomer_table.json"))
    a = ap.parse_args()
    t0 = time.time()
    iso, out = Path(a.isomers), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sel = pq.read_table(iso / "selected.parquet", columns=["molecule_key", "smiles", "formula_key", "np_likeness"]).to_pandas()
    v1 = Path(a.v1)
    v1m = pq.read_table(v1.with_name(v1.stem + "_molecules.parquet")).to_pandas()
    with get_context("spawn").Pool(a.processes) as pool:
        iso_mf = pool.map(_mass_and_formula, sel.smiles.tolist(), chunksize=2000)
        v1_mf = pool.map(_mass_and_formula, v1m.smiles.tolist(), chunksize=2000)
    sel["exact_mass"] = [m for m, _ in iso_mf]
    v1m["formula_key"] = np.array([f for _, f in v1_mf], np.uint64)
    mass = dict(zip(sel.molecule_key, sel.exact_mass))
    smiles_of = dict(zip(sel.molecule_key, sel.smiles))
    print(f"masses and formulas: {len(sel):,} isomers, {len(v1m):,} simulated_v1 molecules ({time.time() - t0:.0f} s)", flush=True)
    # the isomers' rows, shard by shard: the three energies' shards hold the same structures in the same order
    dirs = [iso / "simulations" / f"MH_{e:g}eV" for e in ENERGIES]
    names = sorted(p.name for p in dirs[0].glob("part-*.parquet"))
    if any(sorted(p.name for p in d.glob("part-*.parquet")) != names for d in dirs[1:]):
        raise SystemExit("the three energies' simulations hold different shards")

    def tasks():
        for name in names:
            parts = [pq.read_table(d / name, columns=["molecule_key", "mz", "intensity"]).to_pydict() for d in dirs]
            keys = parts[0]["molecule_key"]
            if any(p["molecule_key"] != keys for p in parts):
                raise SystemExit(f"{name}: the three energies do not hold the same structures in the same order")
            yield keys, [smiles_of.get(k) for k in keys], [mass.get(k, float("nan")) for k in keys], [(p["mz"], p["intensity"]) for p in parts]
    rows, counts = [], {}
    with get_context("spawn").Pool(a.processes) as pool:
        for r, c in pool.imap(_rows, tasks()):
            rows += r
            for k, v in c.items():
                counts[k] = counts.get(k, 0) + v
    kept = {r[0] for r in rows}
    iso_t = pa.table({n: pa.array([r[j] for r in rows], SCHEMA.field(n).type) for j, n in enumerate(SCHEMA.names)}, schema=SCHEMA)
    pq.write_table(iso_t, out / "simulated_isomers_v1.parquet", compression="zstd")
    print(f"isomer rows: {iso_t.num_rows:,} for {len(kept):,} of {len(sel):,} selected; {counts} ({time.time() - t0:.0f} s)", flush=True)
    # run A's table: simulated_v1's rows, then the isomers'
    w = pq.ParquetWriter(out / "simulated_v2.parquet", SCHEMA, compression="zstd")
    f = pq.ParquetFile(v1)
    for b in f.iter_batches(batch_size=200_000):
        w.write_table(pa.Table.from_batches([b]).cast(SCHEMA))
    w.write_table(iso_t)
    w.close()
    s2 = sel[sel.molecule_key.isin(kept)]
    mols = pa.table({"molecule_key": pa.array(list(v1m.molecule_key) + list(s2.molecule_key), pa.string()),
                     "smiles": pa.array(list(v1m.smiles) + list(s2.smiles), pa.string()),
                     "exact_mass": pa.array(list(v1m.exact_mass) + list(s2.exact_mass), pa.float64()),
                     "formula_key": pa.array(list(v1m.formula_key) + list(s2.formula_key.astype(np.uint64)), pa.uint64()),
                     "source": pa.array(["annotated"] * len(v1m) + ["pubchem_only"] * len(s2), pa.string()),
                     "np_likeness": pa.array([None] * len(v1m) + list(s2.np_likeness.astype(float)), pa.float32())})
    if len(set(mols.column("molecule_key").to_pylist())) != mols.num_rows:
        raise SystemExit("a molecule key occurs twice in simulated_v2's molecules")
    pq.write_table(mols, out / "simulated_v2_molecules.parquet", compression="zstd")
    fk = mols.column("formula_key").to_numpy()
    src = np.array(mols.column("source").to_pylist())
    groups = {"formulas": int(len(np.unique(fk[fk > 0]))), "formulas_with_an_isomer": int(len(np.unique(fk[src == "pubchem_only"]))),
              "v1_molecules_without_a_formula": int(((fk == 0) & (src == "annotated")).sum())}
    doc = {"what": "the simulated isomers as training rows, and run A's table (simulated_v1 plus the isomers)", "written": time.strftime("%Y-%m-%d %H:%M"),
           "isomers": {"selected": int(len(sel)), "rows": int(iso_t.num_rows), "structures_kept": int(len(kept)), "counts": counts,
                       "rows_per_structure": "four: 20, 35 and 60 eV and their sum, as simulated_v1's"},
           "simulated_v2": {"molecules": int(mols.num_rows), "annotated": int(len(v1m)), "pubchem_only": int(len(s2)), **groups},
           "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in (out / "simulated_isomers_v1.parquet", out / "simulated_v2.parquet", out / "simulated_v2_molecules.parquet")},
           "seconds": round(time.time() - t0, 1)}
    Path(a.record).parent.mkdir(parents=True, exist_ok=True)
    Path(a.record).write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()
