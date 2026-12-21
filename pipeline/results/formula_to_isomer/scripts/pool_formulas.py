"""The molecular formula of every known structure, as the formula stage's key.

The list of known structures is the table the legacy pipeline assembled (build/pool/pool.parquet, 93 M structures:
COCONUT, the spectral libraries' molecules and PubChem's organic single-component compounds; legacy-pipeline/pool/).
It is read here only as that list. It has no formula column, so "the known isomers of this formula" needs one derived
from each SMILES. This script does that once: RDKit parses the SMILES, `CalcMolFormula` gives the Hill string, and
pipeline.formula.rules packs it into the stage's uint64 key. The output is positional: row i of
build/isomers/pool_formulas.parquet is row i of the table.

  formula_key   the stage's key (rules.pack_keys); 0 when the row has no usable formula
  status        0  a neutral single-component molecule over the ten elements, valid under the stage's physical rules
                1  RDKit cannot parse the SMILES
                2  a net charge or an element outside the ten (rules.parse_formula gives None), or a count that
                   overflows the key
                3  several components (a "." in the SMILES): never an answer, the metric gates on heavy atoms
                4  a formula the stage's rules reject (no carbon, odd parity, RDBE < 0)
                5  isotope-labelled (the row's exact mass is more than 1 mDa from its formula's monoisotopic mass)
  heavy         heavy-atom count of the formula (0 when status is 1 or 2)

Statuses 3 to 5 keep their formula key, so a reading can choose to count them; the readings here use status 0 only.

  .venv/bin/python -I pipeline/results/formula_to_isomer/scripts/pool_formulas.py [--processes N]

Writes build/isomers/pool_formulas.parquet and pipeline/results/formula_to_isomer/pool_formulas.json (the counts by status and
tier, the distinct formulas, the cost).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

POOL = ROOT / "build" / "pool" / "pool.parquet"
OUT = ROOT / "build" / "isomers" / "pool_formulas.parquet"
RECORD = ROOT / "pipeline" / "results" / "formula_to_isomer" / "pool_formulas.json"
ISOTOPE_TOLERANCE = 1e-3  # Da between the pool's exact mass and the formula's monoisotopic mass


def group(g: int):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors

    from pipeline.formula.rules import ELEMENTS, KEY_MAX, mass_of, pack_keys, parse_formula, valid
    RDLogger.DisableLog("rdApp.*")
    t = pq.ParquetFile(POOL).read_row_group(g, columns=["smiles", "exact_mass"])
    smiles = t.column("smiles").to_pylist()
    exact = t.column("exact_mass").to_numpy()
    n = len(smiles)
    counts = np.zeros((n, len(ELEMENTS)), np.int64)
    status = np.zeros(n, np.int8)
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            status[i] = 1
            continue
        c = parse_formula(rdMolDescriptors.CalcMolFormula(mol))
        if c is None or (np.asarray(c) > KEY_MAX).any():
            status[i] = 2
            continue
        counts[i] = c
        if "." in s:
            status[i] = 3
    has = status != 1
    has &= status != 2
    ok = status == 0
    status[ok & ~valid(counts)] = 4
    ok = status == 0
    status[ok & (np.abs(mass_of(counts) - exact) > ISOTOPE_TOLERANCE)] = 5
    keys = np.zeros(n, np.uint64)
    keys[has] = pack_keys(counts[has])
    heavy = (counts.sum(axis=1) - counts[:, ELEMENTS.index("H")]).astype(np.int16)
    return g, keys, status, heavy


def git_commit() -> str | None:
    try:
        h = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        return h + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=max(1, len(os.sched_getaffinity(0)) - 2))
    args = ap.parse_args()
    t0 = time.time()
    f = pq.ParquetFile(POOL)
    n_groups = f.metadata.num_row_groups
    out = {}
    with mp.get_context("spawn").Pool(args.processes) as pool:
        for g, keys, status, heavy in pool.imap_unordered(group, range(n_groups)):
            out[g] = (keys, status, heavy)
            if len(out) % 10 == 0 or len(out) == n_groups:
                print(f"  {len(out)}/{n_groups} row groups [{time.time() - t0:.0f}s]", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    for g in range(n_groups):
        keys, status, heavy = out[g]
        t = pa.table({"formula_key": pa.array(keys), "status": pa.array(status), "heavy": pa.array(heavy)})
        writer = writer or pq.ParquetWriter(OUT, t.schema, compression="zstd")
        writer.write_table(t)  # one row group per pool row group: the file stays positional
    writer.close()
    keys = np.concatenate([out[g][0] for g in range(n_groups)])
    status = np.concatenate([out[g][1] for g in range(n_groups)])
    tier = f.read(columns=["tier"]).column("tier").to_numpy(zero_copy_only=False)
    names = {0: "usable", 1: "unparsable", 2: "charged_or_other_element", 3: "multi_component", 4: "fails_physical_rules", 5: "isotope_labelled"}
    record = {
        "pool": str(POOL.relative_to(ROOT)), "rows": int(len(keys)), "out": str(OUT.relative_to(ROOT)),
        "by_status": {names[s]: int((status == s).sum()) for s in names},
        "by_status_and_tier": {t: {names[s]: int(((status == s) & (tier == t)).sum()) for s in names} for t in ("A", "B")},
        "distinct_formulas_usable": int(len(np.unique(keys[status == 0]))),
        "distinct_formulas_usable_tier_A": int(len(np.unique(keys[(status == 0) & (tier == "A")]))),
        "isotope_tolerance_da": ISOTOPE_TOLERANCE,
        "processes": args.processes, "seconds_wall": round(time.time() - t0, 1), "git_commit": git_commit(),
    }
    import rdkit
    record["rdkit"] = rdkit.__version__
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    RECORD.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
