"""A small dose of the isomers: simulated_v1's rows and a seeded random subset of the isomers' rows, for the run that
keeps sim50's annotated exposure (pipeline/results/isomer_finetune/README.md, "The small dose").

  .venv/bin/python -I pipeline/results/simulated_finetune/scripts/isomer_subset.py --v1 <simulated_v1.parquet> \
      [--n 90000] [--name simulated_v3] [--dir build/simulated_finetune]

Reads <dir>/simulated_v2_molecules.parquet and <dir>/simulated_isomers_v1.parquet (isomer_table.py). Writes
<dir>/<name>.parquet (simulated_v1's rows, then the chosen isomers' four rows each) and <name>_molecules.parquet
(simulated_v1's molecules with their formulas, then the chosen isomers), and records
pipeline/results/simulated_finetune/<name>.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from training_table import SCHEMA  # noqa: E402

N, SEED = 90_000, 0
RESULTS = ROOT / "pipeline" / "results" / "simulated_finetune"


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--v1", required=True)
    ap.add_argument("--n", type=int, default=N)
    ap.add_argument("--name", default="simulated_v3")
    ap.add_argument("--dir", default=str(ROOT / "build" / "simulated_finetune"))
    a = ap.parse_args()
    t0 = time.time()
    d = Path(a.dir)
    mols = pq.read_table(d / "simulated_v2_molecules.parquet")
    src = mols.column("source").to_numpy(zero_copy_only=False)
    iso = np.flatnonzero(src == "pubchem_only")
    rng = np.random.default_rng(SEED)
    chosen = np.sort(rng.choice(iso, min(a.n, len(iso)), replace=False))
    keep = np.flatnonzero(src == "annotated").tolist() + chosen.tolist()
    m3 = mols.take(pa.array(keep))
    keys = pa.array(m3.column("molecule_key").to_pylist()[int((src == "annotated").sum()):], pa.string())
    pq.write_table(m3, d / f"{a.name}_molecules.parquet", compression="zstd")
    w = pq.ParquetWriter(d / f"{a.name}.parquet", SCHEMA, compression="zstd")
    for b in pq.ParquetFile(a.v1).iter_batches(batch_size=200_000):
        w.write_table(pa.Table.from_batches([b]).cast(SCHEMA))
    n_iso_rows = 0
    for b in pq.ParquetFile(d / "simulated_isomers_v1.parquet").iter_batches(batch_size=200_000):
        t = pa.Table.from_batches([b])
        t = t.filter(pc.is_in(t.column("molecule_key"), value_set=keys))
        n_iso_rows += t.num_rows
        w.write_table(t.cast(SCHEMA))
    w.close()
    if n_iso_rows != 4 * len(keys):
        raise SystemExit(f"{n_iso_rows} isomer rows for {len(keys)} isomers: expected four each")
    out = {"what": f"simulated_v1 and a seeded random {len(keys):,} of the {len(iso):,} isomers (isomer_subset.py)",
           "written": time.strftime("%Y-%m-%d %H:%M"), "seed": SEED, "isomers": int(len(keys)), "annotated": int((src == "annotated").sum()),
           "isomer_share_of_molecules": round(len(keys) / m3.num_rows, 4), "isomer_rows": n_iso_rows,
           "files": {p: {"bytes": (d / p).stat().st_size, "sha256": sha256(d / p)} for p in (f"{a.name}.parquet", f"{a.name}_molecules.parquet")},
           "seconds": round(time.time() - t0, 1)}
    (RESULTS / f"{a.name}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
