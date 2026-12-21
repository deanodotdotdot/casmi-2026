"""The analogue scorer's structure table (predict/scorers/analogue.py): every library molecule's packed Morgan fingerprint
(radius 2, 2,048 bits; the scorer's own `fingerprint`), keyed by molecule_key, from the pool's in_library rows (their
SMILES). Written to build/rankers/analogue/kaggle_dataset/analogue_structures.parquet, the file the scorer reads on the
laptop and, uploaded as the private dataset mass-spec-analogue, on Kaggle.

  .venv/bin/python -I rankers/analogue/build_structures.py [--processes 4]

A key whose SMILES RDKit cannot read is left out (the scorer then has no structure for that analogue). The manifest
beside it (analogue_structures.json) records the counts, the generator and the source.
"""
from __future__ import annotations

import os
import argparse
import hashlib
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from predict.scorers.analogue import FP_BITS, FP_RADIUS, LOCAL_STRUCTURES, N_FP_BYTES, fingerprint  # noqa: E402
from rankers.common import POOL, git_commit, log  # noqa: E402


def _fps(smiles: list[str]) -> list[bytes | None]:
    out = []
    for s in smiles:
        f = fingerprint(s)
        out.append(None if f is None else f.tobytes())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    a = ap.parse_args()
    t0 = time.time()
    t = pq.read_table(POOL, columns=["molecule_key", "smiles"], filters=[("in_library", "=", True)])
    keys, smiles = t.column("molecule_key").to_pylist(), t.column("smiles").to_pylist()
    log(f"pool in_library rows: {len(keys):,} ({time.time() - t0:.0f} s)")
    chunks = [smiles[i:i + 5000] for i in range(0, len(smiles), 5000)]
    with get_context("spawn").Pool(a.processes) as pool:
        fps = [f for part in pool.map(_fps, chunks) for f in part]
    ok = [i for i, f in enumerate(fps) if f is not None]
    order = sorted(ok, key=lambda i: keys[i])
    table = pa.table({"molecule_key": pa.array([keys[i] for i in order], pa.string()),
                      "fp": pa.array([fps[i] for i in order], pa.binary(N_FP_BYTES))})
    out = LOCAL_STRUCTURES
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(out)
    bits = np.unpackbits(np.frombuffer(b"".join(fps[i] for i in order), np.uint8)).reshape(len(order), FP_BITS).sum(axis=1)
    doc = {"file": out.name, "rows": len(order), "unreadable": len(keys) - len(ok), "source": str(POOL.name) + " (in_library rows)",
           "fingerprint": {"type": "Morgan", "radius": FP_RADIUS, "bits": FP_BITS, "packing": "numpy.packbits of the bit vector"},
           "bits_set": {"mean": round(float(bits.mean()), 2), "min": int(bits.min()), "max": int(bits.max())},
           "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "bytes": out.stat().st_size, "git_commit": git_commit(),
           "seconds": round(time.time() - t0, 1)}
    out.with_suffix(".json").write_text(json.dumps(doc, indent=1) + "\n")
    log(f"wrote {out}: {len(order):,} molecules, {len(keys) - len(ok)} unreadable, {doc['bytes'] / 1e6:.1f} MB ({doc['seconds']} s)")


if __name__ == "__main__":
    main()
