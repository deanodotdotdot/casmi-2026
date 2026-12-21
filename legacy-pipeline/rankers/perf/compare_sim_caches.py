"""Two GLACIER simulation caches compared on the (SMILES, adduct, energy) keys they share: every kept simulation bit for
bit (results/rankers/perf/README.md: the simulations a run under the local layout made against the score tables' cache).

  .venv/bin/python -I rankers/perf/compare_sim_caches.py <cache dir A> <cache dir B> [--out <json>]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def read(d):
    out = {}
    for p in sorted(Path(d).glob("part-*.parquet")):
        t = pq.read_table(p).to_pydict()
        for s, a, e, mz, it in zip(t["smiles"], t["adduct"], t["energy"], t["mz"], t["intensity"]):
            out[(s, a, e)] = None if mz is None else (np.asarray(mz, np.float64), np.asarray(it, np.float64))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    A, B = read(args.a), read(args.b)
    shared = [k for k in B if k in A]
    same = sum((A[k] is None and B[k] is None) or (A[k] is not None and B[k] is not None and np.array_equal(A[k][0], B[k][0])
                                                  and np.array_equal(A[k][1], B[k][1])) for k in shared)
    rec = {"a": args.a, "b": args.b, "simulations_a": len(A), "simulations_b": len(B), "shared": len(shared), "bit_identical": int(same)}
    print(json.dumps(rec, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(rec, indent=1) + "\n")


if __name__ == "__main__":
    main()
