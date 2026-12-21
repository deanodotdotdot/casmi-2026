"""ranker.structures._fp_and_mass (one parse) against the two parses of before (fingerprint(s), exact_mass(s)) on the
pool's tier-B rows around the placeholder's first molecules' masses: indices, counts and masses compared exactly, and the
time per row of each on one process (results/rankers/perf/README.md).

  .venv/bin/python -I rankers/perf/check_fingerprints.py [--rows 200000] [--out results/rankers/perf/fingerprints_check.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=200000)
    ap.add_argument("--pool", default=str(ROOT / "build" / "rankers" / "perf" / "data" / "pool.parquet"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    from pool.windows import read_windows
    from ranker.structures import _fp_and_mass, exact_mass, fingerprint
    import pyarrow.parquet as pq
    t = pq.read_table(ROOT / "data" / "competition" / "test.parquet", columns=["precursor_mz"])
    masses = np.unique(np.round(t.column("precursor_mz").to_numpy() - 1.007276, 4))[:120]  # [M+H]+-like neutral masses
    w = read_windows(args.pool, masses, 5.0, tiers="B")
    smiles = w.column("smiles").to_pylist()[: args.rows]
    t0 = time.perf_counter()
    old = []
    for s in smiles:
        fp = fingerprint(s)
        old.append((None, None, None) if fp is None else (fp[0], fp[1], exact_mass(s)))
    t_old = time.perf_counter() - t0
    t0 = time.perf_counter()
    new = [_fp_and_mass(s) for s in smiles]
    t_new = time.perf_counter() - t0
    bad = 0
    for a, b in zip(old, new):
        if a[0] is None or b[0] is None:
            bad += not (a[0] is None and b[0] is None and b[2] is None)
            continue
        bad += not (np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2])
    rec = {"rows": len(smiles), "unparsable": sum(a[0] is None for a in old), "rows_differing": bad,
           "us_per_row_two_parses": round(1e6 * t_old / len(smiles), 1), "us_per_row_one_parse": round(1e6 * t_new / len(smiles), 1)}
    print(json.dumps(rec, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(rec, indent=1) + "\n")


if __name__ == "__main__":
    main()
