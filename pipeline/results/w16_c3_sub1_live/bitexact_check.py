"""Compare two pipeline output directories table by table (option-off bit-exactness check).

  .venv/bin/python -I pipeline/results/w16_c3_sub1_live/bitexact_check.py MAIN_OUT BRANCH_OUT --out bitexact_off.json

Every parquet table under MAIN_OUT is compared with the same file under BRANCH_OUT, column by column, except the
timing column `seconds`; NaN equals NaN. `submission.csv` is compared byte for byte.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def compare(a_dir: Path, b_dir: Path) -> dict:
    out = {"submission_csv_identical": (a_dir / "submission.csv").read_bytes() == (b_dir / "submission.csv").read_bytes(),
           "tables": {}}
    for f in sorted(a_dir.rglob("*.parquet")):
        r = str(f.relative_to(a_dir))
        a, b = pq.read_table(f), pq.read_table(b_dir / r)
        diff = {}
        for c in a.column_names:
            if c == "seconds":
                continue
            x, y = a[c].to_pylist(), b[c].to_pylist()
            if x == y:
                continue
            try:
                xf, yf = np.array(x, float), np.array(y, float)
                if np.array_equal(xf, yf, equal_nan=True):
                    continue
                diff[c] = float(np.nanmax(np.abs(xf - yf)))
            except (TypeError, ValueError):
                diff[c] = "non-numeric difference"
        out["tables"][r] = {"rows": a.num_rows, "equal": not diff, "diff": diff}
    out["all_equal"] = out["submission_csv_identical"] and all(t["equal"] for t in out["tables"].values())
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = compare(Path(a.a), Path(a.b))
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"all_equal": res["all_equal"], **{k: v["equal"] for k, v in res["tables"].items()}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
