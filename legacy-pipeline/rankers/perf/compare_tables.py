"""Two candidate tables (parquet) compared exactly, and each against a reference table on the same columns
(results/rankers/perf/README.md: the tier-1 table at scope 300 built by main and by this branch).

  .venv/bin/python -I rankers/perf/compare_tables.py A.parquet B.parquet [--reference build/merge/rerank_t1_top300.parquet] [--out x.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--reference", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    a, b = pq.read_table(args.a), pq.read_table(args.b)
    rec = {"a": args.a, "b": args.b, "rows": [a.num_rows, b.num_rows], "columns_equal": a.column_names == b.column_names, "tables_equal": a.equals(b)}
    if args.reference:
        r = pq.read_table(args.reference, columns=a.column_names)
        rec["reference"] = args.reference
        rec["a_equals_reference"] = r.equals(a)
        rec["b_equals_reference"] = r.equals(b)
    print(json.dumps(rec, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(rec, indent=1) + "\n")


if __name__ == "__main__":
    main()
