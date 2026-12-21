"""The analogue scorer's values before and after the class3 refactor (AnalogueScorer.find factored out of score; added in
review, results/rankers/class3/README.md): score one small sample with the analogue scorer of two code trees and compare
the score tables bit for bit.

  score:   the analogue scorer of the code tree ROOT on CASMI's first 20 new molecules (served condition, the whole
           library visible) and tier 1's first 12 molecules of the _top300 table under class 1 and first 30 under class 2;
           rankers/score.py's score_table with its writes redirected into OUT (nothing under build/ is written)
  compare: the two OUT directories' tables, row keys and every column, NaN equal to NaN; the record to RECORD

  .venv/bin/python -I rankers/class3/analogue_unchanged.py score --root <tree> --out <dir>
  .venv/bin/python -I rankers/class3/analogue_unchanged.py compare <dir A> <dir B> --record results/rankers/class3/analogue_unchanged.json
"""
from __future__ import annotations

import os
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

SAMPLE = [("casmi", {"tier": 0, "limit": 20, "external": "casmi"}),
          ("t1_class1", {"tier": 1, "limit": 12, "top": 300, "conditions": ["class1"]}),
          ("t1_class2", {"tier": 1, "limit": 30, "top": 300, "conditions": ["class2"]})]


def score(root: Path, out: Path, processes: int) -> None:
    sys.path.insert(0, str(root))
    import rankers.score as RS
    out.mkdir(parents=True, exist_ok=True)
    current = {}

    def write_atomic(df, path):
        df.to_parquet(out / f"{current['name']}.parquet", index=False)

    RS.write_atomic = write_atomic
    RS.dump = lambda rec, path: (out / f"{current['name']}.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    import predict.scorers.analogue as AN
    head = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--", "predict", "rankers"], capture_output=True, text=True).stdout.strip()
    for name, kw in SAMPLE:
        current["name"] = name
        RS.score_table("analogue", processes=processes, **kw)
    (out / "tree.json").write_text(json.dumps({"root": str(root), "commit": head + ("-dirty" if dirty else ""), "analogue_module": AN.__file__,
                                               "analogue_md5": hashlib.md5(Path(AN.__file__).read_bytes()).hexdigest()}, indent=1) + "\n")


def compare(a: Path, b: Path, record: Path | None) -> dict:
    import numpy as np
    import pandas as pd
    doc = {"trees": [json.loads((d / "tree.json").read_text()) for d in (a, b)], "tables": {}}
    for name, kw in SAMPLE:
        x, y = pd.read_parquet(a / f"{name}.parquet"), pd.read_parquet(b / f"{name}.parquet")
        key = ["condition", "molecule_id", "candidate_key"]
        cols = [c for c in x.columns if c not in key]
        doc["tables"][name] = {"sample": kw, "rows": len(x), "molecules": int(x["molecule_id"].nunique()), "columns": len(cols),
                               "keys_equal": bool(x[key].equals(y[key])) and list(x.columns) == list(y.columns),
                               "values_bit_equal": all(np.array_equal(x[c].to_numpy(), y[c].to_numpy(), equal_nan=True) for c in cols),
                               "nan_share": round(float(x[cols].isna().to_numpy().mean()), 4)}
    doc["equal"] = all(t["keys_equal"] and t["values_bit_equal"] for t in doc["tables"].values())
    if record is not None:
        record.write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc, indent=1))
    return doc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("score")
    s.add_argument("--root", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--record", default=None)
    args = ap.parse_args()
    if args.mode == "score":
        score(Path(args.root).resolve(), Path(args.out), args.processes)
    else:
        compare(Path(args.a), Path(args.b), Path(args.record) if args.record else None)


if __name__ == "__main__":
    main()
