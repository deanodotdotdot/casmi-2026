"""The record of poolprior's score tables and the selections' derived tables (results/rankers/poolprior/README.md):
per table its path, md5, rows, molecules, seconds and the manifest's NaN shares above zero.

  .venv/bin/python -I rankers/poolprior/tables.py --out results/rankers/poolprior/score_tables.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

from rankers.common import BUILD, ROOT, dump, git_commit  # noqa: E402

TABLES = ("t1_top300", "t1_retier_top300", "t1_retier_resample_top300", "t2_top300", "t2_retier_resample_top300")


def record(scorer: str, table: str) -> dict | None:
    path = BUILD / scorer / f"scores_{table}.parquet"
    if not path.exists():
        return None
    man = json.loads(path.with_suffix(".json").read_text())
    out = {"file": str(path.relative_to(ROOT)), "md5": hashlib.md5(path.read_bytes()).hexdigest(), "rows": man["rows"], "molecules": man["molecules"],
           "version": man["version"], "git_commit": man.get("git_commit")}
    if "seconds" in man:
        out["seconds"] = round(sum(man["seconds"].values()), 1)
        out["nan_share_above_zero"] = {k: v for k, v in man["nan_share"].items() if v > 0}
        out["scorer_timing"] = man.get("scorer_timing")
    if "derived_from" in man:
        out["derived_from"] = man["derived_from"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    doc = {s: {t: record(s, t) for t in TABLES} for s in ("poolprior", "poolevid", "poolstruct")}
    doc["git_commit"] = git_commit()
    dump(doc, Path(a.out))
    for s, tabs in doc.items():
        if s == "git_commit":
            continue
        for t, r in tabs.items():
            print(s, t, "missing" if r is None else f"{r['rows']:,} rows, {r['molecules']:,} molecules, md5 {r['md5']}, {r.get('seconds', '-')} s")


if __name__ == "__main__":
    main()
