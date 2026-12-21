"""The isdb score tables' record (results/rankers/isdb/score_tables.json): per table its path, rows, molecules, the share
of rows with a value, seconds, the scorer's counters and the md5 of the parquet.

  .venv/bin/python -I rankers/isdb/tables.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

from rankers.common import BUILD, RESULTS, ROOT, dump, git_commit  # noqa: E402

TABLES = ("t1_top300", "t1_retier_top300", "t1_retier_resample_top300", "t2_top300", "t2_retier_resample_top300", "casmi_top300")


def main() -> None:
    doc = {}
    for t in TABLES:
        p = BUILD / "isdb" / f"scores_{t}.parquet"
        m = json.loads(p.with_suffix(".json").read_text())
        doc[t] = {"path": str(p.relative_to(ROOT)), "rows": m["rows"], "molecules": m["molecules"], "valued_share": round(1 - m["nan_share"]["isdb_cos"], 4),
                  "seconds": round(sum(m["seconds"].values()), 1), "scorer_timing": m.get("scorer_timing"), "git_commit": m["git_commit"],
                  "md5": hashlib.md5(p.read_bytes()).hexdigest()}
    doc["git_commit"] = git_commit()
    dump(doc, RESULTS / "isdb" / "score_tables.json")
    print(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()
