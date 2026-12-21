"""The dev-set coverage of the scope-500 tables (results/rankers/scope500/README.md, phase 1's coverage table; added in
review): per class-2 table of tier 1 at N = 500, the molecules of the dev set (tier 1 without the final slice
benchmark/frozen/final_slice_t1.txt, whose rows are filtered out at the read) whose first accepted answer is within S4's
first 25, 100, 300 and 500, and the median first position over the molecules with the answer in the table. Writes
results/rankers/scope500/coverage_top500.json. Reads the tables only (no model, no score).

  .venv/bin/python -I rankers/scope500/coverage.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import pyarrow.parquet as pq  # noqa: E402

from rankers.common import ROOT, git_commit  # noqa: E402

SLICE = ROOT / "benchmark" / "frozen" / "final_slice_t1.txt"
TABLES = {"regrouped, counts kept": "rerank_t1_retier_top500.parquet",
          "regrouped, counts resampled": "rerank_t1_retier_resample_top500.parquet",
          "plain class 2, all dev molecules": "rerank_t1_top500.parquet"}
OUT = ROOT / "results" / "rankers" / "scope500" / "coverage_top500.json"


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def coverage(path: Path, final_slice: list[str]) -> dict:
    t = pq.read_table(path, columns=["molecule_id", "position", "is_answer"],
                      filters=[("condition", "=", "class2"), ("molecule_id", "not in", final_slice)]).to_pandas()
    if t["position"].min() != 1:
        raise SystemExit(f"{path}: positions do not start at 1")
    first = t[t["is_answer"].astype(bool)].groupby("molecule_id")["position"].min()
    return {"table": str(path.relative_to(ROOT)), "md5": md5(path), "molecules": int(t["molecule_id"].nunique()),
            "answer_in_table": int(len(first)), "within": {str(n): int((first <= n).sum()) for n in (25, 100, 300, 500)},
            "first_position_median": float(first.median())}


def main() -> None:
    final_slice = [x.strip() for x in SLICE.read_text().splitlines() if x.strip() and not x.startswith("#")]
    doc = {"what": __doc__.split("\n\n")[0].replace("\n", " "), "final_slice": str(SLICE.relative_to(ROOT)),
           "final_slice_md5": hashlib.md5(SLICE.read_bytes()).hexdigest(), "final_slice_molecules": len(final_slice),
           "sets": {name: coverage(ROOT / "build" / "merge" / f, final_slice) for name, f in TABLES.items()},
           "git_commit": git_commit()}
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc["sets"], indent=1))


if __name__ == "__main__":
    main()
