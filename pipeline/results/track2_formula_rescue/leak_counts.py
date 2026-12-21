"""Idea #22: leak counts over the cached rescue pools, written to `leak_counts.json` beside this.

- Condition A (answer present in the index): rows of each cached pool whose key is an accepted answer key of the
  molecule (`judge._load_truth_keys`, the evaluation catalog). The generators drop every key the index holds, so this
  must be 0.
- Condition B (answer deleted): rows whose parent is an answer key, and rows that are the answer (the rescues).
- The dev04 molecules that `phase1_stage1_bench.py` skips because the cube has no candidate list for them.

Reads this checkout's `build/track2_formula_rescue/phase1/` and the main checkout's dev04 cube. No CASMI file.

  .venv/bin/python -I pipeline/results/track2_formula_rescue/leak_counts.py
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.paths import OUT

CACHE = OUT / "track2_formula_rescue" / "phase1"


def main() -> int:
    datasets = list(DC.DEV_DATASETS)
    DC.assert_no_casmi(datasets)
    _, molecules, base, _ = DC.load_cube(DC.resolve_cube_dir(), channels=[])
    truth = J._load_truth_keys(tuple(datasets), base=base)
    out: dict = {"pools": {}, "skipped_molecules": {}, "casmi_files_read": 0}
    for p in sorted(CACHE.glob("*/pool_*_*.parquet")):
        d = pd.read_parquet(p)
        mids = d["molecule_id"].astype(str).tolist()
        keys = d["key"].astype(str).tolist()
        row = {"rows": int(len(d)),
               "rows_that_are_an_answer": sum(1 for m, k in zip(mids, keys) if k in truth.get(m, ()))}
        if "parent_key" in d.columns:
            row["rows_whose_parent_is_an_answer"] = sum(
                1 for m, k in zip(mids, d["parent_key"].astype(str)) if k in truth.get(m, ()))
        out["pools"][f"{p.parent.name}/{p.name}"] = row
    in_base = set(base["molecule_id"].astype(str))
    dev = molecules[molecules["fold"].astype(str) != "external_check"]
    for ds, g in dev.groupby("dataset"):
        ids = g["molecule_id"].astype(str)
        out["skipped_molecules"][str(ds)] = {"n_dev04": int(len(ids)),
                                             "no_candidate_list": int(sum(i not in in_base for i in ids)),
                                             "no_answer_key": int(sum(not truth.get(i) for i in ids))}
    a_rows = sum(v["rows_that_are_an_answer"] for k, v in out["pools"].items() if "/pool_A_" in k)
    par = sum(v.get("rows_whose_parent_is_an_answer", 0) for v in out["pools"].values())
    out["condition_A_rows_that_are_an_answer"] = a_rows
    out["rows_whose_parent_is_an_answer"] = par
    dest = Path(__file__).resolve().parent / "leak_counts.json"
    dest.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"condition_A_rows_that_are_an_answer": a_rows, "rows_whose_parent_is_an_answer": par,
                      "skipped": out["skipped_molecules"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
