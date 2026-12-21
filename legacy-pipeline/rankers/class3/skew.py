"""The skew check of the class-3 channel (results/rankers/class3/README.md, "End to end and the skew check"): the end-to-end
run's lists (benchmark/baselines.py with the channel's variant, build/benchmark/submissions/<method><suffix>_t1_<condition>.csv)
against the table readings' lists (rankers/class3/read.py, build/rankers/class3/submissions/class3_<label>_t1_<condition>.csv),
molecule by molecule over all of tier 1 (a consistency check, not a reading), as SMILES strings and as the scorer's metric
keys (two tautomers of one key are one guess to the scorer). A molecule differing by metric key is train/serve skew.

  .venv/bin/python -I rankers/class3/skew.py --label c3 --method <variant> --suffix @poolAB_c3 [--conditions class3 class1 class2]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from rankers.class3.common import BUILD, RESULTS  # noqa: E402
from rankers.class3.read import read_lists  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--label", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--suffix", required=True)
    ap.add_argument("--conditions", nargs="+", default=["class3", "class1", "class2"])
    args = ap.parse_args()
    from predict.merge import metric_key
    from rankers.common import git_commit
    doc = {"label": args.label, "method": args.method, "suffix": args.suffix, "git_commit": git_commit(), "conditions": {}}
    for cond in args.conditions:
        served = read_lists(ROOT / "build" / "benchmark" / "submissions" / f"{args.method}{args.suffix}_t1_{cond}.csv")
        table = read_lists(BUILD / "submissions" / f"class3_{args.label}_t1_{cond}.csv")
        differing = sorted(m for m in served if served[m] != table.get(m))
        first = sorted(m for m in served if served[m][:1] != (table.get(m) or [None])[:1])
        by_key = sorted(m for m in differing if [metric_key(x) for x in served[m]] != [metric_key(x) for x in table.get(m, [])])
        doc["conditions"][cond] = {"molecules": len(served), "differing": len(differing), "first_guess_differing": len(first), "examples": differing[:10],
                                   "differing_by_metric_key": len(by_key), "examples_by_metric_key": by_key[:10]}
    out = RESULTS / f"skew_{args.label}.json"
    out.write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc["conditions"]))


if __name__ == "__main__":
    main()
