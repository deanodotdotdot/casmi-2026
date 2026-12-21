"""Score a submission on a tier and condition of the benchmark, compare two submissions, or combine the three
class scores of a method under assumed class mixes.

  .venv/bin/python -I benchmark/run.py --tier 1 --condition class1 --label mymethod build/benchmark/submissions/mymethod_t1_class1.csv
  .venv/bin/python -I benchmark/run.py --tier 1 --condition class1 --label a sub_a.csv --compare sub_b.csv
  .venv/bin/python -I benchmark/run.py --mix results/benchmark/mymethod_t1_class1.scores.json results/benchmark/mymethod_t1_class2.scores.json results/benchmark/mymethod_t1_class3.scores.json

Writes results/benchmark/<label>_t<tier>_<condition>.scores.json and .per_molecule.csv.
"""
from __future__ import annotations

import os
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import pandas as pd  # noqa: E402

from benchmark import BUILD, RESULTS  # noqa: E402
from benchmark.conditions import CONDITIONS  # noqa: E402
from benchmark.scorer import paired_difference, read_submission, score  # noqa: E402

MIXES = {"even": (1 / 3, 1 / 3, 1 / 3), "mostly known (50/30/20)": (0.5, 0.3, 0.2), "mostly new (20/40/40)": (0.2, 0.4, 0.4), "classes 1 and 2 only (60/40/0)": (0.6, 0.4, 0.0)}


def answers(tier: int) -> pd.DataFrame:
    return pd.read_parquet(BUILD / f"tier{tier}_answers.parquet")


def score_file(tier: int, condition: str, path, label: str, processes: int = 12) -> tuple[dict, pd.DataFrame]:
    """Score one submission file; write the scores and per-molecule ranks under results/benchmark/."""
    if condition not in CONDITIONS:
        raise ValueError(condition)
    scores, per = score(read_submission(path), answers(tier), processes=processes)
    scores.update({"tier": tier, "condition": condition, "label": label, "submission": str(path)})
    RESULTS.mkdir(parents=True, exist_ok=True)
    stem = RESULTS / f"{label}_t{tier}_{condition}"
    Path(f"{stem}.scores.json").write_text(json.dumps(scores, indent=1) + "\n")
    per.to_csv(f"{stem}.per_molecule.csv", index=False)
    return scores, per


def one_line(s: dict) -> str:
    return (f"{s.get('label', ''):28s} t{s['tier']} {s['condition']:10s} n {s['n']:>5,}  MRR {s['mrr']:.3f} [{s['mrr_ci95'][0]:.3f}, {s['mrr_ci95'][1]:.3f}]  "
            f"hit@1 {s['hit@1']:.3f}  hit@25 {s['hit@25']:.3f}  formula top1 {s['formula_top1']:.3f}")


def mix_table(paths: list[str]) -> str:
    by_class = {}
    for p in paths:
        s = json.loads(Path(p).read_text())
        by_class[s["condition"]] = s["mrr"]
    c1, c2, c3 = by_class.get("class1", 0.0), by_class.get("class2", 0.0), by_class.get("class3", 0.0)
    lines = [f"class1 {c1:.3f}  class2 {c2:.3f}  class3 {c3:.3f}"]
    for name, (w1, w2, w3) in MIXES.items():
        lines.append(f"  {name:32s} {w1 * c1 + w2 * c2 + w3 * c3:.3f}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("submission", nargs="?")
    ap.add_argument("--tier", type=int, choices=(1, 2))
    ap.add_argument("--condition", choices=CONDITIONS)
    ap.add_argument("--label", default="submission")
    ap.add_argument("--compare", help="a second submission; prints the paired MRR difference (first minus second)")
    ap.add_argument("--mix", nargs="+", help="scores.json files of one method's class1/class2/class3 runs")
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    args = ap.parse_args()
    if args.mix:
        print(mix_table(args.mix))
        return
    s, per = score_file(args.tier, args.condition, args.submission, args.label, args.processes)
    print(one_line(s))
    for col, groups in s["slices"].items():
        print(f"  by {col}: " + "  ".join(f"{v} n={g['n']} MRR {g['mrr']:.3f}" for v, g in groups.items() if g.get("n")))
    if args.compare:
        s2, per2 = score_file(args.tier, args.condition, args.compare, args.label + "_vs", args.processes)
        print(one_line(s2))
        d = paired_difference(per, per2)
        print(f"paired difference (first minus second): {d['difference']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] over {d['n']} molecules; share of resamples > 0: {d['share_positive']:.2f}")


if __name__ == "__main__":
    main()
