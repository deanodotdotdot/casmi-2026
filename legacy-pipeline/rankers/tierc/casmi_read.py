"""CASMI 2022's read of P + C (results/rankers/tierc/README.md, "The rule"): P + C's served run on the CASMI query set
(rankers/tierc/casmi.sh) scored with the competition's scorer per group of benchmark/casmi2022.py and paired against P's
recorded served read over the same molecules; P's recorded submission is re-scored and checked equal to its recorded
per-molecule file first. None of the 392 new molecules is covered by tier C (results/rankers/class3pool/README.md), so the
read is pure cost; the bar: the new molecules' difference at or above -0.01. Writes results/rankers/tierc/casmi.json and
.md and results/benchmark/casmi2022/merge_rerank_combined3_regroup_top300_poolstruct_tierc_served.per_molecule.csv, and
appends the read to results/benchmark/casmi2022/reads.log (one read).

  .venv/bin/python -I rankers/tierc/casmi_read.py [--processes 8]
"""
from __future__ import annotations

import os
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from benchmark import casmi2022 as CZ  # noqa: E402
from rankers.tierc import BASE, BUILD, RESULTS, ROOT, VARIANT  # noqa: E402

BASE_SUB = ROOT / "build" / "rankers" / "poolprior" / "casmi" / "submissions" / f"{BASE}_served.csv"
BASE_PER = CZ.OUT / f"{BASE}_served.per_molecule.csv"
MINE = BUILD / "casmi" / "submissions" / f"{VARIANT}_served.csv"
FLOOR = -0.01
FIRST = ("new", "new, would-be A", "new, would-be B", "new, would-be 3")


def scored(path: Path, answers: pd.DataFrame, processes: int) -> pd.DataFrame:
    from benchmark.scorer import score
    from predict.submission import read_submission
    _, per = score(read_submission(path), answers, slices=(), processes=processes)
    return per.merge(answers, on="molecule_id", how="left")


def main() -> None:
    from benchmark.scorer import bootstrap_ci, paired_difference, summary
    from rankers.common import git_commit
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    a = ap.parse_args()
    t0 = time.time()
    answers = pd.read_parquet(CZ.ANSWERS)
    answers["molecule_id"] = answers["molecule_id"].astype(str)
    groups = CZ.groups_of(answers)
    ordered = list(FIRST) + [g for g in groups if g not in FIRST]
    rec = pd.read_csv(BASE_PER, dtype={"molecule_id": str})
    p_per = scored(BASE_SUB, answers, a.processes)
    m = p_per[["molecule_id", "rr"]].merge(rec[["molecule_id", "rr"]], on="molecule_id", suffixes=("", "_recorded"))
    if len(m) != len(rec) or not np.allclose(m["rr"], m["rr_recorded"]):
        raise SystemExit("P's re-scored submission differs from its recorded per-molecule file")
    if not MINE.exists():
        raise SystemExit(f"{MINE} is missing: run rankers/tierc/casmi.sh first")
    c_per = scored(MINE, answers, a.processes)
    c_per.to_csv(CZ.OUT / f"{VARIANT}_served.per_molecule.csv", index=False)
    run = json.loads(MINE.with_suffix(".json").read_text())
    reads, paired = {"P": {}, "P+C": {}}, {}
    for name in ordered:
        ids = set(answers.loc[groups[name], "molecule_id"])
        for who, per in (("P", p_per), ("P+C", c_per)):
            sub = per[per["molecule_id"].isin(ids)]
            if len(sub):
                g = summary(sub)
                g["mrr_ci95"] = list(bootstrap_ci(sub["rr"].to_numpy()))
                reads[who][name] = g
        x, y = c_per[c_per["molecule_id"].isin(ids)], p_per[p_per["molecule_id"].isin(ids)]
        if len(x):
            paired[name] = paired_difference(x, y)
            diff = x.set_index("molecule_id")["rr"].reindex(sorted(ids)) - y.set_index("molecule_id")["rr"].reindex(sorted(ids))
            paired[name].update({"molecules_changed": int((diff != 0).sum()), "gained": int((diff > 0).sum()), "lost": int((diff < 0).sum())})
    doc = {"rule": "results/rankers/tierc/README.md", "condition": "served", "candidate": VARIANT, "base": BASE,
           "base_recorded_read": str(BASE_PER.relative_to(ROOT)), "base_rescored_equal": True, "base_submission_md5": hashlib.md5(BASE_SUB.read_bytes()).hexdigest(),
           "submission": str(MINE.relative_to(ROOT)), "submission_md5": hashlib.md5(MINE.read_bytes()).hexdigest(),
           "run": {"total_s": run["total_s"], "n_molecules": run["n_molecules"], "ranker_counts": run["ranker_counts"], "rerank": run["stages_s"].get("rerank"),
                   "windows_s": run["stages_s"].get("windows"), "variant_tier_c": run["variant"].get("tier_c")},
           "reads": reads, "paired": paired, "bar": {"new": paired["new"]["difference"], "floor": FLOOR, "breached": bool(paired["new"]["difference"] < FLOOR)},
           "answers": str(CZ.ANSWERS.relative_to(ROOT)), "git_commit": git_commit(), "seconds": round(time.time() - t0, 1),
           "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "casmi.json").write_text(json.dumps(doc, indent=1) + "\n")
    (RESULTS / "casmi.md").write_text(markdown(doc) + "\n")
    with open(CZ.OUT / "reads.log", "a") as f:
        f.write(f"{doc['finished_utc']}\t{doc['git_commit']}\ttier C (rankers-tierc): P + C ({VARIANT}) served on the 496 molecules of "
                f"build/rankers/casmi2022/queries.parquet through predict/run.py (rankers/tierc/casmi.sh), paired against P's recorded served read "
                f"(re-scored and checked equal); one run; pure cost (no new molecule is covered by tier C); the rule results/rankers/tierc/README.md"
                f"\tresults/rankers/tierc/casmi.{{json,md}}, {VARIANT}_served.per_molecule.csv\n")
    print(markdown(doc))


def markdown(doc: dict) -> str:
    L = [f"# CASMI 2022: P + C against P, served (`rankers/tierc/casmi_read.py`; the rule `results/rankers/tierc/README.md`)", "",
         f"Code {doc['git_commit']}; P's recorded read re-scored and equal. MRR@25 [95 %]; the difference P + C minus P paired over the same molecules.", "",
         "| group | n | P | P + C | difference [95 %] | changed (gained / lost) |", "|---|---|---|---|---|---|"]
    for name, p in doc["paired"].items():
        a, b = doc["reads"]["P"][name], doc["reads"]["P+C"][name]
        L.append(f"| {name} | {p['n']} | {a['mrr']:.4f} | {b['mrr']:.4f} | {p['difference']:+.4f} [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}] | "
                 f"{p['molecules_changed']} ({p['gained']} / {p['lost']}) |")
    b = doc["bar"]
    L += ["", f"The bar: the new molecules' difference {b['new']:+.4f} against the floor {b['floor']}: {'**breached**' if b['breached'] else 'no breach'}.",
          f"The run: {doc['run']['total_s']} s for {doc['run']['n_molecules']} molecules; tier-C rows in the windows {doc['run']['ranker_counts'].get('tier_C_rows')}."]
    return "\n".join(L)


if __name__ == "__main__":
    main()
