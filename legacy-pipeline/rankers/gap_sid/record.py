"""gap-sid: collect the experiment's record into results/gap/sid/ (run once, after build.py and the quick screen).

Copies the quick screen's fit.json, screen.json and screen.md of the candidate (build/quickscreen/gap_sid) and of the
manager's random-column control (MASS_SPEC_INPUT_ROOT/build/quickscreen/null_random, as null_random_*), and writes
record.json: the files with their sha256, the control's readings beside the candidate's, and the decisions taken.

  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec python -I rankers/gap_sid/record.py --started 2026-11-06T14:54:43Z
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
INPUT = Path(os.environ.get("MASS_SPEC_INPUT_ROOT", ROOT)).resolve()
RESULTS = ROOT / "results/gap/sid"
CANDIDATE = ROOT / "build/quickscreen/gap_sid"
CONTROL = INPUT / "build/quickscreen/null_random"
BASE = INPUT / "build/quickscreen/base"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy(src: Path, name: str) -> dict:
    dst = RESULTS / name
    if dst.exists():
        raise SystemExit(f"{dst} exists: completed evidence is never overwritten")
    shutil.copyfile(src, dst)
    return {"file": name, "from": str(src), "sha256": sha256(dst)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--started", required=True, help="the experiment's start (UTC, ISO)")
    a = ap.parse_args()
    files = [copy(CANDIDATE / n, n) for n in ("fit.json", "screen.json", "screen.md")]
    files += [copy(CONTROL / n, "null_random_" + n) for n in ("fit.json", "screen.json", "screen.md")]
    files += [{"file": n, "sha256": sha256(RESULTS / n)} for n in ("sources.json", "blocks.json", "step1.json", "step1.md")]
    fit, screen = json.loads((RESULTS / "fit.json").read_text()), json.loads((RESULTS / "screen.json").read_text())
    nfit, null = json.loads((RESULTS / "null_random_fit.json").read_text()), json.loads((RESULTS / "null_random_screen.json").read_text())
    base = json.loads((BASE / "fit.json").read_text())
    side = {}
    for part in ("groups", "test_like"):
        for g, r in screen[part].items():
            n = null[part][g]
            side[g] = ({"candidate": {"delta": r["delta"], "ci95": r["ci95"]}, "random_column_control": {"delta": n["delta"], "ci95": n["ci95"]}}
                       if g == "board" else
                       {"n": r["n"], "base_mrr": r["base_mrr"],
                        "candidate": {"delta": r["delta"], "ci95": r["ci95"], "better": r["better"], "worse": r["worse"]},
                        "random_column_control": {"delta": n["delta"], "ci95": n["ci95"], "better": n["better"], "worse": n["worse"]}})
    doc = {
        "what": "gap-sid: PubChem substance-record counts as nine extra re-ranker columns, quick screen against the shared base",
        "question": "Do PubChem substance-record counts add to the champion's trees, and how much on the test-like molecules?",
        "started_utc": a.started, "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_revision": "2e0b2c7", "files": files,
        "fit": {"rounds": fit["rounds"], "base_rounds": base["rounds"], "control_rounds": nfit["rounds"], "threads": fit["threads"],
                "inner_metric": fit["inner_metric"], "base_inner_metric": base["inner_metric"], "control_inner_metric": nfit["inner_metric"],
                "gain_share_new": fit["gain_share_new"], "gain_share_each_new": fit["gain_share_each_new"],
                "control_gain_share_new": nfit["gain_share_new"]},
        "candidate_minus_base_beside_the_control": side,
        "expected_board_mean_term": {"candidate": screen["expected_board"]["mean"], "random_column_control": null["expected_board"]["mean"]},
        "decisions": [
            "Tier-1 blocks hold only the class1 and class2 rows of the GLACIER-clean dev molecules (the rows the quick screen "
            "reads), so no final-slice molecule's rows were used; tier-2 blocks cover every row of the bundle's two tables.",
            "Rows whose key the dataset lacks have NaN in all nine columns; within-list columns are computed over the list's "
            "rows that have a value; a list whose values are all equal has z = 0.",
            "Resampled tables: the donor is drawn from the list's tier-B non-answer rows (the tables' own donor was drawn "
            "from the whole 5 ppm window and is not recorded); the donor's raw counts replace the retiered answer's, then "
            "the within-list columns are computed.",
            "Step 1 was run twice: the second run added the per-group share of answer rows the dataset covers; the five "
            "blocks were byte-identical between the runs (sha256 compared) and the first run's files were not kept.",
            "One candidate, no fallback named in the brief, none run."],
    }
    out = RESULTS / "record.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(side, indent=1))


if __name__ == "__main__":
    main()
