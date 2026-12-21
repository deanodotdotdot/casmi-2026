"""The placeholder-subset checks (results/rankers/class3_ab/README.md, "Checks"), from the runs of subset_run.sh
(build/rankers/class3_ab/runs/<label>/: submission.csv, timing.json, log.txt, wall.json):

  P identical   P at main's 48479bf (p_main48479bf) and on this branch (p_branch): the two submission files byte for byte
  the new variant (ab) completes: a valid submission (deploy.kaggle.validate_submission) with a list for each of the 40
                molecules; its wall time; the channel's insertions (its log); the placeholder MRR of each run, information
                (deploy.kaggle.score_placeholder)

  .venv/bin/python -I rankers/class3_ab/subset.py     # results/rankers/class3_ab/subset.json

The new variant is not registered on main: run rankers/class3_ab/register.py first, in a private worktree.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from rankers.class3_ab import BUILD, RESULTS, VARIANT  # noqa: E402

RUNS = BUILD / "runs"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    import pandas as pd
    from deploy.kaggle import score_placeholder, validate_submission
    subset = pd.read_parquet(BUILD / "subset_40.parquet", columns=["molecule_id"])
    want = set(subset["molecule_id"].astype(str))
    doc = {"subset": {"file": "build/rankers/class3_ab/subset_40.parquet", "molecules": len(want), "spectra": len(subset),
                      "made_by": "numpy default_rng(0).choice of 40 of the placeholder's 400 molecules (rankers/perf/serve.py subset's rule)",
                      "sha256": sha(BUILD / "subset_40.parquet")},
           "settings": "rankers/class3_ab/subset_run.sh: predict/run.py, --processes 24, --threads 4, GLACIER_WORKERS=6x4, an empty GLACIER cache per run, no fragment cache",
           "runs": {}}
    for label in ("p_main48479bf", "p_branch", "ab"):
        d = RUNS / label
        if not (d / "submission.csv").exists():
            continue
        sub = pd.read_csv(d / "submission.csv", dtype=str)
        rec = json.loads((d / "wall.json").read_text())
        rec.update({"sha256": sha(d / "submission.csv"), "valid_molecules": validate_submission(d / "submission.csv"),
                    "all_subset_molecules": set(sub["molecule_id"]) == want})
        try:
            rec["placeholder"] = {k: (round(float(v), 5) if isinstance(v, float) else v) for k, v in (score_placeholder(d / "submission.csv") or {}).items()}
        except Exception as e:  # noqa: BLE001
            rec["placeholder_error"] = repr(e)
        log = (d / "log.txt").read_text()
        m = re.findall(r"class3 channel: ([\d,]+) molecules, ([\d,]+) gated by a library hit, ([\d,]+) candidates scored, ([\d,]+) inserted", log)
        if m:
            rec["class3_channel"] = dict(zip(("molecules", "gated", "candidates_scored", "inserted"), (int(x.replace(",", "")) for x in m[-1])))
        doc["runs"][label] = rec
    r = doc["runs"]
    if "p_main48479bf" in r and "p_branch" in r:
        doc["p_identical"] = r["p_main48479bf"]["sha256"] == r["p_branch"]["sha256"]
    if "ab" in r:
        a = pd.read_csv(RUNS / "ab" / "submission.csv", dtype=str).set_index("molecule_id")["smiles"]
        doc["ab_completes"] = bool(r["ab"]["valid_molecules"] == len(want) and r["ab"]["all_subset_molecules"])
        doc["ab_variant"] = VARIANT
        if (RUNS / "p_branch" / "submission.csv").exists():
            b = pd.read_csv(RUNS / "p_branch" / "submission.csv", dtype=str).set_index("molecule_id")["smiles"]
            doc["ab_lists_differing_from_p"] = int(sum(a[m] != b[m] for m in a.index))
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "subset.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()
