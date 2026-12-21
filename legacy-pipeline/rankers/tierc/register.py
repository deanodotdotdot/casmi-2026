"""Register the tier-C variant (results/rankers/tierc/README.md): P's variant (merge_rerank_combined3_regroup_top300_poolstruct,
its trees, scorers and scope unchanged) plus the tier_c block (predict/merge.py step 4b: the serving table of the dataset
mass-spec-tierc at factor 1.0) and that dataset in its kaggle block, inserted right after P in predict/merge_params.json
so that every other variant keeps its place; re-running it replaces the variant (its submission string from --submission
or the file named by --submission-file).

  .venv/bin/python -I rankers/tierc/register.py --submission-file results/rankers/tierc/submission_string.txt

Historical (the integration of 5 November 2026, experiments/tierc.md): tier C is not kept, so the variant is not registered
on main. predict/merge_params.json is pinned whole by champion.json (POLICY.md, "Evaluation and champion"), and an
unadopted variant does not justify a champion record change: registering it makes `lab doctor` report the parameters'
hash mismatch. Run this only in a private worktree, to reproduce kernel v17 or the tier-C reads (rankers/tierc/*.sh name
the variant); it writes exactly the variant that was submitted (results/kaggle/v17/timing.json, `variant`), with the
submission string of submission_string.txt, which now states the probe's score.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

from rankers.tierc import BASE, ROOT, VARIANT  # noqa: E402

PARAMS = ROOT / "predict" / "merge_params.json"
BLOCK = {"table": "mass-spec-tierc/tierc.parquet", "local": "build/rankers/tierc/kaggle_dataset", "factor": 1.0}
DATASET = {"slug": "mass-spec-tierc", "local": "build/rankers/tierc/kaggle_dataset"}


def variant(base: dict, submission: str) -> dict:
    v = {"submission": submission}
    v.update({k: copy.deepcopy(x) for k, x in base.items() if k not in ("submission", "kaggle")})
    v["tier_c"] = dict(BLOCK)
    k = copy.deepcopy(base["kaggle"])
    k["datasets"] = list(k["datasets"]) + [dict(DATASET)]
    v["kaggle"] = k
    return v


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--submission")
    g.add_argument("--submission-file")
    a = ap.parse_args()
    text = a.submission if a.submission is not None else Path(a.submission_file).read_text().strip()
    params = json.loads(PARAMS.read_text())
    out = {}
    for name, cfg in params["variants"].items():
        if name == VARIANT:
            continue
        out[name] = cfg
        if name == BASE:
            out[VARIANT] = variant(cfg, text)
    params["variants"] = out
    PARAMS.write_text(json.dumps(params, indent=2) + "\n")
    print(json.dumps(out[VARIANT], indent=1))


if __name__ == "__main__":
    main()
