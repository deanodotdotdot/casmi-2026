"""Register the class-3 A+B variant (results/rankers/class3_ab/README.md) in predict/merge_params.json: exactly the
variant submitted as kernel v19 (results/kaggle/v19/timing.json, `variant`), with the submission string of
results/rankers/class3_ab/submission_string.txt, inserted right after the class-3 channel variant so that every other
variant keeps its place; re-running it replaces the variant.

  .venv/bin/python -I rankers/class3_ab/register.py

Historical (the integration of 6 November 2026, experiments/c3-submit.md): submission 58047325 scored 0.399 public against
P's 0.404, inside the board's 0.03 noise floor, so A+B is not kept and the variant is not registered on main.
predict/merge_params.json is pinned whole by champion.json, and an unadopted variant does not justify a champion record
change (`lab doctor` would report the parameters' hash mismatch). Run this only in a private worktree, to reproduce kernel
v19 or to serve the variant (rankers/class3_ab/subset.py names it).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

from rankers.class3_ab import RESULTS, ROOT, VARIANT  # noqa: E402

PARAMS = ROOT / "predict" / "merge_params.json"
AFTER = "merge_rerank_combined3_regroup_top300_poolstruct_class3_c3"  # the class-3 channel variant it extends
SUBMITTED = ROOT / "results" / "kaggle" / "v19" / "timing.json"
SUBMISSION_STRING = RESULTS / "submission_string.txt"


def variant() -> dict:
    """The submitted variant with the submission string that now states its score."""
    v = json.loads(SUBMITTED.read_text())["variant"]
    return {"submission": SUBMISSION_STRING.read_text().strip(), **{k: x for k, x in v.items() if k != "submission"}}


def registered(params: dict) -> dict:
    """`params` with the variant inserted right after AFTER (replacing an earlier registration)."""
    out = {}
    for name, cfg in params["variants"].items():
        if name == VARIANT:
            continue
        out[name] = cfg
        if name == AFTER:
            out[VARIANT] = variant()
    assert VARIANT in out, f"{AFTER} is not registered"
    return {**params, "variants": out}


def main() -> None:
    params = registered(json.loads(PARAMS.read_text()))
    PARAMS.write_text(json.dumps(params, indent=2) + "\n")
    print(json.dumps(params["variants"][VARIANT], indent=1))


if __name__ == "__main__":
    main()
