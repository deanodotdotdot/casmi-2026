"""Register the gap-final variant in predict/merge_params.json: the champion's variant with the model of
rankers/gap_final/fit.py and its own submission string, inserted right after the champion's so that every other
variant keeps its place; re-running it replaces the variant.

  .venv/bin/python -I rankers/gap_final/register.py

History. Until its submission was scored the variant was registered only in the worktree /home/dean/mass-spec-gap-final,
because predict/merge_params.json is pinned whole by champion.json. Submission 58064031 (kernel v20) then scored 0.420,
the best public score, which makes it the champion (POLICY.md, the user's rule of 6 November 2026); the variant is
registered on main from that point, and champion.json names it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

PARAMS = ROOT / "predict" / "merge_params.json"
BASE = "merge_rerank_combined3_regroup_top300_poolstruct"   # the v16 variant it extends (the champion until 6 November 2026)
LABEL = "combined3_regroup_top300_poolstruct_t1"
VARIANT = f"merge_rerank_{LABEL}"
SUBMISSION = (
    "Submitted on the user's authorization of 6 November 2026 (kernel v20, submission 58064031, public 0.420: the best "
    "public score, so the champion by POLICY.md's rule; results/kaggle/README.md, 'The reading of 6 November 2026'): the "
    "v16 variant with the trees rerank_model_combined3_regroup_top300_poolstruct_t1.json, gap-crossfit2's recipe with no "
    "fold held out (rankers/gap_final/fit.py): the same 92 columns and setting fitted on tier 2 plus the 609 GLACIER-clean "
    "would-be A and B tier-1 dev molecules, the regrouped lists' share of the class-2 weight held at 0.2, 720 rounds, 8 "
    "threads. No dev reading of its own (it trained on the dev molecules); the cross-fit of results/gap/crossfit2 was its "
    "estimate: expected board +0.017 [+0.010, +0.024] at p2B 0.2; the board read +0.016 over v16's 0.404, under its 0.03 "
    "noise floor. The final slice has not been read.")


def variant(params: dict) -> dict:
    cfg = json.loads(json.dumps(params["variants"][BASE]))
    model = ROOT / "predict" / f"rerank_model_{LABEL}.json"
    meta = json.loads(model.read_text())["meta"]
    if meta["top"] != cfg["rerank"]["top"] or list(meta["scorers"]) != list(cfg["rerank"]["extra"]):
        raise SystemExit("the model's scope or scorers differ from the champion variant's")
    cfg["submission"] = SUBMISSION
    cfg["rerank"] = {**cfg["rerank"], "model": model.name}
    return cfg


def registered(params: dict) -> dict:
    out = {}
    for name, cfg in params["variants"].items():
        if name == VARIANT:
            continue
        out[name] = cfg
        if name == BASE:
            out[VARIANT] = variant(params)
    assert VARIANT in out, f"{BASE} is not registered"
    return {**params, "variants": out}


def main() -> None:
    params = registered(json.loads(PARAMS.read_text()))
    PARAMS.write_text(json.dumps(params, indent=2) + "\n")
    print(json.dumps(params["variants"][VARIANT], indent=1))


if __name__ == "__main__":
    main()
