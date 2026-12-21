"""Register the rollup variant in predict/merge_params.json: the champion's variant (kernel v20) with the rolled-up
model of rankers/rollup/fit.py, the three new scorers in its `extra` list, the isdb dataset in its kaggle block and its
own submission string, inserted right after the champion's; re-running it replaces the variant.

  .venv/bin/python -I rankers/rollup/register.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

PARAMS = ROOT / "predict" / "merge_params.json"
BASE = "merge_rerank_combined3_regroup_top300_poolstruct_t1"   # the champion (kernel v20, public 0.420)
LABEL = "combined3_regroup_top300_poolstruct_t1_rollup"
VARIANT = f"merge_rerank_{LABEL}"
NEW_SCORERS = ["glacier2", "isdb", "adductfit"]
ISDB_DATASET = {"slug": "mass-spec-isdb", "local": "build/rankers/isdb/kaggle_dataset"}
SUBMISSION = (
    "The rollup (the user's instruction of 6 November 2026: everything with a positive dev board delta in one submission): "
    "the champion's variant (kernel v20, public 0.420) with the trees rerank_model_combined3_regroup_top300_poolstruct_t1_rollup.json "
    "(rankers/rollup/fit.py): its recipe (tier 2 plus the 609 GLACIER-clean would-be A and B dev molecules, the regrouped lists at 0.2 "
    "of the class-2 weight, 720 rounds, 8 threads) on its 92 columns plus glacier2's 17, isdb's 7 and adductfit's 23, with monotone "
    "constraints on the columns whose direction tier 2 supports, five seeds averaged. No dev reading of its own (it trained on the dev "
    "molecules); results/rollup/crossfit.json (the same recipe cross-fitted on gap-crossfit2's folds, against gap-crossfit2) is its estimate.")


def variant(params: dict) -> dict:
    cfg = json.loads(json.dumps(params["variants"][BASE]))
    model = ROOT / "predict" / f"rerank_model_{LABEL}.json"
    meta = json.loads(model.read_text())["meta"]
    extra = list(cfg["rerank"]["extra"]) + NEW_SCORERS
    if meta["top"] != cfg["rerank"]["top"] or list(meta["scorers"]) != extra:
        raise SystemExit(f"the model's scope or scorers differ from the variant's: {meta['top']} {meta['scorers']} against {cfg['rerank']['top']} {extra}")
    cfg["submission"] = SUBMISSION
    cfg["rerank"] = {**cfg["rerank"], "model": model.name, "extra": extra}
    datasets = [d for d in cfg["kaggle"]["datasets"] if d["slug"] != ISDB_DATASET["slug"]] + [ISDB_DATASET]
    cfg["kaggle"] = {**cfg["kaggle"], "datasets": datasets}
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
