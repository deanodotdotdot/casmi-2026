"""Register a winning poolprior candidate (results/rankers/poolprior/README.md, "The read and the adoption rule"): the
variant merge_rerank_<label> in predict/merge_params.json as a copy of S1's (merge_rerank_combined3_regroup_top300:
settings, kaggle block, top 300, keep 350, GLACIER's G 100) with the candidate's scorers and model, the dataset
mass-spec-poolprior added to the kaggle block when a scorer reads the tier-A table (poolevid, poolprior), and a
`submission` string that begins "NOT A SUBMISSION CANDIDATE: do not submit", as merge_rerank_combined3_regroup_top300_glacier2's
does. The export is moved from build/rankers/poolprior/models/ into predict/ first.

  .venv/bin/python -I rankers/poolprior/register.py --label combined3_regroup_top300_poolevid --reason "..."
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

from rankers.common import BUILD, ROOT  # noqa: E402

BASE = "merge_rerank_combined3_regroup_top300"
DATASET = {"slug": "mass-spec-poolprior", "local": "build/rankers/poolprior/kaggle_dataset"}
NOT_A_CANDIDATE = "NOT A SUBMISSION CANDIDATE: do not submit (results/rankers/poolprior/README.md)."
GLACIER2 = "merge_rerank_combined3_regroup_top300_glacier2"


def register(label: str, reason: str) -> dict:
    params_path = ROOT / "predict" / "merge_params.json"
    params = json.loads(params_path.read_text())
    cfg = json.loads(json.dumps(params["variants"][BASE]))
    src = BUILD / "poolprior" / "models" / f"rerank_model_{label}.json"
    dst = ROOT / "predict" / f"rerank_model_{label}.json"
    if not dst.exists():
        if not src.exists():
            raise SystemExit(f"{src} is missing: the stacked run's export")
        shutil.move(str(src), str(dst))
        if src.with_suffix(".xgb.json").exists():
            shutil.move(str(src.with_suffix(".xgb.json")), str(dst.with_suffix(".xgb.json")))
    meta = json.loads(dst.read_text()).get("meta", {})
    if meta.get("top") != 300:
        raise SystemExit(f"{dst} was trained at top {meta.get('top')}, not 300")
    scorers = list(meta.get("scorers", []))
    cfg["submission"] = (f"{NOT_A_CANDIDATE} {reason} What it is: {cfg['submission']}; with {scorers[-1]} "
                         f"(predict/scorers/{scorers[-1]}.py), scorers {', '.join(scorers)}")
    cfg["rerank"] = {**cfg["rerank"], "model": dst.name, "extra": scorers}
    if scorers[-1] in ("poolevid", "poolprior"):
        datasets = [d for d in cfg["kaggle"]["datasets"] if d["slug"] != DATASET["slug"]] + [dict(DATASET)]
        cfg["kaggle"] = {**cfg["kaggle"], "datasets": datasets}
    params["variants"][f"merge_rerank_{label}"] = cfg
    if GLACIER2 in params["variants"]:  # glacier2's test re-registers its variant and expects the file byte for byte: it stays last
        params["variants"][GLACIER2] = params["variants"].pop(GLACIER2)
    params_path.write_text(json.dumps(params, indent=2) + "\n")
    return {"variant": f"merge_rerank_{label}", "model": dst.name, "md5": hashlib.md5(dst.read_bytes()).hexdigest(), "scorers": scorers,
            "kaggle": cfg["kaggle"], "submission": cfg["submission"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--label", required=True)
    ap.add_argument("--reason", required=True, help="why it is not a submission candidate (the README's words)")
    a = ap.parse_args()
    print(json.dumps(register(a.label, a.reason), indent=1))


if __name__ == "__main__":
    main()
