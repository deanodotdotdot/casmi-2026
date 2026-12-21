"""Register the isdb candidate if its pre-registered rule adopts it (results/rankers/isdb/README.md, "The rules"): the
variant merge_rerank_<label> in predict/merge_params.json as a copy of P's (merge_rerank_combined3_regroup_top300_poolstruct:
settings, top 300, keep 350, GLACIER's G 100, kaggle block) with the candidate's model and scorers, the dataset
mass-spec-isdb added to the kaggle block, and a `submission` string that begins "NOT A SUBMISSION CANDIDATE: do not
submit". The export is moved from build/rankers/isdb/models/ into predict/ first. Refuses unless verdict.json adopts.

  .venv/bin/python -I rankers/isdb/register.py --label combined3_regroup_top300_poolstruct_isdb --reason "..."
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

from rankers.common import BUILD, RESULTS, ROOT  # noqa: E402

BASE = "merge_rerank_combined3_regroup_top300_poolstruct"
DATASET = {"slug": "mass-spec-isdb", "local": "build/rankers/isdb/kaggle_dataset"}
NOT_A_CANDIDATE = "NOT A SUBMISSION CANDIDATE: do not submit (results/rankers/isdb/README.md)."
GLACIER2 = "merge_rerank_combined3_regroup_top300_glacier2"


def register(label: str, reason: str, verdict: Path = RESULTS / "isdb" / "verdict.json") -> dict:
    v = json.loads(verdict.read_text())
    if not v.get("adopted"):
        raise SystemExit(f"{verdict} does not adopt the candidate: nothing is registered")
    params_path = ROOT / "predict" / "merge_params.json"
    params = json.loads(params_path.read_text())
    cfg = json.loads(json.dumps(params["variants"][BASE]))
    src = BUILD / "isdb" / "models" / f"rerank_model_{label}.json"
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
    if scorers != ["frag2", "glacier", "analogue", "poolstruct", "isdb"]:
        raise SystemExit(f"{dst}: scorers {scorers}, not P's plus isdb")
    cfg["submission"] = (f"{NOT_A_CANDIDATE} {reason} What it is: P ({BASE}: S1's recipe with the poolstruct columns) with isdb's seven "
                         f"columns (predict/scorers/isdb.py: the cosine of the measured spectra against the candidate's ISDB CFM-ID 4 "
                         f"prediction, NaN for a row held as tier B), scorers {', '.join(scorers)}; trees {dst.name}, trained on branch rankers-isdb")
    cfg["rerank"] = {**cfg["rerank"], "model": dst.name, "extra": scorers}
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
