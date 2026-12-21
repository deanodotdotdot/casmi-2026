"""Register a candidate of branch rankers-gate that its rule adopted (results/rankers/gate/rules.md): the variant
merge_rerank_<label> in predict/merge_params.json as a copy of the current recipe's
(merge_rerank_combined3_regroup_top300_poolstruct: settings, kaggle block, top 300, keep 350, GLACIER's G 100) with the
candidate's model (moved from build/rankers/gate/models/ into predict/) and scorers, `rerank.prior_beta` for an export
with a documentation prior (equal to its meta.prior_beta, which predict.prior.beta_of checks), and a `submission`
string that begins "NOT A SUBMISSION CANDIDATE: do not submit". The gate scorer reads no dataset, so the kaggle block is
the current recipe's.

  .venv/bin/python -I rankers/gate/register.py --label combined3_regroup_top300_poolstruct_gate --reason "..."
  .venv/bin/python -I rankers/gate/register.py --label spectral_top300_prior --reason "..."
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

BASE = "merge_rerank_combined3_regroup_top300_poolstruct"
NOT_A_CANDIDATE = "NOT A SUBMISSION CANDIDATE: do not submit (results/rankers/gate/README.md)."
GLACIER2 = "merge_rerank_combined3_regroup_top300_glacier2"


def register(label: str, reason: str) -> dict:
    params_path = ROOT / "predict" / "merge_params.json"
    params = json.loads(params_path.read_text())
    cfg = json.loads(json.dumps(params["variants"][BASE]))
    src = BUILD / "gate" / "models" / f"rerank_model_{label}.json"
    dst = ROOT / "predict" / f"rerank_model_{label}.json"
    if not dst.exists():
        if not src.exists():
            raise SystemExit(f"{src} is missing")
        shutil.move(str(src), str(dst))
        if src.with_suffix(".xgb.json").exists():
            shutil.move(str(src.with_suffix(".xgb.json")), str(dst.with_suffix(".xgb.json")))
    meta = json.loads(dst.read_text()).get("meta", {})
    if meta.get("top") != 300:
        raise SystemExit(f"{dst} was trained at top {meta.get('top')}, not 300")
    scorers = list(meta.get("scorers", []))
    what = f"with {', '.join(scorers)}"
    rerank = {**cfg["rerank"], "model": dst.name, "extra": scorers}
    if meta.get("prior") is not None:
        if meta.get("prior_beta") is None:
            raise SystemExit(f"{dst} carries a prior without its beta (meta.prior_beta)")
        rerank["prior_beta"] = float(meta["prior_beta"])
        what += (f"; trees on a feature subset without {', '.join(meta['feature_subset']['dropped'])}, plus prior_beta {meta['prior_beta']:g} x the "
                 f"documentation prior {json.dumps(meta['prior']['weights'])} (predict/prior.py)")
    cfg["submission"] = f"{NOT_A_CANDIDATE} {reason} What it is: the current recipe's variant ({BASE}) {what}"
    cfg["rerank"] = rerank
    params["variants"][f"merge_rerank_{label}"] = cfg
    if GLACIER2 in params["variants"]:  # glacier2's test re-registers its variant and expects the file byte for byte: it stays last
        params["variants"][GLACIER2] = params["variants"].pop(GLACIER2)
    params_path.write_text(json.dumps(params, indent=2) + "\n")
    return {"variant": f"merge_rerank_{label}", "model": dst.name, "md5": hashlib.md5(dst.read_bytes()).hexdigest(), "scorers": scorers,
            "prior_beta": rerank.get("prior_beta"), "kaggle": cfg["kaggle"], "submission": cfg["submission"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--label", required=True)
    ap.add_argument("--reason", required=True, help="why it is not a submission candidate (the README's words)")
    a = ap.parse_args()
    print(json.dumps(register(a.label, a.reason), indent=1))


if __name__ == "__main__":
    main()
