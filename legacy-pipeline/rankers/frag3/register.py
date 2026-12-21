"""Register the second iteration's winner (results/rankers/frag3/README.md) as merge_rerank_combined3_regroup_top300_frag3:
S1's variant (merge_rerank_combined3_regroup_top300: its settings, scope, GLACIER's G and kaggle block) with the winner's
exported model (predict/rerank_model_<label>.json, written by rankers/stack.py --export) and the scorers of its meta.
Key order kept; an existing variant of that name is replaced.

  .venv/bin/python -I rankers/frag3/register.py --label combined3_regroup_top300_frag3a
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

from rankers.common import ROOT  # noqa: E402

BASE, METHOD = "merge_rerank_combined3_regroup_top300", "merge_rerank_combined3_regroup_top300_frag3"


def register(label: str) -> dict:
    path = ROOT / "predict" / "merge_params.json"
    params = json.loads(path.read_text())
    base = params["variants"][BASE]
    model = ROOT / "predict" / f"rerank_model_{label}.json"
    meta = json.loads(model.read_text()).get("meta", {})
    if meta.get("top") != base["rerank"]["top"]:
        raise SystemExit(f"{model} was trained at top {meta.get('top')}, S1 at {base['rerank']['top']}")
    cfg = json.loads(json.dumps(base))
    cfg["submission"] = (f"merge_rerank + {'+'.join(meta['scorers'])} (rankers/README.md), trained with tier 2's regrouped lists (resample, weight "
                         f"share 0.20); scope: S4's first 300, GLACIER's first 100; frag3's second iteration (results/rankers/frag3/README.md)")
    cfg["rerank"] = {**cfg["rerank"], "model": model.name, "extra": list(meta["scorers"])}
    params["variants"][METHOD] = cfg
    path.write_text(json.dumps(params, indent=2) + "\n")
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--label", required=True)
    a = ap.parse_args()
    print(json.dumps(register(a.label), indent=1))


if __name__ == "__main__":
    main()
