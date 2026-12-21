"""Register the stacked ICEBERG variant (results/rankers/iceberg/README.md, Rule 3, when adopted): predict/merge_params.json
gains merge_rerank_<label>, a copy of S1's block (merge_rerank_combined3_regroup_top300) with the exported model
rerank_model_<label>.json, the scorers of its meta (frag2, glacier, analogue, iceberg), both scopes in scorer_extra
(GLACIER's 100, ICEBERG's G) and the private dataset mass-spec-iceberg (build/rankers/iceberg/kaggle_dataset) added to S1's
kaggle block. Every other variant and the key order are kept; the file is rewritten as rankers/stack.py --register writes it.

  .venv/bin/python -I rankers/iceberg/register.py --label combined3_regroup_top300_iceberg --iceberg-top 40
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

from rankers.common import ROOT  # noqa: E402

BASE = "merge_rerank_combined3_regroup_top300"
DATASET = {"slug": "mass-spec-iceberg", "local": "build/rankers/iceberg/kaggle_dataset"}


def register(label: str, iceberg_top: int) -> dict:
    from predict.scorers.iceberg._scorer import TOP_POSITIONS_KEY
    path = ROOT / "predict" / "merge_params.json"
    params = json.loads(path.read_text())
    cfg = json.loads(json.dumps(params["variants"][BASE]))
    model = ROOT / "predict" / f"rerank_model_{label}.json"
    meta = json.loads(model.read_text()).get("meta", {})
    if meta.get("top") != 300 or meta.get("scorers") != ["frag2", "glacier", "analogue", "iceberg"]:
        raise SystemExit(f"{model}: trained at top {meta.get('top')} with {meta.get('scorers')}")
    cfg["submission"] = cfg["submission"] + "; with ICEBERG's simulated-spectrum cosines (FOAM's MassSpecGym checkpoints, G " \
        f"{iceberg_top}, 35 eV; results/rankers/iceberg/README.md)"
    cfg["rerank"] = {**cfg["rerank"], "model": model.name, "extra": list(meta["scorers"]),
                     "scorer_extra": {**cfg["rerank"].get("scorer_extra", {}), TOP_POSITIONS_KEY: int(iceberg_top)}}
    cfg["kaggle"] = {**cfg["kaggle"], "datasets": cfg["kaggle"]["datasets"] + [DATASET]}
    params["variants"][f"merge_rerank_{label}"] = cfg
    path.write_text(json.dumps(params, indent=2) + "\n")
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--label", required=True)
    ap.add_argument("--iceberg-top", type=int, required=True)
    a = ap.parse_args()
    print(json.dumps(register(a.label, a.iceberg_top), indent=1))


if __name__ == "__main__":
    main()
