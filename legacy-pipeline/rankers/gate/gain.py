"""The boosters' total-gain shares per column (XGBoost's own model files, the loss change summed over each column's
splits): which columns the trees of the two stacked runs split on (not what they are worth out of sample). Light.

  .venv/bin/python -I rankers/gate/gain.py      # results/rankers/gate/gain_shares.json
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script under `python -I`

from rankers.common import BUILD, ROOT, RESULTS, dump, git_commit  # noqa: E402

MODELS = {"gate (fix 1)": BUILD / "gate" / "models" / "rerank_model_combined3_regroup_top300_poolstruct_gate.xgb.json",
          "spectral (fix 2)": BUILD / "gate" / "models" / "rerank_model_spectral_top300.xgb.json",
          "current recipe P": ROOT / "predict" / "rerank_model_combined3_regroup_top300_poolstruct.xgb.json"}


def shares(path: Path) -> dict:
    d = json.loads(path.read_text())
    names = d["learner"]["feature_names"]
    gain, splits = collections.Counter(), collections.Counter()
    trees = d["learner"]["gradient_booster"]["model"]["trees"]
    for t in trees:
        for left, f, lc in zip(t["left_children"], t["split_indices"], t["loss_changes"]):
            if left >= 0:
                gain[names[f]] += lc
                splits[names[f]] += 1
    tot = sum(gain.values())
    cols = {c: {"share": round(gain[c] / tot, 4), "splits": splits[c]} for c in sorted(names, key=lambda c: -gain[c])}
    groups = collections.Counter()
    for c in names:
        groups[c.split("_", 1)[0] if c.split("_", 1)[0] in ("frag2", "glacier", "analogue", "poolstruct", "gate") else "FEATURES"] += gain[c]
    return {"trees": len(trees), "columns": cols, "groups": {g: round(v / tot, 4) for g, v in groups.most_common()}}


def main() -> None:
    doc = {"git_commit": git_commit(), "models": {k: {"file": str(p.relative_to(ROOT)), **shares(p)} for k, p in MODELS.items()}}
    dump(doc, RESULTS / "gate" / "gain_shares.json")
    for k, v in doc["models"].items():
        print(k, v["trees"], v["groups"], list(v["columns"].items())[:6])


if __name__ == "__main__":
    main()
