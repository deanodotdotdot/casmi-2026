"""Gain importances of the three stacked runs' boosters (results/rankers/poolprior/README.md): each feature's share of
the booster's total gain (XGBoost's total_gain over every split), the top features, and the scorer's own columns' share
and order. Cheap, from the .xgb.json exports; a permutation importance over the dev set's rows (rankers/stack.py
--importances) was not run.

  .venv/bin/python -I rankers/poolprior/importances.py --out results/rankers/poolprior/importances_gain.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

from rankers.common import BUILD, ROOT, dump, git_commit  # noqa: E402

RUNS = {"poolprior": ["frag2", "glacier", "analogue", "poolprior"], "poolevid": ["frag2", "glacier", "analogue", "poolevid"],
        "poolstruct": ["frag2", "glacier", "analogue", "poolstruct"]}


def booster_path(label: str) -> Path:
    name = f"rerank_model_combined3_regroup_top300_{label}.xgb.json"
    p = ROOT / "predict" / name  # a registered winner's export
    return p if p.exists() else BUILD / "poolprior" / "models" / name


def shares(label: str, scorers: list[str], top: int = 20) -> dict:
    import xgboost as xgb
    from predict.rerank import FEATURES
    from predict.scorers import load
    b = xgb.Booster()
    b.load_model(str(booster_path(label)))
    feats = list(FEATURES) + [c for s in scorers for c in load(s).columns]
    gain = b.get_score(importance_type="total_gain")
    total = sum(gain.values())
    by = {}
    for k, v in gain.items():
        name = feats[int(k[1:])] if k.startswith("f") and k[1:].isdigit() else k
        by[name] = v / total
    rows = sorted(by.items(), key=lambda kv: -kv[1])
    own = [(n, s) for n, s in rows if n.startswith(label + "_")]
    return {"booster": str(booster_path(label).relative_to(ROOT)), "features": len(feats), "trees": len(b.get_dump()),
            "top": [{"feature": n, "share": round(s, 4)} for n, s in rows[:top]],
            "own_share": round(sum(s for _, s in own), 4), "own": [{"feature": n, "share": round(s, 4)} for n, s in own],
            "unused_own": [c for c in load(scorers[-1]).columns if c not in by]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    doc = {label: shares(label, scorers) for label, scorers in RUNS.items()}
    doc["git_commit"] = git_commit()
    dump(doc, Path(a.out))
    for label in RUNS:
        d = doc[label]
        print(label, f"own share {d['own_share']}", "top own:", [(r["feature"], r["share"]) for r in d["own"][:6]], "unused:", len(d["unused_own"]))


if __name__ == "__main__":
    main()
