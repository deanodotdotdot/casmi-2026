"""Gain importances of the isdb candidate's booster (results/rankers/isdb/README.md): each feature's share of the
booster's total gain (XGBoost's total_gain), the top features and isdb's own columns, as rankers/poolprior/importances.py
reads poolprior's. Cheap, from the .xgb.json export; information only.

  .venv/bin/python -I rankers/isdb/importances.py      # results/rankers/isdb/importances_gain.json
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

from rankers.common import BUILD, RESULTS, ROOT, dump, git_commit  # noqa: E402

LABEL = "combined3_regroup_top300_poolstruct_isdb"
SCORERS = ["frag2", "glacier", "analogue", "poolstruct", "isdb"]


def main() -> None:
    import xgboost as xgb
    from predict.rerank import FEATURES
    from predict.scorers import load
    name = f"rerank_model_{LABEL}.xgb.json"
    path = ROOT / "predict" / name if (ROOT / "predict" / name).exists() else BUILD / "isdb" / "models" / name
    b = xgb.Booster()
    b.load_model(str(path))
    feats = list(FEATURES) + [c for s in SCORERS for c in load(s).columns]
    gain = b.get_score(importance_type="total_gain")
    total = sum(gain.values())
    by = {(feats[int(k[1:])] if k.startswith("f") and k[1:].isdigit() else k): v / total for k, v in gain.items()}
    rows = sorted(by.items(), key=lambda kv: -kv[1])
    own = [(n, s) for n, s in rows if n.startswith("isdb_")]
    doc = {"booster": str(path), "features": len(feats), "trees": len(b.get_dump()), "top": [{"feature": n, "share": round(s, 4)} for n, s in rows[:20]],
           "isdb_share": round(sum(s for _, s in own), 4), "isdb": [{"feature": n, "share": round(s, 4), "rank": [r[0] for r in rows].index(n) + 1} for n, s in own],
           "isdb_unused": [c for c in load("isdb").columns if c not in by], "git_commit": git_commit()}
    dump(doc, RESULTS / "isdb" / "importances_gain.json")
    print(doc["isdb_share"], doc["isdb"], doc["isdb_unused"], doc["trees"])


if __name__ == "__main__":
    main()
