"""The record of glacier2's score tables (results/rankers/glacier2/score_tables.json): each table's manifest
(rankers/score.py's build/rankers/glacier2/scores_<table>.json: rows, molecules, seconds, NaN shares, simulations made),
its md5, and the presimulation that filled GLACIER's cache before them (build/rankers/glacier2/presimulate.json).

  .venv/bin/python -I rankers/glacier2/score_tables.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

OWN = ROOT / "build" / "rankers" / "glacier2"
TABLES = ("t1_top300", "t1_retier_top300", "t1_retier_resample_top300", "t2_top300", "t2_retier_resample_top300")


def main() -> None:
    from rankers.common import RESULTS, git_commit
    doc = {"git_commit": git_commit(), "tables": {}}
    for t in TABLES:
        p = OWN / f"scores_{t}.parquet"
        man = json.loads(p.with_suffix(".json").read_text())
        doc["tables"][t] = {"path": str(p.relative_to(ROOT)), "md5": hashlib.md5(p.read_bytes()).hexdigest(),
                            **{k: man[k] for k in ("rows", "molecules", "conditions", "seconds", "nan_share", "version", "git_commit", "finished") if k in man},
                            "scope": man.get("scope"), "scorer_timing": man.get("scorer_timing")}
    pre = json.loads((OWN / "presimulate.json").read_text())
    doc["presimulate"] = {k: pre[k] for k in ("pairs", "cached", "to_simulate", "by_label", "recheck", "processes", "threads", "simulate_s",
                                              "ms_per_simulation_wall", "parts_written", "total_s", "finished", "policy", "n_mode", "k_mode")}
    out = RESULTS / "glacier2" / "score_tables.json"
    out.write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({t: (v["rows"], v["molecules"], v["md5"]) for t, v in doc["tables"].items()}, indent=1))


if __name__ == "__main__":
    main()
