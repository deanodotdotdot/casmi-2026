"""Phase 1 of Idea #22: the Stage-2 load of the formula rescue, from the pools `phase1_stage1_bench.py` cached.

For each cap on rescue candidates per molecule, counts the distinct (molecule, candidate) pairs that Stage 2 would have
to score across Condition A and Condition B and both hide modes, per dataset, and the Condition-A candidates per
molecule. Writes `phase1_pairs.json` beside itself. Reads only this checkout's `build/track2_formula_rescue/phase1/`.

  .venv/bin/python -I pipeline/results/track2_formula_rescue/phase1_pairs.py
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from pipeline.evaluation import dev04_cube as DC
from pipeline.paths import OUT

CACHE = OUT / "track2_formula_rescue" / "phase1"
CAPS = (1, 2, 3, 4, 6, 8, 12, 16, 10_000)
LOCAL_SCORE_CAP = 10_000


def main() -> int:
    out: dict = {"caps": {}, "local_score_cap": LOCAL_SCORE_CAP}
    frames = []
    for ds in DC.DEV_DATASETS:
        for p in sorted((CACHE / ds).glob("pool_*_*.parquet")):
            frames.append(pd.read_parquet(p))
    if not frames:
        raise SystemExit("no cached pools: run phase1_stage1_bench.py first")
    df = pd.concat(frames, ignore_index=True)
    for k in CAPS:
        capped = df.sort_values(["dataset", "condition", "mode", "molecule_id", "pos"], kind="mergesort")
        capped = capped.groupby(["dataset", "condition", "mode", "molecule_id"], sort=False).head(k)
        per_ds = {}
        for ds, g in capped.groupby("dataset"):
            per_ds[ds] = {
                "unique_pairs": int(g[["molecule_id", "key"]].drop_duplicates().shape[0]),
                "by_condition_mode": {f"{c}_{m}": int(len(gg)) for (c, m), gg in g.groupby(["condition", "mode"])},
            }
        total = int(capped[["dataset", "molecule_id", "key"]].drop_duplicates().shape[0])
        out["caps"]["uncapped" if k >= 10_000 else f"cap{k}"] = {
            "unique_pairs_total": total,
            "score_locally": total <= LOCAL_SCORE_CAP,
            "per_dataset": per_ds,
        }
    p = Path(__file__).resolve().parent / "phase1_pairs.json"
    p.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v["unique_pairs_total"] for k, v in out["caps"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
