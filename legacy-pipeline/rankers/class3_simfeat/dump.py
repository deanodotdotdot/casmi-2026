"""The analogue search for the experiment's sets, as rankers/class3/dump.py runs it (predict.scorers.analogue's served
search, AnalogueScorer.find, in the condition's visible library: benchmark.conditions.library_mask), restricted to the
sets' molecules (the search is per molecule, so a subset's lists are the full run's). Written to build/simfeat/:

  analogues_t2_class3.parquet   tier 2's clean molecules under tier 2's class-3 mask (the channel's training table)
  analogues_t1_class1.parquet   tier 1's clean dev molecules under tier 1's class-1 mask (the cost proxy's table)
  dump.json                     the record

Tier 1's class-3 and r0.7 analogues come from benchmark/class3_radius/dump.py's deep list (build/radius/).

  MASS_SPEC_INPUT_ROOT=... .venv/bin/python -I rankers/class3_simfeat/dump.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pandas as pd  # noqa: E402

from rankers.class3_simfeat import BUILD  # noqa: E402

RUNS = ((2, "class3"), (1, "class1"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    args = ap.parse_args()
    from benchmark import COMBINED
    from benchmark.baselines import raw_query_rows
    from benchmark.conditions import library_mask
    from predict.scorers import Context, MoleculeInput
    from predict.scorers.analogue import SCORER as ANALOGUE
    from predict.search import Library
    from rankers.class3_simfeat.sets import tier1_clean_dev, tier2_clean
    from rankers.common import git_commit, log
    t0 = time.time()
    BUILD.mkdir(parents=True, exist_ok=True)
    lib = Library(COMBINED)
    log(f"library {lib.n:,} rows ({time.time() - t0:.0f} s)")
    rec = {"git_commit": git_commit(), "processes": args.processes, "runs": {}}
    for tier, condition in RUNS:
        t1 = time.time()
        ids = tier2_clean() if tier == 2 else tier1_clean_dev()
        rows_of = raw_query_rows(tier)
        mols = [MoleculeInput(m, rows_of[m], [], []) for m in ids if m in rows_of]
        visible = library_mask(lib.molecule_key, lib.observation_key, tier, condition)
        ctx = Context("benchmark", library=lib, index=None, visible=visible, processes=args.processes, log=log, key=(tier, condition, "simfeat"))
        found = ANALOGUE.find(mols, ctx)
        recs = [(mid, r + 1, k, *v) for mid, an in found.items() for r, (k, v) in enumerate(an.items())]
        df = pd.DataFrame(recs, columns=["molecule_id", "rank", "key", "sim", "cos", "ent", "dm"])
        df.to_parquet(BUILD / f"analogues_t{tier}_{condition}.parquet", index=False)
        rec["runs"][f"t{tier}_{condition}"] = {"molecules": len(mols), "visible_rows": int(visible.sum()), "molecules_with_analogues": int(df["molecule_id"].nunique()),
                                               "analogues_median": float(df.groupby("molecule_id").size().median()) if len(df) else 0.0,
                                               "seconds": round(time.time() - t1, 1)}
        log(f"tier {tier} {condition}: {rec['runs'][f't{tier}_{condition}']}")
    rec["seconds"] = round(time.time() - t0, 1)
    (BUILD / "dump.json").write_text(json.dumps(rec, indent=1) + "\n")
    log(f"done in {rec['seconds']} s")


if __name__ == "__main__":
    main()
