"""The heavy job of the class-3 tables (results/rankers/class3/README.md, "Jobs"): per tier and library mask, every
molecule's analogues as the served path finds them (predict.scorers.analogue's search in the condition's visible
library, AnalogueScorer.find) and its library hits' best mean cosine (predict.merge.library_hits, the condition's
forbidden keys left out), written to build/rankers/class3/:

  analogues_t{tier}_{condition}.parquet   molecule_id, rank (1 = best), key, sim (entropy), cos, ent, dm
  hits_t{tier}_{condition}.parquet        molecule_id, best_mean (the largest mean cosine of a hit; 0 without one), n_hits

The class-2 and class-3 conditions hide the same library rows, so the class-3 mask's analogues serve both; their hits
differ only by the forbidden keys (class 3 forbids the tier's molecules and aliases), so both are written. Loads the
2.2 million-spectrum library: run alone, under rankers/poolprior/memory_watchdog.py (AGENTS.md).

  .venv/bin/python -I rankers/class3/dump.py --tiers 2 1 --conditions class3 class2 class1 --processes 4 --casmi
"""
from __future__ import annotations

import os
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BUILD = ROOT / "build" / "rankers" / "class3"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tiers", type=int, nargs="+", default=[2, 1])
    ap.add_argument("--conditions", nargs="+", default=["class3", "class2", "class1"])
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--casmi", action="store_true", help="also the CASMI 2022 query set (benchmark/casmi2022.py), every library row visible, as served")
    args = ap.parse_args()
    from benchmark import COMBINED
    from benchmark.baselines import load_queries, raw_query_rows
    from benchmark.conditions import hidden_candidate_keys, library_mask
    from predict.merge import library_hits, load_params
    from predict.scorers import Context, MoleculeInput
    from predict.scorers.analogue import SCORER as ANALOGUE
    from predict.search import Library
    from rankers.class3.oracle import library_structures
    from rankers.common import git_commit, log
    t0 = time.time()
    lib = Library(COMBINED)
    log(f"library {lib.n:,} rows ({time.time() - t0:.0f} s)")
    params = load_params()
    keep = set(library_structures()["molecule_key"])  # the tier-A pool rows of library molecules (every hit's candidate)
    record = {"git_commit": git_commit(), "processes": args.processes, "runs": {}}
    BUILD.mkdir(parents=True, exist_ok=True)
    for tier in args.tiers:
        rows_of = raw_query_rows(tier)
        queries = load_queries(tier)
        mols = [MoleculeInput(mid, rows_of[mid], [], []) for mid in rows_of]
        for condition in args.conditions:
            t1 = time.time()
            visible = library_mask(lib.molecule_key, lib.observation_key, tier, condition)
            forbidden = hidden_candidate_keys(tier, condition)
            run = {"visible_rows": int(visible.sum())}
            if condition != "class2":  # class 2 hides the rows class 3 hides: the class-3 analogues serve it
                ctx = Context("benchmark", library=lib, index=None, visible=visible, processes=args.processes, log=log, key=(tier, condition))
                found = ANALOGUE.find(mols, ctx)
                recs = [(mid, r + 1, k, *v) for mid, an in found.items() for r, (k, v) in enumerate(an.items())]
                df = pd.DataFrame(recs, columns=["molecule_id", "rank", "key", "sim", "cos", "ent", "dm"])
                df.to_parquet(BUILD / f"analogues_t{tier}_{condition}.parquet", index=False)
                run["analogues_s"] = round(time.time() - t1, 1)
                run["molecules_with_analogues"] = int(df["molecule_id"].nunique())
                run["analogues_median"] = float(df.groupby("molecule_id").size().median()) if len(df) else 0.0
            t2 = time.time()
            index = lib.index(visible)
            hits = []
            for mid, specs in queries.items():
                h = library_hits(specs, lib, index, params["library_ppm"], forbidden, keep=keep)
                hits.append((mid, max((x.mean for x in h.values()), default=0.0), len(h)))
            pd.DataFrame(hits, columns=["molecule_id", "best_mean", "n_hits"]).to_parquet(BUILD / f"hits_t{tier}_{condition}.parquet", index=False)
            run["hits_s"] = round(time.time() - t2, 1)
            record["runs"][f"t{tier}_{condition}"] = run
            log(f"tier {tier} {condition}: {run}")
    if args.casmi:  # the served condition of results/benchmark/casmi2022/README.md: the whole library, nothing forbidden
        from benchmark.casmi2022 import QUERIES
        from predict.run import load_views, scorer_rows
        t1 = time.time()
        rows_of = scorer_rows(QUERIES, False)
        _, by_mol, _, _ = load_views(QUERIES, False)
        mols = [MoleculeInput(mid, rows_of[mid], [], []) for mid in rows_of]
        ctx = Context("serve", library=lib, index=None, visible=None, processes=args.processes, log=log, key=("casmi2022", "served"))
        found = ANALOGUE.find(mols, ctx)
        recs = [(mid, r + 1, k, *v) for mid, an in found.items() for r, (k, v) in enumerate(an.items())]
        pd.DataFrame(recs, columns=["molecule_id", "rank", "key", "sim", "cos", "ent", "dm"]).to_parquet(BUILD / "analogues_casmi_served.parquet", index=False)
        index = lib.index(None)
        h = [(mid, max((x.mean for x in library_hits(specs, lib, index, params["library_ppm"], keep=keep).values()), default=0.0)) for mid, specs in by_mol.items()]
        pd.DataFrame(h, columns=["molecule_id", "best_mean"]).to_parquet(BUILD / "hits_casmi_served.parquet", index=False)
        record["runs"]["casmi_served"] = {"seconds": round(time.time() - t1, 1), "molecules": len(mols)}
        log(f"casmi: {record['runs']['casmi_served']}")
    record["seconds"] = round(time.time() - t0, 1)
    (BUILD / "dump.json").write_text(json.dumps(record, indent=1) + "\n")
    log(f"done in {record['seconds']} s")


if __name__ == "__main__":
    main()
