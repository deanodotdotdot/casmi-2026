"""GLACIER on the channel's candidates and the GLACIER columns of each table (features.py).

The simulations are the glacier scorer's own (predict.scorers.glacier._scorer.GlacierScorer.simulate: one pair at a
time, batch 1, the 256 strongest merged peaks kept), in a private cache (GLACIER_SIM_CACHE = build/simfeat/sim_cache;
the shared caches are never read or written) and on the local layout GLACIER_WORKERS = 4x4 (4 worker processes of 4
torch threads, the scorer's default on 16 CPUs, pinned here so that every simulation of the experiment is made the same
way). Only candidates of molecules with an [M+H]+-family spectrum are simulated (the others' columns are NaN whatever
the simulation), each distinct SMILES once.

  build/simfeat/gl_<table>.parquet   the table's row order: molecule_id, smiles (and job), the COLUMNS of features.py
  build/simfeat/simulate.json        simulations, seconds, layout, counts per table

  MASS_SPEC_INPUT_ROOT=... .venv/bin/python -I rankers/class3_simfeat/simulate.py [--tables t2_class3 t1radius t1_class1]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.class3_simfeat import BUILD  # noqa: E402

LAYOUT = "4x4"  # GLACIER_WORKERS: worker processes x torch threads (numerics: identical for every simulation here)
TABLES = {"t2_class3": (2, BUILD / "cands_t2_class3.parquet"), "t1radius": (1, BUILD / "t1radius" / "cands.parquet"),
          "t1_class1": (1, BUILD / "cands_t1_class1.parquet")}


def table_columns(df: pd.DataFrame, rows_of: dict, sims: dict) -> np.ndarray:
    """The GLACIER columns of a table's rows (grouped by `job` when the table has one, else by molecule), row-aligned."""
    from rankers.class3_simfeat.features import COLUMNS, h_spectra, molecule_columns, sim_key
    out = np.full((len(df), len(COLUMNS)), np.nan)
    by = "job" if "job" in df.columns else "molecule_id"
    spectra_of: dict = {}
    for _, g in df.groupby(by, sort=False):
        mid = g["molecule_id"].iloc[0]
        if mid not in spectra_of:
            spectra_of[mid] = h_spectra(rows_of.get(mid))
        out[g.index.to_numpy()] = molecule_columns(spectra_of[mid], [sims.get(sim_key(s)) for s in g["smiles"]])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tables", nargs="+", default=list(TABLES), choices=list(TABLES))
    ap.add_argument("--count-only", action="store_true", help="count the simulations each table needs, simulate nothing")
    args = ap.parse_args()
    os.environ["GLACIER_SIM_CACHE"] = str(BUILD / "sim_cache")
    os.environ["GLACIER_WORKERS"] = LAYOUT
    from benchmark.baselines import raw_query_rows
    from predict.scorers.glacier._scorer import GlacierScorer, workers_layout
    from rankers.class3_simfeat.features import COLUMNS, h_spectra, sim_key
    from rankers.common import git_commit, log
    t0 = time.time()
    tables = {}
    rows = {1: raw_query_rows(1), 2: raw_query_rows(2)}
    need: dict = {}
    rec = {"git_commit": git_commit(), "layout": LAYOUT, "adduct": "[M+H]+", "energy_ev": 35.0, "instrument": "QTOF", "tables": {}}
    for name in args.tables:
        tier, path = TABLES[name]
        import pyarrow.parquet as pq
        names = pq.read_schema(path).names
        df = pd.read_parquet(path, columns=[c for c in ("job", "molecule_id", "smiles") if c in names])
        tables[name] = df
        has_h = {m: bool(h_spectra(rows[tier].get(m))) for m in df["molecule_id"].unique()}
        keep = df["molecule_id"].map(has_h).to_numpy(bool)
        s = list(dict.fromkeys(df.loc[keep, "smiles"]))
        need[name] = s
        rec["tables"][name] = {"rows": len(df), "molecules": int(df["molecule_id"].nunique()), "molecules_with_h_spectra": int(sum(has_h.values())),
                               "rows_simulated": int(keep.sum()), "distinct_smiles_simulated": len(s)}
    allp = list(dict.fromkeys(sim_key(s) for name in args.tables for s in need[name]))
    rec["distinct_simulations"] = len(allp)
    log(f"simulations needed: {len(allp):,}; {json.dumps(rec['tables'])}")
    if args.count_only:
        print(json.dumps(rec, indent=1))
        return
    sc = GlacierScorer()
    sc.prepare(SimpleNamespace(processes=len(os.sched_getaffinity(0)), log=log))
    cached = sum(1 for p in allp if p in sc.sims)
    t1 = time.time()
    sc.simulate(allp, log)
    rec["simulate"] = {"cached_before": cached, "simulated": len(allp) - cached, "seconds": round(time.time() - t1, 1),
                       "layout": list(workers_layout(len(allp) - cached) or ()), "refused": int(sum(sc.sims[p] is None for p in allp))}
    sc.close()
    for name in args.tables:
        tier, path = TABLES[name]
        df = tables[name]
        X = table_columns(df, rows[tier], sc.sims)
        out = df.copy()
        for j, c in enumerate(COLUMNS):
            out[c] = X[:, j]
        out.to_parquet(BUILD / f"gl_{name}.parquet", index=False)
        rec["tables"][name]["rows_with_gl_cos"] = int(np.isfinite(X[:, 0]).sum())
        if np.isinf(X).any():
            raise SystemExit("an infinite GLACIER column")
    rec["seconds"] = round(time.time() - t0, 1)
    (BUILD / "simulate.json").write_text(json.dumps(rec, indent=1) + "\n")
    log(f"done: {json.dumps(rec)}")


if __name__ == "__main__":
    main()
