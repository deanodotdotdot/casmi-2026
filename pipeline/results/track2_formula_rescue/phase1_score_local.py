"""Phase 1 of Idea #22: Stage-2 scores of the formula rescue's candidates, on CPU (no GPU, no Colab).

Takes the rescue pools that `phase1_stage1_bench.py` cached (Condition A and B, `noref` and `twins`), keeps each
molecule's first `--cap` candidates in the rescue's own order, and scores the distinct (molecule, candidate) pairs with
the full `wave_d_s4` neural stack (`virtual_np_stage.score_virtual_candidates_live`: ens4_AB_ema, FLARE v1 + v2,
GLACIER v2, ICEBERG backfill). Refuses to run above 10,000 pairs (the swarm's local-scoring cap): above it, plan a
Colab run with `pipeline/isomer_rank/colab_batch_score.py --mode plan` instead.

Scores go to this checkout's `build/track2_formula_rescue/score_cache/<dataset>_rescue_stage2_scores.parquet`, in the
column layout of the Reach v2 score caches, so Phase 2 can join them. Reads no CASMI file.

  nice -n 10 env OMP_NUM_THREADS=1 .venv/bin/python -I pipeline/results/track2_formula_rescue/phase1_score_local.py --cap 16
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from pipeline.evaluation import dev04_cube as DC
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.paths import INPUTS, OUT

CACHE = OUT / "track2_formula_rescue" / "phase1"
SCORES = OUT / "track2_formula_rescue" / "score_cache"
LOCAL_SCORE_CAP = 10_000


def pairs_for(ds: str, cap: int) -> pd.DataFrame:
    frames = [pd.read_parquet(p) for p in sorted((CACHE / ds).glob("pool_*_*.parquet"))]
    if not frames:
        return pd.DataFrame(columns=["molecule_id", "key", "smiles"])
    df = pd.concat(frames, ignore_index=True).sort_values(["condition", "mode", "molecule_id", "pos"], kind="mergesort")
    df = df.groupby(["condition", "mode", "molecule_id"], sort=False).head(cap)
    return df[["molecule_id", "key", "smiles"]].drop_duplicates(["molecule_id", "key"]).reset_index(drop=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cap", type=int, default=16)
    ap.add_argument("--datasets", nargs="*", default=list(DC.DEV_DATASETS))
    ap.add_argument("--processes", type=int, default=int(os.environ.get("RESCUE_PROCESSES", "3")))
    args = ap.parse_args(argv)
    DC.assert_no_casmi(args.datasets)
    t0 = time.time()
    per_ds = {ds: pairs_for(ds, args.cap) for ds in args.datasets}
    total = sum(len(v) for v in per_ds.values())
    print(f"cap {args.cap}: {total:,} pairs " + str({k: len(v) for k, v in per_ds.items()}), flush=True)
    if total > LOCAL_SCORE_CAP:
        raise SystemExit(f"{total:,} pairs > {LOCAL_SCORE_CAP:,}: plan a Colab run (colab_batch_score.py --mode plan) instead")
    SCORES.mkdir(parents=True, exist_ok=True)
    rec = {"cap": args.cap, "datasets": {}}
    for ds, pairs in per_ds.items():
        if pairs.empty:
            rec["datasets"][ds] = {"n_pairs": 0}
            continue
        t1 = time.time()
        mols = sorted(pairs["molecule_id"].astype(str).unique().tolist())
        spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        cache_p = SCORES / f"{ds}_rescue_stage2_scores.parquet"
        sc = VNS.score_virtual_candidates_live(ds, mols, pairs.to_dict("records"), spectra_path, cache_path=cache_p,
                                               processes=args.processes, log=lambda s: print(s, flush=True))
        if cache_p.is_file():
            old = pd.read_parquet(cache_p)
            sc = pd.concat([old, sc], ignore_index=True).drop_duplicates(["molecule_id", "key"], keep="last")
        sc.to_parquet(cache_p, index=False)
        sc_req = sc.merge(pairs[["molecule_id", "key"]], on=["molecule_id", "key"], how="inner")
        rec["datasets"][ds] = {
            "n_pairs": int(len(pairs)),
            "n_scored": int(len(sc_req)),
            # iceberg_bf is NaN by design wherever GLACIER v2 is finite (ICEBERG only back-fills GLACIER's gaps)
            "nonfinite_by_column": {c: int((~np.isfinite(sc_req[c].to_numpy(np.float64))).sum())
                                    for c in sc_req.columns if c not in ("molecule_id", "key", "smiles")},
            "seconds": round(time.time() - t1, 1),
            "cache": str(cache_p),
        }
        print(f"[{ds}] {rec['datasets'][ds]}", flush=True)
    rec["total_pairs"] = int(total)
    rec["elapsed_sec"] = round(time.time() - t0, 1)
    rec["gpu_allocated"] = False
    out_p = Path(__file__).resolve().parent / "phase1_score_local.json"
    prev = json.loads(out_p.read_text()) if out_p.is_file() else {}
    if prev.get("cap") == args.cap:
        prev.setdefault("datasets", {}).update(rec["datasets"])
        prev["total_pairs_last_run"] = rec["total_pairs"]
        prev["elapsed_sec_last_run"] = rec["elapsed_sec"]
        rec = prev
    out_p.write_text(json.dumps(rec, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
