"""Which condition-blind pre-order keeps the answer when only the first N products of a pool go to ens4? (dev folds 0-4)

For every Class 3 episode whose D_Blocal25_or_C10 Top-12 holds the answer, rebuild the episode's pool under a few
reduced configs (fewer C4 seeds, fewer seeds) and report where the answer's SMILES sits in each pre-order. A capped run
can only move the answer up (it removes other products), so "answer within the first N" counts hits that a capped run
keeps for sure. Reads only this run's build outputs.

  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w16b_y4_seed_edit_gen/cap_scan.py
"""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import sys

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import run as RUN  # noqa: E402
from pipeline.seed_edit_gen import generator as GEN  # noqa: E402

ORDERS = {
    "seed_rank_then_routes": lambda s, p: (p.min_seed_rank, -p.n_routes, p.hops, s),
    "routes_then_seed_rank": lambda s, p: (-p.n_routes, p.min_seed_rank, p.hops, s),
    "blocal_first_then_seed_rank": lambda s, p: (0 if p.kinds & GEN.A_BIT else 1, p.min_seed_rank, -p.n_routes, s),
}
CAPS = (50, 100, 150, 200, 300, 500)
REDUCED = {
    "D_Blocal25_or_C10": GEN.CONFIGS["D_Blocal25_or_C10"],
    "D_c4top3": GEN.Config("D_c4top3", 10, c4_top=3, blocal_parents=25),
    "D_noC4": GEN.Config("D_noC4", 10, c4_top=0, blocal_parents=25),
    "D_K5_noC4": GEN.Config("D_K5_noC4", 5, c4_top=0, blocal_parents=25),
    "Blocal25_only": GEN.Config("Blocal25_only", 0, c4_top=0, blocal_parents=25),
}


def main():
    prep = RUN.load_prep()
    edits = RUN.load_edits()
    blocal = RUN.load_blocal()
    with gzip.open(RUN.WORK / "emit.json.gz", "rt") as fh:
        emit = json.load(fh)
    hits = []
    for e in emit:
        if e["config"] != "D_Blocal25_or_C10" or e["condition"] not in ("B_tier3a", "B_tier3b"):
            continue
        truth = set(prep["queries"][e["molecule_id"]]["eval"]["truth_keys"])
        ans = [r["smiles"] for r in e["rows"][:12] if r["key"] in truth]
        if ans:
            hits.append((e["molecule_id"], e["condition"], ans[0]))
    out = {"episodes_with_d_top12_hit": len(hits), "configs": {}}
    sizes = {c: [] for c in REDUCED}
    for cname, cfg in REDUCED.items():
        pos = {o: [] for o in ORDERS}
        in_pool = 0
        for mid, cond, smi in hits:
            pool, _ = RUN.pool_for(prep["queries"][mid], cond, cfg, edits, blocal)
            sizes[cname].append(len(pool))
            if smi not in pool:
                for o in ORDERS:
                    pos[o].append(10 ** 9)
                continue
            in_pool += 1
            for o, f in ORDERS.items():
                order = sorted(pool.items(), key=lambda kv: f(kv[0], kv[1]))
                pos[o].append(1 + [k for k, _ in order].index(smi))
        out["configs"][cname] = {
            "answer_in_pool": in_pool, "pool_size_on_these_episodes_median": float(np.median(sizes[cname])),
            "kept_within_cap": {o: {str(n): int(sum(p <= n for p in v)) for n in CAPS} for o, v in pos.items()}}
        print(cname, json.dumps(out["configs"][cname]), flush=True)
    RUN.dump(RUN.HERE / "cap_scan.json", out)


if __name__ == "__main__":
    main()
