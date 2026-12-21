"""Tier 2's query embeddings (build/merge/query_embeddings_t2.npy is absent from the input root): the final ranker's
(predict.CHECKPOINT's file in the input root) ranker.score.embed_queries on tier 2's query spectra, in the answers'
molecule order and each molecule's spectra in file order (benchmark.baselines.merge_query_embeddings' layout), torch
pinned to TORCH_THREADS. First a fresh embedding of tier 1's first 64 query spectra is checked against the input root's
tier-1 cache (the benchmark's own check, 1e-4), so that this machine's numerics match the cache the tier-1 tables read.

  python -I rankers/class3_isdbref/embed.py     # build/isdbref/query_embeddings_t2.npy and embed.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.class3_isdbref import BUILD, inp  # noqa: E402

TORCH_THREADS = 4  # rankers/class3/table.py's (numerics, not a resource limit)
CHECKPOINT = "build/ranker/checkpoints/final/best.pt"


def flat_queries(tier: int):
    from ranker.score import load_queries
    ids = list(pd.read_parquet(inp(f"build/benchmark/tier{tier}_answers.parquet"), columns=["molecule_id"])["molecule_id"].astype(str))
    rq = load_queries(inp(f"build/benchmark/tier{tier}_queries.parquet"))
    return ids, rq, [s for m in ids for s in rq[m]]


def main() -> None:
    import torch
    from ranker.model import PairModel
    from ranker.score import embed_queries
    torch.set_num_threads(TORCH_THREADS)
    t0 = time.time()
    model = PairModel.load(inp(CHECKPOINT), "cpu")[0]
    _, _, flat1 = flat_queries(1)
    cache1 = np.load(inp("build/merge/query_embeddings_t1.npy"))
    d1 = float(np.abs(embed_queries(model, flat1[:64], "cpu") - cache1[:64]).max())
    rec = {"checkpoint": CHECKPOINT, "torch_threads": TORCH_THREADS, "tier1_cache_check": {"spectra": 64, "max_abs_difference": d1, "pass": d1 <= 1e-4}}
    print(json.dumps(rec), flush=True)
    if d1 > 1e-4:
        raise SystemExit("this machine's query embeddings do not match the tier-1 cache")
    ids, rq, flat2 = flat_queries(2)
    t1 = time.time()
    emb = embed_queries(model, flat2, "cpu")
    BUILD.mkdir(parents=True, exist_ok=True)
    np.save(BUILD / "query_embeddings_t2.npy", emb)
    rec.update({"tier2": {"molecules": len(ids), "spectra": len(flat2), "shape": list(emb.shape), "seconds": round(time.time() - t1, 1)},
                "seconds": round(time.time() - t0, 1)})
    (BUILD / "embed.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
