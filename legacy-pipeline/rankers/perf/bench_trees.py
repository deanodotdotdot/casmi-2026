"""TreeModel.raw (compiled walk) against raw_numpy on P's trees: 120,000 rows (400 molecules x TOP 300), seconds of each
and bit equality (results/rankers/perf/README.md).

  .venv/bin/python -I rankers/perf/bench_trees.py [--out results/rankers/perf/trees_bench.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=120000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    from predict.rerank import TreeModel
    m = TreeModel.read(ROOT / "predict" / "rerank_model_combined3_regroup_top300_poolstruct.json")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(args.rows, len(m.features))) * 2
    X[rng.random(X.shape) < 0.2] = np.nan
    t = time.perf_counter(); m.raw(X[:10]); compile_s = time.perf_counter() - t
    t = time.perf_counter(); a = m.raw(X); t_c = time.perf_counter() - t
    t = time.perf_counter(); b = m.raw_numpy(X); t_n = time.perf_counter() - t
    rec = {"rows": args.rows, "trees": len(m.trees), "first_call_s (compile or cache load)": round(compile_s, 2), "compiled_s": round(t_c, 2),
           "numpy_s": round(t_n, 2), "bit_identical": bool(np.array_equal(a, b))}
    print(json.dumps(rec, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(rec, indent=1) + "\n")


if __name__ == "__main__":
    main()
