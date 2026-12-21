"""The benchmark tables' GLACIER values against this code: a seeded sample of the simulations cached for the score tables
(build/rankers/poolprior/sim_cache, the cache P's end-to-end run and skew check read) recomputed one at a time on 4 threads
with the fragment step of _dag.py and with the original (_breakpoints_to_patterns_reference), each kept as the scorer
keeps it (strongest), compared bit for bit with the cached value (results/rankers/perf/README.md).

  .venv/bin/python -I rankers/perf/glacier_cache_check.py --n 2000 --out results/rankers/perf/glacier_cache_check.json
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
    ap.add_argument("--cache", default=str(ROOT / "build" / "rankers" / "poolprior" / "sim_cache"))
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    import pyarrow.parquet as pq
    import torch
    from predict.scorers.glacier import ADDUCTS, load, simulate
    from predict.scorers.glacier._model import CheckpointGLACIER
    from predict.scorers.glacier._scorer import INSTRUMENT, LOCAL_CHECKPOINT, strongest
    parts = sorted(Path(args.cache).glob("part-*.parquet"))
    rng = np.random.default_rng(args.seed)
    rows = []
    for p in rng.choice(parts, size=min(len(parts), 40), replace=False):
        t = pq.read_table(p).to_pydict()
        k = rng.choice(len(t["smiles"]), size=min(len(t["smiles"]), max(1, args.n // 40)), replace=False)
        rows += [(t["smiles"][i], t["adduct"][i], t["energy"][i], t["mz"][i], t["intensity"][i]) for i in k if t["adduct"][i] in ADDUCTS]  # the scorer simulates only these
    model = load(LOCAL_CHECKPOINT, threads=4)

    def run(rows):
        out = []
        for s, a, e, _, _ in rows:
            sim = simulate(model, [s], [float("nan") if e < 0 else e], a, INSTRUMENT, batch_size=1)[0]
            out.append(None if sim is None else strongest(sim.mz, sim.intensity))
        return out

    def same(x, mz, it):
        if x is None or mz is None:
            return x is None and mz is None
        c = strongest(mz, it)
        return np.array_equal(x[0], c[0]) and np.array_equal(x[1], c[1])

    run(rows[:3])
    t0 = time.perf_counter()
    new = run(rows)
    t_new = time.perf_counter() - t0
    fast = CheckpointGLACIER.breakpoints_to_patterns
    CheckpointGLACIER.breakpoints_to_patterns = CheckpointGLACIER._breakpoints_to_patterns_reference
    t0 = time.perf_counter()
    ref = run(rows)
    t_ref = time.perf_counter() - t0
    CheckpointGLACIER.breakpoints_to_patterns = fast
    rec = {"cache": str(Path(args.cache).relative_to(ROOT)), "simulations": len(rows), "torch": torch.__version__,
           "new_code_equals_cache": int(sum(same(x, r[3], r[4]) for x, r in zip(new, rows))),
           "original_code_equals_cache": int(sum(same(x, r[3], r[4]) for x, r in zip(ref, rows))),
           "new_equals_original": int(sum((x is None and y is None) or (x is not None and y is not None and np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]))
                                          for x, y in zip(new, ref))),
           "ms_per_simulation_new": round(1000 * t_new / len(rows), 2), "ms_per_simulation_original": round(1000 * t_ref / len(rows), 2)}
    print(json.dumps(rec, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(rec, indent=1) + "\n")


if __name__ == "__main__":
    main()
