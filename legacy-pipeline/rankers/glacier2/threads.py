"""Does a GLACIER simulation depend on torch's thread count? (results/rankers/glacier2/README.md, "Deviations": why every
simulation of this branch ran on 4 threads, glacier's own setting.) The first `--n` simulations of one part of GLACIER's
default cache recomputed at batch 1 on each thread count and compared bit for bit with the cached values (made on 4).

  .venv/bin/python -I rankers/glacier2/threads.py --threads 4 3 6 --out results/rankers/glacier2/threads.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`


def one(threads: int, part: int, n: int) -> dict:
    import time
    import numpy as np
    import pyarrow.parquet as pq
    from predict.scorers import glacier as G
    from predict.scorers.glacier._scorer import LOCAL_CHECKPOINT, SIM_CACHE, strongest
    model = G.load(LOCAL_CHECKPOINT, threads=threads)
    f = sorted(SIM_CACHE.glob("part-*.parquet"))[part]
    t = pq.read_table(f).slice(0, n).to_pydict()
    same, t0 = 0, time.time()
    for s, a, e, mz, it in zip(t["smiles"], t["adduct"], t["energy"], t["mz"], t["intensity"]):
        sim = G.simulate(model, [s], [e], a, "QTOF", batch_size=1)[0]
        v = None if sim is None else strongest(sim.mz, sim.intensity)
        same += int((v is None and mz is None) or (v is not None and mz is not None and np.array_equal(v[0], mz) and np.array_equal(v[1], it)))
    return {"threads": threads, "part": f.name, "simulations": len(t["smiles"]), "identical": same, "ms_each": round(1000 * (time.time() - t0) / len(t["smiles"]), 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--threads", type=int, nargs="+", default=[4, 3, 6])
    ap.add_argument("--part", type=int, default=100)
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--one", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.one is not None:  # a fresh process per thread count (torch fixes its pool at the first parallel call)
        print(json.dumps(one(a.one, a.part, a.n)))
        return
    res = [json.loads(subprocess.run([sys.executable, "-I", __file__, "--one", str(t), "--part", str(a.part), "--n", str(a.n)], capture_output=True,
                                     text=True, check=True, cwd=ROOT).stdout.strip().splitlines()[-1]) for t in a.threads]
    from rankers.common import git_commit
    doc = {"git_commit": git_commit(), "results": res}
    Path(a.out).write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
