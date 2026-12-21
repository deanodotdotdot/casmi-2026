"""frag3's cost per candidate and its Kaggle projection (results/rankers/frag3/README.md, "Cost"), the way
results/rankers/scope/README.md measured frag2's (rankers.scope.time_scorers): the scorer on 40 seeded dev would-be-A
and -B molecules (seed 0, the scope's sample) with their first 100 and their first 500 keys of S4's whole class-2 list
(build/rankers/scope/measure/rerank_t1_topall.parquet), a fresh scorer each time, --processes workers (4: Kaggle's
CPUs); the cost per candidate is the difference over the extra candidates. frag2 is timed beside it on the same inputs.
The projection: seconds per candidate x 6 (Kaggle against the laptop) x 400 molecules x 300 keys, against the budget of
30 minutes pre-registered for frag3.

  .venv/bin/python -I rankers/frag3/cost.py --processes 4 --out results/rankers/frag3/cost.json [--setting name=value ...]

(The worker count is an argument: this venv's Python 3.12 ignores PYTHON_CPU_COUNT, which only Python 3.13 reads.)
"""
from __future__ import annotations

import os
import argparse
import importlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.common import answers, dump, git_commit, log, raw_rows  # noqa: E402

KAGGLE_FACTOR, MOLECULES, TOP, BUDGET_S = 6.0, 400, 300, 1800.0


def sample_inputs(n: int = 40, seed: int = 0):
    import rankers.realistic as RL
    from rankers.scope import MEASURE, pool_smiles
    a = answers(1)
    ids = np.array(sorted(a.index))
    dev = set(ids[RL.dev_mask(ids)])
    ab = sorted(m for m in dev if a.loc[m, "would_be"] in ("A", "B"))  # the scope's wa + wb, sorted as time_scorers samples
    sample = sorted(np.random.default_rng(seed).choice(sorted(ab), n, replace=False).tolist())
    df = pd.read_parquet(MEASURE / "rerank_t1_topall.parquet", columns=["molecule_id", "candidate_key", "position"])
    df["molecule_id"] = df["molecule_id"].astype(str)
    d = df[df["molecule_id"].isin(sample) & (df["position"] <= 500)].sort_values(["molecule_id", "position"])
    keys = {m: g["candidate_key"].tolist() for m, g in d.groupby("molecule_id")}
    return sample, keys, pool_smiles(d["candidate_key"])


def time_one(module: str, sample, keys, smiles, processes: int, settings: dict) -> dict:
    from predict.scorers import Context, MoleculeInput
    rows = raw_rows(1)
    out = {}
    for top in (100, 500):
        mod = importlib.import_module(module)
        mod = importlib.reload(mod)  # a fresh scorer: no structure cache
        for k, v in settings.items():
            setattr(mod, k, v)
        s = mod.SCORER
        ins = [MoleculeInput(m, rows[m], keys[m][:top], [smiles[k] for k in keys[m][:top]]) for m in sample]
        ctx = Context("benchmark", smiles_of=smiles.get, processes=processes, log=log)
        t = time.time()
        res = s.score(ins, ctx)
        secs = time.time() - t
        n_frag = None
        if module.endswith("frag3"):
            st = [s.structs[x] for x in dict.fromkeys(smiles[k] for m in sample for k in keys[m][:top])]
            n_frag = {"base": float(np.mean([len(x.base.frag) for x in st if x is not None])),
                      "added": float(np.mean([len(x.extra) for x in st if x is not None]))}
        out[str(top)] = {"candidates": int(sum(len(keys[m][:top]) for m in sample)), "seconds": round(secs, 2),
                         **{k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.timing.items()}, "mean_fragments": n_frag,
                         "nan_rows": int(sum(np.isnan(v).all(axis=1).sum() for v in res.values()))}
    extra = out["500"]["candidates"] - out["100"]["candidates"]
    per = (out["500"]["seconds"] - out["100"]["seconds"]) / extra
    return {"runs": out, "s_per_extra_candidate": per, "kaggle_projection_s": round(per * KAGGLE_FACTOR * MOLECULES * TOP, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--setting", nargs="*", default=[], help="frag3 module constants, NAME=python-literal")
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)), help="the scorers' worker budget (Kaggle's 4 CPUs)")
    a = ap.parse_args()
    import ast
    settings = {kv.split("=", 1)[0]: ast.literal_eval(kv.split("=", 1)[1]) for kv in a.setting}
    processes = a.processes
    sample, keys, smiles = sample_inputs()
    doc = {"git_commit": git_commit(), "processes": processes, "molecules": len(sample), "seed": 0, "settings": settings,
           "kaggle": {"factor": KAGGLE_FACTOR, "molecules": MOLECULES, "top": TOP, "budget_s": BUDGET_S}}
    doc["frag2"] = time_one("predict.scorers.frag2", sample, keys, smiles, processes, {})
    doc["frag3"] = time_one("predict.scorers.frag3", sample, keys, smiles, processes, settings)
    doc["frag3"]["within_budget"] = doc["frag3"]["kaggle_projection_s"] <= BUDGET_S
    doc["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    dump(doc, Path(a.out))
    print(json.dumps({k: doc[k] for k in ("frag2", "frag3")}, indent=1))


if __name__ == "__main__":
    main()
