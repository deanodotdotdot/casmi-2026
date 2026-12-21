"""ICEBERG's cost per simulation and the scope it buys (results/rankers/iceberg/README.md, Rule 1).

  PYTHON_CPU_COUNT=6 .venv/bin/python -I rankers/iceberg/timing.py --pairs 1200 --workers 4 --out results/rankers/iceberg/timing.json

The pairs: every (SMILES, adduct) the scorer simulates at G = 100 on tier 1's dev would-be-A and -B class-2 lists of the
`_top300` table (its own `pairs`), of which a seeded sample (seed 0) of --pairs distinct ones is simulated by a fresh
scorer with an empty cache (build/rankers/iceberg/timing/, not the scorer's cache) through its own `simulate` on
--workers processes (one torch thread each), the pool's start-up included: t = wall seconds / pairs. Also counted: the
pairs per molecule at G in {10, 20, 30, 40, 100} (the same rule as results/rankers/scope/measure.json's GLACIER counts),
the sample's heavy-atom counts, the load average when the run started, and a second, in-process reading on the first
--single pairs of the sample (one worker) for the record. Then Rule 1's projection T(G) = S(G) x t x 6 / 3600 and its
choice.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.common import BUILD, RESULTS, candidate_table, dump, git_commit, log, raw_rows  # noqa: E402

GS = (10, 20, 30, 40, 100)
S_PHASE1 = {100: 46176, 40: 18196}  # results/rankers/scope/measure.json, projection.glacier[G].simulations
BUDGET_H, RATIO = 2.5, 6.0


def dev_lists(top: int = 300):
    """MoleculeInputs of the dev would-be-A and -B molecules' class-2 lists of tier 1's `_top<top>` table."""
    import rankers.realistic as RL
    from predict.scorers import MoleculeInput
    from rankers import scope as SC
    t = candidate_table(1, False, ["condition", "molecule_id", "candidate_key", "position"], None, top)
    t = t[t["condition"] == "class2"].sort_values(["molecule_id", "position"], kind="stable")
    ids = np.array(sorted(t["molecule_id"].astype(str).unique()))
    g = RL.group_masks(ids)
    keep = set(ids[RL.dev_mask(ids) & (g["would-be A"] | g["would-be B"])])
    t = t[t["molecule_id"].astype(str).isin(keep)]
    smiles = SC.key_smiles(1, False, None, top)
    rows = raw_rows(1)
    return [MoleculeInput(str(m), rows.get(str(m), pd.DataFrame()), d["candidate_key"].astype(str).tolist(),
                          [smiles[k] for k in d["candidate_key"].astype(str)]) for m, d in t.groupby("molecule_id", sort=True)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pairs", type=int, default=1200)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--single", type=int, default=120)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import predict.scorers.iceberg._scorer as S
    from predict.scorers import Context
    from rdkit import Chem
    load = os.getloadavg()
    mols = dev_lists()
    counts = {}
    sc = S.IcebergScorer()
    pairs100 = None
    for g in GS:
        ctx = Context("benchmark", processes=a.workers, log=log, extra={S.TOP_POSITIONS_KEY: g})
        per = [len(set(sc.pairs([m], ctx))) for m in mols]
        counts[g] = {"molecules": len(mols), "pairs": int(sum(per)), "per_molecule": round(float(np.mean(per)), 2), "for_400": int(round(400 * np.mean(per)))}
        if g == 100:
            pairs100 = sorted(set(p for m in mols for p in sc.pairs([m], ctx)))
    log(f"{len(mols)} dev would-be A/B molecules; pairs per molecule {({g: c['per_molecule'] for g, c in counts.items()})}")
    rng = np.random.default_rng(0)
    sample = [pairs100[i] for i in sorted(rng.choice(len(pairs100), size=min(a.pairs, len(pairs100)), replace=False))]
    atoms = [Chem.MolFromSmiles(s).GetNumAtoms() for s, _, _ in sample]
    tmp = BUILD / "iceberg" / "timing"
    shutil.rmtree(tmp, ignore_errors=True)
    os.environ[S.SIM_CACHE_ENV] = str(tmp / "pool")
    os.environ[S.MAX_WORKERS_ENV] = str(a.workers)
    fresh = S.IcebergScorer()
    fresh.prepare(Context("benchmark", processes=a.workers, log=log))
    assert not fresh.sims, "the timing cache must start empty"
    t0 = time.time()
    fresh.simulate(sample, processes=a.workers, log=log)
    wall = time.time() - t0
    t = wall / len(sample)
    unsim = sum(fresh.sims[p] is None for p in sample)
    os.environ[S.SIM_CACHE_ENV] = str(tmp / "single")
    one = S.IcebergScorer()
    one.prepare(Context("benchmark", processes=1, log=log))
    sub = sample[:a.single]
    t1 = time.time()
    one.simulate(sub, processes=1, log=log)
    single = (time.time() - t1) / len(sub)
    same = all((one.sims[p] is None and fresh.sims[p] is None) or (one.sims[p] is not None and fresh.sims[p] is not None and
               np.array_equal(one.sims[p][0], fresh.sims[p][0]) and np.array_equal(one.sims[p][1], fresh.sims[p][1])) for p in sub)
    S_ = {g: S_PHASE1.get(g, counts[g]["for_400"]) for g in GS}
    T = {g: round(S_[g] * t * RATIO / 3600, 3) for g in GS}
    if T[100] <= BUDGET_H:
        choice = 100
    elif T[40] <= BUDGET_H:
        choice = 40
    else:
        ok = [g for g in (30, 20, 10) if T[g] <= BUDGET_H]
        choice = max(ok) if ok else None
    doc = {"git_commit": git_commit(), "rule": "results/rankers/iceberg/README.md, Rule 1", "load_average_at_start": [round(x, 2) for x in load],
           "pairs_per_molecule": counts, "sample": {"pairs": len(sample), "seed": 0, "heavy_atoms_median": float(np.median(atoms)),
                                                    "heavy_atoms_mean": round(float(np.mean(atoms)), 1), "unsimulated": int(unsim)},
           "workers": a.workers, "wall_s": round(wall, 1), "t_s_per_simulation": round(t, 5),
           "single_process": {"pairs": len(sub), "s_per_simulation": round(single, 5), "values_equal_to_the_pool": bool(same)},
           "S": S_, "S_source": {g: ("results/rankers/scope/measure.json" if g in S_PHASE1 else "pairs_per_molecule x 400") for g in GS},
           "T_hours": T, "budget_hours": BUDGET_H, "ratio": RATIO, "choice_G": choice, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    dump(doc, Path(a.out))
    log(f"t = {t * 1000:.1f} ms per simulation on {a.workers} workers ({single * 1000:.1f} ms in one process); T {T}; G = {choice}")
    print(json.dumps({k: doc[k] for k in ("t_s_per_simulation", "T_hours", "choice_G")}, indent=1))


if __name__ == "__main__":
    main()
