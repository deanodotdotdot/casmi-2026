"""fragbde's cost per candidate and its Kaggle projection, measured against frag2 in the same run.

40 tier-2 class-2 molecules drawn with seed 0 from build/merge/rerank_t2_top300.parquet (scope 300, the champion's),
their first 300 keys, scored by a fresh frag2 scorer and a fresh fragbde scorer through the serving interface
(Scorer.score, Context("serve"), the worker count of this process's CPUs), each timed alone. The Kaggle projection
scales frag2's calibrated Kaggle time at scope 300 (123 s for 400 molecules on 4 CPUs, results/rankers/scope/README.md,
"the other re-rank stages at their v14-to-laptop ratios") by the ratio of fragbde's seconds to frag2's here.

  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec /home/dean/mass-spec/.venv/bin/python -I rankers/fragbde/cost.py \
      --out results/rankers/fragbde/cost.json
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402

FRAG2_KAGGLE_S_TOP300 = 123.0  # results/rankers/scope/README.md: frag2 at scope 300, 400 molecules, Kaggle's 4 CPUs
BUDGET_S = 2500.0  # the brief: the whole scorer under 2,500 s on the placeholder's 400 molecules


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--molecules", type=int, default=40)
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    a = ap.parse_args()
    from predict.scorers import Context, MoleculeInput
    from predict.scorers.frag2 import Frag2Scorer
    from predict.scorers.fragbde import FragbdeScorer
    from rankers.common import candidate_table, dump, git_commit, log, raw_rows
    from rankers.scope import key_smiles
    df = candidate_table(2, columns=["condition", "molecule_id", "candidate_key", "position"], top=300)
    df = df[df["condition"] == "class2"].sort_values(["molecule_id", "position"], kind="stable")
    ids = sorted(df["molecule_id"].unique())
    pick = sorted(np.random.default_rng(0).choice(len(ids), size=a.molecules, replace=False).tolist())
    ids = [ids[i] for i in pick]
    df = df[df["molecule_id"].isin(set(ids))]
    smiles = key_smiles(2, top=300)
    rows = raw_rows(2)
    mols = [MoleculeInput(mid, rows.get(mid), list(g["candidate_key"]), [smiles[k] for k in g["candidate_key"]])
            for mid, g in df.groupby("molecule_id", sort=True)]
    n = sum(len(m.keys) for m in mols)
    doc = {"git_commit": git_commit(), "molecules": len(mols), "candidates": n, "processes": a.processes, "scorers": {}}
    for name, cls in (("frag2", Frag2Scorer), ("fragbde", FragbdeScorer)):
        s = cls()
        t = time.time()
        s.score(mols, Context("serve", processes=a.processes, log=log))
        secs = time.time() - t
        doc["scorers"][name] = {"seconds": round(secs, 2), "ms_per_candidate_per_process": round(1000 * secs * a.processes / n, 3),
                                "timing": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.timing.items()}}
        log(f"{name}: {secs:.1f} s, {1000 * secs * a.processes / n:.3f} ms per candidate per process")
    ratio = doc["scorers"]["fragbde"]["seconds"] / doc["scorers"]["frag2"]["seconds"]
    doc["projection"] = {"fragbde_over_frag2": round(ratio, 3), "frag2_kaggle_s_top300": FRAG2_KAGGLE_S_TOP300,
                         "fragbde_kaggle_s_top300": round(ratio * FRAG2_KAGGLE_S_TOP300, 1), "budget_s": BUDGET_S,
                         "within_budget": bool(ratio * FRAG2_KAGGLE_S_TOP300 < BUDGET_S)}
    dump(doc, Path(a.out))
    log(f"projection: {doc['projection']}")


if __name__ == "__main__":
    main()
