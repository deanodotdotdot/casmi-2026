"""How the quick screen moved the public-comparison molecules (pc-popgroup, 7 November 2026).

From the per-molecule reciprocal ranks of a quick-screen read (class2_A + class2_B, the 609 ordinary class-2 lists),
paired candidate minus base, on two sets from results/gap/public/per_molecule.csv: "theirs" (their_rank == 1 and
our_rank != 1: the notebook first, P not; 52) and "ours" (our_rank == 1 and their_rank != 1; 123). Bootstrap over
molecules, 2,000 resamples, seed 0. The same is computed for the random-column control for reference.

  python -I rankers/pc_popgroup/movement.py --read build/quickscreen/popgroup \
      --control /home/dean/mass-spec/build/quickscreen/null_random_r720 --out results/pc/popgroup/movement.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT / "results/gap/public/per_molecule.csv"


def per_molecule(read: Path) -> pd.DataFrame:
    r = json.loads((read / "evaluation/result.json").read_text())
    rows = [dict(m, group=g) for g in ("class2_A", "class2_B") for m in r["per_molecule"][g]]
    df = pd.DataFrame(rows)
    assert not df["molecule_id"].duplicated().any()
    return df.set_index("molecule_id")


def summarize(pm: pd.DataFrame, ids: list[str]) -> dict:
    ids = [i for i in ids if i in pm.index]
    d = pm.loc[ids]
    delta = (d["candidate_rr"] - d["baseline_rr"]).to_numpy(np.float64)
    rng = np.random.default_rng(0)
    boot = [delta[rng.integers(len(delta), size=len(delta))].mean() for _ in range(2000)]
    return {
        "n": len(ids),
        "base_mrr": round(float(d["baseline_rr"].mean()), 4),
        "candidate_mrr": round(float(d["candidate_rr"].mean()), 4),
        "delta": round(float(delta.mean()), 4),
        "ci95": [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)],
        "better": int((delta > 0).sum()), "worse": int((delta < 0).sum()),
        "base_top1": int((d["baseline_rank"] == 1).sum()), "candidate_top1": int((d["candidate_rank"] == 1).sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--read", required=True)
    ap.add_argument("--control", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pub = pd.read_csv(PUBLIC, dtype={"molecule_id": str})
    sets = {
        "theirs_first_ours_not": pub.loc[(pub.their_rank == 1) & (pub.our_rank != 1), "molecule_id"].tolist(),
        "ours_first_theirs_not": pub.loc[(pub.our_rank == 1) & (pub.their_rank != 1), "molecule_id"].tolist(),
    }
    out = {"source": str(PUBLIC.relative_to(ROOT)), "what": __doc__.split("\n")[0]}
    for name, path in (("candidate", Path(a.read)), ("control", Path(a.control))):
        pm = per_molecule(path)
        out[name] = {"read": str(path), "n_molecules": len(pm), **{k: summarize(pm, v) for k, v in sets.items()}}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
