"""Post-hoc descriptives of stage 1 (not pre-registered, no gate; written after the read): is the null of stage1.json
just method noise? The answer-rival energy gaps |dE|, and the complete-pair AUC (answer more stable = 1, ties half)
over pairs whose gap is at least 2, 5, 10 or 20 kcal/mol, with the read's bootstrap (2,000 resamples over molecules,
seed 0). If noise of a few kcal/mol hid a real preference, it would show among the large gaps.

  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec .venv/bin/python -I rankers/stab/posthoc.py   # -> results/rankers/stab/posthoc.json
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.common import dump, git_commit  # noqa: E402
from rankers.stab.pilot import BUILD, RESULTS, boot, quantiles, r4  # noqa: E402

GAPS = (2.0, 5.0, 10.0, 20.0)


def main() -> None:
    st = pd.read_parquet(BUILD / "pilot_structures.parquet")
    en = pd.read_parquet(BUILD / "pilot_energies_opt.parquet").set_index("smiles")
    st["energy"] = st["smiles"].map(en["energy"]).astype(np.float64)
    gaps, per = [], {g: {} for g in (0.0, *GAPS)}
    for mid, g in st.groupby("molecule_id", sort=False):
        a = g.loc[g["is_answer"], "energy"].dropna()
        r = g.loc[~g["is_answer"], "energy"].dropna().to_numpy()
        if a.empty or len(r) == 0:
            continue
        d = a.min() - r  # < 0: the answer is the more stable
        gaps.append(np.abs(d))
        for t in per:
            keep = np.abs(d) >= t
            if keep.any():
                per[t][mid] = float(np.mean((d[keep] < 0) + 0.5 * (d[keep] == 0)))
    gaps = np.concatenate(gaps)
    doc = {"git_commit": git_commit(), "note": "post-hoc, not pre-registered, no gate; geometry opt",
           "pairs": int(len(gaps)), "abs_gap_kcal": quantiles(gaps),
           "share_of_pairs_below_kcal": {str(t): r4((gaps < t).mean()) for t in GAPS},
           "complete_pair_auc_by_min_gap_kcal": {str(t): boot(pd.Series(v, dtype=np.float64)) for t, v in per.items()}}
    dump(doc, RESULTS / "posthoc.json")
    print(doc)


if __name__ == "__main__":
    main()
