"""The held-out final slice of tier 1 (docs/evaluation/rankers_review.md): a seeded 30 % of the would-be A and B molecules,
stratified by (would-be tier, slice), written once to benchmark/frozen/final_slice_t1.txt and committed.

  .venv/bin/python -I rankers/final_slice.py            # writes the file (refuses to change a committed one)
  .venv/bin/python -I rankers/final_slice.py --check    # recomputes it and compares byte for byte

Every tier-1 reading of the rankers harness is over the rest of tier 1 (the dev set) by default; the final slice is
read only for a candidate final, once per candidate, and each read is logged (rankers/realistic.py, log_final_read).
The would-be-3 molecules all stay in the dev set: their class-2 reading is not test-like and they matter for class 1
only. The selection: tier 1's molecules with would-be tier A or B (benchmark.merge_build_report.would_be_tiers),
grouped by (would-be tier, slice) in sorted order; within each group the ids sorted and round(0.3 * n) of them drawn
without replacement by one numpy default_rng(0) shared across the groups in that order. The result (seed 0): 488
molecules, would-be A gnps 303, np 74, tb 7, would-be B gnps 104.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.common import BENCH_BUILD, ROOT  # noqa: E402

SEED, SHARE = 0, 0.30
OUT = ROOT / "benchmark" / "frozen" / "final_slice_t1.txt"
HEADER = ("# The held-out final slice of tier 1 (rankers/final_slice.py, seed 0): a seeded 30% of the would-be A and B molecules,",
          "# stratified by (would-be tier, slice). Read only for final decisions, each read logged; never used to choose anything else.")


def tier1_frame() -> pd.DataFrame:
    """Tier 1's molecules (index molecule_id) with their slice and would-be tier."""
    from benchmark.merge_build_report import would_be_tiers
    a = pd.read_parquet(BENCH_BUILD / "tier1_answers.parquet", columns=["molecule_id", "slice"])
    a["molecule_id"] = a["molecule_id"].astype(str)
    a["would_be"] = a["molecule_id"].map(would_be_tiers()).fillna("?")
    return a.set_index("molecule_id")


def select(frame: pd.DataFrame, seed: int = SEED, share: float = SHARE) -> tuple[list[str], dict]:
    """(the chosen ids sorted, {(would-be, slice): (chosen, of)}) from a frame indexed by molecule id with columns
    would_be and slice: per (would-be, slice) group of the would-be A and B molecules, in sorted order, round(share * n)
    of the group's sorted ids drawn without replacement by one generator."""
    a = frame[frame["would_be"].isin(["A", "B"])].sort_index()
    rng = np.random.default_rng(seed)
    chosen, counts = [], {}
    for (wb, sl), g in a.groupby(["would_be", "slice"], sort=True):
        ids = np.array(sorted(g.index))
        n = int(round(share * len(ids)))
        chosen += sorted(rng.choice(ids, size=n, replace=False).tolist())
        counts[(str(wb), str(sl))] = (n, len(ids))
    return sorted(chosen), counts


def text(chosen: list[str]) -> str:
    return "\n".join(list(HEADER) + [f"# {len(chosen)} molecules"] + chosen) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="recompute and compare with the committed file; write nothing")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    chosen, counts = select(tier1_frame())
    for (wb, sl), (n, of) in counts.items():
        print(f"would-be {wb}, slice {sl}: {n} of {of}")
    new, out = text(chosen), Path(a.out)
    if a.check or out.exists():
        same = out.exists() and out.read_text() == new
        print(f"{len(chosen)} ids; {out} {'matches' if same else 'DIFFERS'}")
        if not same:
            raise SystemExit(1 if a.check else f"{out} exists and differs: the final slice is frozen; delete it only on a recorded decision")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(new)
    print(f"{len(chosen)} ids -> {out}")


if __name__ == "__main__":
    main()
