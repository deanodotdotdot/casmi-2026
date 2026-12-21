"""Why does the rank-normal form give Arm B_xset about twice the native gain over B_full?

Two readings, both on S_sel only (0 locked paths), no rank metric:
1. The B_full reference itself under each scale: mean out-of-fold same-formula NLL per dataset (union of the linear
   and nested nonlinear references, prior offset as in the scorecard). A weaker rank-normal reference leaves more room.
2. The shape of the Arm B_xset features inside the same-formula sets (from this worktree's feature cache): share of
   rows that are zero, and the tail ratio of the set-centred values.

  .venv/bin/python -I pipeline/results/orth_s1b_anadiff/rank_normal_check.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.evaluation import orthogonal_scorecard as OS  # noqa: E402
from pipeline.orth_anadiff import features as F  # noqa: E402
from pipeline.orth_anadiff import retrieval as R  # noqa: E402

OUT = Path(__file__).resolve().parent / "rank_normal_check.json"


def main() -> None:
    U = OS.load_dev04_universe(population="sel", exclude_inspected=True)
    sc = OS.Scorecard(U, log=print)
    ds = np.asarray(U.mol_dataset)
    out: dict = {"reference_nll": {}, "features": {}}
    for scale in ("native", "rank_normal"):
        arm = sc.ref_arm("B_full", scale, "union")
        per = {d: float(np.nanmean(arm.nll[ds == d])) for d in sorted(set(ds))}
        per["np_eq"] = 0.5 * (per["enveda_natural_products"] + per["public_natural_products"])
        out["reference_nll"][scale] = per
        print(scale, per)
    out["reference_nll"]["rank_normal_minus_native"] = {
        d: out["reference_nll"]["rank_normal"][d] - out["reference_nll"]["native"][d] for d in out["reference_nll"]["native"]}

    cache = pd.read_parquet(R.CACHE_DIR / "features_own_v1.parquet")
    keys = list(OS.KEY_COLS)
    if not cache[keys].reset_index(drop=True).equals(U.rows[keys].reset_index(drop=True)):
        raise AssertionError("feature cache rows are not aligned with the Universe rows")
    for f in [F.XSET_PREFIX + c for c in F.ARM_B]:
        v = cache[f].to_numpy(np.float64)
        c = OS.within_set_fill_center(v, U.group_ptr, "set_mean")
        a = np.abs(c[np.abs(c) > 0])
        out["features"][f] = {
            "frac_zero_or_nan": float((~np.isfinite(v) | (v == 0)).mean()),
            "centred_abs_p50": float(np.median(a)) if len(a) else 0.0,
            "centred_abs_p99": float(np.quantile(a, 0.99)) if len(a) else 0.0,
            "tail_ratio_p99_over_p50": float(np.quantile(a, 0.99) / np.median(a)) if len(a) and np.median(a) > 0 else None,
        }
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
