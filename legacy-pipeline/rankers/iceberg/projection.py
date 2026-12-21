"""The Kaggle time of the ICEBERG variant (results/rankers/iceberg/kernel_projection.json) from the laptop probe at 4 CPUs
(rankers/iceberg/kernel_probe.sh; build/rankers/iceberg/kernel_probe/): (1) 6 times the probe's total (the brief's ratio);
(2) calibrated on S1, which ran on Kaggle as kernel v15 (results/kaggle/v15/timing.json): S1's Kaggle stages as they were,
plus ICEBERG's laptop seconds (its scorer stage, which includes re-reading GLACIER's in-memory values) times 6; and the
placeholder's score of the probe's submission (benchmark.scorer on the recovered answers, as rankers/scope.py's
placeholder_scores reads them, with this branch's copy of the key cache).

  .venv/bin/python -I rankers/iceberg/projection.py --method merge_rerank_combined3_regroup_top300_iceberg
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

from rankers.common import BUILD, RESULTS, ROOT, dump, git_commit  # noqa: E402

PROBE = BUILD / "iceberg" / "kernel_probe"
RATIO, HOURS = 6.0, 3600.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--method", required=True)
    a = ap.parse_args()
    lap = json.loads((PROBE / f"{a.method}_timing.json").read_text())
    log = (PROBE / f"{a.method}.log").read_text()
    v15 = json.loads((ROOT / "results" / "kaggle" / "v15" / "timing.json").read_text())
    ice = [(int(n.replace(",", "")), float(s)) for n, s in re.findall(r"iceberg: ([0-9,]+) simulations in ([0-9.]+) s", log)]
    gla = [(int(n.replace(",", "")), float(s)) for n, s in re.findall(r"glacier: ([0-9,]+) simulations in ([0-9.]+) s", log)]
    rr = lap["stages_s"]["rerank"]
    ice_s = rr.get("extra_iceberg_s", 0.0)
    calibrated = v15["total_s"] + RATIO * ice_s
    import benchmark.scorer as BS
    import pandas as pd
    BS.KEY_CACHE = BUILD / "iceberg" / "benchmark_key_cache.parquet"  # this branch's copy (rankers/iceberg/seed.py)
    ans = pd.read_parquet(ROOT / "build" / "predict" / "placeholder_answers.parquet")
    sc, _ = BS.score(BS.read_submission(PROBE / f"{a.method}.csv"), ans, slices=())
    placeholder = {k: (round(float(sc[k]), 4) if isinstance(sc[k], float) else sc[k]) for k in ("n", "mrr", "hit@1", "hit@25")}
    doc = {"git_commit": git_commit(), "method": a.method, "laptop_total_s": lap["total_s"], "laptop_stages_s": lap["stages_s"],
           "laptop_iceberg": {"stage_s": ice_s, "simulations": sum(n for n, _ in ice), "simulate_s": round(sum(s for _, s in ice), 1)},
           "laptop_glacier": {"stage_s": rr.get("extra_glacier_s"), "simulations": sum(n for n, _ in gla), "simulate_s": round(sum(s for _, s in gla), 1)},
           "projection_6x_s": round(RATIO * lap["total_s"], 1), "projection_6x_h": round(RATIO * lap["total_s"] / HOURS, 2),
           "kaggle_v15_total_s": v15["total_s"], "projection_calibrated_s": round(calibrated, 1), "projection_calibrated_h": round(calibrated / HOURS, 2),
           "iceberg_kaggle_s_at_6x": round(RATIO * ice_s, 1), "placeholder": placeholder, "limit_h": 9}
    dump(doc, RESULTS / "iceberg" / "kernel_projection.json")
    print(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()
