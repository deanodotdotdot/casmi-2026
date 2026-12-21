"""S1's served lists unchanged by this branch (results/rankers/iceberg/unchanged_s1.json): merge_rerank_combined3_regroup_top300's
lists on a seeded sample of dev molecules, computed by this branch's serving code (rankers.scope.check_unchanged: the
prediction path's pieces as benchmark/baselines.py calls them, the shared caches read only), against the lists of main's
end-to-end run (build/benchmark/submissions/merge_rerank_combined3_regroup_top300@poolAB_t1_<condition>.csv, the pre-push
skew check). tests/test_iceberg.py runs the same check on 8 molecules when ICEBERG_REAL_DATA=1.

  PYTHON_CPU_COUNT=6 .venv/bin/python -I rankers/iceberg/check_unchanged.py --n 30 --processes 6
"""
from __future__ import annotations

import os
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

from rankers.common import BUILD, RESULTS, dump  # noqa: E402

S1 = "merge_rerank_combined3_regroup_top300"


def check(n: int = 30, conditions=("class2", "class1"), processes: int = 6, log=print) -> dict:
    """rankers.scope.check_unchanged on S1 with this branch's own caches (rankers/iceberg/seed.py): the fragment parts,
    GLACIER's simulations and any fingerprint it would compute go under build/rankers/iceberg/, never the scope's."""
    import os
    from rankers import scope as SC
    from predict.scorers.glacier._scorer import SIM_CACHE_ENV
    mine = BUILD / "iceberg"
    if not (mine / "fragments").is_dir() or not (mine / "glacier_sim_cache").is_dir():
        raise SystemExit("run rankers/iceberg/seed.py first")
    os.environ[SIM_CACHE_ENV] = str(mine / "glacier_sim_cache")
    SC.FRAGMENTS, SC.FINGERPRINTS, SC.SIM_CACHE = mine / "fragments", mine / "fingerprints", mine / "glacier_sim_cache"
    return SC.check_unchanged(S1, n, tuple(conditions), processes=processes, log=log)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--conditions", nargs="+", default=["class2", "class1"])
    a = ap.parse_args()
    doc = check(a.n, a.conditions, a.processes)
    dump(doc, RESULTS / "iceberg" / "unchanged_s1.json")
    print(json.dumps({k: v for k, v in doc.items() if k != "sample"}, indent=1))
    sys.exit(0 if doc["pass"] else 1)


if __name__ == "__main__":
    main()
