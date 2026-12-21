"""The existing methods unchanged (results/rankers/frag3/README.md, "Unchanged"): a variant's served lists on a seeded
sample of dev molecules, computed by this branch's serving code, against the lists of main's end-to-end run
(build/benchmark/submissions/<method>@poolAB_t1_<condition>.csv), through rankers.scope.check_unchanged with frag3's own
caches, so that nothing is written outside build/rankers/frag3/: the fragment masses and GLACIER's simulations are
seeded by hard links (rankers.scope.link_parts) from build/rankers/scope/fragments/ and the default
build/rankers/glacier/sim_cache/, and missing tier-B fingerprints would go to build/rankers/frag3/fingerprints/.

  .venv/bin/python -I rankers/frag3/unchanged.py seed
  .venv/bin/python -I rankers/frag3/unchanged.py check --method merge_rerank_combined3_regroup_top300 --n 30 --out results/rankers/frag3/unchanged_s1.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

from rankers.common import BUILD, dump, log  # noqa: E402

FRAG3 = BUILD / "frag3"
FRAGMENTS = FRAG3 / "fragments"
SIM_CACHE = FRAG3 / "sim_cache"
FINGERPRINTS = FRAG3 / "fingerprints"


def seed() -> dict:
    from rankers import scope as SC
    return {"fragments": SC.link_parts(SC.FRAGMENTS, FRAGMENTS), "glacier_sim_cache": SC.link_parts(SC.SHARED_SIM_CACHE, SIM_CACHE)}


def own_caches() -> None:
    """rankers.scope's cache locations pointed at frag3's (the serving code reads them at call time)."""
    from predict.scorers.glacier._scorer import SIM_CACHE_ENV
    from rankers import scope as SC
    if not FRAGMENTS.is_dir() or not SIM_CACHE.is_dir():
        raise SystemExit("run rankers/frag3/unchanged.py seed first")
    SC.FRAGMENTS, SC.FINGERPRINTS, SC.SIM_CACHE = FRAGMENTS, FINGERPRINTS, SIM_CACHE
    os.environ[SIM_CACHE_ENV] = str(SIM_CACHE)


def check(method: str, n: int = 30, conditions=("class2", "class1"), processes: int = 6, log=log) -> dict:
    from rankers import scope as SC
    own_caches()
    doc = SC.check_unchanged(method, n=n, conditions=conditions, processes=processes, log=log)
    doc["caches"] = {"fragments": str(FRAGMENTS), "glacier_sim_cache": str(SIM_CACHE)}
    return doc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("seed", "check"))
    ap.add_argument("--method", default="merge_rerank_combined3_regroup_top300")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--conditions", nargs="+", default=["class2", "class1"])
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    doc = seed() if a.what == "seed" else check(a.method, a.n, tuple(a.conditions), a.processes)
    if a.out:
        dump(doc, Path(a.out))
    print(json.dumps(doc, indent=1, default=str)[:4000])


if __name__ == "__main__":
    main()
