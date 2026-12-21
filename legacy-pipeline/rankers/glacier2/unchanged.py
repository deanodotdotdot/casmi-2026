"""The submitted variant's lists unchanged by this branch (results/rankers/glacier2/README.md, "The existing methods"):
merge_rerank_combined3_regroup_top300 (S1) served by this branch's code on a seeded sample of dev molecules, with GLACIER's
default cache as glacier2 left it (its new parts loaded into glacier's store), against the lists of main's pre-push
end-to-end run (build/benchmark/submissions/merge_rerank_combined3_regroup_top300@poolAB_t1_<condition>.csv).
rankers/scope.py's check_unchanged, with its caches pointed here: GLACIER's default cache (not the scope's copy), the
fragment cache build/rankers/glacier2/fragments (the shared parts hard-linked in first; new parts stay here) and
fingerprints under build/rankers/glacier2/fingerprints (none expected: the shared tier-B cache covers the tables).

  .venv/bin/python -I rankers/glacier2/unchanged.py --n 8 --out build/rankers/glacier2/unchanged_s1_sample.json

`--from-e2e SUFFIX` compares instead the whole of tier 1 under every condition: S1's lists of this branch's end-to-end run
(benchmark/baselines.py with --label-suffix SUFFIX, run beside the glacier2 variant for the skew check) against the
pre-push run's (@poolAB), molecule by molecule.

  .venv/bin/python -I rankers/glacier2/unchanged.py --from-e2e @poolAB_g2 --out results/rankers/glacier2/unchanged_s1.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

OWN = ROOT / "build" / "rankers" / "glacier2"


def seed_fragments() -> dict:
    """build/rankers/glacier2/fragments seeded with the shared fragment cache's parts (hard links, never over a name)."""
    from rankers import scope as SC
    dst = OWN / "fragments"
    src = SC.SHARED_FRAGMENTS
    dst.mkdir(parents=True, exist_ok=True)
    linked = 0
    for p in sorted(src.glob("part-*.parquet")):
        q = dst / p.name
        if q.exists():
            if os.stat(q).st_ino != os.stat(p).st_ino:
                raise SystemExit(f"{q} exists and is not the shared {p}: not re-seeded")
            continue
        os.link(p, q)
        linked += 1
    return {"from": str(src.relative_to(ROOT)), "linked": linked, "parts": len(list(dst.glob("part-*.parquet")))}


def from_e2e(method: str, suffix: str) -> dict:
    from benchmark.scorer import read_submission
    from rankers.common import CONDITIONS, git_commit
    sub = ROOT / "build" / "benchmark" / "submissions"
    doc = {"method": method, "suffix": suffix, "reference_suffix": "@poolAB", "git_commit": git_commit(), "conditions": {}}
    ok = True
    for c in (*CONDITIONS, "class3"):
        new, ref = sub / f"{method}{suffix}_t1_{c}.csv", sub / f"{method}@poolAB_t1_{c}.csv"
        if not new.exists() or not ref.exists():
            doc["conditions"][c] = "missing"
            ok = False
            continue
        a, b = read_submission(new), read_submission(ref)
        la = {str(m): str(g) for m, g in zip(a["molecule_id"], a["smiles"])}
        lb = {str(m): str(g) for m, g in zip(b["molecule_id"], b["smiles"])}
        diff = sorted(m for m in set(la) | set(lb) if la.get(m) != lb.get(m))
        doc["conditions"][c] = {"molecules": len(set(la) | set(lb)), "identical_lists": len(set(la) | set(lb)) - len(diff), "differing": diff[:10],
                                "reference": str(ref.relative_to(ROOT)), "this_run": str(new.relative_to(ROOT))}
        ok &= not diff
    doc["pass"] = bool(ok)
    return doc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--method", default="merge_rerank_combined3_regroup_top300")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--conditions", nargs="+", default=["class2"])
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--from-e2e", default=None, metavar="SUFFIX", help="compare the end-to-end run of this label suffix with the pre-push one")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.from_e2e:
        doc = from_e2e(a.method, a.from_e2e)
        Path(a.out).write_text(json.dumps(doc, indent=1) + "\n")
        print(json.dumps({c: (v if isinstance(v, str) else (v["molecules"], v["identical_lists"])) for c, v in doc["conditions"].items()} | {"pass": doc["pass"]}, indent=1))
        return
    from predict.scorers.glacier._scorer import SIM_CACHE, SIM_CACHE_ENV
    from rankers import scope as SC
    if os.environ.get(SIM_CACHE_ENV):
        raise SystemExit(f"{SIM_CACHE_ENV} is set: this check reads GLACIER's default cache")
    seeded = seed_fragments()
    SC.SIM_CACHE, SC.FRAGMENTS, SC.FINGERPRINTS = SIM_CACHE, OWN / "fragments", OWN / "fingerprints"
    doc = SC.check_unchanged(a.method, a.n, tuple(a.conditions), processes=a.processes)
    doc["caches"] = {"glacier_sim_cache": str(SIM_CACHE.relative_to(ROOT)), "glacier_parts": len(list(SIM_CACHE.glob("part-*.parquet"))),
                     "fragments": seeded}
    Path(a.out).write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({k: doc[k] for k in ("pass", "conditions", "seconds")}, indent=1))


if __name__ == "__main__":
    main()
