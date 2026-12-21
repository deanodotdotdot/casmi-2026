"""S1's served lists unchanged on this branch (results/rankers/poolprior/README.md): the submitted variant ran in the
end-to-end run beside the registered candidate (benchmark/baselines.py ... --label-suffix @poolAB_pp); its lists are
compared molecule by molecule with the pre-push run's on main (build/benchmark/submissions/<S1>@poolAB_t1_<condition>.csv)
under every condition. The only change on the serving path is the tier passed to the scorers, which S1's ignore.

  .venv/bin/python -I rankers/poolprior/unchanged.py --out results/rankers/poolprior/unchanged_s1.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

from predict.submission import read_submission  # noqa: E402
from rankers.common import BENCH_BUILD, dump, git_commit  # noqa: E402

S1 = "merge_rerank_combined3_regroup_top300"
CONDITIONS = ("class1", "class1_k1", "class1_k3", "class1_k10", "class2", "class3")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--suffix", default="@poolAB_pp")
    ap.add_argument("--reference", default="@poolAB", help="the pre-push run's suffix (main, 3 November 2026)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    doc = {"method": S1, "suffix": a.suffix, "reference": a.reference, "conditions": {}, "git_commit": git_commit()}
    all_same = True
    for cond in CONDITIONS:
        new = BENCH_BUILD / "submissions" / f"{S1}{a.suffix}_t1_{cond}.csv"
        ref = BENCH_BUILD / "submissions" / f"{S1}{a.reference}_t1_{cond}.csv"
        if not new.exists() or not ref.exists():
            doc["conditions"][cond] = {"missing": [str(p) for p in (new, ref) if not p.exists()]}
            all_same = False
            continue
        n, r = (dict(zip(f["molecule_id"].astype(str), f["smiles"].astype(str))) for f in (read_submission(new), read_submission(ref)))
        ids = sorted(set(n) | set(r))
        differ = [m for m in ids if n.get(m) != r.get(m)]
        doc["conditions"][cond] = {"molecules": len(ids), "identical": len(ids) - len(differ), "differing": len(differ), "examples": differ[:5],
                                   "files": {"new": str(new.relative_to(BENCH_BUILD.parent.parent)), "reference": str(ref.relative_to(BENCH_BUILD.parent.parent))}}
        all_same &= not differ
    doc["all_identical"] = all_same
    dump(doc, Path(a.out))
    for cond, v in doc["conditions"].items():
        print(cond, v)
    print("all identical:", all_same)


if __name__ == "__main__":
    main()
