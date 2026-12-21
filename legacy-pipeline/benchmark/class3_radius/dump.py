"""The heavy job of the radius condition: tier 1's dev molecules' analogues from the served analogue search
(predict.scorers.analogue.AnalogueScorer.find, as rankers/class3/dump.py calls it) under the standard class-3 mask, DEPTH
deep instead of the scorer's N_ANALOGUES (100). The search's list is sorted once and cut, so its first 100 are the
standard list; a condition's list is the first 100 of the deep list that the condition leaves visible
(core.filter_analogues). Written to build/radius/:

  analogues_deep.parquet   molecule_id, rank (1 = best), key, sim (entropy), cos, ent, dm
  dump.json                the record: depth, seconds, the prefix check (the deep list's first 100 against a second
                           search at 100), and, with --true-sample, the post-filter checked against the real search
                           under each sampled molecule's own radius mask (true_check.parquet)

The real-search check matters because the search scores only each spectrum's EXACT_K best prefilter rows: hiding rows
lets rows beyond that cut in, which post-filtering cannot see.

  .venv/bin/python -I benchmark/class3_radius/dump.py [--depth 1000] [--true-sample 60]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from benchmark.class3_radius import BUILD  # noqa: E402

DEPTH = 1000


def frame(found: dict) -> pd.DataFrame:
    recs = [(mid, r + 1, k, *v) for mid, an in found.items() for r, (k, v) in enumerate(an.items())]
    return pd.DataFrame(recs, columns=["molecule_id", "rank", "key", "sim", "cos", "ent", "dm"])


def deep_lists(path=None) -> dict:
    """{molecule_id: {key: (sim, cos, ent, dm)} best first} of analogues_deep.parquet."""
    d = pd.read_parquet(path or BUILD / "analogues_deep.parquet").sort_values(["molecule_id", "rank"], kind="stable")
    return {mid: {k: (s, c, e, m) for k, s, c, e, m in zip(g["key"], g["sim"], g["cos"], g["ent"], g["dm"])}
            for mid, g in d.groupby("molecule_id", sort=False)}


def hidden_library_keys(cond, answer_fp, answer_scaffold, lib) -> set:
    """The library keys `cond` hides beyond the standard set for one answer (structures.Library `lib`)."""
    from benchmark.class3_radius.core import fp64, hidden, same_scaffold, tanimoto_one
    if cond.exact:
        return set()
    sim = tanimoto_one(fp64(answer_fp[None, :])[0], lib.fp, lib.pop) if answer_fp is not None else np.full(len(lib.keys), np.nan)
    h = hidden(cond, sim, same_scaffold(answer_scaffold, lib.scaffold))
    return set(lib.keys[h])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--depth", type=int, default=DEPTH)
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--limit", type=int, default=0, help="the first N dev molecules only (a smoke run)")
    ap.add_argument("--prefix-sample", type=int, default=100, help="molecules searched again at the standard depth")
    ap.add_argument("--true-sample", type=int, default=0, help="molecules searched again under their own radius masks")
    ap.add_argument("--true-conditions", nargs="+", default=["r0.7", "r0.5", "scaffold"])
    args = ap.parse_args()
    import predict.scorers.analogue as AN
    from benchmark import COMBINED
    from benchmark.baselines import raw_query_rows
    from benchmark.class3_radius.core import BY_NAME, N_ANALOGUES, filter_analogues
    from benchmark.class3_radius.structures import Library as Structs, answers_t1
    from benchmark.conditions import library_mask
    from predict.scorers import Context, MoleculeInput
    from predict.search import Library
    from rankers.common import git_commit, log
    t0 = time.time()
    BUILD.mkdir(parents=True, exist_ok=True)
    ans = answers_t1()
    ids = list(ans["molecule_id"])[: args.limit or None]
    lib = Library(COMBINED)
    log(f"library {lib.n:,} rows ({time.time() - t0:.0f} s); {len(ids):,} dev molecules")
    rows_of = raw_query_rows(1)
    mols = [MoleculeInput(m, rows_of[m], [], []) for m in ids]
    visible = library_mask(lib.molecule_key, lib.observation_key, 1, "class3")
    rec = {"git_commit": git_commit(), "depth": args.depth, "processes": args.processes, "molecules": len(ids), "visible_rows": int(visible.sum())}
    ctx = Context("benchmark", library=lib, index=None, visible=visible, processes=args.processes, log=log, key=(1, "class3", "deep"))
    t1 = time.time()
    AN.N_ANALOGUES = args.depth
    found = AN.SCORER.find(mols, ctx)
    AN.N_ANALOGUES = N_ANALOGUES
    df = frame(found)
    out = BUILD / ("analogues_deep.parquet" if not args.limit else "analogues_deep_limit.parquet")
    df.to_parquet(out, index=False)
    n = df.groupby("molecule_id").size().reindex(ids).fillna(0)
    rec["search_s"] = round(time.time() - t1, 1)
    rec["analogues_per_molecule"] = {"median": float(n.median()), "min": int(n.min()), "max": int(n.max()), "at_depth": int((n >= args.depth).sum()),
                                     "without": int((n == 0).sum())}
    log(f"deep search: {rec['search_s']} s; {json.dumps(rec['analogues_per_molecule'])}")
    # the prefix check: the standard search's 100 are the deep list's first 100
    rng = np.random.default_rng(0)
    sample = sorted(rng.choice(ids, min(args.prefix_sample, len(ids)), replace=False))
    ctx100 = Context("benchmark", library=lib, index=None, visible=visible, processes=args.processes, log=log, key=(1, "class3"))
    std = AN.SCORER.find([m for m in mols if m.molecule_id in set(sample)], ctx100)
    same = [list(std[m].items()) == list(found[m].items())[:N_ANALOGUES] for m in sample]
    rec["prefix_check"] = {"molecules": len(sample), "identical": int(sum(same))}
    log(f"prefix check: {rec['prefix_check']}")
    # the real search under each sampled molecule's own mask
    if args.true_sample:
        structs = Structs()
        code = pd.Series(lib.molecule_key, dtype=object).map(structs.row).fillna(-1).astype(np.int64).to_numpy()
        a = ans.set_index("molecule_id")
        tsample = sorted(rng.choice(ids, min(args.true_sample, len(ids)), replace=False))
        recs = []
        for cname in args.true_conditions:
            cond = BY_NAME[cname]
            for m in tsample:
                hide = hidden_library_keys(cond, a.at[m, "fp"], a.at[m, "scaffold"], structs)
                hidx = np.array(sorted(structs.row[k] for k in hide if k in structs.row), np.int64)
                vis_m = visible & ~np.isin(code, hidx)
                c = Context("benchmark", library=lib, index=None, visible=vis_m, processes=args.processes, log=lambda *x: None, key=(1, "radius", cname, m))
                true = AN.SCORER.find([next(x for x in mols if x.molecule_id == m)], c)[m]
                post = filter_analogues(found[m], hide, N_ANALOGUES)
                tl, pl = list(true.items()), list(post.items())
                first_diff = next((i for i, (x, y) in enumerate(zip(tl, pl)) if x != y), min(len(tl), len(pl)))
                recs.append({"molecule_id": m, "condition": cname, "hidden_library_keys": len(hide), "true_n": len(tl), "post_n": len(pl),
                             "identical": tl == pl, "first_20_identical": tl[:20] == pl[:20], "first_difference": first_diff,
                             "keys_only_true": len(set(true) - set(post)), "keys_only_post": len(set(post) - set(true))})
            log(f"true check {cname}: {sum(r['identical'] for r in recs if r['condition'] == cname)} of {len(tsample)} identical")
        tc = pd.DataFrame(recs)
        tc.to_parquet(BUILD / "true_check.parquet", index=False)
        rec["true_check"] = {c: {"molecules": int((g := tc[tc["condition"] == c]).shape[0]), "identical": int(g["identical"].sum()),
                                 "first_20_identical": int(g["first_20_identical"].sum()), "median_first_difference": float(g["first_difference"].median())}
                             for c in args.true_conditions}
    rec["seconds"] = round(time.time() - t0, 1)
    (BUILD / ("dump.json" if not args.limit else "dump_limit.json")).write_text(json.dumps(rec, indent=1) + "\n")
    log(f"done: {json.dumps(rec)}")


if __name__ == "__main__":
    main()
