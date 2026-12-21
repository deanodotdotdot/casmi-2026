"""The class-3 channel's candidate tables under each condition (core.CONDITIONS), for tier 1's dev molecules: each
molecule's analogue list is the deep list (dump.py) post-filtered by the condition (core.filter_analogues: the first 100
visible), then the channel's own steps exactly as rankers/class3/table.py runs them (its worker functions _init and _work:
the first 20 analogues with a SMILES as relatives, the generator, the 34 features but the edit prior; the ranker's
structure encoder in this process, torch pinned to 4 threads as the table builder pins it). Conditions that leave a
molecule the same analogue list share one job. Written to build/radius/:

  cands.parquet        job, molecule_id, smiles, mass, ik14, combos, provenance, is_answer, the FEATURES columns
  jobs.parquet         molecule_id, condition, job, n_deep (the deep list's length), hidden_in_deep (the deep list's
                       analogues the condition hides), n_analogues (the filtered list's length), n_relatives (its
                       analogues with a SMILES among the first 20 the channel takes), truncated_20 and truncated_100
                       (the deep list is at its depth and fewer than 20 relatives / 100 analogues remain)
  tables.json          the record

  .venv/bin/python -I benchmark/class3_radius/tables.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from benchmark.class3_radius import BUILD, inp  # noqa: E402

TORCH_THREADS = 4  # rankers/class3/table.py's (a numeric setting, not a resource limit)


def filtered_lists(deep: dict, ans: pd.DataFrame, structs, conditions, depth: int, smiles_of) -> pd.DataFrame:
    """Per (molecule, condition) the filtered analogue list and its counts (jobs.parquet's columns, `analogues` holding
    the dict)."""
    from benchmark.class3_radius.core import N_ANALOGUES, RELATIVES, filter_analogues, fp64, hidden, same_scaffold, tanimoto_one
    rows = []
    a = ans.set_index("molecule_id")
    for mid in ans["molecule_id"]:
        an = deep.get(mid, {})
        keys = list(an)
        idx = np.array([structs.row.get(k, -1) for k in keys], np.int64)
        afp = a.at[mid, "fp"]
        sim = np.full(len(keys), np.nan)
        ok = idx >= 0
        if afp is not None and ok.any():
            sim[ok] = tanimoto_one(fp64(afp[None, :])[0], structs.fp[idx[ok]], structs.pop[idx[ok]])
        sc = np.array([structs.scaffold[i] if i >= 0 else None for i in idx], dtype=object)
        same = same_scaffold(a.at[mid, "scaffold"], sc)
        for cond in conditions:
            hide = set(np.asarray(keys, dtype=object)[hidden(cond, sim, same)]) if keys else set()
            f = filter_analogues(an, hide, N_ANALOGUES)
            n_rel = sum(1 for k in list(f)[:N_ANALOGUES] if smiles_of(k))
            n_rel = min(n_rel, RELATIVES)
            at_depth = len(an) >= depth
            rows.append({"molecule_id": mid, "condition": cond.name, "n_deep": len(an), "hidden_in_deep": len(hide), "n_analogues": len(f),
                         "n_relatives": n_rel, "truncated_20": bool(at_depth and n_rel < RELATIVES), "truncated_100": bool(at_depth and len(f) < N_ANALOGUES),
                         "analogues": f})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--conditions", nargs="+", default=None)
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", default=None, help="a file of molecule ids (a test's sample)")
    ap.add_argument("--deep", default=None, help="another deep analogue file (a test's)")
    ap.add_argument("--out", default=None, help="another output directory (a test's)")
    args = ap.parse_args()
    import torch
    from benchmark.baselines import raw_query_rows
    from benchmark.class3_radius.core import BY_NAME, CONDITIONS
    from benchmark.class3_radius.dump import deep_lists
    from benchmark.class3_radius.structures import Library as Structs, answers_t1
    from predict import CHECKPOINT
    from predict.class3.channel import FEATURES, StructureEmbedder, combo_label, ranker_columns
    from predict.class3.generate import inchikey14
    from predict.merge import load_params, molecule_query
    from predict.rerank import molecule_context
    from ranker.model import PairModel
    from ranker.score import load_queries as load_ranker_queries
    from rankers.class3.table import MAX_CANDIDATES, PAIRS, RELATIVES, _init, _work, relative_smiles
    from rankers.common import git_commit, log
    t0 = time.time()
    out_dir = Path(args.out) if args.out else BUILD
    out_dir.mkdir(parents=True, exist_ok=True)
    conditions = [BY_NAME[c] for c in args.conditions] if args.conditions else list(CONDITIONS)
    ans = answers_t1()
    if args.ids:
        keep = set(Path(args.ids).read_text().split())
        ans = ans[ans["molecule_id"].isin(keep)].reset_index(drop=True)
    ans = ans.iloc[: args.limit or None].reset_index(drop=True)
    deep = deep_lists(args.deep)
    depth = int(json.loads((BUILD / "dump.json").read_text())["depth"]) if not args.deep else max(len(v) for v in deep.values())
    structs = Structs()
    smiles = relative_smiles()
    fl = filtered_lists(deep, ans, structs, conditions, depth, smiles.get)
    sig = [(m, tuple(f)) for m, f in zip(fl["molecule_id"], fl["analogues"])]
    job_of: dict = {}
    fl["job"] = [job_of.setdefault(s, len(job_of)) for s in sig]
    log(f"{len(ans):,} molecules x {len(conditions)} conditions: {len(job_of):,} distinct jobs ({time.time() - t0:.0f} s)")
    # the molecules' contexts, as rankers/class3/table.py makes them
    params = load_params()
    model = PairModel.load(CHECKPOINT, "cpu")[0]
    torch.set_num_threads(TORCH_THREADS)
    all_ans = pd.read_parquet(inp("build/benchmark/tier1_answers.parquet"), columns=["molecule_id"])
    ids_all = list(all_ans["molecule_id"].astype(str))
    rq = load_ranker_queries(inp("build/benchmark/tier1_queries.parquet"))
    emb = np.load(inp("build/merge/query_embeddings_t1.npy"))
    starts = np.r_[0, np.cumsum([len(rq[m]) for m in ids_all])].astype(int)
    if starts[-1] != len(emb):
        raise SystemExit("the query embeddings do not match the queries")
    pos = {m: i for i, m in enumerate(ids_all)}
    rows_of = raw_query_rows(1)
    answer_of = dict(zip(ans["molecule_id"], ans["smiles"]))
    mids = [m for m in ans["molecule_id"] if m in rq]
    contexts = {m: molecule_context(molecule_query(m, rq[m], emb[starts[pos[m]]:starts[pos[m] + 1]], params, log), rq[m]) for m in mids}
    first = fl.drop_duplicates("job").set_index("job")
    jobs = [(int(j), (r.molecule_id, r.analogues, contexts[r.molecule_id].query.mass, rows_of.get(r.molecule_id, pd.DataFrame()),
                      contexts[r.molecule_id].n_spectra, answer_of.get(r.molecule_id))) for j, r in first.iterrows() if r.molecule_id in contexts]
    embedder = StructureEmbedder(model)
    parts, gen_s, feat_s, rank_s = [], 0.0, 0.0, 0.0
    with get_context("spawn").Pool(args.processes, initializer=_init, initargs=(RELATIVES, MAX_CANDIDATES, PAIRS)) as pool:
        for i, (mid, smi, masses, provs, X, lab, g_s, f_s) in enumerate(pool.imap(_work, [j[1] for j in jobs], chunksize=4)):
            job = jobs[i][0]
            t1 = time.time()
            e, ok = embedder.embed(smi) if smi else (np.zeros((0, 1)), np.zeros(0, bool))
            X = ranker_columns(X, e, ok, contexts[mid].query)
            rank_s += time.time() - t1
            gen_s += g_s
            feat_s += f_s
            if smi:
                df = pd.DataFrame(X, columns=list(FEATURES))
                df.insert(0, "job", job)
                df.insert(1, "molecule_id", mid)
                df.insert(2, "smiles", smi)
                df.insert(3, "mass", masses)
                df.insert(4, "combos", [json.dumps(sorted({combo_label(p[2]) for p in pv})) for pv in provs])
                df.insert(5, "provenance", [json.dumps(pv) for pv in provs])
                df.insert(6, "is_answer", lab)
                parts.append(df)
            if (i + 1) % 500 == 0:
                log(f"{i + 1:,} of {len(jobs):,} jobs; generation {gen_s:.0f} s, features {feat_s:.0f} s (worker seconds), ranker {rank_s:.0f} s")
    t = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["job", "molecule_id", "smiles"])
    t.insert(4, "ik14", [inchikey14(s) for s in t["smiles"]])
    t.to_parquet(out_dir / "cands.parquet", index=False)
    fl.drop(columns=["analogues"]).to_parquet(out_dir / "jobs.parquet", index=False)
    rec = {"git_commit": git_commit(), "molecules": len(ans), "conditions": [c.name for c in conditions], "jobs": len(job_of), "rows": len(t), "depth": depth,
           "settings": {"relatives": RELATIVES, "max_candidates": MAX_CANDIDATES, "pairs": PAIRS, "processes": args.processes, "torch_threads": TORCH_THREADS},
           "seconds": {"generation_worker": round(gen_s, 1), "features_worker": round(feat_s, 1), "ranker": round(rank_s, 1), "wall": round(time.time() - t0, 1)}}
    (out_dir / "tables.json").write_text(json.dumps(rec, indent=1) + "\n")
    log(f"wrote {out_dir / 'cands.parquet'}: {json.dumps(rec)}")


if __name__ == "__main__":
    main()
