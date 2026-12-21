"""The class-3 candidate tables (results/rankers/class3/README.md, "The tables"): every benchmark molecule's generated
candidates with the channel's features, through predict/class3/channel.py's own functions, from the analogues the heavy
job wrote (rankers/class3/dump.py). A light job: RDKit in worker processes, the ranker's structure encoder in the main one.

  build/rankers/class3/cands_t{tier}_{mask}.parquet   molecule_id, smiles, mass, ik14, combos (JSON: the provenances'
      edit-combination labels), provenance (JSON), is_answer, every column of predict.class3.channel.FEATURES (edit_prior
      left NaN: rankers/class3/fit.py sets it from the training folds' table)
  build/rankers/class3/pool_keys_t{tier}.json          the pool keys (tiers A and B) within 1 ppm of every candidate's mass

`mask` is the library mask of the analogue search: class3 (the class-2 and class-3 conditions hide the same rows) or
class1. The label: the candidate's InChIKey first block is the answer's metric key or its own first block
(rankers.class3.oracle.is_answer).

  .venv/bin/python -I rankers/class3/table.py --tier 2 --mask class3 --processes 6
  .venv/bin/python -I rankers/class3/table.py --casmi --processes 6      # build/rankers/class3/cands_casmi_served.parquet
"""
from __future__ import annotations

import os
import argparse
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BUILD = ROOT / "build" / "rankers" / "class3"
RELATIVES, MAX_CANDIDATES, PAIRS = 20, 300, True  # the table's generator settings (predict.class3.channel's defaults)

_W: dict = {}


def analogues_of(tier: int, mask: str, path=None) -> dict:
    """{molecule_id: {key: (sim, cos, ent, dm)} in rank order} from the heavy job's dump (or the file `path`)."""
    d = pd.read_parquet(path or BUILD / f"analogues_t{tier}_{mask}.parquet").sort_values(["molecule_id", "rank"], kind="stable")
    out: dict = {}
    for mid, g in d.groupby("molecule_id", sort=False):
        out[mid] = {k: (s, c, e, m) for k, s, c, e, m in zip(g["key"], g["sim"], g["cos"], g["ent"], g["dm"])}
    return out


def relative_smiles() -> dict:
    """The relatives' SMILES as the served path reads them: the ranker's tier-A pool cache (build/ranker/pool_A.parquet,
    predict.ranker.RankerScorer.smiles_of; the kernel's copy of it). Before 4 November 2026 the tables read the pool's
    in_library rows, which lack the library molecules whose tier-A row carries no in_library flag (results/rankers/class3/
    README.md, "Deviations"): the tier-2 training tables were built that way."""
    from predict import RANKER_CACHE
    t = pd.read_parquet(Path(RANKER_CACHE) / "pool_A.parquet", columns=["molecule_key", "smiles"])
    return dict(zip(t["molecule_key"], t["smiles"]))


def _init(relatives: int, max_candidates: int, pairs: bool) -> None:
    from predict.class3.generate import Generator
    from predict.scorers.analogue import LOCAL_STRUCTURES, Structures
    _W.update(gen=Generator(), structures=Structures(LOCAL_STRUCTURES), smiles=relative_smiles(), relatives=relatives,
              max_candidates=max_candidates, pairs=pairs)


def _work(job: tuple) -> tuple:
    """One molecule: (molecule_id, candidates' SMILES, masses, provenances, base features, labels, seconds)."""
    from predict.class3.channel import base_features, make_candidates
    from rankers.class3.oracle import is_answer
    mid, analogues, mass, rows, n_spectra, answer = job
    t0 = time.time()
    cands = make_candidates(_W["gen"], analogues, _W["smiles"].get, mass, _W["relatives"], _W["pairs"], _W["max_candidates"])
    t1 = time.time()
    X = base_features(cands, analogues, _W["structures"], rows, n_spectra)
    lab = [is_answer(c.smiles, answer) for c in cands] if answer else [False] * len(cands)
    return mid, [c.smiles for c in cands], [c.mass for c in cands], [c.provenance for c in cands], X, lab, t1 - t0, time.time() - t1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tier", type=int, default=None)
    ap.add_argument("--mask", choices=["class3", "class1"], default=None)
    ap.add_argument("--casmi", action="store_true", help="the CASMI 2022 query set (the dump's analogues_casmi_served.parquet; served condition)")
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--limit", type=int, default=0, help="the first N molecules only (a smoke run)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--analogues", default=None, help="another analogue file than the dump's (a smoke test's stand-in)")
    args = ap.parse_args()
    from benchmark.baselines import raw_query_rows
    from predict import CHECKPOINT
    from predict.class3.channel import FEATURES, StructureEmbedder, combo_label, ranker_columns
    from predict.class3.generate import inchikey14, pool_keys_near
    from predict.merge import load_params, molecule_query
    from predict.rerank import molecule_context
    from ranker import BENCHMARK_BUILD
    from ranker.model import PairModel
    from ranker.score import load_queries as load_ranker_queries
    from rankers.common import git_commit, log
    t0 = time.time()
    if args.casmi == (args.tier is not None) or (args.tier is not None and args.mask is None):
        raise SystemExit("either --tier and --mask, or --casmi")
    tier = "casmi" if args.casmi else args.tier
    params = load_params()
    model = PairModel.load(CHECKPOINT, "cpu")[0]
    import torch
    torch.set_num_threads(4)
    if args.casmi:  # the served path's own views of the raw CASMI queries (benchmark/casmi2022.py run_merge), embedded fresh
        from benchmark.casmi2022 import ANSWERS, QUERIES
        from predict.run import load_views, scorer_rows
        from ranker.score import embed_queries
        answers = pd.read_parquet(ANSWERS, columns=["molecule_id", "smiles"])
        order, _, rq, _ = load_views(QUERIES, False)
        ids = [m for m in order if rq.get(m)]
        flat = [x for m in ids for x in rq[m]]
        emb = embed_queries(model, flat, "cpu")
        rows_of = scorer_rows(QUERIES, False)
        an = analogues_of(0, "", BUILD / "analogues_casmi_served.parquet")
        args.mask = "served"
    else:
        answers = pd.read_parquet(ROOT / "build" / "benchmark" / f"tier{tier}_answers.parquet", columns=["molecule_id", "smiles"])
        ids = list(answers["molecule_id"].astype(str))
        rq = load_ranker_queries(BENCHMARK_BUILD / f"tier{tier}_queries.parquet")
        emb = np.load(ROOT / "build" / "merge" / f"query_embeddings_t{tier}.npy")  # benchmark/baselines.py's cache (the answers' order)
        rows_of = raw_query_rows(tier)
        an = analogues_of(tier, args.mask, args.analogues)
    answer_of = dict(zip(answers["molecule_id"].astype(str), answers["smiles"]))
    starts = np.r_[0, np.cumsum([len(rq[m]) for m in ids])].astype(int)
    if starts[-1] != len(emb):
        raise SystemExit("the query embeddings do not match the queries")
    pos = {m: i for i, m in enumerate(ids)}
    mids = [m for m in ids if m in rq and (not args.analogues or m in an)][: args.limit or None]
    contexts = {m: molecule_context(molecule_query(m, rq[m], emb[starts[pos[m]]:starts[pos[m] + 1]], params, log), rq[m]) for m in mids}
    jobs = [(m, an.get(m, {}), contexts[m].query.mass, rows_of.get(m, pd.DataFrame()), contexts[m].n_spectra, answer_of.get(m)) for m in mids]
    log(f"{'casmi' if args.casmi else f'tier {tier}'} mask {args.mask}: {len(jobs):,} molecules, {sum(bool(j[1]) for j in jobs):,} with analogues; "
        f"{args.processes} processes")
    embedder = StructureEmbedder(model)
    parts, gen_s, feat_s, rank_s = [], 0.0, 0.0, 0.0
    with get_context("spawn").Pool(args.processes, initializer=_init, initargs=(RELATIVES, MAX_CANDIDATES, PAIRS)) as pool:
        for i, (mid, smiles, masses, provs, X, lab, g_s, f_s) in enumerate(pool.imap(_work, jobs, chunksize=4)):
            t1 = time.time()
            e, ok = embedder.embed(smiles) if smiles else (np.zeros((0, 1)), np.zeros(0, bool))
            X = ranker_columns(X, e, ok, contexts[mid].query)
            rank_s += time.time() - t1
            gen_s += g_s
            feat_s += f_s
            if smiles:
                df = pd.DataFrame(X, columns=list(FEATURES))
                df.insert(0, "molecule_id", mid)
                df.insert(1, "smiles", smiles)
                df.insert(2, "mass", masses)
                df.insert(3, "combos", [json.dumps(sorted({combo_label(p[2]) for p in pv})) for pv in provs])
                df.insert(4, "provenance", [json.dumps(pv) for pv in provs])
                df.insert(5, "is_answer", lab)
                parts.append(df)
            if (i + 1) % 250 == 0:
                log(f"{i + 1:,} molecules; generation {gen_s:.0f} s, features {feat_s:.0f} s (worker seconds), ranker {rank_s:.0f} s")
    t = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["molecule_id", "smiles"])
    t2 = time.time()
    t.insert(3, "ik14", [inchikey14(s) for s in t["smiles"]])
    ik_s = time.time() - t2
    stem = "cands_casmi_served" if args.casmi else f"cands_t{tier}_{args.mask}"
    out = Path(args.out) if args.out else BUILD / f"{stem}{'_limit' if args.limit else ''}.parquet"
    t.to_parquet(out, index=False)
    pk_path = BUILD / ("pool_keys_casmi.json" if args.casmi else f"pool_keys_t{tier}.json")
    have = json.loads(pk_path.read_text()) if pk_path.exists() and not args.limit else {"masses": [], "keys": []}
    new_masses = sorted(set(np.round(t["mass"].to_numpy(), 6)) - set(have["masses"])) if len(t) else []
    if new_masses and not args.limit:
        keys = pool_keys_near(ROOT / "build" / "pool" / "pool.parquet", new_masses, log=log)
        have = {"masses": sorted(set(have["masses"]) | set(new_masses)), "keys": sorted(set(have["keys"]) | set(keys))}
        pk_path.write_text(json.dumps(have) + "\n")
    rec = {"tier": tier, "mask": args.mask, "git_commit": git_commit(), "molecules": len(jobs), "rows": len(t),
           "molecules_with_candidates": int(t["molecule_id"].nunique()) if len(t) else 0,
           "molecules_with_answer": int(t.loc[t["is_answer"], "molecule_id"].nunique()) if len(t) else 0,
           "candidates_per_molecule": t.groupby("molecule_id").size().describe().round(1).to_dict() if len(t) else {},
           "settings": {"relatives": RELATIVES, "max_candidates": MAX_CANDIDATES, "pairs": PAIRS, "processes": args.processes},
           "seconds": {"generation_worker": round(gen_s, 1), "features_worker": round(feat_s, 1), "ranker": round(rank_s, 1), "inchikeys": round(ik_s, 1),
                       "wall": round(time.time() - t0, 1)}}
    out.with_suffix(".json").write_text(json.dumps(rec, indent=1) + "\n")
    log(f"wrote {out}: {json.dumps(rec)}")


if __name__ == "__main__":
    main()
