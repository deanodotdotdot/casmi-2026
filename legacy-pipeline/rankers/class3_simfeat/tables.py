"""The channel's candidate tables of the experiment's sets, built exactly as rankers/class3/table.py builds them (its
worker functions _init and _work: the first 20 analogues with a SMILES as relatives, the generator, the 34 features but
the edit prior; the ranker's structure encoder in this process at 4 torch threads), from this package's analogue dump:

  build/simfeat/cands_t2_class3.parquet   tier 2's GLACIER-clean molecules under tier 2's class-3 mask (training)
  build/simfeat/cands_t1_class1.parquet   tier 1's GLACIER-clean dev molecules under tier 1's class-1 mask (cost proxy)

with rankers/class3/table.py's columns (molecule_id, smiles, mass, ik14, combos, provenance, is_answer, FEATURES) and a
.json record each. Tier 1's exact and r0.7 tables come from benchmark/class3_radius/tables.py (--ids, --conditions exact
r0.7, --out build/simfeat/t1radius).

The query embeddings: tier 1's from build/merge/query_embeddings_t1.npy (as table.py reads them). Tier 2's cache is not
on this machine, so the clean molecules' spectra are embedded here by ranker.score.embed_queries (the function the cache
was made with, predict.ranker.RankerScorer.embed) and kept in build/simfeat/query_embeddings_t2_clean.npy; the check
embeds tier 1's first 64 spectra the same way and compares them with tier 1's cache (benchmark.baselines'
merge_query_embeddings accepts a cache within 1e-4).

  MASS_SPEC_INPUT_ROOT=... .venv/bin/python -I rankers/class3_simfeat/tables.py --which t2_class3 t1_class1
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

from rankers.class3_simfeat import BUILD, inp  # noqa: E402

TORCH_THREADS = 4  # rankers/class3/table.py's (numerics)


def build(tier: int, mask: str, processes: int, log) -> dict:
    import torch
    from benchmark.baselines import raw_query_rows
    from predict import CHECKPOINT
    from predict.class3.channel import FEATURES, StructureEmbedder, combo_label, ranker_columns
    from predict.class3.generate import inchikey14
    from predict.merge import load_params, molecule_query
    from predict.rerank import molecule_context
    from ranker.model import PairModel
    from ranker.score import embed_queries, load_queries as load_ranker_queries
    from rankers.class3.table import MAX_CANDIDATES, PAIRS, RELATIVES, _init, _work, analogues_of
    from rankers.class3_simfeat.sets import tier1_clean_dev, tier2_clean
    t0 = time.time()
    params = load_params()
    model = PairModel.load(CHECKPOINT, "cpu")[0]
    torch.set_num_threads(TORCH_THREADS)
    ids = tier2_clean() if tier == 2 else tier1_clean_dev()
    answers = pd.read_parquet(inp(f"build/benchmark/tier{tier}_answers.parquet"), columns=["molecule_id", "smiles"])
    answer_of = dict(zip(answers["molecule_id"].astype(str), answers["smiles"]))
    rq = load_ranker_queries(inp(f"build/benchmark/tier{tier}_queries.parquet"))
    rec: dict = {"tier": tier, "mask": mask}
    if tier == 1:
        all_ids = list(answers["molecule_id"].astype(str))
        emb_all = np.load(inp("build/merge/query_embeddings_t1.npy"))
        starts = np.r_[0, np.cumsum([len(rq[m]) for m in all_ids])].astype(int)
        if starts[-1] != len(emb_all):
            raise SystemExit("the query embeddings do not match the queries")
        pos = {m: i for i, m in enumerate(all_ids)}
        emb_of = {m: emb_all[starts[pos[m]]:starts[pos[m] + 1]] for m in ids if m in rq}
        rec["query_embeddings"] = "build/merge/query_embeddings_t1.npy"
    else:
        mids = [m for m in ids if m in rq]
        flat = [s for m in mids for s in rq[m]]
        t1 = time.time()
        emb = embed_queries(model, flat, "cpu")
        np.save(BUILD / "query_embeddings_t2_clean.npy", emb)
        st = np.r_[0, np.cumsum([len(rq[m]) for m in mids])].astype(int)
        emb_of = {m: emb[st[i]:st[i + 1]] for i, m in enumerate(mids)}
        # the check: tier 1's first 64 spectra embedded the same way against tier 1's cache
        all1 = list(pd.read_parquet(inp("build/benchmark/tier1_answers.parquet"), columns=["molecule_id"])["molecule_id"].astype(str))
        rq1 = load_ranker_queries(inp("build/benchmark/tier1_queries.parquet"))
        flat1 = [s for m in all1 for s in rq1[m]][:64]
        diff = float(np.abs(embed_queries(model, flat1, "cpu") - np.load(inp("build/merge/query_embeddings_t1.npy"))[:64]).max())
        rec["query_embeddings"] = {"embedded": "build/simfeat/query_embeddings_t2_clean.npy", "spectra": len(flat), "seconds": round(time.time() - t1, 1),
                                   "check_tier1_first64_max_abs_difference": diff}
        log(f"tier 2: embedded {len(flat):,} clean query spectra; tier-1 check {diff:.2e}")
    an = analogues_of(tier, mask, BUILD / f"analogues_t{tier}_{mask}.parquet")
    rows_of = raw_query_rows(tier)
    mids = [m for m in ids if m in rq]
    contexts = {m: molecule_context(molecule_query(m, rq[m], emb_of[m], params, log), rq[m]) for m in mids}
    jobs = [(m, an.get(m, {}), contexts[m].query.mass, rows_of.get(m, pd.DataFrame()), contexts[m].n_spectra, answer_of.get(m)) for m in mids]
    log(f"tier {tier} mask {mask}: {len(jobs):,} molecules, {sum(bool(j[1]) for j in jobs):,} with analogues; {processes} processes")
    embedder = StructureEmbedder(model)
    parts, gen_s, feat_s, rank_s = [], 0.0, 0.0, 0.0
    with get_context("spawn").Pool(processes, initializer=_init, initargs=(RELATIVES, MAX_CANDIDATES, PAIRS)) as pool:
        for mid, smiles, masses, provs, X, lab, g_s, f_s in pool.imap(_work, jobs, chunksize=4):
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
    t = pd.concat(parts, ignore_index=True)
    t.insert(3, "ik14", [inchikey14(s) for s in t["smiles"]])
    out = BUILD / f"cands_t{tier}_{mask}.parquet"
    t.to_parquet(out, index=False)
    rec.update({"molecules": len(jobs), "rows": len(t), "molecules_with_candidates": int(t["molecule_id"].nunique()),
                "molecules_with_answer": int(t.loc[t["is_answer"], "molecule_id"].nunique()),
                "settings": {"relatives": RELATIVES, "max_candidates": MAX_CANDIDATES, "pairs": PAIRS, "processes": processes, "torch_threads": TORCH_THREADS},
                "seconds": {"generation_worker": round(gen_s, 1), "features_worker": round(feat_s, 1), "ranker": round(rank_s, 1), "wall": round(time.time() - t0, 1)}})
    out.with_suffix(".json").write_text(json.dumps(rec, indent=1) + "\n")
    log(f"wrote {out}: {json.dumps(rec)}")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--which", nargs="+", default=["t2_class3", "t1_class1"], choices=["t2_class3", "t1_class1"])
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    args = ap.parse_args()
    from rankers.common import log
    for w in args.which:
        tier, mask = int(w[1]), w.split("_")[1]
        build(tier, mask, args.processes, log)


if __name__ == "__main__":
    main()
