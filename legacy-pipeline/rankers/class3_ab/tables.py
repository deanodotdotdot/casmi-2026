"""Tier 2's training table for the combined channel, built through the serving implementation (predict/class3/):

  molecules     the 699 GLACIER-clean tier-2 molecules (build/rankers/glacier/clean_ids.txt in the input root;
                rankers.class3_simfeat.sets.tier2_clean) under tier 2's class-3 condition
  analogues     AnalogueScorer.find (predict.scorers.analogue: the served search) in tier 2's class-3 visible library
  ISDB          predict.class3.isdb.SEARCHER.lists with the hidden keys of rankers/class3_isdbref/hiding.hidden_keys(2):
                the harness's class-3 keys (hidden_candidate_keys) plus the answers' own InChIKey first blocks, so
                that no answer's own simulated spectrum (or a tautomer record of it) is a relative in training; then
                SEARCHER.relatives (the best K = 10 not among the measured analogues)
  candidates    predict.class3.channel.make_candidates and candidate_features (spawn workers), ranker_columns (the
                ranker's structure encoder in this process, torch at TORCH_THREADS), then predict.class3.glacier.columns_of
                on the glacier scorer with GLACIER_WORKERS = GLACIER_LAYOUT and a private simulation cache
                (build/rankers/class3_ab/sim_cache)
  relatives' SMILES   the served source (rankers/class3/table.py's relative_smiles: the ranker's tier-A pool cache)
  query embeddings    the input root's build/merge/query_embeddings_t2.npy (tier 2's answers' order)

Writes build/rankers/class3_ab/cands_t2_class3.parquet (molecule_id, smiles, mass, ik14, combos, provenance, is_answer,
predict.class3.channel.ALL_COLUMNS) and its .json record.

  MASS_SPEC_INPUT_ROOT=... .venv/bin/python -I rankers/class3_ab/tables.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.class3_ab import BUILD, GLACIER_LAYOUT, TORCH_THREADS, cpus  # noqa: E402

RELATIVES, MAX_CANDIDATES, PAIRS = 20, 300, True  # the registered class3 block's
_W: dict = {}


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def _init() -> None:
    from predict.class3.generate import Generator
    from predict.scorers.analogue import LOCAL_STRUCTURES, Structures
    from rankers.class3.table import relative_smiles
    _W.update(gen=Generator(), structures=Structures(LOCAL_STRUCTURES), smiles=relative_smiles())


def _work(job: tuple) -> tuple:
    """One molecule: (molecule_id, candidates' SMILES, masses, provenances, FEATURES (no rk_ columns), isdb_only, labels)."""
    from predict.class3.channel import candidate_features, make_candidates
    from rankers.class3.oracle import is_answer
    mid, measured, rels, mass, rows, n_spectra, answer = job
    cands = make_candidates(_W["gen"], measured, _W["smiles"].get, mass, RELATIVES, PAIRS, MAX_CANDIDATES, rels)
    X, flag = candidate_features(cands, measured, _W["structures"], rows, n_spectra, rels)
    lab = [is_answer(c.smiles, answer) for c in cands] if answer else [False] * len(cands)
    return mid, [c.smiles for c in cands], [c.mass for c in cands], [c.provenance for c in cands], X, flag, lab


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--processes", type=int, default=cpus())
    ap.add_argument("--limit", type=int, default=0, help="the first N molecules only (a smoke run)")
    args = ap.parse_args()
    BUILD.mkdir(parents=True, exist_ok=True)
    os.environ["GLACIER_WORKERS"] = GLACIER_LAYOUT
    os.environ["GLACIER_SIM_CACHE"] = str(BUILD / "sim_cache")
    import torch
    from benchmark import COMBINED
    from benchmark.baselines import raw_query_rows
    from benchmark.conditions import hidden_candidate_keys, library_mask
    from predict import CHECKPOINT
    from predict.class3 import glacier
    from predict.class3.channel import ALL_COLUMNS, FEATURES, StructureEmbedder, combo_label, ranker_columns
    from predict.class3.generate import inchikey14
    from predict.class3.isdb import SEARCHER, hidden_rows
    from predict.merge import load_params, molecule_query
    from predict.paths import input_path
    from predict.rerank import molecule_context
    from predict.scorers import Context, MoleculeInput
    from predict.scorers.analogue import SCORER as ANALOGUE
    from predict.scorers.glacier._scorer import workers_layout
    from predict.search import Library
    from ranker.model import PairModel
    from ranker.score import load_queries
    from rankers.class3_isdbref.hiding import hidden_keys
    from rankers.class3_simfeat.sets import tier2_clean
    from rankers.common import git_commit
    t0 = time.time()
    rec: dict = {"git_commit": git_commit(), "tier": 2, "condition": "class3", "set": "GLACIER-clean (build/rankers/glacier/clean_ids.txt)",
                 "settings": {"relatives": RELATIVES, "max_candidates": MAX_CANDIDATES, "pairs": PAIRS, "processes": args.processes,
                              "torch_threads": TORCH_THREADS, "glacier_workers": GLACIER_LAYOUT}, "seconds": {}}
    ans = pd.read_parquet(input_path("build/benchmark/tier2_answers.parquet"), columns=["molecule_id", "molecule_key", "smiles"])
    ans["molecule_id"] = ans["molecule_id"].astype(str)
    all_ids = list(ans["molecule_id"])
    answer_of = dict(zip(ans["molecule_id"], ans["smiles"]))
    rq = load_queries(input_path("build/benchmark/tier2_queries.parquet"))
    ids = [m for m in tier2_clean() if m in rq][: args.limit or None]
    rows_of = raw_query_rows(2)
    # the measured analogues: the served search in tier 2's class-3 visible library
    t = time.time()
    lib = Library(COMBINED)
    visible = library_mask(lib.molecule_key, lib.observation_key, 2, "class3")
    ctx = Context("benchmark", library=lib, index=None, visible=visible, processes=args.processes, log=log, key=(2, "class3", "class3_ab"))
    measured = ANALOGUE.find([MoleculeInput(m, rows_of[m], [], []) for m in ids], ctx)
    structures_ok = ANALOGUE.structures is not None
    rec["seconds"]["analogues"] = round(time.time() - t, 1)
    rec["measured"] = {"molecules": len(ids), "with_analogues": int(sum(bool(v) for v in measured.values())), "visible_rows": int(visible.sum())}
    del lib, ctx, visible
    log(f"measured analogues: {rec['measured']} ({rec['seconds']['analogues']} s; structures loaded {structures_ok})")
    # ISDB relatives
    t = time.time()
    hidden = hidden_keys(2)
    isdb = SEARCHER.lists({m: rows_of.get(m) for m in ids}, hidden, args.processes, log=log)
    rels = {m: SEARCHER.relatives(isdb.get(m, {}), measured.get(m, {}).keys()) for m in ids}
    rec["seconds"]["isdb"] = round(time.time() - t, 1)
    rec["isdb"] = {"hidden_keys": len(hidden), "harness_class3_keys": len(hidden_candidate_keys(2, "class3")),
                   "hidden_rows": int(hidden_rows(SEARCHER.refs, hidden).sum()),
                   "molecules_with_relatives": int(sum(bool(v) for v in rels.values())), "relatives_distinct": len({r[0] for v in rels.values() for r in v}),
                   "molecules_short_of_k": int(sum(0 < len(v) < 10 for v in rels.values())), "answer_key_among_relatives": 0}
    akeys = {m: {k, inchikey14(answer_of[m])} for m, k in zip(ans["molecule_id"], ans["molecule_key"]) if m in rels}
    rec["isdb"]["answer_key_among_relatives"] = int(sum(any(r[0] in akeys[m] for r in rels[m]) for m in ids))
    log(f"ISDB: {rec['isdb']} ({rec['seconds']['isdb']} s)")
    # contexts (rankers/class3/table.py's)
    params = load_params()
    torch.set_num_threads(TORCH_THREADS)
    model = PairModel.load(CHECKPOINT, "cpu")[0]
    emb = np.load(input_path("build/merge/query_embeddings_t2.npy"))
    starts = np.r_[0, np.cumsum([len(rq[m]) for m in all_ids])].astype(int)
    if starts[-1] != len(emb):
        raise SystemExit("the query embeddings do not match the queries")
    pos = {m: i for i, m in enumerate(all_ids)}
    contexts = {m: molecule_context(molecule_query(m, rq[m], emb[starts[pos[m]]:starts[pos[m] + 1]], params, log), rq[m]) for m in ids}
    empty = pd.DataFrame()
    jobs = [(m, measured.get(m, {}), rels[m], contexts[m].query.mass, rows_of.get(m, empty), contexts[m].n_spectra, answer_of.get(m)) for m in ids]
    embedder = StructureEmbedder(model)
    t = time.time()
    parts, rank_s = {}, 0.0
    with get_context("spawn").Pool(args.processes, initializer=_init) as pool:
        for i, (mid, smi, masses, provs, X, flag, lab) in enumerate(pool.imap(_work, jobs, chunksize=2)):
            t1 = time.time()
            e, ok = embedder.embed(smi) if smi else (np.zeros((0, 1)), np.zeros(0, bool))
            X = ranker_columns(X, e, ok, contexts[mid].query)
            rank_s += time.time() - t1
            parts[mid] = (smi, masses, provs, X, flag, lab)
            if (i + 1) % 100 == 0:
                log(f"{i + 1:,} of {len(jobs):,} molecules")
    rec["seconds"]["candidates"] = round(time.time() - t, 1)
    rec["seconds"]["ranker"] = round(rank_s, 1)
    # GLACIER
    t = time.time()
    sc = glacier.scorer(SimpleNamespace(processes=args.processes, log=log))
    n0 = len(sc.sims)
    gl = glacier.columns_of({m: (p[0], rows_of.get(m, empty)) for m, p in parts.items()}, sc, log)
    rec["glacier"] = {"layout": list(workers_layout(10 ** 6) or ()), "simulations": sc.timing["simulations"], "cached_before": n0,
                      "seconds": round(time.time() - t, 1), "refused": int(sum(v is None for v in sc.sims.values()))}
    sc.close()
    frames = []
    for m in ids:
        smi, masses, provs, X, flag, lab = parts[m]
        if not smi:
            continue
        df = pd.DataFrame(np.hstack([X, flag[:, None], gl[m]]), columns=list(ALL_COLUMNS))
        df.insert(0, "molecule_id", m)
        df.insert(1, "smiles", smi)
        df.insert(2, "mass", masses)
        df.insert(3, "ik14", [inchikey14(s) for s in smi])
        df.insert(4, "combos", [json.dumps(sorted({combo_label(p[2]) for p in pv})) for pv in provs])
        df.insert(5, "provenance", [json.dumps(pv) for pv in provs])
        df.insert(6, "is_answer", lab)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    if np.isinf(out[list(ALL_COLUMNS)].to_numpy(np.float64)).any():
        raise SystemExit("an infinite column")
    path = BUILD / f"cands_t2_class3{'_limit' if args.limit else ''}.parquet"
    out.to_parquet(path, index=False)
    rec.update({"rows": len(out), "molecules_with_candidates": int(out["molecule_id"].nunique()),
                "molecules_with_answer": int(out.loc[out["is_answer"], "molecule_id"].nunique()), "answer_rows": int(out["is_answer"].sum()),
                "isdb_only_rows": int(out["isdb_only"].sum()), "rows_with_gl_cos": int(np.isfinite(out["gl_cos"]).sum()),
                "features": list(FEATURES), "extra": list(ALL_COLUMNS[len(FEATURES):])})
    rec["seconds"]["wall"] = round(time.time() - t0, 1)
    path.with_suffix(".json").write_text(json.dumps(rec, indent=1) + "\n")
    log(f"wrote {path}: {json.dumps(rec)}")


if __name__ == "__main__":
    main()
