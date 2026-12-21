"""Prepare, generate/features, rank and read high-priority class-3 follow-ups.

Run each stage with MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec and python -I.
All outputs are private to build/c3_followups and results/c3_followups.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

from predict.paths import input_path, file_hash
from rankers.class3_round10.run import heavy_graph, write_json

BUILD = ROOT / "build/c3_followups"
RESULTS = ROOT / "results/c3_followups"
ARMS = ("baseline", "mass_feasible", "conjugate_exchange", "conjugate_core")
CFG = {"model": str(ROOT / "predict/class3/channel_c3.json"), "slots": [2, 5, 10], "threshold": .02,
       "gate_library": False, "relatives": 20, "max_candidates": 300, "pairs": True}
W = {}


def prepare():
    from benchmark.baselines import raw_query_rows
    from benchmark.aliases import consensus_masses
    from benchmark.class3_radius.structures import Library as Structures, answers_t1
    from benchmark.class3_radius.core import fp64, tanimoto_one
    from benchmark.class3_radius.dump import deep_lists, frame
    from benchmark.conditions import hidden_candidate_keys, library_mask
    from predict.scorers import Context, MoleculeInput
    from predict.scorers.analogue import AnalogueScorer
    from predict.search import Library
    from rankers.realistic import group_masks
    from ranker.score import load_queries

    if (RESULTS / "panel.json").exists():
        raise FileExistsError("panel already prepared")
    BUILD.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    cost_rows, sources = [], {}
    crossfit = input_path(".").parent / "mass-spec-gap-crossfit2/build/gap_crossfit2"
    for fold in range(5):
        path = crossfit / f"fold{fold}/evaluation/result.json"
        doc = json.loads(path.read_text())
        sources[str(path)] = file_hash(path)
        for group, rows in doc["per_molecule"].items():
            cost_rows.extend({"group": group, "fold": fold, "molecule_id": r["molecule_id"], "base_rank": r["candidate_rank"]} for r in rows)
    cost = pd.DataFrame(cost_rows)
    assert not cost.duplicated(["group", "molecule_id"]).any()
    cost_ids = set(cost.loc[cost.group.isin(["class2_A", "class2_B"]), "molecule_id"])
    assert len(cost_ids) == 609
    cost = cost[cost.molecule_id.isin(cost_ids)].copy()
    cost.to_csv(RESULTS / "cost_base.csv", index=False)
    ans = answers_t1()
    assert cost_ids <= set(ans.molecule_id)
    masks = group_masks(ans.molecule_id)
    groups = {m: g for g in ("would-be A", "would-be B", "would-be 3") for m in ans.loc[masks[g], "molecule_id"]}
    old = json.loads((ROOT / "results/c3_round10/panel.json").read_text())
    original = {m for v in old["ids_by_group"].values() for m in v}
    masses, rq = consensus_masses(1), load_queries(input_path("build/benchmark/tier1_queries.parquet"))
    rows = raw_query_rows(1)
    lib = Library(input_path("build/clean/combined.parquet"))
    vis = library_mask(lib.molecule_key, lib.observation_key, 1, "class1")
    scorer = AnalogueScorer()
    ctx = Context("benchmark", library=lib, visible=vis, processes=len(os.sched_getaffinity(0)), key=(1, "class1", "c3-followups"), log=lambda s: print(s, flush=True))
    mols = [MoleculeInput(m, rows[m], [], []) for m in sorted(cost_ids)]
    deep1 = scorer.find(mols, ctx, depth=1000)
    frame(deep1).to_parquet(BUILD / "analogues_class1.parquet", index=False)
    prefix = scorer.find(mols[:20], ctx)
    assert all(list(prefix[m].items()) == list(deep1[m].items())[:100] for m in prefix)
    print("Class-1 depth-1000 search and prefix check complete", flush=True)
    deep3 = deep_lists()
    structs = Structures()
    hidden = hidden_candidate_keys(1, "class3")
    visible = ~np.isin(structs.keys, list(hidden))
    jobs, novelty = [], []
    for n, a in enumerate(ans.itertuples(index=False)):
        sim = tanimoto_one(fp64(a.fp[None, :])[0], structs.fp, structs.pop)
        base = {"molecule_id": a.molecule_id, "group": groups[a.molecule_id], "mass": float(masses.loc[a.molecule_id]),
                "n_spectra": len(rq[a.molecule_id]), "answer": a.smiles, "original_panel": a.molecule_id in original,
                "cost_id": a.molecule_id in cost_ids}
        for condition in ("exact", "r0.7"):
            keep = visible & (sim < .7 if condition == "r0.7" else True)
            keys = [k for k in deep3.get(a.molecule_id, {}) if k in structs.row and keep[structs.row[k]]]
            jobs.append({**base, "condition": condition, "keys": keys})
            novelty.append({"molecule_id": a.molecule_id, "group": groups[a.molecule_id], "condition": condition,
                            "original_panel": base["original_panel"], "nn_lib": float(sim[keep].max()),
                            "visible_deep": len(keys), "truncated_20": len(deep3.get(a.molecule_id, {})) >= 1000 and len(keys) < 20})
        if a.molecule_id in cost_ids:
            jobs.append({**base, "condition": "class1", "keys": list(deep1.get(a.molecule_id, {}))})
        if (n + 1) % 500 == 0:
            print(f"Novelty and masks: {n + 1}/{len(ans)}", flush=True)
    pd.DataFrame(jobs).to_parquet(BUILD / "jobs.parquet", index=False)
    pd.DataFrame(novelty).to_csv(RESULTS / "novelty.csv", index=False)
    write_json(RESULTS / "panel.json", {"dev_n": len(ans), "original_screen_n": len(original), "new_dev_n": len(ans) - len(original),
        "cost_n": len(cost_ids), "cost_group_n": cost.groupby("group").size().to_dict(), "cost_sources": sources,
        "jobs_sha256": file_hash(BUILD / "jobs.parquet"), "class1_deep_sha256": file_hash(BUILD / "analogues_class1.parquet"),
        "class3_deep_sha256": file_hash(ROOT / "build/radius/analogues_deep.parquet"), "prefix_checks": 20,
        "final_slice_evaluated": False, "radius": "depth-1000 post-filter approximation"})


def init_worker():
    from benchmark.baselines import raw_query_rows
    from predict.class3.channel import Channel
    from predict.scorers.analogue import Structures, LOCAL_STRUCTURES
    from rankers.class3_round10.generators import extended_table, ExtendedGenerator
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    t = pd.read_parquet(input_path("build/ranker/pool_A.parquet"), columns=["molecule_key", "smiles"])
    W.update(rows=raw_query_rows(1), smiles=dict(zip(t.molecule_key, t.smiles)), structures=Structures(LOCAL_STRUCTURES),
             baseline=Channel(CFG), mass_feasible=Channel({**CFG, "relative_selection": "mass_feasible", "analogue_depth": 1000}),
             extensions={a: ExtendedGenerator(extended_table(a)) for a in ARMS[2:]})


def one(task):
    from predict.class3.channel import base_features, preorder, relatives_of
    from benchmark.scorer import key_and_composition
    j, analogues = task
    mid, cond = j["molecule_id"], j["condition"]
    standard = dict(list(analogues.items())[:100])
    cands = {a: W[a].candidates(analogues if a == "mass_feasible" else standard, W["smiles"].get, j["mass"]) for a in ARMS[:2]}
    rels = relatives_of(standard, W["smiles"].get, 20)
    cands.update({a: preorder(g.candidates(j["mass"], rels), 300) for a, g in W["extensions"].items()})
    ag, accepted = heavy_graph(j["answer"]), key_and_composition(j["answer"])
    labels = {}
    for cs in cands.values():
        for c in cs:
            if c.smiles not in labels:
                labels[c.smiles] = heavy_graph(c.smiles) == ag and key_and_composition(c.smiles) == accepted
    required = cond == "class1" or (cond == "exact" and j["cost_id"]) or any(labels.values())
    meta, parts = [], []
    for arm, cs in cands.items():
        meta.append({"molecule_id": mid, "condition": cond, "group": j["group"], "original_panel": j["original_panel"], "arm": arm,
                     "n_candidates": len(cs), "reached": any(labels[c.smiles] for c in cs), "inference": required})
        if required:
            an = W["mass_feasible"].feature_analogues(analogues, cs) if arm == "mass_feasible" else standard
            X = base_features(cs, an, W["structures"], W["rows"][mid], j["n_spectra"])
            records = [{"smiles": c.smiles, "mass": c.mass, "provenance": c.provenance, "is_answer": labels[c.smiles]} for c in cs]
            parts.append((arm, records, X.tolist()))
    if required:
        path = BUILD / "features" / f"{mid}_{cond}.json.gz"
        with gzip.open(path, "wt") as f:
            json.dump(parts, f)
    return meta


def generate():
    from benchmark.class3_radius.dump import deep_lists
    if (RESULTS / "generation.csv").exists():
        raise FileExistsError("generation already read")
    (BUILD / "features").mkdir(parents=True, exist_ok=True)
    jobs = pd.read_parquet(BUILD / "jobs.parquet").to_dict("records")
    deep = {"class1": deep_lists(BUILD / "analogues_class1.parquet"), "class3": deep_lists()}
    def tasks():
        for j in jobs:
            source = deep["class1" if j["condition"] == "class1" else "class3"].get(j["molecule_id"], {})
            yield j, {k: source[k] for k in j["keys"]}
    started, all_meta = time.time(), []
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0)), mp_context=get_context("spawn"), initializer=init_worker) as pool:
        for n, meta in enumerate(pool.map(one, tasks(), chunksize=1)):
            all_meta.extend(meta)
            if (n + 1) % 200 == 0:
                print(f"Generated/features {n + 1}/{len(jobs)}; {time.time() - started:.1f}s", flush=True)
    pd.DataFrame(all_meta).to_csv(RESULTS / "generation.csv", index=False)
    write_json(RESULTS / "generation.json", {"jobs": len(jobs), "arms": ARMS, "seconds": time.time() - started,
               "processes": len(os.sched_getaffinity(0)), "source_sha256": file_hash(Path(__file__))})


def rank():
    from predict.class3.channel import ChannelModel, StructureEmbedder, ranker_columns
    from rankers.class3_round10.rank import as_candidates
    from predict.merge import load_params, molecule_query
    from ranker.score import load_queries
    from ranker.model import PairModel
    import torch
    out = BUILD / "probabilities.parquet"
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(4)
    model = PairModel.load(input_path("build/ranker/checkpoints/final/best.pt"), "cpu")[0]
    embedder = StructureEmbedder(model)
    channel = ChannelModel.read(CFG["model"])
    rq = load_queries(input_path("build/benchmark/tier1_queries.parquet"))
    ids = pd.read_parquet(input_path("build/benchmark/tier1_answers.parquet"), columns=["molecule_id"]).molecule_id.astype(str).tolist()
    emb = np.load(input_path("build/merge/query_embeddings_t1.npy"), mmap_mode="r")
    starts = np.r_[0, np.cumsum([len(rq[m]) for m in ids])].astype(int)
    assert starts[-1] == len(emb)
    params = load_params()
    queries = {m: molecule_query(m, rq[m], emb[starts[i]:starts[i + 1]], params, lambda *_: None) for i, m in enumerate(ids)}
    records, started = [], time.time()
    files = sorted((BUILD / "features").glob("*.json.gz"))
    for ix, path in enumerate(files):
        mid, cond = path.name.removesuffix(".json.gz").rsplit("_", 1)
        with gzip.open(path, "rt") as f:
            parts = json.load(f)
        for arm, rows, xx in parts:
            cs = as_candidates(rows)
            X = np.asarray(xx, np.float64)
            if cs:
                e, ok = embedder.embed([c.smiles for c in cs])
                X = ranker_columns(X, e, ok, queries[mid])
            p = channel.proba(X, cs)
            records.extend({"molecule_id": mid, "condition": cond, "arm": arm, "smiles": c.smiles, "mass": c.mass,
                            "p": float(prob), "is_answer": row["is_answer"]} for c, prob, row in zip(cs, p, rows))
        if (ix + 1) % 100 == 0:
            print(f"Ranked {ix + 1}/{len(files)}; {time.time() - started:.1f}s", flush=True)
    pd.DataFrame(records).to_parquet(out, index=False)
    write_json(RESULTS / "ranking_run.json", {"jobs": len(files), "rows": len(records), "seconds": time.time() - started,
        "torch_threads": 4, "probabilities_sha256": file_hash(out), "model_sha256": file_hash(Path(CFG["model"]))})


def read():
    from benchmark.class3_radius.core import BY_NAME, fp64, reciprocal_rank, select_radius
    from benchmark.class3_radius.read1 import pool_window, RowStructures, row_hidden_fn, base_length
    from benchmark.class3_radius.structures import answers_t1
    from benchmark.class3_radius.novelty import distribution
    from benchmark.conditions import hidden_candidate_keys
    from benchmark.scorer import key_and_composition
    from predict.class3.generate import Candidate
    from predict.class3.channel import select
    from rankers.class3.common import shifted
    if (RESULTS / "readings.json").exists():
        raise FileExistsError("completed reading exists")
    probabilities = pd.read_parquet(BUILD / "probabilities.parquet")
    generations = pd.read_csv(RESULTS / "generation.csv")
    ans = answers_t1().set_index("molecule_id")
    reachable = set(generations.loc[generations.condition.ne("class1") & generations.reached, "molecule_id"])
    lengths_path = RESULTS / "pool_lengths.json"
    if not lengths_path.exists():
        lengths = base_length(ans.loc[sorted(reachable)].reset_index(), hidden_candidate_keys(1, "class3"))
        write_json(lengths_path, {"reachable_n": len(reachable), "exact_pool_lengths": lengths})
    lengths = json.loads(lengths_path.read_text())
    assert lengths["reachable_n"] == len(reachable) and lengths["exact_pool_lengths"]["below_9"] == 0
    high = probabilities[probabilities.p >= .02].sort_values(["molecule_id", "condition", "arm", "p", "smiles"], ascending=[True, True, True, False, True])
    win, pool_rows = pool_window(np.round(high.mass.to_numpy(), 6))
    rs = RowStructures(win.smiles)
    pool = {k: [m for m, _ in values] for k, values in pool_rows.items()}
    forbidden = frozenset(hidden_candidate_keys(1, "class3"))
    lists = {key: [(Candidate(r.smiles, r.mass), r.p) for r in group.itertuples(index=False)] for key, group in high.groupby(["molecule_id", "condition", "arm"], sort=False)}
    c3, insertions = [], {}
    for ix, row in enumerate(generations.itertuples(index=False)):
        mid, cond, arm = row.molecule_id, row.condition, row.arm
        scored = lists.get((mid, cond, arm), [])
        if cond == "class1":
            insertions[(mid, "class1", arm)] = len(select(scored, .02, 3, pool))
            continue
        if cond == "exact":
            insertions[(mid, "class2", arm)] = len(select(scored, .02, 3, pool))
        f = ans.at[mid, "fp"]
        hidden = row_hidden_fn(BY_NAME[cond], fp64(f[None, :])[0], ans.at[mid, "scaffold"], rs)
        ch = select_radius(scored, .02, 3, pool_rows, forbidden, hidden)
        rr, slot = reciprocal_rank([key_and_composition(c.smiles) for c in ch], [key_and_composition(ans.at[mid, "smiles"])], (2, 5, 10))
        c3.append({"molecule_id": mid, "condition": cond, "arm": arm, "group": row.group, "original_panel": row.original_panel,
                   "rr": rr, "slot": slot, "reached": row.reached, "n_candidates": row.n_candidates})
        if (ix + 1) % 2000 == 0:
            print(f"Selection {ix + 1}/{len(generations)}", flush=True)
    c3 = pd.DataFrame(c3)
    c3.to_csv(RESULTS / "class3_per_molecule.csv", index=False)
    cost_base = pd.read_csv(RESULTS / "cost_base.csv")
    costs = []
    for r in cost_base.itertuples(index=False):
        cond = "class1" if r.group == "class1_refs" else "class2"
        for arm in ARMS:
            n = insertions[(r.molecule_id, cond, arm)]
            position = shifted(r.base_rank, n, (2, 5, 10))
            before = 1 / r.base_rank if r.base_rank else 0.
            after = 1 / position if position else 0.
            costs.append({"molecule_id": r.molecule_id, "group": r.group, "fold": r.fold, "arm": arm, "inserted": n,
                          "base_rank": r.base_rank, "with_rank": position, "base_rr": before, "with_rr": after, "delta": after - before})
    costs = pd.DataFrame(costs)
    costs.to_csv(RESULTS / "cost_per_molecule.csv", index=False)
    novelty = pd.read_csv(RESULTS / "novelty.csv")
    def paired(v):
        v = np.asarray(v, float)
        rng = np.random.default_rng(20261107)
        boot = v[rng.integers(0, len(v), (4000, len(v)))].mean(axis=1)
        return {"delta": float(v.mean()), "ci95": np.quantile(boot, [.025, .975]).tolist(), "gained": int((v > 0).sum()), "lost": int((v < 0).sum())}
    report = {"class3": {}, "costs": {}, "adaptive_development": True, "public_board_projection": None,
              "cost_baseline": "gap-crossfit2's held-out fold predictions; no in-sample v20 scoring"}
    for scope in ("all_dev", "original600", "additional1546"):
        report["class3"][scope] = {}
        for condition in ("exact", "r0.7"):
            report["class3"][scope][condition] = {}
            for group in ("all", "would-be A", "would-be B", "would-be 3"):
                def mask(frame):
                    k = frame.condition.eq(condition)
                    if group != "all": k &= frame.group.eq(group)
                    if scope != "all_dev": k &= frame.original_panel.eq(scope == "original600")
                    return k
                t, nv = c3[mask(c3)], novelty[mask(novelty)]
                base = t[t.arm.eq("baseline")].set_index("molecule_id").sort_index()
                g = {"n": len(base), "nn_lib": distribution(nv.nn_lib), "arms": {}}
                for arm in ARMS:
                    x = t[t.arm.eq(arm)].set_index("molecule_id").reindex(base.index)
                    g["arms"][arm] = {"mrr": float(x.rr.mean()), "reach": int(x.reached.sum()),
                                      "paired_mrr": paired(x.rr - base.rr), "paired_reach": paired(x.reached.astype(int) - base.reached.astype(int))}
                report["class3"][scope][condition][group] = g
    for group, t in costs.groupby("group"):
        baseline = t[t.arm.eq("baseline")].set_index("molecule_id").sort_index()
        g = {"n": len(baseline), "pool_only_mrr": float(baseline.base_rr.mean()), "arms": {}}
        for arm in ARMS:
            a = t[t.arm.eq(arm)].set_index("molecule_id").reindex(baseline.index)
            g["arms"][arm] = {"with_mrr": float(a.with_rr.mean()), "insertion_share": float((a.inserted > 0).mean()),
                              "versus_pool_only": paired(a.delta), "versus_old_channel": paired(a.with_rr - baseline.with_rr)}
        report["costs"][group] = g
    write_json(RESULTS / "readings.json", report)
    print("Readings complete", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["prepare", "generate", "rank", "read"])
    args = ap.parse_args()
    globals()[args.stage]()
