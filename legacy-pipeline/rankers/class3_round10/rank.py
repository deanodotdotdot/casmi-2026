"""Frozen-channel comparison of the preselected mass-feasible generator."""
from __future__ import annotations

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

from rankers.class3_round10.run import BUILD, RESULTS, SEED, sha, write_json
from predict.paths import input_path

ARMS = ("baseline", "mass_feasible")
W = {}


def as_candidates(records):
    from predict.class3.generate import Candidate
    return [Candidate(r["smiles"], r["mass"], provenance=[(p[0], p[1], tuple(p[2]), p[3]) for p in r["provenance"]]) for r in records]


def init():
    from benchmark.baselines import raw_query_rows
    from predict.scorers.analogue import LOCAL_STRUCTURES, Structures
    W["rows"] = raw_query_rows(1)
    W["structures"] = Structures(LOCAL_STRUCTURES)


def features(job):
    from predict.class3.channel import base_features
    mid, cond, analogues, n_spectra = job
    with gzip.open(BUILD / "candidates" / f"{mid}_{cond}.json.gz", "rt") as f:
        all_records = json.load(f)
    out = []
    for arm in ARMS:
        records = all_records[arm]
        cands = as_candidates(records)
        needed = {p[1] for c in cands for p in c.provenance}
        an = {k: v for i, (k, v) in enumerate(analogues.items()) if i < 100 or (arm != "baseline" and k in needed)}
        X = base_features(cands, an, W["structures"], W["rows"][mid], n_spectra)
        out.append((arm, records, X))
    return mid, cond, out


def main():
    from benchmark.class3_radius.dump import deep_lists
    from benchmark.class3_radius.core import BY_NAME, fp64, reciprocal_rank, select_radius
    from benchmark.class3_radius.read1 import pool_window, RowStructures, row_hidden_fn, base_length
    from benchmark.class3_radius.structures import answers_t1
    from benchmark.class3_radius.novelty import distribution
    from benchmark.conditions import hidden_candidate_keys
    from benchmark.scorer import key_and_composition
    from predict.class3.channel import ChannelModel, StructureEmbedder, ordered, ranker_columns
    from predict.merge import load_params, molecule_query
    from predict.rerank import molecule_context
    from ranker.model import PairModel
    from ranker.score import load_queries
    import torch

    output = RESULTS / "ranking.json"
    if output.exists():
        raise FileExistsError(output)
    started = time.time()
    screen = pd.read_csv(RESULTS / "per_molecule.csv")
    relevant = screen[screen.arm.isin(ARMS) & screen.capped_reached]
    needed = set(zip(relevant.molecule_id, relevant.condition))
    input_jobs = json.loads((BUILD / "inputs.json").read_text())
    ids = sorted({j["molecule_id"] for j in input_jobs})
    ans = answers_t1().set_index("molecule_id").loc[ids]
    all_ids = list(pd.read_parquet(input_path("build/benchmark/tier1_answers.parquet"), columns=["molecule_id"]).molecule_id.astype(str))
    rq = load_queries(input_path("build/benchmark/tier1_queries.parquet"))
    embeddings = np.load(input_path("build/merge/query_embeddings_t1.npy"), mmap_mode="r")
    starts = np.r_[0, np.cumsum([len(rq[m]) for m in all_ids])].astype(int)
    assert starts[-1] == len(embeddings)
    pos = {m: i for i, m in enumerate(all_ids)}
    params = load_params()
    contexts = {m: molecule_context(molecule_query(m, rq[m], embeddings[starts[pos[m]]:starts[pos[m] + 1]], params, lambda *a: None), rq[m]) for m in ids}
    deep = deep_lists()
    jobs = []
    for j in input_jobs:
        mid, cond = j["molecule_id"], j["condition"]
        if (mid, cond) not in needed:
            continue
        # Visibility was fixed by the screen; its ranks/similarities are never replaced with answer similarity.
        keys = {r[0] for r in j["relatives"]}
        an = {k: v for k, v in deep.get(mid, {}).items() if k in keys}
        jobs.append((mid, cond, an, contexts[mid].n_spectra))
    forbidden = frozenset(hidden_candidate_keys(1, "class3"))
    lengths = base_length(ans.reset_index(), forbidden)
    scored_ids = sorted({mid for mid, _ in needed})
    scored_lengths = base_length(ans.loc[scored_ids].reset_index(), forbidden)
    # Slots are relevant only where an answer can be generated. Other RR values
    # are exactly zero even when a pool list is short.
    assert scored_lengths["below_9"] == 0, scored_lengths
    print(f"Base features for {len(jobs)} molecule-conditions; other MRRs are structurally zero", flush=True)
    # Spawn keeps imported torch state out of workers; no model is loaded at module import.
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0)), mp_context=get_context("spawn"), initializer=init) as pool:
        parts = list(pool.map(features, jobs, chunksize=1))
    print(f"Base features finished in {time.time() - started:.1f}s", flush=True)
    torch.set_num_threads(4)  # numerical parity with the existing class-3 table builder
    pair = PairModel.load(input_path("build/ranker/checkpoints/final/best.pt"), "cpu")[0]
    embedder = StructureEmbedder(pair)
    model = ChannelModel.read(ROOT / "predict/class3/channel_c3.json")
    scored, rank_diag, table_parts = {}, {}, []
    for ix, (mid, cond, arms) in enumerate(parts):
        for arm, records, X in arms:
            cs = as_candidates(records)
            if cs:
                e, ok = embedder.embed([c.smiles for c in cs])
                X = ranker_columns(X, e, ok, contexts[mid].query)
            p = model.proba(X, cs)
            scored[(mid, cond, arm)] = ordered(cs, p)
            order = sorted(range(len(cs)), key=lambda i: (-float(p[i]), cs[i].smiles))
            ranks = [i + 1 for i, k in enumerate(order) if records[k]["is_answer"]]
            rank_diag[(mid, cond, arm)] = ranks[0] if ranks else 0
            table_parts.extend({"molecule_id": mid, "condition": cond, "arm": arm, "smiles": c.smiles, "p": float(v)} for c, v in zip(cs, p))
        if (ix + 1) % 20 == 0:
            print(f"Ranked {ix + 1}/{len(parts)}; wall {time.time() - started:.1f}s", flush=True)
    pd.DataFrame(table_parts).to_parquet(BUILD / "channel_probabilities.parquet", index=False)
    masses = np.round([c.mass for v in scored.values() for c, p in v if p >= .02], 6)
    win, pool_rows = pool_window(masses)
    rs = RowStructures(win.smiles)
    accepted = {m: key_and_composition(ans.at[m, "smiles"]) for m in ids}
    rows = []
    for j in input_jobs:
        mid, cond = j["molecule_id"], j["condition"]
        f = ans.at[mid, "fp"]
        hidden = row_hidden_fn(BY_NAME[cond], fp64(f[None, :])[0], ans.at[mid, "scaffold"], rs)
        for arm in ARMS:
            ch = select_radius(scored.get((mid, cond, arm), []), .02, 3, pool_rows, forbidden, hidden)
            rr, slot = reciprocal_rank([key_and_composition(c.smiles) for c in ch], [accepted[mid]], (2, 5, 10))
            rows.append({"molecule_id": mid, "condition": cond, "group": j["group"], "arm": arm, "rr": rr, "slot": slot,
                         "rank_given_reach": rank_diag.get((mid, cond, arm), 0), "inference_computed": (mid, cond) in needed,
                         "chosen": json.dumps([c.smiles for c in ch]) if (mid, cond) in needed else None})
    per = pd.DataFrame(rows)
    per.to_csv(RESULTS / "ranking_per_molecule.csv", index=False)
    novelty = pd.read_csv(RESULTS / "novelty.csv")
    result = {"candidate": "mass_feasible", "n": len(ids), "adaptive_dev": True, "full_pipeline": False,
              "not_measured": ["class1/2 costs", "insertion frequency on unreached molecules", "Kaggle score"],
              "inference_molecule_conditions": len(needed), "skipped_structural_zero_conditions": len(input_jobs) - len(needed),
              "pool_lengths_exact": lengths, "pool_lengths_ranked_molecules": scored_lengths,
              "slots": [2, 5, 10], "threshold": .02, "torch_threads": 4,
              "model_sha256": sha(ROOT / "predict/class3/channel_c3.json"), "checkpoint": str(input_path("build/ranker/checkpoints/final/best.pt")),
              "probabilities_sha256": sha(BUILD / "channel_probabilities.parquet"), "seconds": time.time() - started, "conditions": {}}
    for condition in ("exact", "r0.7"):
        result["conditions"][condition] = {}
        for group in ("all", "would-be A", "would-be B", "would-be 3"):
            t = per[per.condition.eq(condition) & (True if group == "all" else per.group.eq(group))]
            p = t.pivot(index="molecule_id", columns="arm", values="rr")
            delta = (p.mass_feasible - p.baseline).to_numpy()
            rng = np.random.default_rng(SEED)
            boot = delta[rng.integers(0, len(delta), (4000, len(delta)))].mean(axis=1)
            nv = novelty[novelty.condition.eq(condition) & (True if group == "all" else novelty.group.eq(group))]
            result["conditions"][condition][group] = {"n": len(p), "baseline_mrr": float(p.baseline.mean()),
                "candidate_mrr": float(p.mass_feasible.mean()), "delta": float(delta.mean()), "ci95": np.quantile(boot, [.025, .975]).tolist(),
                "gained": int((delta > 0).sum()), "lost": int((delta < 0).sum()), "nn_lib": distribution(nv.nn_lib)}
    write_json(output, result)
    print(json.dumps(result["conditions"], indent=2), flush=True)


if __name__ == "__main__":
    main()
