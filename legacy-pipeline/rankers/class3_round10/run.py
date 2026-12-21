"""Prepare and run ten paired generator screens on a frozen, stratified DEV panel.

MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec /home/dean/mass-spec/.venv/bin/python -I rankers/class3_round10/run.py prepare
... run.py screen
... run.py summarize
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from rankers.class3_round10.generators import ARMS

BUILD = ROOT / "build/c3_round10"
RESULTS = ROOT / "results/c3_round10"
SEED = 20261106
_G = {}


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    from benchmark.aliases import consensus_masses
    from benchmark.class3_radius.dump import deep_lists
    from benchmark.class3_radius.structures import answers_t1, Library
    from benchmark.class3_radius.core import fp64, tanimoto_one
    from benchmark.conditions import hidden_candidate_keys
    from rankers.realistic import group_masks
    from predict.paths import input_path

    path = RESULTS / "panel.json"
    if path.exists():
        raise FileExistsError(path)
    a = answers_t1()
    masks = group_masks(a.molecule_id)
    picked = []
    populations = {}
    rng = np.random.default_rng(SEED)
    for name in ("would-be A", "would-be B", "would-be 3"):
        g = a.loc[masks[name]].copy()
        populations[name] = len(g)
        g = g.iloc[np.sort(rng.choice(len(g), 200, replace=False))].copy()
        g["group"] = name
        picked.append(g)
    panel = pd.concat(picked).sort_values("molecule_id").reset_index(drop=True)
    masses = consensus_masses(1)
    lib, deep = Library(), deep_lists()
    pool_a = pd.read_parquet(input_path("build/ranker/pool_A.parquet"), columns=["molecule_key", "smiles"])
    serving_smiles = dict(zip(pool_a.molecule_key, pool_a.smiles))
    hidden = hidden_candidate_keys(1, "class3")
    visible = ~np.isin(lib.keys, list(hidden))
    jobs, novelty = [], []
    for r in panel.itertuples(index=False):
        sim = tanimoto_one(fp64(r.fp[None, :])[0], lib.fp, lib.pop)
        an = deep.get(r.molecule_id, {})
        for condition in ("exact", "r0.7"):
            keep = visible & ((sim < .7) if condition == "r0.7" else True)
            selected = []
            visible_rank = 0
            for k, vals in an.items():
                i = lib.row.get(k)
                if i is not None and keep[i]:
                    visible_rank += 1
                    if serving_smiles.get(k):
                        selected.append([k, str(serving_smiles[k]), visible_rank, float(vals[0]), float(vals[1])])
            novelty.append({"molecule_id": r.molecule_id, "group": r.group, "condition": condition,
                            "nn_lib": float(sim[keep].max()) if keep.any() else None,
                            "deep_visible": len(selected), "deep_at_limit": len(an) >= 1000,
                            "truncated_20": len(an) >= 1000 and len(selected) < 20})
            jobs.append({"molecule_id": r.molecule_id, "condition": condition, "mass": float(masses.loc[r.molecule_id]),
                         "group": r.group, "relatives": selected})
    write_json(BUILD / "inputs.json", jobs)
    pd.DataFrame(novelty).to_csv(RESULTS / "novelty.csv", index=False)
    # The answer file belongs to evaluation only; generator APIs consume neither it nor the panel.
    write_json(BUILD / "answers.json", dict(zip(panel.molecule_id, panel.smiles)))
    record = {"seed": SEED, "n": len(panel), "selection": "200 without replacement in each would-be group, DEV only",
              "population_counts": populations, "ids_by_group": {g: sorted(t.molecule_id) for g, t in panel.groupby("group")},
              "inputs_sha256": sha(BUILD / "inputs.json"), "novelty_sha256": sha(RESULTS / "novelty.csv"),
              "deep_sha256": sha(ROOT / "build/radius/analogues_deep.parquet"),
              "answer_source_sha256": sha(input_path("build/benchmark/tier1_answers.parquet")),
              "query_source_sha256": sha(input_path("build/benchmark/tier1_queries.parquet")),
              "relative_smiles_source": "build/ranker/pool_A.parquet, exactly as serving; no combined-table fallback",
              "final_slice_evaluated": False, "radius_method": "post-filter the standard class-3 depth-1000 spectral retrieval",
              "radius_limit": "The finite prefilter can miss newly eligible references after radius hiding; report truncation."}
    write_json(path, record)
    print(f"Prepared {len(panel)} molecules, {len(jobs)} exact/radius jobs", flush=True)


@lru_cache(maxsize=50000)
def heavy_graph(smiles):
    """Bond-order-free element-labelled graph, a necessary condition for tautomer identity.

RDKit tautomer transforms move H and change bond orders, preserving heavy edges.
Only this inexpensive rejection step uses the graph; accepted hits must still pass
the exact competition key AND heavy composition from key_and_composition.
"""
    from rdkit import Chem
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    rw = Chem.RWMol()
    index = {}
    for a in m.GetAtoms():
        if a.GetAtomicNum() > 1:
            b = Chem.Atom(a.GetAtomicNum())
            b.SetNoImplicit(True)
            index[a.GetIdx()] = rw.AddAtom(b)
    for b in m.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in index and j in index:
            rw.AddBond(index[i], index[j], Chem.BondType.SINGLE)
    return Chem.MolToSmiles(rw.GetMol(), canonical=True)


def init_worker():
    from benchmark.baselines import raw_query_rows
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    _G["rows"] = raw_query_rows(1)
    _G["answers"] = json.loads((BUILD / "answers.json").read_text())


def one(job):
    from benchmark.scorer import key_and_composition
    from predict.class3.generate import Generator, Relative
    from rankers.class3_round10.generators import run_arm
    mid, condition = job["molecule_id"], job["condition"]
    rels = [Relative(*r) for r in job["relatives"]]
    gen = Generator()
    start = time.time()
    base = gen.candidates(job["mass"], rels[:20])
    base_s = time.time() - start
    # Evaluator state is deliberately outside run_arm's arguments.
    answer = _G["answers"][mid]
    ag, accepted = heavy_graph(answer), key_and_composition(answer)
    labels = {}

    def correct(c):
        if c.smiles not in labels:
            labels[c.smiles] = heavy_graph(c.smiles) == ag and key_and_composition(c.smiles) == accepted
        return labels[c.smiles]

    records, artifacts = [], {}
    for arm in ("baseline", *ARMS):
        t0 = time.time()
        raw, capped, nr = run_arm(arm, job["mass"], rels, base, gen, _G["rows"][mid])
        seconds = time.time() - t0 + (base_s if arm in {"baseline", "fragment_preselection", "positional_isomers", "backbone_homologation", "heteroatom_exchange", "ring_topology"} else 0)
        hits = [c for c in raw if correct(c)]
        cap_hits = [c for c in capped if correct(c)]
        records.append({"molecule_id": mid, "group": job["group"], "condition": condition, "arm": arm,
                        "n_relatives": nr, "raw_candidates": len(raw), "capped_candidates": len(capped),
                        "raw_reached": bool(hits), "capped_reached": bool(cap_hits), "generation_s": round(seconds, 6),
                        "hit_smiles": hits[0].smiles if hits else "",
                        "hit_edits": json.dumps(sorted({" + ".join(p[2]) for c in hits for p in c.provenance}))})
        artifacts[arm] = [{"smiles": c.smiles, "mass": c.mass, "provenance": c.provenance, "is_answer": bool(correct(c))} for c in capped]
    path = BUILD / job.get("artifact_set", "candidates") / f"{mid}_{condition}.json.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        json.dump(artifacts, f)
    return records


def screen(limit=0):
    jobs = json.loads((BUILD / "inputs.json").read_text())
    if limit:
        jobs = jobs[:limit]
        jobs = [dict(j, artifact_set="smoke_candidates") for j in jobs]
    dest = RESULTS / ("smoke.csv" if limit else "per_molecule.csv")
    if dest.exists():
        raise FileExistsError(dest)
    t0 = time.time()
    count = 0
    with dest.open("w") as f, ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0)), initializer=init_worker) as pool:
        writer = None
        futures = [pool.submit(one, j) for j in jobs]
        for future in as_completed(futures):
            recs = future.result()
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(recs[0]))
                writer.writeheader()
            writer.writerows(recs)
            f.flush()
            count += 1
            if count % 20 == 0 or count == len(jobs):
                print(f"{count}/{len(jobs)} molecule-conditions; {time.time() - t0:.1f}s", flush=True)
    write_json(RESULTS / ("smoke_run.json" if limit else "run.json"),
               {"jobs": len(jobs), "arms": list(ARMS), "processes": len(os.sched_getaffinity(0)), "seconds": time.time() - t0,
                "per_molecule_sha256": sha(dest), "source_sha256": {p.name: sha(p) for p in Path(__file__).parent.glob("*.py")}})


def summarize():
    from benchmark.class3_radius.novelty import distribution
    d = pd.read_csv(RESULTS / "per_molecule.csv")
    panel = json.loads((RESULTS / "panel.json").read_text())
    assert len(d) == 2 * panel["n"] * 11
    assert not d.duplicated(["molecule_id", "condition", "arm"]).any()
    novelty = pd.read_csv(RESULTS / "novelty.csv")
    report = {"interpretation": "Generator reach, not submitted-list MRR. Paired DEV exploration, no held-out confirmation.",
              "baseline": "Unchanged shipped class3 generator: 20 relatives, pairs on, preorder cap 300.",
              "champion": "v20 pool-only champion cannot propose class-3 answers: reach/MRR zero by construction.",
              "aggregate": "Balanced 600-molecule panel; the all group is not the population-weighted full DEV mean.",
              "conditions": {}}
    for condition in ("exact", "r0.7"):
        report["conditions"][condition] = {}
        for group in ("all", "would-be A", "would-be B", "would-be 3"):
            t = d[d.condition.eq(condition) & (True if group == "all" else d.group.eq(group))]
            b = t[t.arm.eq("baseline")].set_index("molecule_id").sort_index()
            nv = novelty[novelty.condition.eq(condition) & (True if group == "all" else novelty.group.eq(group))]
            g = {"n": len(b), "nn_lib": distribution(nv.nn_lib), "truncated_20": int(nv.truncated_20.sum()), "arms": {}}
            for arm in ("baseline", *ARMS):
                a = t[t.arm.eq(arm)].set_index("molecule_id").reindex(b.index)
                item = {"raw_hits": int(a.raw_reached.sum()), "capped_hits": int(a.capped_reached.sum()),
                        "raw_reach": float(a.raw_reached.mean()), "capped_reach": float(a.capped_reached.mean()),
                        "median_raw_candidates": float(a.raw_candidates.median()), "mean_raw_candidates": float(a.raw_candidates.mean()),
                        "mean_generation_s": float(a.generation_s.mean())}
                for metric in ("raw_reached", "capped_reached"):
                    diff = a[metric].astype(int).to_numpy() - b[metric].astype(int).to_numpy()
                    rng = np.random.default_rng(SEED)
                    boot = diff[rng.integers(0, len(diff), (4000, len(diff)))].mean(axis=1)
                    item[metric + "_paired"] = {"delta": float(diff.mean()), "ci95": np.quantile(boot, [.025, .975]).tolist(),
                                                  "gained": int((diff > 0).sum()), "lost": int((diff < 0).sum())}
                g["arms"][arm] = item
            report["conditions"][condition][group] = g
    write_json(RESULTS / "readings.json", report)
    for arm in ("baseline", *ARMS):
        vals = [report["conditions"][c]["all"]["arms"][arm] for c in ("exact", "r0.7")]
        print(arm, [(x["raw_hits"], x["capped_hits"], x["capped_reached_paired"]["gained"], x["capped_reached_paired"]["lost"]) for x in vals])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["prepare", "screen", "summarize"])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "screen":
        screen(args.limit)
    else:
        summarize()


if __name__ == "__main__":
    main()
