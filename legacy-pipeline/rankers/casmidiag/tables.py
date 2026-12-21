"""The CASMI 2022 new molecules' candidate tables (rankers/casmidiag/__init__.py): the serving path of the submitted scope,
step for step as benchmark/casmi2022.py's run_merge serves it and benchmark/rerank_features.py builds the tiers' tables,
on the 392 molecules outside the cleaned table (nothing to hide: their served condition is class 2 by construction).

  .venv/bin/python -I rankers/casmidiag/tables.py positions [--processes 8] [--threads 4]
      the whole list but the fill (every window candidate and every library hit, keep = all), positions, provenance
      and labels only -> build/rankers/casmidiag/rerank_casmi_topall.parquet, plus diag_molecules.parquet (per
      molecule: the consensus mass, the answer's mass error, the window's size and tiers, the answer's place)
  .venv/bin/python -I rankers/casmidiag/tables.py features [--processes 8] [--threads 4]
      S4's first 300 (keep 350, the scope of merge_rerank_combined3_regroup_top300) with predict.rerank.FEATURES,
      composition and is_answer -> rerank_casmi_top300.parquet, key_smiles_casmi.parquet,
      candidate_metric_keys_casmi.parquet (the shared metric-key files plus the keys they lack)

`positions --formula-weight W [--formula-score S] --out-dir DIR` builds the positions table of merge_rerank's side with a
formula order (predict/merge.py step 6c; results/rankers/formula/README.md) into DIR (rerank_casmi_topall.parquet and
diag_molecules.parquet there, the record DIR/tables.json), with the columns of benchmark/rerank_features.py's
--positions-only (the order score, the hit's mean cosine, the formula evidence); weight 0 is S4's order.

Both are heavy jobs (the library and the windows): one at a time, under rankers/casmidiag/run.sh. The record is
results/benchmark/casmi2022/tables.json. The shared caches are read only: fragments come from the served runs' cache
(linked, never written) and ours; keys and compositions from the shared caches and ours (build/rankers/casmidiag/).
"""
from __future__ import annotations

import os
import argparse
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.casmidiag import (ANSWERS, BUILD, CONDITION, DIAG_MOLECULES, FRAGMENTS, KEY_PARTS, KEY_SMILES, METRIC_KEYS, POOL_COUNTS,  # noqa: E402
                               POSITIONS, QUERIES, RESULTS, SERVED_FRAGMENTS, TABLE, TOP, new_ids)
from rankers.common import git_commit, log, write_atomic  # noqa: E402


def md5(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def rel(p) -> str:
    import os
    from rankers.casmidiag import ROOT
    return os.path.relpath(str(p), str(ROOT))  # build/ is a symlink in a worktree: never resolved


def max_rss_gb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 3, 2)  # bytes on macOS


def own_key_parts():
    """rankers.scope.keys_and_compositions with our parts directory written and the scope's read (the shared caches too)."""
    from rankers import scope as SC
    SC.KEY_PARTS_READ = tuple(dict.fromkeys((*SC.KEY_PARTS_READ, SC.SCOPE_BUILD / "key_cache")))
    SC.KEY_PARTS = KEY_PARTS
    return SC.keys_and_compositions


def label_casmi(df: pd.DataFrame, smiles_of, processes: int) -> pd.DataFrame:
    """is_answer and composition by the scorer's rule (benchmark/rerank_features.py's label, with the CASMI answers)."""
    from benchmark.merge_features import answer_sets
    from benchmark.scorer import split_guesses
    kc_fn = own_key_parts()
    answers = pd.read_parquet(ANSWERS, columns=["molecule_id", "smiles"])
    answers["molecule_id"] = answers["molecule_id"].astype(str)
    answers = answers[answers["molecule_id"].isin(set(df["molecule_id"]))]
    smiles = {k: smiles_of(k) for k in df["candidate_key"].unique()}
    if any(v is None for v in smiles.values()):
        raise ValueError("a candidate without a SMILES")
    kc = kc_fn(list(smiles.values()) + [s for v in answers["smiles"] for s in split_guesses(v)], processes, log)
    acc = answer_sets(answers, kc)
    cand = df["candidate_key"].map(lambda k: kc[smiles[k]])
    df["composition"] = [c[1] for c in cand]
    df["is_answer"] = [c[0] is not None and c in acc[m] for m, c in zip(df["molecule_id"], cand)]
    label_casmi.last_counts = getattr(kc_fn, "last_counts", {})
    return df


def prepare(keep: int, fill_below: int, processes: int, threads: int, ranker: dict | None = None, formula_order: dict | None = None) -> dict:
    """The served path up to the lists: the library, the ranker, the queries, the side with its windows, the hits.
    `ranker` ({"checkpoint", "pool_embeddings", "tag"}): another ranker checkpoint, as benchmark/rerank_features.py --tag;
    `formula_order` ({"weight", "score"}): merge_rerank's side with that formula order (predict/merge.py step 6c)."""
    from predict import CHECKPOINT, LIBRARY, POOL, POOL_EMBEDDINGS, RANKER_CACHE
    checkpoint = CHECKPOINT if ranker is None else Path(ranker["checkpoint"])
    pool_embeddings = POOL_EMBEDDINGS if ranker is None else Path(ranker["pool_embeddings"])
    from predict.merge import MergeRanker, PoolCounts, library_hits, load_params, molecule_query, variant_config
    from predict.ranker import RankerScorer
    from predict.rerank import VARIANT, molecule_context
    from predict.run import load_views
    from predict.search import Library
    rec = {"stages_s": {}}
    t0 = time.time()
    params = load_params(None)
    if formula_order is not None:
        from predict.merge import with_formula_order
        params = with_formula_order(params, VARIANT, formula_order)
        rec["formula_order"] = dict(formula_order)
    cfg = variant_config(VARIANT, params)  # merge_rerank's side (tiers AB, the prior at 0.15, tier A at 10 ppm) is S1's and poolstruct's (side_spec)
    order, by_mol, ranker_specs, counts = load_views(QUERIES, False)
    new = set(new_ids())
    ids = [m for m in order if m in new and ranker_specs.get(m)]
    rec["queries"] = {"file": rel(QUERIES), "molecules_in_file": len(order), "new_molecules": len(new), "new_with_usable_spectra": len(ids), **counts}
    lib = Library(LIBRARY)
    index = lib.index(None)  # nothing hidden: the new molecules have no library rows
    rec["stages_s"]["library"] = round(time.time() - t0, 1)
    log(f"library {lib.n:,} rows ({rec['stages_s']['library']} s); {len(ids)} new molecules")
    t0 = time.time()
    scorer = RankerScorer(checkpoint, pool_embeddings, POOL, "A", "cpu", pool_cache_dir=RANKER_CACHE, log=log, threads=threads)
    rec["ranker"] = {"checkpoint": rel(checkpoint), "checkpoint_md5": md5(checkpoint), "pool_embeddings": rel(pool_embeddings)} | ({"tag": ranker["tag"]} if ranker else {})
    flat = [s for m in ids for s in ranker_specs[m]]
    emb = scorer.embed(flat)
    starts = np.r_[0, np.cumsum([len(ranker_specs[m]) for m in ids])].astype(int)
    mols = {m: molecule_query(m, ranker_specs[m], emb[starts[i]:starts[i + 1]], params, log) for i, m in enumerate(ids)}
    contexts = {m: molecule_context(mols[m], ranker_specs[m]) for m in ids}
    rec["stages_s"]["ranker_and_queries"] = round(time.time() - t0, 1)
    t0 = time.time()
    doc_counts = PoolCounts.read(POOL_COUNTS, cfg["tiers"], log=log)
    rec["pool_counts"] = {"file": rel(POOL_COUNTS), "md5": md5(POOL_COUNTS), "keys": len(doc_counts)}
    side = MergeRanker.for_variant(scorer, params, VARIANT, POOL, pool_counts=doc_counts, processes=processes, log=log, keep=keep, detail=True,
                                   fill_below=fill_below)
    side.prepare([mols[m] for m in ids])
    rec["stages_s"]["windows"] = round(time.time() - t0, 1)
    rec["ranker_stages_s"] = {k: round(v, 1) for k, v in side.timing.items()}
    rec["ranker_counts"] = dict(side.counts)
    t0 = time.time()
    hits_of = {m: library_hits(by_mol[m], lib, index, params["library_ppm"], keep=scorer.smiles_of) for m in ids}
    rec["stages_s"]["hits"] = round(time.time() - t0, 1)
    rec["scope"] = {"keep": keep, "fill_below": fill_below, "processes": processes, "torch_threads": threads}
    return {"rec": rec, "params": params, "cfg": cfg, "ids": ids, "mols": mols, "contexts": contexts, "side": side, "hits_of": hits_of,
            "counts": doc_counts, "scorer": scorer}


def positions(processes: int, threads: int, formula_order: dict | None = None, out_dir: Path | None = None) -> dict:
    """The whole list but the fill, as benchmark/rerank_features.py --top 0 --positions-only reads it (keep every window
    candidate; a fill below 550 as that scope does), with the per-molecule diagnostic columns; with `formula_order` and
    `out_dir`, merge_rerank's side with that order, written into `out_dir`."""
    from benchmark.rerank_features import provenance_rows, whole_limit
    from predict.rerank import top_keys
    from rankers import scope as SC
    positions_out = POSITIONS if out_dir is None else Path(out_dir) / POSITIONS.name
    diag_out = DIAG_MOLECULES if out_dir is None else Path(out_dir) / DIAG_MOLECULES.name
    if positions_out.exists() or diag_out.exists():
        raise SystemExit(f"{positions_out} or {diag_out} exists; not overwritten")
    p = prepare(SC.keep_for(0), SC.keep_for(500), processes, threads, formula_order=formula_order)
    rec, side, hits_of, ids, mols = p["rec"], p["side"], p["hits_of"], p["ids"], p["mols"]
    t0 = time.time()
    tops = {m: top_keys(side, m, hits_of[m], top=whole_limit(side, m, hits_of[m])) for m in ids}
    df = pd.DataFrame(provenance_rows(side, tops, hits_of, CONDITION, None))
    df["molecule_id"] = df["molecule_id"].astype(str)
    rec["stages_s"]["orders"] = round(time.time() - t0, 1)
    t0 = time.time()
    df = label_casmi(df, side.smiles_of, processes)
    rec["key_sources"] = label_casmi.last_counts
    rec["stages_s"]["labels"] = round(time.time() - t0, 1)
    df["position"] = df["position"].astype(np.int32)
    answers = pd.read_parquet(ANSWERS).assign(molecule_id=lambda d: d["molecule_id"].astype(str)).set_index("molecule_id")
    diag = []
    first = df[df["is_answer"]].sort_values("position").drop_duplicates("molecule_id").set_index("molecule_id")
    for m in ids:
        w = side.window[m]
        tiers = np.asarray(w.tiers)
        hits = hits_of[m]
        consensus = float(mols[m].mass)
        am = float(answers.loc[m, "exact_mass"])
        row = first.loc[m] if m in first.index else None
        diag.append({"molecule_id": m, "consensus_mass": consensus, "answer_exact_mass": am, "answer_ppm": (am - consensus) / consensus * 1e6,
                     "window_size": int(w.size), "window_kept": int(len(w.keys)), "window_tier_a": int((tiers == "A").sum()),
                     "window_tier_b": int((tiers == "B").sum()), "fill_present": side.fill.get(m) is not None, "n_hits": len(hits),
                     "best_hit_mean_cosine": (max(h.mean for h in hits.values()) if hits else np.nan), "list_length": len(tops[m]),
                     "answer_in_list": row is not None, "answer_position": (int(row["position"]) if row is not None else np.nan),
                     "answer_source": (row["source"] if row is not None else None), "answer_tier_b": (bool(row["tier_b"]) if row is not None else None),
                     "answer_pool_mass": (float(row["mass"]) if row is not None else np.nan),
                     "answer_pool_ppm": ((float(row["mass"]) - consensus) / consensus * 1e6 if row is not None and np.isfinite(row["mass"]) else np.nan),
                     "n_spectra": len(p["contexts"][m].spectra) if hasattr(p["contexts"][m], "spectra") else np.nan})
    dg = pd.DataFrame(diag)
    Path(positions_out).parent.mkdir(parents=True, exist_ok=True)
    write_atomic(df, positions_out)
    write_atomic(dg, diag_out)
    rec.update({"rows": int(len(df)), "molecules": len(ids), "answer_in_list": int(dg["answer_in_list"].sum()),
                "answer_within": {str(n): int((dg["answer_position"] <= n).sum()) for n in (25, 100, 300, 500)},
                "list_length": {"mean": round(float(dg["list_length"].mean()), 1), "median": float(dg["list_length"].median()), "max": int(dg["list_length"].max())},
                "outputs": {rel(positions_out): md5(positions_out), rel(diag_out): md5(diag_out)}, "max_rss_gb": max_rss_gb(),
                "ranker_stages_s": {k: round(v, 1) for k, v in side.timing.items()}, "ranker_counts": dict(side.counts),
                "git_commit": git_commit(), "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
    log(f"wrote {positions_out} ({len(df):,} rows) and {diag_out}; answer in the list for {rec['answer_in_list']} of {len(ids)}; max RSS {rec['max_rss_gb']} GB")
    return rec


def features(processes: int, threads: int, ranker: dict | None = None) -> dict:
    """S4's first 300 with the features, as benchmark/rerank_features.py --top 300 builds the tiers' tables; with `ranker`,
    another checkpoint's table (rankers.casmidiag.external_spec("casmi_<tag>"))."""
    from benchmark.rerank_features import rows_of
    from predict.fragments import FragmentCache
    from predict.rerank import fragment_features, side_kwargs, top_keys
    from rankers import scope as SC
    from rankers.casmidiag import external_spec
    spec = external_spec("casmi" if ranker is None else f"casmi_{ranker['tag']}")
    table_out, key_smiles_out, metric_keys_out = spec["table"], spec["key_smiles"], spec["metric_keys"]
    for out in (table_out, key_smiles_out, metric_keys_out):
        if out.exists():
            raise SystemExit(f"{out} exists; not overwritten")
    from predict.merge import load_params, variant_config
    from rankers.casmidiag import METHOD
    kw = side_kwargs(variant_config(METHOD, load_params(None))["rerank"])  # keep 350, fill below 350: the submitted scope's side
    p = prepare(kw["keep"], kw["fill_below"], processes, threads, ranker)
    rec, side, hits_of, ids, contexts = p["rec"], p["side"], p["hits_of"], p["ids"], p["contexts"]
    rec["scope"]["top"] = TOP
    t0 = time.time()
    tops = {m: top_keys(side, m, hits_of[m], top=TOP) for m in ids}
    rec["stages_s"]["orders"] = round(time.time() - t0, 1)
    t0 = time.time()
    rec["fragment_cache"] = SC.link_parts(SERVED_FRAGMENTS, FRAGMENTS)  # the served runs' shards, hard-linked, never written
    cache = FragmentCache(FRAGMENTS, log=log)
    keys_of = {m: list(dict.fromkeys(tops[m])) for m in ids}
    frag = fragment_features(cache, side, contexts, keys_of, processes)
    rec["fragments"] = {"candidates": int(sum(map(len, keys_of.values()))), "unique_keys": len({k for v in keys_of.values() for k in v}),
                        "fragmented_now": cache.timing["computed"], "fragment_seconds": round(cache.timing["seconds"], 1)}
    rec["stages_s"]["fragments"] = round(time.time() - t0, 1)
    t0 = time.time()
    df = pd.DataFrame(rows_of(side, contexts, tops, hits_of, frag, p["counts"], p["params"], p["cfg"], CONDITION, None))
    df["molecule_id"] = df["molecule_id"].astype(str)
    rec["stages_s"]["features"] = round(time.time() - t0, 1)
    t0 = time.time()
    df = label_casmi(df, side.smiles_of, processes)
    rec["key_sources"] = label_casmi.last_counts
    rec["stages_s"]["labels"] = round(time.time() - t0, 1)
    df["position"] = df["position"].astype(np.int16)
    write_atomic(df, table_out)
    keys = sorted(df["candidate_key"].unique())
    ks = pd.DataFrame({"candidate_key": keys, "smiles": [side.smiles_of(k) for k in keys]})
    write_atomic(ks, key_smiles_out)
    rec["metric_keys"] = metric_keys(ks, processes, metric_keys_out)
    rec.update({"rows": int(len(df)), "molecules": len(ids), "answer_in_table": int(df.loc[df["is_answer"], "molecule_id"].nunique()),
                "answer_within": {str(n): int(df[df["is_answer"] & (df["position"] <= n)]["molecule_id"].nunique()) for n in (25, 100, 300)},
                "lists_shorter_than_top": int((df.groupby("molecule_id").size() < TOP).sum()),
                "outputs": {rel(x): md5(x) for x in (table_out, key_smiles_out, metric_keys_out)}, "max_rss_gb": max_rss_gb(), "git_commit": git_commit(),
                "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
    log(f"wrote {table_out} ({len(df):,} rows, {len(ids)} molecules); answer in the table for {rec['answer_in_table']}; max RSS {rec['max_rss_gb']} GB")
    return rec


def metric_keys(ks: pd.DataFrame, processes: int, out=METRIC_KEYS) -> dict:
    """build/rankers/casmidiag/candidate_metric_keys_casmi.parquet: the shared file (benchmark/hygiene.py metric-keys) and the
    scope's (rankers/scope.py metric-keys), then the table's keys they lack, keyed as the scorer keys them."""
    from rankers import scope as SC
    kc_fn = own_key_parts()
    parts = [pd.read_parquet(SC.METRIC_KEYS_BASE)]
    sources = {"shared": len(parts[0])}
    if SC.METRIC_KEYS.exists():
        parts.append(pd.read_parquet(SC.METRIC_KEYS))
        sources["scope"] = len(parts[-1])
    have = pd.concat(parts, ignore_index=True).drop_duplicates("candidate_key")
    new = ks[~ks["candidate_key"].isin(set(have["candidate_key"]))]
    kc = kc_fn(list(new["smiles"]), processes, log) if len(new) else {}
    add = pd.DataFrame({"candidate_key": new["candidate_key"].to_numpy(), "smiles": new["smiles"].to_numpy(),
                        "metric_key": [kc.get(s, (None, None))[0] for s in new["smiles"]]})
    df = pd.concat([have, add], ignore_index=True)
    if df["candidate_key"].duplicated().any():
        raise AssertionError("a candidate key twice")
    write_atomic(df, out)
    return {"file": rel(out), "sources": sources, "added": int(len(add)), "unkeyed_added": int(add["metric_key"].isna().sum()), "rows": int(len(df))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=("positions", "features"))
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--checkpoint", default=None, help="features: another ranker checkpoint (with --pool-embeddings and --tag)")
    ap.add_argument("--pool-embeddings", default=None, metavar="STEM")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--formula-weight", type=float, default=None, help="positions: merge_rerank's side with a formula order (with --out-dir)")
    ap.add_argument("--formula-score", default="llr")
    ap.add_argument("--formula-by", default="rows")
    ap.add_argument("--out-dir", default=None, help="positions with --formula-weight: the directory of the table, its diagnostic file and record")
    a = ap.parse_args()
    if (a.formula_weight is None) != (a.out_dir is None) or (a.formula_weight is not None and a.mode != "positions"):
        raise SystemExit("--formula-weight and --out-dir go together, with the positions mode")
    if a.formula_weight is not None:
        fo = {"weight": float(a.formula_weight), "score": a.formula_score, "by": a.formula_by}
        out = Path(a.out_dir) / "tables.json"
        doc = json.loads(out.read_text()) if out.exists() else {}
        doc[f"positions_formula_{a.formula_weight:g}_{a.formula_score}"] = positions(a.processes, a.threads, fo, Path(a.out_dir))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
        log(f"record {out}")
        return
    given = [x is not None for x in (a.checkpoint, a.pool_embeddings, a.tag)]
    if any(given) and (not all(given) or a.mode != "features"):
        raise SystemExit("--checkpoint, --pool-embeddings and --tag go together, with the features mode")
    ranker = {"checkpoint": a.checkpoint, "pool_embeddings": a.pool_embeddings, "tag": a.tag} if all(given) else None
    out = RESULTS / "tables.json"
    doc = json.loads(out.read_text()) if out.exists() else {}
    key = a.mode if ranker is None else f"{a.mode}_{a.tag}"
    doc[key] = positions(a.processes, a.threads) if a.mode == "positions" else features(a.processes, a.threads, ranker)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
    log(f"record {out}")


if __name__ == "__main__":
    main()
