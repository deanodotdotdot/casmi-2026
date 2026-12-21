"""CASMI 2022 as a held-out read of the shipped pipeline (results/benchmark/casmi2022/rule.md, written before any run):
the challenge's labelled spectra, mapped by clean/casmi2022.py, as a query set in test.parquet's schema, run through
the serving code under two conditions and scored by the competition's scorer.

  .venv/bin/python -I benchmark/casmi2022.py build                         # queries.parquet, answers.parquet, the in-table subset
  .venv/bin/python -I predict/run.py --method <m> --spectra build/rankers/casmi2022/queries.parquet ... --out build/rankers/casmi2022/submissions/<m>_served.csv
  .venv/bin/python -I benchmark/casmi2022.py run --method <m> --condition hidden     # the in-table molecules, their library rows hidden
  .venv/bin/python -I benchmark/casmi2022.py check --method <m>                      # the driver, unmasked, against predict/run.py's lists
  .venv/bin/python -I benchmark/casmi2022.py score                                   # every submission -> reads.json, reads.md, per-molecule tables

`run` reproduces predict.run.predict_merge step by step with one addition, a library mask (the rows of the hidden
molecules' keys), and predict.run.predict's anchors likewise; `check` shows it equal to predict/run.py without the mask.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from benchmark import ROOT  # noqa: E402
from clean import casmi2022 as C  # noqa: E402
from clean.adducts import norm_adduct, polarity  # noqa: E402
from predict import CHECKPOINT, LIBRARY, POOL, POOL_EMBEDDINGS, RANKER_CACHE  # noqa: E402

BUILD_DIR = ROOT / "build" / "rankers" / "casmi2022"
OUT = ROOT / "results" / "benchmark" / "casmi2022"
QUERIES = BUILD_DIR / "queries.parquet"
ANSWERS = BUILD_DIR / "answers.parquet"
SUBSET = BUILD_DIR / "queries_in_table.parquet"  # the molecules of the cleaned table: the hidden condition's file
SUBMISSIONS = BUILD_DIR / "submissions"
POOL_COUNTS = ROOT / "build" / "kaggle" / "code_dataset" / "pool_counts.parquet"  # the kernel's counts file
COSINE_CUT = 0.75  # scans of one key row cluster together above this cosine (average linkage)
MAX_CLUSTERS = 3  # query spectra per key row: the strongest scan of each of the largest clusters
METHODS = ("merge_rerank_combined3_regroup_top300", "merge_rerank_combined3", "merge_prior", "cosine_padded")
CONDITIONS = ("served", "hidden")
MASS_SPLIT = 348.0  # the test's median mass (benchmark/README.md)


def sha(text: str, n: int) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:n]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------------- the query set

def binned(pk: np.ndarray) -> dict:
    """Unit vector of square-root intensities over 0.01 Da bins."""
    b = np.round(pk[:, 0] / 0.01).astype(np.int64)
    d: dict = {}
    for k, v in zip(b, np.sqrt(pk[:, 1])):
        d[k] = d.get(k, 0.0) + v
    n = np.sqrt(sum(v * v for v in d.values()))
    return {k: v / n for k, v in d.items()}


def cosine(a: dict, b: dict) -> float:
    return float(sum(v * b.get(k, 0.0) for k, v in a.items()))


def scan_clusters(rs: list[dict]) -> np.ndarray:
    """Cluster labels (from 1) of one key row's kept scans: average linkage on the cosine distance, cut at 1 - COSINE_CUT."""
    if len(rs) == 1:
        return np.array([1])
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    v = [binned(r["peaks"]) for r in rs]
    n = len(rs)
    d = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d[i, j] = d[j, i] = max(0.0, 1.0 - cosine(v[i], v[j]))
    return fcluster(linkage(squareform(d, checks=False), "average"), 1.0 - COSINE_CUT, "distance")


def chosen_scans(records: list[dict]) -> list[dict]:
    """Per key row the strongest scan of each of the MAX_CLUSTERS largest clusters (by summed ion current), with the
    cluster's rank, size and share of the row's ion current."""
    by_row: dict[int, list[dict]] = {}
    for r in records:
        by_row.setdefault(r["number"], []).append(r)
    out = []
    for number, rs in sorted(by_row.items()):
        labels = scan_clusters(rs)
        tic = {c: sum(r["tic"] for r, l in zip(rs, labels) if l == c) for c in set(labels)}
        total = sum(tic.values())
        for rank, c in enumerate(sorted(tic, key=lambda c: (-tic[c], c))[:MAX_CLUSTERS], start=1):
            members = [r for r, l in zip(rs, labels) if l == c]
            best = max(members, key=lambda r: r["tic"])
            out.append({**best, "cluster_rank": rank, "cluster_size": len(members), "n_clusters": len(tic), "cluster_tic_share": tic[c] / total if total else 1.0})
    return out


def build() -> dict:
    key, scans = C.read_archive()
    records, per_row = C.match(key, scans)
    chosen = chosen_scans(records)
    mols = pd.read_csv(OUT / "molecules.csv", dtype={"numbers": str, "pool_cid": str})
    by_number = {int(n): row for _, row in mols.iterrows() for n in row["numbers"].split(";")}
    rows, meta = [], []
    for r in chosen:
        m = by_number[r["number"]]
        mid = "c22_" + sha(m["metric_key"], 8)
        adduct = norm_adduct(r["adduct"])
        pk = r["peaks"]
        base = float(pk[:, 1].max())
        rows.append({"molecule_id": mid, "spectrum_id": "s_" + sha(f"{r['file']}:{r['scan']}", 10), "ms2_mzs": pk[:, 0].astype(float).tolist(),
                     "ms2_normalized_intensities": (pk[:, 1] / base).astype(float).tolist(), "base_peak_intensity": base, "adduct": adduct,
                     "ionization_mode": polarity(adduct), "instrument_type": "Orbitrap", "precursor_mz": float(r["scan_mz"]), "collision_energy_orig": None,
                     "collision_energy_ev": None, "collision_energy_orig_units": "unknown"})
        meta.append({"molecule_id": mid, "spectrum_id": rows[-1]["spectrum_id"], "number": r["number"], "file": r["file"], "scan": r["scan"], "adduct_key": r["adduct"],
                     "drt": r["drt"], "ppm_error": r["ppm_error"], "tic": r["tic"], "n_peaks": r["n_peaks"], "apex": r["apex"], "cluster_rank": r["cluster_rank"],
                     "cluster_size": r["cluster_size"], "n_clusters": r["n_clusters"], "cluster_tic_share": r["cluster_tic_share"]})
    q = pd.DataFrame(rows).sort_values(["molecule_id", "spectrum_id"]).reset_index(drop=True)
    schema = pq.read_schema(ROOT / "data" / "competition" / "test.parquet")
    table = pa.Table.from_pandas(q, preserve_index=False)
    table = pa.table({n: table.column(n).cast(schema.field(n).type) for n in schema.names}, schema=pa.schema([schema.field(n) for n in schema.names]))
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, QUERIES)
    # the answers: one row per molecule, the classification columns for the groups
    mols["molecule_id"] = "c22_" + mols["metric_key"].map(lambda k: sha(k, 8))
    nq = q.groupby("molecule_id").size()
    a = mols[["molecule_id", "smiles", "metric_key", "inchikey14", "formula", "exact_mass", "would_be", "in_cleaned_table", "glacier_clean", "collection", "ranker_role",
              "priority", "numbers", "in_pool", "pool_tier", "library_rows"]].copy()
    a["n_query_spectra"] = a["molecule_id"].map(nq).fillna(0).astype(int)
    a["adducts"] = a["molecule_id"].map(q.groupby("molecule_id")["adduct"].agg(lambda s: ",".join(sorted(set(s)))))
    a["ion_modes"] = a["molecule_id"].map(q.groupby("molecule_id")["ionization_mode"].agg(lambda s: "+".join(sorted(set(s)))))
    a["mass_bin"] = np.where(a["exact_mass"] < MASS_SPLIT, f"<{MASS_SPLIT:.0f}", f">={MASS_SPLIT:.0f}")
    a["would_be"] = a["would_be"].astype(str)
    a = a.sort_values("molecule_id").reset_index(drop=True)
    a.to_parquet(ANSWERS, index=False)
    sub = table.filter(pa.compute.is_in(table.column("molecule_id"), pa.array(sorted(a.loc[a["in_cleaned_table"], "molecule_id"]))))
    pq.write_table(sub, SUBSET)
    pd.DataFrame(meta).sort_values(["molecule_id", "spectrum_id"]).to_csv(BUILD_DIR / "spectra_meta.csv", index=False)
    doc = {"key_rows_matched": sum(r["status"] == "matched" for r in per_row), "kept_scans": len(records), "query_spectra": int(len(q)), "molecules": int(len(a)),
           "molecules_with_spectra": int((a["n_query_spectra"] > 0).sum()), "spectra_per_molecule": dict(Counter(a["n_query_spectra"].tolist())),
           "clusters_per_row": dict(Counter(r["n_clusters"] for r in chosen if r["cluster_rank"] == 1)), "spectra_per_row": dict(Counter(Counter(r["number"] for r in chosen).values())),
           "cluster_tic_share_of_chosen": {"p10": round(float(np.percentile([r["cluster_tic_share"] for r in chosen], 10)), 3), "p50": round(float(np.median([r["cluster_tic_share"] for r in chosen])), 3)},
           "cluster_size_of_chosen": dict(Counter(min(r["cluster_size"], 5) for r in chosen)), "adducts": dict(Counter(q["adduct"])), "ion_modes": dict(Counter(q["ionization_mode"])),
           "peaks_per_spectrum": {"p10": float(np.percentile(q["ms2_mzs"].map(len), 10)), "p50": float(np.median(q["ms2_mzs"].map(len))), "p90": float(np.percentile(q["ms2_mzs"].map(len), 90))},
           "groups": {"new": int((~a["in_cleaned_table"]).sum()), "new_by_would_be": dict(Counter(a.loc[~a["in_cleaned_table"], "would_be"])),
                      "new_glacier_clean": int((~a["in_cleaned_table"] & a["glacier_clean"]).sum()), "in_table": int(a["in_cleaned_table"].sum()),
                      "in_table_glacier_clean": int((a["in_cleaned_table"] & a["glacier_clean"]).sum()), "subset_spectra": sub.num_rows},
           "files": {"queries": str(QUERIES.relative_to(ROOT)), "answers": str(ANSWERS.relative_to(ROOT)), "subset": str(SUBSET.relative_to(ROOT))},
           "parameters": {"cosine_cut": COSINE_CUT, "max_clusters": MAX_CLUSTERS, "mapping": C.PPM, "rt_window": C.RT_WINDOW, "tic_share": C.TIC_SHARE}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "queries.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({k: doc[k] for k in ("key_rows_matched", "query_spectra", "molecules", "spectra_per_molecule", "clusters_per_row", "groups")}))
    return doc


# ---------------------------------------------------------------------------------------------------------- the driver

def hidden_keys(spectra) -> set[str]:
    """The metric keys of the molecules of `spectra` that the cleaned table holds (the hidden condition's rows)."""
    a = pd.read_parquet(ANSWERS)
    ids = set(pq.read_table(spectra, columns=["molecule_id"]).column("molecule_id").to_pylist())
    return set(a.loc[a["molecule_id"].isin(ids) & a["in_cleaned_table"], "metric_key"])


def run_merge(method: str, spectra, out, hide: set[str] | None, processes: int, threads: int, condition: str) -> dict:
    """predict.run.predict_merge, step for step, with the library rows of `hide`'s keys masked (None: no mask)."""
    from predict.fragments import FragmentCache
    from predict.merge import MergeRanker, PoolCounts, library_hits, load_params, molecule_query, random_generators, side_spec, variant_config
    from predict.methods import guesses
    from predict.ranker import RankerScorer, variant_ranker
    from predict.rerank import Reranker, molecule_context, side_kwargs
    from predict.run import load_views, scorer_rows
    from predict.scorers import Context
    from predict.search import Library
    from predict.submission import FALLBACK_GUESS, write_submission
    t0 = time.time()
    params = load_params(None)
    cfg = variant_config(method, params)
    checkpoint, pool_embeddings, _ = variant_ranker(cfg, CHECKPOINT, POOL_EMBEDDINGS, log)
    order, by_mol, ranker_specs, counts = load_views(spectra, False)
    lib = index = visible = None
    hidden_rows = 0
    if cfg["library"]:
        lib = Library(LIBRARY)
        if hide:
            visible = ~np.isin(lib.molecule_key, np.array(sorted(hide), dtype=object))
            hidden_rows = int((~visible).sum())
        index = lib.index(visible)
        log(f"library {lib.n:,} spectra, {hidden_rows:,} rows of {len(hide or ()):,} keys hidden")
    scorer = RankerScorer(checkpoint, pool_embeddings, POOL, "A", "cpu", pool_cache_dir=RANKER_CACHE, log=log, threads=threads)
    mids = [m for m in order if ranker_specs.get(m)]
    flat = [s for m in mids for s in ranker_specs[m]]
    emb = scorer.embed(flat) if flat else np.zeros((0, 1), np.float32)
    starts = np.r_[0, np.cumsum([len(ranker_specs[m]) for m in mids])].astype(int)
    mols = [molecule_query(m, ranker_specs[m], emb[starts[i]:starts[i + 1]], params, log) for i, m in enumerate(mids)]
    doc_counts = PoolCounts.read(POOL_COUNTS, cfg["tiers"], log=log) if side_spec(cfg)[1] is not None else None
    rerank = "rerank" in cfg
    side_kw = side_kwargs(cfg["rerank"]) if rerank else {}
    side = MergeRanker.for_variant(scorer, params, method, POOL, pool_counts=doc_counts, processes=processes, log=log, **side_kw)
    side.prepare(mols, pool_order=cfg["order"] == "random")
    rngs = random_generators(params, method) if cfg["order"] == "random" else None
    hits_of = {mid: (library_hits(by_mol[mid], lib, index, params["library_ppm"], keep=scorer.smiles_of) if cfg["library"] else None) for mid in mids}
    lists, reranker = {}, None
    if rerank:
        reranker = Reranker(params, doc_counts, cache=FragmentCache(BUILD_DIR / "fragments", log=log), processes=processes, variant_name=method, log=log)
        rows_of = scorer_context = None
        if reranker.extras:
            rows_of = scorer_rows(spectra, False)
            scorer_context = Context("serve", library=lib, index=index, visible=visible, smiles_of=side.smiles_of, processes=processes, log=log, key=("casmi2022", condition))
        lists = reranker.lists(side, {m.molecule_id: molecule_context(m, ranker_specs[m.molecule_id]) for m in mols}, hits_of, rows_of=rows_of, scorer_context=scorer_context)
    subs, fallback = {}, 0
    for mid in order:
        if not ranker_specs.get(mid):
            subs[mid] = [FALLBACK_GUESS]; fallback += 1
            continue
        keys = lists[mid] if rerank else side.keys(method, mid, hits_of[mid], rngs=rngs)
        subs[mid] = guesses(keys, {k: side.smiles_of(k) for k in keys})
    df = write_submission(subs, out)
    record = {"method": method, "condition": condition, "spectra": str(spectra), "hidden_keys": len(hide or ()), "hidden_rows": hidden_rows, "n_spectra": counts["spectra"],
              "spectra_counts": counts, "n_molecules": len(order), "fallback_molecules": fallback, "guesses_mean": round(float((df.smiles.str.count(";") + 1).mean()), 2),
              "ranker_counts": dict(side.counts), "ranker_stages_s": {k: round(v, 1) for k, v in side.timing.items()},
              "rerank_s": ({k: round(v, 1) for k, v in reranker.timing.items()} if reranker is not None else None), "processes": processes, "threads": threads,
              "total_s": round(time.time() - t0, 1)}
    log(f"wrote {out}: {len(df)} molecules in {record['total_s']} s")
    return record


def run_anchor(method: str, spectra, out, hide: set[str] | None, pool_tiers: str, condition: str) -> dict:
    """predict.run.predict for the anchors, with the mask."""
    from predict.methods import Pool, guesses, rank, reference_counts
    from predict.run import load_spectra
    from predict.search import Library
    from predict.submission import FALLBACK_GUESS, write_submission
    t0 = time.time()
    order, by_mol, counts = load_spectra(spectra, False)
    lib = Library(LIBRARY)
    visible = None
    if hide:
        visible = ~np.isin(lib.molecule_key, np.array(sorted(hide), dtype=object))
    index, ref_count = lib.index(visible), reference_counts(lib, visible)
    pool = Pool.read(POOL, pool_tiers)
    rng = np.random.default_rng(0)
    subs, fallback = {}, 0
    for mid in order:
        specs = by_mol.get(mid)
        if not specs:
            subs[mid] = [FALLBACK_GUESS]; fallback += 1
            continue
        subs[mid] = guesses(rank(specs, lib, index, pool, ref_count, set(), rng, want_cosine=method not in ("precursor_count", "formula_random"))[method], pool.smiles_of)
    df = write_submission(subs, out)
    return {"method": method, "condition": condition, "spectra": str(spectra), "hidden_keys": len(hide or ()), "pool_tiers": pool_tiers, "n_molecules": len(order),
            "fallback_molecules": fallback, "guesses_mean": round(float((df.smiles.str.count(";") + 1).mean()), 2), "total_s": round(time.time() - t0, 1)}


def submission_path(method: str, condition: str) -> Path:
    return SUBMISSIONS / f"{method}_{condition}.csv"


def run(args) -> None:
    spectra = SUBSET if args.condition == "hidden" else QUERIES
    hide = hidden_keys(spectra) if args.condition == "hidden" else None
    out = submission_path(args.method, args.condition)
    SUBMISSIONS.mkdir(parents=True, exist_ok=True)
    if args.method.startswith("merge"):
        rec = run_merge(args.method, spectra, out, hide, args.processes, args.threads, args.condition)
    else:
        rec = run_anchor(args.method, spectra, out, hide, args.pool_tiers, args.condition)
    (SUBMISSIONS / f"{args.method}_{args.condition}.json").write_text(json.dumps(rec, indent=1) + "\n")


def check(args) -> None:
    """The driver without a mask on the in-table subset against predict/run.py's served lists of the same molecules."""
    from predict.submission import read_submission, split_guesses
    out = SUBMISSIONS / f"check_{args.method}.csv"
    SUBMISSIONS.mkdir(parents=True, exist_ok=True)
    if args.method.startswith("merge"):
        rec = run_merge(args.method, SUBSET, out, None, args.processes, args.threads, "check")
    else:
        rec = run_anchor(args.method, SUBSET, out, None, args.pool_tiers, "check")
    served = {r.molecule_id: split_guesses(r.smiles) for r in read_submission(submission_path(args.method, "served")).itertuples()}
    mine = {r.molecule_id: split_guesses(r.smiles) for r in read_submission(out).itertuples()}
    differing = sorted(m for m in mine if served.get(m) != mine[m])
    first = sorted(m for m in mine if (served.get(m) or [None])[0] != mine[m][0])
    doc = {"method": args.method, "molecules": len(mine), "molecules_differing": len(differing), "first_guess_differing": len(first), "differing": differing[:20],
           "driver_record": rec, "served_submission": str(submission_path(args.method, "served"))}
    (OUT / f"check_{args.method}.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({k: doc[k] for k in ("method", "molecules", "molecules_differing", "first_guess_differing")}))


# --------------------------------------------------------------------------------------------------------- the reading

def groups_of(a: pd.DataFrame) -> dict[str, pd.Series]:
    new = ~a["in_cleaned_table"]
    g = {"new": new, "new, would-be A": new & (a["would_be"] == "A"), "new, would-be B": new & (a["would_be"] == "B"), "new, would-be 3": new & (a["would_be"] == "3"),
         "new, GLACIER-clean": new & a["glacier_clean"], "new, GLACIER-clean, would-be A": new & a["glacier_clean"] & (a["would_be"] == "A"),
         "new, GLACIER-clean, would-be B": new & a["glacier_clean"] & (a["would_be"] == "B"),
         "new, AnalytiCon": new & (a["collection"] == "Analyticon"), "new, eMolecules": new & (a["collection"] == "Emolcules"),
         f"new, mass <{MASS_SPLIT:.0f}": new & (a["mass_bin"] == f"<{MASS_SPLIT:.0f}"), f"new, mass >={MASS_SPLIT:.0f}": new & (a["mass_bin"] == f">={MASS_SPLIT:.0f}"),
         "in table": a["in_cleaned_table"], "in table, GLACIER-clean": a["in_cleaned_table"] & a["glacier_clean"], "all": pd.Series(True, index=a.index)}
    return {k: v for k, v in g.items()}


def score_all(args) -> None:
    from benchmark.scorer import bootstrap_ci, paired_difference, score, summary
    from predict.submission import read_submission
    a = pd.read_parquet(ANSWERS)
    a["molecule_id"] = a["molecule_id"].astype(str)
    groups = groups_of(a)
    reads, pers = {}, {}
    for cond in CONDITIONS:
        for m in METHODS:
            path = submission_path(m, cond)
            if not path.exists():
                continue
            ans = a[a["in_cleaned_table"]] if cond == "hidden" else a
            s, per = score(read_submission(path), ans, slices=(), processes=args.processes)
            per = per.merge(a, on="molecule_id", how="left")
            per.to_csv(OUT / f"{m}_{cond}.per_molecule.csv", index=False)
            pers[(m, cond)] = per
            rec = {"n": s["n"], "mrr": s["mrr"], "mrr_ci95": s["mrr_ci95"], "hit@1": s["hit@1"], "hit@25": s["hit@25"], "formula_top1": s["formula_top1"], "groups": {}}
            for name, mask in groups.items():
                ids = set(a.loc[mask, "molecule_id"])
                sub = per[per["molecule_id"].isin(ids)]
                if len(sub) == 0 or (cond == "hidden" and not name.startswith(("in table", "all"))):
                    continue
                g = summary(sub)
                g["mrr_ci95"] = list(bootstrap_ci(sub["rr"].to_numpy()))
                rec["groups"][name] = g
            reads.setdefault(cond, {})[m] = rec
    paired = {}
    for cond in CONDITIONS:
        pa_, pb = pers.get((METHODS[0], cond)), pers.get((METHODS[1], cond))
        if pa_ is None or pb is None:
            continue
        for name, mask in groups.items():
            ids = set(a.loc[mask, "molecule_id"])
            x, y = pa_[pa_["molecule_id"].isin(ids)], pb[pb["molecule_id"].isin(ids)]
            if len(x) and not (cond == "hidden" and not name.startswith(("in table", "all"))):
                paired.setdefault(cond, {})[name] = paired_difference(x, y)
    doc = {"methods": list(METHODS), "conditions": list(CONDITIONS), "pair": [METHODS[0], METHODS[1]], "reads": reads, "paired": paired, "answers": str(ANSWERS.relative_to(ROOT))}
    (OUT / "reads.json").write_text(json.dumps(doc, indent=1) + "\n")
    (OUT / "reads.md").write_text(markdown(doc))
    print((OUT / "reads.md").read_text())


def markdown(doc: dict) -> str:
    short = {"merge_rerank_combined3_regroup_top300": "S1", "merge_rerank_combined3": "combined3", "merge_prior": "S4 merge_prior", "cosine_padded": "cosine_padded"}
    lines = ["# CASMI 2022 held-out reads (`benchmark/casmi2022.py score`; MRR@25 [95 % bootstrap], hit@1, hit@25, formula of the top guess)", ""]
    for cond, by_method in doc["reads"].items():
        methods = [m for m in doc["methods"] if m in by_method]
        lines += [f"## Condition `{cond}`", "", "| group | n | " + " | ".join(short[m] for m in methods) + " |", "|---|---|" + "---|" * len(methods)]
        names = list(by_method[methods[0]]["groups"])
        for name in names:
            cells = []
            for m in methods:
                g = by_method[m]["groups"].get(name)
                cells.append("" if g is None else f"{g['mrr']:.3f} [{g['mrr_ci95'][0]:.3f}, {g['mrr_ci95'][1]:.3f}] / {g['hit@1']:.3f} / {g['hit@25']:.3f} / {g['formula_top1']:.3f}")
            n = by_method[methods[0]]["groups"][name]["n"]
            lines.append(f"| {name} | {n} | " + " | ".join(cells) + " |")
        lines.append("")
        if cond in doc["paired"]:
            lines += [f"S1 minus combined3, paired over the same molecules (`{cond}`):", "", "| group | n | difference [95 %] | share of resamples above 0 |", "|---|---|---|---|"]
            for name, p in doc["paired"][cond].items():
                lines.append(f"| {name} | {p['n']} | {p['difference']:+.4f} [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}] | {p['share_positive']:.3f} |")
            lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    for name in ("run", "check"):
        p = sub.add_parser(name)
        p.add_argument("--method", required=True, choices=METHODS)
        p.add_argument("--condition", default="hidden", choices=CONDITIONS)
        p.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
        p.add_argument("--threads", type=int, default=4)
        p.add_argument("--pool-tiers", default="A", help="the anchors' pool tiers")
    p = sub.add_parser("score")
    p.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    args = ap.parse_args()
    if args.cmd == "build":
        build()
    elif args.cmd == "run":
        run(args)
    elif args.cmd == "check":
        check(args)
    else:
        score_all(args)


if __name__ == "__main__":
    main()
