"""The merge's feature tables (docs/merges/merge_experiments.md, section 3): one row per (condition, molecule, candidate) with
the library search's evidence and the class-2 ranker's, on the tier-A pool, for the conditions class1, class1_k1,
class1_k3, class1_k10 and class2 of both tiers; plus the ranker's per-spectrum cosines. The input of every experiment
in benchmark/merge_experiments.py.

  .venv/bin/python -I benchmark/merge_features.py [--tiers 1 2] [--processes 12] [--sanity-only]

Writes build/merge/features_t{tier}.parquet, build/merge/spectrum_scores_t{tier}.parquet (gitignored) and
results/merge/features_counts.json (the counts, the window-coverage readings of experiment S2, the seconds per stage
and the sanity checks of section 3, each with the reference number it is checked against).

The pieces are the existing code, unchanged: the ranker through predict.ranker.RankerScorer (final30 and its
precomputed tier-A embeddings, on the CPU), its windows as ranker.score.rank_queries draws them (5 ppm of the median
neutral mass, candidates with an embedding), the library side as predict.methods.rank computes it (the condition's
visible rows, same-adduct 10 ppm windows per query spectrum, predict.search.similarities), the visible-library sets of
ranker.score.visible_library_keys, and the scorer's keys and compositions (benchmark.scorer.keys_and_compositions).
"""
from __future__ import annotations

import os
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from benchmark import BUILD as BENCH_BUILD, COMBINED, ROOT  # noqa: E402
from benchmark.conditions import library_mask  # noqa: E402
from benchmark.scorer import keys_and_compositions  # noqa: E402
from predict.search import PPM_FORMULA, PPM_LIBRARY, Library, neutral_mass, queries_from_parquet, similarities  # noqa: E402
from predict.submission import split_guesses  # noqa: E402

CONDITIONS = ("class1", "class1_k1", "class1_k3", "class1_k10", "class2")
MERGE_BUILD = ROOT / "build" / "merge"
RESULTS = ROOT / "results" / "merge"
COUNTS = RESULTS / "features_counts.json"
CHECKPOINT = ROOT / "build" / "ranker" / "checkpoints" / "final" / "best.pt"
EMBEDDINGS = ROOT / "build" / "ranker" / "pool_A_embeddings"
POOL = ROOT / "build" / "pool" / "pool.parquet"
RANKER_BUILD = ROOT / "build" / "ranker"
PPM_WIDE = 10.0  # experiment S2: the consensus window at 10 ppm
ANSWER_COLUMNS = ["n_query_spectra", "adducts", "slice", "refs", "in_coconut", "mass_bin", "ion_modes"]


def stamp() -> str:
    return time.strftime("%H:%M:%S")


def log(msg: str) -> None:
    print(f"[{stamp()}] {msg}", flush=True)


def features_path(tier: int) -> Path:
    return MERGE_BUILD / f"features_t{tier}.parquet"


def spectrum_scores_path(tier: int) -> Path:
    return MERGE_BUILD / f"spectrum_scores_t{tier}.parquet"


def consensus_mass(specs: list[dict]) -> float:
    """The median neutral mass over a molecule's spectra (predict.methods.rank and ranker.score.rank_queries)."""
    return float(np.median([neutral_mass(s["precursor"], s["adduct"]) for s in specs]))


def query_embeddings(scorer, tier: int, answers: pd.DataFrame, timing: dict, reuse: bool = False) -> tuple[dict, np.ndarray]:
    """(queries by molecule, the embeddings of every query spectrum in answers' molecule order then file order). The
    embeddings are saved under build/merge/query_embeddings_t{tier}.npy so that sweep A re-windows without re-embedding."""
    from ranker import BENCHMARK_BUILD
    from ranker.score import load_queries
    queries = load_queries(BENCHMARK_BUILD / f"tier{tier}_queries.parquet")
    ids = list(answers["molecule_id"])
    missing = [m for m in ids if m not in queries]
    if missing:
        raise ValueError(f"{len(missing)} answer molecules without query spectra")
    cache = MERGE_BUILD / f"query_embeddings_t{tier}.npy"
    n = sum(len(queries[m]) for m in ids)
    if reuse and cache.exists():
        emb = np.load(cache)
        if len(emb) == n:
            log(f"tier {tier}: query embeddings read from {cache}")
            return queries, emb
    t0 = time.time()
    emb = scorer.embed([s for mid in ids for s in queries[mid]])
    timing["embed_queries_s"] = round(time.time() - t0, 1)
    MERGE_BUILD.mkdir(parents=True, exist_ok=True)
    np.save(cache, emb)
    log(f"tier {tier}: embedded {n:,} query spectra of {len(ids):,} molecules ({timing['embed_queries_s']} s)")
    return queries, emb


def ranker_side(scorer, tier: int, answers: pd.DataFrame, queries: dict, emb: np.ndarray, timing: dict, ppm: float = PPM_FORMULA,
                full: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None, dict]:
    """(window rows, per-molecule window facts, per-spectrum cosines, counts): the ranker's columns, which do not depend on
    the condition, on windows of `ppm` around the consensus mass. `full` adds the per-spectrum table and the
    window-coverage readings of experiment S2 (the base build); sweep A's variants skip them."""
    from ranker.data import adduct_polarity
    ids = list(answers["molecule_id"])
    specs_n = sum(len(queries[m]) for m in ids)
    t0 = time.time()
    answer_key = dict(zip(answers["molecule_id"], answers["molecule_key"]))
    win = {c: [] for c in ("molecule_id", "candidate_key", "window_index", "ranker_mean", "ranker_max", "ranker_rank")}
    spec = {c: [] for c in ("molecule_id", "spectrum_index", "candidate_key", "window_index", "cosine", "adduct", "polarity")}
    mol = {c: [] for c in ("molecule_id", "consensus_mass", "window_size", "margin", "answer_key_in_window")}
    s2 = {c: [] for c in ("molecule_id", "in_5ppm", "in_10ppm", "in_union", "size_5ppm", "size_10ppm", "size_union")}
    start = 0
    for mid in ids:
        q = queries[mid]
        n = len(q)
        e = emb[start:start + n]
        start += n
        m0 = consensus_mass(q)
        rows = scorer.window_rows(m0, ppm)
        keys = scorer.pool.keys[rows]
        sims = scorer.scores(e, keys)  # (n spectra, n candidates)
        k = len(keys)
        if k:
            mean, mx = sims.mean(axis=0), sims.max(axis=0)
            order = np.argsort(-mean, kind="stable")
            rank = np.empty(k, np.int64)
            rank[order] = np.arange(1, k + 1)
            margin = float(mean[order[0]] - mean[order[1]]) if k > 1 else float("nan")
            win["molecule_id"] += [mid] * k
            win["candidate_key"] += list(keys)
            win["window_index"] += list(range(k))
            win["ranker_mean"].append(mean)
            win["ranker_max"].append(mx)
            win["ranker_rank"].append(rank)
            if full:
                spec["molecule_id"] += [mid] * (n * k)
                spec["spectrum_index"].append(np.repeat(np.arange(n), k))
                spec["candidate_key"] += list(keys) * n
                spec["window_index"].append(np.tile(np.arange(k), n))
                spec["cosine"].append(sims.ravel())
                spec["adduct"] += [s["adduct"] for s in q for _ in range(k)]
                spec["polarity"] += [adduct_polarity(s["adduct"]) for s in q for _ in range(k)]
        else:
            margin = float("nan")
        key_set = set(keys)
        mol["molecule_id"].append(mid)
        mol["consensus_mass"].append(m0)
        mol["window_size"].append(k)
        mol["margin"].append(margin)
        mol["answer_key_in_window"].append(answer_key[mid] in key_set)
        if not full:
            continue
        # S2: the same consensus mass at 10 ppm, and the union of one 5 ppm window per query spectrum's own neutral mass
        wide = set(scorer.window(m0, PPM_WIDE))
        union = set()
        for s in q:
            union.update(scorer.window(neutral_mass(s["precursor"], s["adduct"]), PPM_FORMULA))
        s2["molecule_id"].append(mid)
        s2["in_5ppm"].append(answer_key[mid] in key_set)
        s2["in_10ppm"].append(answer_key[mid] in wide)
        s2["in_union"].append(answer_key[mid] in union)
        s2["size_5ppm"].append(k)
        s2["size_10ppm"].append(len(wide))
        s2["size_union"].append(len(union))
    cat = lambda v: np.concatenate(v) if v else np.zeros(0)  # noqa: E731
    windows = pd.DataFrame({"molecule_id": win["molecule_id"], "candidate_key": win["candidate_key"], "window_index": np.asarray(win["window_index"], np.int64),
                            "ranker_mean": cat(win["ranker_mean"]).astype(np.float32), "ranker_max": cat(win["ranker_max"]).astype(np.float32),
                            "ranker_rank": cat(win["ranker_rank"]).astype(np.int64)})
    spectra = None if not full else pd.DataFrame({"molecule_id": spec["molecule_id"], "spectrum_index": cat(spec["spectrum_index"]).astype(np.int64), "candidate_key": spec["candidate_key"],
                            "window_index": cat(spec["window_index"]).astype(np.int64), "cosine": cat(spec["cosine"]).astype(np.float32),
                            "adduct": spec["adduct"], "polarity": spec["polarity"]})
    molecules = pd.DataFrame(mol)
    timing["ranker_windows_s"] = round(time.time() - t0, 1)
    log(f"tier {tier}: {len(windows):,} window rows at {ppm} ppm" + (f", {len(spectra):,} per-spectrum rows" if full else "") + f" ({timing['ranker_windows_s']} s)")
    counts = {"molecules": len(ids), "spectra": specs_n, "ranker_ppm": ppm, "window_rows": int(len(windows)), "empty_windows": int((molecules["window_size"] == 0).sum()),
              "windows_of_one": int((molecules["window_size"] == 1).sum()), "answer_key_in_window": int(molecules["answer_key_in_window"].sum())}
    if full:
        counts["s2_window_coverage"] = s2_summary(pd.DataFrame(s2).merge(answers[["molecule_id", "slice"]], on="molecule_id"))
    return windows, molecules, spectra, counts


def s2_summary(s2: pd.DataFrame) -> dict:
    """Experiment S2: the answer's key in its window at 5 ppm, at 10 ppm and in the union of the per-spectrum 5 ppm windows,
    with the window sizes, per tier and per slice."""
    def one(g: pd.DataFrame) -> dict:
        out = {"n": int(len(g))}
        for w in ("5ppm", "10ppm", "union"):
            size = g[f"size_{w}"].to_numpy()
            out[w] = {"answer_in_window": int(g[f"in_{w}"].sum()), "share": round(float(g[f"in_{w}"].mean()), 4), "window_size_mean": round(float(size.mean()), 1),
                      "window_size_median": float(np.median(size)), "window_size_p90": float(np.percentile(size, 90)), "empty": int((size == 0).sum())}
        out["gained_by_10ppm"] = int((g["in_10ppm"] & ~g["in_5ppm"]).sum())
        out["gained_by_union"] = int((g["in_union"] & ~g["in_5ppm"]).sum())
        out["lost_by_union"] = int((~g["in_union"] & g["in_5ppm"]).sum())
        return out
    return {"overall": one(s2), "by_slice": {s: one(g) for s, g in s2.groupby("slice", sort=True)}}


def library_side(lib: Library, lib_queries: dict, ids: list[str], tier: int, condition: str, in_pool: set, ppm: float = PPM_LIBRARY) -> tuple[pd.DataFrame, dict]:
    """The library hits of every molecule under `condition`, as predict.methods.rank finds them: per candidate key the
    best exact cosine (0 when no row passes the bound), the number of query spectra with a visible same-adduct row within
    `ppm` (`rank`'s count), the number whose best cosine is above 0, and the sum over those spectra of each one's best
    cosine (`sum_cosine`, for sweep B's mean). Keys outside the tier-A pool are left out (the anchors' guesses drop them
    too) and counted; the confident count including them is kept for the sanity check."""
    visible = library_mask(lib.molecule_key, lib.observation_key, tier, condition)
    index = lib.index(visible)
    out = {c: [] for c in ("molecule_id", "candidate_key", "best_cosine", "sum_cosine", "n_spectra_rows", "n_spectra_matching")}
    not_in_pool, conf_all = 0, 0
    for mid in ids:
        count, best, matching, total = defaultdict(int), defaultdict(float), defaultdict(int), defaultdict(float)
        for a, mz, qv, qn, (qm, qi) in lib_queries[mid]:
            rows = Library.window(index, a, mz, ppm)
            if len(rows) == 0:
                continue
            sims = similarities(lib, rows, qv, qn, qm, qi)
            spec_best: dict[str, float] = {}
            for r, c in zip(rows, sims):
                k = lib.molecule_key[r]
                if c > spec_best.get(k, -1.0):
                    spec_best[k] = float(c)
            for k, c in spec_best.items():
                count[k] += 1
                total[k] += c
                if c > best[k]:
                    best[k] = c
                if c > 0:
                    matching[k] += 1
        if best and max(best.values()) >= 0.7:
            conf_all += 1
        for k in count:
            if k not in in_pool:
                not_in_pool += 1
                continue
            out["molecule_id"].append(mid)
            out["candidate_key"].append(k)
            out["best_cosine"].append(best[k])
            out["sum_cosine"].append(total[k])
            out["n_spectra_rows"].append(count[k])
            out["n_spectra_matching"].append(matching[k])
    hits = pd.DataFrame(out).astype({"best_cosine": np.float64, "sum_cosine": np.float64, "n_spectra_rows": np.int64, "n_spectra_matching": np.int64})
    hits = hits.sort_values(["molecule_id", "best_cosine", "candidate_key"], ascending=[True, False, True], kind="stable")
    hits["lib_rank"] = hits.groupby("molecule_id", sort=False).cumcount() + 1  # by best cosine, ties by key (rank's by_cosine)
    return hits, {"visible_rows": int(visible.sum()), "hits_not_in_pool": not_in_pool, "confident_0.7_including_keys_outside_pool": conf_all}


def answer_sets(answers: pd.DataFrame, kc: dict) -> dict:
    """molecule_id -> the set of (metric key, composition) of its accepted structures (the scorer's rule)."""
    out = {}
    for mid, smi in zip(answers["molecule_id"], answers["smiles"]):
        acc = {kc[s] for s in split_guesses(smi) if kc[s][0] is not None}
        if not acc:
            raise ValueError(f"answer {mid!r} has no parseable structure")
        out[mid] = acc
    return out


def variant_name(ranker_ppm: float, library_ppm: float) -> str:
    return f"w{ranker_ppm:g}_l{library_ppm:g}"


def build_tier(tier: int, scorer, lib: Library, processes: int, ranker_ppm: float = PPM_FORMULA, library_ppm: float = PPM_LIBRARY, base: bool = True) -> dict:
    """The tables of one tier. `base`: the section-3 build (5 ppm ranker windows, 10 ppm library windows, the per-spectrum
    table, S2), written to features_t{tier}.parquet; otherwise a sweep-A variant at the given tolerances, written to
    features_t{tier}_{variant_name}.parquet from the saved query embeddings."""
    from ranker.score import visible_library_keys
    timing: dict = {}
    t_tier = time.time()
    answers = pd.read_parquet(BENCH_BUILD / f"tier{tier}_answers.parquet")
    answers["molecule_id"] = answers["molecule_id"].astype(str)
    ids = list(answers["molecule_id"])
    queries, emb = query_embeddings(scorer, tier, answers, timing, reuse=not base)
    windows, molecules, spectra, counts = ranker_side(scorer, tier, answers, queries, emb, timing, ranker_ppm, full=base)
    counts["library_ppm"] = library_ppm
    t0 = time.time()
    lib_queries = queries_from_parquet(BENCH_BUILD / f"tier{tier}_queries.parquet")
    n_query = dict(zip(answers["molecule_id"], answers["n_query_spectra"]))
    for mid in ids:  # the two loaders read the same file in the same order: spectrum j is the same spectrum on both sides
        a, b = lib_queries[mid], queries[mid]
        if len(a) != len(b) or len(a) != n_query[mid] or any(x[0] != y["adduct"] or abs(x[1] - y["precursor"]) > 1e-9 for x, y in zip(a, b)):
            raise ValueError(f"{mid}: the two query loaders disagree")
    timing["library_queries_s"] = round(time.time() - t0, 1)
    in_pool = set(scorer.pool.keys)
    per_condition, counts["conditions"] = [], {}
    mol_cols = molecules[["molecule_id", "window_size", "margin"]]
    meta = answers[["molecule_id"] + ANSWER_COLUMNS]
    for cond in CONDITIONS:
        t0 = time.time()
        hits, info = library_side(lib, lib_queries, ids, tier, cond, in_pool, library_ppm)
        visible_keys = visible_library_keys(tier, cond, COMBINED, RANKER_BUILD, log)
        f = windows.merge(hits, on=["molecule_id", "candidate_key"], how="outer", indicator=True)
        f["in_window"] = f["_merge"].isin(["both", "left_only"])
        f["is_library_hit"] = f["_merge"].isin(["both", "right_only"])
        f = f.drop(columns="_merge")
        f["condition"] = cond
        f["best_cosine"] = f["best_cosine"].fillna(0.0)
        f["sum_cosine"] = f["sum_cosine"].fillna(0.0)
        for c in ("n_spectra_rows", "n_spectra_matching", "lib_rank", "ranker_rank"):
            f[c] = f[c].fillna(0).astype(np.int64)
        f["window_index"] = f["window_index"].fillna(-1).astype(np.int64)
        f["library_visible"] = f["candidate_key"].isin(visible_keys)
        f = f.merge(mol_cols, on="molecule_id", how="left").merge(meta, on="molecule_id", how="left")
        per_condition.append(f)
        secs = round(time.time() - t0, 1)
        timing[f"library_{cond}_s"] = secs
        h = f[f["is_library_hit"]]
        best_per_mol = h.groupby("molecule_id")["best_cosine"].max()
        counts["conditions"][cond] = {"rows": int(len(f)), "library_hits": int(len(h)), "hits_in_window": int((h["in_window"]).sum()),
                                      "molecules_with_hit": int(h["molecule_id"].nunique()), "confident_0.7": int((best_per_mol >= 0.7).sum()),
                                      "window_rows_library_visible": int((f["in_window"] & f["library_visible"]).sum()), **info}
        log(f"tier {tier} {cond}: {len(h):,} library hits ({counts['conditions'][cond]['molecules_with_hit']:,} molecules, "
            f"{counts['conditions'][cond]['confident_0.7']:,} at or above 0.7), {len(f):,} rows ({secs} s)")
    feats = pd.concat(per_condition, ignore_index=True)
    # candidate SMILES from the pool; keys and compositions by the scorer's rule
    t0 = time.time()
    feats["candidate_smiles"] = feats["candidate_key"].map(scorer.smiles_of)
    if feats["candidate_smiles"].isna().any():
        raise ValueError("a candidate without a pool SMILES")
    answer_smiles = [s for smi in answers["smiles"] for s in split_guesses(smi)]
    kc = keys_and_compositions(list(feats["candidate_smiles"].unique()) + answer_smiles, processes)
    acc = answer_sets(answers, kc)
    cand_kc = feats["candidate_smiles"].map(kc)
    feats["candidate_metric_key"] = [v[0] for v in cand_kc]
    feats["composition"] = [v[1] for v in cand_kc]
    feats["is_answer"] = [(k is not None) and ((k, c) in acc[m]) for m, k, c in zip(feats["molecule_id"], feats["candidate_metric_key"], feats["composition"])]
    timing["keys_and_compositions_s"] = round(time.time() - t0, 1)
    aiw = set(feats.loc[feats["in_window"] & feats["is_answer"], "molecule_id"])
    feats["answer_in_window"] = feats["molecule_id"].isin(aiw)
    feats["answer_key_in_window"] = feats["molecule_id"].map(dict(zip(molecules["molecule_id"], molecules["answer_key_in_window"])))
    counts["answer_in_window_scorer"] = len(aiw)
    counts["answer_in_window_note"] = ("answer_in_window: the window holds a candidate the scorer accepts (is_answer); answer_key_in_window: the answer's pool key "
                                       "is in the window (ranker.score's count)")
    counts["answers_not_in_any_row"] = {c: int(len(ids) - feats[(feats["condition"] == c) & feats["is_answer"]]["molecule_id"].nunique()) for c in CONDITIONS}
    counts["unparsed_candidates"] = int(feats["candidate_metric_key"].isna().sum())
    counts["candidate_key_differs_from_metric_key"] = int((feats["candidate_metric_key"].notna() & (feats["candidate_metric_key"] != feats["candidate_key"])).sum())
    order = ["condition", "molecule_id", "candidate_key", "candidate_smiles", "in_window", "is_library_hit", "library_visible", "best_cosine", "sum_cosine",
             "n_spectra_rows", "n_spectra_matching", "lib_rank", "ranker_mean", "ranker_max", "ranker_rank", "window_index", "window_size", "margin", "is_answer",
             "composition", "candidate_metric_key", *ANSWER_COLUMNS, "answer_in_window", "answer_key_in_window"]
    feats = feats[order].sort_values(["condition", "molecule_id", "candidate_key"], kind="stable").reset_index(drop=True)
    t0 = time.time()
    MERGE_BUILD.mkdir(parents=True, exist_ok=True)
    path = features_path(tier) if base else MERGE_BUILD / f"features_t{tier}_{variant_name(ranker_ppm, library_ppm)}.parquet"
    feats.to_parquet(path, index=False)
    if base:
        spectra.to_parquet(spectrum_scores_path(tier), index=False)
        counts["spectrum_score_rows"] = int(len(spectra))
    timing["write_s"] = round(time.time() - t0, 1)
    timing["tier_total_s"] = round(time.time() - t_tier, 1)
    counts["features_rows"] = int(len(feats))
    counts["timing_s"] = timing
    log(f"tier {tier}: wrote {path} ({len(feats):,} rows); tier total {timing['tier_total_s']} s")
    return counts


def anchor_confident(lib: Library, tier: int, condition: str, pool_path) -> dict[str, bool]:
    """An independent count of the molecules whose best library cosine reaches the router's threshold: the anchors' own
    code (predict.methods.rank) returns the very `cosine_padded` list as `router` exactly when it is confident."""
    from predict.methods import Pool, rank
    pool = Pool.read(pool_path)
    queries = queries_from_parquet(BENCH_BUILD / f"tier{tier}_queries.parquet")
    index = lib.index(library_mask(lib.molecule_key, lib.observation_key, tier, condition))
    rng = np.random.default_rng(0)
    out = {}
    for mid, specs in queries.items():
        lists = rank(specs, lib, index, pool, {}, set(), rng)
        out[mid] = lists["router"] is lists["cosine_padded"]
    return out


def estimate_excess(tier: int, condition: str, table_confident: set, hits: dict) -> dict:
    """The estimate's confident flag (scripts/merge_estimate.py: the cosine_library list is not the fallback and the
    cosine_padded and router submissions coincide), read from the same submission files it read, against the table's
    count; the molecules it flags beyond the table's split by why the two submissions coincide without a confident hit:
    the formula window of the pool those submissions used is empty, or holds only library hits, or neither (then the
    formula window's random order put the hits first by chance)."""
    from predict.methods import Pool
    sub_dir = BENCH_BUILD / "submissions"
    read = lambda m: pd.read_csv(sub_dir / f"{m}_t{tier}_{condition}.csv", dtype=str).set_index("molecule_id")["smiles"]  # noqa: E731
    lib_s, pad, rou = read("cosine_library"), read("cosine_padded"), read("router")
    ids = lib_s.index
    flag = (lib_s != "C") & (pad.reindex(ids) == rou.reindex(ids))
    est = set(ids[flag.to_numpy()])
    pool = Pool.read(ROOT / "build" / "benchmark" / "pool.parquet")  # the base pool: the unsuffixed submissions were made on it
    queries = queries_from_parquet(BENCH_BUILD / f"tier{tier}_queries.parquet")
    kinds = {"base_pool_window_empty": 0, "base_pool_window_only_library_hits": 0, "random_order_coincidence": 0}
    for mid in sorted(est - table_confident):
        m0 = float(np.median([neutral_mass(mz, a) for a, mz, *_ in queries[mid]]))
        w = set(pool.window(m0))
        kinds["base_pool_window_empty" if not w else "base_pool_window_only_library_hits" if w <= hits.get(mid, set()) else "random_order_coincidence"] += 1
    return {"estimate_flags": len(est), "table": len(table_confident), "table_subset_of_estimate": table_confident <= est,
            "estimate_only": len(est - table_confident), "table_only": len(table_confident - est), "estimate_only_by_cause": kinds}


def sanity_checks(tiers, independent: bool = True) -> dict:
    """Section 3's checks on the written tables: the ranker alone against its record, the answers in their windows, the
    confident count against results/merge/estimate.json (with an independent count by the anchors' code and the
    decomposition of any difference), and the 0.7 cutoff against the estimate's gate."""
    from benchmark.merge_experiments import load_tier, rule_order, mrr_of
    est = json.loads((RESULTS / "estimate.json").read_text())["gate_preview"]
    final30 = json.loads((ROOT / "results" / "ranker" / "final30.json").read_text())["benchmark"]
    lib = Library(COMBINED) if independent else None
    out = {}
    for tier in tiers:
        data = load_tier(tier)
        rec = final30[f"t{tier}_class2_mean"]
        r0 = mrr_of(data["class2"], rule_order(data["class2"], "R0"))
        recorded_per = pd.read_csv(ROOT / "results" / "benchmark" / f"ranker_final30_mean@poolA_t{tier}_class2.per_molecule.csv", dtype={"molecule_id": str})
        rr_table = pd.Series(r0["rr"], index=data["class2"]["molecule_ids"])
        differ = int((np.abs(rr_table.reindex(recorded_per["molecule_id"]).to_numpy() - recorded_per["rr"].to_numpy()) > 1e-9).sum())
        expected_aiw = {1: 2284, 2: 2950}[tier]
        aiw = int(data["class2"]["answer_key_in_window"].sum())
        t = {"ranker_alone": {"table": round(r0["mrr"], 4), "recorded": round(rec["mrr"], 4), "difference": round(r0["mrr"] - rec["mrr"], 4),
                              "rule": "within 0.002", "pass": abs(r0["mrr"] - rec["mrr"]) <= 0.002, "molecules_whose_rr_differs_from_the_record": differ},
             "answer_in_window": {"table_key": aiw, "table_scorer": int(data["class2"]["answer_in_window_scorer"].sum()), "expected": expected_aiw, "pass": aiw == expected_aiw},
             "confident_0.7": {}, "cutoff_0.7_vs_estimate": {}}
        feats = pd.read_parquet(features_path(tier), columns=["condition", "molecule_id", "candidate_key", "is_library_hit", "best_cosine"])
        for cond in CONDITIONS:
            d = data[cond]
            conf_ids = set(d["molecule_ids"][d["mol_confident"]])
            conf = len(conf_ids)
            e = est[f"t{tier}_{cond}"]
            exact = cond in ("class1", "class2")
            row = {"table": conf, "estimate": e["confident_0.7"], "difference": conf - e["confident_0.7"],
                   "rule": "exact" if exact else "within a few molecules", "pass": (conf == e["confident_0.7"]) if exact else abs(conf - e["confident_0.7"]) <= 10}
            h = feats[(feats["condition"] == cond) & feats["is_library_hit"]]
            hits = {m: set(g) for m, g in h.groupby("molecule_id")["candidate_key"]}
            row["decomposition"] = estimate_excess(tier, cond, conf_ids, hits)
            if independent:
                t0 = time.time()
                anchor = anchor_confident(lib, tier, cond, RANKER_BUILD / "pool_A.parquet")
                anchor_ids = {m for m, v in anchor.items() if v}
                row["anchor_code_count"] = {"count": len(anchor_ids), "equals_table": anchor_ids == conf_ids, "seconds": round(time.time() - t0, 1),
                                            "note": "predict.methods.rank on the tier-A pool: router is the cosine_padded list exactly when the best cosine reaches 0.7"}
            t["confident_0.7"][cond] = row
            r1 = mrr_of(d, rule_order(d, "R1", c=0.7))
            ref = e["mrr"]["library_when_confident_else_ranker"]
            t["cutoff_0.7_vs_estimate"][cond] = {"table_R1_0.7": round(r1["mrr"], 4), "estimate": ref, "difference": round(r1["mrr"] - ref, 4), "pass": r1["mrr"] >= ref - 0.0005}
            log(f"tier {tier} {cond}: confident {conf} (estimate {e['confident_0.7']}; anchors' code {row.get('anchor_code_count', {}).get('count')}); "
                f"estimate-only {row['decomposition']['estimate_only']} {row['decomposition']['estimate_only_by_cause']}; R1@0.7 {r1['mrr']:.4f} vs {ref}")
        out[f"t{tier}"] = t
        log(f"tier {tier} sanity: ranker alone {t['ranker_alone']['table']} against {t['ranker_alone']['recorded']} ({differ} molecules differ); "
            f"answers in window {aiw} against {expected_aiw}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tiers", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--sanity-only", action="store_true", help="rerun the sanity checks on the written tables")
    ap.add_argument("--no-sanity", action="store_true", help="build the tables without running the sanity checks")
    ap.add_argument("--variants", nargs="+", default=None, metavar="RANKER_PPM:LIBRARY_PPM",
                    help="sweep A: build only these tolerance variants (e.g. 3:10 7.5:10 10:10 5:5 5:20) from the saved query embeddings")
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    counts = json.loads(COUNTS.read_text()) if COUNTS.exists() else {}
    if args.variants:
        from predict.ranker import RankerScorer
        scorer = RankerScorer(CHECKPOINT, EMBEDDINGS, POOL, "A", "cpu", RANKER_BUILD, log)
        lib = Library(COMBINED)
        for v in args.variants:
            r, l = (float(x) for x in v.split(":"))
            for tier in args.tiers:
                counts.setdefault("sweep_a_variants", {}).setdefault(variant_name(r, l), {})[f"t{tier}"] = build_tier(tier, scorer, lib, args.processes, r, l, base=False)
                COUNTS.write_text(json.dumps(counts, indent=1) + "\n")
        return
    if not args.sanity_only:
        from predict.ranker import RankerScorer
        t0 = time.time()
        log(f"loading the ranker ({CHECKPOINT}) on the CPU")
        scorer = RankerScorer(CHECKPOINT, EMBEDDINGS, POOL, "A", "cpu", RANKER_BUILD, log)
        lib = Library(COMBINED)
        setup = round(time.time() - t0, 1)
        log(f"ranker, embeddings, tier-A pool ({scorer.pool.n:,} rows, {int(scorer.has_embedding.sum()):,} with an embedding) and library ({lib.n:,} rows) loaded ({setup} s)")
        counts.update({"checkpoint": str(CHECKPOINT.relative_to(ROOT)), "embeddings": str(EMBEDDINGS.relative_to(ROOT)), "pool": "build/ranker/pool_A.parquet (tier A)",
                       "device": "cpu", "pool_rows": scorer.pool.n, "pool_rows_with_embedding": int(scorer.has_embedding.sum()), "setup_s": setup})
        for tier in args.tiers:
            counts[f"t{tier}"] = build_tier(tier, scorer, lib, args.processes)
            COUNTS.write_text(json.dumps(counts, indent=1) + "\n")
    if not args.no_sanity:
        t0 = time.time()
        counts.setdefault("sanity", {}).update(sanity_checks(args.tiers))
        counts["sanity_s"] = round(time.time() - t0, 1)
    COUNTS.write_text(json.dumps(counts, indent=1) + "\n")
    log(f"written to {COUNTS}")


if __name__ == "__main__":
    main()
