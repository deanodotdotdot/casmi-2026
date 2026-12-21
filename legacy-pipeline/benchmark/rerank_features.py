"""The re-ranker's feature tables (docs/merges/merge_reranker.md, section 2): per tier, per condition (class1, class1_k1,
class1_k3, class1_k10, class2) and per molecule, the first 100 keys of S4's order (merge_prior) with their feature
vectors (predict.rerank.features, the function the method merge_rerank calls) and `is_answer` by the scorer's rule.

  .venv/bin/python -I benchmark/rerank_features.py [--tiers 1 2] [--processes 14]

The rows are made by the method's own code, as benchmark/baselines.py runs it: the ranker's side of merge_prior
(predict.merge.MergeRanker: tier A within 10 ppm from the precomputed embeddings, tier B within 5 ppm through the windowed
reader with the tier-B fingerprint caches, z + 0.15 pop) with the re-ranker's detail and 150 kept window candidates,
the library hits of the condition's visible library (predict.merge.library_hits), S4's order read to 100
(predict.rerank.top_keys), the fragment check (predict/fragments.py, its mass lists cached under
build/merge/fragments/), the scorer's keys of the candidates' SMILES (benchmark.scorer.keys_and_compositions). Not a
feature but kept for the ablation: `library_visible`, the candidate has visible library spectra under the condition
(the set of ranker.score.visible_library_keys, taken from the condition's mask).

The re-tiered rows (tier 1, class 2, the 346 molecules that would be tier B on the hidden test,
benchmark/merge_features_ab.py's would_be): the same with the molecule's accepted answers moved out of tier A (the rows
flagged retier_b in build/merge/windows_t1_AB.parquet): they join the tier-B window when they lie within its 5 ppm, their
score times 0.6, and leave the list otherwise, as benchmark/merge_tierb.py reads them (MergeRanker's `retier`).

Writes build/merge/rerank_t{tier}.parquet, build/merge/rerank_t1_retier.parquet and results/merge/rerank_features.json
(the counts, the seconds, the fragment check's cost per candidate, and the check that the tables' S4 reproduces the
end-to-end merge_prior@poolAB molecule by molecule).

The regrouped tables (rankers/regroup.py; results/rankers/regroup/README.md), built only with `--retier-all`:

  .venv/bin/python -I benchmark/rerank_features.py --tiers 2 --retier-all keep resample --processes 4

re-tier every molecule of the tier, not only the would-be-B ones: each molecule's accepted answer rows of
build/merge/windows_t{tier}_AB.parquet (is_answer | is_answer_key, the tier-A ones; rankers.regroup.retier_all_map) go
through the same MergeRanker `retier` (class 2 only). `keep` leaves the pool's counts as they are; `resample` gives the
retiered keys the counts of one seeded random tier-B candidate of the molecule's 5 ppm window before S4 orders it
(rankers.regroup.ResampleRanker). Writes build/merge/rerank_t{tier}_retier_{variant}.parquet (never over an existing
file) and the record results/rankers/regroup/tables.json; nothing else under build/ is written (the shared fingerprint,
fragment and metric-key caches are read only; what they lack goes to build/rankers/regroup/), and neither the plain
tables nor tier 1's retier table are rebuilt.

Tier 1's resample table (branch rankers-regroup2; results/rankers/regroup2/README.md), built only with `--retier-t1`:

  .venv/bin/python -I benchmark/rerank_features.py --retier-t1 resample --processes 4

builds tier 1's would-be-B molecules through the real retier path exactly as rerank_t1_retier.parquet is built (the
retier_b rows of build/merge/windows_t1_AB.parquet; rankers.regroup.t1_retier_map) plus the resample override of the
retiered answers' counts (rankers.regroup.ResampleRanker: the donor rule and seed of tier 2's tables), to
build/merge/rerank_t1_retier_resample.parquet (never over an existing file), with the record
results/rankers/regroup2/tables.json. `--retier-t1 keep --out-dir <dir>` builds the kept table the same way into `dir`
(the path's check against rerank_t1_retier.parquet). The shared caches are read only (the query embeddings too:
rankers.regroup.read_only_query_embeddings); what they lack goes to build/rankers/regroup2/, the table's metric keys the
shared file lacks included (rankers.regroup.write_metric_keys). The record's coverage is over the dev set only: the
final slice's answers are not read (rankers.regroup.compare_t1_tables).

Another candidate scope (rankers/scope.py; results/rankers/scope/README.md), with `--top N`:

  .venv/bin/python -I benchmark/rerank_features.py --tiers 1 2 --top 300 --processes 12             # rerank_t{1,2}_top300 and rerank_t1_retier_top300
  .venv/bin/python -I benchmark/rerank_features.py --tiers 2 --top 300 --retier-all resample --processes 12   # rerank_t2_retier_resample_top300

S4's first N keys (N + 50 window candidates kept, the fill below N + 50, as 150 for 100), written with the suffix _top<N>
(never over an existing file), the record in results/rankers/scope/tables.json; the shared caches are read only (the
fragment masses and the metric keys through rankers.scope's caches under build/rankers/scope/, the tier-B fingerprints
through rankers.scope.ScopeFingerprints). `--top 0` reads the whole list but the fill (every window candidate, the fill
only for windows below 550 candidates, where TOP 500 has it), for the coverage measurement. `--molecules <file>`
restricts the molecules, `--conditions` the conditions, and `--positions-only` writes the order, the labels and the
candidates' provenance (window, fill or library hit; tier; mass error) without the fragment check and the features, to
--out-dir (rankers/scope.py measure). Every build records each condition's seconds by stage (the visible mask, its
index, the library hits, S4's orders).

Another ranker checkpoint (results/rankers/b75/README.md), with `--checkpoint CKPT --pool-embeddings STEM --tag TAG` (the
three together, with `--top`):

  .venv/bin/python -I benchmark/rerank_features.py --tiers 1 --top 300 --checkpoint build/ranker/checkpoints/final30B75/best.pt \
      --pool-embeddings build/ranker/pool_A_embeddings_final30B75 --tag b75 --processes 12      # rerank_t1_top300_b75, rerank_t1_retier_top300_b75

builds the same tables (the plain ones, tier 1's re-tiered one, `--t1-resample` and `--retier-all` alike) with that
checkpoint's scores: the query spectra embedded by CKPT (cached in build/rankers/TAG/query_embeddings_t{tier}.npy,
benchmark.baselines.query_embeddings_path), the tier-A candidates' structure embeddings from STEM (its digest must be
CKPT's structure encoder's) and the tier-B ones embedded by CKPT. Every output takes the suffix _TAG after the scope's
(build/merge/rerank_<table>_top<N>_TAG.parquet, never over a file), the record goes to results/rankers/TAG/tables.json, and
the caches the scope's build writes under build/rankers/scope/ go under build/rankers/TAG/ instead (rankers.scope.use_tag:
the fragment masses seeded from the scope's, the metric keys, the tier-B fingerprints); the shared caches and the
scope's are read only. The re-tier maps and the resample donors come from the same windows_t{tier}_AB.parquet and the
same rule and seed as the untagged tables. Tier 1's answer counts in the record are over the dev set only (the final
slice's answers are not read), and the check against the end-to-end merge_prior (final30's S4) is not made.

Another window order (results/rankers/formula/README.md), with `--formula-weight W [--formula-score S] --tag TAG` (with
`--top`, without `--checkpoint`): the same tables with merge_rerank's side given the formula order {"weight": W, "score":
S} (predict/merge.py step 6c: S4's order score plus W times the z of each row's formula score over the main window); the
tag names the tables and the caches under build/rankers/TAG/ as for another ranker (rankers.scope.use_tag), the ranker
and everything else unchanged. With `--positions-only` the rows also carry `order_score` (the window's order score as the
side ordered it; the fill window's for a fill row), `hit_mean` (the library hit's mean cosine, NaN for a non-hit) and,
for a side with a formula order, the main window's formula evidence per row (`formula_explained`, `formula_precision`,
`formula_llr`, `formula_group`, `formula_z`, `formula_id`: the row's formula in the window, -1 none; NaN for a fill or hit row): with weight 0 the order is S4's and the tables
hold what the formula order needs to be recomputed at any weight (rankers/formula/phase1.py).

Tier C (results/rankers/tierc/README.md), with `--tier-c TABLE [--tier-c-factor F] --tag TAG` (with `--top`, without
`--checkpoint` or `--formula-weight`): the same tables with merge_rerank's side given a tier-C table (predict/merge.py step
4b: its rows within 5 ppm join the main window at factor F), and the class-3 condition among `--conditions` (the plain
table only): its library mask hides every spectrum of the tier's molecules, its order and hits forbid the tier's
molecules and their pool aliases (benchmark.conditions.hidden_candidate_keys), and its side is prepared again with the
tier-C rows whose pool row is hidden kept (predict.merge.TierC's twins; under the other conditions every twin drops). The
caches go under build/rankers/TAG/ as for another ranker (rankers.scope.use_tag); each condition's tier-C rows per
molecule's main window are written to build/rankers/TAG/tier_c_rows_<table>.parquet (the read's no-drift check).
"""
from __future__ import annotations

import os
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from benchmark import BUILD as BENCH_BUILD, COMBINED, RESULTS as BENCH_RESULTS, ROOT  # noqa: E402
from benchmark.conditions import library_mask  # noqa: E402

MERGE_BUILD = ROOT / "build" / "merge"
BUILD_RANKERS = ROOT / "build" / "rankers"
FRAGMENTS = MERGE_BUILD / "fragments"
RESULTS = ROOT / "results" / "merge"
OUT_JSON = RESULTS / "rerank_features.json"
CONDITIONS = ("class1", "class1_k1", "class1_k3", "class1_k10", "class2")
TOP25 = 25
S4_LABEL = "merge_prior@poolAB"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def table_path(tier: int, retier: bool = False, variant: str | None = None, top: int | None = None, tag: str | None = None) -> Path:
    from rankers.common import tag_suffix, top_suffix
    sfx = top_suffix(top) + tag_suffix(tag)  # "" for the scope of before (rankers/scope.py) and final30's tables
    if variant is not None:  # a regrouped table (rankers.common.table_name)
        return MERGE_BUILD / f"rerank_t{tier}_retier_{variant}{sfx}.parquet"
    return MERGE_BUILD / (f"rerank_t{tier}_retier{sfx}.parquet" if retier else f"rerank_t{tier}{sfx}.parquet")


def provenance_rows(side, tops: dict, hits_of: dict, condition: str, visible: set | None) -> dict:
    """The --positions-only table's columns for one condition: the keys in S4's order, where each comes from (the main
    window, the fill window only, or a library hit outside both), its tier and its pool mass (NaN for a hit outside the
    windows)."""
    cols = {"condition": [], "molecule_id": [], "candidate_key": [], "position": [], "library_visible": [], "source": [], "tier_b": [], "mass": [],
            "window_size": [], "order_score": [], "hit_mean": []}
    fcols = ("formula_explained", "formula_precision", "formula_llr", "formula_group", "formula_z", "formula_id")
    with_formula = any(side.window[m].detail is not None and "formula" in side.window[m].detail for m in tops if tops[m])
    if with_formula:
        cols.update({c: [] for c in fcols})
    for mid, keys in tops.items():
        if not keys:
            continue
        w, f = side.window[mid], side.fill.get(mid)
        hits = hits_of.get(mid) or {}
        iw = {k: i for i, k in enumerate(w.keys)}
        jf = {k: i for i, k in enumerate(f.keys)} if f is not None else {}
        fd = w.detail.get("formula") if with_formula else None
        for j, k in enumerate(keys):
            fv = (np.nan,) * len(fcols)
            if k in iw:
                i = iw[k]
                src, tb, ms, osc = "window", w.tiers[i] == "B", w.detail["mass"][i], w.scores[i]
                if fd is not None:
                    fv = (*fd["scores"][i], fd["group"][i], fd["z"][i], fd["index"][i])
            elif k in jf:
                src, tb, ms, osc = "fill", f.tiers[jf[k]] == "B", f.detail["mass"][jf[k]], f.scores[jf[k]]
            else:
                src, tb, ms, osc = "hit", False, np.nan, np.nan
            cols["condition"].append(condition)
            cols["molecule_id"].append(mid)
            cols["candidate_key"].append(k)
            cols["position"].append(j + 1)
            cols["library_visible"].append(k in visible if visible is not None else False)
            cols["source"].append(src)
            cols["tier_b"].append(bool(tb))
            cols["mass"].append(float(ms))
            cols["window_size"].append(w.size)
            cols["order_score"].append(float(osc))
            cols["hit_mean"].append(float(hits[k].mean) if k in hits else np.nan)
            if with_formula:
                for c, v in zip(fcols, fv):
                    cols[c].append(float(v))
    return cols


def whole_limit(side, mid: str, hits: dict | None) -> int:
    """--top 0: the list's length without the fill when the molecule has none (merge_list would otherwise ask the
    missing fill for more), every key otherwise."""
    if side.fill.get(mid) is not None:
        return 10 ** 9
    return len(set(side.window[mid].keys) | set(hits or ()))


def rows_of(side, contexts: dict, tops: dict, hits_of: dict, frag: dict, counts, params: dict, cfg: dict, condition: str, visible: set | None,
            counts_of=None) -> dict:
    """The table's columns for one condition: the keys in S4's order with their features (predict.rerank.features);
    `counts_of(molecule_id)`, when given, the counts a molecule's features read (the resample override)."""
    from predict.rerank import FEATURES, features
    mats, cols = [], {"condition": [], "molecule_id": [], "candidate_key": [], "position": [], "library_visible": []}
    for mid, keys in tops.items():
        if not keys:
            continue
        mats.append(features(side, contexts[mid], keys, hits_of.get(mid), frag[mid], counts if counts_of is None else counts_of(mid), params, cfg))
        n = len(keys)
        cols["condition"] += [condition] * n
        cols["molecule_id"] += [mid] * n
        cols["candidate_key"] += list(keys)
        cols["position"].append(np.arange(1, n + 1))
        cols["library_visible"] += [k in visible for k in keys] if visible is not None else [False] * n
    X = np.vstack(mats) if mats else np.zeros((0, len(FEATURES)))
    out = {k: (np.concatenate(v) if k == "position" else v) for k, v in cols.items()}
    out.update({f: X[:, i] for i, f in enumerate(FEATURES)})
    return out


def label(df: pd.DataFrame, side, tier: int, processes: int, keys_and_compositions=None) -> pd.DataFrame:
    """is_answer by the scorer's rule (the candidate's metric key and heavy-atom composition among the answer's
    accepted structures), and the candidate's composition. `keys_and_compositions`: the scorer's function by default
    (its disk cache written), rankers.regroup's for the regrouped tables (the shared cache read only)."""
    from benchmark.merge_features import answer_sets
    from benchmark.scorer import split_guesses
    if keys_and_compositions is None:
        from benchmark.scorer import keys_and_compositions
    answers = pd.read_parquet(BENCH_BUILD / f"tier{tier}_answers.parquet", columns=["molecule_id", "smiles"])
    answers["molecule_id"] = answers["molecule_id"].astype(str)
    smiles = {k: side.smiles_of(k) for k in df["candidate_key"].unique()}
    if any(v is None for v in smiles.values()):
        raise ValueError("a candidate without a SMILES")
    kc = keys_and_compositions(list(smiles.values()) + [s for v in answers["smiles"] for s in split_guesses(v)], processes)
    acc = answer_sets(answers, kc)
    cand = df["candidate_key"].map(lambda k: kc[smiles[k]])
    df["composition"] = [c[1] for c in cand]
    df["is_answer"] = [c[0] is not None and c in acc[m] for m, c in zip(df["molecule_id"], cand)]
    return df


def first_rank(df: pd.DataFrame, order_col: str = "position", top: int = TOP25) -> pd.Series:
    """Per molecule the first accepted position within `top` of the order (0 = a miss)."""
    d = df[df["is_answer"]]
    r = d.groupby("molecule_id")[order_col].min()
    return r.where(r <= top, 0)


def s4_check(df: pd.DataFrame, tier: int, ids: list[str]) -> dict:
    """The tables' S4 (positions 1 to 25 as listed) against the end-to-end merge_prior@poolAB, molecule by molecule."""
    out = {}
    for c in CONDITIONS:
        p = BENCH_RESULTS / f"{S4_LABEL}_t{tier}_{c}.per_molecule.csv"
        if not p.exists():
            continue
        e = pd.read_csv(p, dtype={"molecule_id": str}).set_index("molecule_id")["rank"].reindex(ids).fillna(0).astype(int)
        t = first_rank(df[df["condition"] == c]).reindex(ids).fillna(0).astype(int)
        rr = lambda r: np.where(r > 0, 1.0 / np.maximum(r, 1), 0.0)  # noqa: E731
        out[c] = {"end_to_end": round(float(rr(e.to_numpy()).mean()), 4), "table": round(float(rr(t.to_numpy()).mean()), 4),
                  "molecules_differing": int((e.to_numpy() != t.to_numpy()).sum())}
    return out


def either(sides: dict):
    """One object with smiles_of over the conditions' sides (the class-3 side holds the hidden answers' tier-C twins,
    the others not), for the fragment check and the labels."""
    uniq = list({id(s): s for s in sides.values()}.values())
    if len(uniq) == 1:
        return uniq[0]

    class Either:
        @staticmethod
        def smiles_of(key):
            for s in uniq:
                v = s.smiles_of(key)
                if v:
                    return v
            return None
    return Either()


def build_tier(tier: int, lib, counts, params: dict, processes: int, cache, retier: bool = False, limit: int | None = None, out_dir: Path | None = None,
               retier_all: str | None = None, retier_molecules=None, retier_t1: str | None = None, top: int | None = None, molecules=None,
               conditions_only=None, positions_only: bool = False, t1_resample: bool = False, ranker: dict | None = None,
               formula_order: dict | None = None, tag: str | None = None, tier_c: dict | None = None, window: dict | None = None,
               calibration: dict | None = None, adduct_weights: dict | None = None) -> dict:
    """One table (the module docstring). `ranker` ({"checkpoint", "pool_embeddings", "tag"}): another ranker checkpoint's
    tables, at a scope (`top`); `formula_order` ({"weight", "score"}) with `tag`: the tables of merge_rerank's side with
    that formula order (predict/merge.py step 6c), at a scope; `tier_c` ({"table", "factor"}) with `tag`: the tables of
    merge_rerank's side with that tier-C table (predict/merge.py step 4b), the class-3 condition allowed, at a scope;
    `window` (predict.merge.with_window's keys) with `tag`: the tables of merge_rerank's side with other windows
    (predict/merge.py step 4: widths and the centre's shift), at a scope; `calibration` ({"instrument", "bands"},
    predict.merge.calibration_spec) with `tag`: the tables with the precursor calibration (step 2), at a scope;
    `adduct_weights` ({adduct: weight}) with `tag`: the tables with those adducts' combine weights (step 5), at a scope."""
    from benchmark.baselines import TIER_B_FINGERPRINTS, load_queries, merge_query_embeddings
    from predict import CHECKPOINT, POOL_EMBEDDINGS
    from predict.merge import MergeRanker, library_hits, molecule_query, variant_config
    from predict.rerank import FILL_BELOW_RERANK, KEEP_RERANK, VARIANT, fragment_features, molecule_context, top_keys
    from predict.ranker import RankerScorer
    from ranker import BENCHMARK_BUILD, BUILD as RANKER_BUILD
    from ranker.score import load_queries as load_ranker_queries
    from predict import POOL
    rec = {"tier": tier, "stages_s": {}}
    scoped = top is not None  # another scope (rankers/scope.py): the caches under build/rankers/scope/, never over a file
    if sum(x is not None for x in (ranker, formula_order, tier_c, window, calibration, adduct_weights)) > 1:
        raise ValueError("another ranker, another order, tier C, other windows, a calibration or other adduct weights, one at a time")
    if adduct_weights is not None:  # other combine weights (results/rankers/window/README.md): the adduct-weighted mean of step 5
        if not scoped or tag is None:
            raise ValueError("other adduct weights' tables are built at a scope (--top) with a tag")
        from predict.merge import with_adduct_weights
        params = with_adduct_weights(params, adduct_weights)
        rec["adduct_weights"] = dict(adduct_weights)
    if calibration is not None:  # a precursor calibration (results/rankers/window/README.md): the consensus mass of corrected precursors
        if not scoped or tag is None:
            raise ValueError("a calibration's tables are built at a scope (--top) with a tag")
        from predict.merge import with_calibration
        params = with_calibration(params, calibration)
        rec["calibration"] = json.loads(json.dumps(calibration))
    if window is not None:  # other windows (results/rankers/window/README.md): merge_rerank's side with these widths and centre
        if not scoped or tag is None:
            raise ValueError("other windows' tables are built at a scope (--top) with a tag")
        from predict.merge import with_window
        params = with_window(params, VARIANT, window)
        rec["window"] = {k: v for k, v in window.items() if v is not None}
    if tier_c is not None:  # tier C (results/rankers/tierc/README.md): merge_rerank's side with a tier-C table
        if not scoped or tag is None:
            raise ValueError("tier C's tables are built at a scope (--top) with a tag")
        from predict.merge import with_tier_c
        params = with_tier_c(params, VARIANT, {"table": str(tier_c["table"]), "factor": float(tier_c["factor"])})
        rec["tier_c"] = {"table": str(tier_c["table"]), "factor": float(tier_c["factor"]), "md5": tier_c.get("md5")}
    if formula_order is not None:  # another window order (results/rankers/formula/README.md): merge_rerank's side with the formula order
        if not scoped or tag is None:
            raise ValueError("a formula order's tables are built at a scope (--top) with a tag")
        from predict.merge import with_formula_order
        params = with_formula_order(params, VARIANT, formula_order)
        rec["formula_order"] = dict(formula_order)
    tag = ranker["tag"] if ranker is not None else tag
    if ranker is not None:
        if not scoped:
            raise ValueError("another ranker's tables are built at a scope (--top)")
        rec["ranker"] = {"checkpoint": str(ranker["checkpoint"]), "pool_embeddings": str(ranker["pool_embeddings"]), "tag": tag}
    if scoped:
        from rankers import scope as SC
        n_top = 10 ** 9 if top == 0 else int(top)
        keep, fill_below = SC.keep_for(top), (SC.keep_for(500) if top == 0 else SC.keep_for(top))
        rec["scope"] = {"top": top, "keep": keep, "fill_below": fill_below, "positions_only": positions_only, "torch_threads": None}
    else:
        n_top, keep, fill_below = None, KEEP_RERANK, FILL_BELOW_RERANK
    if retier_all is not None:
        retier = True
        rec["retier_all"] = retier_all
    if t1_resample:  # tier 1's would-be-B table with the counts resampled (rankers.scope.t1_retier_map), at the scope
        if tier != 1 or retier_all is not None or not scoped:
            raise ValueError("t1_resample builds tier 1's re-tiered table at a --top scope")
        retier = True
        rec["t1_resample"] = True
    variant_name = "resample" if t1_resample else (retier_all if retier_all is not None else retier_t1)
    if retier_all is not None or scoped:
        out = table_path(tier, retier, variant_name, top, tag) if out_dir is None else Path(out_dir) / table_path(tier, retier, variant_name, top, tag).name
        if out.exists():
            raise SystemExit(f"{out} exists; not overwritten")
    if retier_t1 is not None:  # tier 1's would-be-B table with the variant's counts (rankers-regroup2)
        if tier != 1 or retier_all is not None or scoped:
            raise ValueError("retier_t1 builds tier 1's re-tiered table only, at TOP 100 (another scope: t1_resample)")
        if retier_t1 == "keep" and out_dir is None:
            raise SystemExit("--retier-t1 keep is the path's check: give --out-dir (build/merge/rerank_t1_retier.parquet is not rebuilt)")
        retier = True
        rec["retier_t1"] = retier_t1
        out = table_path(1, True, retier_t1) if out_dir is None else Path(out_dir) / table_path(1, True, retier_t1).name
        if out.exists():
            raise SystemExit(f"{out} exists; not overwritten")
    t_tier = time.time()
    cfg = variant_config(VARIANT, params)
    queries = load_queries(tier)
    rq = load_ranker_queries(BENCHMARK_BUILD / f"tier{tier}_queries.parquet")
    for mid, specs in queries.items():  # the two loaders read the same file in the same order
        r = rq[mid]
        if len(r) != len(specs) or any(a[0] != b["adduct"] or abs(a[1] - b["precursor"]) > 1e-9 for a, b in zip(specs, r)):
            raise ValueError(f"{mid}: the two query loaders disagree")
    t0 = time.time()
    scorer = RankerScorer(CHECKPOINT if ranker is None else ranker["checkpoint"], POOL_EMBEDDINGS if ranker is None else ranker["pool_embeddings"], POOL, "A", "cpu",
                          log=log, threads=processes if (retier_all or retier_t1) else None)
    if scoped:
        import torch
        rec["scope"]["torch_threads"] = torch.get_num_threads()
    if retier_t1 is not None:  # the shared embeddings read, never rewritten
        from rankers.regroup import read_only_query_embeddings
        emb_of, rec["query_embeddings"] = read_only_query_embeddings(scorer, tier, rq, log)
    elif ranker is not None:  # the checkpoint's own cache, never final30's file (a trial with --out-dir keeps its own there)
        from benchmark.baselines import query_embeddings_path
        qcache = query_embeddings_path(tier, tag) if out_dir is None else Path(out_dir) / f"query_embeddings_t{tier}.npy"
        emb_of, rec["query_embeddings"] = merge_query_embeddings(scorer, tier, rq, log, qcache)
    else:
        emb_of, rec["query_embeddings"] = merge_query_embeddings(scorer, tier, rq, log)
    ids = list(queries)[:limit] if limit else list(queries)
    if molecules is not None:  # --molecules
        ids = [m for m in ids if m in molecules]
        rec["molecules_file_ids"] = len(molecules)
    mols = {mid: molecule_query(mid, rq[mid], emb_of[mid], params, log) for mid in ids}
    contexts = {mid: molecule_context(mols[mid], rq[mid]) for mid in ids}
    rec["stages_s"]["ranker_load_and_queries"] = round(time.time() - t0, 1)
    retier_map = accepted = None
    if retier_all is not None:  # every molecule's accepted tier-A rows (rankers/regroup.py)
        from rankers import regroup
        acc_rows = regroup.accepted_rows(MERGE_BUILD / f"windows_t{tier}_AB.parquet")
        retier_map, accepted = regroup.retier_all_map(acc_rows, mols if retier_molecules is None else set(mols) & set(retier_molecules))
        ids = sorted(retier_map)
        rows_in = acc_rows[acc_rows["molecule_id"].isin(set(mols))]
        rec["retier"] = {"molecules": len(ids), "keys": int(sum(len(v) for v in retier_map.values())), "accepted_rows": int(len(rows_in)),
                         "accepted_rows_by_pool_tier": {k: int(v) for k, v in rows_in["pool_tier"].value_counts().items()},
                         "molecules_with_accepted_rows": int(rows_in["molecule_id"].nunique()), "molecules_of_the_tier": len(mols),
                         "keys_by_molecule": {int(k): int(v) for k, v in pd.Series([len(v) for v in retier_map.values()]).value_counts().sort_index().items()}}
        log(f"tier {tier} regrouped ({retier_all}): {len(ids)} molecules, {rec['retier']['keys']} keys out of tier A")
        scorer = SC.ScopeFingerprints(scorer) if scoped else regroup.ReadOnlyFingerprints(scorer)
    elif retier_t1 is not None:  # the retier_b rows, as below; the tier-A ones are what MergeRanker moves and the override aliases
        from rankers import regroup
        retier_map, accepted, rec["retier"] = regroup.t1_retier_map(MERGE_BUILD / f"windows_t{tier}_AB.parquet", mols)
        ids = sorted(accepted)  # every molecule with a retier_b row, as the shipped table
        rec["retier"].update({"molecules": len(ids), "keys": int(sum(len(v) for v in retier_map.values()))})
        log(f"tier {tier} re-tiered ({retier_t1}): {len(ids)} molecules, {rec['retier']['keys']} keys out of tier A")
        scorer = regroup.ReadOnlyFingerprints(scorer)
    elif t1_resample:
        retier_map, accepted = SC.t1_retier_map(MERGE_BUILD / f"windows_t{tier}_AB.parquet", mols)
        ids = sorted(accepted)
        rec["retier"] = {"molecules": len(ids), "keys": int(sum(len(v) for v in retier_map.values())),
                         "accepted_keys": int(sum(len(v) for v in accepted.values()))}
        log(f"tier {tier} re-tiered (resample): {len(ids)} molecules, {rec['retier']['keys']} keys out of tier A")
    elif retier:
        import pyarrow.parquet as pq
        w = pq.read_table(MERGE_BUILD / f"windows_t{tier}_AB.parquet", columns=["molecule_id", "candidate_key", "retier_b"]).to_pandas()
        w = w[w["retier_b"]]
        retier_map = {str(m): set(g["candidate_key"].astype(str)) for m, g in w.groupby("molecule_id", observed=True) if str(m) in mols}
        ids = sorted(retier_map)
        rec["retier"] = {"molecules": len(ids), "keys": int(sum(len(v) for v in retier_map.values()))}
        log(f"tier {tier} re-tiered: {len(ids)} molecules, {rec['retier']['keys']} keys out of tier A")
    if scoped and retier_all is None:
        scorer = SC.ScopeFingerprints(scorer)  # the shared tier-B fingerprint cache read only
    t0 = time.time()
    side_cls, side_kw = MergeRanker, {}
    if retier_all == "resample" or retier_t1 == "resample" or t1_resample:
        from rankers.regroup import ResampleRanker
        side_cls, side_kw = ResampleRanker, {"accepted": accepted}
    tc_of = None
    if tier_c is not None:
        from predict.merge import TierC
        tc_of = lambda hidden: TierC(tier_c["table"], float(tier_c["factor"]), hidden)  # noqa: E731
        side_kw["tier_c"] = tc_of(frozenset())  # nothing hidden: every twin of a pool row drops (classes 1 and 2, the re-tiered tables)
    side = side_cls.for_variant(scorer, params, VARIANT, POOL, pool_counts=counts, fingerprint_cache=Path(TIER_B_FINGERPRINTS.format(tier=tier)),
                                processes=processes, log=log, keep=keep, detail=True, retier=retier_map, fill_below=fill_below, **side_kw)
    side.prepare([mols[m] for m in ids])
    rec["stages_s"]["windows"] = round(time.time() - t0, 1)
    rec["ranker_stages_s"] = {k: round(v, 1) for k, v in side.timing.items()}
    rec["ranker_counts"] = dict(side.counts)
    conditions = ("class2",) if retier else (CONDITIONS + (("class3",) if tier_c is not None else ()))
    if conditions_only:  # --conditions
        conditions = tuple(c for c in conditions if c in conditions_only)
    sides = {c: side for c in conditions}
    if "class3" in conditions:  # the class-3 condition's side: tier C keeps the twins of the hidden answers and aliases
        from benchmark.conditions import hidden_candidate_keys
        if side_cls is not MergeRanker or retier:
            raise ValueError("the class-3 condition is the plain table's")
        t0 = time.time()
        side3 = side_cls.for_variant(scorer, params, VARIANT, POOL, pool_counts=counts, fingerprint_cache=Path(TIER_B_FINGERPRINTS.format(tier=tier)),
                                     processes=processes, log=log, keep=keep, detail=True, retier=retier_map, fill_below=fill_below,
                                     **{**side_kw, "tier_c": tc_of(frozenset(hidden_candidate_keys(tier, "class3")))})
        side3.prepare([mols[m] for m in ids])
        sides["class3"] = side3
        rec["stages_s"]["windows_class3"] = round(time.time() - t0, 1)
        rec["class3_side"] = {"ranker_stages_s": {k: round(v, 1) for k, v in side3.timing.items()}, "ranker_counts": dict(side3.counts),
                              "tier_c_rows": side3.tier_c.n, "hidden_keys": len(side3.tier_c.hidden)}
    if tier_c is not None:  # each condition's tier-C rows per main window (the read's no-drift check)
        from predict.merge import TIER_C_PREFIX
        rows_c = {"condition": [], "molecule_id": [], "tier_c_in_window": [], "tier_c_kept": [], "window_size": []}
        for c in conditions:
            for mid in ids:
                w = sides[c].window[mid]
                ppm = float(params["window_ppm"])
                lo, hi = sides[c].tier_c.window_bounds([mols[mid].mass], ppm)
                rows_c["condition"].append(c)
                rows_c["molecule_id"].append(mid)
                rows_c["tier_c_in_window"].append(int(hi[0] - lo[0]))
                rows_c["tier_c_kept"].append(int(sum(str(k).startswith(TIER_C_PREFIX) for k in w.keys)))
                rows_c["window_size"].append(int(w.size))
        tc_rows = pd.DataFrame(rows_c)
        from rankers.common import table_name
        tc_path = SC.tag_build(tag) / f"tier_c_rows_{table_name(tier, retier, variant_name, top, tag)}.parquet"
        if out_dir is None:
            if tc_path.exists():
                raise SystemExit(f"{tc_path} exists; not overwritten")
            tc_rows.to_parquet(tc_path, index=False)
        rec["tier_c_windows"] = {c: {"molecules_with_tier_c": int((g["tier_c_in_window"] > 0).sum()), "tier_c_rows": int(g["tier_c_in_window"].sum()),
                                     "median": float(g["tier_c_in_window"].median()), "p90": float(g["tier_c_in_window"].quantile(0.9)),
                                     "max": int(g["tier_c_in_window"].max())} for c, g in tc_rows.groupby("condition")}
        rec["tier_c_rows_file"] = str(tc_path)
    t0 = time.time()
    per_cond = {}
    rec["conditions_s"] = {}
    for c in conditions:
        t1 = time.time()
        mask = library_mask(lib.molecule_key, lib.observation_key, tier, c)
        t_mask = time.time()
        index = lib.index(mask)
        t_index = time.time()
        forbidden = frozenset()
        if c == "class3":  # the tier's molecules and their aliases are in no database
            from benchmark.conditions import hidden_candidate_keys
            forbidden = frozenset(hidden_candidate_keys(tier, c))
        sd = sides[c]
        hits_of = {mid: library_hits(queries[mid], lib, index, params["library_ppm"], forbidden, keep=scorer.smiles_of) for mid in ids}
        t_hits = time.time()
        if not scoped:
            tops = {mid: top_keys(sd, mid, hits_of[mid], forbidden) for mid in ids}
        elif top == 0:
            tops = {mid: top_keys(sd, mid, hits_of[mid], forbidden, top=whole_limit(sd, mid, hits_of[mid])) for mid in ids}
        else:
            tops = {mid: top_keys(sd, mid, hits_of[mid], forbidden, top=n_top) for mid in ids}
        t_orders = time.time()
        # the molecules with a visible row (ranker.score.visible_library_keys' set, from the mask just built: no cache)
        visible = set(np.asarray(lib.molecule_key, dtype=object)[mask])
        per_cond[c] = (hits_of, tops, visible, sd)
        rec["conditions_s"][c] = {"library_mask": round(t_mask - t1, 2), "index": round(t_index - t_mask, 2), "library_hits": round(t_hits - t_index, 2),
                                  "orders": round(t_orders - t_hits, 2), "total": round(time.time() - t1, 2), "molecules": len(ids)}
        log(f"tier {tier}{' re-tiered' if retier else ''}{' (' + retier_all + ')' if retier_all else ''} {c}: hits and S4's first "
            f"{'100' if not scoped else ('all' if top == 0 else n_top)} ({time.time() - t1:.1f} s: {rec['conditions_s'][c]}); {sum(map(len, tops.values())):,} rows")
    rec["stages_s"]["hits_and_orders"] = round(time.time() - t0, 1)
    if positions_only:  # the order, the labels and the provenance only (rankers/scope.py measure)
        t0 = time.time()
        df = pd.concat([pd.DataFrame(provenance_rows(per_cond[c][3], per_cond[c][1], per_cond[c][0], c, per_cond[c][2])) for c in conditions], ignore_index=True)
        df = label(df, either(sides), tier, processes, lambda smiles, p: SC.keys_and_compositions(smiles, p, log))
        rec["stages_s"]["labels"] = round(time.time() - t0, 1)
        df["position"] = df["position"].astype(np.int32)
        df.to_parquet(out, index=False)
        rec["rows"], rec["molecules"] = int(len(df)), len(ids)
        rec["key_sources"] = getattr(SC.keys_and_compositions, "last_counts", {})
        rec["ranker_stages_s"] = {k: round(v, 1) for k, v in side.timing.items()}
        rec["ranker_counts"] = dict(side.counts)
        rec["fingerprints_computed"] = getattr(scorer, "computed", None)
        rec["stages_s"]["tier_total"] = round(time.time() - t_tier, 1)
        rec["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        log(f"tier {tier}{' re-tiered' if retier else ''}: wrote {out} ({len(df):,} rows, {rec['stages_s']['tier_total']} s)")
        return rec
    t0 = time.time()
    keys_of = {mid: list(dict.fromkeys(k for c in conditions for k in per_cond[c][1][mid])) for mid in ids}
    n_before = cache.timing["computed"], cache.timing["seconds"]
    frag = fragment_features(cache, either(sides), contexts, keys_of, processes)
    rec["fragments"] = {"candidates": int(sum(map(len, keys_of.values()))), "unique_keys": len({k for v in keys_of.values() for k in v}),
                        "fragmented_now": cache.timing["computed"] - n_before[0], "fragment_seconds": round(cache.timing["seconds"] - n_before[1], 1),
                        "processes": processes}
    if rec["fragments"]["fragmented_now"]:
        rec["fragments"]["ms_per_candidate_per_process"] = round(1000 * rec["fragments"]["fragment_seconds"] * processes / rec["fragments"]["fragmented_now"], 3)
    rec["stages_s"]["fragments"] = round(time.time() - t0, 1)
    log(f"tier {tier}: fragment features of {rec['fragments']['candidates']:,} (molecule, candidate) pairs ({rec['stages_s']['fragments']} s)")
    t0 = time.time()
    counts_of = getattr(side, "counts_of", None)  # the resample override's per-molecule counts
    parts = [pd.DataFrame(rows_of(per_cond[c][3], contexts, per_cond[c][1], per_cond[c][0], frag, counts, params, cfg, c, per_cond[c][2], counts_of)) for c in conditions]
    df = pd.concat(parts, ignore_index=True)
    rec["stages_s"]["features"] = round(time.time() - t0, 1)
    t0 = time.time()
    if scoped:  # the shared key cache read only; what it lacks goes to build/rankers/scope/key_cache/
        df = label(df, either(sides), tier, processes, lambda smiles, p: SC.keys_and_compositions(smiles, p, log))
        rec["key_sources"] = getattr(SC.keys_and_compositions, "last_counts", {})
    elif retier_all is not None:
        from rankers.regroup import keys_and_compositions as kc_layered
        df = label(df, side, tier, processes, lambda smiles, p: kc_layered(smiles, p))
    elif retier_t1 is not None:
        from rankers.regroup import REGROUP2_BUILD, keys_and_compositions as kc_layered
        df = label(df, side, tier, processes, lambda smiles, p: kc_layered(smiles, p, REGROUP2_BUILD / "key_cache.parquet"))
    else:
        df = label(df, side, tier, processes)
    rec["stages_s"]["labels"] = round(time.time() - t0, 1)
    df["position"] = df["position"].astype(np.int16)
    path = table_path(tier, retier, variant_name, top, tag) if out_dir is None else Path(out_dir) / table_path(tier, retier, variant_name, top, tag).name
    if (variant_name is not None or scoped) and path.exists():
        raise SystemExit(f"{path} exists; not overwritten")
    df.to_parquet(path, index=False)
    rec["rows"] = int(len(df))
    rec["rows_by_condition"] = {c: int((df["condition"] == c).sum()) for c in conditions}
    rec["molecules"] = len(ids)
    counted = df
    if tag is not None and tier == 1:  # another ranker's tier-1 tables: the answers counted over the dev set only (the final slice is not read)
        from rankers.realistic import final_slice_ids
        counted = df[~df["molecule_id"].astype(str).isin(final_slice_ids())]
        rec["answers_counted_over"] = {"set": "dev set (tier 1 without benchmark/frozen/final_slice_t1.txt)", "molecules": int(counted["molecule_id"].nunique())}
    if retier_t1 is None:  # tier 1's resample record reads its answers over the dev set only (rankers.regroup.compare_t1_tables)
        rec["answer_in_top100"] = {c: int(counted[(counted["condition"] == c) & counted["is_answer"] & (counted["position"] <= 100)]["molecule_id"].nunique()) for c in conditions}
        rec["answer_in_top25"] = {c: int(counted[(counted["condition"] == c) & counted["is_answer"] & (counted["position"] <= TOP25)]["molecule_id"].nunique()) for c in conditions}
    rec["lists_shorter_than_100"] = {c: int((df[df["condition"] == c].groupby("molecule_id").size() < 100).sum()) for c in conditions}
    if scoped:
        rec["answer_in_table"] = {c: int(counted[(counted["condition"] == c) & counted["is_answer"]]["molecule_id"].nunique()) for c in conditions}
        rec["lists_shorter_than_top"] = {c: int((df[df["condition"] == c].groupby("molecule_id").size() < n_top).sum()) for c in conditions}
        rec["fingerprints_computed"] = getattr(scorer, "computed", None)
        rec["path"] = str(path)
    if retier_t1 is not None:
        from rankers import regroup
        if hasattr(side, "donor"):
            rec["resample"] = regroup.resample_record(side, retier_map)
        rec["fingerprints_not_in_the_shared_cache"] = scorer.computed
        rec["metric_keys"] = regroup.write_metric_keys(path, side.smiles_of, processes)
        rec["against_the_kept_table"] = regroup.compare_t1_tables(path, retier_map=retier_map, name=retier_t1 + ("_check" if out_dir is not None else ""))
    if (retier_all is not None or t1_resample) and tag is None:
        from rankers.regroup import table_record
        rec.update(table_record(df, side, mols, retier_map, tier, scorer))
    elif tag is not None and hasattr(side, "donor"):  # another ranker: table_record's checks against final30's plain table do not apply; the donors are kept
        from rankers.regroup import resample_record
        rec["resample"] = resample_record(side, retier_map)
        donors = BUILD_RANKERS / tag / f"donors_{path.stem.removeprefix('rerank_')}.parquet"
        if donors.exists():
            raise SystemExit(f"{donors} exists; not overwritten")
        pd.DataFrame({"molecule_id": list(side.donor), "donor": list(side.donor.values())}).to_parquet(donors, index=False)
        rec["resample"]["donors_file"] = str(donors.relative_to(ROOT))
    if ranker is not None and not retier:
        rec["s4_check"] = "not made: the end-to-end merge_prior@poolAB is final30's S4, this table another ranker's"
    elif formula_order is not None and not retier:
        rec["s4_check"] = "not made: the end-to-end merge_prior@poolAB is S4's order, this table another order's"
    elif tier_c is not None and not retier:
        rec["s4_check"] = "not made: the end-to-end merge_prior@poolAB has no tier C"
    elif not retier:
        rec["s4_check"] = s4_check(df, tier, ids)
        log(f"tier {tier}: S4 from the table against the end-to-end run: {rec['s4_check']}")
    rec["stages_s"]["tier_total"] = round(time.time() - t_tier, 1)
    rec["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    log(f"tier {tier}{' re-tiered' if retier else ''}: wrote {path} ({len(df):,} rows, {rec['stages_s']['tier_total']} s)")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tiers", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--no-retier", action="store_true", help="skip tier 1's re-tiered rows")
    ap.add_argument("--limit", type=int, default=None, help="a trial on the first N molecules of each tier, written to --out-dir (no record)")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--retier-all", nargs="+", default=None, choices=("keep", "resample"),
                    help="only the regrouped tables of --tiers (every molecule's accepted answers in tier B; rankers/regroup.py)")
    ap.add_argument("--record", default=None, help="with --retier-all, --retier-t1 or --top: the record (default results/rankers/regroup/tables.json, "
                                                  "results/rankers/regroup2/tables.json with --retier-t1, results/rankers/scope/tables.json with --top)")
    ap.add_argument("--retier-t1", default=None, choices=("keep", "resample"),
                    help="only tier 1's re-tiered table with this variant's counts (rankers-regroup2; keep needs --out-dir: the path's check)")
    ap.add_argument("--top", type=int, default=None, help="another scope: S4's first N keys, tables suffixed _top<N> (0: the whole list but the fill; rankers/scope.py)")
    ap.add_argument("--molecules", default=None, help="with --top: a file of molecule ids (# comments) to build")
    ap.add_argument("--conditions", nargs="+", default=None, choices=CONDITIONS + ("class3",), help="with --top: only these conditions (class3 with --tier-c)")
    ap.add_argument("--positions-only", action="store_true", help="with --top and --out-dir: the order, labels and provenance only, no features")
    ap.add_argument("--no-plain", action="store_true", help="with --top: tier 1's retier table only (not the plain tables)")
    ap.add_argument("--t1-resample", action="store_true", help="with --top: only tier 1's would-be-B table with the counts resampled "
                                                              "(rerank_t1_retier_resample_top<N>; rankers.scope.t1_retier_map)")
    ap.add_argument("--checkpoint", default=None, help="with --top, --pool-embeddings and --tag: another ranker checkpoint's tables")
    ap.add_argument("--pool-embeddings", default=None, metavar="STEM", help="the tier-A embeddings the checkpoint produced (ranker/embed.py --out-stem STEM)")
    ap.add_argument("--tag", default=None, help="the table tag of the checkpoint's tables (rerank_<table>_top<N>_<tag>.parquet; the caches under build/rankers/<tag>/)")
    ap.add_argument("--formula-weight", type=float, default=None, help="with --top and --tag (no --checkpoint): merge_rerank's side with this formula order's weight "
                                                                        "(predict/merge.py step 6c; 0: S4's order with the formula evidence recorded)")
    ap.add_argument("--formula-score", default="llr", help="with --formula-weight: the formula score the order standardises (predict.formula.SCORES)")
    ap.add_argument("--formula-by", default="rows", help="with --formula-weight: what its z standardises over, rows or formulas (predict.formula.BY)")
    ap.add_argument("--tier-c", default=None, metavar="TABLE", help="with --top and --tag (no --checkpoint, no --formula-weight): merge_rerank's side with this "
                                                                   "tier-C table (predict/merge.py step 4b; results/rankers/tierc/README.md); class3 allowed")
    ap.add_argument("--tier-c-factor", type=float, default=1.0, help="with --tier-c: the tier-C rows' factor")
    ap.add_argument("--window-ppm", type=float, default=None, help="with --top and --tag (no --checkpoint, --formula-weight or --tier-c): merge_rerank's "
                                                                   "side with this main window width, tier B (predict/merge.py step 4; results/rankers/window/README.md)")
    ap.add_argument("--window-ppm-a", type=float, default=None, help="with --window-ppm or alone (--top, --tag): tier A's window width")
    ap.add_argument("--fill-ppm", type=float, default=None, help="as --window-ppm-a: the fill window's width")
    ap.add_argument("--window-shift-ppm", type=float, default=None, help="as --window-ppm-a: the windows' centre in ppm of the consensus mass "
                                                                         "(a window of w ppm then spans [shift - w, shift + w] ppm; the features keep the mass)")
    ap.add_argument("--calibration", default=None, metavar="FILE", help="with --top and --tag (alone): the tables with this precursor calibration "
                                                                        "(a JSON {instrument, bands: [[lo m/z, hi m/z, ppm], ...], by_adduct?}; predict/merge.py step 2)")
    ap.add_argument("--adduct-weight", action="append", default=None, metavar="ADDUCT=W", help="with --top and --tag (alone): the tables with this "
                                                                                                "adduct's combine weight (predict/merge.py step 5); repeatable")
    args = ap.parse_args()
    adduct_weights = None
    if args.adduct_weight:
        if args.checkpoint or args.pool_embeddings or args.formula_weight is not None or args.tier_c is not None or args.tag is None or args.top is None:
            raise SystemExit("--adduct-weight goes with --top and --tag, without --checkpoint, --formula-weight or --tier-c")
        from rankers.common import check_tag
        try:
            check_tag(args.tag)
        except ValueError as e:
            raise SystemExit(str(e))
        adduct_weights = {}
        for item in args.adduct_weight:
            adduct, _, w = item.rpartition("=")
            if not adduct or not w:
                raise SystemExit(f"--adduct-weight {item!r}: ADDUCT=W")
            adduct_weights[adduct] = float(w)
    calibration = None
    if args.calibration is not None:
        if adduct_weights is not None:
            raise SystemExit("--calibration and --adduct-weight are one at a time")
        if args.checkpoint or args.pool_embeddings or args.formula_weight is not None or args.tier_c is not None or args.tag is None or args.top is None:
            raise SystemExit("--calibration goes with --top and --tag, without --checkpoint, --formula-weight or --tier-c")
        from rankers.common import check_tag
        try:
            check_tag(args.tag)
        except ValueError as e:
            raise SystemExit(str(e))
        calibration = json.loads(Path(args.calibration).read_text())
        calibration = {k: calibration[k] for k in ("instrument", "bands", "by_adduct") if k in calibration}
    ranker = formula_order = None
    window = {"window_ppm": args.window_ppm, "fill_ppm": args.fill_ppm, "window_ppm_A": args.window_ppm_a, "window_shift_ppm": args.window_shift_ppm}
    window = window if any(v is not None for v in window.values()) else None
    if window is not None:
        if calibration is not None or adduct_weights is not None:
            raise SystemExit("the window flags, --calibration and --adduct-weight are one at a time")
        if args.checkpoint or args.pool_embeddings or args.formula_weight is not None or args.tier_c is not None or args.tag is None or args.top is None:
            raise SystemExit("--window-ppm, --window-ppm-a, --fill-ppm and --window-shift-ppm go with --top and --tag, without --checkpoint, "
                             "--formula-weight or --tier-c (other windows, the same ranker and order)")
        from rankers.common import check_tag
        try:
            check_tag(args.tag)
        except ValueError as e:
            raise SystemExit(str(e))
    if args.formula_weight is not None:
        if args.checkpoint or args.pool_embeddings or args.tag is None or args.top is None:
            raise SystemExit("--formula-weight goes with --top and --tag, without --checkpoint (another order, the same ranker)")
        from rankers.common import check_tag
        try:
            check_tag(args.tag)
        except ValueError as e:
            raise SystemExit(str(e))
        formula_order = {"weight": float(args.formula_weight), "score": args.formula_score, "by": args.formula_by}
    tier_c = None
    if args.tier_c is not None:
        if args.checkpoint or args.pool_embeddings or formula_order is not None or args.tag is None or args.top is None:
            raise SystemExit("--tier-c goes with --top and --tag, without --checkpoint or --formula-weight (tier C, the same ranker and order)")
        from rankers.common import check_tag
        try:
            check_tag(args.tag)
        except ValueError as e:
            raise SystemExit(str(e))
        import hashlib
        tier_c = {"table": Path(args.tier_c), "factor": float(args.tier_c_factor), "md5": hashlib.md5(Path(args.tier_c).read_bytes()).hexdigest()}
    elif args.conditions and "class3" in args.conditions:
        raise SystemExit("the class3 condition goes with --tier-c")
    given = [x is not None for x in (args.checkpoint, args.pool_embeddings, args.tag)]
    if any(given) and formula_order is None and tier_c is None and window is None and calibration is None and adduct_weights is None:
        if not all(given):
            raise SystemExit("--checkpoint, --pool-embeddings and --tag go together (the untagged tables are final30's)")
        if args.top is None:
            raise SystemExit("--tag goes with --top (another ranker's tables are built at a scope)")
        from rankers.common import check_tag
        try:
            check_tag(args.tag)
        except ValueError as e:
            raise SystemExit(str(e))
        ranker = {"checkpoint": Path(args.checkpoint), "pool_embeddings": Path(args.pool_embeddings), "tag": args.tag}
    if args.limit and not args.out_dir:
        raise SystemExit("--limit needs --out-dir")
    if (args.molecules or args.conditions or args.positions_only or args.no_plain or args.t1_resample) and args.top is None:
        raise SystemExit("--molecules, --conditions, --positions-only and --no-plain go with --top")
    if args.positions_only and not args.out_dir:
        raise SystemExit("--positions-only needs --out-dir")
    own_dir = ROOT / "build" / "rankers" / ("scope" if args.tag is None else args.tag)
    if args.top is not None and args.out_dir and not str(Path(args.out_dir).resolve()).startswith(str(own_dir.resolve())):
        raise SystemExit(f"--top with --out-dir writes under {own_dir.relative_to(ROOT)}/ only")
    from predict import POOL
    from predict.fragments import FragmentCache
    from predict.merge import PoolCounts, load_params
    from predict.search import Library
    t0 = time.time()
    params = load_params()
    lib = Library(COMBINED)
    log(f"library {lib.n:,} rows ({time.time() - t0:.0f} s)")
    counts = PoolCounts.read(POOL, "AB", log=log)
    if args.retier_t1:
        if args.retier_all or args.top is not None:
            raise SystemExit("give one of --retier-all, --retier-t1 and --top (at another scope: --top N --t1-resample)")
        from rankers.regroup import REGROUP_BUILD, REGROUP2_BUILD, REGROUP2_RESULTS, fragment_cache
        cache = fragment_cache(log, own=REGROUP2_BUILD / "fragments", read_also=[REGROUP_BUILD / "fragments"])
        out = Path(args.record) if args.record else (Path(args.out_dir) / "tables.json" if args.limit else REGROUP2_RESULTS / "tables.json")
        doc = json.loads(out.read_text()) if out.exists() else {}
        doc["pool_counts_keys"] = len(counts)
        name = f"t1_retier_{args.retier_t1}" + ("_check" if args.out_dir else "")
        doc[name] = build_tier(1, lib, counts, params, args.processes, cache, limit=args.limit, out_dir=args.out_dir, retier_t1=args.retier_t1)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
        log(f"done ({time.time() - t0:.0f} s)")
        return
    if args.top is not None:  # another scope (rankers/scope.py): its own caches and record
        from rankers import scope as SC
        from rankers.common import git_commit, read_ids, top_suffix
        molecules = read_ids(args.molecules) if args.molecules else None
        if args.tag is not None:
            SC.use_tag(args.tag)  # the scope's caches of this run under build/rankers/<tag>/ (another ranker or another order)
        cache = SC.fragment_cache(log)
        results_dir = SC.SCOPE_RESULTS if args.tag is None else SC.RESULTS / args.tag
        out = Path(args.record) if args.record else (results_dir / "tables.json" if not (args.limit or args.positions_only) else Path(args.out_dir) / "tables.json")
        doc = json.loads(out.read_text()) if out.exists() else {}
        doc["pool_counts_keys"] = len(counts)
        doc["git_commit"] = git_commit()
        sfx = top_suffix(args.top) + ("" if args.tag is None else f"_{args.tag}")
        kw = {"limit": args.limit, "out_dir": args.out_dir, "top": args.top, "molecules": molecules, "conditions_only": args.conditions,
              "positions_only": args.positions_only} | ({"ranker": ranker} if ranker is not None else {}) | \
             ({"formula_order": formula_order, "tag": args.tag} if formula_order is not None else {}) | \
             ({"tier_c": tier_c, "tag": args.tag} if tier_c is not None else {}) | \
             ({"window": window, "tag": args.tag} if window is not None else {}) | \
             ({"calibration": calibration, "tag": args.tag} if calibration is not None else {}) | \
             ({"adduct_weights": adduct_weights, "tag": args.tag} if adduct_weights is not None else {})
        runs = []
        for tier in args.tiers:
            if args.t1_resample:
                runs.append((f"t1_retier_resample{sfx}", dict(t1_resample=True)))
                continue
            if args.retier_all:
                runs += [(f"t{tier}_retier_{v}{sfx}", dict(retier_all=v)) for v in args.retier_all]
                continue
            if not args.no_plain:
                runs.append((f"t{tier}{sfx}", {}))
            if tier == 1 and not args.no_retier:
                runs.append((f"t1_retier{sfx}", dict(retier=True)))
        for name, extra in runs:
            tier = int(name[1])
            doc[name] = build_tier(tier, lib, counts, params, args.processes, cache, **kw, **extra)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(doc, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
        log(f"done ({time.time() - t0:.0f} s)")
        return
    if args.retier_all:
        from rankers.regroup import REGROUP_RESULTS, fragment_cache
        cache = fragment_cache(log)
        out = Path(args.record) if args.record else (REGROUP_RESULTS / "tables.json" if not args.limit else Path(args.out_dir) / "tables.json")
        doc = json.loads(out.read_text()) if out.exists() else {}
        doc["pool_counts_keys"] = len(counts)
        for tier in args.tiers:
            for v in args.retier_all:
                doc[f"t{tier}_retier_{v}"] = build_tier(tier, lib, counts, params, args.processes, cache, limit=args.limit, out_dir=args.out_dir, retier_all=v)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(doc, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
        log(f"done ({time.time() - t0:.0f} s)")
        return
    cache = FragmentCache(FRAGMENTS, log=log)
    doc = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    doc["pool_counts_keys"] = len(counts)
    out = OUT_JSON if not args.limit else Path(args.out_dir) / OUT_JSON.name
    for tier in args.tiers:
        doc[f"t{tier}"] = build_tier(tier, lib, counts, params, args.processes, cache, limit=args.limit, out_dir=args.out_dir)
        out.write_text(json.dumps(doc, indent=1) + "\n")
        if tier == 1 and not args.no_retier:
            doc["t1_retier"] = build_tier(1, lib, counts, params, args.processes, cache, retier=True, limit=args.limit, out_dir=args.out_dir)
            out.write_text(json.dumps(doc, indent=1) + "\n")
    log(f"done ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
