"""The merge's feature tables on tier A plus B windows (docs/merges/merge_tierb_experiments.md, section 2): the windows of
benchmark/merge_features.py read from the whole pool (tiers A and B) instead of tier A, the tier-B candidates
fingerprinted and embedded on the fly, and the per-spectrum cosines computed at once, so that no tier-B embedding is
stored. A sibling of merge_features.py rather than a flag on it: the AB path differs in every stage but the library's.

  .venv/bin/python -I benchmark/merge_features_ab.py [--tiers 1 2] [--ppm 5|10] [--processes 12]
  .venv/bin/python -I benchmark/merge_features_ab.py --feasibility   # T7: the tier-B path timed on 4 processes
  .venv/bin/python -I benchmark/merge_features_ab.py --checkpoint CKPT --pool-embeddings STEM --tag TAG [--tiers 1 2] [--ppm 5]
      # another ranker checkpoint, for benchmark/merge_tierb.py --tag TAG (its T1 and T6 paired against final30's)

Writes per tier, under build/merge/ (gitignored):
  pool_AB_windows_t{tier}.parquet      the union of the tier-A-plus-B window rows at 10 ppm (pool/windows.py), from
                                       which every narrower window is drawn
  windows_t{tier}_AB.parquet           every window row at the build ppm (`--ppm`): the ranker's mean, max and S1-weighted
                                       mean over the molecule's spectra, the pool tier, the 3/5/10 ppm membership, and
                                       is_answer where the scorer was run (`scored`; every row that can reach a list
                                       of any experiment is scored)
  features_t{tier}_AB.parquet          the section-3 table (docs/merges/merge_experiments.md) at 5 ppm plus candidate_tier,
                                       would_be and the columns listed in TABLE_COLUMNS; `_3ppm` and (when built at
                                       10 ppm) `_10ppm` variants
  spectrum_scores_t{tier}_AB.parquet   the per-spectrum cosines on the 5 ppm windows
and build/ranker/fingerprints/pool_B_t{tier}.parquet (the tier-B fingerprints of the window rows; pool_A.parquet is
not grown), and results/merge/tierb/features_counts.json (the counts, T0's coverage, the sanity checks, the seconds).

The tables hold, per molecule, the window rows that can reach the first 25 of any rule the experiments evaluate, not
the whole window (a 5 ppm AB window holds a median of 1,700 to 3,200 candidates; five conditions of whole windows
would be 70 M rows on tier 2). A window row is kept when (1) its ranker rank (mean) is at most 25; or (2) it is
deeper and fewer than 25 deeper rows ranked above it are outside the union of the conditions' visible library keys
(those rows are never demoted, so they stay ahead of it under R5d, whose window probability is one value for every
rank above 25); or (3) it is a library hit under any condition; or (4) it is an accepted answer (by the answer's
pool key, or by the scorer among the scored rows). Every row ranked ahead of a kept row inside the first 25 is then
kept as well, so positions 1 to 25 of R0 to R5d are those of the whole window; `n_dropped` counts the rest, which R5's
window calibration adds back to its "> 25" bin. benchmark/merge_tierb.py checks the claim against the whole windows.

The A reading of the experiments is the first round's tier-A table (features_t{tier}.parquet), re-tiered there.

Another checkpoint. By default the ranker is final30 (benchmark/merge_features.py's CHECKPOINT and its tier-A
embeddings EMBEDDINGS) and the query embeddings are the first round's saved file. `--checkpoint CKPT --pool-embeddings
STEM --tag TAG` (the three go together; STEM is the tier-A embeddings CKPT produced, ranker/embed.py --out-stem STEM)
builds the same tables for CKPT and writes every output under a name suffixed with `_TAG`, leaving the untagged files
alone: build/merge/query_embeddings_t{tier}_TAG.npy (the query spectra embedded with CKPT's spectrum encoder; reused on
a rerun when its .json sidecar records CKPT's model digest), windows_t{tier}_AB_TAG.parquet, features_t{tier}_AB[_3ppm]
[_10ppm]_TAG.parquet and results/merge/tierb/features_counts_TAG.json. A tagged build writes nothing else: the
checkpoint-independent caches are read, never written (the window union pool_AB_windows_t{tier}.parquet must already
serve the request; tier-B rows missing from pool_B_t{tier}.parquet and SMILES missing from the scorer's key cache
build/benchmark/key_cache.parquet are computed in memory), and the per-spectrum table is not built (benchmark/
merge_tierb.py --tag reads T1 and T6 only, from the windows table). The library side, the visible-library sets and the
S1 adduct weights stay the first round's. The sanity checks that compare scores with the first round's (final30) table
compare them only when CKPT is byte-identical to final30's file; for another checkpoint they check the rows alone.
"""
from __future__ import annotations

import os
import argparse
import filecmp
import hashlib
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from benchmark import BUILD as BENCH_BUILD, COMBINED, ROOT  # noqa: E402
from benchmark.merge_features import ANSWER_COLUMNS, CHECKPOINT, EMBEDDINGS, MERGE_BUILD, POOL, RANKER_BUILD, answer_sets, consensus_mass  # noqa: E402
from pool.windows import WindowedPool, cached_windows  # noqa: E402

CONDITIONS = ("class1", "class1_k1", "class1_k3", "class1_k10", "class2")
RESULTS = ROOT / "results" / "merge" / "tierb"
COUNTS = RESULTS / "features_counts.json"
FIRST_ROUND = ROOT / "results" / "merge" / "experiments.json"
ESTIMATE = ROOT / "results" / "merge" / "estimate.json"
FINGERPRINTS = ROOT / "build" / "ranker" / "fingerprints"
UNION_PPM = 10.0  # the union cache is read at the widest ppm any experiment uses
PPMS = (3.0, 5.0, 10.0)
BASE_PPM = 5.0
TOP = 25
GROUP_ROWS = 300_000  # molecules are scored in groups of consecutive masses whose window rows span at most this many rows
FP_CHUNK = 1_000_000
COMBINES = ("mean", "max", "s1")
MEMBERSHIP = ("in_coconut", "in_library")
TABLE_COLUMNS = ["condition", "molecule_id", "candidate_key", "candidate_smiles", "in_window", "is_library_hit", "library_visible", "best_cosine", "sum_cosine",
                 "n_spectra_rows", "n_spectra_matching", "lib_rank", "ranker_mean", "ranker_max", "ranker_rank", "window_index", "window_size", "margin", "is_answer",
                 "composition", "candidate_metric_key", *ANSWER_COLUMNS, "answer_in_window", "answer_key_in_window",
                 # the AB additions
                 "candidate_tier", "pool_tier", "would_be", "union_row", "ranker_s1", "window_size_A", "window_size_B", "n_dropped", "top_score", "ppm"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def ppm_tag(ppm: float) -> str:
    return "" if ppm == BASE_PPM else f"_{ppm:g}ppm"


TAG_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")  # a letter first: "_3ppm" or "_10ppm" would name an untagged table


def check_tag(tag: str) -> str:
    """A checkpoint tag as the output names use it: a letter, then letters, digits, '_' or '-'."""
    if not isinstance(tag, str) or not TAG_PATTERN.fullmatch(tag):
        raise ValueError(f"tag {tag!r}: a letter, then letters, digits, '_' or '-'")
    return tag


def tag_suffix(tag: str | None) -> str:
    """The suffix of every output of a checkpoint's build: '' for the default (final30), '_TAG' otherwise."""
    return "" if tag is None else f"_{check_tag(tag)}"


def features_ab_path(tier: int, ppm: float = BASE_PPM, tag: str | None = None) -> Path:
    return MERGE_BUILD / f"features_t{tier}_AB{ppm_tag(ppm)}{tag_suffix(tag)}.parquet"


def windows_ab_path(tier: int, tag: str | None = None) -> Path:
    return MERGE_BUILD / f"windows_t{tier}_AB{tag_suffix(tag)}.parquet"


def spectrum_scores_ab_path(tier: int, tag: str | None = None) -> Path:
    return MERGE_BUILD / f"spectrum_scores_t{tier}_AB{tag_suffix(tag)}.parquet"


def query_embeddings_path(tier: int, tag: str | None = None) -> Path:
    """The query spectra's embeddings: the first round's file (final30) untagged, the checkpoint's own file with a tag."""
    return MERGE_BUILD / f"query_embeddings_t{tier}{tag_suffix(tag)}.npy"


def counts_path(tag: str | None = None) -> Path:
    return RESULTS / f"features_counts{tag_suffix(tag)}.json"


def union_path(tier: int) -> Path:
    return MERGE_BUILD / f"pool_AB_windows_t{tier}.parquet"


def rel(path) -> str:
    """A path as the records write it: relative to the repository when it is inside it (symlinks not resolved)."""
    p = Path(path)
    try:
        return str(p.absolute().relative_to(ROOT))
    except ValueError:
        return str(p)


# ------------------------------------------------------------------------------------------------------- per molecule

def would_be_of(keys_by_tier: dict[int, pd.Series], pool_path=POOL) -> dict[int, pd.Series]:
    """Per benchmark molecule its would-be tier on the hidden test (scripts/merge_estimate.py's `would_be_tier`, per
    molecule): A when its pool row is in COCONUT or carries a biology link, B when it carries only the library flag and
    has a PubChem CID, 3 otherwise. `keys_by_tier`: molecule_id -> molecule_key per tier. The answers' pool rows are read
    with the windowed reader at their own masses (from the tier-A cache), with the flag columns."""
    from pool.windows import read_windows
    f = pq.ParquetFile(pool_path)
    flags = [n for n, t in zip(f.schema_arrow.names, f.schema_arrow.types) if str(t) == "bool"]
    wanted = set().union(*[set(s) for s in keys_by_tier.values()])
    cache = pq.read_table(RANKER_BUILD / "pool_A.parquet", columns=["molecule_key", "exact_mass"]).to_pandas()
    masses = cache.loc[cache["molecule_key"].isin(wanted), "exact_mass"].to_numpy()
    t = read_windows(pool_path, masses, 0.01, "A", columns=("molecule_key", "exact_mass", "tier", "cid", *flags)).to_pandas()
    t = t[t["molecule_key"].isin(wanted)].drop_duplicates("molecule_key").set_index("molecule_key")
    linked = t[[c for c in flags if c not in MEMBERSHIP]].any(axis=1)
    in_pubchem = t["cid"].notna() & (t["cid"] > 0)
    tier_of = pd.Series(np.where(t["in_coconut"] | linked, "A", np.where(in_pubchem, "B", "3")), index=t.index)
    out = {}
    for tier, keys in keys_by_tier.items():
        if not keys.isin(tier_of.index).all():
            raise ValueError(f"tier {tier}: answers without a tier-A pool row")
        out[tier] = keys.map(tier_of)
    return out


def tier_inputs(tier: int, model=None, tag: str | None = None, timing: dict | None = None) -> dict:
    """The answers (sorted by molecule_id: the molecule code of every table), the query spectra, the query embeddings
    (answers' file order, then each molecule's spectra in file order) and the consensus masses. Untagged, the
    embeddings are the first round's saved file (final30's spectrum encoder); with a tag, `model`'s own (the
    checkpoint's spectrum encoder, ranker.score.embed_queries as benchmark/merge_features.py calls it, on the CPU),
    through the tagged cache."""
    from ranker import BENCHMARK_BUILD
    from ranker.score import embed_queries, load_queries
    answers = pd.read_parquet(BENCH_BUILD / f"tier{tier}_answers.parquet")
    answers["molecule_id"] = answers["molecule_id"].astype(str)
    file_ids = list(answers["molecule_id"])
    queries = load_queries(BENCHMARK_BUILD / f"tier{tier}_queries.parquet")
    n = sum(len(queries[m]) for m in file_ids)
    if tag is None:
        emb = np.load(query_embeddings_path(tier))
        if len(emb) != n:
            raise ValueError(f"tier {tier}: {len(emb)} saved query embeddings for {n} spectra; rerun benchmark/merge_features.py")
    else:
        if model is None:
            raise ValueError("a tagged build embeds the query spectra with its checkpoint: pass the model")
        emb = cached_query_embeddings(query_embeddings_path(tier, tag), n, model_digest(model),
                                      lambda: embed_queries(model, [s for m in file_ids for s in queries[m]], "cpu"), timing)
    starts = np.r_[0, np.cumsum([len(queries[m]) for m in file_ids])]
    q_of = {m: emb[starts[i]:starts[i + 1]] for i, m in enumerate(file_ids)}
    answers = answers.sort_values("molecule_id").reset_index(drop=True)
    ids = list(answers["molecule_id"])
    masses = np.array([consensus_mass(queries[m]) for m in ids])
    return {"answers": answers, "ids": ids, "queries": queries, "q_of": q_of, "masses": masses, "embeddings": emb}


def model_digest(model) -> str:
    """sha256 of every tensor of a ranker model's state (names and bytes): the key of a tagged query-embedding cache."""
    import torch
    h = hashlib.sha256()
    for name, t in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(t.detach().cpu().reshape(-1).contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def cached_query_embeddings(path: Path, n: int, digest: str, compute, timing: dict | None = None) -> np.ndarray:
    """The query embeddings of a tagged build: read from `path` when its sidecar (`path` with .json) records the same
    model digest and `n` rows, else `compute()`d and written there with the sidecar."""
    path = Path(path)
    side = path.with_suffix(".json")
    timing = {} if timing is None else timing
    if path.exists() and side.exists():
        meta = json.loads(side.read_text())
        if meta.get("model_digest") == digest and meta.get("n") == n:
            emb = np.load(path)
            if len(emb) == n:
                timing["query_embeddings"] = "reused"
                log(f"query embeddings read from {path} (model digest {digest[:12]})")
                return emb
    t0 = time.time()
    emb = np.asarray(compute(), dtype=np.float32)
    if len(emb) != n:
        raise ValueError(f"{len(emb)} query embeddings for {n} spectra")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, emb)
    side.write_text(json.dumps({"model_digest": digest, "n": int(n), "dim": int(emb.shape[1]) if emb.ndim == 2 else None}) + "\n")
    timing["embed_queries_s"] = round(time.time() - t0, 1)
    log(f"embedded {n:,} query spectra into {path} ({timing['embed_queries_s']} s)")
    return emb


def keys_and_compositions_readonly(smiles_list, processes: int = 12, stats: dict | None = None) -> dict:
    """benchmark.scorer.keys_and_compositions without writing its disk cache (a tagged build leaves build/ as it found
    it): the SMILES the cache holds are read from it, the others computed in memory by the scorer's own
    key_and_composition (the same process pool above 2,000 of them)."""
    from multiprocessing import get_context
    from benchmark import scorer
    uniq = sorted({s for s in smiles_list if isinstance(s, str) and s})
    cache = {}
    if scorer.KEY_CACHE.exists():
        c = pd.read_parquet(scorer.KEY_CACHE)
        cache = dict(zip(c["smiles"], zip(c["key"], c["composition"])))
    todo = [s for s in uniq if s not in cache]
    if todo:
        if len(todo) < 2000 or processes <= 1:
            new = [scorer.key_and_composition(s) for s in todo]
        else:
            with get_context("spawn").Pool(processes) as pool:
                new = pool.map(scorer.key_and_composition, todo, chunksize=200)
        cache.update(zip(todo, new))
    if stats is not None:
        stats["keys_computed_not_cached"] = len(todo)
    return {s: cache[s] for s in uniq}


def union_cache_serves(cache: Path, masses, ppm: float, tiers: str = "AB") -> bool:
    """Whether pool.windows.cached_windows would serve this request from `cache` (and so not write it)."""
    from pool.windows import masses_digest
    cache = Path(cache)
    if not cache.exists():
        return False
    meta = {k.decode(): v.decode() for k, v in (pq.read_schema(cache).metadata or {}).items()}
    return meta.get("masses_digest") == masses_digest(masses) and float(meta.get("ppm", -1)) >= ppm and set(tiers) <= set(meta.get("tiers", ""))


# ------------------------------------------------------------------------------------------------------- fingerprints

def concat_fingerprints(sets):
    """One FingerprintSet of disjoint sets, in order."""
    from ranker.structures import FingerprintSet
    sets = [s for s in sets if s is not None]
    keys = [k for s in sets for k in s.keys]
    lengths = np.concatenate([np.diff(s.offsets) for s in sets]) if sets else np.zeros(0, np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    cat = lambda name, dt: np.concatenate([getattr(s, name) for s in sets]) if sets else np.zeros(0, dt)  # noqa: E731
    failures = sorted(set().union(*[set(s.failures) for s in sets])) if sets else []
    return FingerprintSet(keys, offsets, cat("idx", np.uint16), cat("cnt", np.uint16), cat("mass", np.float64), failures)


def tier_b_fingerprints(tier: int, keys: np.ndarray, smiles_of_rows, rows: np.ndarray, processes: int, timing: dict, write: bool = True):
    """The fingerprints of the tier-B window rows `rows` (union rows; `keys` their keys), from the per-tier cache
    build/ranker/fingerprints/pool_B_t{tier}.parquet, computed with FingerprintSet.compute in chunks of FP_CHUNK on
    `processes` processes for the rows it lacks (parse failures are remembered and skipped). With `write` False (a
    tagged build) the rows it lacks are computed in memory and the cache is left as it is."""
    from ranker.structures import FingerprintSet
    path = FINGERPRINTS / f"pool_B_t{tier}.parquet"
    t0 = time.time()
    have = FingerprintSet.read(path) if path.exists() else None
    index = have.index if have is not None else {}
    failures = set(have.failures) if have is not None else set()
    todo = np.array([r for r, k in zip(rows, keys) if k not in index and k not in failures], dtype=np.int64)
    log(f"tier {tier}: {len(rows):,} tier-B window rows, {len(rows) - len(todo):,} fingerprinted already ({path.name}), {len(todo):,} to do")
    parts = [have]
    for i in range(0, len(todo), FP_CHUNK):
        chunk = todo[i:i + FP_CHUNK]
        c0 = time.time()
        parts.append(FingerprintSet.compute(list(keys_of_rows(chunk)), smiles_of_rows(chunk), processes))
        log(f"tier {tier}: fingerprinted {min(i + FP_CHUNK, len(todo)):,} of {len(todo):,} ({time.time() - c0:.0f} s for this chunk, {len(parts[-1].failures)} failures)")
    fps = concat_fingerprints(parts) if len(todo) else have
    if len(todo) and write:
        fps.write(path)
    timing["fingerprints_s"] = round(time.time() - t0, 1)
    timing["fingerprints_computed"] = int(len(todo))
    return fps


_KEYS = None  # the union's keys, set by build_tier for keys_of_rows


def keys_of_rows(rows):
    return _KEYS[np.asarray(rows, dtype=np.int64)]


# -------------------------------------------------------------------------------------------------------- the scoring

def score_windows(tier: int, inp: dict, wp: WindowedPool, model, emb_a, fps, ppm: float, s1_weights: dict, timing: dict, spectra: bool = True) -> dict:
    """One pass over the molecules in mass order, in groups whose windows span at most GROUP_ROWS union rows: the group's
    candidate vectors (tier A from the precomputed float16 file; tier B embedded from the fingerprints with
    ranker.embed.embed_structures on the CPU and rounded to float16 like the precomputed file), then per molecule the
    per-spectrum cosines against its query embeddings, combined by mean, max and the S1-weighted mean. Rows without an
    embedding (a tier-A key missing from the file, a tier-B SMILES RDKit cannot parse) are left out of the window, as
    the first round leaves out tier-A keys without an embedding. Returns ragged arrays over every window row; the
    per-spectrum cosines at 5 ppm only with `spectra` (a tagged build does not keep them)."""
    from ranker.data import adduct_polarity
    from ranker.embed import embed_structures
    ids, masses, q_of, queries = inp["ids"], inp["masses"], inp["q_of"], inp["queries"]
    lo, hi = wp.window_bounds(masses, ppm)
    lo5, hi5 = wp.window_bounds(masses, BASE_PPM)
    order = np.argsort(masses, kind="stable")
    groups, cur, c_lo, c_hi = [], [], None, None
    for i in order:
        if cur and max(c_hi, hi[i]) - min(c_lo, lo[i]) > GROUP_ROWS:
            groups.append(cur)
            cur = []
        if not cur:
            c_lo, c_hi = lo[i], hi[i]
        cur.append(i)
        c_lo, c_hi = min(c_lo, lo[i]), max(c_hi, hi[i])
    if cur:
        groups.append(cur)
    d = int(emb_a.vectors.shape[1])
    out = {k: [] for k in ("mol", "union_row", "mean", "max", "s1")}
    spec = {k: [] for k in ("mol", "spectrum_index", "union_row", "cosine")}
    adducts = sorted({s["adduct"] for m in ids for s in queries[m]})
    add_code = {a: i for i, a in enumerate(adducts)}
    spec_add = []
    t_a = t_b = t_cos = 0.0
    n_b_embedded = n_a_missing = n_b_missing = 0
    prev = None  # (r0, r1, vec, ok, done) of the previous group, reused where the groups overlap
    t_start = time.time()
    for gi, g in enumerate(groups):
        r0, r1 = int(lo[g].min()), int(hi[g].max())
        n = r1 - r0
        need = np.zeros(n, bool)
        for i in g:
            need[lo[i] - r0:hi[i] - r0] = True
        vec = np.zeros((n, d), np.float32)
        ok = np.zeros(n, bool)
        done = np.zeros(n, bool)
        if prev is not None:
            p0, p1, pvec, pok, pdone = prev
            a, b = max(r0, p0), min(r1, p1)
            if a < b:
                vec[a - r0:b - r0] = pvec[a - p0:b - p0]
                ok[a - r0:b - r0] = pok[a - p0:b - p0]
                done[a - r0:b - r0] = pdone[a - p0:b - p0]
        todo = r0 + np.flatnonzero(need & ~done)
        is_a = wp.tier[todo] == "A"
        t0 = time.time()
        rows_a = todo[is_a]
        if len(rows_a):
            v, present = emb_a.get(list(wp.keys[rows_a]))
            vec[rows_a[present] - r0] = v
            ok[rows_a[present] - r0] = True
            n_a_missing += int((~present).sum())
        t_a += time.time() - t0
        t0 = time.time()
        rows_b = todo[~is_a]
        if len(rows_b):
            present = np.fromiter((k in fps.index for k in wp.keys[rows_b]), bool, len(rows_b))
            n_b_missing += int((~present).sum())
            rb = rows_b[present]
            if len(rb):
                vec[rb - r0] = embed_structures(model, fps, list(wp.keys[rb]), device="cpu").astype(np.float16).astype(np.float32)
                ok[rb - r0] = True
                n_b_embedded += len(rb)
        t_b += time.time() - t0
        done[todo - r0] = True
        t0 = time.time()
        for i in g:
            mid = ids[i]
            w = np.arange(lo[i], hi[i])
            w = w[ok[w - r0]]
            q = q_of[mid]
            if len(w) == 0:
                continue
            sims = q @ vec[w - r0].T  # (n spectra, k candidates)
            wts = np.array([s1_weights.get(s["adduct"], 1.0) for s in queries[mid]], np.float32)
            out["mol"].append(np.full(len(w), i, np.int32))
            out["union_row"].append(w.astype(np.int64))
            out["mean"].append(sims.mean(axis=0).astype(np.float32))
            out["max"].append(sims.max(axis=0).astype(np.float32))
            out["s1"].append((wts @ sims / wts.sum()).astype(np.float32))
            in5 = (w >= lo5[i]) & (w < hi5[i])
            if spectra and in5.any():
                k5 = int(in5.sum())
                nq = len(q)
                spec["mol"].append(np.full(nq * k5, i, np.int32))
                spec["spectrum_index"].append(np.repeat(np.arange(nq, dtype=np.int16), k5))
                spec["union_row"].append(np.tile(w[in5], nq))
                spec["cosine"].append(sims[:, in5].ravel().astype(np.float32))
                spec_add.append(np.repeat(np.array([add_code[s["adduct"]] for s in queries[mid]], np.int16), k5))
        t_cos += time.time() - t0
        prev = (r0, r1, vec, ok, done)
        if gi % max(1, len(groups) // 10) == 0 or gi == len(groups) - 1:
            log(f"tier {tier}: group {gi + 1} of {len(groups)} ({sum(len(x) for x in out['mol']):,} window rows so far, {time.time() - t_start:.0f} s; "
                f"tier A lookups {t_a:.0f} s, tier-B embedding {t_b:.0f} s for {n_b_embedded:,} rows, cosines {t_cos:.0f} s)")
    timing.update({"score_lookup_A_s": round(t_a, 1), "score_embed_B_s": round(t_b, 1), "score_cosines_s": round(t_cos, 1), "score_total_s": round(time.time() - t_start, 1),
                   "groups": len(groups), "tier_B_rows_embedded": n_b_embedded})
    cat = lambda v, dt: np.concatenate(v) if v else np.zeros(0, dt)  # noqa: E731
    w = {k: cat(out[k], np.float32 if k in COMBINES else np.int64) for k in out}
    w["mol"] = w["mol"].astype(np.int32)
    s = {k: cat(spec[k], np.float32 if k == "cosine" else np.int64) for k in spec}
    s["adduct_code"] = cat(spec_add, np.int16)
    s["adducts"] = adducts
    s["polarity_of_code"] = [adduct_polarity(a) for a in adducts]
    return {"windows": w, "spectra": s, "missing": {"tier_A_rows_without_embedding": n_a_missing, "tier_B_rows_without_fingerprint": n_b_missing}}


def ranks_within(mol: np.ndarray, score: np.ndarray, tie: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """1-based rank of each masked row within its molecule by score descending, ties by `tie` ascending (the window
    order); 0 for unmasked rows."""
    idx = np.flatnonzero(mask)
    o = idx[np.lexsort((tie[idx], -score[idx].astype(np.float64), mol[idx]))]
    m = mol[o]
    new = np.r_[True, m[1:] != m[:-1]] if len(m) else np.zeros(0, bool)
    first = np.flatnonzero(new)
    grp = np.cumsum(new) - 1
    r = np.zeros(len(mol), np.int64)
    r[o] = np.arange(len(o)) - first[grp] + 1
    return r


def deep_keep(mol: np.ndarray, rank: np.ndarray, in_win: np.ndarray, never_demoted: np.ndarray, top: int = TOP) -> np.ndarray:
    """Rule (2) of the module docstring: the window rows ranked below `top` with fewer than `top` rows that are never
    demoted (`never_demoted`) between rank top + 1 and their own rank."""
    deep = in_win & (rank > top)
    idx = np.flatnonzero(deep)
    o = idx[np.lexsort((rank[idx], mol[idx]))]
    nd = never_demoted[o].astype(np.int64)
    m = mol[o]
    new = np.r_[True, m[1:] != m[:-1]] if len(m) else np.zeros(0, bool)
    csum = np.cumsum(nd)
    base = np.repeat(csum[new] - nd[new], np.diff(np.r_[np.flatnonzero(new), len(o)]))
    before = csum - nd - base
    keep = np.zeros(len(mol), bool)
    keep[o] = before < top
    return keep


def per_molecule_max(mol: np.ndarray, values: np.ndarray, n: int, mask: np.ndarray) -> np.ndarray:
    out = np.full(n, -np.inf)
    np.maximum.at(out, mol[mask], values[mask])
    return out


# ------------------------------------------------------------------------------------------------------------ the build

def build_tier(tier: int, ppm: float, processes: int, would_be: pd.Series, s1_weights: dict, model, emb_a, counts: dict, tag: str | None = None,
               same_ranker: bool = True) -> dict:
    """One tier's tables. `tag`: another checkpoint's build (the module docstring: tagged outputs, the shared caches
    read only, no per-spectrum table); `same_ranker`: the checkpoint is final30's file, so the sanity checks compare
    scores with the first round's table."""
    global _KEYS
    from benchmark.scorer import keys_and_compositions
    from predict.submission import split_guesses
    from ranker.score import visible_library_keys
    timing: dict = {}
    t_tier = time.time()
    t0 = time.time()
    inp = tier_inputs(tier, model, tag, timing)
    if tag is not None:  # the untagged record keeps its keys
        timing["inputs_s"] = round(time.time() - t0, 1)
    answers, ids, masses = inp["answers"], inp["ids"], inp["masses"]
    n_mol = len(ids)
    wb = would_be.reindex(answers["molecule_id"]).to_numpy()
    query_check = None
    if tag is not None and same_ranker:  # final30 re-embedded: against the first round's saved file
        ref = np.load(query_embeddings_path(tier))
        d = np.abs(inp["embeddings"].astype(np.float64) - ref.astype(np.float64)) if ref.shape == inp["embeddings"].shape else None
        query_check = {"rows": int(len(ref)), "same_shape": d is not None, "max_abs_difference": float(d.max()) if d is not None and d.size else None,
                       "identical": bool(d is not None and (d == 0).all())}
        log(f"tier {tier}: the re-embedded query spectra against {query_embeddings_path(tier).name}: {query_check}")
    # 1. the window union at 10 ppm, through the cache
    t0 = time.time()
    st: dict = {}
    if tag is not None and not union_cache_serves(union_path(tier), masses, UNION_PPM, "AB"):
        raise ValueError(f"tier {tier}: {union_path(tier)} does not serve the 10 ppm windows; a tagged build only reads it (run the untagged build first)")
    union = cached_windows(union_path(tier), POOL, masses, UNION_PPM, "AB", log, st)
    wp = WindowedPool(union)
    _KEYS = wp.keys
    timing["read_windows_s"] = round(time.time() - t0, 1)
    del union
    reader = dict(st)
    # 2. the tier-B fingerprints of the rows in some window at the build ppm
    lo, hi = wp.window_bounds(masses, ppm)
    in_any = np.zeros(wp.n, bool)
    for a, b in zip(lo, hi):
        in_any[a:b] = True
    rows_b = np.flatnonzero(in_any & (wp.tier == "B"))
    fps = tier_b_fingerprints(tier, wp.keys[rows_b], lambda r: wp.smiles_at(r), rows_b, processes, timing, write=tag is None)
    # 3. the per-spectrum cosines and the three combinations
    scored = score_windows(tier, inp, wp, model, emb_a, fps, ppm, s1_weights, timing, spectra=tag is None)
    del fps
    W, S = scored["windows"], scored["spectra"]
    mol, urow = W["mol"].astype(np.int64), W["union_row"]
    pool_tier = wp.tier[urow]
    keys = wp.keys[urow]
    t0 = time.time()
    # the windows at each ppm (exact: the same searchsorted bounds on the union)
    in_ppm = {}
    for p in PPMS:
        if p > ppm:
            continue
        a, b = wp.window_bounds(masses, p)
        in_ppm[p] = (urow >= a[mol]) & (urow < b[mol])
    answer_key = answers["molecule_key"].to_numpy(dtype=object)
    is_answer_key = keys == answer_key[mol]
    retier_b = (wb[mol] == "B") & is_answer_key  # provisional: completed with the scorer's accepted rows below
    # the visible library keys of every condition (union for rule 2), and the hits of the first round's table
    visible = {c: visible_library_keys(tier, c, COMBINED, RANKER_BUILD, log) for c in CONDITIONS}
    union_visible = set().union(*visible.values())
    in_u = np.fromiter((k in union_visible for k in keys), bool, len(keys)) if len(keys) else np.zeros(0, bool)
    a_table = pd.read_parquet(MERGE_BUILD / f"features_t{tier}.parquet")
    hits = a_table[a_table["is_library_hit"]].copy()
    tier_out_pre = {"would_be_B_with_other_accepted_tier_A_rows": None}
    code_of = {m: i for i, m in enumerate(ids)}
    hit_pairs = set(zip(hits["molecule_id"].map(code_of), hits["candidate_key"]))
    is_hit_any = np.fromiter(((int(m), k) in hit_pairs for m, k in zip(mol, keys)), bool, len(keys)) if len(keys) else np.zeros(0, bool)
    # 4. ranks: the whole window (AB) and tier A re-tiered per ppm and combination (T1, T5); tier A as in the first round
    #    and tier B re-tiered at the base (the sanity check, T4); the rows to score are their first 25
    ranks, scored_rows = {}, np.zeros(len(mol), bool)
    for p, win in in_ppm.items():
        for c in COMBINES:
            scopes = [("AB", None), ("A_retier", (pool_tier == "A") & ~retier_b)]
            if p == BASE_PPM and c == "mean":
                scopes += [("A", pool_tier == "A"), ("B_retier", (pool_tier == "B") | retier_b)]
            for scope, mask in scopes:
                r = ranks_within(mol, W[c], urow, win if mask is None else win & mask)
                ranks[(p, c, scope)] = r
                scored_rows |= (r >= 1) & (r <= (TOP if scope == "AB" else TOP + 1))  # one more: the scorer may move one more accepted row out of tier A
    keep = {}
    for p, win in in_ppm.items():
        r = ranks[(p, "mean", "AB")]
        keep[p] = win & ((r <= TOP) | deep_keep(mol, r, win, ~in_u) | is_hit_any | is_answer_key)
        scored_rows |= keep[p]
    scored_rows |= is_answer_key
    timing["ranks_s"] = round(time.time() - t0, 1)
    # 5. the scorer's keys and compositions on the scored rows and the answers
    t0 = time.time()
    s_idx = np.flatnonzero(scored_rows)
    s_smiles = wp.smiles_at(urow[s_idx])
    answer_smiles = [s for smi in answers["smiles"] for s in split_guesses(smi)]
    if tag is None:
        kc = keys_and_compositions(s_smiles + answer_smiles, processes)
    else:
        kc = keys_and_compositions_readonly(s_smiles + answer_smiles, processes, timing)
    acc = answer_sets(answers, kc)
    metric_key = np.full(len(mol), None, dtype=object)
    composition = np.full(len(mol), None, dtype=object)
    is_answer = np.zeros(len(mol), bool)
    smiles_col = np.full(len(mol), None, dtype=object)
    for j, s in zip(s_idx, s_smiles):
        k, comp = kc[s]
        metric_key[j], composition[j], smiles_col[j] = k, comp, s
        is_answer[j] = k is not None and (k, comp) in acc[ids[mol[j]]]
    timing["keys_and_compositions_s"] = round(time.time() - t0, 1)
    timing["scored_rows"] = int(len(s_idx))
    retier_b = (wb[mol] == "B") & (is_answer | is_answer_key)
    for p in keep:  # rule (4): the accepted rows the scorer found
        keep[p] |= in_ppm[p] & is_answer
    # the re-tiered ranks must not have run past the scored rows (the extra rank of step 4 covers one accepted row per
    # would-be-B molecule; more would need a second pass)
    extra = np.bincount(mol[retier_b & (pool_tier == "A") & ~is_answer_key], minlength=n_mol)
    if extra.max(initial=0) > 1:
        raise ValueError(f"tier {tier}: {int((extra > 1).sum())} would-be-B molecules have more than one accepted tier-A row besides their own")
    # 6. T0 coverage and the window facts per ppm (from every window row)
    t0 = time.time()
    other_acc = np.zeros(n_mol, bool)
    other_acc[mol[(pool_tier == "A") & is_answer & ~is_answer_key]] = True
    tier_out_pre["would_be_B_with_other_accepted_tier_A_rows"] = int((other_acc & (wb == "B")).sum())
    tier_out = {**tier_out_pre, "molecules": n_mol, "spectra": int(sum(len(inp["queries"][m]) for m in ids)), "build_ppm": ppm, "reader": reader,
                "window_rows": int(len(mol)), **scored["missing"], "would_be": {k: int(v) for k, v in pd.Series(wb).value_counts().items()}}
    if query_check is not None:
        tier_out["query_embeddings_vs_first_round"] = query_check
    tier_out["t0"] = t0_coverage(answers, wb, mol, pool_tier, retier_b, is_answer_key, is_answer, scored_rows, in_ppm, n_mol)
    # 7. the tables
    write_windows(tier, ids, mol, urow, keys, pool_tier, retier_b, W, in_ppm, scored_rows, is_answer, is_answer_key, tag)
    tier_out["tables"] = {}
    for p in in_ppm:
        tier_out["tables"][f"{p:g}ppm"] = write_features(tier, p, inp, wb, mol, urow, keys, pool_tier, retier_b, W, in_ppm[p], keep[p], ranks[(p, "mean", "AB")],
                                                        is_answer, is_answer_key, smiles_col, metric_key, composition, hits, visible, tag)
    if BASE_PPM in in_ppm and tag is None:
        write_spectrum_scores(tier, ids, S, wp)
        tier_out["spectrum_score_rows"] = int(len(S["cosine"]))
    timing["write_s"] = round(time.time() - t0, 1)
    # 8. the sanity checks of the page's section 2 that the build can run
    t0 = time.time()
    tier_out["sanity"] = sanity_tier(tier, a_table, ids, wb, mol, keys, pool_tier, W, in_ppm, ranks, is_answer, is_answer_key, scored_rows, same_ranker)
    timing["sanity_s"] = round(time.time() - t0, 1)
    timing["tier_total_s"] = round(time.time() - t_tier, 1)
    tier_out["timing_s"] = timing
    log(f"tier {tier}: built in {timing['tier_total_s']} s")
    return tier_out


def t0_coverage(answers, wb, mol, pool_tier, retier_b, is_answer_key, is_answer, scored, in_ppm, n_mol) -> dict:
    """T0: per ppm, pool (A re-tiered, A as in the first round, AB), slice and would-be group, the molecules whose answer
    is in the window by the answer's pool key and by the scorer's rule (among the scored rows), and the window sizes."""
    out = {}
    groups = {"all": np.ones(n_mol, bool), "would_be_A": wb == "A", "would_be_B": wb == "B", "would_be_3": wb == "3"}
    for s in sorted(set(answers["slice"])):
        groups[f"slice_{s}"] = answers["slice"].to_numpy() == s
    for p, win in in_ppm.items():
        res = {}
        for pool, mask in (("A", win & (pool_tier == "A") & ~retier_b), ("A_first_round", win & (pool_tier == "A")), ("AB", win)):
            key_in = np.zeros(n_mol, bool)
            key_in[mol[mask & is_answer_key]] = True
            sc_in = np.zeros(n_mol, bool)
            sc_in[mol[mask & is_answer]] = True
            size = np.bincount(mol[mask], minlength=n_mol)
            res[pool] = {g: {"n": int(m.sum()), "answer_key_in_window": int(key_in[m].sum()), "answer_in_window_scorer": int(sc_in[m].sum()),
                             "window_size_median": float(np.median(size[m])) if m.any() else None, "window_size_p90": float(np.percentile(size[m], 90)) if m.any() else None,
                             "window_size_mean": round(float(size[m].mean()), 1) if m.any() else None, "empty": int((size[m] == 0).sum())} for g, m in groups.items()}
        out[f"{p:g}ppm"] = res
    return out


def write_windows(tier, ids, mol, urow, keys, pool_tier, retier_b, W, in_ppm, scored, is_answer, is_answer_key, tag: str | None = None) -> None:
    cols = {"mol": pa.array(mol.astype(np.int32)), "molecule_id": pa.array(np.asarray(ids, dtype=object)[mol], pa.string()).dictionary_encode(),
            "union_row": pa.array(urow.astype(np.int64)), "candidate_key": pa.array(keys, pa.string()), "pool_tier": pa.array(pool_tier, pa.string()).dictionary_encode(),
            "retier_b": pa.array(retier_b), "ranker_mean": pa.array(W["mean"]), "ranker_max": pa.array(W["max"]), "ranker_s1": pa.array(W["s1"]),
            "scored": pa.array(scored), "is_answer": pa.array(is_answer), "is_answer_key": pa.array(is_answer_key)}
    for p, win in in_ppm.items():
        cols[f"in_{p:g}ppm"] = pa.array(win)
    pq.write_table(pa.table(cols), windows_ab_path(tier, tag), compression="zstd")
    log(f"tier {tier}: wrote {windows_ab_path(tier, tag)} ({len(mol):,} rows)")


def write_spectrum_scores(tier, ids, S, wp, tag: str | None = None) -> None:
    from ranker.data import adduct_polarity  # noqa: F401  (the polarity per adduct code is in S)
    adducts = np.array(S["adducts"], dtype=object)
    pol = np.array(S["polarity_of_code"], dtype=object)
    code = S["adduct_code"].astype(np.int64)
    t = pa.table({"mol": pa.array(S["mol"].astype(np.int32)), "molecule_id": pa.array(np.asarray(ids, dtype=object)[S["mol"]], pa.string()).dictionary_encode(),
                  "spectrum_index": pa.array(S["spectrum_index"].astype(np.int16)), "union_row": pa.array(S["union_row"].astype(np.int64)),
                  "cosine": pa.array(S["cosine"]), "adduct": pa.DictionaryArray.from_arrays(pa.array(code.astype(np.int32)), pa.array(list(adducts), pa.string())),
                  "polarity": pa.DictionaryArray.from_arrays(pa.array(code.astype(np.int32)), pa.array(list(pol), pa.string()))})
    pq.write_table(t, spectrum_scores_ab_path(tier, tag), compression="zstd")
    log(f"tier {tier}: wrote {spectrum_scores_ab_path(tier, tag)} ({t.num_rows:,} rows)")


def write_features(tier, ppm, inp, wb, mol, urow, keys, pool_tier, retier_b, W, win, keep, rank, is_answer, is_answer_key, smiles_col, metric_key, composition, hits, visible,
                   tag: str | None = None) -> dict:
    """The section-3 table at `ppm` on the kept rows, one block per condition: the kept window rows joined with the
    condition's library hits (from the first round's table; the library side does not depend on the pool), hits outside
    the window as rows of their own, the per-molecule facts computed on the whole window."""
    answers, ids = inp["answers"], inp["ids"]
    n_mol = len(ids)
    # per-molecule facts on the whole window
    size = np.bincount(mol[win], minlength=n_mol)
    size_a = np.bincount(mol[win & (pool_tier == "A")], minlength=n_mol)
    first = np.full(n_mol, np.nan)
    second = np.full(n_mol, np.nan)
    first[mol[win & (rank == 1)]] = W["mean"][win & (rank == 1)]
    second[mol[win & (rank == 2)]] = W["mean"][win & (rank == 2)]
    margin = first - second
    kept_n = np.bincount(mol[keep], minlength=n_mol)
    aiw_key = np.zeros(n_mol, bool)
    aiw_key[mol[win & is_answer_key]] = True
    aiw = np.zeros(n_mol, bool)
    aiw[mol[keep & is_answer]] = True
    k = np.flatnonzero(keep)
    # window index: the position among the window's embedded rows in pool order (the first round's definition)
    widx = np.zeros(len(mol), np.int64)
    wi = np.flatnonzero(win)
    o = wi[np.lexsort((urow[wi], mol[wi]))]
    m_o = mol[o]
    new = np.r_[True, m_o[1:] != m_o[:-1]] if len(m_o) else np.zeros(0, bool)
    firsts = np.flatnonzero(new)
    widx[o] = np.arange(len(o)) - firsts[np.cumsum(new) - 1]
    base = pd.DataFrame({"molecule_id": np.asarray(ids, dtype=object)[mol[k]], "candidate_key": keys[k], "candidate_smiles": smiles_col[k],
                         "ranker_mean": W["mean"][k], "ranker_max": W["max"][k], "ranker_s1": W["s1"][k], "ranker_rank": rank[k], "window_index": widx[k],
                         "is_answer": is_answer[k], "composition": composition[k], "candidate_metric_key": metric_key[k], "pool_tier": pool_tier[k],
                         "retier_b": retier_b[k], "union_row": urow[k]})
    if base["candidate_smiles"].isna().any():
        raise ValueError("a kept row was not scored")
    mol_facts = pd.DataFrame({"molecule_id": ids, "window_size": size, "window_size_A": size_a, "window_size_B": size - size_a, "margin": margin,
                              "top_score": first, "n_dropped": size - kept_n, "answer_in_window": aiw, "answer_key_in_window": aiw_key, "would_be": wb})
    meta = answers[["molecule_id"] + ANSWER_COLUMNS]
    parts = []
    hit_cols = ["molecule_id", "candidate_key", "best_cosine", "sum_cosine", "n_spectra_rows", "n_spectra_matching", "lib_rank"]
    for cond in CONDITIONS:
        h = hits[hits["condition"] == cond]
        f = base.merge(h[hit_cols], on=["molecule_id", "candidate_key"], how="outer", indicator=True)
        f["in_window"] = f["_merge"].isin(["both", "left_only"])
        f["is_library_hit"] = f["_merge"].isin(["both", "right_only"])
        out_hits = f["_merge"] == "right_only"
        if out_hits.any():  # hits outside the window: SMILES, keys and is_answer from the first round's table (the same scorer)
            src = h.set_index(["molecule_id", "candidate_key"])
            idx = pd.MultiIndex.from_frame(f.loc[out_hits, ["molecule_id", "candidate_key"]])
            for c in ("candidate_smiles", "is_answer", "composition", "candidate_metric_key"):
                f.loc[out_hits, c] = src[c].reindex(idx).to_numpy()
            f.loc[out_hits, "pool_tier"] = "A"
            f.loc[out_hits, "retier_b"] = False
            f.loc[out_hits, "union_row"] = -1
        f = f.drop(columns="_merge")
        f["condition"] = cond
        for c in ("best_cosine", "sum_cosine"):
            f[c] = f[c].fillna(0.0)
        for c in ("n_spectra_rows", "n_spectra_matching", "lib_rank", "ranker_rank"):
            f[c] = f[c].fillna(0).astype(np.int64)
        f["window_index"] = f["window_index"].fillna(-1).astype(np.int64)
        f["union_row"] = f["union_row"].astype(np.int64)
        f["is_answer"] = f["is_answer"].astype(bool)
        f["retier_b"] = f["retier_b"].astype(bool)
        f["library_visible"] = f["candidate_key"].isin(visible[cond])
        # the answer re-tiering is a class-2 reading; under the class-1 conditions every candidate keeps its pool tier
        f["candidate_tier"] = candidate_tier(cond, f["pool_tier"].to_numpy(), f["retier_b"].to_numpy())
        f = f.merge(mol_facts, on="molecule_id", how="left").merge(meta, on="molecule_id", how="left")
        parts.append(f)
    feats = pd.concat(parts, ignore_index=True)
    feats["ppm"] = ppm
    feats = feats[TABLE_COLUMNS + ["retier_b"]].sort_values(["condition", "molecule_id", "candidate_key"], kind="stable").reset_index(drop=True)
    path = features_ab_path(tier, ppm, tag)
    feats.to_parquet(path, index=False)
    log(f"tier {tier}: wrote {path} ({len(feats):,} rows; {int(keep.sum()):,} of {int(win.sum()):,} window rows kept)")
    c = {"rows": int(len(feats)), "window_rows": int(win.sum()), "kept_window_rows": int(keep.sum()), "empty_windows": int((size == 0).sum()),
         "window_size_median": float(np.median(size)), "window_size_p90": float(np.percentile(size, 90)), "window_size_mean": round(float(size.mean()), 1),
         "answer_key_in_window": int(aiw_key.sum()), "answer_in_window_scorer": int(aiw.sum()), "digest": table_digest(feats)}
    c["conditions"] = {cond: {"rows": int((feats["condition"] == cond).sum()), "library_hits": int(((feats["condition"] == cond) & feats["is_library_hit"]).sum()),
                              "hits_in_window": int(((feats["condition"] == cond) & feats["is_library_hit"] & feats["in_window"]).sum())} for cond in CONDITIONS}
    return c


def candidate_tier(condition: str, pool_tier: np.ndarray, retier_b: np.ndarray) -> np.ndarray:
    """The candidate's tier in the AB table: its pool tier, except that under class 2 the accepted answers of the
    would-be-B molecules (`retier_b`) are tier B (on the hidden test a class-2 molecule is not a library molecule).
    Under the class-1 conditions the answer is a library molecule, hence tier A: nothing is re-tiered."""
    pool_tier = np.asarray(pool_tier, dtype=object)
    return np.where((condition == "class2") & np.asarray(retier_b, bool), "B", pool_tier).astype(object)


def table_digest(feats: pd.DataFrame) -> str:
    """A content digest of a features table (the columns every experiment reads), to compare two builds."""
    cols = ["condition", "molecule_id", "candidate_key", "in_window", "is_library_hit", "best_cosine", "ranker_mean", "ranker_rank", "window_size", "is_answer", "candidate_tier"]
    h = hashlib.sha256()
    for c in cols:
        h.update(pd.util.hash_pandas_object(feats[c], index=False).to_numpy().tobytes())
    return h.hexdigest()


def sanity_tier(tier, a_table, ids, wb, mol, keys, pool_tier, W, in_ppm, ranks, is_answer, is_answer_key, scored, same_ranker: bool = True) -> dict:
    """The build-side checks: (a) the tier-A rows of the 5 ppm AB windows are the first round's windows, with its
    ranker_mean within float16 precision and its ranks among tier-A rows; (b) the answer in the window (by key) for the
    would-be-A molecules is unchanged; (c) the window-size median; (f) the ranker alone on the tier-A rows (no
    re-tiering) reproduces the first round's MRR@25 on tier A. The first round's table is final30's: with
    `same_ranker` False (another checkpoint) (a) checks the rows only and (f) is recorded without a verdict."""
    out = {}
    win = in_ppm[BASE_PPM]
    c2 = a_table[(a_table["condition"] == "class2") & a_table["in_window"]]
    code_of = {m: i for i, m in enumerate(ids)}
    a_rows = np.flatnonzero(win & (pool_tier == "A"))
    ab = pd.DataFrame({"mol": mol[a_rows], "candidate_key": keys[a_rows], "mean_ab": W["mean"][a_rows], "max_ab": W["max"][a_rows],
                       "rank_a_in_ab": ranks[(BASE_PPM, "mean", "A")][a_rows]})
    first = pd.DataFrame({"mol": c2["molecule_id"].map(code_of).to_numpy(), "candidate_key": c2["candidate_key"].to_numpy(), "mean_a": c2["ranker_mean"].to_numpy(),
                          "max_a": c2["ranker_max"].to_numpy(), "rank_a": c2["ranker_rank"].to_numpy()})
    j = ab.merge(first, on=["mol", "candidate_key"], how="outer", indicator=True)
    both = j["_merge"] == "both"
    d_mean = np.abs(j.loc[both, "mean_ab"].to_numpy(np.float64) - j.loc[both, "mean_a"].to_numpy(np.float64))
    d_max = np.abs(j.loc[both, "max_ab"].to_numpy(np.float64) - j.loc[both, "max_a"].to_numpy(np.float64))
    out["tier_A_rows_vs_first_round"] = {"ab_tier_A_window_rows": int(len(ab)), "first_round_window_rows": int(len(first)), "matched": int(both.sum()),
                                         "only_in_ab": int((j["_merge"] == "left_only").sum()), "only_in_first_round": int((j["_merge"] == "right_only").sum()),
                                         "ranker_mean_max_abs_difference": float(d_mean.max()) if len(d_mean) else 0.0,
                                         "ranker_max_max_abs_difference": float(d_max.max()) if len(d_max) else 0.0,
                                         "rank_among_tier_A_differs": int((j.loc[both, "rank_a_in_ab"] != j.loc[both, "rank_a"]).sum()),
                                         "rule": "same rows; ranker_mean within float16 precision (5e-4)",
                                         "pass": bool(both.all() and (len(d_mean) == 0 or d_mean.max() <= 5e-4))}
    if not same_ranker:
        out["tier_A_rows_vs_first_round"].update({"rule": "same rows (another checkpoint: its scores and ranks are not final30's)", "pass": bool(both.all())})
    # (b) coverage of the would-be-A molecules, A against AB, by the answer's pool key and by the scorer
    n_mol = len(ids)
    aiw = {}
    for name, mask in (("A", win & (pool_tier == "A")), ("AB", win)):
        k = np.zeros(n_mol, bool)
        k[mol[mask & is_answer_key]] = True
        s = np.zeros(n_mol, bool)
        s[mol[mask & is_answer]] = True
        aiw[name] = (k, s)
    # the first round's table has no row for a molecule with an empty window and no hit: not covered
    first_aiw = a_table.drop_duplicates("molecule_id").set_index("molecule_id")["answer_key_in_window"].reindex(ids).fillna(False).to_numpy(bool)
    wa = wb == "A"
    out["answer_in_window_would_be_A"] = {"first_round_A_key": int(first_aiw[wa].sum()), "A_key": int(aiw["A"][0][wa].sum()), "AB_key": int(aiw["AB"][0][wa].sum()),
                                          "A_scorer": int(aiw["A"][1][wa].sum()), "AB_scorer": int(aiw["AB"][1][wa].sum()),
                                          "molecules_without_a_first_round_row": int(len(ids) - a_table["molecule_id"].nunique()),
                                          "rule": "by the answer's pool key: A and AB equal the first round on every would-be-A molecule",
                                          "pass": bool((aiw["AB"][0][wa] == first_aiw[wa]).all() and (aiw["A"][0][wa] == first_aiw[wa]).all())}
    size = np.bincount(mol[win], minlength=n_mol)
    out["window_size_5ppm"] = {"median": float(np.median(size)), "p90": float(np.percentile(size, 90)), "mean": round(float(size.mean()), 1),
                               "expected_median": "near 1,900 (results/pool/README.md: 1908.5 at the tier-1 answers' masses)"}
    # (f) R0 on the tier-A rows (no re-tiering) against the first round's table
    r = ranks[(BASE_PPM, "mean", "A")]
    top = (r >= 1) & (r <= TOP)
    if not scored[top].all():
        raise ValueError("an unscored row in the first 25")
    best = np.full(n_mol, TOP + 1)
    np.minimum.at(best, mol[top & is_answer], r[top & is_answer])
    rr = np.where(best <= TOP, 1.0 / best, 0.0)
    c2all = a_table[a_table["condition"] == "class2"]
    hit = c2all[c2all["in_window"] & c2all["is_answer"] & (c2all["ranker_rank"] <= TOP)]
    best_a = hit.groupby("molecule_id")["ranker_rank"].min().reindex(ids)
    rr_a = np.where(best_a.notna(), 1.0 / best_a.fillna(1).to_numpy(), 0.0)
    out["R0_tier_A_rows_vs_first_round"] = {"from_ab_windows": round(float(rr.mean()), 4), "first_round_table": round(float(rr_a.mean()), 4),
                                            "molecules_differing": int((np.abs(rr - rr_a) > 1e-12).sum()), "pass": bool(abs(rr.mean() - rr_a.mean()) <= 0.002)}
    if not same_ranker:
        out["R0_tier_A_rows_vs_first_round"].update({"rule": "not applicable: another checkpoint (the first round's table is final30's)", "pass": None})
    log(f"tier {tier} sanity: {json.dumps(out)}")
    return out


def compare_tables(old_path, new_path) -> dict:
    """Two builds of one features table: the same rows, the ranker's mean within float16 precision, the same ranks,
    answers, hits and window sizes."""
    cols = ["condition", "molecule_id", "candidate_key", "in_window", "is_library_hit", "ranker_mean", "ranker_rank", "is_answer", "window_size", "best_cosine"]
    a, b = pd.read_parquet(old_path, columns=cols), pd.read_parquet(new_path, columns=cols)
    j = a.merge(b, on=["condition", "molecule_id", "candidate_key"], how="outer", suffixes=("_old", "_new"), indicator=True)
    both = j[j["_merge"] == "both"]
    d = np.abs(both["ranker_mean_old"].to_numpy(np.float64) - both["ranker_mean_new"].to_numpy(np.float64))
    d = d[np.isfinite(d)]
    out = {"rows_old": int(len(a)), "rows_new": int(len(b)), "only_old": int((j["_merge"] == "left_only").sum()), "only_new": int((j["_merge"] == "right_only").sum()),
           "ranker_mean_max_abs_difference": float(d.max()) if len(d) else 0.0}
    for c in ("ranker_rank", "is_answer", "window_size", "in_window", "is_library_hit", "best_cosine"):
        out[f"{c}_differs"] = int((both[f"{c}_old"] != both[f"{c}_new"]).sum())
    out["pass"] = out["only_old"] == 0 and out["only_new"] == 0 and out["ranker_mean_max_abs_difference"] <= 5e-4 and out["is_answer_differs"] == 0 and out["window_size_differs"] == 0
    return out


def b_path_check(model, emb_a, sample: int = 2000, seed: int = 0) -> dict:
    """(d) The tier-B path (fingerprints from the pool SMILES, embed_structures on the CPU, float16) applied to a sample
    of tier-A keys reproduces their precomputed vectors."""
    from ranker.embed import embed_structures
    from ranker.structures import FingerprintSet
    t = pq.read_table(RANKER_BUILD / "pool_A.parquet")
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(t.num_rows, sample, replace=False))
    keys = [t.column("molecule_key")[int(i)].as_py() for i in idx]
    smiles = [t.column("smiles")[int(i)].as_py() for i in idx]
    fps = FingerprintSet.compute(keys, smiles, 1)
    keys = [k for k in keys if k in fps]
    v_b = embed_structures(model, fps, keys, device="cpu").astype(np.float16).astype(np.float32)
    v_a, ok = emb_a.get(keys)
    d = np.abs(v_b[ok] - v_a)
    cos = np.sum(v_b[ok] * v_a, axis=1) / (np.linalg.norm(v_b[ok], axis=1) * np.linalg.norm(v_a, axis=1))
    return {"sample": int(ok.sum()), "max_abs_difference": float(d.max()), "share_identical_vectors": round(float((d.max(axis=1) == 0).mean()), 4),
            "min_cosine_to_precomputed": float(cos.min()), "rule": "within float16 precision (max abs difference <= 1e-3)", "pass": bool(d.max() <= 1e-3)}


# ---------------------------------------------------------------------------------------------------------------- T7

def feasibility(n_molecules: int = 400, processes: int = 4, seed: int = 0) -> dict:
    """T7: the tier-B path of a submission timed on this laptop with `processes` processes and as many torch threads,
    on `n_molecules` tier-1 molecules drawn at random (the hidden test has about 400): the windowed read of the tier-B
    rows of their 5 ppm windows from the pool file, the fingerprints, the structure encoder, the per-spectrum cosines;
    and the bytes the submission would ship for it (the pool's columns the reader needs, from the file's metadata)."""
    import torch
    from pool.windows import read_windows
    from ranker.embed import embed_structures
    from ranker.model import PairModel
    from ranker.structures import FingerprintSet
    torch.set_num_threads(processes)
    inp = tier_inputs(1)
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(len(inp["ids"]), n_molecules, replace=False))
    masses = inp["masses"][pick]
    out = {"molecules": int(n_molecules), "processes": processes, "torch_threads": processes, "ppm": BASE_PPM, "sample": "tier-1 molecules, seed 0"}
    t0 = time.time()
    model, _ = PairModel.load(CHECKPOINT, "cpu")
    out["load_model_s"] = round(time.time() - t0, 1)
    t0 = time.time()
    st: dict = {}
    t = read_windows(POOL, masses, BASE_PPM, "B", stats=st)
    out["reader_s"] = round(time.time() - t0, 1)
    out["reader"] = st
    wp = WindowedPool(t)
    lo, hi = wp.window_bounds(masses, BASE_PPM)
    out["tier_B_window_rows"] = int((hi - lo).sum())
    out["tier_B_union_rows"] = int(wp.n)
    t0 = time.time()
    fps = FingerprintSet.compute(list(wp.keys), wp.smiles.to_pylist(), processes)
    out["fingerprints_s"] = round(time.time() - t0, 1)
    out["fingerprint_failures"] = len(fps.failures)
    t0 = time.time()
    present = [k for k in wp.keys if k in fps.index]
    vec = embed_structures(model, fps, present, device="cpu").astype(np.float16).astype(np.float32)
    out["encoder_s"] = round(time.time() - t0, 1)
    row_of = {k: i for i, k in enumerate(present)}
    t0 = time.time()
    for j, i in enumerate(pick):
        rows = [row_of[k] for k in wp.keys[lo[j]:hi[j]] if k in row_of]
        q = inp["q_of"][inp["ids"][i]]
        if rows:
            sims = q @ vec[rows].T
            _ = sims.mean(axis=0)
    out["cosines_s"] = round(time.time() - t0, 1)
    total = out["reader_s"] + out["fingerprints_s"] + out["encoder_s"] + out["cosines_s"]
    out["total_s"] = round(total, 1)
    out["seconds_per_molecule"] = {k: round(out[f"{k}_s"] / n_molecules, 3) for k in ("reader", "fingerprints", "encoder", "cosines", "total")}
    out["extrapolated_to_400_s"] = {k: round(out[f"{k}_s"] / n_molecules * 400, 1) for k in ("reader", "fingerprints", "encoder", "cosines", "total")}
    md = pq.ParquetFile(POOL).metadata
    names = [md.schema.column(i).name for i in range(md.num_columns)]
    col_bytes = {n: 0 for n in names}
    for g in range(md.num_row_groups):
        rg = md.row_group(g)
        for c in range(rg.num_columns):
            col_bytes[names[c]] += rg.column(c).total_compressed_size
    need = ["molecule_key", "smiles", "exact_mass", "tier"]
    out["bytes"] = {"pool_file": int(POOL.stat().st_size), "columns_needed": {c: int(col_bytes[c]) for c in need}, "columns_needed_total": int(sum(col_bytes[c] for c in need)),
                    "note": "compressed sizes of the whole pool's columns (tiers A and B); a tier-B-only file would be about 98.8 % of them (tier B is 91.9 M of 93.0 M rows)"}
    log(f"T7: {json.dumps(out)}")
    return out


# --------------------------------------------------------------------------------------------------------------- main

def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tiers", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--ppm", type=float, default=BASE_PPM, choices=(BASE_PPM, UNION_PPM), help="the build window: 5 (the base and 3 ppm) or 10 (also the 10 ppm table)")
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--feasibility", action="store_true", help="T7 only")
    ap.add_argument("--checkpoint", default=None, help="another ranker checkpoint (with --pool-embeddings and --tag); default final30's, " + rel(CHECKPOINT))
    ap.add_argument("--pool-embeddings", default=None, metavar="STEM", help="the tier-A embeddings the checkpoint produced (ranker/embed.py --out-stem STEM); default " + rel(EMBEDDINGS))
    ap.add_argument("--tag", default=None, help="the suffix of every output of the checkpoint's build (build/merge/*_TAG.*, results/merge/tierb/features_counts_TAG.json)")
    args = ap.parse_args(argv)
    given = [x is not None for x in (args.checkpoint, args.pool_embeddings, args.tag)]
    if any(given) and not all(given):
        ap.error("--checkpoint, --pool-embeddings and --tag go together (the untagged outputs are final30's)")
    if args.tag is not None:
        try:
            check_tag(args.tag)
        except ValueError as e:
            ap.error(str(e))
        if args.feasibility:
            ap.error("--feasibility times final30's tier-B path and takes no checkpoint")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    tag = args.tag
    checkpoint = CHECKPOINT if tag is None else Path(args.checkpoint)
    embeddings = EMBEDDINGS if tag is None else Path(args.pool_embeddings)
    counts_file = counts_path(tag)
    RESULTS.mkdir(parents=True, exist_ok=True)
    counts = json.loads(counts_file.read_text()) if counts_file.exists() else {}
    if args.feasibility:
        counts["t7"] = feasibility()
        COUNTS.write_text(json.dumps(counts, indent=1) + "\n")
        return
    from ranker.embed import PoolEmbeddings, structure_digest
    from ranker.model import PairModel
    t0 = time.time()
    model, _ = PairModel.load(checkpoint, "cpu")
    emb_a = PoolEmbeddings.read(embeddings, structure_digest(model))
    s1_weights = json.loads(FIRST_ROUND.read_text())["secondary"]["S1"]["weights"]
    counts["setup_s"] = round(time.time() - t0, 1)
    counts.update({"checkpoint": rel(checkpoint), "embeddings": rel(embeddings), "pool": rel(POOL), "device": "cpu",
                   "s1_weights": s1_weights, "union_ppm": UNION_PPM})
    same_ranker = True
    if tag is not None:
        same_ranker = filecmp.cmp(checkpoint, CHECKPOINT, shallow=False)
        counts.update({"tag": tag, "same_checkpoint_as_first_round": same_ranker, "first_round_checkpoint": rel(CHECKPOINT), "model_digest": model_digest(model),
                       "not_built": "the per-spectrum table (spectrum_scores_t{tier}_AB_TAG.parquet): benchmark/merge_tierb.py --tag reads T1 and T6 from the windows table",
                       "s1_weights_source": "the first round's (results/merge/experiments.json, fitted on final30's per-spectrum cosines)"})
    log(f"model and tier-A embeddings loaded ({counts['setup_s']} s)" + ("" if tag is None else f"; tag {tag}, checkpoint {rel(checkpoint)} "
                                                                       f"({'final30' if same_ranker else 'not final30'}), embeddings {rel(embeddings)}"))
    t0 = time.time()
    counts["b_path_check"] = b_path_check(model, emb_a)
    counts["b_path_check"]["seconds"] = round(time.time() - t0, 1)
    log(f"B-path check: {counts['b_path_check']}")
    t0 = time.time()
    keys_by_tier = {}
    for tier in args.tiers:
        a = pd.read_parquet(BENCH_BUILD / f"tier{tier}_answers.parquet", columns=["molecule_id", "molecule_key"])
        keys_by_tier[tier] = pd.Series(a["molecule_key"].to_numpy(), index=a["molecule_id"].astype(str).to_numpy())
    would_be = would_be_of(keys_by_tier)
    est = json.loads(ESTIMATE.read_text())["would_be_tier"]
    counts["would_be"] = {f"t{tier}": {"counts": {k: int(v) for k, v in would_be[tier].value_counts().items()}, "estimate": est[f"tier{tier}"]["overall"],
                                       "pass": {k: int(v) for k, v in would_be[tier].value_counts().items()} == est[f"tier{tier}"]["overall"]} for tier in args.tiers}
    counts["would_be_s"] = round(time.time() - t0, 1)
    log(f"would-be tiers: {counts['would_be']} ({counts['would_be_s']} s)")
    for tier in args.tiers:
        key = f"t{tier}"
        prev = counts.get(key)
        aside = {}
        if prev and prev.get("build_ppm") != args.ppm:  # a rebuild at another ppm: keep the earlier tables to compare
            for p in PPMS:
                if p <= prev["build_ppm"] and features_ab_path(tier, p, tag).exists():
                    aside[p] = features_ab_path(tier, p, tag).with_suffix(f".build{prev['build_ppm']:g}.parquet")
                    features_ab_path(tier, p, tag).replace(aside[p])
        res = build_tier(tier, args.ppm, args.processes, would_be[tier], s1_weights, model, emb_a, counts, tag, same_ranker)
        if aside:
            counts[f"{key}_build_{prev['build_ppm']:g}ppm"] = prev
            res["rebuild_consistency"] = {f"{p:g}ppm": compare_tables(old, features_ab_path(tier, p, tag)) for p, old in aside.items()}
            log(f"tier {tier}: the tables of the {prev['build_ppm']:g} ppm build against this build: {res['rebuild_consistency']}")
        counts[key] = res
        counts_file.write_text(json.dumps(counts, indent=1) + "\n")
    log(f"written to {counts_file}")


if __name__ == "__main__":
    main()
