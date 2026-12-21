"""A wider candidate scope for the re-ranker and its scorers (results/rankers/scope/README.md; handoff item 2,
docs/handoff/rankers_review_handoff.md section 6): S4's first N keys instead of 100, GLACIER over the same-formula groups among
the first G instead of 40.

  .venv/bin/python -I rankers/scope.py seed                 # hard-link the shared fragment and GLACIER caches into build/rankers/scope/
  .venv/bin/python -I rankers/scope.py measure              # phase 1: coverage, GLACIER's scope and the costs (results/rankers/scope/measure.*)
  .venv/bin/python -I rankers/scope.py metric-keys --top N  # the candidates' metric keys of the _top<N> tables (the dedup rule)
  .venv/bin/python -I rankers/scope.py compare ...          # a model at TOP N against one at TOP 100, paired on the same molecules
                                                            # (--model LABEL=PATH: another file for a label; --no-rule: readings only)
  .venv/bin/python -I rankers/scope.py check-unchanged      # merge_rerank_combined3's served lists on a sample, against main's end-to-end run
  .venv/bin/python -I rankers/scope.py unkeyed              # read only: candidates and served dev guesses without a metric key (the review)

The pieces other scripts import:
- The caches. The shared build/ is read and never written: the fragment masses (build/merge/fragments/) and GLACIER's
  simulations (build/rankers/glacier/sim_cache/) are seeded into build/rankers/scope/ by hard links (`seed`: the part
  files are written once and never changed, so a link is a snapshot), and new parts go only there; the tier-B
  fingerprints (one parquet file per tier, rewritten whole by its writer, so never linked) are read from the shared
  file and what it lacks is kept in build/rankers/scope/fingerprints/ (ScopeFingerprints); the scorer's metric keys and
  compositions are read from the shared key cache and benchmark/aliases.py's part files and what both lack is computed
  into build/rankers/scope/key_cache/ (keys_and_compositions).
- The tables: key_smiles (candidate key -> SMILES of a _top<N> table), init_plain_tier (benchmark.merge_rerank.Tier's
  fields for a plain table at another path), use_metric_keys (benchmark.merge_rerank reads build/rankers/scope's
  metric-key file, the shared one's keys plus the _top<N> tables', so that order_key keeps its one-guess-per-metric-key
  rule on the wider tables).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.common import BUILD, MERGE_BUILD, POOL, RESULTS, ROOT, dump, git_commit, log, write_atomic  # noqa: E402

SCOPE_BUILD = BUILD / "scope"
SCOPE_RESULTS = RESULTS / "scope"
FRAGMENTS = SCOPE_BUILD / "fragments"
SIM_CACHE = SCOPE_BUILD / "sim_cache"
KEY_PARTS = SCOPE_BUILD / "key_cache"
FINGERPRINTS = SCOPE_BUILD / "fingerprints"
METRIC_KEYS = SCOPE_BUILD / "candidate_metric_keys.parquet"
SHARED_FRAGMENTS = MERGE_BUILD / "fragments"
SHARED_SIM_CACHE = BUILD / "glacier" / "sim_cache"
ALIAS_KEY_PARTS = BUILD / "hygiene" / "alias_key_cache"  # benchmark/aliases.py's part files (read only)
PART = 200_000
MARGIN = 50  # keep = top + MARGIN, as KEEP_RERANK = TOP + 50 (predict/rerank.py)
KEY_PARTS_READ: tuple = ()  # further key-part directories read, never written (use_tag: the scope's)
FINGERPRINTS_READ: tuple = ()  # further tier-B fingerprint directories read, never written (use_tag: the scope's)
METRIC_KEYS_BASE = ROOT / "build" / "rankers" / "hygiene" / "candidate_metric_keys.parquet"  # what metric_keys layers its keys on


def rel(p) -> str:
    """`p` relative to the repository when it is inside it."""
    p = Path(p)
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def tag_build(tag: str) -> Path:
    """build/rankers/<tag>/: the caches and records of the tables built with another ranker checkpoint (a table tag,
    rankers.common.check_tag; results/rankers/b75/README.md)."""
    from rankers.common import check_tag
    return BUILD / check_tag(tag)


def use_tag(tag: str | None) -> Path | None:
    """Point this module's writable caches at build/rankers/<tag>/ for the tables built with another ranker checkpoint
    (benchmark/rerank_features.py --tag, rankers/score.py --tag): fragments/ (seeded from the scope's by seed_tag),
    key_cache/, fingerprints/ and candidate_metric_keys.parquet are the tag's; the scope's key parts and fingerprints are
    read as well, never written; the tag's metric-key file layers its keys on the scope's (metric_keys). None: nothing
    changes. Call before any cache is opened."""
    global FRAGMENTS, KEY_PARTS, KEY_PARTS_READ, FINGERPRINTS, FINGERPRINTS_READ, METRIC_KEYS, METRIC_KEYS_BASE
    if tag is None:
        return None
    d = tag_build(tag)
    FRAGMENTS, KEY_PARTS, FINGERPRINTS = d / "fragments", d / "key_cache", d / "fingerprints"
    KEY_PARTS_READ, FINGERPRINTS_READ = (SCOPE_BUILD / "key_cache",), (SCOPE_BUILD / "fingerprints",)
    METRIC_KEYS, METRIC_KEYS_BASE = d / "candidate_metric_keys.parquet", SCOPE_BUILD / "candidate_metric_keys.parquet"
    return d


def seed_tag(tag: str) -> dict:
    """build/rankers/<tag>/fragments/ seeded with the scope's fragment parts (hard links, as seed: the shared parts and
    the scope's own, a snapshot); new parts go only there."""
    out = link_parts(SCOPE_BUILD / "fragments", tag_build(tag) / "fragments")
    out["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return out


def keep_for(top: int) -> int:
    """The kept window candidates of a scope: top + 50, as KEEP_RERANK (150) for TOP (100); every candidate for the
    whole window (top 0)."""
    return 10 ** 9 if int(top) == 0 else int(top) + MARGIN


# --------------------------------------------------------------------------------------------------------- the caches

def link_parts(src: Path, dst: Path) -> dict:
    """Hard-link every part-*.parquet of `src` that `dst` lacks into `dst` (os.link; never a copy)."""
    dst.mkdir(parents=True, exist_ok=True)
    have = {p.name for p in dst.glob("part-*.parquet")}
    linked = []
    for p in sorted(src.glob("part-*.parquet")):
        if p.name in have:
            if os.stat(p).st_ino != os.stat(dst / p.name).st_ino:
                raise SystemExit(f"{dst / p.name} exists and is not a link of {p}: the caches have diverged")
            continue
        os.link(p, dst / p.name)
        linked.append(p.name)
    return {"source": str(rel(src)), "into": str(rel(dst)), "linked_now": len(linked),
            "parts": len(list(dst.glob("part-*.parquet"))), "last_linked": linked[-1] if linked else None}


def seed() -> dict:
    """The fragment and simulation caches of build/rankers/scope/ seeded from the shared ones (hard links). Refuses once
    a part of our own exists under a shared part's name (the shared cache then grew after our first own part)."""
    out = {}
    for name, src, dst in (("fragments", SHARED_FRAGMENTS, FRAGMENTS), ("glacier_sim_cache", SHARED_SIM_CACHE, SIM_CACHE)):
        mine = sorted(p.name for p in dst.glob("part-*.parquet") if not any(os.stat(p).st_ino == os.stat(q).st_ino for q in src.glob(p.name)))
        if mine:
            out[name] = {"skipped": f"{len(mine)} own parts exist; not re-seeded", "parts": len(list(dst.glob('part-*.parquet')))}
            continue
        out[name] = link_parts(src, dst)
    out["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return out


def fragment_cache(log=print):
    """predict.fragments.FragmentCache over build/rankers/scope/fragments/ (the shared parts linked in by `seed`, ours
    after them)."""
    from predict.fragments import FragmentCache
    if not FRAGMENTS.is_dir():
        raise SystemExit(f"{FRAGMENTS} is missing: run rankers/scope.py seed first")
    return FragmentCache(FRAGMENTS, log=log)


class ScopeFingerprints:
    """A RankerScorer whose fingerprints() reads the shared tier-B fingerprint cache (never written) and our own file
    build/rankers/scope/fingerprints/<name>, computes what both lack and writes it to our own file only. Every other
    attribute is the scorer's."""

    def __init__(self, scorer):
        self._scorer = scorer
        self.computed = 0

    def __getattr__(self, name):
        return getattr(self._scorer, name)

    def fingerprints(self, keys: list[str], smiles_for, cache=None, processes: int = 1, log=print):
        from ranker.structures import FingerprintSet
        shared = FingerprintSet.read(cache) if cache is not None and Path(cache).exists() else None
        name = Path(cache).name if cache is not None else "pool_B.parquet"
        for d in FINGERPRINTS_READ:  # use_tag: the scope's own file, read only
            if (d / name).exists():
                other = FingerprintSet.read(d / name)
                shared = shared.merge(other) if shared is not None else other
        own_path = FINGERPRINTS / name
        own = FingerprintSet.read(own_path) if own_path.exists() else None
        have = shared.merge(own) if shared is not None and own is not None else (shared or own)
        known = (set(have.index) | set(have.failures)) if have is not None else set()
        todo = [i for i, k in enumerate(keys) if k not in known]
        if not todo:
            return have if have is not None else FingerprintSet.empty()
        log(f"fingerprinting {len(todo):,} structures the caches lack (kept in {rel(own_path)}; {processes} processes)")
        new = FingerprintSet.compute([keys[i] for i in todo], list(smiles_for(todo)), processes)
        self.computed += len(todo)
        FINGERPRINTS.mkdir(parents=True, exist_ok=True)
        (own.merge(new) if own is not None else new).write(own_path)
        return have.merge(new) if have is not None else new


def _key_tables(extra_dirs=()) -> list:
    import pyarrow.parquet as pq
    from benchmark.scorer import KEY_CACHE
    out = []
    if KEY_CACHE.exists():
        out.append(("shared", pq.read_table(KEY_CACHE, columns=["smiles", "key", "composition"])))
    for d in (ALIAS_KEY_PARTS, *KEY_PARTS_READ, KEY_PARTS, *extra_dirs):
        if d.is_dir():
            for f in sorted(d.glob("part-*.parquet")):
                out.append((d.name, pq.read_table(f, columns=["smiles", "key", "composition"])))
    return out


def safe_key_and_composition(smiles: str) -> tuple[str | None, str | None]:
    """benchmark.scorer.key_and_composition, or (None, the heavy-atom composition) for a SMILES RDKit parses but cannot
    key (the InChI fallback raises, e.g. a structure RDKit cannot kekulize): such a candidate is never an answer, and
    serving leaves it out (a key without a metric key, predict.merge.dedup_by_metric_key). Since 3 November 2026 the
    scorer's function gives the same itself; this wrapper stays for the records it wrote."""
    from benchmark.scorer import key_and_composition
    try:
        return key_and_composition(smiles)
    except Exception:  # noqa: BLE001
        from collections import Counter
        from rdkit import Chem
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None, None
        c = Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetAtomicNum() > 1)
        return None, "".join(f"{el}{c[el]}" for el in sorted(c))


def keys_and_compositions(smiles_list, processes: int = 4, log=print) -> dict:
    """benchmark.scorer.keys_and_compositions without writing the shared caches: {smiles: (metric key, heavy-atom
    composition)}, read from the shared key cache, benchmark/aliases.py's part files and ours
    (build/rankers/scope/key_cache/), the strings none holds computed on `processes` workers and saved as our parts."""
    import pyarrow as pa
    import pyarrow.compute as pc
    from multiprocessing import get_context
    key_and_composition = safe_key_and_composition
    uniq = sorted({s for s in smiles_list if isinstance(s, str) and s})
    needed = pa.array(uniq, pa.large_string())
    schema = pa.schema([("smiles", pa.large_string()), ("key", pa.large_string()), ("composition", pa.large_string())])
    parts, have, counts = [], None, {}
    for kind, tab in _key_tables():
        tab = tab.cast(schema).filter(pc.is_in(tab.column("smiles").cast(pa.large_string()), value_set=needed))
        if have is not None and len(tab):
            tab = tab.filter(pc.invert(pc.is_in(tab.column("smiles"), value_set=have)))
        if len(tab):  # a SMILES twice within one cache carries the same values (a deterministic function); the dict keeps one
            parts.append(tab)
            col = tab.column("smiles").combine_chunks()
            have = col if have is None else pa.concat_arrays([have, col])
            counts[kind] = counts.get(kind, 0) + len(tab)
    todo = uniq if have is None else pc.filter(needed, pc.invert(pc.is_in(needed, value_set=have))).to_pylist()
    counts["computed"] = len(todo)
    if todo:
        t0 = time.time()
        log(f"metric keys: {counts}; computing {len(todo):,} on {processes} processes into {rel(KEY_PARTS)}/")
        KEY_PARTS.mkdir(parents=True, exist_ok=True)
        n = len(list(KEY_PARTS.glob("part-*.parquet")))
        ctx = get_context("spawn")
        pool = ctx.Pool(processes) if processes > 1 and len(todo) >= 2000 else None
        try:
            for i in range(0, len(todo), PART):
                part = todo[i:i + PART]
                res = pool.map(key_and_composition, part, chunksize=500) if pool is not None else [key_and_composition(x) for x in part]
                tab = pa.table({"smiles": pa.array(part, pa.large_string()), "key": pa.array([r[0] for r in res], pa.large_string()),
                                "composition": pa.array([r[1] for r in res], pa.large_string())})
                import pyarrow.parquet as pq
                out = KEY_PARTS / f"part-{n:05d}.parquet"
                tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
                pq.write_table(tab, tmp)
                os.replace(tmp, out)
                n += 1
                parts.append(tab)
                log(f"  {min(i + len(part), len(todo)):,} / {len(todo):,} keyed ({time.time() - t0:.0f} s)")
        finally:
            if pool is not None:
                pool.close()
                pool.join()
    counts["unkeyed_but_parsed"] = int(sum(pc.sum(pc.and_(pc.is_null(t.column("key")), pc.is_valid(t.column("composition")))).as_py() or 0 for t in parts))
    keys_and_compositions.last_counts = counts
    out = {}
    for tab in parts:
        out.update(zip(tab.column("smiles").to_pylist(), zip(tab.column("key").to_pylist(), tab.column("composition").to_pylist())))
    return {s: out[s] for s in uniq}


# --------------------------------------------------------------------------------------------------------- the tables

def key_smiles(tier: int, retier: bool = False, variant: str | None = None, top: int | None = None, tag: str | None = None) -> dict[str, str]:
    """rankers.common.key_smiles extended by the keys of a _top<N> table that it lacks, read from the pool (a tier-C key,
    predict.merge.TIER_C_PREFIX, from the tier-C benchmark table, rankers.tierc.BENCHMARK) and cached in
    build/rankers/scope/key_smiles_<table>.parquet (never in another branch's directory; a tagged table's in
    build/rankers/<tag>/)."""
    import pyarrow.parquet as pq
    from rankers.common import candidate_table, key_smiles as shared, table_name
    out = dict(shared())
    keys = set(candidate_table(tier, retier, ["candidate_key"], variant, top, tag)["candidate_key"].astype(str))
    missing = keys - set(out)
    if not missing:
        return out
    path = (SCOPE_BUILD if tag is None else tag_build(tag)) / f"key_smiles_{table_name(tier, retier, variant, top, tag)}.parquet"
    from labtools.paths import active, cache_path, output_path
    if active():
        path = cache_path(path.relative_to(output_path(".")), [POOL, MERGE_BUILD / f"rerank_{table_name(tier, retier, variant, top, tag)}.parquet"], "scope-smiles-v1")
    have = dict(pd.read_parquet(path).itertuples(index=False, name=None)) if path.exists() else {}
    still = missing - set(have)
    if still:
        from predict.merge import TIER_C_PREFIX
        tc = {k for k in still if k.startswith(TIER_C_PREFIX)}  # tier C's keys (predict/merge.py step 4b): its benchmark table's SMILES
        if tc:
            from rankers.tierc import BENCHMARK
            c = pq.read_table(BENCHMARK, columns=["molecule_key", "smiles"]).to_pandas()
            c["molecule_key"] = TIER_C_PREFIX + c["molecule_key"]
            c = c[c["molecule_key"].isin(tc)]
            have.update(zip(c["molecule_key"], c["smiles"]))
            lost = tc - set(c["molecule_key"])
            if lost:
                raise ValueError(f"{len(lost)} tier-C candidate keys missing from {BENCHMARK}, e.g. {sorted(lost)[:3]}")
        rest = still - tc
        if rest:
            t = pq.read_table(POOL, columns=["molecule_key", "smiles"], filters=[("molecule_key", "in", sorted(rest))]).to_pandas().drop_duplicates("molecule_key")
            lost = rest - set(t["molecule_key"])
            if lost:
                raise ValueError(f"{len(lost)} candidate keys missing from the pool, e.g. {sorted(lost)[:3]}")
            have.update(zip(t["molecule_key"], t["smiles"]))
        write_atomic(pd.DataFrame({"molecule_key": list(have), "smiles": list(have.values())}), path)
    out.update({k: have[k] for k in missing})
    return out


def t1_retier_map(windows_path, molecules) -> tuple[dict[str, set], dict[str, set]]:
    """Tier 1's re-tier map for the resample table (the rule of branch rankers-regroup2's rankers.regroup.t1_retier_map,
    which builds build/merge/rerank_t1_retier_resample.parquet): ({molecule_id: its retier_b tier-A keys}, {molecule_id:
    every retier_b key}) for the molecules in `molecules`, from the retier_b rows of windows_t1_AB.parquet. The first map
    is what MergeRanker moves (as for rerank_t1_retier.parquet), the second what no donor may be."""
    import pyarrow.parquet as pq
    w = pq.read_table(windows_path, columns=["molecule_id", "candidate_key", "pool_tier", "retier_b"]).to_pandas()
    w = w[w["retier_b"]]
    w = pd.DataFrame({"molecule_id": w["molecule_id"].astype(str).to_numpy(), "candidate_key": w["candidate_key"].astype(str).to_numpy(),
                      "pool_tier": w["pool_tier"].astype(str).to_numpy()})
    w = w[w["molecule_id"].isin(set(map(str, molecules)))]
    moved, accepted = {}, {}
    for mid, g in w.groupby("molecule_id", sort=True):
        accepted[mid] = set(g["candidate_key"])
        a = set(g.loc[g["pool_tier"] == "A", "candidate_key"])
        if a:
            moved[mid] = a
    return moved, accepted


def init_plain_tier(t, tier: int, path) -> None:
    """benchmark.merge_rerank.Tier.__init__'s fields of a plain (not re-tiered) table at `path`: its molecules are all
    the tier's answers (a molecule without rows reads 0), as Tier reads build/merge/rerank_t<tier>.parquet."""
    import benchmark.merge_rerank as MR
    from predict.rerank import FEATURES
    df = pd.read_parquet(path)
    a = pd.read_parquet(MR.BENCH_BUILD / f"tier{tier}_answers.parquet", columns=["molecule_id", "slice"])
    a["molecule_id"] = a["molecule_id"].astype(str)
    t.tier, t.retier = tier, False
    t.ids = np.array(sorted(a["molecule_id"]))
    code = pd.Series(np.arange(len(t.ids)), index=t.ids)
    t.mol = code.reindex(df["molecule_id"].astype(str)).to_numpy(np.int64)
    if (t.mol < 0).any():
        raise ValueError("a table molecule outside the answers")
    t.cond = df["condition"].astype(str).to_numpy()
    t.cond_code = np.array([MR.CONDITIONS.index(c) for c in t.cond], np.int64)
    t.group = t.cond_code * len(t.ids) + t.mol
    t.position = df["position"].to_numpy(np.int64)
    t.y = df["is_answer"].to_numpy(bool)
    t.X = df[list(FEATURES)].to_numpy(np.float64)
    t.visible = df["library_visible"].to_numpy(bool).astype(np.float64)
    t.keys = df["candidate_key"].astype(str).to_numpy(object)
    t.slice = dict(zip(a["molecule_id"], a["slice"]))
    t.n = len(df)
    t.metric_key = MR.candidate_metric_keys(t.keys)


def use_metric_keys() -> Path:
    """benchmark.merge_rerank reads our metric-key file (the shared file's keys plus the _top<N> tables'; metric-keys)
    for its one-guess-per-metric-key rule; call before any table is read."""
    import benchmark.merge_rerank as MR
    if not METRIC_KEYS.exists():
        raise SystemExit(f"{METRIC_KEYS} is missing: run rankers/scope.py metric-keys --top N")
    if MR.METRIC_KEYS != METRIC_KEYS:
        MR.METRIC_KEYS = METRIC_KEYS
        MR._METRIC_KEYS.clear()
    return METRIC_KEYS


def metric_keys(tops: list[int], processes: int = 4, tag: str | None = None) -> dict:
    """build/rankers/scope/candidate_metric_keys.parquet: every row of the shared file (benchmark/hygiene.py metric-keys)
    plus the candidate keys of the _top<N> tables of `tops` that it lacks, keyed by keys_and_compositions (the scorer's
    metric key of the pool's SMILES). With `tag` (after use_tag): build/rankers/<tag>/candidate_metric_keys.parquet, every
    row of the scope's file plus the keys of the tagged _top<N> tables that it lacks."""
    import benchmark.merge_rerank as MR
    from rankers.common import RETIER_VARIANTS, candidate_table, table_name
    if tag is not None and METRIC_KEYS.parent != tag_build(tag):
        raise SystemExit("metric_keys with a tag: call use_tag(tag) first")
    shared = pd.read_parquet(METRIC_KEYS_BASE)
    have = set(shared["candidate_key"])
    smiles, tables = {}, []
    for top in tops:
        for tier, retier, variant in ((1, False, None), (2, False, None), (1, True, None), (1, True, "resample"), *((2, True, v) for v in RETIER_VARIANTS)):
            try:
                keys = set(candidate_table(tier, retier, ["candidate_key"], variant, top, tag)["candidate_key"].astype(str))
            except FileNotFoundError:
                continue
            tables.append(f"t{tier}{'_retier' if retier else ''}{'_' + variant if variant else ''}_top{top}" if tag is None else table_name(tier, retier, variant, top, tag))
            new = keys - have - set(smiles)
            if new:
                ks = key_smiles(tier, retier, variant, top, tag)
                smiles.update({k: ks[k] for k in new})
    keys = sorted(smiles)
    kc = keys_and_compositions([smiles[k] for k in keys], processes)
    add = pd.DataFrame({"candidate_key": keys, "smiles": [smiles[k] for k in keys], "metric_key": [kc.get(smiles[k], (None, None))[0] for k in keys]})
    df = pd.concat([shared, add], ignore_index=True)
    if df["candidate_key"].duplicated().any():
        raise AssertionError("a candidate key twice")
    write_atomic(df, METRIC_KEYS)
    MR._METRIC_KEYS.clear()
    return {"file": str(rel(METRIC_KEYS)), **({"base": str(rel(METRIC_KEYS_BASE))} if tag is not None else {}), "shared_rows": len(shared), "added": len(add), "tables": tables,
            "unparsed_added": int(add["metric_key"].isna().sum()), "key_sources": getattr(keys_and_compositions, "last_counts", {})}


# ------------------------------------------------------------------------------------------------ phase 1: measure

MEASURE = SCOPE_BUILD / "measure"
NS = (100, 150, 200, 300, 500)
GS_ = (40, 100, 200, 300, 500)
KAGGLE_FACTOR = 6.0  # Kaggle's 4 CPUs against the laptop (results/rankers/glacier/README.md)
KAGGLE_SIM_S = 0.129  # GLACIER's seconds per simulation in kernel v13 (results/rankers/glacier/README.md)
KAGGLE_SIMS_G40 = 14921  # the combined3 kernel's simulations at G = 40 (results/kaggle/v14/log.txt)
KAGGLE_TIER_B_ROWS = 2793335  # the combined3 kernel's tier-B rows within 5 ppm of its 400 molecules (results/kaggle/v14/timing.json)
MOLECULES = 400
HOURS = 3600.0


def pool_smiles(keys) -> dict[str, str]:
    import pyarrow.parquet as pq
    t = pq.read_table(POOL, columns=["molecule_key", "smiles"], filters=[("molecule_key", "in", sorted(set(keys)))]).to_pandas().drop_duplicates("molecule_key")
    return dict(zip(t["molecule_key"], t["smiles"]))


def coverage(df: pd.DataFrame, ids, ns=NS) -> dict:
    """Over the molecules `ids`: the share (and count) whose first accepted answer is within S4's first N, for each N; in
    the whole list without the fill rows; anywhere in the table (the fill included)."""
    ids = list(ids)
    d = df[df["is_answer"]]
    first = d.groupby("molecule_id")["position"].min().reindex(ids)
    nofill = d[d["source"] != "fill"].groupby("molecule_id")["position"].min().reindex(ids)
    n = len(ids)
    out = {"n": n}
    for N in ns:
        k = int((first <= N).sum())
        out[str(N)] = {"molecules": k, "share": round(k / n, 4) if n else None}
    k = int(nofill.notna().sum())
    out["whole"] = {"molecules": k, "share": round(k / n, 4) if n else None}
    k = int(first.notna().sum())
    out["anywhere_with_fill"] = {"molecules": k, "share": round(k / n, 4) if n else None}
    out["first_position_median"] = float(first.median()) if first.notna().any() else None
    return out


def glacier_scope(df: pd.DataFrame, ids, adducts: dict, gs=GS_) -> dict:
    """GLACIER at scope G over the lists of `ids`: the candidates simulated (the first G keys whose composition occurs
    twice or more among them, predict.scorers.glacier's rule), the simulations (one per distinct (key, simulated adduct)
    of the molecule's comparable spectra; a molecule without one simulates nothing), the answer's group among the first
    G (the molecules whose answer is simulated, the group size's median)."""
    ids = set(ids)
    d = df[df["molecule_id"].isin(ids)].sort_values(["molecule_id", "position"])
    out = {}
    for G in gs:
        g = d[d["position"] <= G]
        cnt = g.groupby(["molecule_id", "composition"])["candidate_key"].transform("size")
        chosen = g[g["composition"].notna() & (cnt >= 2)]
        sims, cand = set(), 0
        for mid, keys in chosen.groupby("molecule_id")["candidate_key"]:
            ad = adducts.get(mid, ())
            if not ad:
                continue
            cand += len(keys)
            sims.update((k, a) for k in keys for a in ad)
        ans = g[g["is_answer"]].sort_values("position").drop_duplicates("molecule_id")
        size = g.groupby(["molecule_id", "composition"]).size()
        asize = np.array([size.get((m, c), 0) for m, c in zip(ans["molecule_id"], ans["composition"])])
        with_spectra = [m for m in ids if adducts.get(m)]
        out[str(G)] = {"molecules": len(ids), "with_simulated_spectra": len(with_spectra), "candidates_simulated": int(cand),
                       "simulations": len(sims), "simulations_per_molecule": round(len(sims) / max(len(ids), 1), 2),
                       "answer_within_G": int(len(ans)), "answer_in_a_simulated_group": int(sum(a >= 2 and bool(adducts.get(m)) for m, a in zip(ans["molecule_id"], asize))),
                       "answer_group_size_median": float(np.median(asize)) if len(asize) else None}
    return out


def sim_adducts(tier: int = 1) -> dict[str, tuple]:
    """molecule_id -> the distinct adducts GLACIER simulates for its comparable spectra (predict.scorers.glacier)."""
    from predict.scorers.glacier._scorer import measured_spectra
    from rankers.common import raw_rows
    return {m: tuple(sorted({sp.adduct for sp in measured_spectra(r)})) for m, r in raw_rows(tier).items()}


def time_scorers(df: pd.DataFrame, ids: list[str], processes: int = 4, n: int = 40, seed: int = 0, log=print) -> dict:
    """Laptop seconds per candidate of frag2 and analogue (and of predict/fragments.py's check, S5's own features), and
    GLACIER's seconds per simulation at 4 and 12 threads: each scorer on `n` seeded molecules with their first 100 and
    their first 500 keys (fresh caches), the per-candidate cost the difference over the extra candidates."""
    from benchmark import COMBINED
    from benchmark.conditions import library_mask
    from predict.fragments import fragment_many
    from predict.scorers import Context, MoleculeInput, load
    from predict.search import Library
    from rankers.common import raw_rows
    sample = sorted(np.random.default_rng(seed).choice(sorted(ids), n, replace=False).tolist())
    d = df[df["molecule_id"].isin(sample) & (df["position"] <= 500)].sort_values(["molecule_id", "position"])
    keys = {m: g["candidate_key"].tolist() for m, g in d.groupby("molecule_id")}
    smiles = pool_smiles(d["candidate_key"])
    rows = raw_rows(1)
    lib = Library(COMBINED)
    visible = library_mask(lib.molecule_key, lib.observation_key, 1, "class2")
    ctx = Context("benchmark", library=lib, index=lib.index(visible), visible=visible, smiles_of=smiles.get, processes=processes, log=log, key=(1, "class2"))
    out = {"molecules": n, "seed": seed, "processes": processes, "candidates": {}}

    def inputs(top):
        return [MoleculeInput(m, rows[m], keys[m][:top], [smiles[k] for k in keys[m][:top]]) for m in sample]

    for top in (100, 500):
        out["candidates"][str(top)] = int(sum(len(keys[m][:top]) for m in sample))
    extra = out["candidates"]["500"] - out["candidates"]["100"]
    import importlib
    import predict.scorers.frag2 as F2
    res = {}
    for top in (100, 500):
        importlib.reload(F2)  # a fresh scorer: no structure cache
        s = F2.SCORER
        t = time.time()
        s.score(inputs(top), ctx)
        res[top] = {"seconds": round(time.time() - t, 2), **{k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.timing.items()}}
    out["frag2"] = {"runs": res, "s_per_extra_candidate": (res[500]["seconds"] - res[100]["seconds"]) / extra}
    a = load("analogue")
    a.prepare(ctx)
    res = {}
    for top in (100, 500):
        a.cand_fp = {}
        a.timing = {"search_s": 0.0, "features_s": 0.0, "spectra": 0, "molecules": 0}
        t = time.time()
        a.score(inputs(top), ctx)
        res[top] = {"seconds": round(time.time() - t, 2), **{k: (round(v, 2) if isinstance(v, float) else v) for k, v in a.timing.items()}}
    out["analogue"] = {"runs": res, "s_per_extra_candidate": (res[500]["seconds"] - res[100]["seconds"]) / extra}
    res = {}
    for top in (100, 500):
        sm = [smiles[k] for m in sample for k in dict.fromkeys(keys[m][:top])]
        t = time.time()
        fragment_many(sm, processes)
        res[top] = {"seconds": round(time.time() - t, 2), "structures": len(sm)}
    out["fragments_check"] = {"runs": res, "s_per_extra_candidate": (res[500]["seconds"] - res[100]["seconds"]) / (res[500]["structures"] - res[100]["structures"])}
    # GLACIER: simulations of candidates not in any cache (positions 400 to 500 of the sample), at 4 and at 12 threads
    import torch
    from predict.scorers.glacier import load as gload, simulate
    from predict.scorers.glacier._scorer import FIXED_ENERGY, INSTRUMENT, LOCAL_CHECKPOINT
    pick = [smiles[k] for m in sample for k in keys[m][400:500]][:2 * 120]
    g = {}
    for threads, part in ((4, pick[:120]), (12, pick[120:240])):
        model = gload(LOCAL_CHECKPOINT, threads=threads)
        t = time.time()
        for sm in part:
            simulate(model, [sm], [FIXED_ENERGY], "[M+H]+", INSTRUMENT, batch_size=1)
        g[str(threads)] = {"simulations": len(part), "s_per_simulation": round((time.time() - t) / max(len(part), 1), 4)}
    torch.set_num_threads(12)
    out["glacier"] = g
    return out


def measure(processes: int = 4, log=print) -> dict:
    """Phase 1 (results/rankers/scope/README.md): the coverage table, GLACIER's scope and the costs, from the positions
    tables of benchmark/rerank_features.py --top 0 --positions-only (build/rankers/scope/measure/)."""
    import rankers.realistic as RL
    from rankers.common import answers
    plain = pd.read_parquet(MEASURE / "rerank_t1_topall.parquet")
    regr = pd.read_parquet(MEASURE / "rerank_t1_retier_topall.parquet")
    for d in (plain, regr):
        d["molecule_id"] = d["molecule_id"].astype(str)
    a = answers(1)
    ids = np.array(sorted(a.index))
    dev = set(ids[RL.dev_mask(ids)])
    wa = sorted(m for m in dev if a.loc[m, "would_be"] == "A")
    wb = sorted(m for m in dev if a.loc[m, "would_be"] == "B")
    rids = sorted(set(regr["molecule_id"]) & dev)
    doc = {"git_commit": git_commit(), "set": RL.DEV_NOTE, "final_slice_md5": RL.final_slice_info()["md5"],
           "molecules": {"would-be A (dev)": len(wa), "would-be B (dev)": len(wb), "regrouped (dev, with rows)": len(rids)},
           "tables": {"plain": rel(MEASURE / "rerank_t1_topall.parquet"), "regrouped": rel(MEASURE / "rerank_t1_retier_topall.parquet")}}
    doc["coverage"] = {"regrouped would-be B (the rule's set)": coverage(regr, rids), "regrouped, over all dev would-be B": coverage(regr, wb),
                       "plain would-be A": coverage(plain, wa), "plain would-be B": coverage(plain, wb)}
    # S4's first 100 here against the shipped TOP 100 tables: the order read further is the same order
    chk = {}
    for name, d, path in (("plain", plain, MERGE_BUILD / "rerank_t1.parquet"), ("regrouped", regr, MERGE_BUILD / "rerank_t1_retier.parquet")):
        import pyarrow.parquet as pq
        ref = pq.read_table(path, columns=["condition", "molecule_id", "candidate_key", "position"], filters=[("condition", "==", "class2")]).to_pandas()
        ref["molecule_id"] = ref["molecule_id"].astype(str)
        mids = sorted(set(d["molecule_id"]))
        ref = ref[ref["molecule_id"].isin(mids)]
        a1 = d[d["position"] <= 100].groupby("molecule_id")["candidate_key"].apply(list)
        b1 = ref.sort_values("position").groupby("molecule_id")["candidate_key"].apply(list)
        same = sum(a1.get(m) == b1.get(m) for m in mids)
        chk[name] = {"molecules": len(mids), "first_100_identical": int(same), "reference": rel(path)}
    doc["first_100_against_the_top100_tables"] = chk
    lengths = plain[plain["source"] != "fill"].groupby("molecule_id").size()
    doc["list_length_without_fill"] = {"plain_dev_AB_mean": round(float(lengths.mean()), 1), "plain_dev_AB_median": float(lengths.median()),
                                       "kaggle_tier_B_rows_per_molecule": round(KAGGLE_TIER_B_ROWS / MOLECULES, 1)}
    adducts = sim_adducts(1)
    doc["glacier_scope"] = {"plain dev would-be A+B (the projection's lists)": glacier_scope(plain, wa + wb, adducts),
                            "regrouped would-be B": glacier_scope(regr, rids, adducts)}
    log("timing the scorers")
    doc["timing"] = time_scorers(plain, wa + wb, processes, log=log)
    doc["projection"] = project(doc)
    doc["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return doc


def project(doc: dict) -> dict:
    """The Kaggle projections and the rule of results/rankers/scope/README.md, from measure's numbers."""
    t = doc["timing"]
    per_cand = {"frag2": t["frag2"]["s_per_extra_candidate"] * KAGGLE_FACTOR, "analogue": t["analogue"]["s_per_extra_candidate"] * KAGGLE_FACTOR,
                "fragments_check": t["fragments_check"]["s_per_extra_candidate"] * KAGGLE_FACTOR}
    whole_len = max(doc["list_length_without_fill"]["plain_dev_AB_mean"], doc["list_length_without_fill"]["kaggle_tier_B_rows_per_molecule"])
    lens = {str(N): float(N) for N in NS} | {"whole": whole_len}
    gl = doc["glacier_scope"]["plain dev would-be A+B (the projection's lists)"]
    a40 = gl["40"]["simulations_per_molecule"]
    glacier = {}
    for G in ("40", "100", "200", "300", "500"):
        a = gl[G]["simulations_per_molecule"] * MOLECULES
        b = KAGGLE_SIMS_G40 * gl[G]["simulations_per_molecule"] / a40
        n = max(a, b)
        glacier[G] = {"simulations_a": round(a), "simulations_b": round(b), "simulations": round(n), "hours": round(n * KAGGLE_SIM_S / HOURS, 3)}
    g_ok = lambda N: [G for G in (40, 100, 200) if (N == "whole" or G <= int(N)) and glacier[str(G)]["hours"] < 3.0]  # noqa: E731
    rows = {}
    cov = doc["coverage"]["regrouped would-be B (the rule's set)"]
    for N, L in lens.items():
        gs = g_ok(N)
        G = max(gs) if gs else None
        scorer_h = {k: round(v * MOLECULES * L / HOURS, 3) for k, v in per_cand.items()}
        total = scorer_h["frag2"] + scorer_h["analogue"] + (glacier[str(G)]["hours"] if G else float("inf"))
        share = cov[N]["share"]
        rows[N] = {"candidates_per_molecule": L, "coverage_regrouped": share, "G": G, "hours": scorer_h, "glacier_hours": glacier[str(G)]["hours"] if G else None,
                   "frag2_analogue_glacier_hours": round(total, 3), "under_5_hours": total < 5.0, "coverage_at_least_0.90": share >= 0.90}
    meets = [N for N in lens if rows[N]["under_5_hours"] and rows[N]["coverage_at_least_0.90"]]
    under = [N for N in lens if rows[N]["under_5_hours"]]
    if meets:
        choice, how = meets[0], "the smallest N with coverage >= 0.90 under 5 hours"
    elif under:
        choice, how = under[-1], "no N reaches 0.90 under the budget: the largest N under 5 hours"
    else:
        choice, how = None, "no N under 5 hours"
    return {"per_candidate_kaggle_s": per_cand, "glacier": glacier, "by_N": rows, "choice": {"N": choice, "G": rows[choice]["G"] if choice else None, "how": how}}


# ----------------------------------------------------------------------------------------- phase 2: the paired read

RULE = {"regrouped_gain": 0.03, "would_be_A_loss": -0.01, "class1_loss": -0.01}  # the first rule (README.md), reported for the record
RULE2 = {"p2B": 0.2, "would_be_A_loss": -0.03, "class1_loss": -0.03}  # the amendment of 2 November 2026, 23:28: it decides


MODEL_FILES: dict = {}  # compare --model LABEL=PATH: a label read from another file (e.g. an export of main's, git show)


def model_file(label: str) -> Path:
    """The exported model of `label`: MODEL_FILES[label] when given, else predict/rerank_model_<label>.json."""
    return Path(MODEL_FILES[label]) if label in MODEL_FILES else ROOT / "predict" / f"rerank_model_{label}.json"


def model_of(label: str):
    """(TreeModel, its scorers) of model_file(label), with rankers.regroup.model_of's check of the features; an export on
    a declared feature subset or with a documentation prior comes wrapped as it is served (predict.prior.served_model:
    its beta the registered variant merge_rerank_<label>'s rerank.prior_beta, else the export's meta.prior_beta)."""
    from predict.prior import served_model
    from predict.rerank import FEATURES, TreeModel
    from predict.scorers import load
    path = model_file(label)
    m = TreeModel.read(path)
    scorers = list(m.doc.get("meta", {}).get("scorers", []))
    want = tuple(FEATURES) + tuple(c for s in scorers for c in load(s).columns)
    m = served_model(m, want, registered_rerank(label))
    if tuple(m.features) != want:
        raise SystemExit(f"{path}: its features are not FEATURES plus the columns of {scorers}")
    return m, scorers


def registered_rerank(label: str) -> dict | None:
    """The rerank block of the variant merge_rerank_<label> when it is registered and reads this label's export, else
    None (a --model override or an unregistered export reads its own meta)."""
    import json
    if label in MODEL_FILES:
        return None
    v = json.loads((ROOT / "predict" / "merge_params.json").read_text())["variants"].get(f"merge_rerank_{label}")
    r = (v or {}).get("rerank")
    return r if r and r.get("model") == f"rerank_model_{label}.json" else None


def model_record(label: str) -> dict:
    import hashlib
    path = model_file(label)
    return {"model": rel(path), "md5": hashlib.md5(path.read_bytes()).hexdigest()}


def model_rr(label: str, top: int | None, keep: set | None, tag: str | None = None) -> tuple:
    """Exported model `label` (model_file: predict/rerank_model_<label>.json unless compare --model names another file)
    read on tier 1's tables of scope `top` (None: S4's first 100) and table tag `tag` (None: final30's tables; another
    ranker checkpoint's otherwise): (tier-1 ids, {condition: rr}, regrouped ids, regrouped class-2 rr), restricted to
    `keep`."""
    import benchmark.merge_rerank as MR
    from rankers.stack import VARIANT, StackTier, restrict
    m, scorers = model_of(label)
    t1, t1r = StackTier(1, False, scorers, top=top, tag=tag), StackTier(1, True, scorers, top=top, tag=tag)
    if keep is not None:
        t1, t1r = restrict(t1, keep), restrict(t1r, keep)
    rr = MR.rr_by_condition(t1, MR.order_key(t1, m.raw(t1.matrix(m.features)).astype(np.float64), VARIANT))
    rrr = MR.rr_by_condition(t1r, MR.order_key(t1r, m.raw(t1r.matrix(m.features)).astype(np.float64), VARIANT))["class2"]
    res = None  # tier 1's regrouped table with the counts resampled (branch rankers-regroup2's; its _top<N> version here)
    try:
        t1s = StackTier(1, True, scorers, variant="resample", top=top, tag=tag)
    except FileNotFoundError:
        t1s = None
    if t1s is not None:
        if keep is not None:
            t1s = restrict(t1s, keep)
        res = (t1s.ids, MR.rr_by_condition(t1s, MR.order_key(t1s, m.raw(t1s.matrix(m.features)).astype(np.float64), VARIANT))["class2"])
    model_rr.resample = res
    return t1.ids, rr, t1r.ids, rrr, scorers


OOF_FILES: dict = {}  # compare --oof LABEL=PATH: a model's tier-2 out-of-fold rr (rankers/stack.py's oof_<label>.parquet)


def side_name(label: str, top: int | None, tag: str | None = None) -> str:
    """A compare side's name: label@top<N>, with :<tag> for the tables of another ranker checkpoint."""
    return f"{label}@top{top or 100}" + (f":{tag}" if tag else "")


def parse_scope(token: str) -> tuple[int | None, str | None]:
    """compare --pair's scope token: N (S4's first N; 100 is the scope of before) or N:TAG (the tables built with
    another ranker checkpoint under the table tag TAG, benchmark/rerank_features.py --tag)."""
    from rankers.common import check_tag
    n, _, tag = str(token).partition(":")
    top = None if int(n) == 100 else int(n)
    return top, (check_tag(tag) if tag else None)


def oof_pairing(a: str, b: str, keep: set | None) -> dict | None:
    """The tier-2 out-of-fold readings of two runs' stacked models paired by molecule (OOF_FILES: each run's
    oof_<label>.parquet, rows model, table, condition, molecule_id, rr): per condition, the mixes and, where both have
    them, the regrouped lists' class 2; over the molecules both files hold (and `keep`); None when a file is missing."""
    import benchmark.merge_rerank as MR
    if a not in OOF_FILES or b not in OOF_FILES:
        return None
    d = {}
    for lab in (a, b):
        f = pd.read_parquet(OOF_FILES[lab])
        f = f[f["model"] == "stacked"].copy()
        f["molecule_id"] = f["molecule_id"].astype(str)
        d[lab] = f
    out = {"files": {lab: rel(Path(OOF_FILES[lab])) for lab in (a, b)}}
    for table in ("plain", "retier"):
        fa, fb = d[a][d[a]["table"] == table], d[b][d[b]["table"] == table]
        if fa.empty or fb.empty:
            continue
        ids = sorted(set(fa["molecule_id"]) & set(fb["molecule_id"]) & (keep if keep is not None else set(fa["molecule_id"])))
        only = len(set(fa["molecule_id"]) ^ set(fb["molecule_id"]))
        conds = [c for c in MR.CONDITIONS if c in set(fa["condition"]) and c in set(fb["condition"])]
        ra = {c: fa[fa["condition"] == c].set_index("molecule_id")["rr"].reindex(ids).to_numpy(np.float64) for c in conds}
        rb = {c: fb[fb["condition"] == c].set_index("molecule_id")["rr"].reindex(ids).to_numpy(np.float64) for c in conds}
        ids = np.array(ids)
        out[table] = {"n": len(ids), "molecules_in_one_file_only": only, a: MR.reading(ra, ids, False), b: MR.reading(rb, ids, False),
                      "paired": MR.paired_reading(ra, rb, ids)}
    return out


def compare(pairs: list[tuple], keep_path: str | None, rules: bool = True) -> dict:
    """Each (a, top_a, b, top_b) or (a, top_a, b, top_b, tag_a, tag_b): model a read on the tables of scope top_a (and
    table tag tag_a: another ranker checkpoint's tables) against model b on those of top_b (tag_b), on the same dev
    molecules (`keep_path`, the dev set without the final slice): the realistic readings (rankers/realistic.py), the
    expected board delta and (with `rules`) the rule of results/rankers/scope/README.md; each model's file and md5; and,
    when both models have an out-of-fold file (OOF_FILES), their tier-2 out-of-fold readings paired."""
    import benchmark.merge_rerank as MR
    import rankers.realistic as RL
    from rankers.common import read_ids
    keep = read_ids(keep_path)
    pairs = [tuple(p) if len(p) == 6 else (*p, None, None) for p in pairs]
    tags = {t for p in pairs for t in p[4:] if t is not None}
    if len(tags) > 1:
        raise SystemExit(f"one table tag per compare run (its metric-key file layers the scope's): {sorted(tags)}")
    if tags:
        use_tag(next(iter(tags)))  # the tag's metric-key file holds the scope's keys too, so both sides keep the dedup
    use_metric_keys()
    doc = {"keep_ids": keep_path, "git_commit": git_commit(), "set": RL.DEV_NOTE, "final_slice_md5": RL.final_slice_info()["md5"], "pairs": {}}
    if tags:
        doc["metric_keys"] = rel(METRIC_KEYS)
    cache = {}
    for a, ta, b, tb, ga, gb in pairs:
        resample = {}
        for lab, top, tag in ((a, ta, ga), (b, tb, gb)):
            if (lab, top, tag) not in cache:
                cache[(lab, top, tag)] = model_rr(lab, top, keep, tag)
                cache[(lab, top, tag, "resample")] = model_rr.resample
            resample[lab] = cache[(lab, top, tag, "resample")]
        ia, ra, ira, rra, sa = cache[(a, ta, ga)]
        ib, rb, irb, rrb, sb = cache[(b, tb, gb)]
        if list(ia) != list(ib) or list(ira) != list(irb):
            raise ValueError("the two scopes' tables hold different molecules")
        na, nb = side_name(a, ta, ga), side_name(b, tb, gb)
        dev = RL.dev_mask(ia)
        devr = RL.dev_mask(ira)
        r = RL.realistic({na: ra, nb: rb}, ia, RL.group_masks(ia), dev, {na: rra, nb: rrb}, ira, devr, [(na, nb)])
        p = r["paired"][f"{na} - {nb}"]
        reg, wa, c1 = p[RL.REGROUPED], p[RL.CLASS2A], p[RL.CLASS1]
        rule = {"regrouped class2 >= +0.03, interval above 0": {"difference": reg["difference"], "ci95": reg["ci95"],
                                                                "holds": reg["difference"] >= RULE["regrouped_gain"] and reg["ci95"][0] > 0},
                "would-be A class2 >= -0.01": {"difference": wa["difference"], "holds": wa["difference"] >= RULE["would_be_A_loss"]},
                "class 1 (refs >= 1) >= -0.01": {"difference": c1["difference"], "holds": c1["difference"] >= RULE["class1_loss"]}}
        rule["adopted"] = all(v["holds"] for v in rule.values())
        # the amended rule: the board at p2B 0.2 with the regrouped term the mean over the kept and the resampled tables
        boards = {"kept": r["expected_board"][f"{na} - {nb}"]}
        mean_parts = None
        if resample.get(a) is not None and resample.get(b) is not None:
            (sia, sra), (sib, srb) = resample[a], resample[b]
            d = RL.dev_mask(sia)
            m = np.asarray(RL.group_masks(ia)["refs >= 1"]) & dev
            wa_m = np.asarray(RL.group_masks(ia)["would-be A"]) & dev
            base = {RL.CLASS1: (ia[m], ra["class1"][m] - rb["class1"][m]), RL.CLASS2A: (ia[wa_m], ra["class2"][wa_m] - rb["class2"][wa_m])}
            kept = pd.Series(rra - rrb, index=ira)[ira[devr]]
            res_ = pd.Series(sra - srb, index=sia)[sia[d]]
            if set(kept.index) != set(res_.index):
                raise ValueError("the kept and the resampled regrouped tables hold different dev molecules")
            boards["resampled"] = RL.board_reading({**base, RL.REGROUPED: (np.asarray(res_.index), res_.to_numpy())})
            mean = (kept + res_.reindex(kept.index)) / 2
            mean_parts = (np.asarray(mean.index), mean.to_numpy())
            boards["mean of kept and resampled"] = RL.board_reading({**base, RL.REGROUPED: mean_parts})
        decide = boards.get("mean of kept and resampled") or boards["kept"]
        b2 = decide[f"{RULE2['p2B']:g}"]
        rule2 = {"board at p2B 0.2 > 0, interval above 0": {"delta": b2["delta"], "ci95": b2["ci95"], "table": "mean of kept and resampled" if mean_parts is not None else "kept",
                                                              "holds": b2["delta"] > 0 and b2["ci95"][0] > 0},
                 "would-be A class2 >= -0.03": {"difference": wa["difference"], "holds": wa["difference"] >= RULE2["would_be_A_loss"]},
                 "class 1 (refs >= 1) >= -0.03": {"difference": c1["difference"], "holds": c1["difference"] >= RULE2["class1_loss"]}}
        rule2["adopted"] = all(v["holds"] for v in rule2.values())
        sec = {"tier1 conditions": {o: MR.reading(v, ia, False, dev)["conditions"] for o, v in ((na, ra), (nb, rb))},
               "tier1 paired, all dev molecules": MR.paired_reading(ra, rb, ia, dev)}
        if resample.get(a) is not None and resample.get(b) is not None:
            (sia, sra), (sib, srb) = resample[a], resample[b]
            if list(sia) != list(sib):
                raise ValueError("the two scopes' resample tables hold different molecules")
            d = RL.dev_mask(sia)
            sec["regrouped, counts resampled (not in the rule)"] = {"n": int(d.sum()), na: MR.r4(sra[d].mean()), nb: MR.r4(srb[d].mean()),
                                                                    "paired": RL.with_width(MR.paired(sra[d], srb[d], sia[d]))}
        sides = {"a": {"label": a, "top": ta or 100, "scorers": sa, **model_record(a)}, "b": {"label": b, "top": tb or 100, "scorers": sb, **model_record(b)}}
        for x, tag in (("a", ga), ("b", gb)):
            if tag is not None:
                sides[x]["table_tag"] = tag
        t2 = oof_pairing(a, b, keep)
        if t2 is not None:
            sec["tier2 out of fold (stacked models' own folds)"] = t2
        doc["pairs"][f"{na} - {nb}"] = {**sides, "realistic": r, "boards": boards, "secondary": sec} | ({"rule": rule, "rule_amended": rule2} if rules else {})
    return doc


def summary_markdown(doc: dict) -> list[str]:
    """One line per pair: the paired differences of the realistic readings [95 %] and the expected board delta with the
    regrouped term the mean of the kept and the resampled tables (the kept table alone where the resampled one is
    missing) at p2B 0, 0.1, 0.2 and 0.3 [joint bootstrap 95 %]."""
    import rankers.realistic as RL
    def f(d):
        return f"{d['difference']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]"
    L = ["| pair (a - b) | class 1, refs >= 1 | class 2, would-be A | class 2, would-be B (plain rows) | regrouped, kept | regrouped, resampled "
         "| board p2B 0 | 0.1 | 0.2 | 0.3 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name, v in doc["pairs"].items():
        p = v["realistic"]["paired"][name]
        res = v["secondary"].get("regrouped, counts resampled (not in the rule)")
        b = v["boards"].get("mean of kept and resampled") or v["boards"]["kept"]
        L.append(f"| {name} | {f(p[RL.CLASS1])} | {f(p[RL.CLASS2A])} | {f(p['class2, would-be B'])} | {f(p[RL.REGROUPED])} | "
                 f"{f(res['paired']) if res else ''} | " + " | ".join(f"{b[k]['delta']:+.4f} [{b[k]['ci95'][0]:+.4f}, {b[k]['ci95'][1]:+.4f}]" for k in ("0", "0.1", "0.2", "0.3")) + " |")
    n = next(iter(doc["pairs"].values()))["realistic"]["paired"]
    n = next(iter(n.values()))
    L += ["", "n: " + ", ".join(f"{k} {n[k]['n']}" for k in (RL.CLASS1, RL.CLASS2A, "class2, would-be B", RL.REGROUPED)) +
          "; the board's shares p1 0.19, p2A 0.28 (rankers/realistic.py)."]
    return L


def compare_markdown(doc: dict) -> str:
    import rankers.realistic as RL
    ruled = any("rule" in v for v in doc["pairs"].values())
    L = [f"# {'Wider scope against TOP 100' if ruled else 'Paired readings, no rule applied'} (rankers/scope.py compare)", "",
         f"Code {doc['git_commit']}; restricted to {doc['keep_ids']}; {doc['set']} (final slice md5 {doc['final_slice_md5']}).", ""]
    if doc.get("command"):
        L += ["Command: `.venv/bin/python -I " + doc["command"] + "`", ""]
    L += summary_markdown(doc) + [""]
    for name, v in doc["pairs"].items():
        L += [f"## {name}", ""]
        if "md5" in v["a"]:
            L += ["Models: " + "; ".join(f"{v[x]['label']} `{v[x]['model']}` (md5 `{v[x]['md5']}`, TOP {v[x]['top']}"
                                         + (f", tables tagged {v[x]['table_tag']}" if v[x].get("table_tag") else "") + ")" for x in ("a", "b")) + ".", ""]
        t2 = v["secondary"].get("tier2 out of fold (stacked models' own folds)")
        if t2:
            for table in ("plain", "retier"):
                if table in t2:
                    p2 = t2[table]["paired"]
                    keys = [k for k in ("20/40/40", "class1", "class2") if k in p2]
                    L += [f"Tier 2 out of fold, {'plain rows' if table == 'plain' else 'regrouped lists'} (n = {t2[table]['n']}): "
                          + ", ".join(f"{k} {p2[k]['difference']:+.4f} [{p2[k]['ci95'][0]:+.4f}, {p2[k]['ci95'][1]:+.4f}]" for k in keys) + ".", ""]
        L += RL.markdown(v["realistic"], name)
        if "rule" in v:
            L += ["", "| first rule (record only) | difference | holds |", "|---|---|---|"]
            for k, r in v["rule"].items():
                if k != "adopted":
                    L.append(f"| {k} | {r['difference']:+.4f}{' ' + str(r['ci95']) if 'ci95' in r else ''} | {'yes' if r['holds'] else 'no'} |")
        r2 = v["secondary"].get("regrouped, counts resampled (not in the rule)")
        if r2:
            p2 = r2["paired"]
            L += ["", f"Regrouped would-be B with the counts resampled (n = {r2['n']}, not in the rule): "
                  + ", ".join(f"{k} {r2[k]}" for k in r2 if k not in ("n", "paired")) + f"; difference {p2['difference']:+.4f} [{p2['ci95'][0]:+.4f}, {p2['ci95'][1]:+.4f}]."]
        L += ["", "| expected board delta, regrouped term | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |", "|---|---|---|---|---|"]
        for t, b in v["boards"].items():
            L.append(f"| {t} | " + " | ".join(f"{b[k]['delta']:+.4f} [{b[k]['ci95'][0]:+.4f}, {b[k]['ci95'][1]:+.4f}]" if b.get(k) else "" for k in ("0", "0.1", "0.2", "0.3")) + " |")
        if "rule_amended" not in v:
            L.append("")
            continue
        L += ["", "| amended rule (decides) | value | holds |", "|---|---|---|"]
        for k, r in v["rule_amended"].items():
            if k != "adopted":
                val = f"{r['delta']:+.4f} {r['ci95']} ({r['table']})" if "delta" in r else f"{r['difference']:+.4f}"
                L.append(f"| {k} | {val} | {'yes' if r['holds'] else 'no'} |")
        L += ["", f"First rule (for the record): {'met' if v['rule']['adopted'] else 'not met'}. "
              f"Adopted under the amended rule: **{'yes' if v['rule_amended']['adopted'] else 'no'}**.", ""]
    return "\n".join(L)


def register(label: str, top: int, glacier_top: int, base: str = "merge_rerank_combined3") -> dict:
    """predict/merge_params.json with the variant merge_rerank_<label>: `base`'s settings and kaggle block, the model
    rerank_model_<label>.json (exported by rankers/stack.py --top), the scope (top, keep = top + 50) and GLACIER's G
    (scorer_extra, when not 40). Key order kept; an existing variant of that name is replaced."""
    from predict.scorers.glacier._scorer import TOP_POSITIONS, TOP_POSITIONS_KEY
    path = ROOT / "predict" / "merge_params.json"
    params = json.loads(path.read_text())
    cfg = json.loads(json.dumps(params["variants"][base]))
    model = ROOT / "predict" / f"rerank_model_{label}.json"
    if not model.exists():
        raise SystemExit(f"{model} is missing: export it with rankers/stack.py --top {top} --label {label} --export")
    meta = json.loads(model.read_text()).get("meta", {})
    if meta.get("top") != top:
        raise SystemExit(f"{model} was trained at top {meta.get('top')}, not {top}")
    cfg["submission"] = f"{cfg['submission']}; scope: S4's first {top}, GLACIER's first {glacier_top} (results/rankers/scope/README.md)"
    cfg["rerank"] = {**cfg["rerank"], "model": model.name, "top": int(top), "keep": keep_for(top), "extra": list(meta.get("scorers", cfg["rerank"]["extra"]))}
    if int(glacier_top) != TOP_POSITIONS:
        cfg["rerank"]["scorer_extra"] = {TOP_POSITIONS_KEY: int(glacier_top)}
    params["variants"][f"merge_rerank_{label}"] = cfg
    path.write_text(json.dumps(params, indent=2) + "\n")
    return cfg


# ------------------------------------------------------------------------------------------ GLACIER's simulations

_GMODEL = None


def _glacier_init(threads: int) -> None:
    global _GMODEL
    from predict.scorers.glacier import load
    from predict.scorers.glacier._scorer import LOCAL_CHECKPOINT
    _GMODEL = load(LOCAL_CHECKPOINT, threads=threads)


def _glacier_one(pair):
    """One simulation exactly as GlacierScorer.simulate makes it (batch 1, the fixed energy, QTOF), kept as strongest()."""
    from predict.scorers.glacier import simulate
    from predict.scorers.glacier._scorer import INSTRUMENT, strongest
    s, a, e = pair
    sim = simulate(_GMODEL, [s], [float("nan") if e < 0 else e], a, INSTRUMENT, batch_size=1, device="cpu")[0]
    return pair, (None if sim is None else strongest(sim.mz, sim.intensity))


def glacier_pairs(top: int, g: int, tables, molecules: set | None, tag: str | None = None) -> set:
    """The (SMILES, adduct, energy key) pairs GLACIER's scorer simulates on the _top<N> tables `tables` (rankers.common
    table names without the suffix, e.g. t1, t1_retier, t2, t2_retier_resample) at scope G: per condition and molecule
    the first G keys whose composition occurs twice or more among them (the tables' composition, the scorer's
    function), times the molecule's comparable spectra's (adduct, energy) (predict.scorers.glacier.measured_spectra);
    `molecules` restricts the tier-2 tables; `tag` reads the tables built with another ranker checkpoint."""
    from predict.scorers.glacier._scorer import _ekey, measured_spectra
    from rankers.common import candidate_table, raw_rows
    out = set()
    for name in tables:
        tier, retier = int(name[1]), "retier" in name
        variant = "resample" if name.endswith("resample") else None
        d = candidate_table(tier, retier, ["condition", "molecule_id", "candidate_key", "position", "composition"], variant, top, tag)
        d = d[d["position"] <= g]
        if tier == 2 and molecules is not None:
            d = d[d["molecule_id"].isin(molecules)]
        cnt = d.groupby(["condition", "molecule_id", "composition"])["candidate_key"].transform("size")
        d = d[d["composition"].notna() & (cnt >= 2)]
        smiles = key_smiles(tier, retier, variant, top, tag)
        rows = raw_rows(tier)
        spec = {}
        for mid in d["molecule_id"].unique():
            spec[mid] = sorted({(sp.adduct, _ekey(sp.energy)) for sp in measured_spectra(rows.get(mid))})
        for mid, k in zip(d["molecule_id"], d["candidate_key"]):
            sm = smiles[k]
            for a, e in spec[mid]:
                out.add((sm, a, e))
    return out


def cached_pairs(cache: Path = SIM_CACHE) -> set:
    import pyarrow.parquet as pq
    out = set()
    for f in sorted(cache.glob("part-*.parquet")):
        t = pq.read_table(f, columns=["smiles", "adduct", "energy"])
        out.update(zip(t.column("smiles").to_pylist(), t.column("adduct").to_pylist(), t.column("energy").to_pylist()))
    return out


def write_sim_part(rows: list, sims: dict, cache: Path = SIM_CACHE) -> Path:
    """A part file of GLACIER's cache format (GlacierScorer.flush), named after the parts already there."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    cache.mkdir(parents=True, exist_ok=True)
    mz = [None if sims[k] is None else sims[k][0] for k in rows]
    it = [None if sims[k] is None else sims[k][1] for k in rows]
    t = pa.table({"smiles": pa.array([k[0] for k in rows], pa.string()), "adduct": pa.array([k[1] for k in rows], pa.string()),
                  "energy": pa.array([k[2] for k in rows], pa.float64()), "mz": pa.array(mz, pa.list_(pa.float64())),
                  "intensity": pa.array(it, pa.list_(pa.float64()))})
    i = len(list(cache.glob("part-*.parquet")))
    tmp = cache / f".part-{i:05d}.parquet.tmp"
    pq.write_table(t, tmp, compression="zstd")
    out = cache / f"part-{i:05d}.parquet"
    tmp.rename(out)
    return out


def presimulate(top: int, g: int, tables, molecules_file: str | None, processes: int = 3, threads: int = 4, recheck: int = 60, log=print,
                tag: str | None = None, cache: Path | None = None) -> dict:
    """GLACIER's simulations of the _top<N> tables at scope G that build/rankers/scope/sim_cache/ (or `cache`) lacks, on
    `processes` workers of `threads` torch threads each (the scorer's own 4 threads; one simulation at a time, so a value
    does not depend on the worker), appended to that cache as GLACIER's own part files; then rankers/score.py --scorer
    glacier finds them cached. `recheck` cached simulations are recomputed by the workers first and must agree exactly.
    `tag` reads the tables built with another ranker checkpoint."""
    from multiprocessing import get_context
    from rankers.common import read_ids
    cache = SIM_CACHE if cache is None else Path(cache)
    t0 = time.time()
    molecules = read_ids(molecules_file) if molecules_file else None
    want = glacier_pairs(top, g, tables, molecules, tag)
    have = cached_pairs(cache)
    todo = sorted(want - have)
    rec = {"top": top, "glacier_top": g, "tables": list(tables), "molecules_file": molecules_file, "pairs": len(want), "cached": len(want & have),
           "to_simulate": len(todo), "processes": processes, "threads": threads, "pairs_s": round(time.time() - t0, 1)}
    if tag is not None or cache != SIM_CACHE:
        rec.update({"tag": tag, "cache": rel(cache), "cache_parts_before": len(list(cache.glob("part-*.parquet")))})
    log(f"glacier presimulate: {len(want):,} pairs, {len(want & have):,} cached, {len(todo):,} to simulate on {processes} x {threads} threads")
    ctx = get_context("spawn")
    with ctx.Pool(processes, initializer=_glacier_init, initargs=(threads,)) as pool:
        if recheck:
            import pyarrow.parquet as pq
            f = sorted(cache.glob("part-*.parquet"))[0]
            t = pq.read_table(f).slice(0, recheck).to_pydict()
            got = dict(pool.map(_glacier_one, list(zip(t["smiles"], t["adduct"], t["energy"])), chunksize=5))
            diff = 0.0
            same = True
            for s, a, e, mz, it in zip(t["smiles"], t["adduct"], t["energy"], t["mz"], t["intensity"]):
                v = got[(s, a, e)]
                if (v is None) != (mz is None):
                    same = False
                    continue
                if v is not None:
                    if len(v[0]) != len(mz):
                        same = False
                        continue
                    diff = max(diff, float(np.max(np.abs(v[0] - np.asarray(mz)))), float(np.max(np.abs(v[1] - np.asarray(it)))))
            rec["recheck"] = {"part": f.name, "simulations": len(t["smiles"]), "same_peaks": same, "max_abs_difference": diff}
            log(f"glacier presimulate: recheck of {len(t['smiles'])} cached simulations: {rec['recheck']}")
            if not same or diff != 0.0:
                raise SystemExit("the workers' simulations differ from the cache's: not appended")
        t1 = time.time()
        buf, sims, parts = [], {}, []
        for n, (pair, v) in enumerate(pool.imap_unordered(_glacier_one, todo, chunksize=20)):
            sims[pair] = v
            buf.append(pair)
            if len(buf) >= 5000:
                parts.append(write_sim_part(buf, sims, cache).name)
                sims = {}
                buf = []
                log(f"glacier presimulate: {n + 1:,}/{len(todo):,} ({time.time() - t1:.0f} s)")
        if buf:
            parts.append(write_sim_part(buf, sims, cache).name)
    secs = time.time() - t1
    rec.update({"simulate_s": round(secs, 1), "ms_per_simulation_wall": round(1000 * secs / max(len(todo), 1), 2), "parts_written": parts,
                "total_s": round(time.time() - t0, 1), "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
    return rec


def compare_tables(a_path, b_path) -> dict:
    """Two candidate tables row by row on (condition, molecule_id, position): the same keys and labels, and per float
    column the rows differing and the largest difference (the tier-B embeddings move with torch's thread count)."""
    a, b = pd.read_parquet(a_path), pd.read_parquet(b_path)
    key = ["condition", "molecule_id", "position"]
    for d in (a, b):
        d["molecule_id"] = d["molecule_id"].astype(str)
    a, b = a.sort_values(key).reset_index(drop=True), b.sort_values(key).reset_index(drop=True)
    out = {"a": rel(a_path), "b": rel(b_path), "rows": [len(a), len(b)], "molecules": [int(a["molecule_id"].nunique()), int(b["molecule_id"].nunique())]}
    if len(a) != len(b) or not (a[key].to_numpy() == b[key].to_numpy()).all():
        out["same_rows"] = False
        return out
    out["same_rows"] = True
    out["same_keys"] = bool((a["candidate_key"].to_numpy() == b["candidate_key"].to_numpy()).all())
    out["same_labels"] = bool((a["is_answer"].to_numpy() == b["is_answer"].to_numpy()).all())
    cols = {}
    for c in a.columns:
        if c in key or c not in b.columns or c in ("candidate_key", "is_answer"):
            continue
        x, y = a[c].to_numpy(), b[c].to_numpy()
        if x.dtype.kind == "f":
            eq = (x == y) | (np.isnan(x) & np.isnan(y))
            cols[c] = {"rows_differing": int((~eq).sum()), "max_abs_difference": float(np.nanmax(np.abs(x[~eq] - y[~eq]))) if (~eq).any() else 0.0}
        else:
            cols[c] = {"rows_differing": int((x != y).sum())}
    out["columns_differing"] = {c: v for c, v in cols.items() if v["rows_differing"]}
    return out


def prefix_check(top: int, tables=("t1", "t1_retier", "t2")) -> dict:
    """The first 100 rows of each _top<N> table against the TOP-100 table, per condition and molecule: the same keys in
    the same order (S4's order read further is the same order), the same labels, and the features that do not depend on
    the list's length equal up to the tier-B embeddings' float noise (the others, s4_rank aside, are the same columns)."""
    import pyarrow.parquet as pq
    from predict.rerank import FEATURES
    from rankers.common import table_name
    out = {}
    for name in tables:
        tier, retier = int(name[1]), "retier" in name
        wide = MERGE_BUILD / f"rerank_{table_name(tier, retier, None, top)}.parquet"
        if not wide.exists():
            continue
        cols = ["condition", "molecule_id", "candidate_key", "position", "is_answer", *FEATURES]
        a = pq.read_table(wide, columns=cols, filters=[("position", "<=", 100)]).to_pandas()
        b = pq.read_table(MERGE_BUILD / f"rerank_{table_name(tier, retier)}.parquet", columns=cols).to_pandas()
        key = ["condition", "molecule_id", "position"]
        for d in (a, b):
            d["molecule_id"] = d["molecule_id"].astype(str)
        m = a.merge(b, on=key, how="outer", suffixes=("", "_100"), indicator=True)
        both = m[m["_merge"] == "both"]
        rec = {"rows_top_first_100": len(a), "rows_top100": len(b), "rows_in_one_only": int((m["_merge"] != "both").sum()),
               "keys_differing": int((both["candidate_key"] != both["candidate_key_100"]).sum()),
               "labels_differing": int((both["is_answer"] != both["is_answer_100"]).sum()),
               "molecules_with_a_key_differing": int(both.loc[both["candidate_key"] != both["candidate_key_100"], "molecule_id"].nunique())}
        feats = {}
        for f in FEATURES:
            x, y = both[f].to_numpy(np.float64), both[f"{f}_100"].to_numpy(np.float64)
            eq = (x == y) | (np.isnan(x) & np.isnan(y))
            if (~eq).any():
                feats[f] = {"rows_differing": int((~eq).sum()), "max_abs_difference": float(np.nanmax(np.abs(x[~eq] - y[~eq])))}
        rec["features_differing"] = feats
        out[name] = rec
    return out


# ------------------------------------------------------------------------------------- the kernel's time on Kaggle

PROBE = SCOPE_RESULTS / "kernel_probe"


def placeholder_scores(methods) -> dict:
    """The probe's submissions (build/rankers/scope/kernel_probe/<method>.csv) on the placeholder's recovered answers, as
    deploy/kaggle.py's score_placeholder reads them (the scope's own key cache)."""
    import benchmark.scorer as BS
    BS.KEY_CACHE = SCOPE_BUILD / "benchmark_key_cache.parquet"
    ans = pd.read_parquet(ROOT / "build" / "predict" / "placeholder_answers.parquet")
    out = {}
    for m in methods:
        s, _ = BS.score(BS.read_submission(SCOPE_BUILD / "kernel_probe" / f"{m}.csv"), ans, slices=())
        out[m] = {k: (round(float(s[k]), 4) if isinstance(s[k], float) else s[k]) for k in ("n", "mrr", "hit@1", "hit@25")}
    return out


def simulations_of(log_path) -> tuple[int, float]:
    import re
    for line in Path(log_path).read_text().splitlines():
        m = re.search(r"glacier: ([0-9,]+) simulations in ([0-9.]+) s", line)
        if m:
            return int(m.group(1).replace(",", "")), float(m.group(2))
    raise ValueError(f"no GLACIER line in {log_path}")


def kernel_projection(base: str = "merge_rerank_combined3", wide: str = "merge_rerank_combined3_top300") -> dict:
    """The kernel's Kaggle time of `wide` (400 placeholder molecules, 4 CPUs) from the laptop probes at 4 CPUs
    (rankers/scope_kernel_probe.sh; results/rankers/scope/kernel_probe/): (1) 6 times the laptop's total (the brief's rule);
    (2) calibrated stage by stage on `base`, which ran on Kaggle as kernel v14 (results/kaggle/v14/timing.json): the
    stages the scope does not touch at v14's Kaggle seconds, GLACIER at v14's seconds per simulation (and at v13's 129 ms)
    times the probe's simulations, every other re-rank stage at its v14 / laptop ratio (6 for the model's pass, whose
    Kaggle time was below the laptop's)."""
    lap = {m: json.loads((PROBE / f"{m}_timing.json").read_text()) for m in (base, wide)}
    kag = json.loads((ROOT / "results" / "kaggle" / "v14" / "timing.json").read_text())
    sims = {m: simulations_of(PROBE / f"{m}.log") for m in (base, wide)}
    import re
    m = re.search(r"glacier: ([0-9,]+) simulations in ([0-9.]+) s", (ROOT / "results" / "kaggle" / "v14" / "log.txt").read_text())
    k_sims, k_sim_s = int(m.group(1).replace(",", "")), float(m.group(2))
    fixed = ("load", "index", "ranker_load", "embed_queries", "pool_counts", "windows")
    rb, rw, rk = lap[base]["stages_s"]["rerank"], lap[wide]["stages_s"]["rerank"], kag["stages_s"]["rerank"]
    ratio = {s: rk[s] / rb[s] for s in ("fragments_s", "extra_frag2_s", "extra_analogue_s")}
    ratio["model_s"] = KAGGLE_FACTOR
    per_sim = k_sim_s / k_sims
    other_lists = lambda st: st["lists"] - sum(st["rerank"][s] for s in ("fragments_s", "features_s", "model_s"))  # noqa: E731  (hits, writing)
    est = {"fixed_stages_at_v14": round(sum(kag["stages_s"][s] for s in fixed), 1),
           **{s: round(rw[s] * ratio[s], 1) for s in ratio},
           "glacier": round(sims[wide][0] * per_sim, 1),
           "base_features_and_other_list_steps": round((rw["features_s"] - sum(rw[s] for s in ("extra_frag2_s", "extra_glacier_s", "extra_analogue_s"))
                                                        + other_lists(lap[wide]["stages_s"])) * KAGGLE_FACTOR, 1)}
    total = sum(est.values())
    return {"laptop_s": {base: lap[base]["total_s"], wide: lap[wide]["total_s"]},
            "laptop_glacier": {m: {"simulations": sims[m][0], "seconds": sims[m][1]} for m in (base, wide)},
            "kaggle_v14": {"total_s": kag["total_s"], "glacier_simulations": k_sims, "glacier_s": k_sim_s, "s_per_simulation": round(per_sim, 4),
                           "ratio_to_the_laptop_probe": round(kag["total_s"] / lap[base]["total_s"], 2)},
            "projection_6x_s": round(KAGGLE_FACTOR * lap[wide]["total_s"], 1),
            "projection_calibrated_s": round(total, 1), "calibrated_parts_s": est, "stage_ratios_v14_over_laptop": {k: round(v, 2) for k, v in ratio.items()},
            "projection_calibrated_glacier_129ms_s": round(total - est["glacier"] + sims[wide][0] * KAGGLE_SIM_S, 1),
            "placeholder": placeholder_scores((base, wide)), "limit_s": 9 * HOURS}


# ---------------------------------------------------------------------------------------------- the unchanged check

def served_lists(method: str, molecules: list[str], conditions=("class2",), tier: int = 1, processes: int = 4, log=print) -> dict:
    """{condition: {molecule_id: the served SMILES list}} of `method` on `molecules`, through the prediction path's
    pieces as benchmark/baselines.py's run_merge_tier calls them (the ranker side built with side_kwargs of the
    variant's rerank block, the condition's visible library and forbidden keys, predict.rerank.Reranker.lists with the
    extra scorers), the shared caches read only (the scope's fragment, fingerprint and GLACIER caches)."""
    import benchmark.baselines as BL
    from benchmark import COMBINED
    from benchmark.conditions import hidden_candidate_keys, library_mask
    from predict import CHECKPOINT, POOL_EMBEDDINGS
    from predict.merge import MergeRanker, PoolCounts, library_hits, load_params, molecule_query, variant_config
    from predict.methods import guesses
    from predict.ranker import RankerScorer
    from predict.rerank import Reranker, molecule_context, side_kwargs
    from predict.scorers import Context
    from predict.scorers.glacier._scorer import SIM_CACHE_ENV
    from predict.search import Library
    from ranker import BENCHMARK_BUILD
    from ranker.score import load_queries as load_ranker_queries
    from predict.ranker import variant_ranker
    os.environ.setdefault(SIM_CACHE_ENV, str(SIM_CACHE))
    params = load_params()
    rcfg = variant_config(method, params)["rerank"]
    queries = BL.load_queries(tier)
    rq = load_ranker_queries(BENCHMARK_BUILD / f"tier{tier}_queries.parquet")
    checkpoint, embeddings, tag = variant_ranker(variant_config(method, params), CHECKPOINT, POOL_EMBEDDINGS, log)  # a variant's ranker block (final30 without one)
    scorer = RankerScorer(checkpoint, embeddings, POOL, "A", "cpu", log=log)
    emb_of, _ = BL.merge_query_embeddings(scorer, tier, rq, log, None if tag is None else BL.query_embeddings_path(tier, tag))
    mols = [molecule_query(m, rq[m], emb_of[m], params, log) for m in molecules]
    counts = PoolCounts.read(POOL, "AB", log=log)
    side = MergeRanker.for_variant(ScopeFingerprints(scorer), params, method, POOL, pool_counts=counts, fingerprint_cache=Path(BL.TIER_B_FINGERPRINTS.format(tier=tier)),
                                   processes=processes, log=log, **side_kwargs(rcfg))
    side.prepare(mols)
    BL.seed_metric_keys()
    rr = Reranker(params, counts, cache=fragment_cache(log), processes=processes, variant_name=method, log=log)
    contexts = {m.molecule_id: molecule_context(m, rq[m.molecule_id]) for m in mols}
    lib = Library(COMBINED)
    rows = BL.raw_query_rows(tier)
    out = {}
    for c in conditions:
        visible = library_mask(lib.molecule_key, lib.observation_key, tier, c)
        index = lib.index(visible)
        forbidden = hidden_candidate_keys(tier, c)
        hits_of = {m: library_hits(queries[m], lib, index, params["library_ppm"], forbidden, keep=scorer.smiles_of) for m in molecules}
        ctx = Context("serve", library=lib, index=index, visible=visible, smiles_of=side.smiles_of, processes=processes, log=log, key=(tier, c))
        lists = rr.lists(side, contexts, hits_of, forbidden, rows_of=rows, scorer_context=ctx)
        out[c] = {m: guesses(lists[m], {k: side.smiles_of(k) for k in lists[m]}) for m in molecules}
    return out


def check_unchanged(method: str = "merge_rerank_combined3", n: int = 30, conditions=("class2", "class1"), seed: int = 0, processes: int = 4,
                    log=print) -> dict:
    """`method`'s served lists on a seeded sample of `n` dev molecules of tier 1, computed by this branch's code, against
    the lists of main's end-to-end run (build/benchmark/submissions/<method>@poolAB_t1_<condition>.csv, written by
    benchmark/baselines.py for the skew check of results/benchmark/hygiene/README.md): identical lists mean the scope
    parameters left the variant as it was."""
    from benchmark.scorer import read_submission
    import rankers.realistic as RL
    from rankers.common import answers
    ids = np.array(sorted(answers(1).index))
    dev = ids[RL.dev_mask(ids)]
    sample = sorted(np.random.default_rng(seed).choice(dev, n, replace=False).tolist())
    t0 = time.time()
    got = served_lists(method, sample, conditions, processes=processes, log=log)
    doc = {"method": method, "sample": sample, "seed": seed, "conditions": {}, "git_commit": git_commit()}
    ok = True
    for c in conditions:
        ref_path = ROOT / "build" / "benchmark" / "submissions" / f"{method}@poolAB_t1_{c}.csv"
        sub = read_submission(ref_path)
        ref = {str(m): str(g).split(";") for m, g in zip(sub["molecule_id"], sub["smiles"])}
        same = [m for m in sample if list(ref[m]) == list(got[c][m])]
        doc["conditions"][c] = {"reference": rel(ref_path), "reference_mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ref_path.stat().st_mtime)),
                                "molecules": len(sample), "identical_lists": len(same), "differing": [m for m in sample if m not in same]}
        ok &= len(same) == len(sample)
    doc["pass"] = bool(ok)
    doc["seconds"] = round(time.time() - t0, 1)
    return doc


# --------------------------------------------------------------------------------------------------------------- main

UNKEYED_METHODS = ("merge_rerank_combined3", "merge_rerank_combined3_regroup", "merge_rerank_combined3_top300", "merge_rerank_combined3_regroup_top300")


def unkeyed(methods=UNKEYED_METHODS, key_cache=SCOPE_BUILD / "benchmark_key_cache.parquet") -> dict:
    """Read only (the review of 3 November 2026): the candidates without a metric key (no key in either metric-key file
    of order_key; the SMILES RDKit parses but cannot key in our key-cache parts, the measurement's whole lists among
    them), and the guesses without one in the end-to-end submissions of `methods` (build/benchmark/submissions/) over
    the dev molecules of tier 1 (build/rankers/regroup/dev_all.txt and dev_glacier_clean.txt, the final slice already
    left out), keyed by the end-to-end run's key cache."""
    import pyarrow.parquet as pq
    from rankers.common import CONDITIONS
    doc = {"metric_key_files": {}, "key_cache_parts": {}, "served": {}}
    for f in (ROOT / "build" / "rankers" / "hygiene" / "candidate_metric_keys.parquet", METRIC_KEYS):
        d = pd.read_parquet(f, columns=["candidate_key", "metric_key"])
        doc["metric_key_files"][rel(f)] = {"candidate_keys": len(d), "without_metric_key": int(d["metric_key"].isna().sum())}
    rows = []
    for f in sorted(KEY_PARTS.glob("part-*.parquet")):
        t = pq.read_table(f, columns=["smiles", "key", "composition"]).to_pandas()
        x = t[t["key"].isna() & t["composition"].notna()]
        rows += [{"part": f.name, "smiles": s_, "composition": c} for s_, c in zip(x["smiles"], x["composition"])]
    doc["key_cache_parts"] = {"dir": rel(KEY_PARTS), "parsed_without_metric_key": rows}
    kc = pd.read_parquet(key_cache, columns=["smiles", "key"])
    keyed = set(kc.loc[kc["key"].notna(), "smiles"])
    known = set(kc["smiles"])
    t1 = set(pd.read_parquet(ROOT / "build" / "benchmark" / "tier1_answers.parquet", columns=["molecule_id"])["molecule_id"].astype(str))
    sets = {}
    for name in ("dev_all", "dev_glacier_clean"):
        txt = (BUILD / "regroup" / f"{name}.txt").read_text().split("\n")
        sets[name] = {x.strip() for x in txt if x.strip() and not x.startswith("#")} & t1
    doc["dev_molecules"] = {k: len(v) for k, v in sets.items()}
    doc["key_cache"] = rel(key_cache)
    for m in methods:
        for c in (*CONDITIONS, "class3"):
            f = ROOT / "build" / "benchmark" / "submissions" / f"{m}@poolAB_t1_{c}.csv"
            if not f.exists():
                doc["served"][f"{m} {c}"] = "no end-to-end submission"
                continue
            sub = pd.read_csv(f, dtype={"molecule_id": str})
            sub = sub[sub["molecule_id"].isin(sets["dev_all"])]
            g = [(mid, x.strip()) for mid, v in zip(sub["molecule_id"], sub["smiles"]) for x in str(v).split(";") if x.strip()]
            doc["served"][f"{m} {c}"] = {"molecules": int(sub["molecule_id"].nunique()), "guesses": len(g),
                                         "without_metric_key": sum(1 for _, x in g if x in known and x not in keyed),
                                         "without_metric_key_glacier_clean": sum(1 for mid, x in g if mid in sets["dev_glacier_clean"] and x in known and x not in keyed),
                                         "not_in_the_key_cache": sum(1 for _, x in g if x not in known)}
    return doc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("seed")
    p.add_argument("--tag", default=None, help="seed build/rankers/<TAG>/fragments/ from the scope's fragment parts instead")
    p = sub.add_parser("metric-keys")
    p.add_argument("--top", type=int, nargs="+", required=True)
    p.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    p.add_argument("--tag", default=None, help="the tables built with another ranker checkpoint: build/rankers/<TAG>/candidate_metric_keys.parquet")
    p = sub.add_parser("presimulate")
    p.add_argument("--top", type=int, required=True)
    p.add_argument("--glacier-top", type=int, required=True)
    p.add_argument("--tables", nargs="+", default=["t1_retier", "t2_retier_resample", "t2", "t1"])
    p.add_argument("--molecules", default=None, help="restrict the tier-2 tables to these molecules")
    p.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--tag", default=None, help="the tables built with another ranker checkpoint (default cache: GLACIER's default, build/rankers/glacier/sim_cache/)")
    p.add_argument("--sim-cache", default=None, help="the simulation cache appended to (default build/rankers/scope/sim_cache/; with --tag GLACIER's default)")
    p = sub.add_parser("prefix-check")
    p.add_argument("--top", type=int, required=True)
    p.add_argument("--tables", nargs="+", default=["t1", "t1_retier", "t2"])
    p = sub.add_parser("compare-tables")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--name", required=True)
    sub.add_parser("kernel-projection")
    p = sub.add_parser("register")
    p.add_argument("--label", required=True)
    p.add_argument("--top", type=int, required=True)
    p.add_argument("--glacier-top", type=int, required=True)
    p.add_argument("--base", default="merge_rerank_combined3")
    p = sub.add_parser("compare")
    p.add_argument("--pair", nargs=4, action="append", required=True, metavar=("A", "TOP_A", "B", "TOP_B"),
                   help="model labels and their scopes (100 for S4's first 100; N:TAG for the tables built with another ranker checkpoint)")
    p.add_argument("--oof", action="append", default=[], metavar="LABEL=PATH",
                   help="LABEL's tier-2 out-of-fold rr (rankers/stack.py's oof_<label>.parquet): pairs whose both models have one read tier 2 too")
    p.add_argument("--keep-ids", default=str(BUILD / "regroup" / "dev_glacier_clean.txt"))
    p.add_argument("--name", default="compare")
    p.add_argument("--model", action="append", default=[], metavar="LABEL=PATH",
                   help="read LABEL's model from PATH (e.g. an export of main's written by git show) instead of predict/rerank_model_<LABEL>.json")
    p.add_argument("--no-rule", action="store_true", help="the readings only, without the scope's rule (a pair it does not govern)")
    p.add_argument("--out-dir", default=None, help="where <name>.json and .md go (default results/rankers/scope/)")
    p = sub.add_parser("measure")
    p.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    sub.add_parser("unkeyed")
    p = sub.add_parser("check-unchanged")
    p.add_argument("--method", default="merge_rerank_combined3")
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    p.add_argument("--tag", default=None, help="the caches written (fragments, metric keys) go under build/rankers/<TAG>/ (rankers.scope.use_tag)")
    p.add_argument("--out", default=None, help="the record (default results/rankers/scope/unchanged_<label>.json)")
    a = ap.parse_args()
    if a.what == "presimulate":
        cache = Path(a.sim_cache) if a.sim_cache else None
        if a.tag is not None and cache is None:
            from predict.scorers.glacier._scorer import SIM_CACHE as GLACIER_DEFAULT_CACHE
            cache = GLACIER_DEFAULT_CACHE
        doc = presimulate(a.top, a.glacier_top, a.tables, a.molecules, a.processes, a.threads, tag=a.tag, cache=cache)
        rec = (SCOPE_RESULTS if a.tag is None else RESULTS / a.tag) / "caches.json"
        old = json.loads(rec.read_text()) if rec.exists() else {}
        old.setdefault("presimulate", []).append(doc | {"git_commit": git_commit()})
        dump(old, rec)
        print(json.dumps(doc, indent=1))
        return
    if a.what == "prefix-check":
        doc = prefix_check(a.top, a.tables)
        rec = SCOPE_RESULTS / "prefix_check.json"
        old = json.loads(rec.read_text()) if rec.exists() else {}
        old.update(doc)
        old["git_commit"] = git_commit()
        dump(old, rec)
        print(json.dumps(doc, indent=1))
        return
    if a.what == "compare-tables":
        doc = compare_tables(a.a, a.b) | {"git_commit": git_commit()}
        dump(doc, SCOPE_RESULTS / f"{a.name}.json")
        print(json.dumps(doc, indent=1))
        return
    if a.what == "kernel-projection":
        doc = kernel_projection() | {"git_commit": git_commit()}
        dump(doc, SCOPE_RESULTS / "kernel_projection.json")
        print(json.dumps(doc, indent=1))
        return
    if a.what == "register":
        print(json.dumps(register(a.label, a.top, a.glacier_top, a.base), indent=1))
        return
    if a.what == "compare":
        pairs = []
        for x, tx, y, ty in a.pair:
            (top_x, tag_x), (top_y, tag_y) = parse_scope(tx), parse_scope(ty)
            pairs.append((x, top_x, y, top_y) if tag_x is None and tag_y is None else (x, top_x, y, top_y, tag_x, tag_y))
        for spec in a.oof:
            label, _, path = spec.partition("=")
            if not label or not path:
                raise SystemExit(f"--oof {spec!r}: give LABEL=PATH")
            OOF_FILES[label] = Path(path).resolve()
        for spec in a.model:
            label, _, path = spec.partition("=")
            if not label or not path:
                raise SystemExit(f"--model {spec!r}: give LABEL=PATH")
            MODEL_FILES[label] = Path(path).resolve()
        doc = compare(pairs, a.keep_ids, rules=not a.no_rule)
        doc["command"] = " ".join(["rankers/scope.py", *sys.argv[1:]])
        out_dir = Path(a.out_dir) if a.out_dir else SCOPE_RESULTS
        dump(doc, out_dir / f"{a.name}.json")
        (out_dir / f"{a.name}.md").write_text(compare_markdown(doc) + "\n")
        print(compare_markdown(doc))
        return
    if a.what == "measure":
        doc = measure(a.processes)
        dump(doc, SCOPE_RESULTS / "measure.json")
        print(json.dumps(doc["projection"], indent=1))
        return
    if a.what == "unkeyed":
        doc = unkeyed() | {"git_commit": git_commit()}
        dump(doc, SCOPE_RESULTS / "unkeyed.json")
        print(json.dumps(doc, indent=1))
        return
    if a.what == "check-unchanged":
        use_tag(a.tag)
        doc = check_unchanged(a.method, a.n, processes=a.processes)
        dump(doc, Path(a.out) if a.out else SCOPE_RESULTS / f"unchanged_{a.method.removeprefix('merge_rerank_')}.json")
        print(json.dumps({k: v for k, v in doc.items() if k != "sample"}, indent=1))
        sys.exit(0 if doc["pass"] else 1)
    if a.what == "seed":
        doc = seed() if a.tag is None else seed_tag(a.tag)
        rec = (SCOPE_RESULTS if a.tag is None else RESULTS / a.tag) / "caches.json"
        old = json.loads(rec.read_text()) if rec.exists() else {}
        old.setdefault("seed", []).append(doc)
        dump(old, rec)
        print(json.dumps(doc, indent=1))
    elif a.what == "metric-keys":
        use_tag(a.tag)
        doc = metric_keys(a.top, a.processes, a.tag) | {"git_commit": git_commit(), "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
        rec = (SCOPE_RESULTS if a.tag is None else RESULTS / a.tag) / "caches.json"
        old = json.loads(rec.read_text()) if rec.exists() else {}
        old["metric_keys"] = doc
        dump(old, rec)
        print(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()
