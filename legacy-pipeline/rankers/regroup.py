"""Regrouped training rows for the tree re-ranker (results/rankers/regroup/README.md): tier-2 lists in which every
molecule's accepted answers are tier B, made through the method's own retier path, appended to the training rows of
rankers/stack.py so that the re-ranker learns that tier-B answers exist.

  .venv/bin/python -I rankers/regroup.py keep-ids --slice <final_slice_t1.txt>     # build/rankers/regroup/{final_slice_t1,dev_all,dev_glacier_clean}.txt
  .venv/bin/python -I rankers/regroup.py compare --models combined3_regroup combined3_plain_dev --keep-ids build/rankers/regroup/dev_glacier_clean.txt
  .venv/bin/python -I rankers/regroup.py check-t1 --processes 4   # the retier-all path against rerank_t1_retier.parquet

The pieces:
- The retier-all map (retier_all_map): every tier-2 molecule's accepted answer rows of build/merge/windows_t2_AB.parquet
  (is_answer | is_answer_key: the rows benchmark/merge_features_ab.py flags retier_b for a would-be-B molecule) that
  are tier-A pool rows. predict.merge.MergeRanker's `retier` reads them as tier B: they leave the tier-A window, join
  the tier-B window when they lie within its 5 ppm, their score times the tier prior 0.6, and leave the list otherwise
  (a fill window at 10 ppm takes them back as tier B within its 10 ppm). The windows file is not modified. Accepted
  rows that are tier-B pool rows already are tier B and stay as they are.
- The resample override (ResampleRanker, AliasCounts): before S4 orders a molecule's window, its retiered keys take
  the pmid_count, patent_count and n_taxa of one tier-B candidate of that molecule's 5 ppm window (the tier-B rows
  MergeRanker reads there, accepted structures excluded), drawn at random by donor(): seed 0, one draw per molecule
  from a generator seeded by (0, the molecule id's sha256), so that a molecule's draw does not depend on which other
  molecules are built. pop, S4's order score and rank and the re-ranker's features then see an undocumented answer, as
  a PubChem-only test answer would be. The override is per molecule: the same key keeps its own counts in another
  molecule's window. A window without a tier-B candidate keeps its counts (counted in the record). `keep` is the
  same lists with the counts as they are (plain MergeRanker).
- The caches: the shared build/ is read and never written. ReadOnlyFingerprints reads the tier-B fingerprint cache
  and computes (and counts) what it lacks without writing it back; the fragment masses, the scorer's metric keys and
  the candidates' SMILES that the shared caches lack go to build/rankers/regroup/.
- The training rows (Augmented, cross_validate): the regrouped lists appended to the plain tier-2 rows as extra class-2
  queries, never replacing them. A regrouped list shares its molecule's group (GroupKFold and the inner
  GroupShuffleSplit split by molecule, so both copies of a molecule fall on one side) and has its own query id
  (5 conditions x molecules + the molecule's code). Its query weight is CLASS2 * W / (1 - W), so that the regrouped
  lists carry the share W of the class-2 weight (W = 0.2: 0.5 against the plain class-2 weight 2.0 and 0.25 per class-1
  condition). The folds are the plain rows' (GroupKFold over the plain rows, as benchmark.merge_rerank.cross_validate
  draws them) with each regrouped list in its molecule's fold, so a run with and one without the regrouped rows are
  scored by the same folds; with `share` None the regrouped lists are scored out of fold but not trained on (the
  control's reading), and the plain rows' scores are exactly those of benchmark.merge_rerank.cross_validate.
- `keep-ids`: the held-out final slice of tier 1 (488 molecules, md5 SLICE_MD5) copied to build/rankers/regroup/ and
  the development lists: dev_all.txt (tier 1 without the slice, all of tier 2) and dev_glacier_clean.txt
  (build/rankers/glacier/clean_ids.txt without the slice).
- `check-t1`: the path's equivalence check: tier 1's would-be-B molecules built through the retier-all path (`keep`)
  into build/rankers/regroup/check_t1/, compared row by row with build/merge/rerank_t1_retier.parquet (built from the
  windows file's retier_b rows); results/rankers/regroup/check_t1_retier.json.
- `compare`: two exported models (predict/rerank_model_<label>.json; their scorers from the export's meta) scored on
  the same tier-1 tables and molecules, as rankers/compare.py does: the paired differences per condition and mix, on
  the would-be-A and -B groups, class 1 over the molecules with a reference spectrum, the regrouped would-be-B table,
  the tier-2 out-of-fold readings stack.py saved (build/rankers/regroup/oof_<label>.parquet), and the expected board
  delta p1 d(class1, refs != 0) + p2A d(class2, would-be A) + p2B d(regrouped) at p1 = 0.19, p2A = 0.28 and
  p2B in {0, 0.1, 0.2, 0.3}, its interval a joint bootstrap over the tier-1 molecules (1,000 resamples, seed 0).

Branch rankers-regroup2 (results/rankers/regroup2/README.md) added:
- Tier 1's regrouped table with the counts resampled (t1_retier_map, read_only_query_embeddings, write_metric_keys,
  metric_keys; built by benchmark/rerank_features.py --retier-t1 resample), its caches under build/rankers/regroup2/,
  and its check against the kept table (`compare-t1-tables [--scores]`: compare_t1_tables, compare_t1_scores).
- `compare` reads both regrouped tables (counts kept, counts resampled) and adds the board whose regrouped term is the
  mean of the two (`board_mean`; `board` keeps the kept table's term); `--rule2` evaluates Part A's rule (rule2),
  `--out-dir` names the record's directory; the out-of-fold records are looked up in build/rankers/regroup2/ first.
- `register --model <label> --as <name> --kaggle-from <variant>` (register_as): an exported model registered under
  another name, the old export of that name kept as _v1.
- `guard-choose` and `guard-read` (Part G's class-1 guard: variant B with the leader-safe threshold t, chosen on tier 2
  out of fold, read once on the dev set; guard_choose, guard_read).
- `check-keep-ids` (check_keep_ids) and `md5` (the shared files' md5 per stage, results/rankers/regroup2/md5.json).
"""
from __future__ import annotations

import os
import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from predict.merge import MergeRanker, PoolCounts  # noqa: E402
from rankers.common import BUILD, CONDITIONS, MERGE_BUILD, POOL, RESULTS, ROOT, dump, git_commit, log, read_ids, table_name, write_atomic  # noqa: E402

REGROUP_BUILD = BUILD / "regroup"
REGROUP_RESULTS = RESULTS / "regroup"
REGROUP2_BUILD = BUILD / "regroup2"  # branch rankers-regroup2: tier 1's resample table's caches, the 800-round runs' out-of-fold records
REGROUP2_RESULTS = RESULTS / "regroup2"
REGROUP2_METRIC_KEYS = REGROUP2_BUILD / "candidate_metric_keys.parquet"  # the resample table's keys the shared file lacks
SEED = 0
SLICE_MD5 = "17a8b76f9649527754297aaee448260f"
SLICE = REGROUP_BUILD / "final_slice_t1.txt"
DEV_ALL = REGROUP_BUILD / "dev_all.txt"
DEV_GLACIER_CLEAN = REGROUP_BUILD / "dev_glacier_clean.txt"
GLACIER_CLEAN = BUILD / "glacier" / "clean_ids.txt"
BOARD = {"p1": 0.19, "p2A": 0.28, "p2B": (0.0, 0.1, 0.2, 0.3)}
MIX = "mostly new (20/40/40)"
PARAMS = ROOT / "predict" / "merge_params.json"


# ------------------------------------------------------------------------------------------------------- the retier map

def accepted_rows(windows_path) -> pd.DataFrame:
    """The accepted answer rows of a windows file (benchmark/merge_features_ab.py's windows_t{tier}_AB.parquet):
    molecule_id, candidate_key, pool_tier, in_5ppm of the rows with is_answer or is_answer_key."""
    import pyarrow.parquet as pq
    w = pq.read_table(windows_path, columns=["molecule_id", "candidate_key", "pool_tier", "is_answer", "is_answer_key", "in_5ppm"]).to_pandas()
    w = w[w["is_answer"] | w["is_answer_key"]]
    out = pd.DataFrame({"molecule_id": w["molecule_id"].astype(str).to_numpy(), "candidate_key": w["candidate_key"].astype(str).to_numpy(),
                        "pool_tier": w["pool_tier"].astype(str).to_numpy(), "in_5ppm": w["in_5ppm"].to_numpy(bool)})
    return out.drop_duplicates(["molecule_id", "candidate_key"]).reset_index(drop=True)


def retier_all_map(rows: pd.DataFrame, molecules=None) -> tuple[dict[str, set], dict[str, set]]:
    """({molecule_id: its accepted tier-A keys}, {molecule_id: every accepted key}) from accepted_rows; the first is
    MergeRanker's `retier` (molecules with no accepted tier-A row are left out), the second excludes donors."""
    keep = None if molecules is None else set(molecules)
    moved, accepted = {}, {}
    for mid, g in rows.groupby("molecule_id", sort=True):
        if keep is not None and mid not in keep:
            continue
        accepted[mid] = set(g["candidate_key"])
        a = set(g.loc[g["pool_tier"] == "A", "candidate_key"])
        if a:
            moved[mid] = a
    return moved, accepted


# --------------------------------------------------------------------------------------------- the resample override

def donor(molecule_id: str, candidates, seed: int = SEED) -> str | None:
    """One of `candidates` drawn at random for `molecule_id` (None when there is none): the sorted unique candidates,
    one integer from default_rng([seed, the first 8 bytes of sha256(molecule_id)])."""
    c = sorted(set(candidates))
    if not c:
        return None
    h = int.from_bytes(hashlib.sha256(molecule_id.encode()).digest()[:8], "little")
    return c[int(np.random.default_rng([seed, h]).integers(len(c)))]


class AliasCounts(PoolCounts):
    """A PoolCounts in which each key of `alias` reads the counts of the key it maps to (its pmid_count, patent_count and
    n_taxa, hence pop and the three parts); every other key reads its own. Shares the base's arrays."""

    def __init__(self, base: PoolCounts, alias: dict):
        self.__dict__.update(base.__dict__)
        self.alias = dict(alias)

    def rows(self, keys) -> np.ndarray:
        a = self.alias
        return super().rows([a.get(k, k) for k in keys])


class ResampleRanker(MergeRanker):
    """MergeRanker with the resample override (the module docstring): `retier` maps a molecule to its accepted tier-A
    keys, `accepted` (default `retier`) to every accepted key, which no donor may be. The donors are drawn from the
    main window's tier-B candidates (the first windows() call, at window_ppm); each molecule's window is then ordered
    with counts_of(molecule) in place of the pool counts, from one batched tier-B read per windows() call."""

    def __init__(self, *args, accepted: dict | None = None, seed: int = SEED, **kw):
        super().__init__(*args, **kw)
        if self.prior_weight is None or "B" not in self.tiers:
            raise ValueError("the resample override needs merge_prior's side: tiers AB and the documentation prior")
        self.accepted = accepted if accepted is not None else self.retier
        self.seed = seed
        self.donor: dict[str, str | None] = {}
        self.base_counts = self.pool_counts
        self._b = None

    def counts_of(self, molecule_id: str) -> PoolCounts:
        """The counts molecule_id's window and features read: its retiered keys aliased to its donor, if it has one."""
        d, moved = self.donor.get(molecule_id), self.retier.get(molecule_id)
        if d is None or not moved:
            return self.base_counts
        return AliasCounts(self.base_counts, {k: d for k in moved})

    def windows(self, molecules, ppm: float, pool_order: bool = False, ppm_a: float | None = None, formula: bool = False, main: bool = False) -> dict:
        if pool_order:
            raise ValueError("the resample override is not for merge_random")
        part_b, wp = MergeRanker.tier_b(self, molecules, ppm)
        if ppm == float(self.params["window_ppm"]):
            for m in molecules:
                mid = m.molecule_id
                if self.retier.get(mid) and mid not in self.donor:
                    kb = part_b.get(mid, (np.zeros(0, object),))[0]
                    acc = self.accepted.get(mid, set())
                    self.donor[mid] = donor(mid, [k for k in kb if k not in acc], self.seed)
        out = {}
        self._b = (part_b, wp)
        try:
            for m in molecules:
                self.pool_counts = self.counts_of(m.molecule_id)
                out.update(super().windows([m], ppm, pool_order, ppm_a, formula=formula, main=main))  # the main window: the formula order (step 6c) and tier C (step 4b)
        finally:
            self.pool_counts, self._b = self.base_counts, None
        return out

    def tier_b(self, molecules, ppm: float):
        if self._b is None:
            return super().tier_b(molecules, ppm)
        part_b, wp = self._b
        return {m.molecule_id: part_b[m.molecule_id] for m in molecules if m.molecule_id in part_b}, wp


# --------------------------------------------------------------------------------------------------------- the caches

class ReadOnlyFingerprints:
    """A RankerScorer whose fingerprints() reads the shared tier-B fingerprint cache and never writes it: the keys the
    cache lacks are computed (and counted in `computed`), not stored. Every other attribute is the scorer's."""

    def __init__(self, scorer):
        self._scorer = scorer
        self.computed = 0

    def __getattr__(self, name):
        return getattr(self._scorer, name)

    def fingerprints(self, keys: list[str], smiles_for, cache=None, processes: int = 1, log=print):
        from ranker.structures import FingerprintSet
        have = FingerprintSet.read(cache) if cache is not None and Path(cache).exists() else None
        index = have.index if have is not None else {}
        failures = set(have.failures) if have is not None else set()
        todo = [i for i, k in enumerate(keys) if k not in index and k not in failures]
        if not todo:
            return have if have is not None else FingerprintSet.empty()
        log(f"fingerprinting {len(todo):,} structures the cache lacks (not written back; {processes} processes)")
        new = FingerprintSet.compute([keys[i] for i in todo], list(smiles_for(todo)), processes)
        self.computed += len(todo)
        return have.merge(new) if have is not None else new


def fragment_cache(log=print, own: Path | None = None, read_also=()):
    """predict.fragments.FragmentCache over the shared build/merge/fragments/ (read), the directories `read_also` (read)
    and `own` (default build/rankers/regroup/fragments/: read, and where the keys all lack are written)."""
    from predict.fragments import FragmentCache
    cache = FragmentCache(MERGE_BUILD / "fragments", log=log)
    for d in read_also:
        cache.masses.update(FragmentCache(d, log=log).masses)
    own = FragmentCache(REGROUP_BUILD / "fragments" if own is None else own, log=log)
    cache.masses.update(own.masses)
    cache.dir = own.dir
    return cache


def keys_and_compositions(smiles_list, processes: int = 4, own: Path | None = None) -> dict:
    """benchmark.scorer.keys_and_compositions with the shared key cache read only: {smiles: (key, composition)}, the
    strings neither the shared cache nor `own` (build/rankers/regroup/key_cache.parquet) holds computed and added to
    `own`."""
    from multiprocessing import get_context
    from benchmark.scorer import KEY_CACHE, key_and_composition
    own = Path(own) if own is not None else REGROUP_BUILD / "key_cache.parquet"
    uniq = sorted({s for s in smiles_list if isinstance(s, str) and s})
    cache: dict = {}
    for p in (KEY_CACHE, own):
        if p.exists():
            c = pd.read_parquet(p)
            cache.update(zip(c["smiles"], zip(c["key"], c["composition"])))
    todo = [s for s in uniq if s not in cache]
    if todo:
        if len(todo) < 2000 or processes <= 1:
            new = [key_and_composition(s) for s in todo]
        else:
            with get_context("spawn").Pool(processes) as pool:
                new = pool.map(key_and_composition, todo, chunksize=200)
        cache.update(zip(todo, new))
        prev = pd.read_parquet(own) if own.exists() else pd.DataFrame({"smiles": [], "key": [], "composition": []})
        add = pd.DataFrame({"smiles": todo, "key": [v[0] for v in new], "composition": [v[1] for v in new]})
        write_atomic(pd.concat([prev, add], ignore_index=True), own)
    return {s: cache[s] for s in uniq}


def key_smiles(tier: int, variant: str) -> dict[str, str]:
    """rankers.common.key_smiles extended by the keys of a regrouped table that the shared cache lacks, read from the pool
    and cached in build/rankers/regroup/key_smiles_<table>.parquet."""
    from rankers.common import candidate_table, key_smiles as shared
    import pyarrow.parquet as pq
    out = dict(shared())
    keys = set(candidate_table(tier, True, ["candidate_key"], variant)["candidate_key"].astype(str))
    missing = keys - set(out)
    if not missing:
        return out
    path = (REGROUP2_BUILD if tier == 1 else REGROUP_BUILD) / f"key_smiles_{table_name(tier, True, variant)}.parquet"  # tier 1's: rankers-regroup2
    from labtools.paths import active, cache_path, output_path
    if active():
        path = cache_path(path.relative_to(output_path(".")), [POOL, MERGE_BUILD / f"rerank_{table_name(tier, True, variant)}.parquet"], "regroup-smiles-v1")
    have = dict(pd.read_parquet(path).itertuples(index=False, name=None)) if path.exists() else {}
    still = missing - set(have)
    if still:
        t = pq.read_table(POOL, columns=["molecule_key", "smiles"], filters=[("molecule_key", "in", sorted(still))]).to_pandas().drop_duplicates("molecule_key")
        lost = still - set(t["molecule_key"])
        if lost:
            raise ValueError(f"{len(lost)} candidate keys missing from the pool, e.g. {sorted(lost)[:3]}")
        have.update(zip(t["molecule_key"], t["smiles"]))
        write_atomic(pd.DataFrame({"molecule_key": list(have), "smiles": list(have.values())}), path)
    out.update({k: have[k] for k in missing})
    return out


_LAYERED_METRIC_KEYS: dict = {}


def metric_keys(keys) -> np.ndarray | None:
    """benchmark.merge_rerank.candidate_metric_keys over the shared file (benchmark.merge_rerank.METRIC_KEYS) with
    REGROUP2_METRIC_KEYS layered under it (tier 1's resample table's keys the shared file lacks, write_metric_keys): the
    metric key of each candidate key, or None, with a line on stderr, when a key is in neither (order_key then reads the
    table without the one-guess-per-metric-key rule)."""
    import benchmark.merge_rerank as MR
    if not _LAYERED_METRIC_KEYS:
        for p in (MR.METRIC_KEYS, REGROUP2_METRIC_KEYS):
            if p.exists():
                d = pd.read_parquet(p, columns=["candidate_key", "metric_key"])
                for k, v in zip(d["candidate_key"], d["metric_key"]):
                    _LAYERED_METRIC_KEYS.setdefault(k, v)
    missing = sum(1 for k in keys if k not in _LAYERED_METRIC_KEYS)
    if missing or not _LAYERED_METRIC_KEYS:
        print(f"rankers.regroup: {missing} candidate keys have no metric key in {MR.METRIC_KEYS} or {REGROUP2_METRIC_KEYS}; "
              "the table is read without the dedup", file=sys.stderr)
        return None
    return np.array([_LAYERED_METRIC_KEYS[k] for k in keys], dtype=object)


# ------------------------------------------------------------------------------ tier 1's resample table (rankers-regroup2)

def t1_retier_map(windows_path, molecules) -> tuple[dict[str, set], dict[str, set], dict]:
    """Tier 1's re-tier map as build/merge/rerank_t1_retier.parquet was built (benchmark/rerank_features.py: the
    retier_b rows of windows_t1_AB.parquet, the would-be-B molecules' accepted answer rows) for the molecules in
    `molecules`: ({molecule_id: its retier_b tier-A keys}, {molecule_id: every retier_b key}, a record). MergeRanker's
    `retier` ignores tier-B keys (they are tier B already), so the first map moves exactly what the shipped table's map
    moves; the resample override reads it, so only the retiered keys take the donor's counts, as in tier 2's tables, and
    no accepted key, tier B included, is a donor."""
    import pyarrow.parquet as pq
    w = pq.read_table(windows_path, columns=["molecule_id", "candidate_key", "pool_tier", "retier_b"]).to_pandas()
    w = w[w["retier_b"]]
    w = pd.DataFrame({"molecule_id": w["molecule_id"].astype(str).to_numpy(), "candidate_key": w["candidate_key"].astype(str).to_numpy(),
                      "pool_tier": w["pool_tier"].astype(str).to_numpy()})
    keep = set(map(str, molecules))
    w = w[w["molecule_id"].isin(keep)]
    moved, accepted = {}, {}
    for mid, g in w.groupby("molecule_id", sort=True):
        accepted[mid] = set(g["candidate_key"])
        a = set(g.loc[g["pool_tier"] == "A", "candidate_key"])
        if a:
            moved[mid] = a
    rec = {"retier_b_rows": int(len(w)), "retier_b_rows_by_pool_tier": {k: int(v) for k, v in w["pool_tier"].value_counts().items()},
           "molecules_with_retier_b_rows": len(accepted), "molecules_with_a_tier_A_row": len(moved),
           "molecules_without_a_tier_A_row": sorted(set(accepted) - set(moved))}
    return moved, accepted, rec


def read_only_query_embeddings(scorer, tier: int, ranker_queries: dict, log=print) -> tuple[dict, dict]:
    """benchmark.baselines.merge_query_embeddings without its write: the shared build/merge/query_embeddings_t{tier}.npy
    when its length matches and a fresh embedding of its first 64 spectra agrees within 1e-4; otherwise an error (the
    shared file is never re-embedded from here)."""
    from benchmark import BUILD as BENCH_BUILD
    ids = list(pd.read_parquet(BENCH_BUILD / f"tier{tier}_answers.parquet", columns=["molecule_id"])["molecule_id"].astype(str))
    flat = [s for m in ids for s in ranker_queries[m]]
    cache = MERGE_BUILD / f"query_embeddings_t{tier}.npy"
    if not cache.exists():
        raise SystemExit(f"{cache} is missing; not embedded from rankers.regroup")
    emb = np.load(cache)
    if len(emb) != len(flat):
        raise SystemExit(f"{cache} holds {len(emb)} embeddings for {len(flat)} spectra; not re-embedded from rankers.regroup")
    diff = float(np.abs(scorer.embed(flat[:64]) - emb[:64]).max())
    if diff > 1e-4:
        raise SystemExit(f"{cache}: a fresh sample differs by {diff:.2e}; not re-embedded from rankers.regroup")
    log(f"tier {tier}: query embeddings from {cache} (read only; a fresh sample agrees to {diff:.1e})")
    starts = np.r_[0, np.cumsum([len(ranker_queries[m]) for m in ids])].astype(int)
    info = {"cache": str(cache.relative_to(ROOT)), "spectra": len(flat), "sample_max_abs_difference": diff, "reused": True, "read_only": True}
    return {m: emb[starts[i]:starts[i + 1]] for i, m in enumerate(ids)}, info


def write_metric_keys(table_path, smiles_of, processes: int = 4) -> dict:
    """The metric keys (the scorer's key of the pool SMILES, as benchmark/hygiene.py metric-keys computes them) of the
    keys of `table_path` that the shared benchmark.merge_rerank.METRIC_KEYS lacks, added to REGROUP2_METRIC_KEYS (the
    shared key cache read only; what it lacks goes to build/rankers/regroup2/key_cache.parquet)."""
    import benchmark.merge_rerank as MR
    keys = sorted(set(pd.read_parquet(table_path, columns=["candidate_key"])["candidate_key"].astype(str)))
    shared = set(pd.read_parquet(MR.METRIC_KEYS, columns=["candidate_key"])["candidate_key"]) if MR.METRIC_KEYS.exists() else set()
    have = pd.read_parquet(REGROUP2_METRIC_KEYS) if REGROUP2_METRIC_KEYS.exists() else pd.DataFrame({"candidate_key": [], "smiles": [], "metric_key": []})
    todo = [k for k in keys if k not in shared and k not in set(have["candidate_key"])]
    if todo:
        smiles = {k: smiles_of(k) for k in todo}
        kc = keys_and_compositions(list(smiles.values()), processes, REGROUP2_BUILD / "key_cache.parquet")
        add = pd.DataFrame({"candidate_key": todo, "smiles": [smiles[k] for k in todo], "metric_key": [kc.get(smiles[k], (None, None))[0] for k in todo]})
        write_atomic(pd.concat([have, add], ignore_index=True), REGROUP2_METRIC_KEYS)
    _LAYERED_METRIC_KEYS.clear()
    return {"table_keys": len(keys), "in_the_shared_file": int(sum(k in shared for k in keys)), "added_now": len(todo),
            "file": _rel(REGROUP2_METRIC_KEYS)}


def t1_coverage(df: pd.DataFrame, ids=None) -> dict:
    """Per table: molecules, and those whose first accepted row is within S4's first 100, 40 and 25, with the median
    first position, over the molecules `ids` (all when None)."""
    d = df if ids is None else df[df["molecule_id"].isin(set(ids))]
    first = d[d["is_answer"]].groupby("molecule_id")["position"].min()
    return {"molecules": int(d["molecule_id"].nunique()), "answer_in_first_100": int((first <= 100).sum()), "answer_in_first_40": int((first <= 40).sum()),
            "answer_in_first_25": int((first <= 25).sum()), "answer_first_position_median": float(first.median()) if len(first) else None}


def _rel(p) -> str:
    p = Path(p)
    return str(p.relative_to(ROOT)) if p.is_absolute() and p.is_relative_to(ROOT) else str(p)


COUNT_FEATURES = ("pop", "pop_pmid", "pop_patent", "n_taxa", "order_score")  # what the resample override changes on a moved key
POSITION_FEATURES = ("s4_rank",)  # with the table's `position`: what a changed order moves on every key
FLOAT_NOISE = 1e-5  # tier-B embeddings on 4 torch threads against the shipped build's: z and order scores move by about 3e-6 (check_t1_retier.json)


def compare_t1_tables(resample_path=None, kept_path=None, retier_map: dict | None = None, name: str = "resample") -> dict:
    """Tier 1's resample table against the kept one (build/merge/rerank_t1_retier.parquet): the same molecules; per
    molecule the same keys, or how many differ (a changed order can move keys across S4's first 100); on the shared
    (molecule, key) rows every feature equal except the count features of the moved keys and the positions; and the
    coverage of both tables (t1_coverage) over the dev set's molecules (the final slice is not read) and over its
    GLACIER-clean part. `retier_map` (t1_retier_map's first) names the moved keys; read from the windows file when None.
    `name` labels the built table in the record ("resample", or "keep_check" for the path's check)."""
    from predict.rerank import FEATURES
    from rankers.realistic import dev_mask, final_slice_info
    resample_path = Path(resample_path) if resample_path else MERGE_BUILD / "rerank_t1_retier_resample.parquet"
    kept_path = Path(kept_path) if kept_path else MERGE_BUILD / "rerank_t1_retier.parquet"
    r, k = pd.read_parquet(resample_path), pd.read_parquet(kept_path)
    for d in (r, k):
        d["molecule_id"] = d["molecule_id"].astype(str)
    if retier_map is None:
        retier_map = t1_retier_map(MERGE_BUILD / "windows_t1_AB.parquet", set(k["molecule_id"]))[0]
    mr, mk = set(r["molecule_id"]), set(k["molecule_id"])
    keys_r = r.groupby("molecule_id")["candidate_key"].agg(frozenset)
    keys_k = k.groupby("molecule_id")["candidate_key"].agg(frozenset)
    common = sorted(mr & mk)
    differ = [m for m in common if keys_r[m] != keys_k[m]]
    sym = [len(keys_r[m] ^ keys_k[m]) // 2 for m in differ]
    j = r.merge(k, on=["molecule_id", "candidate_key"], suffixes=("", "_kept"))
    moved = np.array([key in retier_map.get(m, ()) for m, key in zip(j["molecule_id"], j["candidate_key"])], bool)
    cols = {}
    for c in list(FEATURES) + ["is_answer", "library_visible", "composition", "position"]:
        a, b = j[c], j[f"{c}_kept"]
        big = np.zeros(len(j), bool)
        if pd.api.types.is_numeric_dtype(a) and not pd.api.types.is_bool_dtype(a):
            x, y = a.to_numpy(float), b.to_numpy(float)
            neq = ~((x == y) | (np.isnan(x) & np.isnan(y)))
            d = np.where(neq, np.abs(x - y), 0.0)
            d = np.where(np.isnan(d), np.inf, d)  # NaN on one side only
            big = d > FLOAT_NOISE
            mx = {"max_abs_difference": float(d.max()) if len(d) else 0.0, "max_abs_difference_unmoved": float(d[~moved].max()) if (~moved).any() else 0.0}
        else:
            neq = (a.astype(str) != b.astype(str)).to_numpy()
            big = neq
            mx = {}
        cols[c] = {"rows_differing": int(neq.sum()), "moved_rows_differing": int((neq & moved).sum()), "unmoved_rows_differing": int((neq & ~moved).sum()),
                   "rows_differing_beyond_float_noise": int(big.sum()), "unmoved_rows_differing_beyond_float_noise": int((big & ~moved).sum()), **mx}
    allowed = set(COUNT_FEATURES) | set(POSITION_FEATURES) | {"position"}
    unexpected = {c: v for c, v in cols.items() if c not in allowed and v["rows_differing_beyond_float_noise"]}
    counts_on_unmoved = {c: cols[c]["unmoved_rows_differing_beyond_float_noise"] for c in COUNT_FEATURES if cols[c]["unmoved_rows_differing_beyond_float_noise"]}
    ids_k = np.array(sorted(mk))
    dev = set(ids_k[dev_mask(ids_k)])
    clean = read_ids(GLACIER_CLEAN) or set()
    return {"tables": {name: _rel(resample_path), "kept": _rel(kept_path)},
            "molecules": {name: len(mr), "kept": len(mk), "common": len(common), f"only_{name}": sorted(mr - mk)[:20], "only_kept": sorted(mk - mr)[:20]},
            "rows": {name: len(r), "kept": len(k), "shared_molecule_key_rows": len(j), "shared_moved_rows": int(moved.sum())},
            "keys": {"molecules_with_the_same_first_100_keys": len(common) - len(differ), "molecules_with_other_keys": len(differ),
                     "keys_swapped_per_differing_molecule": {"median": float(np.median(sym)) if sym else 0.0, "max": int(max(sym)) if sym else 0}},
            "shared_rows_by_column": cols, "float_noise": FLOAT_NOISE, "unexpected_columns_differing": unexpected,
            "count_features_differing_on_unmoved_keys": counts_on_unmoved,
            "pass": not unexpected and not counts_on_unmoved and mr == mk,
            "coverage_dev": {"set": "dev set: the kept table's molecules outside the final slice", "molecules": len(dev),
                             name: t1_coverage(r, dev), "kept": t1_coverage(k, dev)},
            "coverage_dev_glacier_clean": {"molecules": len(dev & clean), name: t1_coverage(r, dev & clean), "kept": t1_coverage(k, dev & clean)},
            "final_slice": final_slice_info(), "git_commit": git_commit()}


def compare_t1_scores(scorers=("frag2", "analogue", "glacier"), variant: str = "resample") -> dict:
    """Each scorer's score table of tier 1's resample table against its table of the kept one on the shared
    (molecule, key) rows: per column the rows differing and the largest difference, split by whether the molecule's
    first 100 keys are the same in both tables (a value may depend on the molecule's whole candidate set or on S4's
    positions, never on anything else)."""
    from predict.scorers import load
    from rankers.common import score_path
    out = {}
    tab = {v: pd.read_parquet(MERGE_BUILD / f"rerank_{table_name(1, True, v)}.parquet", columns=["molecule_id", "candidate_key"]) for v in (variant, None)}
    sets = {v: t.assign(molecule_id=t["molecule_id"].astype(str)).groupby("molecule_id")["candidate_key"].agg(frozenset) for v, t in tab.items()}
    same = {m for m in sets[variant].index if m in sets[None].index and sets[variant][m] == sets[None][m]}
    for s in scorers:
        cols = list(load(s).columns)
        a, b = (pd.read_parquet(score_path(s, 1, True, variant=v)) for v in (variant, None))
        for d in (a, b):
            d["molecule_id"] = d["molecule_id"].astype(str)
        j = a.merge(b, on=["condition", "molecule_id", "candidate_key"], suffixes=("", "_kept"))
        in_same = j["molecule_id"].isin(same).to_numpy()
        rec = {"shared_rows": len(j), "rows_in_molecules_with_the_same_keys": int(in_same.sum()), "columns": {}}
        for c in cols:
            x, y = j[c].to_numpy(float), j[f"{c}_kept"].to_numpy(float)
            neq = ~((x == y) | (np.isnan(x) & np.isnan(y)))
            d = np.where(neq, np.abs(np.nan_to_num(x, nan=np.inf) - np.nan_to_num(y, nan=np.inf)), 0.0)
            d = np.where(np.isnan(d), np.inf, d)
            if neq.any():
                rec["columns"][c] = {"rows_differing": int(neq.sum()), "rows_differing_same_keys": int((neq & in_same).sum()),
                                     "max_abs_difference": float(d.max()), "max_abs_difference_same_keys": float(d[in_same].max()) if in_same.any() else 0.0}
        out[s] = rec
    return out


# --------------------------------------------------------------------------------------------------------- the record

def table_record(df: pd.DataFrame, side, mols: dict, retier_map: dict, tier: int, scorer) -> dict:
    """The coverage and checks of a regrouped table (benchmark/rerank_features.py --retier-all): the molecules whose
    answer is in S4's first 100, 40 and 25 (and the same on the plain table's class 2), the answer rows left in tier A,
    the retiered keys inside and outside the 5 ppm window (listed or not), the resample override's counts, the
    fingerprints the shared cache lacked, and the rows shared with the plain table (the ranker's scores and the fragment
    features of an unmoved key must be identical; a moved key's score is its plain score times the tier prior)."""
    from predict.rerank import FEATURES
    ppm = float(side.params["window_ppm"])
    out = {}

    def coverage(d: pd.DataFrame) -> dict:
        first = d[d["is_answer"]].groupby("molecule_id")["position"].min()
        return {"molecules": int(d["molecule_id"].nunique()), "answer_in_first_100": int((first <= 100).sum()), "answer_in_first_40": int((first <= 40).sum()),
                "answer_in_first_25": int((first <= 25).sum()), "answer_first_position_median": float(first.median()) if len(first) else None}

    out["coverage"] = coverage(df)
    plain = pd.read_parquet(MERGE_BUILD / f"rerank_t{tier}.parquet", filters=[("condition", "==", "class2")])
    plain["molecule_id"] = plain["molecule_id"].astype(str)
    plain = plain[plain["molecule_id"].isin(set(df["molecule_id"]))]
    out["coverage_plain_class2_same_molecules"] = coverage(plain)
    ans = df[df["is_answer"]]
    out["answer_rows"] = {"tier_B": int((ans["tier_b"] == 1).sum()), "tier_A": int((ans["tier_b"] == 0).sum()),
                          "molecules_with_a_tier_A_answer_row": int(ans.loc[ans["tier_b"] == 0, "molecule_id"].nunique())}
    listed = set(zip(df["molecule_id"], df["candidate_key"]))
    pool = scorer.pool
    k = {"inside_5ppm": 0, "inside_listed": 0, "outside_5ppm": 0, "outside_left_the_list": 0, "outside_listed_by_the_fill": 0, "without_tier_A_row": 0}
    for mid, keys in retier_map.items():
        m = mols[mid].mass
        lo, hi = m * (1 - ppm * 1e-6), m * (1 + ppm * 1e-6)
        for key in keys:
            i = pool.index.get(key)
            if i is None:
                k["without_tier_A_row"] += 1
                continue
            mass = float(pool.mass[i])
            if lo <= mass < hi:
                k["inside_5ppm"] += 1
                k["inside_listed"] += (mid, key) in listed
            else:
                k["outside_5ppm"] += 1
                k["outside_listed_by_the_fill" if (mid, key) in listed else "outside_left_the_list"] += 1
    out["retiered_keys"] = k
    if hasattr(side, "donor"):
        out["resample"] = resample_record(side, retier_map)
    if isinstance(scorer, ReadOnlyFingerprints):
        out["fingerprints_not_in_the_shared_cache"] = scorer.computed
    j = df.merge(plain, on=["molecule_id", "candidate_key"], suffixes=("", "_plain"))
    mv = np.array([key in retier_map.get(m, ()) for m, key in zip(j["molecule_id"], j["candidate_key"])], bool)
    same = j[~mv]
    cols = ["ranker_score", "ranker_wmean", "ranker_max", "ranker_min", "frag_explained_mean", "frag_explained_max", "frag_peaks_mean", "frag_peaks_max",
            "tier_b", "pop", "n_taxa"]
    diff = {c: float(np.nanmax(np.abs(same[c].to_numpy(float) - same[f"{c}_plain"].to_numpy(float)))) if len(same) else None for c in cols if c in FEATURES}
    moved_rows = j[mv]
    out["shared_rows_with_the_plain_table"] = {"unmoved_rows": int(len(same)), "max_abs_difference_unmoved": diff, "moved_rows": int(len(moved_rows)),
                                               "moved_score_ratio_max_abs_error": float(np.nanmax(np.abs(moved_rows["ranker_score"] - 0.6 * moved_rows["ranker_score_plain"])))
                                               if len(moved_rows) else None}
    return out


def resample_record(side, retier_map: dict) -> dict:
    """The resample override's counts (a ResampleRanker after its windows): molecules with and without a donor, the keys
    overridden, the donors' and the answers' own documentation (pop and n_taxa zero shares, pop mean)."""
    base = side.base_counts
    donors = {m: d for m, d in side.donor.items() if d is not None}
    moved = [key for m in donors for key in retier_map[m]]
    dpop = base.pop(list(donors.values())) if donors else np.zeros(0)
    dparts = base.parts(list(donors.values())) if donors else np.zeros((0, 3))
    apop = base.pop(moved) if moved else np.zeros(0)
    aparts = base.parts(moved) if moved else np.zeros((0, 3))
    return {"molecules": len(side.donor), "with_a_donor": len(donors), "without_a_tier_B_candidate": int(sum(d is None for d in side.donor.values())),
            "keys_overridden": len(moved), "seed": side.seed,
            "donors": {"pop_zero_share": round(float((dpop == 0).mean()), 4) if len(dpop) else None,
                       "n_taxa_zero_share": round(float((dparts[:, 2] == 0).mean()), 4) if len(dparts) else None,
                       "pop_mean": round(float(dpop.mean()), 4) if len(dpop) else None},
            "answers_before": {"pop_zero_share": round(float((apop == 0).mean()), 4) if len(apop) else None,
                               "n_taxa_zero_share": round(float((aparts[:, 2] == 0).mean()), 4) if len(aparts) else None,
                               "pop_mean": round(float(apop.mean()), 4) if len(apop) else None}}


# ------------------------------------------------------------------------------------------------------- the training

def init_tier(t, tier: int, path) -> None:
    """benchmark.merge_rerank.Tier.__init__'s fields of a re-tiered table at `path` (its molecules are the table's)."""
    import benchmark.merge_rerank as MR
    from predict.rerank import FEATURES
    df = pd.read_parquet(path)
    a = pd.read_parquet(MR.BENCH_BUILD / f"tier{tier}_answers.parquet", columns=["molecule_id", "slice"])
    a["molecule_id"] = a["molecule_id"].astype(str)
    t.tier, t.retier = tier, True
    t.ids = np.array(sorted(df["molecule_id"].astype(str).unique()))
    code = pd.Series(np.arange(len(t.ids)), index=t.ids)
    t.mol = code.reindex(df["molecule_id"].astype(str)).to_numpy(np.int64)
    if not set(t.ids) <= set(a["molecule_id"]):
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
    t.metric_key = metric_keys(t.keys)  # the one-guess-per-metric-key rule of order_key (None: not read)


def retier_weight(share: float, class2: float) -> float:
    """The query weight of a regrouped list: the share `share` of the class-2 weight, class2 * share / (1 - share)."""
    if not 0.0 < share < 1.0:
        raise ValueError(f"the regrouped weight share {share}: in (0, 1)")
    return class2 * share / (1.0 - share)


class Augmented:
    """The plain tier-2 rows with the regrouped lists appended (the module docstring): the interface
    benchmark.merge_rerank.fit and stack.py's refit read (n, y, mol, group, matrix, weights), plus the two tables and
    `trained`, the rows a fit may use (the regrouped ones only when `share` is given)."""

    def __init__(self, plain, retier, share: float | None):
        code = {m: i for i, m in enumerate(plain.ids)}
        missing = [m for m in retier.ids if m not in code]
        if missing:
            raise ValueError(f"{len(missing)} regrouped molecules outside the plain rows, e.g. {missing[:3]}")
        if set(retier.cond) - {"class2"}:
            raise ValueError("the regrouped lists are class2 only")
        self.plain, self.retier, self.share = plain, retier, share
        rmol = np.array([code[m] for m in retier.ids], np.int64)[retier.mol]
        self.mol = np.r_[plain.mol, rmol]
        self.group = np.r_[plain.group, len(CONDITIONS) * len(plain.ids) + rmol]
        self.y = np.r_[plain.y, retier.y]
        self.n = plain.n + retier.n
        self.trained = np.r_[np.ones(plain.n, bool), np.full(retier.n, share is not None)]

    def matrix(self, features) -> np.ndarray:
        return np.vstack([self.plain.matrix(features), self.retier.matrix(features)])

    def weights(self, class2: float) -> np.ndarray:
        w = retier_weight(self.share, class2) if self.share is not None else 0.0
        return np.r_[self.plain.weights(class2), np.full(self.retier.n, w)]

    def matrix_oof(self, features) -> np.ndarray:
        """matrix() with each table's out-of-fold frag2 columns where it has them (rankers/stack.py, rankers/folds.py)."""
        return np.vstack([getattr(t, "matrix_oof", t.matrix)(features) for t in (self.plain, self.retier)])

    def split(self, score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return score[:self.plain.n], score[self.plain.n:]


def folds(aug: Augmented, n_splits: int | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """(train rows, test rows) over aug's rows per fold: GroupKFold over the plain rows' molecules, as
    benchmark.merge_rerank.cross_validate draws it, each regrouped list in its molecule's fold; the train rows are the
    `trained` rows of the other folds."""
    import benchmark.merge_rerank as MR
    from sklearn.model_selection import GroupKFold
    p = aug.plain
    out = []
    for _, te in GroupKFold(n_splits=n_splits or MR.FOLDS).split(np.zeros((p.n, 1)), p.y, p.mol):
        test_mol = np.zeros(len(p.ids), bool)
        test_mol[np.unique(p.mol[te])] = True
        te_all = test_mol[aug.mol]
        out.append((np.flatnonzero(~te_all & aug.trained), np.flatnonzero(te_all)))
    return out


def cross_validate(aug: Augmented, features, setting: dict, class2: float, objective: str, test_matrix: np.ndarray | None = None,
                   plain_validation: bool = False) -> tuple[np.ndarray, list]:
    """benchmark.merge_rerank.cross_validate over aug's rows and folds(): the out-of-fold score of every row (the plain
    ones first), the folds' rounds; `test_matrix` as there (each fold's test rows scored on it). `plain_validation`:
    each fit's rounds are chosen on the plain queries of its inner validation molecules only (fit_plain_validation)."""
    import benchmark.merge_rerank as MR
    X, y, w = aug.matrix(features), aug.y.astype(int), aug.weights(class2)
    Xt = X if test_matrix is None else test_matrix
    if Xt.shape != X.shape:
        raise ValueError(f"test_matrix {Xt.shape} against {X.shape}")
    score = np.full(aug.n, np.nan)
    iters = []
    for tr, te in folds(aug):
        if plain_validation:
            m, n_best, _ = fit_plain_validation(X[tr], y[tr], w[tr], aug.mol[tr], aug.group[tr], setting, objective, features, tr < aug.plain.n)
        else:
            m, n_best, _ = MR.fit(X[tr], y[tr], w[tr], aug.mol[tr], aug.group[tr], setting, objective, features)
        score[te] = m.raw(Xt[te])
        iters.append(n_best)
    return score, iters


def fit_rows(aug: Augmented, features, setting: dict, class2: float, objective: str, plain_validation: bool = False):
    """benchmark.merge_rerank.fit on aug's `trained` rows (stack.py's refit); `plain_validation` as in cross_validate."""
    import benchmark.merge_rerank as MR
    tr = aug.trained
    X = aug.matrix(features)[tr]
    if plain_validation:
        return fit_plain_validation(X, aug.y[tr].astype(int), aug.weights(class2)[tr], aug.mol[tr], aug.group[tr], setting, objective, features,
                                    np.flatnonzero(tr) < aug.plain.n)
    return MR.fit(X, aug.y[tr].astype(int), aug.weights(class2)[tr], aug.mol[tr], aug.group[tr], setting, objective, features)


def fit_plain_validation(X: np.ndarray, y: np.ndarray, w: np.ndarray, groups: np.ndarray, qid: np.ndarray, setting: dict, objective: str, features,
                         plain: np.ndarray) -> tuple:
    """benchmark.merge_rerank.fit with the rounds chosen on the plain queries only (the twostage builder's finding,
    results/rankers/regroup2/README.md, Part A's second read): the same grouped split of the molecules (20 %, seed 0),
    the same training rows for the validation curve, but the validation metric is computed over the validation
    molecules' plain rows (`plain` True) only; their regrouped lists are in neither the curve's training rows (their
    molecule is a validation molecule, as in benchmark.merge_rerank.fit) nor its metric. The refit uses every row,
    the regrouped lists included. With `plain` all True it is benchmark.merge_rerank.fit exactly."""
    import xgboost as xgb
    from sklearn.model_selection import GroupShuffleSplit
    import benchmark.merge_rerank as MR
    plain = np.asarray(plain, bool)
    tr, va = next(GroupShuffleSplit(n_splits=1, test_size=MR.INNER_VALIDATION, random_state=0).split(X, y, groups))
    va = va[plain[va]]
    metric, best = MR.METRIC[objective]
    params = {"objective": objective, "eval_metric": metric, **MR.XGB_FIXED, **setting}
    dtr, _ = MR.dmatrix(X[tr], y[tr], w[tr], qid[tr], objective, features)
    dva, _ = MR.dmatrix(X[va], y[va], w[va], qid[va], objective, features)
    hist: dict = {}
    xgb.train(params, dtr, MR.MAX_ITER, evals=[(dva, "val")], evals_result=hist, verbose_eval=False)
    curve = np.asarray(hist["val"][metric])
    n_best = int(np.argmin(curve) if best is min else np.argmax(curve)) + 1
    dall, _ = MR.dmatrix(X, y, w, qid, objective, features)
    booster = xgb.train(params, dall, n_best)
    return MR.Fitted(booster, features), n_best, round(float(curve[n_best - 1]), 6)


def check_metric_keys(variant: str = "resample") -> dict:
    """Tier 1's regrouped table `variant`: its candidate keys that the shared metric-key file lacks, their keys in
    REGROUP2_METRIC_KEYS against predict.merge.metric_key (the served rule's function), and whether the readers'
    loader (init_tier, through metric_keys) finds a metric key for every row, so that the table is read with the
    one-guess-per-metric-key rule like the others."""
    import benchmark.merge_rerank as MR
    from predict.merge import metric_key
    keys = pd.read_parquet(MERGE_BUILD / f"rerank_{table_name(1, True, variant)}.parquet", columns=["candidate_key"])["candidate_key"].astype(str)
    shared = set(pd.read_parquet(MR.METRIC_KEYS, columns=["candidate_key"])["candidate_key"])
    own = pd.read_parquet(REGROUP2_METRIC_KEYS) if REGROUP2_METRIC_KEYS.exists() else pd.DataFrame({"candidate_key": [], "smiles": [], "metric_key": []})
    missing = sorted(set(keys) - shared)
    rows = own[own["candidate_key"].isin(missing)]
    _LAYERED_METRIC_KEYS.clear()
    mk = metric_keys(keys.to_numpy(object))
    return {"table": f"build/merge/rerank_{table_name(1, True, variant)}.parquet", "candidate_keys": int(keys.nunique()),
            "missing_from_the_shared_file": missing, "in_the_own_file": sorted(rows["candidate_key"]), "own_file": _rel(REGROUP2_METRIC_KEYS),
            "own_keys_agree_with_predict_merge_metric_key": bool(all(metric_key(s) == k for s, k in zip(rows["smiles"], rows["metric_key"]))),
            "every_row_has_a_metric_key_in_the_readers_loader": mk is not None and not pd.isna(mk).any(), "git_commit": git_commit()}


# ---------------------------------------------------------------------------------------------------------- keep-ids

def md5(path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def write_ids(path: Path, ids, header: list[str]) -> None:
    text = "".join(f"# {h}\n" for h in header) + "".join(f"{m}\n" for m in sorted(ids))
    if path.exists() and path.read_text() != text:
        raise SystemExit(f"{path} exists with other contents; not overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def keep_ids(slice_path) -> dict:
    """Copy the final slice (its md5 checked) and write the two development lists (the module docstring)."""
    from benchmark import BUILD as BENCH_BUILD
    src = Path(slice_path)
    if md5(src) != SLICE_MD5:
        raise SystemExit(f"{src}: md5 {md5(src)}, expected {SLICE_MD5}")
    REGROUP_BUILD.mkdir(parents=True, exist_ok=True)
    if SLICE.exists() and md5(SLICE) != SLICE_MD5:
        raise SystemExit(f"{SLICE} exists with another md5; not overwritten")
    if not SLICE.exists():
        shutil.copyfile(src, SLICE)
    held = read_ids(SLICE)
    t1 = set(pd.read_parquet(BENCH_BUILD / "tier1_answers.parquet", columns=["molecule_id"])["molecule_id"].astype(str))
    t2 = set(pd.read_parquet(BENCH_BUILD / "tier2_answers.parquet", columns=["molecule_id"])["molecule_id"].astype(str))
    if not held <= t1:
        raise SystemExit("the final slice holds molecules outside tier 1")
    clean = read_ids(GLACIER_CLEAN)
    made = f"by rankers/regroup.py keep-ids at {git_commit()}"
    dev_all = (t1 - held) | t2
    write_ids(DEV_ALL, dev_all, [f"Development molecules: every tier-1 molecule not in the final slice ({SLICE.name}, md5 {SLICE_MD5}) and every tier-2 molecule;",
                                 f"written {made} from build/benchmark/tier{{1,2}}_answers.parquet",
                                 f"tier 1: {len(t1 - held)} of {len(t1)}; tier 2: {len(t2)} of {len(t2)}"])
    dev_gc = clean - held
    write_ids(DEV_GLACIER_CLEAN, dev_gc, [f"GLACIER-clean development molecules: {GLACIER_CLEAN.relative_to(ROOT)} without the final slice ({SLICE.name}, md5 {SLICE_MD5});",
                                          f"written {made}",
                                          f"tier 1: {len({m for m in dev_gc if m in t1})} of {len({m for m in clean if m in t1})} clean; "
                                          f"tier 2: {len({m for m in dev_gc if m in t2})} of {len({m for m in clean if m in t2})} clean"])
    rec = {"slice": {"path": str(SLICE.relative_to(ROOT)), "md5": SLICE_MD5, "molecules": len(held)},
           "dev_all": {"path": str(DEV_ALL.relative_to(ROOT)), "tier1": len(t1 - held), "tier2": len(t2)},
           "dev_glacier_clean": {"path": str(DEV_GLACIER_CLEAN.relative_to(ROOT)), "tier1": len({m for m in dev_gc if m in t1}),
                                 "tier2": len({m for m in dev_gc if m in t2})},
           "slice_in_glacier_clean": len(held & clean), "git_commit": git_commit()}
    dump(rec, REGROUP_RESULTS / "keep_ids.json")
    log(json.dumps(rec))
    return rec


# ---------------------------------------------------------------------------------------------------------- check-t1

def check_t1(processes: int) -> dict:
    """The retier-all path (keep) on tier 1's would-be-B molecules against the shipped re-tiered table (the docstring)."""
    import benchmark.rerank_features as RF
    from benchmark import COMBINED
    from benchmark.merge_build_report import would_be_tiers
    from predict.merge import load_params
    from predict.search import Library
    t0 = time.time()
    out_dir = REGROUP_BUILD / "check_t1"
    out_dir.mkdir(parents=True, exist_ok=True)
    wb = {m for m, t in would_be_tiers().items() if t == "B"}
    built = out_dir / "rerank_t1_retier_keep.parquet"
    rec_path = out_dir / "build_record.json"
    if built.exists() and rec_path.exists():  # built by an earlier call: compare only
        rec = json.loads(rec_path.read_text())
    else:
        params, lib, counts = load_params(), Library(COMBINED), PoolCounts.read(POOL, "AB", log=log)
        rec = RF.build_tier(1, lib, counts, params, processes, fragment_cache(log), out_dir=out_dir, retier_all="keep", retier_molecules=wb)
        dump(rec, rec_path)
    new = pd.read_parquet(built)
    ref = pd.read_parquet(MERGE_BUILD / "rerank_t1_retier.parquet")
    for d in (new, ref):
        d["molecule_id"] = d["molecule_id"].astype(str)
    common = sorted(set(new["molecule_id"]) & set(ref["molecule_id"]))
    a = new[new["molecule_id"].isin(common)].reset_index(drop=True)
    b = ref[ref["molecule_id"].isin(common)].reset_index(drop=True)
    cols = [c for c in ref.columns if c in new.columns]
    equal = {c: bool(a[c].equals(b[c])) if len(a) == len(b) else False for c in cols}
    numeric = {}
    if len(a) == len(b):
        for c in cols:
            if not equal[c] and pd.api.types.is_numeric_dtype(a[c]):
                d = np.abs(a[c].to_numpy(float) - b[c].to_numpy(float))
                both_nan = np.isnan(a[c].to_numpy(float)) & np.isnan(b[c].to_numpy(float))
                d = np.where(both_nan, 0.0, d)
                numeric[c] = {"rows_differing": int((d > 0).sum()), "max_abs_difference": float(np.nanmax(d)),
                              "tier_B_rows_differing": int(((d > 0) & (a["tier_b"].to_numpy() == 1)).sum())}
    doc = {"molecules": {"new": int(new["molecule_id"].nunique()), "shipped": int(ref["molecule_id"].nunique()), "common": len(common),
                         "only_shipped": sorted(set(ref["molecule_id"]) - set(new["molecule_id"]))[:20],
                         "only_new": sorted(set(new["molecule_id"]) - set(ref["molecule_id"]))[:20]},
           "rows": {"new": len(new), "shipped": len(ref), "common_new": len(a), "common_shipped": len(b)},
           "columns_equal": equal, "all_columns_equal": all(equal.values()) and len(a) == len(b), "numeric_differences": numeric,
           "build": {k: rec.get(k) for k in ("retier", "coverage", "answer_rows", "retiered_keys", "stages_s")},
           "git_commit": git_commit(), "seconds": round(time.time() - t0, 1)}
    dump(doc, REGROUP_RESULTS / "check_t1_retier.json")
    log(json.dumps({k: doc[k] for k in ("molecules", "rows", "all_columns_equal")}))
    return doc


# ----------------------------------------------------------------------------------------------------------- compare

def model_of(label: str):
    """(TreeModel, its scorers) of predict/rerank_model_<label>.json; an export on a declared feature subset or with a
    documentation prior comes wrapped as it is served (predict.prior.served_model; rankers.scope.registered_rerank)."""
    from predict.prior import served_model
    from predict.rerank import FEATURES, TreeModel
    from predict.scorers import load
    from rankers.scope import registered_rerank
    path = ROOT / "predict" / f"rerank_model_{label}.json"
    m = TreeModel.read(path)
    scorers = list(m.doc.get("meta", {}).get("scorers", []))
    want = tuple(FEATURES) + tuple(c for s in scorers for c in load(s).columns)
    m = served_model(m, want, registered_rerank(label))
    if tuple(m.features) != want:
        raise SystemExit(f"{path}: its features are not FEATURES plus the columns of {scorers}")
    return m, scorers


def joint_board(rr_a: dict, rr_b: dict, rrr_a: np.ndarray, rrr_b: np.ndarray, ids: np.ndarray, rids: np.ndarray, refs: np.ndarray,
                wb_a: np.ndarray, p2b: float, resamples: int = 1000, seed: int = 0, more=()) -> dict:
    """The expected board delta p1 d1 + p2A dA + p2B dR (the module docstring) and its joint bootstrap interval: the
    tier-1 molecules resampled, each term the mean difference over the resampled molecules of its set (class 1 over
    refs, class 2 over the would-be-A ones, the regrouped table's over its molecules). `more`: further regrouped tables
    (rids, rrr_a, rrr_b); the regrouped term is then the mean of the tables' terms (rankers-regroup2: counts kept and
    counts resampled)."""
    d1 = rr_a["class1"] - rr_b["class1"]
    dA = rr_a["class2"] - rr_b["class2"]
    pos = pd.Series(np.arange(len(ids)), index=ids)
    regrouped = []
    for r_ids, a_, b_ in [(rids, rrr_a, rrr_b), *more]:
        dR = np.zeros(len(ids))
        inR = np.zeros(len(ids), bool)
        j = pos.reindex(r_ids).to_numpy()
        if np.isnan(j).any():
            raise ValueError("a regrouped molecule outside the tier-1 molecules")
        dR[j.astype(int)] = a_ - b_
        inR[j.astype(int)] = True
        regrouped.append((dR, inR))

    def mean_over(cnt, d, mask) -> float:
        w = cnt * mask
        return float((w * d).sum() / w.sum()) if w.sum() > 0 else 0.0

    def value(cnt: np.ndarray) -> float:
        terms = [BOARD["p1"] * mean_over(cnt, d1, refs), BOARD["p2A"] * mean_over(cnt, dA, wb_a)]
        terms.append(p2b * float(np.mean([mean_over(cnt, dR, inR) for dR, inR in regrouped])))
        return sum(terms)

    point = value(np.ones(len(ids)))
    rng = np.random.default_rng(seed)
    boot = [value(np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)).astype(float)) for _ in range(resamples)]
    return {"p2B": p2b, "delta": round(point, 4), "ci95": [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)]}


def compare(a: str, b: str, keep_path: str | None) -> dict:
    """The paired readings of model `a` against model `b` (labels of predict/rerank_model_<label>.json) on the same
    tier-1 tables and molecules."""
    import benchmark.merge_rerank as MR
    from rankers.common import answers
    from rankers.stack import VARIANT, StackTier, restrict
    from rankers.stack import resampled_tier
    keep = read_ids(keep_path)
    (ma, sa), (mb, sb) = model_of(a), model_of(b)
    scorers = list(dict.fromkeys(sa + sb))
    t1, t1r = StackTier(1, False, scorers), StackTier(1, True, scorers)
    t1rr = resampled_tier(scorers)  # rankers-regroup2: the regrouped table with the counts resampled, when built
    if keep is not None:
        t1, t1r = restrict(t1, keep), restrict(t1r, keep)
        t1rr = restrict(t1rr, keep) if t1rr is not None else None
    rr = {k: MR.rr_by_condition(t1, MR.order_key(t1, m.raw(t1.matrix(m.features)).astype(np.float64), VARIANT)) for k, m in ((a, ma), (b, mb))}
    rrr = {k: MR.rr_by_condition(t1r, MR.order_key(t1r, m.raw(t1r.matrix(m.features)).astype(np.float64), VARIANT))["class2"] for k, m in ((a, ma), (b, mb))}
    rrs = ({k: MR.rr_by_condition(t1rr, MR.order_key(t1rr, m.raw(t1rr.matrix(m.features)).astype(np.float64), VARIANT))["class2"] for k, m in ((a, ma), (b, mb))}
           if t1rr is not None else None)
    ans = answers(1)
    refs = np.array([ans.loc[m, "refs"] != "0" for m in t1.ids])
    wb = MR.would_be_groups(t1.ids)
    groups = {"all": np.ones(len(t1.ids), bool), "would-be A": wb["A"], "would-be B": wb["B"], "refs != 0": refs}
    name = f"{a} - {b}"
    doc = {"a": a, "b": b, "keep_ids": keep_path, "git_commit": git_commit(), "scorers": {a: sa, b: sb},
           "molecules": {"tier1": len(t1.ids), "regrouped": len(t1r.ids), **{g: int(m.sum()) for g, m in groups.items()}},
           "tier1": {k: MR.reading(v, t1.ids) for k, v in rr.items()}, "paired": {}}
    for g, mask in groups.items():
        doc["paired"][g] = {"n": int(mask.sum()), name: MR.paired_reading(rr[a], rr[b], t1.ids, mask),
                            "class1": {k: MR.r4(v["class1"][mask].mean()) for k, v in rr.items()},
                            "class2": {k: MR.r4(v["class2"][mask].mean()) for k, v in rr.items()},
                            "20/40/40": {k: MR.r4(MR.mix(v, MIX)[mask].mean()) for k, v in rr.items()}}
    doc["regrouped_would_be_B_class2"] = {"n": len(t1r.ids), **{k: MR.r4(v.mean()) for k, v in rrr.items()}, name: MR.paired(rrr[a], rrr[b], t1r.ids)}
    doc["board"] = [joint_board(rr[a], rr[b], rrr[a], rrr[b], t1.ids, t1r.ids, refs, wb["A"], p) for p in BOARD["p2B"]]
    doc["board_weights"] = {"p1": BOARD["p1"], "p2A": BOARD["p2A"], "class1_over": "refs != 0", "class2A_over": "would-be A", "regrouped_over": "the regrouped table"}
    if rrs is not None:
        doc["molecules"]["regrouped_resampled"] = len(t1rr.ids)
        doc["regrouped_resampled_would_be_B_class2"] = {"n": len(t1rr.ids), **{k: MR.r4(v.mean()) for k, v in rrs.items()}, name: MR.paired(rrs[a], rrs[b], t1rr.ids)}
        doc["board_resampled"] = [joint_board(rr[a], rr[b], rrs[a], rrs[b], t1.ids, t1rr.ids, refs, wb["A"], p) for p in BOARD["p2B"]]
        doc["board_mean"] = [joint_board(rr[a], rr[b], rrr[a], rrr[b], t1.ids, t1r.ids, refs, wb["A"], p, more=[(t1rr.ids, rrs[a], rrs[b])]) for p in BOARD["p2B"]]
        doc["board_weights"]["regrouped_over_mean"] = "board_mean: the mean of the two regrouped tables' terms (counts kept, counts resampled), the headline"
    oof = {k: next((d / f"oof_{k}.parquet" for d in (REGROUP2_BUILD, REGROUP_BUILD) if (d / f"oof_{k}.parquet").exists()), REGROUP_BUILD / f"oof_{k}.parquet") for k in (a, b)}
    if all(p.exists() for p in oof.values()):
        doc["tier2_out_of_fold_records"] = {k: str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p) for k, p in oof.items()}
        variants = {k: json.loads((RESULTS / k / "stack.json").read_text()).get("retier_training", {}).get("variant") for k in (a, b)}
        doc["tier2_out_of_fold"] = oof_paired(oof[a], oof[b], name, regrouped=variants[a] == variants[b])
        doc["tier2_out_of_fold"]["regrouped_variants"] = variants
    return doc


def oof_paired(pa_: Path, pb_: Path, name: str, regrouped: bool = True) -> dict:
    """The tier-2 out-of-fold readings stack.py saved for two runs (stacked models), paired on their common molecules:
    the plain rows' conditions and 20/40/40, and the regrouped lists' class 2. Runs on the same tier-2 molecules share
    their folds; otherwise `same_molecules` is False and each reading comes from its own run's folds. The regrouped
    lists are paired only when `regrouped` (both runs read the same variant's lists)."""
    import benchmark.merge_rerank as MR
    A, B = pd.read_parquet(pa_), pd.read_parquet(pb_)
    A, B = A[A["model"] == "stacked"], B[B["model"] == "stacked"]
    out = {}
    for table in ("plain", "retier") if regrouped else ("plain",):
        a, b = A[A["table"] == table], B[B["table"] == table]
        if a.empty or b.empty:
            continue
        pa_w = a.pivot(index="molecule_id", columns="condition", values="rr")
        pb_w = b.pivot(index="molecule_id", columns="condition", values="rr")
        ids = np.array(sorted(set(pa_w.index) & set(pb_w.index)))
        if not len(ids):
            raise SystemExit(f"the two runs share no tier-2 {table} out-of-fold molecule")
        same = len(ids) == len(pa_w) == len(pb_w)
        ra = {c: pa_w.loc[ids, c].to_numpy() for c in pa_w.columns}
        rb = {c: pb_w.loc[ids, c].to_numpy() for c in pb_w.columns}
        out[table] = {"n": len(ids), "same_molecules": same, "a": MR.reading(ra, ids, False), "b": MR.reading(rb, ids, False), name: MR.paired_reading(ra, rb, ids)}
    return out


def compare_markdown(doc: dict) -> str:
    f = lambda d: f"{d['difference']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]"  # noqa: E731
    a, b = doc["a"], doc["b"]
    name = f"{a} - {b}"
    L = [f"# {a} against {b}", "", f"Code {doc['git_commit']}; {doc['molecules']}; {'restricted to ' + doc['keep_ids'] if doc['keep_ids'] else 'all molecules'}.", "",
         f"| tier 1, paired ({name}) | n | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | 20/40/40 |", "|---|---|---|---|---|---|---|---|"]
    for g, v in doc["paired"].items():
        p = v[name]
        L.append(f"| {g} | {v['n']} | " + " | ".join(f(p[c]) for c in ("class1", "class1_k1", "class1_k3", "class1_k10", "class2", "20/40/40")) + " |")
    L += ["", f"| group | n | {a} class2 | {b} class2 | {a} 20/40/40 | {b} 20/40/40 |", "|---|---|---|---|---|---|"]
    for g, v in doc["paired"].items():
        L.append(f"| {g} | {v['n']} | {v['class2'][a]} | {v['class2'][b]} | {v['20/40/40'][a]} | {v['20/40/40'][b]} |")
    r = doc["regrouped_would_be_B_class2"]
    two = "regrouped_resampled_would_be_B_class2" in doc
    L += ["", f"Regrouped would-be-B{', counts kept' if two else ''} (class2, n = {r['n']}): {a} {r[a]}, {b} {r[b]}; difference {f(r[name])}."]
    if two:
        r = doc["regrouped_resampled_would_be_B_class2"]
        L.append(f"Regrouped would-be-B, counts resampled (class2, n = {r['n']}): {a} {r[a]}, {b} {r[b]}; difference {f(r[name])}.")
    if "tier2_out_of_fold" in doc:
        for table, v in doc["tier2_out_of_fold"].items():
            if table == "regrouped_variants":
                continue
            p = v[name]
            if "20/40/40" in p:
                L.append(f"Tier 2 out of fold, plain rows (n = {v['n']}{'' if v.get('same_molecules', True) else ', common molecules of two runs with different folds'}): 20/40/40 {v['a']['mixes']['20/40/40']['mrr']} against {v['b']['mixes']['20/40/40']['mrr']}, "
                         f"difference {f(p['20/40/40'])}; class2 {f(p['class2'])}.")
            else:
                L.append(f"Tier 2 out of fold, regrouped lists (n = {v['n']}): class2 {v['a']['conditions']['class2']['mrr']} against "
                         f"{v['b']['conditions']['class2']['mrr']}, difference {f(p['class2'])}.")
        rv = doc["tier2_out_of_fold"].get("regrouped_variants", {})
        if "retier" not in doc["tier2_out_of_fold"] and rv:
            L.append(f"Tier 2 regrouped lists not paired: the runs read different variants ({rv}).")
    w = doc["board_weights"]
    if two:
        L += ["", f"Expected board delta ({name}) = {w['p1']} d(class1, refs != 0) + {w['p2A']} d(class2, would-be A) + p2B d(regrouped), the regrouped term "
              "the mean of the two tables (the headline), then each table alone:", "",
              "| p2B | mean of the two | 95% interval | counts kept | 95% interval | counts resampled | 95% interval |", "|---|---|---|---|---|---|---|"]
        for m_, k_, s_ in zip(doc["board_mean"], doc["board"], doc["board_resampled"]):
            L.append(f"| {m_['p2B']} | " + " | ".join(f"{x['delta']:+.4f} | [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}]" for x in (m_, k_, s_)) + " |")
        return "\n".join(L)
    L += ["", f"Expected board delta ({name}) = {w['p1']} d(class1, refs != 0) + {w['p2A']} d(class2, would-be A) + p2B d(regrouped):", "",
          "| p2B | delta | 95% interval |", "|---|---|---|"]
    for row in doc["board"]:
        L.append(f"| {row['p2B']} | {row['delta']:+.4f} | [{row['ci95'][0]:+.4f}, {row['ci95'][1]:+.4f}] |")
    return "\n".join(L)


def rule(doc: dict) -> dict:
    """The pre-registered rule of results/rankers/regroup/README.md, evaluated on a compare document."""
    name = f"{doc['a']} - {doc['b']}"
    reg = doc["regrouped_would_be_B_class2"][name]
    wa = doc["paired"]["would-be A"][name]["class2"]
    c1 = doc["paired"]["all"][name]["class1"]
    out = {"regrouped class2 >= +0.05, interval above 0": {"difference": reg["difference"], "ci95": reg["ci95"], "holds": reg["difference"] >= 0.05 and reg["ci95"][0] > 0},
           "would-be A class2 >= -0.02": {"difference": wa["difference"], "holds": wa["difference"] >= -0.02},
           "class1 >= -0.01": {"difference": c1["difference"], "holds": c1["difference"] >= -0.01}}
    t2 = doc.get("tier2_out_of_fold", {}).get("plain")
    if t2 is not None:
        d = t2[name]["20/40/40"]
        out["tier-2 out-of-fold 20/40/40 (plain rows) >= -0.01"] = {"difference": d["difference"], "holds": d["difference"] >= -0.01}
    else:
        out["tier-2 out-of-fold 20/40/40 (plain rows) >= -0.01"] = {"difference": None, "holds": False}
    out["all"] = all(v["holds"] for v in out.values())
    return out


def decide(candidates, control: str, shipped: str, choice_share: float = 0.2, tie_share: float = 0.3) -> dict:
    """The user's rule for the second final (results/rankers/regroup2/README.md, Part A amended): among `candidates`
    (in this order), those whose would-be-A class 2 and class 1 over refs >= 1 are each >= -0.03 and whose tier-2
    out-of-fold 20/40/40 on the plain rows is >= -0.01 against `control`; the one with the highest expected board delta
    against `shipped` at p2B `choice_share` (the regrouped term the mean of the two tables, `board_mean`), a tie at four
    decimals broken at `tie_share`, a remaining tie by the order of `candidates`. Read from the compare records in
    results/rankers/regroup2/ (compare_<c>_vs_<control>, compare_<c>_vs_<shipped>)."""
    rows = []
    for i, c in enumerate(candidates):
        vs0 = json.loads((REGROUP2_RESULTS / f"compare_{c}_vs_{control}.json").read_text())
        vss = json.loads((REGROUP2_RESULTS / f"compare_{c}_vs_{shipped}.json").read_text())
        n0, ns = f"{c} - {control}", f"{c} - {shipped}"
        conds = {"would-be A class2 >= -0.03": vs0["paired"]["would-be A"][n0]["class2"],
                 "class1 over refs >= 1 >= -0.03": vs0["paired"]["refs != 0"][n0]["class1"],
                 "tier-2 out-of-fold 20/40/40 (plain rows) >= -0.01": vs0["tier2_out_of_fold"]["plain"][n0]["20/40/40"]}
        bounds = {"would-be A class2 >= -0.03": -0.03, "class1 over refs >= 1 >= -0.03": -0.03, "tier-2 out-of-fold 20/40/40 (plain rows) >= -0.01": -0.01}
        conditions = {k: {"difference": v["difference"], "ci95": v["ci95"], "holds": v["difference"] >= bounds[k]} for k, v in conds.items()}
        board = {key: {f"{r['p2B']:g}": {"delta": r["delta"], "ci95": r["ci95"]} for r in vss[key]} for key in ("board_mean", "board", "board_resampled")}
        against = {"class1, refs >= 1": vss["paired"]["refs != 0"][ns]["class1"], "class2, would-be A": vss["paired"]["would-be A"][ns]["class2"],
                   "class2, would-be B (plain table)": vss["paired"]["would-be B"][ns]["class2"],
                   "regrouped, counts kept": vss["regrouped_would_be_B_class2"][ns], "regrouped, counts resampled": vss["regrouped_resampled_would_be_B_class2"][ns]}
        rows.append({"candidate": c, "order": i, "conditions_against_control": conditions, "eligible": all(v["holds"] for v in conditions.values()),
                     f"against_{shipped}": {k: {"difference": v["difference"], "ci95": v["ci95"]} for k, v in against.items()},
                     "expected_board_against_shipped": board, "records": [f"compare_{c}_vs_{control}.json", f"compare_{c}_vs_{shipped}.json"]})
    ok = [r for r in rows if r["eligible"]]
    key = lambda r: (round(r["expected_board_against_shipped"]["board_mean"][f"{choice_share:g}"]["delta"], 4),  # noqa: E731
                     round(r["expected_board_against_shipped"]["board_mean"][f"{tie_share:g}"]["delta"], 4), -r["order"])
    win = max(ok, key=key) if ok else None
    tied = [r["candidate"] for r in ok if win is not None and key(r)[:2] == key(win)[:2]]
    return {"rule": "results/rankers/regroup2/README.md, Part A amended by the user's decision", "control": control, "shipped": shipped,
            "choice_share": choice_share, "tie_share": tie_share, "candidates": rows, "winner": win["candidate"] if win else None,
            "tied_with_the_winner": tied, "git_commit": git_commit()}


def decide_markdown(d: dict) -> str:
    f = lambda x: f"{x['delta']:+.4f} [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}]"  # noqa: E731
    g = lambda x: f"{x['difference']:+.4f} [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}]"  # noqa: E731
    L = [f"# The second final (rule: {d['rule']})", "", f"Code {d['git_commit']}. Expected board delta against {d['shipped']}, the regrouped term the mean "
         "of the kept and resampled tables (p1 0.19, p2A 0.28); conditions against the control " + d["control"] + ".", "",
         "| candidate | eligible | p2B 0 | p2B 0.1 | p2B 0.2 | p2B 0.3 |", "|---|---|---|---|---|---|"]
    for r in d["candidates"]:
        b = r["expected_board_against_shipped"]["board_mean"]
        L.append(f"| {r['candidate']} | {'yes' if r['eligible'] else '**no**'} | " + " | ".join(f(b[k]) for k in ("0", "0.1", "0.2", "0.3")) + " |")
    L += ["", "| candidate | would-be A vs control | class 1 refs >= 1 vs control | tier-2 OOF 20/40/40 vs control |", "|---|---|---|---|"]
    for r in d["candidates"]:
        c = r["conditions_against_control"]
        L.append(f"| {r['candidate']} | " + " | ".join(f"{g(v)}{'' if v['holds'] else ' (fails)'}" for v in c.values()) + " |")
    L += ["", f"Winner: {d['winner']} (tied at p2B {d['choice_share']:g} and {d['tie_share']:g} with: {d['tied_with_the_winner']})."]
    return "\n".join(L)


def rule2_markdown(r: dict) -> str:
    L = ["Rule (results/rankers/regroup2/README.md, Part A):", "", "| criterion | difference [95 % interval] | holds |", "|---|---|---|"]
    for k, v in r.items():
        if k == "all" or not isinstance(v, dict) or "holds" not in v:
            continue
        d = v.get("difference")
        ci = v.get("ci95")
        L.append(f"| {k} | {'' if d is None else f'{d:+.4f}'}{f' [{ci[0]:+.4f}, {ci[1]:+.4f}]' if ci else ''} | {'yes' if v['holds'] else '**no**'} |")
    b = next((v for k, v in r.items() if k.startswith("expected board")), None)
    L += ["", f"All hold: {'yes' if r['all'] else 'no'}."
          + (f" Expected board delta at p2B 0.2 (mean of the two regrouped tables): {b['delta']:+.4f} [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}]." if b else "")]
    return "\n".join(L)


def rule2(doc: dict) -> dict:
    """The rule of results/rankers/regroup2/README.md (Part A, committed before the 800-round runs' tier-1 reads),
    evaluated on a compare document of a candidate (a) against the control C0 (b) on the same dev molecules: the
    regrouped class 2 gains at least +0.05 with the 95 % interval above zero on both regrouped tables, would-be-A class 2
    loses no more than 0.02, class 1 over the molecules with a reference spectrum no more than 0.01, the tier-2
    out-of-fold 20/40/40 on the plain rows no more than 0.01; and, reported for the choice between two passing
    candidates, the expected board delta at p2B 0.2 with the mean of the two tables as the regrouped term."""
    name = f"{doc['a']} - {doc['b']}"
    out = {}
    for label, key in (("kept", "regrouped_would_be_B_class2"), ("resampled", "regrouped_resampled_would_be_B_class2")):
        d = doc.get(key, {}).get(name)
        out[f"regrouped class2, counts {label}, >= +0.05, interval above 0"] = (
            {"difference": d["difference"], "ci95": d["ci95"], "holds": d["difference"] >= 0.05 and d["ci95"][0] > 0} if d else {"difference": None, "holds": False})
    wa = doc["paired"]["would-be A"][name]["class2"]
    c1 = doc["paired"]["refs != 0"][name]["class1"]
    out["would-be A class2 >= -0.02"] = {"difference": wa["difference"], "ci95": wa["ci95"], "holds": wa["difference"] >= -0.02}
    out["class1 over refs >= 1, >= -0.01"] = {"difference": c1["difference"], "ci95": c1["ci95"], "holds": c1["difference"] >= -0.01}
    t2 = doc.get("tier2_out_of_fold", {}).get("plain")
    d = t2[name]["20/40/40"] if t2 is not None else None
    out["tier-2 out-of-fold 20/40/40 (plain rows) >= -0.01"] = {"difference": d["difference"], "ci95": d["ci95"], "holds": d["difference"] >= -0.01} if d else {"difference": None, "holds": False}
    out["all"] = all(v["holds"] for v in out.values())
    b = next((r for r in doc.get("board_mean", []) if abs(r["p2B"] - 0.2) < 1e-9), None)
    out["expected board delta at p2B 0.2, regrouped term the mean of the two tables (the choice between passing candidates)"] = b
    return out


# ------------------------------------------------------------------------------- the class-1 guard (rankers-regroup2)

GUARD_GRID = (0.7, 0.8, 0.9, 0.95, 1.0)  # Part G's leader-safe thresholds (results/rankers/regroup2/README.md)


def forced_leads(t, threshold: float) -> np.ndarray:
    """Rows that variant B(threshold) keeps first: S4's first key when it is a library hit (lib_rank defined) whose mean
    cosine reaches the threshold (benchmark.merge_rerank.order_key's mirror of predict.rerank.rerank_order)."""
    from predict.rerank import FEATURES
    return (t.position == 1) & ~np.isnan(t.X[:, FEATURES.index("lib_rank")]) & (t.X[:, FEATURES.index("lib_mean_cosine")] >= threshold)


def lists_changed(t, margin: np.ndarray, threshold: float) -> int:
    """The lists in which B(threshold) changes the first guess of variant A: a forced lead whose row is not first in A."""
    import benchmark.merge_rerank as MR
    rank_a = MR.new_ranks(t.group, t.position, MR.order_key(t, margin, "A"))
    return int((forced_leads(t, threshold) & (rank_a > 1)).sum())


def guard_choose(label: str, margins_path, keep_path, grid=GUARD_GRID) -> dict:
    """Part G's choice of t on tier 2, out of fold (results/rankers/regroup2/README.md): the model's out-of-fold margins
    on the plain tier-2 rows (rankers/stack.py --save-oof) read in variant A and in variant B(t) for each t of `grid`
    over the run's tier-2 molecules; t* the t with the highest 20/40/40 mix, a tie at four decimals going to the higher
    class 1, then to the higher t. The variant-A reading must reproduce the run's own out-of-fold record."""
    import benchmark.merge_rerank as MR
    from rankers.stack import restrict
    keep = read_ids(keep_path)
    t2 = MR.Tier(2)
    if keep is not None:
        t2 = restrict(t2, keep)
    m = pd.read_parquet(margins_path)
    m = m[m["table"] == "plain"]
    if len(m) != t2.n:
        raise SystemExit(f"{margins_path}: {len(m)} plain rows against the run's {t2.n}")
    m = m.assign(molecule_id=m["molecule_id"].astype(str)).set_index(["condition", "molecule_id", "candidate_key"])["margin"]
    margin = m.reindex(pd.MultiIndex.from_arrays([t2.cond, t2.ids[t2.mol], t2.keys])).to_numpy(np.float64)
    if np.isnan(margin).any():
        raise SystemExit(f"{margins_path}: {int(np.isnan(margin).sum())} rows of the run without a margin")
    rr_a = MR.rr_by_condition(t2, MR.order_key(t2, margin, "A"))
    out = {"model": label, "margins": _rel(Path(margins_path)), "keep_ids": keep_path, "tier2_molecules": len(t2.ids), "grid": list(grid),
           "A": MR.reading(rr_a, t2.ids, False), "B": {}, "git_commit": git_commit()}
    rec_path = RESULTS / label / "stack.json"
    if rec_path.exists():
        own = json.loads(rec_path.read_text())["tier2_out_of_fold"]["stacked"]["mixes"]["20/40/40"]["mrr"]
        out["A_reproduces_the_run"] = {"run_record": _rel(rec_path), "run_20_40_40": own, "here": out["A"]["mixes"]["20/40/40"]["mrr"],
                                       "equal": abs(own - out["A"]["mixes"]["20/40/40"]["mrr"]) < 5e-5}
    out["B(cutoff) is the existing variant B"] = bool(np.array_equal(MR.order_key(t2, margin, "B"), MR.order_key(t2, margin, "B", threshold=0.7)))
    for t in grid:
        rr = MR.rr_by_condition(t2, MR.order_key(t2, margin, "B", threshold=t))
        out["B"][f"{t:g}"] = {**MR.reading(rr, t2.ids, False), "B - A": MR.paired_reading(rr, rr_a, t2.ids),
                              "forced_leads": int(forced_leads(t2, t).sum()), "lists_whose_first_guess_changes": lists_changed(t2, margin, t)}
    best = guard_pick(out["B"])
    b = out["B"][best]
    out["choice"] = {"t": float(best), "rule": "the highest tier-2 out-of-fold 20/40/40 under B(t); ties at four decimals to the higher class 1, then the higher t",
                     "20/40/40": b["mixes"]["20/40/40"]["mrr"], "class1": b["conditions"]["class1"]["mrr"], "A 20/40/40": out["A"]["mixes"]["20/40/40"]["mrr"],
                     "A class1": out["A"]["conditions"]["class1"]["mrr"]}
    return out


def guard_pick(readings: dict) -> str:
    """The key of `readings` ({t: a benchmark.merge_rerank.reading}) with the highest 20/40/40 mix (four decimals), then
    the highest class 1, then the highest t."""
    return max(readings, key=lambda k: (round(readings[k]["mixes"]["20/40/40"]["mrr"], 4), round(readings[k]["conditions"]["class1"]["mrr"], 4), float(k)))


GUARD_READINGS = ("class1, refs >= 1", "class2, would-be A", "class2, would-be B", "class2, regrouped, counts kept", "class2, regrouped, counts resampled")


def guard_read(label: str, threshold: float, keep_path) -> dict:
    """Part G's one dev-set read (results/rankers/regroup2/README.md): the exported model's B(threshold) against its
    variant A on the same dev molecules (tier 1 without the final slice, restricted to `keep_path`): class 1 over the
    molecules with a reference spectrum, class 2 over would-be A and over would-be B (the plain table), the two
    regrouped tables; paired differences (1,000 resamples, seed 0), and the adoption rule."""
    import benchmark.merge_rerank as MR
    from rankers.realistic import dev_mask, group_masks
    from rankers.stack import StackTier, resampled_tier, restrict
    model, scorers = model_of(label)
    keep = read_ids(keep_path)
    t1, t1r, t1rr = StackTier(1, False, scorers), StackTier(1, True, scorers), resampled_tier(scorers)
    if t1rr is None:
        raise SystemExit("the regrouped table with the counts resampled is missing")
    tabs = {"plain": t1, "kept": t1r, "resampled": t1rr}
    for k, t in tabs.items():
        ids = set(t.ids[dev_mask(t.ids)])
        tabs[k] = restrict(t, ids & keep if keep is not None else ids)
    t1, t1r, t1rr = tabs["plain"], tabs["kept"], tabs["resampled"]
    if (~dev_mask(t1.ids)).any() or (~dev_mask(t1r.ids)).any() or (~dev_mask(t1rr.ids)).any():
        raise SystemExit("a final-slice molecule among the read molecules")
    rr = {}
    mg = {k: model.raw(t.matrix(model.features)).astype(np.float64) for k, t in tabs.items()}
    for v, th in (("A", None), ("B", threshold)):
        rr[v] = {"plain": MR.rr_by_condition(t1, MR.order_key(t1, mg["plain"], v, threshold=th)),
                 "kept": MR.rr_by_condition(t1r, MR.order_key(t1r, mg["kept"], v, threshold=th))["class2"],
                 "resampled": MR.rr_by_condition(t1rr, MR.order_key(t1rr, mg["resampled"], v, threshold=th))["class2"]}
    g = group_masks(t1.ids)
    sets = {"class1, refs >= 1": ("plain", "class1", g["refs >= 1"]), "class2, would-be A": ("plain", "class2", g["would-be A"]),
            "class2, would-be B": ("plain", "class2", g["would-be B"]), "class2, regrouped, counts kept": ("kept", None, None),
            "class2, regrouped, counts resampled": ("resampled", None, None)}
    out = {"model": label, "threshold": threshold, "keep_ids": keep_path, "set": "dev set: tier 1 without the final slice", "git_commit": git_commit(),
           "molecules": {"tier1": len(t1.ids), "regrouped_kept": len(t1r.ids), "regrouped_resampled": len(t1rr.ids)}, "readings": {}}
    for s, (tab, cond, mask) in sets.items():
        ids = {"plain": t1.ids, "kept": t1r.ids, "resampled": t1rr.ids}[tab]
        a = rr["A"][tab][cond] if cond else rr["A"][tab]
        b = rr["B"][tab][cond] if cond else rr["B"][tab]
        mask = np.ones(len(ids), bool) if mask is None else mask
        out["readings"][s] = {"n": int(mask.sum()), "A": MR.r4(a[mask].mean()), "B": MR.r4(b[mask].mean()), "B - A": MR.paired(b[mask], a[mask], ids[mask])}
    out["all_conditions_all_dev_molecules"] = {"A": MR.reading(rr["A"]["plain"], t1.ids, False), "B - A": MR.paired_reading(rr["B"]["plain"], rr["A"]["plain"], t1.ids)}
    out["forced_leads_tier1"] = {"rows": int(forced_leads(t1, threshold).sum()),
                                 "lists_whose_first_guess_changes": lists_changed(t1, mg["plain"], threshold)}
    c1 = out["readings"]["class1, refs >= 1"]["B - A"]
    crit = {"class1 over refs >= 1 gains >= +0.005, interval above 0": {"difference": c1["difference"], "ci95": c1["ci95"],
                                                                         "holds": c1["difference"] >= 0.005 and c1["ci95"][0] > 0}}
    for s in GUARD_READINGS[1:]:
        d = out["readings"][s]["B - A"]
        crit[f"{s} >= -0.002"] = {"difference": d["difference"], "ci95": d["ci95"], "holds": d["difference"] >= -0.002}
    out["rule"] = {**crit, "adopt": all(v["holds"] for v in crit.values())}
    return out


def guard_markdown(choice: dict, read: dict | None) -> str:
    f = lambda d: f"{d['difference']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]"  # noqa: E731
    L = [f"# The class-1 guard: {choice['model']}", "", f"Code {choice['git_commit']}; tier-2 out-of-fold margins {choice['margins']} "
         f"({choice['tier2_molecules']} molecules). Rule: results/rankers/regroup2/README.md, Part G.", "",
         "| tier 2 out of fold | 20/40/40 | class1 | class1_k1 | class2 | B - A 20/40/40 | B - A class1 | forced leads | first guesses changed |", "|---|---|---|---|---|---|---|---|---|"]
    a = choice["A"]
    L.append(f"| A | {a['mixes']['20/40/40']['mrr']} | {a['conditions']['class1']['mrr']} | {a['conditions']['class1_k1']['mrr']} | {a['conditions']['class2']['mrr']} | | | | |")
    for t, v in choice["B"].items():
        L.append(f"| B({t}) | {v['mixes']['20/40/40']['mrr']} | {v['conditions']['class1']['mrr']} | {v['conditions']['class1_k1']['mrr']} | {v['conditions']['class2']['mrr']} | "
                 f"{f(v['B - A']['20/40/40'])} | {f(v['B - A']['class1'])} | {v['forced_leads']} | {v['lists_whose_first_guess_changes']} |")
    L += ["", f"Chosen: t* = {choice['choice']['t']:g} ({choice['choice']['rule']})."]
    if read is not None:
        L += ["", f"Dev-set read of B({read['threshold']:g}) against A ({read['set']}, {read['keep_ids']}; {read['molecules']}):", "",
              "| reading | n | A | B | B - A |", "|---|---|---|---|---|"]
        for s, v in read["readings"].items():
            L.append(f"| {s} | {v['n']} | {v['A']} | {v['B']} | {f(v['B - A'])} |")
        L += ["", "| criterion | difference | holds |", "|---|---|---|"]
        for k, v in read["rule"].items():
            if k != "adopt":
                L.append(f"| {k} | {f(v)} | {'yes' if v['holds'] else '**no**'} |")
        L += ["", f"Adopted: {'yes' if read['rule']['adopt'] else 'no'}. Forced leads on the dev tier-1 rows: {read['forced_leads_tier1']}."]
    return "\n".join(L)


def register_as(model_label: str, name: str, kaggle_from: str) -> dict:
    """Register predict/rerank_model_<model_label>.json as the variant merge_rerank_<name> (Part A): an existing export
    of that name moves to rerank_model_<name>_v1.json (and .xgb.json), the model is copied to rerank_model_<name>.json,
    and the variant takes merge_rerank's settings, the model's scorers and the `kaggle` block of the variant
    `kaggle_from`."""
    params = json.loads(PARAMS.read_text())
    src = ROOT / "predict" / f"rerank_model_{model_label}.json"
    dst = ROOT / "predict" / f"rerank_model_{name}.json"
    moved = []
    for suffix in (".json", ".xgb.json"):
        old = ROOT / "predict" / f"rerank_model_{name}{suffix}"
        v1 = ROOT / "predict" / f"rerank_model_{name}_v1{suffix}"
        if old.exists():
            if v1.exists():
                raise SystemExit(f"{v1} exists; not overwritten")
            old.rename(v1)
            moved.append([_rel(old), _rel(v1)])
    for suffix in (".json", ".xgb.json"):
        shutil.copyfile(ROOT / "predict" / f"rerank_model_{model_label}{suffix}", ROOT / "predict" / f"rerank_model_{name}{suffix}")
    _, scorers = model_of(name)
    method = f"merge_rerank_{name}"
    cfg = json.loads(json.dumps(params["variants"]["merge_rerank"]))
    cfg["submission"] = f"merge_rerank + {'+'.join(scorers)} (rankers/README.md; rankers-regroup2: {model_label})"
    cfg["rerank"] = {**cfg["rerank"], "model": dst.name, "extra": list(scorers)}
    cfg["kaggle"] = json.loads(json.dumps(params["variants"][kaggle_from]["kaggle"]))
    params["variants"][method] = cfg
    PARAMS.write_text(json.dumps(params, indent=2) + "\n")
    return {"method": method, "model": _rel(dst), "copied_from": _rel(src), "moved": moved, "kaggle_from": kaggle_from, "scorers": scorers}


def check_keep_ids(path=DEV_GLACIER_CLEAN) -> dict:
    """rankers-regroup2's check of the keep-id list it reads (build/rankers/regroup/dev_glacier_clean.txt): the slice's
    md5, and the list equal to build/rankers/glacier/clean_ids.txt without the slice's ids, none of them in the list."""
    from rankers.realistic import FINAL_SLICE
    held, clean, dev = read_ids(FINAL_SLICE), read_ids(GLACIER_CLEAN), read_ids(path)
    from benchmark import BUILD as BENCH_BUILD
    t1 = set(pd.read_parquet(BENCH_BUILD / "tier1_answers.parquet", columns=["molecule_id"])["molecule_id"].astype(str))
    t2 = set(pd.read_parquet(BENCH_BUILD / "tier2_answers.parquet", columns=["molecule_id"])["molecule_id"].astype(str))
    return {"list": _rel(Path(path)), "list_md5": md5(path), "slice": _rel(FINAL_SLICE), "slice_md5": md5(FINAL_SLICE), "slice_md5_expected": SLICE_MD5,
            "slice_molecules": len(held), "list_equals_clean_without_the_slice": dev == clean - held, "slice_molecules_in_the_list": len(dev & held),
            "tier1": len(dev & t1), "tier2": len(dev & t2), "git_commit": git_commit()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("keep-ids", help="copy the final slice and write the development lists")
    k.add_argument("--slice", required=True)
    ch = sub.add_parser("check-t1", help="the retier-all path against rerank_t1_retier.parquet")
    ch.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    c = sub.add_parser("compare", help="two exported models paired on the same tier-1 tables and molecules")
    c.add_argument("--models", nargs=2, required=True, metavar=("A", "B"), help="labels of predict/rerank_model_<label>.json; A - B")
    c.add_argument("--keep-ids", default=None)
    c.add_argument("--rule", action="store_true", help="evaluate the pre-registered rule (README) on the pair")
    c.add_argument("--rule2", action="store_true", help="evaluate rankers-regroup2's rule (results/rankers/regroup2/README.md) on the pair")
    c.add_argument("--out-dir", default=None, help="where the record goes (default results/rankers/regroup/)")
    rg = sub.add_parser("register", help="register an exported model under another variant name (rankers-regroup2, Part A)")
    rg.add_argument("--model", required=True, help="the label of predict/rerank_model_<label>.json")
    rg.add_argument("--as", dest="name", required=True, help="the variant is merge_rerank_<name>")
    rg.add_argument("--kaggle-from", required=True, help="the variant whose kaggle block the registration takes")
    gc = sub.add_parser("guard-choose", help="Part G: the leader-safe threshold chosen on tier 2 out of fold")
    gc.add_argument("--model", required=True, help="the label of the model (its record names it)")
    gc.add_argument("--oof", required=True, help="its out-of-fold margins (rankers/stack.py --save-oof)")
    gc.add_argument("--keep-ids", default=None)
    gr = sub.add_parser("guard-read", help="Part G: the one dev-set read of B(t*) against A (refuses a second read)")
    gr.add_argument("--model", required=True, help="the label of predict/rerank_model_<label>.json")
    gr.add_argument("--choice", required=True, help="its guard-choose record")
    gr.add_argument("--keep-ids", default=None)
    kc = sub.add_parser("check-key-cache", help="the scorer's key cache against a copy taken before an end-to-end run: rows only added (rankers-regroup2)")
    kc.add_argument("--before", required=True)
    kc.add_argument("--stage", required=True)
    dc = sub.add_parser("decide", help="the user's rule for the second final (rankers-regroup2, Part A amended)")
    dc.add_argument("--candidates", nargs="+", required=True)
    dc.add_argument("--control", required=True)
    dc.add_argument("--shipped", required=True)
    cm = sub.add_parser("check-metric-keys", help="tier 1's resample table read with the one-guess-per-metric-key rule (rankers-regroup2)")
    ck = sub.add_parser("check-keep-ids", help="the keep-id list against the GLACIER-clean list and the final slice (rankers-regroup2)")
    ck.add_argument("--list", default=str(DEV_GLACIER_CLEAN))
    m5 = sub.add_parser("md5", help="the md5 of shared build files into results/rankers/regroup2/md5.json under a stage name (rankers-regroup2)")
    m5.add_argument("--stage", required=True)
    m5.add_argument("--files", nargs="+", required=True)
    t1t = sub.add_parser("compare-t1-tables", help="tier 1's resample (or rebuilt) table against rerank_t1_retier.parquet (rankers-regroup2)")
    t1t.add_argument("--table", default=None, help="default build/merge/rerank_t1_retier_resample.parquet")
    t1t.add_argument("--name", default="resample")
    t1t.add_argument("--scores", action="store_true", help="also the frag2, analogue and GLACIER score tables against the kept table's")
    a = ap.parse_args()
    if a.cmd == "register":
        rec = register_as(a.model, a.name, a.kaggle_from)
        rec_path = REGROUP2_RESULTS / "register.json"
        doc = json.loads(rec_path.read_text()) if rec_path.exists() else {}
        doc[rec["method"]] = {**rec, "git_commit": git_commit(), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        dump(doc, rec_path)
        log(json.dumps(rec))
        return
    if a.cmd == "guard-choose":
        doc = guard_choose(a.model, a.oof, a.keep_ids)
        out = REGROUP2_RESULTS / f"guard_choose_{a.model}"
        dump(doc, out.with_suffix(".json"))
        out.with_suffix(".md").write_text(guard_markdown(doc, None) + "\n")
        log(json.dumps(doc["choice"]))
        return
    if a.cmd == "guard-read":
        out = REGROUP2_RESULTS / f"guard_read_{a.model}"
        if out.with_suffix(".json").exists():
            raise SystemExit(f"{out.with_suffix('.json')} exists: the guard is read once per model (results/rankers/regroup2/README.md, Part G)")
        choice = json.loads(Path(a.choice).read_text())
        doc = guard_read(a.model, float(choice["choice"]["t"]), a.keep_ids)
        doc["choice_record"] = _rel(Path(a.choice))
        dump(doc, out.with_suffix(".json"))
        out.with_suffix(".md").write_text(guard_markdown(choice, doc) + "\n")
        log(json.dumps(doc["rule"]))
        return
    if a.cmd == "check-key-cache":
        from benchmark.scorer import KEY_CACHE
        old, new = pd.read_parquet(a.before), pd.read_parquet(KEY_CACHE)
        m = old.merge(new, on="smiles", how="left", suffixes=("", "_new"), indicator=True)
        same = lambda c: int(((m[c] == m[f"{c}_new"]) | (m[c].isna() & m[f"{c}_new"].isna())).sum())  # noqa: E731
        rec = {"before": _rel(Path(a.before)), "after": _rel(KEY_CACHE), "rows_before": len(old), "rows_after": len(new),
               "old_rows_kept": int((m["_merge"] == "both").sum()), "old_rows_same_key": same("key"), "old_rows_same_composition": same("composition"),
               "duplicate_smiles_after": int(new["smiles"].duplicated().sum()), "md5_before": md5(a.before), "md5_after": md5(KEY_CACHE)}
        rec_path = REGROUP2_RESULTS / "md5.json"
        doc = json.loads(rec_path.read_text()) if rec_path.exists() else {}
        doc.setdefault("key_cache_checks", {})[a.stage] = rec
        dump(doc, rec_path)
        log(json.dumps(rec))
        return
    if a.cmd == "decide":
        d = decide(a.candidates, a.control, a.shipped)
        dump(d, REGROUP2_RESULTS / "decision.json")
        (REGROUP2_RESULTS / "decision.md").write_text(decide_markdown(d) + "\n")
        print(decide_markdown(d))
        return
    if a.cmd == "check-metric-keys":
        rec_path = REGROUP2_RESULTS / "tables.json"
        doc = json.loads(rec_path.read_text())
        doc["t1_retier_resample"]["metric_keys_check"] = check_metric_keys("resample")
        dump(doc, rec_path)
        log(json.dumps(doc["t1_retier_resample"]["metric_keys_check"]))
        return
    if a.cmd == "check-keep-ids":
        dump(check_keep_ids(Path(a.list)), REGROUP2_RESULTS / "keep_ids_check.json")
        log((REGROUP2_RESULTS / "keep_ids_check.json").read_text())
        return
    if a.cmd == "md5":
        rec_path = REGROUP2_RESULTS / "md5.json"
        doc = json.loads(rec_path.read_text()) if rec_path.exists() else {}
        files = sorted({f for pat in a.files for f in (sorted(ROOT.glob(pat)) if any(ch in pat for ch in "*?[") else [ROOT / pat])})
        doc[a.stage] = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "git_commit": git_commit(),
                        "files": {_rel(f): (md5(f) if f.exists() else None) for f in files}}
        dump(doc, rec_path)
        log(f"{a.stage}: {len(files)} files")
        return
    if a.cmd == "compare-t1-tables":  # the record's comparison, recomputed into results/rankers/regroup2/tables.json
        rec_path = REGROUP2_RESULTS / "tables.json"
        doc = json.loads(rec_path.read_text()) if rec_path.exists() else {}
        doc.setdefault(f"t1_retier_{a.name}", {})["against_the_kept_table"] = compare_t1_tables(a.table, name=a.name)
        if a.scores:
            doc[f"t1_retier_{a.name}"]["score_tables_against_the_kept_table"] = compare_t1_scores(variant=a.name)
        dump(doc, rec_path)
        log(json.dumps({k: doc[f"t1_retier_{a.name}"]["against_the_kept_table"][k] for k in ("molecules", "rows", "keys", "pass")}))
        return
    if a.cmd == "keep-ids":
        keep_ids(a.slice)
        return
    if a.cmd == "check-t1":
        check_t1(a.processes)
        return
    t0 = time.time()
    doc = compare(a.models[0], a.models[1], a.keep_ids)
    if a.rule:
        doc["rule"] = rule(doc)
    if a.rule2:
        doc["rule2"] = rule2(doc)
    doc["seconds"] = round(time.time() - t0, 1)
    out = (Path(a.out_dir) if a.out_dir else REGROUP_RESULTS) / f"compare_{a.models[0]}_vs_{a.models[1]}"
    dump(doc, out.with_suffix(".json"))
    md = compare_markdown(doc) + ("\n\nRule: " + json.dumps(doc["rule"]) if a.rule else "") + ("\n\n" + rule2_markdown(doc["rule2"]) if a.rule2 else "")
    out.with_suffix(".md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
