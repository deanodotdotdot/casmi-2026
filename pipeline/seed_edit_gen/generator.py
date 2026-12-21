"""Condition-blind assembly and ranking of one seed-edit pool (Track Y4, `Big 1C` plug-in source `editor`).

Inputs of one pool (one query under one evaluation condition, or one live query):
  * `seeds`: the query's surviving in-database shortlist in the pipeline's own order (rank 1 = best). The caller
    deletes nothing here: it passes the rows that survive in that condition (after the Tier 3A or Tier 3B deletion);
  * `formulas`: the blind Top-3 formulas of those surviving rows with their formula LLR;
  * `known`: per formula, the keys of known structures to strip (the formula index minus the condition's deletion set);
  * a scorer (`ranker_z` per product SMILES) and a key function (the competition key).

The generator never receives an answer, a cluster, a condition name or any similarity to an answer.

Steps:
  1. every seed of rank <= K whose formula is a blind formula is edited (`edits.seed_edits`; C4 only for
     rank <= `c4_top`). Products are pooled by SMILES with their provenance: best seed rank, number of routes,
     number of distinct seeds, edit kinds, fewest edit steps;
  2. each product is scored `a * formula_llr + b * ranker_z` (the shipped arithmetic of an un-shortlisted known row,
     without its prior; a and b from `combiner.resolve(DEFAULT_WEIGHT_SET)`). The score of a product depends only on
     the query spectra, the product and its formula, never on the rest of the pool;
  3. down the ranked list the competition key is computed lazily (it is the slow step); a product is dropped when its
     key is missing, equals a seed key, is a known key of its formula, is a protected or excluded key, or repeats a
     kept key. The first `top_n` survivors are the pool. Lazy keys give the same Top-N as keying everything first,
     except that a key with several SMILES keeps its best-scored SMILES.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Iterable, Mapping, Sequence

from pipeline.seed_edit_gen import edits as E

SOURCE = "editor"
GENERATOR = "w16b_y4_seed_edit"


@dataclass(frozen=True)
class Seed:
    rank: int
    key: str
    smiles: str
    formula_key: int


@dataclass(frozen=True)
class Config:
    name: str
    k_seeds: int
    c4_top: int = E.C4_TOP_SEEDS
    blocal_parents: int = 0  # > 0: add the products of the best N spectral A-parents (`parents.blocal_products`)
    ens4_cap: int = 0  # > 0: only the first N products in `cap_order` are scored with ens4 and ranked


CONFIGS: dict[str, Config] = {
    "C_K10": Config("C_K10", 10),
    "C_K25": Config("C_K25", 25),
    "D_Blocal25_or_C10": Config("D_Blocal25_or_C10", 10, blocal_parents=25),
    # fast live variants of D (fewer C4 seeds, capped ens4 pool); see the README's runtime section
    "D_fast_c4top3_cap100": Config("D_fast_c4top3_cap100", 10, c4_top=3, blocal_parents=25, ens4_cap=100),
    "D_lite_noC4_cap100": Config("D_lite_noC4_cap100", 10, c4_top=0, blocal_parents=25, ens4_cap=100),
}
A_BIT = 8  # edit_kinds bit of a B_local (curated 1-step product of a spectral parent) route


@dataclass
class Prov:
    formula_key: int
    min_seed_rank: int
    kinds: int = 0
    hops: int = 9
    n_routes: int = 0
    seed_keys: set = field(default_factory=set)


def seeds_used(seeds: Sequence[Seed], formula_keys: Iterable[int], cfg: Config) -> list[Seed]:
    """The seeds that are edited: rank <= K and formula in the blind formulas."""
    fks = {int(f) for f in formula_keys}
    return [s for s in seeds if int(s.rank) <= cfg.k_seeds and int(s.formula_key) in fks]


def assemble_pool(seeds: Sequence[Seed], formula_keys: Iterable[int], edits_of: Callable[[Seed, bool], E.SeedEdits],
                  cfg: Config) -> dict[str, Prov]:
    """SMILES -> provenance over the edited seeds. `edits_of(seed, with_c4)` returns that seed's edits; with_c4 is
    False for seeds ranked below `c4_top`, and then the C4 bit of a cached full edit set is ignored."""
    pool: dict[str, Prov] = {}
    for s in seeds_used(seeds, formula_keys, cfg):
        with_c4 = int(s.rank) <= cfg.c4_top
        se = edits_of(s, with_c4)
        if not se.ok:
            continue
        for smi, bits in se.products.items():
            b = bits if with_c4 else (bits & ~E.KIND_BITS["C4"])
            if not b:
                continue
            p = pool.get(smi)
            if p is None:
                p = pool[smi] = Prov(formula_key=int(s.formula_key), min_seed_rank=int(s.rank))
            p.min_seed_rank = min(p.min_seed_rank, int(s.rank))
            p.kinds |= b
            p.hops = min(p.hops, min(E.KIND_HOPS[k] for k, v in E.KIND_BITS.items() if b & v))
            p.n_routes += sum(1 for v in E.KIND_BITS.values() if b & v)
            p.seed_keys.add(str(s.key))
    return pool


def merge_blocal(pool: Mapping[str, Prov], blocal: Iterable[Mapping[str, Any]]) -> dict[str, Prov]:
    """Union of a seed-edit pool and B_local product rows ({smiles, formula_key, min_parent_rank, n_routes,
    parent_keys}). `min_parent_rank` is then the best rank of a seed or parent that produced the row."""
    out = {k: Prov(v.formula_key, v.min_seed_rank, v.kinds, v.hops, v.n_routes, set(v.seed_keys))
           for k, v in pool.items()}
    for r in blocal:
        smi = str(r["smiles"])
        p = out.get(smi)
        if p is None:
            p = out[smi] = Prov(formula_key=int(r["formula_key"]), min_seed_rank=int(r["min_parent_rank"]))
        p.min_seed_rank = min(p.min_seed_rank, int(r["min_parent_rank"]))
        p.kinds |= A_BIT
        p.hops = min(p.hops, 1)
        p.n_routes += int(r["n_routes"])
        p.seed_keys |= {f"parent:{k}" for k in r["parent_keys"]}
    return out


def cap_order(smiles: str, p: Prov) -> tuple:
    """Pre-order before ens4: more routes first, then the best seed or parent rank, fewer edit steps, SMILES. It reads
    only the pool's provenance, so it is the same function in every condition."""
    return (-int(p.n_routes), int(p.min_seed_rank), int(p.hops), smiles)


def cap_pool(pool: Mapping[str, Prov], n: int) -> dict[str, Prov]:
    """The first `n` products in `cap_order` (the whole pool when n <= 0 or the pool is smaller)."""
    if n <= 0 or len(pool) <= n:
        return dict(pool)
    return dict(sorted(pool.items(), key=lambda kv: cap_order(kv[0], kv[1]))[:n])


def rank_score(ranker_z: float, formula_llr: float, a_w: float, b_w: float) -> float:
    if not (math.isfinite(ranker_z) and math.isfinite(formula_llr)):
        return -math.inf
    return float(a_w * formula_llr + b_w * ranker_z)


def rank_and_filter(pool: Mapping[str, Prov], ranker_z: Mapping[str, float], formula_llr: Mapping[int, float],
                    known: Mapping[int, Iterable[str] | set[str]], seed_keys: Iterable[str], key_fn: Callable[[str], str | None],
                    a_w: float, b_w: float, top_n: int = 25, banned: Iterable[str] = ()) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """The pool's Top-`top_n` rows (best first) and the drop counts. Rows without a finite score are never kept."""
    known_sets = {int(k): (v if isinstance(v, (set, frozenset)) else set(v)) for k, v in known.items()}
    seed_keys = set(seed_keys)
    banned = set(banned)
    scored = []
    for smi, p in pool.items():
        z = float(ranker_z.get(smi, math.nan))
        llr = float(formula_llr.get(int(p.formula_key), math.nan))
        scored.append((-rank_score(z, llr, a_w, b_w), smi, z, llr))
    scored.sort()
    stats = {"pool": len(pool), "no_score": 0, "no_key": 0, "seed_key": 0, "known_key": 0, "banned_key": 0,
             "dup_key": 0, "keys_computed": 0}
    rows: list[dict[str, Any]] = []
    kept: set[str] = set()
    for neg, smi, z, llr in scored:
        if len(rows) >= top_n:
            break
        if not math.isfinite(neg):
            stats["no_score"] += 1
            continue
        k = key_fn(smi)
        stats["keys_computed"] += 1
        p = pool[smi]
        if not k:
            stats["no_key"] += 1
            continue
        if k in seed_keys:
            stats["seed_key"] += 1
            continue
        if k in known_sets.get(int(p.formula_key), ()):
            stats["known_key"] += 1
            continue
        if k in banned:
            stats["banned_key"] += 1
            continue
        if k in kept:
            stats["dup_key"] += 1
            continue
        kept.add(k)
        rows.append({"key": k, "smiles": smi, "formula_key": int(p.formula_key), "rank_score": -neg, "ranker_z": z,
                     "formula_llr": llr, "min_parent_rank": int(p.min_seed_rank), "n_routes": int(p.n_routes),
                     "editor_n_parents": len(p.seed_keys), "edit_hops": int(p.hops), "edit_kinds": int(p.kinds),
                     "seed_keys": ",".join(sorted(p.seed_keys)), "gen_rank": len(rows) + 1})
    stats["kept"] = len(rows)
    return rows, stats
