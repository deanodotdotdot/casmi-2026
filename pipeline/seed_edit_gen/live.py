"""One live query end to end, with per-step timings (the Kaggle path: no precomputed index).

Live inputs are the pipeline's own: the surviving shortlist in its order (seeds), the blind Top-3 formulas with their
LLR, the formula index keys (known keys to strip), the query spectra, and the 4 raw ens4 cosines of the known rows
(for the `ranker_z` scale; production computes them for the shortlist anyway).

On Kaggle the steps batch naturally: generation and key filtering run per query on the CPU workers; ens4 runs once
over the union of all queries' products (`Ens4.cosines` takes many molecules at once). `generate` and `finish` are
those two halves; `run_one` chains them for a single query.
"""
from __future__ import annotations

import time
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from pipeline.seed_edit_gen import edits as E
from pipeline.seed_edit_gen import generator as GEN


def generate(seeds: Sequence[GEN.Seed], formulas: Sequence[tuple[int, float]], cfg: GEN.Config, lib: Any,
             blocal: tuple[Any, list, np.ndarray] | None = None) -> tuple[dict[str, GEN.Prov], dict[str, float]]:
    """The unranked pool of one query. `blocal` = (parents.Pool, query spectra, allowed mask) for B_local configs."""
    t0 = time.perf_counter()
    cache: dict[tuple[str, int, bool], E.SeedEdits] = {}

    def edits_of(s: GEN.Seed, with_c4: bool) -> E.SeedEdits:
        k = (s.smiles, int(s.formula_key), with_c4)
        if k not in cache:
            cache[k] = E.seed_edits(s.smiles, int(s.formula_key), lib, with_c4=with_c4)
        return cache[k]

    fks = [int(fk) for fk, _ in formulas]
    pool = GEN.assemble_pool(seeds, fks, edits_of, cfg)
    t1 = time.perf_counter()
    tim = {"edits_s": t1 - t0, "blocal_s": 0.0}
    if cfg.blocal_parents and blocal is not None:
        from pipeline.seed_edit_gen import parents as PA
        ppool, qspec, allowed = blocal
        prods, _ = PA.blocal_products(ppool, qspec, fks, allowed, n_parents=cfg.blocal_parents)
        rows = [{"smiles": k, "formula_key": v.formula_key, "min_parent_rank": v.min_parent_rank, "n_routes": v.n_routes,
                 "parent_keys": sorted(str(ppool.key[x]) for x in v.parent_pids)} for k, v in prods.items()]
        pool = GEN.merge_blocal(pool, rows)
        tim["blocal_s"] = time.perf_counter() - t1
    pool = GEN.cap_pool(pool, cfg.ens4_cap)
    return pool, tim


def finish(pool: Mapping[str, GEN.Prov], ranker_z: Mapping[str, float], formulas: Sequence[tuple[int, float]],
           known: Mapping[int, set], seed_keys: Iterable[str], key_fn: Callable[[str], str | None], a_w: float,
           b_w: float, top_n: int = 25, banned: Iterable[str] = ()) -> tuple[list[dict], dict]:
    t0 = time.perf_counter()
    rows, st = GEN.rank_and_filter(pool, ranker_z, {int(fk): float(v) for fk, v in formulas}, known, seed_keys, key_fn,
                                   a_w, b_w, top_n=top_n, banned=banned)
    st["keys_s"] = time.perf_counter() - t0
    return rows, st


def run_one(seeds, formulas, known, cfg, lib, scorer, spectra_q: dict, rk_stats_q: Mapping[str, Any],
            key_fn, a_w: float, b_w: float, top_n: int = 25, banned: Iterable[str] = (), blocal=None,
            processes: int = 1) -> tuple[list[dict], dict]:
    """Generation, ens4 and key filtering of one query (spectra_q: `read_spectra` of this one molecule)."""
    from pipeline.seed_edit_gen import ens4 as ENS
    pool, tim = generate(seeds, formulas, cfg, lib, blocal)
    t0 = time.perf_counter()
    smis = sorted(pool)
    cos = scorer.cosines(np.zeros(len(smis), np.int64), smis, spectra_q, 1, processes=processes)
    rz = dict(zip(smis, ENS.ranker_z(cos, np.zeros(len(smis), np.int64), [rk_stats_q]).tolist()))
    tim["ens4_s"] = time.perf_counter() - t0
    rows, st = finish(pool, rz, formulas, known, {s.key for s in seeds}, key_fn, a_w, b_w, top_n, banned)
    st.update(tim)
    return rows, st
