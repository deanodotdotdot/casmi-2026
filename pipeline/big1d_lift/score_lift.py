"""Local CPU RDKit post-processor, paired scorer, comparator vs best_val_ce, and Round-0 seed exporter (0.0 CU).

Fixes applied for pre-GPU audit:
  - Enforces zero `cluster_is_sealed` queries in both eval pack and `best_val_ce` paired comparison.
  - Loads and applies both `protected_keys` (`identity.load_protected()`) and per-query 4-way `excluded_keys`
    before BOTH ranking (`comp_key_rank`) and Round-0 seed export (`export_round0_seeds`), reporting real measured
    rejection counts and `RemoteReadGuard` counters.
  - Fixes `comp_key_rank` tautomer deduplication so every element-graph group lazily computes and tracks the first
    candidate's competition key on collision (e.g. `CC(=O)C`, `C=C(O)C`, `CCC=O` with truth `CCC=O` -> rank 2).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.big1d_lift import common as C  # noqa: E402
from pipeline.evaluation.boardsim_ac_data import cluster_is_sealed  # noqa: E402
from pipeline.formula_to_isomer.structures import competition_key as _repo_competition_key  # noqa: E402

SCHEMA = "w16_o6_big1d_lift_score/v2"
STATUS_OK, STATUS_PARSE, STATUS_FORMULA, STATUS_INCHI = 0, 1, 2, 3
CAND_COLS = (
    "query_id", "formula", "arm", "cand_idx", "ik14", "smiles", "n_draws",
    "n_spellings", "logp_lse", "logp_best", "logq_best", "first_draw",
)
KS = (1, 10, 25, 50, 100, 500)
FORMULA_PENALTY = 1.0
CLOSE_T = 0.60
PRIMARY_REGIME = "tier3b"
PRIMARY_ARM = "t1.0"
BLIND_ARM = "blind_t1.0"
INF = float("inf")


# --------------------------------------------------------------------------------------------- RDKit post-processing


def canon_one(smiles: str, target_formula: str) -> tuple[int, str, str]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    RDLogger.DisableLog("rdApp.*")
    if not smiles:
        return STATUS_PARSE, "", ""
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return STATUS_PARSE, "", ""
    if CalcMolFormula(m) != target_formula:
        return STATUS_FORMULA, "", ""
    Chem.RemoveStereochemistry(m)
    can = Chem.MolToSmiles(m, isomericSmiles=False)
    try:
        ik = Chem.MolToInchiKey(m)[:14]
    except Exception:
        ik = ""
    if not ik:
        return STATUS_INCHI, can, ""
    return STATUS_OK, can, ik


def process_raw_rows_batch(rows: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Worker unit: convert raw SMILES rows into (cand_rows, draw_rows) with a shared spelling cache."""
    cache: dict[tuple[str, str], tuple[int, str, str]] = {}
    cand_out: list[dict[str, Any]] = []
    draw_out: list[dict[str, Any]] = []
    for r in rows:
        qid = int(r["query_id"])
        formula = str(r["formula"])
        arm = str(r["arm"])
        spellings = list(r["spellings"])
        ds = np.asarray(r["draw_spell"], np.int64)
        logp = np.asarray(r["spell_logp"], np.float64)
        logq = np.asarray(r["spell_logq"], np.float64)
        ntok = np.asarray(r["spell_ntok"], np.int16)
        n_draws = int(r["n_draws"])
        n_sp = len(spellings)
        status = np.zeros(n_sp, np.int8)
        cand_of = np.full(n_sp, -1, np.int32)
        cands: dict[str, dict[str, Any]] = {}
        order: list[str] = []
        counts = np.bincount(ds[ds >= 0], minlength=n_sp) if n_sp else np.zeros(0, np.int64)
        first = np.full(n_sp, -1, np.int64)
        if len(ds):
            valid = np.flatnonzero(ds >= 0)
            u, idx = np.unique(ds[valid], return_index=True)
            first[u] = valid[idx]
        for i, smi in enumerate(spellings):
            key = (smi, formula)
            hit = cache.get(key)
            if hit is None:
                hit = canon_one(smi, formula)
                cache[key] = hit
            st, can, ik = hit
            status[i] = st
            if st != STATUS_OK:
                continue
            c = cands.get(ik)
            if c is None:
                c = {
                    "pos": len(order),
                    "smiles": can,
                    "lps": [],
                    "n_draws": 0,
                    "first_draw": int(first[i]),
                    "logq_best": float(logq[i]),
                }
                cands[ik] = c
                order.append(ik)
            c["lps"].append(float(logp[i]))
            c["n_draws"] += int(counts[i])
            if first[i] >= 0 and (c["first_draw"] < 0 or first[i] < c["first_draw"]):
                c["first_draw"] = int(first[i])
            c["logq_best"] = max(c["logq_best"], float(logq[i]))
            cand_of[i] = c["pos"]
        for ci, ik in enumerate(order):
            c = cands[ik]
            a = np.asarray(c["lps"], np.float64)
            cand_out.append(
                {
                    "query_id": qid,
                    "formula": formula,
                    "arm": arm,
                    "cand_idx": ci,
                    "ik14": ik,
                    "smiles": c["smiles"],
                    "n_draws": int(c["n_draws"]),
                    "n_spellings": int(len(a)),
                    "logp_lse": float(np.logaddexp.reduce(a)),
                    "logp_best": float(a.max()),
                    "logq_best": float(c["logq_best"]),
                    "first_draw": int(c["first_draw"]),
                }
            )
        spell_cand = np.where(status == STATUS_OK, cand_of, -1).astype(np.int32)
        draw_out.append(
            {
                "query_id": qid,
                "formula": formula,
                "arm": arm,
                "n_draws": n_draws,
                "n_dead": int((ds < 0).sum()),
                "n_spellings": n_sp,
                "n_parse_fail": int((status == STATUS_PARSE).sum()),
                "n_formula_mismatch": int((status == STATUS_FORMULA).sum()),
                "draw_spell": ds.astype(np.int32).tolist(),
                "spell_cand": spell_cand.tolist(),
                "spell_status": status.astype(np.int8).tolist(),
                "spell_logp": logp.astype(np.float32).tolist(),
                "spell_logq": logq.astype(np.float32).tolist(),
                "spell_ntok": ntok.tolist(),
            }
        )
    return cand_out, draw_out


def element_graph(smiles: str) -> str | None:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolHash

    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if m is None:
        return None
    try:
        Chem.RemoveStereochemistry(m)
        return rdMolHash.MolHash(m, rdMolHash.HashFunction.ElementGraph)
    except Exception:
        return None


def _elem_graph_batch_worker(smis: list[str]) -> list[tuple[str, str | None]]:
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    return [(s, element_graph(s)) for s in smis]


def _comp_key_batch_worker(smis: list[str]) -> list[tuple[str, str | None]]:
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    return [(s, _repo_competition_key(s)) for s in smis]


class CompKeyCache:
    def __init__(self):
        self.ck: dict[str, str | None] = {}
        self.eg: dict[str, str | None] = {}
        self.n_ck = 0
        self.n_eg = 0

    def warm_graph(self, smiles_iter: Sequence[str], *, workers: int = 4) -> None:
        """Pre-populate fast element_graph in parallel across <= 6 spawned workers."""
        todo = sorted({str(s) for s in smiles_iter if s and str(s) not in self.eg})
        if not todo:
            return
        w = max(1, min(int(workers), C.MAX_CPU_WORKERS))
        if w <= 1 or len(todo) < 256:
            for s in todo:
                self.eg[s] = element_graph(s)
                self.n_eg += 1
            return
        chunk_sz = max(256, min(10000, len(todo) // (w * 6) + 1))
        batches = [todo[i : i + chunk_sz] for i in range(0, len(todo), chunk_sz)]
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=w, mp_context=mp.get_context("spawn")) as pool:
            for res in pool.map(_elem_graph_batch_worker, batches):
                for s, eg in res:
                    self.eg[s] = eg
                    self.n_eg += 1
        C.log(f"CompKeyCache.warm_graph: {len(todo):,} SMILES in {time.time() - t0:.1f}s")

    def warm_comp(self, smiles_iter: Sequence[str], *, workers: int = 4) -> None:
        """Pre-populate competition_key in parallel across <= 6 spawned workers."""
        todo = sorted({str(s) for s in smiles_iter if s and str(s) not in self.ck})
        if not todo:
            return
        w = max(1, min(int(workers), C.MAX_CPU_WORKERS))
        if w <= 1 or len(todo) < 64:
            for s in todo:
                self.ck[s] = _repo_competition_key(s)
                self.n_ck += 1
            return
        chunk_sz = max(64, min(2000, len(todo) // (w * 8) + 1))
        batches = [todo[i : i + chunk_sz] for i in range(0, len(todo), chunk_sz)]
        done = 0
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=w, mp_context=mp.get_context("spawn")) as pool:
            for res in pool.map(_comp_key_batch_worker, batches):
                for s, ck in res:
                    self.ck[s] = ck
                    self.n_ck += 1
                done += len(res)
                if done == len(todo) or done % max(1, (len(todo) // 5)) < len(res):
                    C.log(f"CompKeyCache.warm_comp: {done:,}/{len(todo):,} ({time.time() - t0:.1f}s)")

    def comp(self, smiles: str) -> str | None:
        if smiles not in self.ck:
            self.ck[smiles] = _repo_competition_key(smiles)
            self.n_ck += 1
        return self.ck[smiles]

    def graph(self, smiles: str) -> str | None:
        if smiles not in self.eg:
            self.eg[smiles] = element_graph(smiles)
            self.n_eg += 1
        return self.eg[smiles]


# --------------------------------------------------------------------------------------------- Loading outputs


def load_gen_outputs(
    gen_dir: Path,
    *,
    workers: int = 4,
    query_filter: set[int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load either raw (`c*_raw.parquet`) or pre-processed (`c*_cands.parquet`/`c*_draws.parquet`) chunks."""
    gen_dir = Path(gen_dir)
    timing = json.loads((gen_dir / "timing.json").read_text(encoding="utf-8"))
    chunks_dir = gen_dir / "chunks"
    chunk_ids = list(timing.get("chunks", []))
    if not chunk_ids:
        return pd.DataFrame(columns=list(CAND_COLS)), pd.DataFrame(), timing

    first_raw = chunks_dir / f"c{chunk_ids[0]:05d}_raw.parquet"
    if first_raw.is_file():
        raw_frames = [pd.read_parquet(chunks_dir / f"c{ci:05d}_raw.parquet") for ci in chunk_ids]
        raw_df = pd.concat(raw_frames, ignore_index=True)
        if query_filter is not None:
            raw_df = raw_df[raw_df["query_id"].isin(query_filter)].reset_index(drop=True)
        records = raw_df.to_dict(orient="records")
        w = max(1, min(int(workers), C.MAX_CPU_WORKERS))
        if w > 1 and len(records) >= 4:
            parts = [records[i::w] for i in range(w) if records[i::w]]
            with ProcessPoolExecutor(max_workers=len(parts), mp_context=mp.get_context("spawn")) as pool:
                res = list(pool.map(process_raw_rows_batch, parts))
            cands = [row for c_part, _ in res for row in c_part]
            draws = [row for _, d_part in res for row in d_part]
        else:
            cands, draws = process_raw_rows_batch(records)
        return pd.DataFrame(cands, columns=list(CAND_COLS)), pd.DataFrame(draws), timing

    c_frames, d_frames = [], []
    for ci in chunk_ids:
        cf = pd.read_parquet(chunks_dir / f"c{ci:05d}_cands.parquet")
        df = pd.read_parquet(chunks_dir / f"c{ci:05d}_draws.parquet")
        if query_filter is not None:
            cf = cf[cf["query_id"].isin(query_filter)]
            df = df[df["query_id"].isin(query_filter)]
        if len(cf):
            c_frames.append(cf)
        if len(df):
            d_frames.append(df)
    cdf = pd.concat(c_frames, ignore_index=True) if c_frames else pd.DataFrame(columns=list(CAND_COLS))
    ddf = pd.concat(d_frames, ignore_index=True) if d_frames else pd.DataFrame()
    return cdf, ddf, timing


# --------------------------------------------------------------------------------------------- List building & ranking


def build_query_lists(
    cands_df: pd.DataFrame,
    draws_df: pd.DataFrame,
    pack_rows: pd.DataFrame,
    *,
    regime: str = PRIMARY_REGIME,
    arm: str = PRIMARY_ARM,
    n_prefix: int | None = None,
    formulas: int = 3,
    formula_penalty: float = FORMULA_PENALTY,
) -> dict[int, list[dict[str, Any]]]:
    """Build per-query ranked candidate lists (by `gen` importance-sampling score) for (regime, arm)."""
    sub_rows = pack_rows[pack_rows["regime"] == regime]
    formula_ranks_by_q: dict[int, list[tuple[str, int]]] = {}
    for r in sub_rows.itertuples(index=False):
        fl = list(r.blind_formulas)[:formulas]
        formula_ranks_by_q[int(r.query_id)] = [(str(f), i + 1) for i, f in enumerate(fl)]

    c_arm = cands_df[cands_df["arm"] == arm] if len(cands_df) else cands_df
    d_arm = draws_df[draws_df["arm"] == arm] if len(draws_df) else draws_df

    c_by_qf: dict[tuple[int, str], dict[int, dict[str, Any]]] = {}
    for r in c_arm.itertuples(index=False):
        c_by_qf.setdefault((int(r.query_id), str(r.formula)), {})[int(r.cand_idx)] = {
            "ik14": str(r.ik14),
            "smiles": str(r.smiles),
            "logp_lse": float(r.logp_lse),
            "n_draws": int(r.n_draws),
        }

    d_by_qf: dict[tuple[int, str], Any] = {}
    for r in d_arm.itertuples(index=False):
        d_by_qf[(int(r.query_id), str(r.formula))] = r

    qids = sorted({int(q) for q in d_arm["query_id"].unique()}) if len(d_arm) else []
    out: dict[int, list[dict[str, Any]]] = {}
    for qid in qids:
        best_by_ik: dict[str, dict[str, Any]] = {}
        for formula, frank in formula_ranks_by_q.get(qid, []):
            dr = d_by_qf.get((qid, formula))
            cmap = c_by_qf.get((qid, formula), {})
            if dr is None or not cmap:
                continue
            ds = np.asarray(dr.draw_spell, np.int64)
            n_use = int(dr.n_draws) if n_prefix is None else min(int(n_prefix), len(ds))
            ds = ds[:n_use]
            sc = np.asarray(dr.spell_cand, np.int64)
            lp = np.asarray(dr.spell_logp, np.float64)
            lq = np.asarray(dr.spell_logq, np.float64)
            pen = formula_penalty * (frank - 1)

            acc_w: dict[int, list[float]] = {}
            acc_n: dict[int, int] = {}
            for sp in ds:
                if sp < 0:
                    continue
                ci = int(sc[sp])
                if ci < 0:
                    continue
                acc_w.setdefault(ci, []).append(float(lp[sp] - lq[sp]))
                acc_n[ci] = acc_n.get(ci, 0) + 1

            log_n = math.log(max(1, n_use))
            for ci, ws in acc_w.items():
                info = cmap.get(ci)
                if info is None:
                    continue
                gen_score = float(np.logaddexp.reduce(np.asarray(ws, np.float64)) - log_n - pen)
                lse_score = float(info["logp_lse"] - pen)
                ik = info["ik14"]
                prev = best_by_ik.get(ik)
                if prev is None or gen_score > prev["gen_score"]:
                    best_by_ik[ik] = {
                        "query_id": qid,
                        "formula": formula,
                        "formula_rank": frank,
                        "ik14": ik,
                        "smiles": info["smiles"],
                        "gen_score": gen_score,
                        "logp_lse": lse_score,
                        "n_draws": int(acc_n[ci]),
                    }
        ranked = sorted(best_by_ik.values(), key=lambda x: (-x["gen_score"], -x["logp_lse"], x["ik14"]))
        out[qid] = ranked
    return out


def comp_key_rank(
    cands: Sequence[dict[str, Any]],
    truth_smiles: str,
    cache: CompKeyCache,
    *,
    protected_keys: set[str] | frozenset[str] | None = None,
    excluded_keys: set[str] | frozenset[str] | None = None,
    rejection_stats: dict[str, int] | None = None,
) -> tuple[float, float]:
    """Return (rank_comp_key, rank_comp_key) 1-indexed, or (INF, INF) if not found.

    Applies `protected_keys` and per-query `excluded_keys` before ranking and deduplicates tautomers
    exact-by-`competition_key` (fixing the first-occurrence element-graph collision bug).
    """
    t_eg = cache.graph(truth_smiles)
    t_ck = cache.comp(truth_smiles)
    if t_ck is None:
        return INF, INF

    prot = protected_keys or set()
    excl = excluded_keys or set()

    # Exact mathematical prefilter: if NO candidate shares truth's element_graph (or none matches t_ck),
    # the answer cannot be present (tautomerization preserves heavy-atom connectivity), so rank is INF.
    hit_idx = -1
    for i, c in enumerate(cands):
        smi = c["smiles"]
        if cache.graph(smi) == t_eg:
            ck = cache.comp(smi)
            if ck == t_ck:
                if ck in prot:
                    if rejection_stats is not None:
                        rejection_stats["protected_rejected"] = rejection_stats.get("protected_rejected", 0) + 1
                    continue
                if ck in excl:
                    if rejection_stats is not None:
                        rejection_stats["excluded_rejected"] = rejection_stats.get("excluded_rejected", 0) + 1
                    continue
                hit_idx = i
                break
    if hit_idx < 0:
        return INF, INF

    if prot or excl:
        seen_ck: set[str] = set()
        rank = 0
        for c in cands[: hit_idx + 1]:
            smi = c["smiles"]
            ck = cache.comp(smi)
            if not ck:
                continue
            if ck in prot:
                if rejection_stats is not None:
                    rejection_stats["protected_rejected"] = rejection_stats.get("protected_rejected", 0) + 1
                continue
            if ck in excl:
                if rejection_stats is not None:
                    rejection_stats["excluded_rejected"] = rejection_stats.get("excluded_rejected", 0) + 1
                continue
            if ck in seen_ck:
                continue
            seen_ck.add(ck)
            rank += 1
            if ck == t_ck:
                return float(rank), float(rank)
        return INF, INF

    # Exact fast prefilter when no exclusion sets are active: track first SMILES per element_graph
    # and lazily compute its competition_key upon the first element_graph collision.
    first_smi_by_eg: dict[str, str] = {}
    seen_ck_by_eg: dict[str, set[str]] = {}
    rank = 0
    for c in cands:
        smi = c["smiles"]
        eg = cache.graph(smi)
        if eg is None:
            continue
        if eg == t_eg:
            ck = cache.comp(smi)
            bucket = seen_ck_by_eg.setdefault(eg, set())
            key = ck or smi
            if key in bucket:
                continue
            bucket.add(key)
            rank += 1
            if ck == t_ck:
                return float(rank), float(rank)
        else:
            if eg not in first_smi_by_eg:
                first_smi_by_eg[eg] = smi
                rank += 1
            else:
                if eg not in seen_ck_by_eg:
                    first_smi = first_smi_by_eg[eg]
                    first_ck = cache.comp(first_smi)
                    seen_ck_by_eg[eg] = {first_ck or first_smi}
                ck = cache.comp(smi)
                key = ck or smi
                if key in seen_ck_by_eg[eg]:
                    continue
                seen_ck_by_eg[eg].add(key)
                rank += 1
    return INF, INF


def hit_at_k_metrics(ranks: Sequence[float]) -> dict[str, Any]:
    arr = np.asarray(ranks, np.float64)
    n = int(len(arr))
    if n == 0:
        return {"n": 0, **{f"hit@{k}": 0.0 for k in KS}, "hit@all": 0.0, "n_hit_all": 0}
    out: dict[str, Any] = {"n": n}
    for k in KS:
        out[f"hit@{k}"] = round(float(np.mean(arr <= k)), 6)
    out["hit@all"] = round(float(np.mean(np.isfinite(arr))), 6)
    out["n_hit_all"] = int(np.sum(np.isfinite(arr)))
    return out


def cluster_bootstrap_diff(
    a_hits: np.ndarray,
    b_hits: np.ndarray,
    clusters: Sequence[str],
    *,
    n_boot: int = 2000,
    seed: int = 20261210,
) -> dict[str, Any]:
    """Paired cluster-bootstrap mean(a_hits - b_hits) with 95% CI."""
    n = len(a_hits)
    if n == 0:
        return {"n": 0, "diff": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "n_a": 0, "n_b": 0, "a_only": 0, "b_only": 0}
    diff_obs = float(np.mean(a_hits - b_hits))
    cl_to_idx: dict[str, list[int]] = {}
    for i, c in enumerate(clusters):
        cl_to_idx.setdefault(str(c), []).append(i)
    cl_keys = list(cl_to_idx.keys())
    n_cl = len(cl_keys)
    cl_diffs = np.asarray([np.sum(a_hits[cl_to_idx[k]] - b_hits[cl_to_idx[k]]) for k in cl_keys], np.float64)
    cl_sizes = np.asarray([len(cl_to_idx[k]) for k in cl_keys], np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_cl, size=(n_boot, n_cl))
    boot = cl_diffs[idx].sum(axis=1) / np.maximum(1.0, cl_sizes[idx].sum(axis=1))
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "n": int(n),
        "n_clusters": int(n_cl),
        "rate_a": round(float(np.mean(a_hits)), 6),
        "rate_b": round(float(np.mean(b_hits)), 6),
        "diff": round(diff_obs, 6),
        "ci95_lo": round(float(lo), 6),
        "ci95_hi": round(float(hi), 6),
        "n_a": int(np.sum(a_hits > 0)),
        "n_b": int(np.sum(b_hits > 0)),
        "a_only": int(np.sum((a_hits > 0) & (b_hits == 0))),
        "b_only": int(np.sum((b_hits > 0) & (a_hits == 0))),
        "union_n": int(np.sum((a_hits > 0) | (b_hits > 0))),
        "union_rate": round(float(np.mean((a_hits > 0) | (b_hits > 0))), 6),
    }


def export_round0_seeds(
    lists_by_q: Mapping[int, Sequence[dict[str, Any]]],
    out_path: Path,
    *,
    max_per_query: int = 128,
    source_tag: str = "seed:big1d_v3_lift",
    protected_keys: set[str] | frozenset[str] | None = None,
    excluded_keys_by_q: Mapping[int, set[str] | frozenset[str]] | None = None,
    covered_excluded_qids: set[int] | frozenset[int] | None = None,
    cache: CompKeyCache | None = None,
) -> dict[str, Any]:
    """Export deduplicated valid exact-formula candidates as Round-0 scaffold seeds, enforcing protected & excluded keys."""
    ck_cache = CompKeyCache() if cache is None else cache
    prot = set(protected_keys) if protected_keys is not None else C.load_protected_keys()
    if excluded_keys_by_q is None:
        excl_map, cov = C.load_excluded_keys()
    else:
        excl_map = excluded_keys_by_q
        cov = set(covered_excluded_qids) if covered_excluded_qids is not None else set(excl_map.keys())

    missing_cov = [int(q) for q in sorted(lists_by_q) if int(q) not in cov]
    if missing_cov:
        raise ValueError(
            f"Missing 4-way excluded_keys coverage for {len(missing_cov)} exported queries: {missing_cov[:10]}"
        )

    rows: list[dict[str, Any]] = []
    n_stereo_dropped = 0
    n_protected_rejected = 0
    n_excluded_rejected = 0
    n_duplicates_dropped = 0
    for qid in sorted(lists_by_q):
        seen_ck: set[str] = set()
        q_excl = excl_map.get(int(qid), set())
        rank = 0
        for c in lists_by_q[qid]:
            smi = str(c["smiles"])
            if any(tok in smi for tok in ("@", "/", "\\")):
                n_stereo_dropped += 1
                continue
            ck = ck_cache.comp(smi)
            if not ck:
                continue
            if ck in prot:
                n_protected_rejected += 1
                continue
            if ck in q_excl:
                n_excluded_rejected += 1
                continue
            if ck in seen_ck:
                n_duplicates_dropped += 1
                continue
            seen_ck.add(ck)
            rank += 1
            rows.append(
                {
                    "query_id": int(qid),
                    "formula": str(c["formula"]),
                    "formula_rank": int(c["formula_rank"]),
                    "smiles": smi,
                    "ik14": str(c["ik14"]),
                    "competition_key": ck,
                    "gen_score": float(c["gen_score"]),
                    "logp_lse": float(c["logp_lse"]),
                    "n_draws": int(c["n_draws"]),
                    "rank_in_query": rank,
                    "source": source_tag,
                }
            )
            if rank >= max_per_query:
                break
    df = pd.DataFrame(rows)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return {
        "path": str(out_path),
        "n_queries": int(df["query_id"].nunique()) if len(df) else 0,
        "n_seeds": int(len(df)),
        "mean_seeds_per_query": round(float(len(df) / max(1, df["query_id"].nunique())), 2) if len(df) else 0.0,
        "n_stereo_dropped": n_stereo_dropped,
        "n_protected_rejected": n_protected_rejected,
        "n_excluded_rejected": n_excluded_rejected,
        "n_duplicates_dropped": n_duplicates_dropped,
        "protected_keys_applied": len(prot),
        "excluded_queries_applied": len(excl_map),
        "source_tag": source_tag,
        "sha256": C.sha256_file(out_path),
    }


def score_run(
    *,
    lift_gen_dir: Path,
    eval_pack_dir: Path = C.EVAL_PACK_DEFAULT,
    eval_truth_path: Path = C.EVAL_TRUTH_DEFAULT,
    ce_gen_dir: Path | None = C.CE_GEN_DIR_DEFAULT,
    w1a_cohort_path: Path | None = C.W1A_COHORT_DEFAULT,
    w1a_analysis_path: Path | None = C.W1A_ANALYSIS_DEFAULT,
    excluded_keys_path: Path = C.EXCLUDED_KEYS_DEFAULT,
    workers: int = 4,
    export_seeds_out: Path | None = None,
    max_seeds_per_query: int = 128,
) -> dict[str, Any]:
    t0 = time.time()
    C.set_cpu_limits(workers)

    guard = C.RemoteReadGuard()
    guard.check(lift_gen_dir)
    guard.check(eval_pack_dir)
    if ce_gen_dir is not None:
        guard.check(ce_gen_dir)

    pack_q = pd.read_parquet(Path(eval_pack_dir) / "queries.parquet")
    pack_r = pd.read_parquet(Path(eval_pack_dir) / "rows.parquet")

    # Enforce zero `cluster_is_sealed` queries in the eval pack
    sealed_mask = pack_q["cluster_id"].astype(str).map(cluster_is_sealed)
    n_sealed_in_pack = int(sealed_mask.sum())
    if n_sealed_in_pack > 0:
        raise ValueError(f"Eval pack {eval_pack_dir} contains {n_sealed_in_pack} sealed clusters; expected 0")
    nonsealed_qids = set(int(q) for q in pack_q["query_id"].tolist())

    truth = pd.read_parquet(eval_truth_path)
    meta = pack_q.merge(
        truth[["query_id", "truth_ik14", "truth_formula", "truth_smiles", "max_pool_t_tier3b"]],
        on="query_id",
        how="inner",
    )
    meta_by_q = {int(r.query_id): r for r in meta.itertuples(index=False)}

    # Load protected keys (`identity.load_protected()`) and fail-closed 4-way per-query `excluded_keys`
    protected_keys = C.load_protected_keys()
    excluded_keys_by_q, covered_excluded_qids = C.load_excluded_keys(excluded_keys_path)
    missing_excl = sorted(nonsealed_qids - covered_excluded_qids)
    if missing_excl:
        raise ValueError(
            f"4-way excluded_keys ({excluded_keys_path}) missing coverage for {len(missing_excl)}/{len(nonsealed_qids)} "
            f"non-sealed queries (e.g. {missing_excl[:10]})"
        )

    # W1-A 124 Class 3B cohort & 85 remaining misses (intersected with non-sealed pack)
    w1a_124_qids: set[int] = set()
    w1a_rescued_qids: set[int] = set()
    if w1a_cohort_path and Path(w1a_cohort_path).is_file():
        w1a_df = pd.read_parquet(w1a_cohort_path)
        w1a_124_qids = {int(q) for q in w1a_df["query_id"].unique()} & nonsealed_qids
    if w1a_analysis_path and Path(w1a_analysis_path).is_file():
        w1a_an = json.loads(Path(w1a_analysis_path).read_text(encoding="utf-8"))
        w1a_rescued_qids = {int(d["query_id"]) for d in w1a_an.get("rescue_details", [])}
    w1a_85_miss_qids = w1a_124_qids - w1a_rescued_qids

    lift_cands, lift_draws, lift_timing = load_gen_outputs(lift_gen_dir, workers=workers, query_filter=nonsealed_qids)
    lift_qids = sorted({int(q) for q in lift_draws["query_id"].unique()}) if len(lift_draws) else []
    lift_t1 = build_query_lists(lift_cands, lift_draws, pack_r, regime=PRIMARY_REGIME, arm=PRIMARY_ARM)
    lift_blind = build_query_lists(lift_cands, lift_draws, pack_r, regime=PRIMARY_REGIME, arm=BLIND_ARM)

    # Preload CE baseline if present so we warm competition_key ONCE in parallel across all unique SMILES
    ce_t1: dict[int, list[dict[str, Any]]] = {}
    ce_timing: dict[str, Any] = {}
    if ce_gen_dir and (Path(ce_gen_dir) / "timing.json").is_file():
        ce_filter = set(lift_t1) & nonsealed_qids
        ce_cands, ce_draws, ce_timing = load_gen_outputs(Path(ce_gen_dir), workers=workers, query_filter=ce_filter)
        ce_t1 = build_query_lists(ce_cands, ce_draws, pack_r, regime=PRIMARY_REGIME, arm=PRIMARY_ARM)

    cache = CompKeyCache()
    all_smis: set[str] = {str(meta_by_q[q].truth_smiles) for q in lift_qids}
    for lst in list(lift_t1.values()) + list(lift_blind.values()) + list(ce_t1.values()):
        for c in lst:
            all_smis.add(str(c["smiles"]))
    # 1. Fast parallel element_graph over all unique SMILES (~15s for 1.7M SMILES)
    cache.warm_graph(sorted(all_smis), workers=workers)

    # 2. Exact parallel competition_key ONLY for:
    #    - all truth SMILES,
    #    - candidates whose element_graph matches their query's truth element_graph (and prefixes up to hit),
    #    - top `max_seeds_per_query * 2` lift_t1 candidates per query for Round-0 seed export.
    ck_needed: set[str] = {str(meta_by_q[q].truth_smiles) for q in lift_qids}
    for mapping in (lift_t1, lift_blind, ce_t1):
        for qid, lst in mapping.items():
            t_eg = cache.graph(str(meta_by_q[qid].truth_smiles))
            hit_pos = -1
            for i, c in enumerate(lst):
                if cache.graph(str(c["smiles"])) == t_eg:
                    hit_pos = i
            if hit_pos >= 0:
                for c in lst[: hit_pos + 1]:
                    ck_needed.add(str(c["smiles"]))
    if export_seeds_out is not None:
        seed_cap = max(int(max_seeds_per_query) * 2, 160)
        for lst in lift_t1.values():
            for c in lst[:seed_cap]:
                ck_needed.add(str(c["smiles"]))
    cache.warm_comp(sorted(ck_needed), workers=workers)

    rank_rej_lift: dict[str, int] = {"protected_rejected": 0, "excluded_rejected": 0}
    rank_rej_blind: dict[str, int] = {"protected_rejected": 0, "excluded_rejected": 0}
    lift_ranks: dict[int, float] = {}
    blind_ranks: dict[int, float] = {}
    for qid in lift_t1:
        m = meta_by_q[qid]
        r_ck, _ = comp_key_rank(
            lift_t1[qid],
            str(m.truth_smiles),
            cache,
            protected_keys=protected_keys,
            excluded_keys=excluded_keys_by_q.get(qid),
            rejection_stats=rank_rej_lift,
        )
        lift_ranks[qid] = r_ck
    for qid in lift_blind:
        m = meta_by_q[qid]
        r_ck, _ = comp_key_rank(
            lift_blind[qid],
            str(m.truth_smiles),
            cache,
            protected_keys=protected_keys,
            excluded_keys=excluded_keys_by_q.get(qid),
            rejection_stats=rank_rej_blind,
        )
        blind_ranks[qid] = r_ck

    def slice_qids(name: str, pool: Sequence[int]) -> list[int]:
        out = []
        for q in pool:
            m = meta_by_q[q]
            if name == "all_sampled":
                out.append(q)
            elif name == "enveda_natural_products" and str(m.dataset) == "enveda_natural_products":
                out.append(q)
            elif name == "timsbench_plant_standards" and str(m.dataset) == "timsbench_plant_standards":
                out.append(q)
            elif name == "boardsim_ac_dev_2_3" and bool(m.in_dev_2_3):
                out.append(q)
            elif name == "boardsim_t_lt_060" and bool(m.in_dev_2_3) and float(m.max_pool_t_tier3b) < CLOSE_T:
                out.append(q)
            elif name == "w1a_124_cohort" and q in w1a_124_qids:
                out.append(q)
            elif name == "w1a_85_misses" and q in w1a_85_miss_qids:
                out.append(q)
        return out

    slice_names = (
        "all_sampled",
        "enveda_natural_products",
        "timsbench_plant_standards",
        "boardsim_ac_dev_2_3",
        "boardsim_t_lt_060",
        "w1a_124_cohort",
        "w1a_85_misses",
    )
    lift_slices = {sn: hit_at_k_metrics([lift_ranks[q] for q in slice_qids(sn, sorted(lift_ranks))]) for sn in slice_names}

    # Spectrum-lift proof (t1.0 vs blind_t1.0)
    both_blind = sorted(set(lift_ranks) & set(blind_ranks))
    spectrum_lift: dict[str, Any] = {"n_paired": len(both_blind)}
    for k_label, k_val in (("hit@25", 25.0), ("hit@100", 100.0), ("hit@all", INF)):
        a = np.asarray([1.0 if (lift_ranks[q] <= k_val if math.isfinite(k_val) else math.isfinite(lift_ranks[q])) else 0.0 for q in both_blind])
        b = np.asarray([1.0 if (blind_ranks[q] <= k_val if math.isfinite(k_val) else math.isfinite(blind_ranks[q])) else 0.0 for q in both_blind])
        cl = [str(meta_by_q[q].cluster_id) for q in both_blind]
        spectrum_lift[k_label] = cluster_bootstrap_diff(a, b, cl)

    # Paired comparison vs best_val_ce__shipped_top3 (strictly non-sealed overlap)
    paired_vs_ce: dict[str, Any] = {"available": False}
    rank_rej_ce: dict[str, int] = {"protected_rejected": 0, "excluded_rejected": 0}
    if ce_t1:
        ce_ranks: dict[int, float] = {}
        for qid in ce_t1:
            m = meta_by_q[qid]
            r_ck, _ = comp_key_rank(
                ce_t1[qid],
                str(m.truth_smiles),
                cache,
                protected_keys=protected_keys,
                excluded_keys=excluded_keys_by_q.get(qid),
                rejection_stats=rank_rej_ce,
            )
            ce_ranks[qid] = r_ck
        common_q = sorted(set(lift_ranks) & set(ce_ranks) & nonsealed_qids)
        per_slice_cmp: dict[str, Any] = {}
        for sn in slice_names:
            sq = slice_qids(sn, common_q)
            cl = [str(meta_by_q[q].cluster_id) for q in sq]
            per_k = {}
            for k_label, k_val in (("hit@25", 25.0), ("hit@100", 100.0), ("hit@all", INF)):
                a = np.asarray([1.0 if (lift_ranks[q] <= k_val if math.isfinite(k_val) else math.isfinite(lift_ranks[q])) else 0.0 for q in sq])
                b = np.asarray([1.0 if (ce_ranks[q] <= k_val if math.isfinite(k_val) else math.isfinite(ce_ranks[q])) else 0.0 for q in sq])
                per_k[k_label] = cluster_bootstrap_diff(a, b, cl)
            per_slice_cmp[sn] = per_k
        lift_only_qids = [q for q in common_q if math.isfinite(lift_ranks[q]) and not math.isfinite(ce_ranks[q])]
        ce_only_qids = [q for q in common_q if math.isfinite(ce_ranks[q]) and not math.isfinite(lift_ranks[q])]
        paired_vs_ce = {
            "available": True,
            "ce_gen_dir": str(ce_gen_dir),
            "ce_ckpt_step": int(ce_timing.get("ckpt_step", -1)),
            "n_paired_queries": len(common_q),
            "nonsealed_only": True,
            "slices": per_slice_cmp,
            "lift_only_hit_qids": lift_only_qids,
            "ce_only_hit_qids": ce_only_qids,
            "ce_ranking_rejections": rank_rej_ce,
        }

    # Real measured integrity checks
    held_out = C.load_held_out_ids()
    sampled_mids = {str(meta_by_q[q].molecule_id) for q in lift_qids}
    sampled_ds = sorted({str(meta_by_q[q].dataset) for q in lift_qids})
    sampled_sealed_clusters = int(sum(1 for q in lift_qids if cluster_is_sealed(str(meta_by_q[q].cluster_id))))
    sampled_casmi_queries = int(sum(1 for q in lift_qids if "casmi" in str(meta_by_q[q].dataset).lower()))
    truth_ck_overlap_protected = int(
        sum(1 for q in lift_qids if (cache.comp(str(meta_by_q[q].truth_smiles)) or "") in protected_keys)
    )

    seed_export_info: dict[str, Any] = {"exported": False}
    if export_seeds_out is not None:
        seed_export_info = {
            "exported": True,
            **export_round0_seeds(
                lift_t1,
                export_seeds_out,
                max_per_query=max_seeds_per_query,
                protected_keys=protected_keys,
                excluded_keys_by_q=excluded_keys_by_q,
                covered_excluded_qids=covered_excluded_qids,
                cache=cache,
            ),
        }

    rg_sum = guard.summary()
    return {
        "schema_version": SCHEMA,
        "lift_gen_dir": str(lift_gen_dir),
        "lift_ckpt_step": int(lift_timing.get("ckpt_step", -1)),
        "lift_n_draws": int(lift_timing.get("n", -1)),
        "n_queries_scored": len(lift_ranks),
        "n_valid_unique_t1": int((lift_cands["arm"] == PRIMARY_ARM).sum()) if len(lift_cands) else 0,
        "n_valid_unique_blind": int((lift_cands["arm"] == BLIND_ARM).sum()) if len(lift_cands) else 0,
        "slices": lift_slices,
        "spectrum_lift_t1_vs_blind": spectrum_lift,
        "paired_vs_best_val_ce": paired_vs_ce,
        "seed_export": seed_export_info,
        "exclusions_applied": {
            "protected_keys_loaded": len(protected_keys),
            "excluded_queries_covered": len(covered_excluded_qids),
            "excluded_queries_loaded": len(excluded_keys_by_q),
            "excluded_pairs_loaded": int(sum(len(v) for v in excluded_keys_by_q.values())),
            "all_nonsealed_queries_covered": len(nonsealed_qids - covered_excluded_qids) == 0,
            "ranking_t1_rejections": rank_rej_lift,
            "ranking_blind_rejections": rank_rej_blind,
            "ranking_ce_rejections": rank_rej_ce,
        },
        "integrity": {
            "read_guard": rg_sum,
            "casmi_files_read": rg_sum["casmi_files_read"],
            "sealed_1_3_read": rg_sum["sealed_1_3_read"],
            "sampled_casmi_queries": sampled_casmi_queries,
            "sampled_sealed_clusters": sampled_sealed_clusters,
            "held_out_overlap": len(sampled_mids & held_out),
            "truth_protected_key_overlap": truth_ck_overlap_protected,
            "datasets_scored": sampled_ds,
            "w1a_124_cohort_size": len(w1a_124_qids),
            "w1a_85_misses_size": len(w1a_85_miss_qids),
        },
        "comp_key_cache": {"n_ck": cache.n_ck, "n_eg": cache.n_eg},
        "seconds": round(time.time() - t0, 2),
    }


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Local CPU scoring, comparison vs best_val_ce, and Round-0 seed export.")
    ap.add_argument("--gen", type=Path, required=True)
    ap.add_argument("--eval-pack", type=Path, default=C.EVAL_PACK_DEFAULT)
    ap.add_argument("--eval-truth", type=Path, default=C.EVAL_TRUTH_DEFAULT)
    ap.add_argument("--ce-gen", type=Path, default=C.CE_GEN_DIR_DEFAULT)
    ap.add_argument("--w1a-cohort", type=Path, default=C.W1A_COHORT_DEFAULT)
    ap.add_argument("--w1a-analysis", type=Path, default=C.W1A_ANALYSIS_DEFAULT)
    ap.add_argument("--excluded-keys", type=Path, default=C.EXCLUDED_KEYS_DEFAULT)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--export-seeds-out", type=Path, default=None)
    ap.add_argument("--max-seeds-per-query", type=int, default=128)
    ap.add_argument("--out-json", type=Path, required=True)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)
    res = score_run(
        lift_gen_dir=args.gen,
        eval_pack_dir=args.eval_pack,
        eval_truth_path=args.eval_truth,
        ce_gen_dir=args.ce_gen,
        w1a_cohort_path=args.w1a_cohort,
        w1a_analysis_path=args.w1a_analysis,
        excluded_keys_path=args.excluded_keys,
        workers=args.workers,
        export_seeds_out=args.export_seeds_out,
        max_seeds_per_query=args.max_seeds_per_query,
    )
    C.dump_json(args.out_json, res)
    print(f"SCORED {res['n_queries_scored']} queries -> {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
