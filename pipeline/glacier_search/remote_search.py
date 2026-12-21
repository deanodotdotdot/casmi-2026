"""Deliverable 4a: 4-Round `GLACIER v2`-Guided Exact-Formula Evolutionary Search Runner
(runs on Colab A100/L4 GPU with FP16 GLACIER v2 autocast + W13-C1 + ens4, OR local CPU smoke).

Key engineering invariants (Round-2 pre-GPU audit fixes):
  1. Flat host RSS: ALL per-SMILES / per-query caches (`fast_h1._fp_cache`, `ens4_scorer._s_vecs`,
     `w13_scorer._smi_cache`, `glacier_scorer._pos_cache`, `glacier_scorer._neg_cache`) are cleared
     and `gc.collect()` is called at the end of EVERY query!
  2. Fast without `_fast_chem_native.so`:
     - Rounds 1-3 deduplicate fast by canonical stereo-free SMILES (`seen_smiles`) BEFORE Tier-1,
       run Tier-1 (`ens4 + W13-C1 h1_bce`), and compute exact `competition_key` (`TautomerEnumerator`)
       LAZILY in batches of 64 ONLY on top Tier-1 finalists until `round_keep` valid unseen &
       unexcluded keys are collected (~17x-25x less `TautomerEnumerator` work!).
     - ONE persistent `FP.Workers` pool and ONE persistent `ProcessPoolExecutor` are created ONCE
       per run when `fast_chem.is_available()` is False and shut down cleanly in `try/finally`.
  3. Per-round progress logging (query, round, counts, best `glacier_v2`, RSS MB, elapsed s) so
     the Colab 1,200 s stall watchdog always sees live progress.

Usage:
    python -u -m pipeline.glacier_search.remote_search \
        --pack /content/w1a/pack --inputs /content/w1a/inputs --out /content/w1a/out \
        --budget-seconds 3600
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import resource
import sys
import time
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from pipeline.glacier_search import common as C  # noqa: E402
from pipeline.glacier_search.fast_h1 import FastW13H1Scorer  # noqa: E402
from pipeline.glacier_search import operators as OP  # noqa: E402


def _rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _verify_inputs(pack: Path, inputs_dir: Path) -> dict[str, Any]:
    plan = json.loads((pack / "plan.json").read_text())
    if plan.get("contains_answers") is not False:
        raise RuntimeError("Refusing pack without contains_answers: false")
    for item in plan.get("file_table", []):
        p = inputs_dir / item["rel"]
        if not p.is_file():
            raise FileNotFoundError(f"Missing model file: {p}")
        if int(p.stat().st_size) != int(item["bytes"]):
            raise RuntimeError(f"Size mismatch for {p}")
        if item.get("sha256") and C.sha256_file(p) != item["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {p}")
    return plan


class PersistentEns4Scorer:
    """Loads the 4 frozen `ens4` ranker checkpoints ONCE, reuses ONE persistent `FP.Workers` pool
    when `fast_chem` is unavailable, and supports `clear_per_query_cache()` for flat host RSS."""

    def __init__(self, inputs_dir: Path, *, device: str = "cpu", threads: int = 4) -> None:
        import pipeline.fast_chem as fc
        from pipeline.isomer_rank import contrastive as CON
        from pipeline.isomer_rank import fingerprint as FP

        self.device = device
        self.threads = max(1, int(threads))
        self.rankers = [
            CON.Ranker(inputs_dir / rel, device=device, threads=self.threads, log=lambda *_: None)
            for _, rel in C.ENS4_CKPTS
        ]
        # query_key -> list of (d_model,) unit-norm float32 vectors (one per checkpoint) or None
        self._q_vecs: dict[str, list[np.ndarray | None]] = {}
        # smi -> list of (d_model,) unit-norm float32 vectors (one per checkpoint) or None — cleared per query!
        self._s_vecs: dict[str, list[np.ndarray | None]] = {}
        # ONE persistent FP.Workers pool when fast_chem native is unavailable (zero per-round pool spawns!)
        self._fp_workers: Any = None
        if not fc.is_available():
            self._fp_workers = FP.Workers(min(self.threads, 8), strip_stereo=False)
            self._fp_workers.__enter__()

    def clear_per_query_cache(self) -> None:
        self._s_vecs.clear()

    def close(self) -> None:
        if self._fp_workers is not None:
            try:
                self._fp_workers.__exit__(None, None, None)
            finally:
                self._fp_workers = None

    def precompute_query_vectors(self, ds: str, spectra3_path: Path, mids: list[str]) -> None:
        from pipeline.isomer_rank import contrastive as CON
        from pipeline.isomer_rank.stage import read_spectra

        if not mids:
            return
        spec = read_spectra(spectra3_path, mids, ranker_columns=True)
        has_peaks = np.diff(spec["off"]) > 0
        smol = np.asarray(spec["mol"], dtype=np.int64)
        w_all = CON.adduct_weights(spec["adduct"], None)
        q_in = CON.query_inputs(spec)

        for mid in mids:
            self._q_vecs[f"{ds}:{mid}"] = [None] * len(self.rankers)

        for r_idx, r in enumerate(self.rankers):
            q_emb = np.asarray(r.embed_spectra(*q_in), dtype=np.float32)
            finite = np.isfinite(q_emb).all(axis=1) if len(q_emb) else np.zeros(0, bool)
            for local_m, mid in enumerate(mids):
                sp_idx = np.flatnonzero(smol == local_m)
                if not len(sp_idx):
                    continue
                use = CON.used_spectra(has_peaks[sp_idx], finite[sp_idx])
                if not len(use):
                    continue
                sp_used = sp_idx[use]
                w = w_all[sp_used].astype(np.float32)
                w = w / max(float(w.sum()), 1e-12)
                vec = (q_emb[sp_used] * w[:, None]).sum(axis=0)
                norm = float(np.linalg.norm(vec))
                if norm > 0.0 and np.isfinite(norm):
                    self._q_vecs[f"{ds}:{mid}"][r_idx] = (vec / norm).astype(np.float32)

    def _ensure_smiles(self, smiles: list[str]) -> None:
        import pipeline.fast_chem as fc
        from pipeline.isomer_rank import fingerprint as FP

        missing = [s for s in dict.fromkeys(smiles) if s not in self._s_vecs]
        if not missing:
            return
        if fc.is_available():
            lens, idx, cnt = fc.batch_ens4_fingerprints(missing, n_threads=self.threads)
            sp_fps = FP.Sparse(lens, idx, cnt)
        elif self._fp_workers is not None:
            sp_fps = self._fp_workers.submit(missing).get()
        else:
            with FP.Workers(min(self.threads, 4), strip_stereo=False) as w:
                sp_fps = w.submit(missing).get()

        n = len(missing)
        per_ckpt: list[np.ndarray] = []
        batch_size = 2048
        for r in self.rankers:
            d = int(r.model.spectrum_encoder.d_model)
            mat = np.full((n, d), np.nan, dtype=np.float32)
            for s0 in range(0, n, batch_size):
                s1 = min(s0 + batch_size, n)
                dense_blk = sp_fps.dense(s0, s1)
                emb = np.asarray(r.embed_dense(dense_blk), dtype=np.float32)
                norms = np.linalg.norm(emb, axis=1, keepdims=True)
                emb = np.where(norms > 0, emb / np.maximum(norms, 1e-12), np.nan)
                emb[~sp_fps.ok[s0:s1]] = np.nan
                mat[s0:s1] = emb
            per_ckpt.append(mat)

        for i, smi in enumerate(missing):
            if not sp_fps.ok[i]:
                self._s_vecs[smi] = [None] * len(self.rankers)
            else:
                self._s_vecs[smi] = [per_ckpt[k][i] for k in range(len(self.rankers))]

    def score_query(self, query_key: str, smiles: list[str]) -> np.ndarray:
        """Return `ens4` (`zscore_mean` across the 4 checkpoints) for `smiles` against one query."""
        from pipeline.isomer_rank import scorers

        n = len(smiles)
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        q_vecs = self._q_vecs.get(query_key)
        if q_vecs is None:
            return np.full(n, np.nan, dtype=np.float64)
        self._ensure_smiles(smiles)
        parts: list[np.ndarray] = []
        for k, qv in enumerate(q_vecs):
            col = np.full(n, np.nan, dtype=np.float64)
            if qv is not None:
                valid_i = []
                s_rows = []
                for i, smi in enumerate(smiles):
                    sv = self._s_vecs[smi][k]
                    if sv is not None and np.all(np.isfinite(sv)):
                        valid_i.append(i)
                        s_rows.append(sv)
                if valid_i:
                    mat = np.stack(s_rows, axis=0)
                    col[np.asarray(valid_i, dtype=np.int64)] = (mat @ qv).astype(np.float64)
            parts.append(col)
        mol_codes = np.zeros(n, dtype=np.int64)
        return np.asarray(scorers.combine_checkpoint_cosines(parts, mol_codes, mode="zscore_mean"), dtype=np.float64)


class PersistentGlacierV2Scorer:
    """Loads GLACIER v2 pos (`s3_arm3_v2.pt`) and neg (`s3_neg_v2.pt`) ONCE and maintains a
    per-query simulation cache (cleared after each query via `clear_per_query_cache()`).
    Automatically uses FP16 autocast on CUDA via `_simulate_multi_buckets`."""

    def __init__(self, inputs_dir: Path, *, device: str = "cpu", batch_size: int = 64, threads: int = 4) -> None:
        from pipeline.glacier import timstof

        self.device = device
        self.batch_size = max(1, int(batch_size))
        self.pos_model = timstof.load_checkpoint(inputs_dir / C.GLACIER_POS_REL, threads=threads, device=device)
        self.pos_model.eval()
        self.neg_model = timstof.load_checkpoint(inputs_dir / C.GLACIER_NEG_REL, threads=threads, device=device)
        self.neg_model.eval()

        # Routed query spectra per (ds, mid)
        self._routed_specs: dict[str, list] = {}
        # Per-query simulation caches — cleared at end of each query!
        self._pos_cache: dict[float, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
        self._neg_cache: dict[tuple[str, float, str], dict[str, tuple[np.ndarray, np.ndarray]]] = {}
        self.n_sims_run = 0

    def clear_per_query_cache(self) -> None:
        self._pos_cache.clear()
        self._neg_cache.clear()

    def load_routed_spectra(self, ds: str, spectra3_path: Path, mids: list[str]) -> None:
        from pipeline.isomer_rank import simulated

        if not mids:
            return
        routed, _ = simulated.query_spectra_routed(
            spectra3_path,
            mids,
            null_policy="merge204060",
            merge_mode="bpi",
            energy_match=True,
            neg_mode="adduct_energy",
            neg_instrument="timsTOF",
            pos_mode="mh",
            neg_null_policy="35ev",
        )
        for local_i, mid in enumerate(mids):
            self._routed_specs[f"{ds}:{mid}"] = routed.get(local_i, [])

    def score_query(self, query_key: str, smiles: list[str]) -> np.ndarray:
        from pipeline.isomer_rank import simulated

        n = len(smiles)
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        specs = self._routed_specs.get(query_key, [])
        if not specs:
            return np.full(n, np.nan, dtype=np.float64)

        pos_energies: set[float] = set()
        neg_settings: set[tuple[str, float, str]] = set()
        for entry in specs:
            fam, plan = entry[4], entry[5]
            if fam == "N":
                neg_ad = entry[6] if len(entry) >= 7 and entry[6] is not None else "[M-H]-"
                neg_inst = entry[7] if len(entry) >= 8 and entry[7] is not None else "timsTOF"
                for ev, _wt in plan:
                    neg_settings.add((str(neg_ad), float(ev), str(neg_inst)))
            else:
                for ev, _wt in plan:
                    pos_energies.add(float(ev))

        uniq_smis = list(dict.fromkeys(smiles))

        if pos_energies:
            pos_jobs: list[tuple[str, list[tuple[str, float, str]]]] = []
            for smi in uniq_smis:
                miss_st = [
                    ("[M+H]+", ev, "timsTOF")
                    for ev in sorted(pos_energies)
                    if smi not in self._pos_cache.get(ev, {})
                ]
                if miss_st:
                    pos_jobs.append((smi, miss_st))
            if pos_jobs:
                res = simulated._simulate_multi_buckets(
                    self.pos_model,
                    pos_jobs,
                    device=self.device,
                    batch_size=self.batch_size,
                    log=None,
                    is_timstof=True,
                )
                for st, tup in res:
                    raw_s, _c, mz, it, _merged, _err = tup
                    ev = float(st[1])
                    self._pos_cache.setdefault(ev, {})[raw_s] = (
                        np.asarray(mz, dtype=np.float64),
                        np.asarray(it, dtype=np.float64),
                    )
                    self.n_sims_run += 1

        if neg_settings:
            neg_jobs: list[tuple[str, list[tuple[str, float, str]]]] = []
            for smi in uniq_smis:
                miss_st = [st for st in sorted(neg_settings) if smi not in self._neg_cache.get(st, {})]
                if miss_st:
                    neg_jobs.append((smi, miss_st))
            if neg_jobs:
                res = simulated._simulate_multi_buckets(
                    self.neg_model,
                    neg_jobs,
                    device=self.device,
                    batch_size=self.batch_size,
                    log=None,
                    is_timstof=True,
                )
                for st, tup in res:
                    raw_s, _c, mz, it, _merged, _err = tup
                    self._neg_cache.setdefault(st, {})[raw_s] = (
                        np.asarray(mz, dtype=np.float64),
                        np.asarray(it, dtype=np.float64),
                    )
                    self.n_sims_run += 1

        out = np.full(n, np.nan, dtype=np.float64)
        for i, smi in enumerate(smiles):
            try:
                val = simulated.candidate_routed_similarity(
                    specs,
                    smi,
                    self._pos_cache,
                    {},
                    metric="hybrid",
                    metric_scope="all",
                    entropy_weight=0.5,
                    neg_sims_by_key=self._neg_cache if neg_settings else None,
                )
                if np.isfinite(val):
                    out[i] = float(val)
            except KeyError:
                out[i] = np.nan
        return out


def tier1_rank_order(
    ens4_vals: np.ndarray,
    h1_vals: np.ndarray,
    *,
    mode: str = "union_75_25",
) -> np.ndarray:
    """Return full Tier-1 priority ordering of `0..N-1`.

    For `union_75_25`, interleaves 3 unseen indices from `ens4` desc with 1 unseen index from `h1_bce` desc,
    so any prefix of length `k` (even after lazy `competition_key` filtering) preserves the 75%/25% union!
    """
    n = len(ens4_vals)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    e_safe = np.where(np.isfinite(ens4_vals), ens4_vals, -np.inf)
    h_safe = np.where(np.isfinite(h1_vals), h1_vals, -np.inf)

    if mode == "union_75_25":
        o_e = np.argsort(-e_safe, kind="mergesort")
        o_h = np.argsort(-h_safe, kind="mergesort")
        out: list[int] = []
        used = np.zeros(n, dtype=bool)
        pe, ph = 0, 0
        while len(out) < n:
            added_e = 0
            while pe < n and added_e < 3:
                ii = int(o_e[pe])
                pe += 1
                if not used[ii]:
                    used[ii] = True
                    out.append(ii)
                    added_e += 1
            while ph < n:
                ii = int(o_h[ph])
                ph += 1
                if not used[ii]:
                    used[ii] = True
                    out.append(ii)
                    break
        return np.asarray(out, dtype=np.int64)

    if mode == "ens4_only":
        return np.argsort(-e_safe, kind="mergesort").astype(np.int64)

    ze = C.zscore_1d(ens4_vals)
    zh = C.zscore_1d(h1_vals)
    if mode == "blend_85_15":
        score = 0.85 * ze + 0.15 * zh
    elif mode == "blend_50_50":
        score = 0.50 * ze + 0.50 * zh
    else:
        raise ValueError(f"Unknown tier1 mode: {mode!r}")
    return np.argsort(-score, kind="mergesort").astype(np.int64)


def select_tier1_top_k(
    ens4_vals: np.ndarray,
    h1_vals: np.ndarray,
    k: int,
    *,
    mode: str = "union_75_25",
) -> np.ndarray:
    """Select Top-K indices using Tier-1 (`ens4` + `w13c1_h1_bce`)."""
    n = len(ens4_vals)
    k_eff = min(int(k), n)
    if k_eff <= 0:
        return np.zeros(0, dtype=np.int64)
    if k_eff >= n:
        return np.arange(n, dtype=np.int64)
    return tier1_rank_order(ens4_vals, h1_vals, mode=mode)[:k_eff]


def _compkey_chunk_worker(smiles_chunk: list[str]) -> list[str | None]:
    """Top-level picklable worker for parallel RDKit TautomerEnumerator competition_key fallback."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(200)
    out: list[str | None] = []
    for s in smiles_chunk:
        if not s:
            out.append(None)
            continue
        m = Chem.MolFromSmiles(s)
        if m is None:
            out.append(None)
            continue
        try:
            cm = te.Canonicalize(m)
            ik = Chem.MolToInchiKey(cm)
            out.append(ik[:14] if ik and len(ik) >= 14 else None)
        except Exception:  # noqa: BLE001
            out.append(None)
    return out


def _batch_compkeys_with_pool(
    smiles: Sequence[str],
    *,
    n_threads: int = 4,
    pool: Any = None,
) -> list[str | None]:
    import pipeline.fast_chem as fc

    if fc.is_available() or pool is None or len(smiles) < 8:
        return C.batch_competition_keys(smiles, n_threads=n_threads)
    n = len(smiles)
    n_workers = max(1, min(int(n_threads), 8))
    chunk_sz = max(4, (n + n_workers - 1) // n_workers)
    chunks = [list(smiles[i : i + chunk_sz]) for i in range(0, n, chunk_sz)]
    out: list[str | None] = []
    for part in pool.map(_compkey_chunk_worker, chunks):
        out.extend(part)
    return out


def select_finalists_lazy_compkey(
    smiles: Sequence[str],
    order: np.ndarray,
    keep_k: int,
    *,
    seen_keys: set[str],
    excluded_keys: set[str],
    protected_keys: set[str],
    batch_size: int = 64,
    n_threads: int = 4,
    pool: Any = None,
    key_fn: Callable[[Sequence[str]], list[str | None]] | None = None,
) -> tuple[list[int], list[str], int]:
    """Walk Tier-1 priority `order` in small batches (`batch_size`), computing exact `competition_key`
    LAZILY only until `keep_k` valid, unseen, and unexcluded finalists are collected.

    Returns `(accepted_indices, accepted_keys, n_compkeys_computed)`.
    """
    if keep_k <= 0 or len(order) == 0:
        return [], [], 0
    fn = key_fn or (lambda ss: _batch_compkeys_with_pool(ss, n_threads=n_threads, pool=pool))
    accepted_idx: list[int] = []
    accepted_keys: list[str] = []
    local_seen: set[str] = set()
    n_checked = 0
    bs = max(1, int(batch_size))

    for pos in range(0, len(order), bs):
        if len(accepted_idx) >= keep_k:
            break
        blk = order[pos : pos + bs]
        blk_smis = [str(smiles[int(i)]) for i in blk]
        keys = fn(blk_smis)
        n_checked += len(blk_smis)
        for idx_i, ck in zip(blk, keys):
            if not ck:
                continue
            if ck in local_seen or ck in seen_keys or ck in excluded_keys or ck in protected_keys:
                continue
            local_seen.add(ck)
            accepted_idx.append(int(idx_i))
            accepted_keys.append(ck)
            if len(accepted_idx) >= keep_k:
                break
    return accepted_idx, accepted_keys, n_checked


def compute_tier2_score(glacier_vals: np.ndarray, w13_h2_vals: np.ndarray) -> np.ndarray:
    """Combine `GLACIER v2` and `W13-C1 h2` via `0.75 * z(glacier_v2) + 0.25 * z(w13c1_h2)`."""
    z_gl = C.zscore_1d(glacier_vals)
    z_h2 = C.zscore_1d(w13_h2_vals)
    has_gl = np.isfinite(glacier_vals)
    has_h2 = np.isfinite(w13_h2_vals)
    out = np.where(has_gl & has_h2, 0.75 * z_gl + 0.25 * z_h2, np.where(has_gl, z_gl, np.where(has_h2, z_h2, -999.0)))
    return out.astype(np.float64)


def clear_all_per_query_caches(
    ens4_scorer: PersistentEns4Scorer,
    glacier_scorer: PersistentGlacierV2Scorer,
    w13_scorer: Any,
    fast_h1: FastW13H1Scorer,
) -> None:
    """Clear ALL per-query / per-SMILES caches and collect garbage to guarantee flat host RSS."""
    fast_h1.clear_per_query_cache()
    ens4_scorer.clear_per_query_cache()
    if hasattr(w13_scorer, "_smi_cache"):
        w13_scorer._smi_cache.clear()
    glacier_scorer.clear_per_query_cache()
    gc.collect()


def run_one_query(
    q_row: dict[str, Any],
    seeds_df: pd.DataFrame,
    excluded_keys: set[str],
    protected_keys: set[str],
    specs16: list[dict[str, Any]],
    ens4_scorer: PersistentEns4Scorer,
    glacier_scorer: PersistentGlacierV2Scorer,
    w13_scorer: Any,
    fast_h1: FastW13H1Scorer,
    *,
    n_rounds: int = 3,
    r0_keep: int = 200,
    round_keep: int = 150,
    n_elites: int = 15,
    n_crossover_elites: int = 20,
    tier1_mode: str = "union_75_25",
    max_products_per_parent: int = OP.MAX_PRODUCTS_PER_PARENT,
    n_threads: int = 4,
    q_progress_tag: str = "",
) -> pd.DataFrame:
    """Execute Round 0 + `n_rounds` evolutionary rounds for ONE query and return all Tier-2 scored rows."""
    qid = int(q_row["query_id"])
    ds = str(q_row["dataset"])
    mid = str(q_row["molecule_id"])
    is_blind = bool(q_row["is_blind_control"])
    qkey = f"{ds}:{mid}"

    cols = [
        "query_id",
        "dataset",
        "molecule_id",
        "is_blind_control",
        "key",
        "smiles",
        "formula",
        "formula_key",
        "round_found",
        "operator",
        "parent_key",
        "ens4",
        "w13c1_h1_bce",
        "glacier_v2",
        "w13c1_h2",
        "tier2_score",
    ]
    if len(seeds_df) == 0:
        return pd.DataFrame(columns=cols)

    pool_records: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    seen_smiles: set[str] = set()

    def _score_tier2_and_append(
        sel_cands: list[tuple[str, str, str, int, str, str]],
        sel_e: np.ndarray,
        sel_h1: np.ndarray,
        round_idx: int,
    ) -> int:
        if not sel_cands:
            return 0
        sel_smis = [c[0] for c in sel_cands]
        gl_vals = glacier_scorer.score_query(qkey, sel_smis)
        if specs16:
            w13_out = w13_scorer.score_shortlist(
                mol_short=np.zeros(len(sel_smis), dtype=np.int64),
                smiles_short=sel_smis,
                mol_spectra={0: specs16},
                n_mol=1,
                per_candidate_formula=True,
                infer_missing_adduct=True,
            )
            h2_vals = np.asarray(w13_out["h2"], dtype=np.float64)
        else:
            h2_vals = np.full(len(sel_smis), np.nan, dtype=np.float64)

        for j, (smi, ck, form, fk, op, pkey) in enumerate(sel_cands):
            seen_keys.add(ck)
            seen_smiles.add(smi)
            pool_records.append(
                {
                    "query_id": qid,
                    "dataset": ds,
                    "molecule_id": mid,
                    "is_blind_control": is_blind,
                    "key": ck,
                    "smiles": smi,
                    "formula": form,
                    "formula_key": int(fk),
                    "round_found": int(round_idx),
                    "operator": op,
                    "parent_key": pkey,
                    "ens4": float(sel_e[j]) if np.isfinite(sel_e[j]) else np.nan,
                    "w13c1_h1_bce": float(sel_h1[j]) if np.isfinite(sel_h1[j]) else np.nan,
                    "glacier_v2": float(gl_vals[j]) if np.isfinite(gl_vals[j]) else np.nan,
                    "w13c1_h2": float(h2_vals[j]) if np.isfinite(h2_vals[j]) else np.nan,
                    "tier2_score": np.nan,
                }
            )
        return len(sel_cands)

    # Round 0: Blind Round-0 seeds (already carry precomputed exact competition_key!)
    t_r0 = time.time()
    r0_cands = [
        (str(r.smiles), str(r.key), str(r.formula), int(r.formula_key), f"seed:{r.seed_source}", "")
        for r in seeds_df.itertuples(index=False)
        if str(r.key) not in excluded_keys and str(r.key) not in protected_keys
    ]
    if r0_cands:
        smis0 = [c[0] for c in r0_cands]
        forms0 = [c[2] for c in r0_cands]
        e0 = ens4_scorer.score_query(qkey, smis0)
        h10 = fast_h1.score_candidates_h1(qkey, specs16, smis0, forms0, infer_missing_adduct=True)
        keep0 = select_tier1_top_k(e0, h10, r0_keep, mode=tier1_mode)
        sel0 = [r0_cands[int(i)] for i in keep0]
        _score_tier2_and_append(sel0, e0[keep0], h10[keep0], round_idx=0)
        bgl0 = max((rec["glacier_v2"] for rec in pool_records if np.isfinite(rec["glacier_v2"])), default=float("nan"))
        C.log(
            f"    {q_progress_tag} q={qid} R0: seeds={len(r0_cands)} kept={len(sel0)} "
            f"best_gl={bgl0:.4f} rss={_rss_mb():.0f}MB ({time.time() - t_r0:.1f}s)"
        )

    if not pool_records:
        return pd.DataFrame(columns=cols)

    # Rounds 1..n_rounds: Fast SMILES dedup -> Tier-1 -> Lazy competition_key on finalists -> Tier-2!
    for r_idx in range(1, int(n_rounds) + 1):
        t_r = time.time()
        gl_all = np.array([rec["glacier_v2"] for rec in pool_records], dtype=np.float64)
        h2_all = np.array([rec["w13c1_h2"] for rec in pool_records], dtype=np.float64)
        t2_all = compute_tier2_score(gl_all, h2_all)
        order = np.argsort(-t2_all, kind="mergesort")

        elites_unary = [pool_records[int(i)] for i in order[:n_elites]]
        elites_xover = [pool_records[int(i)] for i in order[:n_crossover_elites]]

        # 1. Unary operators on Top-`n_elites` + crossover among Top-`n_crossover_elites`
        uniq_new_by_smi: dict[str, tuple[str, str, str, int, str]] = {}
        for parent in elites_unary:
            p_smi = str(parent["smiles"])
            p_key = str(parent["key"])
            p_form = str(parent["formula"])
            p_fk = int(parent["formula_key"])
            for child_smi, op_name in OP.expand_parent(p_smi, max_products=max_products_per_parent):
                if child_smi not in seen_smiles and child_smi not in uniq_new_by_smi:
                    uniq_new_by_smi[child_smi] = (child_smi, op_name, p_form, p_fk, p_key)

        by_form: dict[tuple[str, int], list[str]] = {}
        for el in elites_xover:
            by_form.setdefault((str(el["formula"]), int(el["formula_key"])), []).append(str(el["smiles"]))
        for (form, fk), smi_list in by_form.items():
            if len(smi_list) < 2:
                continue
            for child_smi, op_name in OP.crossover_exact_formula(smi_list, form):
                if child_smi not in seen_smiles and child_smi not in uniq_new_by_smi:
                    uniq_new_by_smi[child_smi] = (child_smi, op_name, form, fk, "crossover")

        if not uniq_new_by_smi:
            break

        # 2. Run fast Tier-1 (`ens4` + `FastW13H1Scorer`) on all new canonical stereo-free SMILES
        new_items = list(uniq_new_by_smi.values())
        new_smis = [it[0] for it in new_items]
        new_forms = [it[2] for it in new_items]
        e_vals = ens4_scorer.score_query(qkey, new_smis)
        h1_vals = fast_h1.score_candidates_h1(qkey, specs16, new_smis, new_forms, infer_missing_adduct=True)

        # 3. Lazily compute exact `competition_key` ONLY on top Tier-1 finalists in batches of 64!
        t1_order = tier1_rank_order(e_vals, h1_vals, mode=tier1_mode)
        acc_idx, acc_keys, n_ck_checked = select_finalists_lazy_compkey(
            new_smis,
            t1_order,
            round_keep,
            seen_keys=seen_keys,
            excluded_keys=excluded_keys,
            protected_keys=protected_keys,
            batch_size=64,
            n_threads=n_threads,
            pool=fast_h1._pool,
        )
        if not acc_idx:
            break

        sel_cands = [
            (new_items[i][0], ck, new_items[i][2], new_items[i][3], new_items[i][1], new_items[i][4])
            for i, ck in zip(acc_idx, acc_keys)
        ]
        idx_arr = np.asarray(acc_idx, dtype=np.int64)
        _score_tier2_and_append(sel_cands, e_vals[idx_arr], h1_vals[idx_arr], round_idx=r_idx)
        bgl_r = max((rec["glacier_v2"] for rec in pool_records if np.isfinite(rec["glacier_v2"])), default=float("nan"))
        C.log(
            f"    {q_progress_tag} q={qid} R{r_idx}: raw={len(new_items)} ck_checked={n_ck_checked} "
            f"kept={len(sel_cands)} best_gl={bgl_r:.4f} rss={_rss_mb():.0f}MB ({time.time() - t_r:.1f}s)"
        )

    df = pd.DataFrame(pool_records, columns=cols)
    df["tier2_score"] = compute_tier2_score(
        df["glacier_v2"].to_numpy(dtype=np.float64),
        df["w13c1_h2"].to_numpy(dtype=np.float64),
    )
    return df


def run_search(a: argparse.Namespace) -> dict[str, Any]:
    from pipeline.c3_placer.gpu_score import load_query_spectra
    from pipeline.subformula_ranker.scorer import SubformulaRankerScorer

    t0 = time.time()
    pack = Path(a.pack)
    inputs_dir = Path(a.inputs)
    out_dir = Path(a.out)
    q_out_dir = out_dir / "queries"
    q_out_dir.mkdir(parents=True, exist_ok=True)

    plan = _verify_inputs(pack, inputs_dir)
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    threads = max(1, min(int(a.threads), C.MAX_CPU_WORKERS))
    if device == "cpu":
        torch.set_num_threads(threads)
    C.log(f"Starting W1-A 4-round GLACIER v2 search | device={device} | threads={threads} | tier1={a.tier1_mode}")

    queries_df = pd.read_parquet(pack / "queries.parquet")
    seeds_df = pd.read_parquet(pack / "seeds_round0.parquet")
    excl_df = pd.read_parquet(pack / "excluded_keys.parquet")
    protected_keys = {
        line.strip() for line in (pack / "protected_keys.txt").read_text().splitlines() if line.strip()
    }

    excl_by_q: dict[int, set[str]] = {}
    for r in excl_df.itertuples(index=False):
        excl_by_q.setdefault(int(r.query_id), set()).add(str(r.key))

    # Load all models ONCE (with ONE persistent worker pool if fast_chem is unavailable)
    t_load = time.time()
    ens4_scorer = PersistentEns4Scorer(inputs_dir, device=device, threads=threads)
    glacier_scorer = PersistentGlacierV2Scorer(inputs_dir, device=device, batch_size=a.glacier_batch_size, threads=threads)
    w13_scorer = SubformulaRankerScorer(
        inputs_dir / C.W13C1_CKPT_REL,
        device=device,
        use_amp=(device == "cuda"),
        spec_batch_size=16,
    )
    fast_h1 = FastW13H1Scorer(scorer=w13_scorer, n_threads=threads, use_mp_fallback=True)

    try:
        specs16_by_qkey: dict[str, list[dict[str, Any]]] = {}
        for ds, g in queries_df.groupby("dataset", sort=True):
            ds_s = str(ds)
            mids = sorted(set(g["molecule_id"].astype(str)))
            sp3 = pack / plan["spectra3_files"][ds_s]
            sp16 = pack / plan["spectra16_files"][ds_s]
            ens4_scorer.precompute_query_vectors(ds_s, sp3, mids)
            glacier_scorer.load_routed_spectra(ds_s, sp3, mids)
            sp16_map = load_query_spectra(sp16, mids)
            for mid in mids:
                specs16_by_qkey[f"{ds_s}:{mid}"] = sp16_map.get(mid, [])
        C.log(f"Loaded all models & spectra in {time.time() - t_load:.1f}s (rss={_rss_mb():.0f}MB)")

        deadline = (t0 + float(a.budget_seconds)) if a.budget_seconds and a.budget_seconds > 0 else None
        done_frames: list[pd.DataFrame] = []
        n_total = len(queries_df)
        n_done = 0
        stopped_early = False

        for row in queries_df.to_dict("records"):
            qid = int(row["query_id"])
            dst = q_out_dir / f"q_{qid}.parquet"
            if dst.is_file():
                done_frames.append(pd.read_parquet(dst))
                n_done += 1
                continue
            if deadline is not None and time.time() > deadline:
                C.log(f"Watchdog deadline reached after {n_done}/{n_total} queries; stopping cleanly.")
                stopped_early = True
                break

            tq = time.time()
            q_seeds = seeds_df[seeds_df["query_id"] == qid].reset_index(drop=True)
            qkey = f"{row['dataset']}:{row['molecule_id']}"
            tag = f"[{n_done + 1}/{n_total}]"
            try:
                q_df = run_one_query(
                    row,
                    q_seeds,
                    excl_by_q.get(qid, set()),
                    protected_keys,
                    specs16_by_qkey.get(qkey, []),
                    ens4_scorer,
                    glacier_scorer,
                    w13_scorer,
                    fast_h1,
                    n_rounds=a.n_rounds,
                    r0_keep=a.r0_keep,
                    round_keep=a.round_keep,
                    n_elites=a.n_elites,
                    n_crossover_elites=a.n_crossover_elites,
                    tier1_mode=a.tier1_mode,
                    max_products_per_parent=a.max_products_per_parent,
                    n_threads=threads,
                    q_progress_tag=tag,
                )
            finally:
                # BLOCKER 1 FIX: always clear per-query caches + gc.collect() for flat RSS!
                clear_all_per_query_caches(ens4_scorer, glacier_scorer, w13_scorer, fast_h1)

            tmp = dst.with_suffix(".tmp")
            q_df.to_parquet(tmp, index=False)
            os.replace(tmp, dst)
            done_frames.append(q_df)
            n_done += 1
            best_gl = (
                float(np.nanmax(q_df["glacier_v2"]))
                if len(q_df) and np.any(np.isfinite(q_df["glacier_v2"]))
                else float("nan")
            )
            C.log(
                f"  [{n_done}/{n_total}] q={qid} ({row['dataset']}:{row['molecule_id']}) "
                f"rows={len(q_df)} best_glacier={best_gl:.4f} rss={_rss_mb():.0f}MB ({time.time() - tq:.1f}s)"
            )
    finally:
        fast_h1.close()
        ens4_scorer.close()

    all_df = pd.concat(done_frames, ignore_index=True) if done_frames else pd.DataFrame()
    all_path = out_dir / "all_scored.parquet"
    tmp_all = all_path.with_suffix(".tmp")
    all_df.to_parquet(tmp_all, index=False)
    os.replace(tmp_all, all_path)

    wall_s = time.time() - t0
    status = {
        "schema": "w16_w1a_glacier_search_status/v1",
        "complete": bool(n_done == n_total and not stopped_early),
        "device": device,
        "done_queries": int(n_done),
        "total_queries": int(n_total),
        "total_scored_rows": int(len(all_df)),
        "glacier_sims_run": int(glacier_scorer.n_sims_run),
        "tier1_mode": a.tier1_mode,
        "n_rounds": int(a.n_rounds),
        "r0_keep": int(a.r0_keep),
        "round_keep": int(a.round_keep),
        "wall_seconds": round(wall_s, 2),
        "s_per_query": round(wall_s / max(1, n_done), 2),
        "ms_per_scored_row": round(1000.0 * wall_s / max(1, len(all_df)), 3),
        "peak_rss_mb": round(_rss_mb(), 1),
    }
    C.dump_json(out_dir / "status.json", status)
    C.log(f"Finished W1-A search: {json.dumps(status)}")
    return status


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default=None, choices=["cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--glacier-batch-size", type=int, default=64)
    ap.add_argument("--n-rounds", type=int, default=3)
    ap.add_argument("--r0-keep", type=int, default=200)
    ap.add_argument("--round-keep", type=int, default=150)
    ap.add_argument("--n-elites", type=int, default=15)
    ap.add_argument("--n-crossover-elites", type=int, default=20)
    ap.add_argument("--tier1-mode", default="union_75_25", choices=["union_75_25", "blend_85_15", "blend_50_50", "ens4_only"])
    ap.add_argument("--max-products-per-parent", type=int, default=300)
    ap.add_argument("--budget-seconds", type=int, default=0)
    a = ap.parse_args(argv)
    st = run_search(a)
    return 0 if st["complete"] else 2


if __name__ == "__main__":
    sys.exit(main())
