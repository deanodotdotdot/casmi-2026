"""Standalone ultra-fast W13-C1 Head-1 (`h1_bce`) scorer using `fast_chem.batch_fp5286` + 1 matmul
(with persistent multiprocessing pool fallback when `_fast_chem_native.so` is absent on Colab).

Zero per-candidate GPU forward pass:
  1. Encode the query spectrum set ONCE per `(query, formula)` via `SubformulaRankerScorer._encode_spec_pairs`,
     obtaining `mean_fp_logits` (float64 vector of length 5286).
  2. Featurize any batch of candidate SMILES via `fast_chem.batch_fp5286` (or persistent `ProcessPoolExecutor`
     fallback, bit-exact with `compute_fp_5286`).
  3. Compute `h1_bce = Y_cand @ mean_fp_logits` in one BLAS matmul (< 7 ms for 10,000 candidates!).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from pipeline.subformula_ranker.fp_targets import FP_TOTAL_BITS, compute_fp_5286
from pipeline.subformula_ranker.scorer import SubformulaRankerScorer


def _fp5286_chunk_worker(smiles_chunk: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Top-level picklable worker for parallel RDKit `compute_fp_5286` fallback."""
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    n = len(smiles_chunk)
    bits = np.zeros((n, FP_TOTAL_BITS), dtype=np.float32)
    ok = np.zeros(n, dtype=bool)
    for i, smi in enumerate(smiles_chunk):
        if not smi:
            continue
        try:
            fp = compute_fp_5286(smi)
        except Exception:  # noqa: BLE001
            continue
        if fp is not None and len(fp) == FP_TOTAL_BITS:
            bits[i] = fp.astype(np.float32, copy=False)
            ok[i] = True
    return bits, ok


def batch_fp5286_float32(
    smiles: Sequence[str],
    *,
    n_threads: int = 4,
    pool: ProcessPoolExecutor | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(fp_mat[N, 5286] float32 {0,1}, ok[N] bool)` bit-exact with `compute_fp_5286`."""
    n = len(smiles)
    if n == 0:
        return np.zeros((0, FP_TOTAL_BITS), dtype=np.float32), np.zeros(0, dtype=bool)
    use_fast = False
    try:
        import pipeline.fast_chem as fc

        use_fast = fc.is_available()
    except Exception:  # noqa: BLE001
        use_fast = False

    if use_fast:
        import pipeline.fast_chem as fc

        packed_le, ok = fc.batch_fp5286(smiles, n_threads=n_threads)
        bits = np.unpackbits(packed_le, axis=-1, bitorder="little")[..., :FP_TOTAL_BITS].astype(np.float32)
        if not bool(ok.all()):
            bits[~ok] = 0.0
        return bits, ok

    if pool is not None and n >= 32:
        n_workers = max(1, int(n_threads))
        chunk_sz = max(16, (n + n_workers * 2 - 1) // (n_workers * 2))
        chunks = [list(smiles[i : i + chunk_sz]) for i in range(0, n, chunk_sz)]
        parts = list(pool.map(_fp5286_chunk_worker, chunks))
        bits = np.concatenate([p[0] for p in parts], axis=0)
        ok = np.concatenate([p[1] for p in parts], axis=0)
        return bits, ok

    return _fp5286_chunk_worker(list(smiles))


class FastW13H1Scorer:
    """Standalone W13-C1 Head-1 (`h1_bce`) fast scorer with `< 1e-5` parity against `SubformulaRankerScorer`.

    Can wrap an existing `SubformulaRankerScorer` (zero duplicate model memory when running alongside
    Tier-2 `h2` scoring) or load its own checkpoint. Supports a persistent `ProcessPoolExecutor`
    fallback when `_fast_chem_native.so` is absent, and explicit `clear_per_query_cache()` to keep
    host RSS flat across queries.
    """

    def __init__(
        self,
        ckpt_path: str | Path | None = None,
        *,
        scorer: SubformulaRankerScorer | None = None,
        device: str | torch.device | None = None,
        use_amp: bool = False,
        n_threads: int = 4,
        use_mp_fallback: bool = False,
    ) -> None:
        if scorer is not None:
            self.scorer = scorer
        else:
            if ckpt_path is None:
                raise ValueError("Provide either `ckpt_path` or an existing `scorer`.")
            self.scorer = SubformulaRankerScorer(ckpt_path, device=device, use_amp=use_amp, spec_batch_size=16)
        self.n_threads = max(1, int(n_threads))
        # Cache encoded spectrum dicts by (query_key, formula_str) — small, kept across rounds
        self._spec_cache: dict[tuple[str, str], dict[str, Any]] = {}
        # Cache unpacked fp5286 vectors (float32 [5286]) by SMILES — MUST be cleared after each query!
        self._fp_cache: dict[str, np.ndarray | None] = {}

        self._pool: ProcessPoolExecutor | None = None
        if use_mp_fallback and self.n_threads > 1:
            use_fast = False
            try:
                import pipeline.fast_chem as fc

                use_fast = fc.is_available()
            except Exception:  # noqa: BLE001
                use_fast = False
            if not use_fast:
                self._pool = ProcessPoolExecutor(
                    max_workers=min(self.n_threads, 8),
                    mp_context=multiprocessing.get_context("spawn"),
                )

    def clear_per_query_cache(self) -> None:
        """Release all per-SMILES FP5286 arrays at the end of a query (prevents cross-query OOM)."""
        self._fp_cache.clear()

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=False)
            self._pool = None

    def encode_query_formula(
        self,
        query_key: str,
        spectra_recs: Sequence[Mapping[str, Any]],
        formula_str: str,
        *,
        infer_missing_adduct: bool = True,
    ) -> dict[str, Any] | None:
        """Encode a query's spectra ONCE for a given neutral formula string and cache it."""
        k = (str(query_key), str(formula_str))
        if k in self._spec_cache:
            return self._spec_cache[k]
        if not spectra_recs:
            return None
        enc_map = self.scorer._encode_spec_pairs(
            {0: spectra_recs},
            [(0, str(formula_str))],
            infer_missing_adduct=infer_missing_adduct,
        )
        enc = enc_map.get((0, str(formula_str)))
        if enc is not None:
            self._spec_cache[k] = enc
        return enc

    def get_fp_matrix(self, smiles: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """Fetch or compute `(fp_mat[N, 5286] float32, ok[N] bool)` with per-SMILES caching."""
        missing = [s for s in dict.fromkeys(smiles) if s not in self._fp_cache]
        if missing:
            bits, ok = batch_fp5286_float32(missing, n_threads=self.n_threads, pool=self._pool)
            for i, smi in enumerate(missing):
                self._fp_cache[smi] = bits[i] if ok[i] else None
        n = len(smiles)
        out = np.zeros((n, FP_TOTAL_BITS), dtype=np.float32)
        ok_arr = np.zeros(n, dtype=bool)
        for i, smi in enumerate(smiles):
            v = self._fp_cache.get(smi)
            if v is not None:
                out[i] = v
                ok_arr[i] = True
        return out, ok_arr

    def score_candidates_h1(
        self,
        query_key: str,
        spectra_recs: Sequence[Mapping[str, Any]],
        smiles: Sequence[str],
        formulas: Sequence[str] | str,
        *,
        infer_missing_adduct: bool = True,
    ) -> np.ndarray:
        """Score a batch of candidates for ONE query using ONLY Head-1 (`h1_bce = Y_cand @ mean_fp_logits`).

        `formulas` may be a single neutral formula string (all candidates share that formula — 1 matmul!)
        or a sequence of per-candidate formula strings (grouped by unique formula).
        """
        n = len(smiles)
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        fp_mat, ok_fp = self.get_fp_matrix(smiles)
        scores = np.full(n, np.nan, dtype=np.float64)

        if isinstance(formulas, str):
            enc = self.encode_query_formula(
                query_key, spectra_recs, formulas, infer_missing_adduct=infer_missing_adduct
            )
            if enc is None:
                return scores
            logits = np.asarray(enc["mean_fp_logits"], dtype=np.float64)
            valid = np.flatnonzero(ok_fp)
            if len(valid):
                scores[valid] = fp_mat[valid].astype(np.float64) @ logits
            return scores

        # Group by unique formula string
        by_form: dict[str, list[int]] = {}
        for i, f in enumerate(formulas):
            if ok_fp[i]:
                by_form.setdefault(str(f), []).append(i)
        for form, idxs in by_form.items():
            enc = self.encode_query_formula(
                query_key, spectra_recs, form, infer_missing_adduct=infer_missing_adduct
            )
            if enc is None:
                continue
            logits = np.asarray(enc["mean_fp_logits"], dtype=np.float64)
            idx_arr = np.asarray(idxs, dtype=np.int64)
            scores[idx_arr] = fp_mat[idx_arr].astype(np.float64) @ logits
        return scores
