"""Official `judge.py cube --hook` for T07 (`W13-C1` with strict per-shortlist z-scoring & 0% prior shrinkage).

STRICT CASMI LOCK:
  - Refuses any dataset containing `"casmi"` with `PermissionError`.
  - Reads raw `h2` and `h1_bce` from `W13C1_T07_SCORES_PARQUET` (NEVER all-candidate parquet `z_h2`/`z_h1_bce`).
  - Z-scores `h2` and `h1_bce` strictly over each molecule's shortlisted candidates (`ctx["short"]`)
    using `pipeline.subformula_ranker.scorer._zscore_1d`, then applies `apply_variance_locked_blend`
    with exact `stdR == 1.000000` (`0%` prior shrinkage, frozen priors untouched).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pipeline.isomer_rank import combiner
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c
from pipeline.subformula_ranker import scorer as SR_SCORER

_RAW_CACHE: dict[str, dict[tuple[str, str, int], tuple[float, float]]] | None = None
_RAW_PATH: Path | None = None


def _load_raw_scores(path: Path) -> dict[str, dict[tuple[str, str, int], tuple[float, float]]]:
    global _RAW_CACHE, _RAW_PATH
    if _RAW_CACHE is None or _RAW_PATH != path:
        df = pd.read_parquet(
            path,
            columns=["dataset", "molecule_id", "key", "orig_row", "h2", "h1_bce"],
        )
        cache: dict[str, dict[tuple[str, str, int], tuple[float, float]]] = {}
        for ds, grp in df.groupby("dataset", sort=False):
            mids = grp["molecule_id"].astype(str).to_numpy()
            keys = grp["key"].astype(str).to_numpy()
            rows = grp["orig_row"].to_numpy(dtype=np.int64)
            h2 = grp["h2"].to_numpy(dtype=np.float64)
            h1 = grp["h1_bce"].to_numpy(dtype=np.float64)
            cache[str(ds)] = {
                (mids[i], keys[i], int(rows[i])): (float(h2[i]), float(h1[i]))
                for i in range(len(grp))
            }
        _RAW_CACHE = cache
        _RAW_PATH = path
    return _RAW_CACHE


def apply_w13c1_t07_varlock(ds: str, ctx: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None, float | np.ndarray]:
    """Apply `wave_d_s4_t1a_v2_t1c` + strict shortlist-z-scored W13-C1 variance-locked blend."""
    if "casmi" in str(ds).lower():
        raise PermissionError(f"STRICT CASMI LOCK: T07 hook refused dataset {ds!r}")

    tot_base, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
    weight = float(os.environ.get("W13C1_WEIGHT", "0.015"))
    h1_frac = float(os.environ.get("W13C1_H1_FRAC", "0.25"))
    if weight == 0.0:
        return tot_base, lib_v, cut_v

    pq_env = os.environ.get("W13C1_T07_SCORES_PARQUET")
    if not pq_env:
        raise ValueError("W13C1_T07_SCORES_PARQUET env var must point to a dev04 raw scores parquet")
    ds_map = _load_raw_scores(Path(pq_env)).get(str(ds), {})
    if not ds_map:
        return tot_base, lib_v, cut_v

    cand = ctx["candidates"]
    short = np.asarray(ctx["short"], dtype=bool)
    sl_idx = np.flatnonzero(short)
    if len(sl_idx) == 0:
        return tot_base, lib_v, cut_v

    mids = cand["molecule_id"].astype(str).to_numpy()
    keys = cand["key"].astype(str).to_numpy()
    rows = cand["orig_row"].to_numpy(dtype=np.int64)
    raw_h2 = np.full(len(sl_idx), np.nan, dtype=np.float64)
    raw_h1 = np.full(len(sl_idx), np.nan, dtype=np.float64)
    for j, r in enumerate(sl_idx):
        pair = ds_map.get((mids[r], keys[r], int(rows[r])))
        if pair is not None:
            raw_h2[j], raw_h1[j] = pair

    # CRITICAL: z-score raw_h2 and raw_h1_bce strictly over each molecule's shortlist
    mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
    mol_sl = mol_arr[sl_idx]
    n_mol = len(ctx["mols"])
    z_h2 = np.zeros(len(sl_idx), dtype=np.float64)
    z_h1 = np.zeros(len(sl_idx), dtype=np.float64)
    order = np.argsort(mol_sl, kind="mergesort")
    m_sorted = mol_sl[order]
    starts = np.searchsorted(m_sorted, np.arange(n_mol))
    ends = np.r_[starts[1:], len(m_sorted)]
    for mi in range(n_mol):
        a, b = int(starts[mi]), int(ends[mi])
        if b - a < 2:
            continue
        idx = order[a:b]
        z_h2[idx] = SR_SCORER._zscore_1d(raw_h2[idx])
        z_h1[idx] = SR_SCORER._zscore_1d(raw_h1[idx])

    prior = np.nan_to_num(cand["prior"].to_numpy(dtype=np.float64), nan=0.0)
    spec = ctx.get("spec") or {}
    a_w = float(combiner.resolve(spec.get("weight_set")).get("a", 0.0)) if spec.get("weight_set") else 0.0
    fllr = (
        np.nan_to_num(cand["formula_llr"].to_numpy(dtype=np.float64), nan=0.0)
        if "formula_llr" in cand.columns
        else np.zeros(len(cand), dtype=np.float64)
    )
    sp_base_sl = np.nan_to_num(tot_base[sl_idx], nan=0.0) - prior[sl_idx] - a_w * fllr[sl_idx]

    sp_new_sl, bstats = SR_SCORER.apply_variance_locked_blend(
        sp_base_sl, z_h2, z_h1, mol_sl, n_mol, weight=weight, h1_frac=h1_frac
    )
    if float(bstats.get("max_abs_std_ratio_err", 0.0)) > 1e-6:
        raise RuntimeError(f"Variance lock violated: {bstats}")
    tot_new = tot_base.copy()
    tot_new[sl_idx] = tot_base[sl_idx] + (sp_new_sl - sp_base_sl)
    return tot_new, lib_v, cut_v
