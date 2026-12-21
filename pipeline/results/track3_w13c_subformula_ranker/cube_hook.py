"""Official `judge.py cube --hook` for `W13-C1` (`wave_d_s4_t1a_v2_t1c` + 5-fold OOF `w >= 0` 5th spectral channel).

STRICT CASMI LOCK:
  - Refuses any dataset containing `"casmi"` with `PermissionError`.
  - Applies `wave_d_s4_t1a_v2_t1c` with 0% prior shrinkage and frozen priors, then adds the
    precomputed 5-fold OOF `w >= 0` `W13-C1` z-scored spectral delta from `oof_scores.parquet`
    (or `W13C1_OOF_PARQUET` env var).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c

DEFAULT_OOF_PARQUET = Path(__file__).resolve().parent / "oof_scores.parquet"
_DELTA_CACHE: dict[str, dict[tuple[str, str, int], float]] | None = None
_CACHE_PATH: Path | None = None


def _resolve_oof_path() -> Path:
    env_p = os.environ.get("W13C1_OOF_PARQUET")
    return Path(env_p) if env_p else DEFAULT_OOF_PARQUET


def _load_deltas(oof_path: Path | None = None) -> dict[str, dict[tuple[str, str, int], float]]:
    global _DELTA_CACHE, _CACHE_PATH
    target = Path(oof_path) if oof_path is not None else _resolve_oof_path()
    if _DELTA_CACHE is None or _CACHE_PATH != target:
        df = pd.read_parquet(
            target,
            columns=["dataset", "molecule_id", "key", "orig_row", "oof_delta"],
        )
        cache: dict[str, dict[tuple[str, str, int], float]] = {}
        for ds, grp in df.groupby("dataset", sort=False):
            mids = grp["molecule_id"].astype(str).to_numpy()
            keys = grp["key"].astype(str).to_numpy()
            rows = grp["orig_row"].to_numpy(dtype=np.int64)
            vals = grp["oof_delta"].to_numpy(dtype=np.float64)
            nz = np.flatnonzero(vals != 0.0)
            cache[str(ds)] = {(mids[i], keys[i], int(rows[i])): float(vals[i]) for i in nz}
        _DELTA_CACHE = cache
        _CACHE_PATH = target
    return _DELTA_CACHE


def reset_delta_cache() -> None:
    """Clear the module-level OOF delta cache (useful for tests)."""
    global _DELTA_CACHE, _CACHE_PATH
    _DELTA_CACHE = None
    _CACHE_PATH = None


def apply_w13c1_oof(ds: str, ctx: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None, float | np.ndarray]:
    """Apply `wave_d_s4_t1a_v2_t1c` then add frozen 5-fold OOF `W13-C1` spectral delta (w >= 0, 0% prior shrinkage)."""
    if "casmi" in str(ds).lower():
        raise PermissionError(f"STRICT CASMI LOCK: W13-C1 hook refused dataset {ds!r}")
    tot_base, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
    ds_map = _load_deltas().get(str(ds), {})
    if not ds_map:
        return tot_base, lib_v, cut_v
    cand = ctx["candidates"]
    mids = cand["molecule_id"].astype(str).to_numpy()
    keys = cand["key"].astype(str).to_numpy()
    rows = cand["orig_row"].to_numpy(dtype=np.int64)
    delta = np.array(
        [ds_map.get((mids[i], keys[i], int(rows[i])), 0.0) for i in range(len(cand))],
        dtype=np.float64,
    )
    return tot_base + delta, lib_v, cut_v


_VARLOCK_CACHE: dict[str, dict[tuple[str, str, int], tuple[float, float]]] | None = None
_VARLOCK_PATH: Path | None = None


def _load_z_scores(path: Path) -> dict[str, dict[tuple[str, str, int], tuple[float, float]]]:
    global _VARLOCK_CACHE, _VARLOCK_PATH
    if _VARLOCK_CACHE is None or _VARLOCK_PATH != path:
        df = pd.read_parquet(
            path,
            columns=["dataset", "molecule_id", "key", "orig_row", "z_h2", "z_h1_bce"],
        )
        cache: dict[str, dict[tuple[str, str, int], tuple[float, float]]] = {}
        for ds, grp in df.groupby("dataset", sort=False):
            mids = grp["molecule_id"].astype(str).to_numpy()
            keys = grp["key"].astype(str).to_numpy()
            rows = grp["orig_row"].to_numpy(dtype=np.int64)
            zh2 = grp["z_h2"].to_numpy(dtype=np.float64)
            zh1 = grp["z_h1_bce"].to_numpy(dtype=np.float64)
            cache[str(ds)] = {
                (mids[i], keys[i], int(rows[i])): (float(zh2[i]), float(zh1[i]))
                for i in range(len(grp))
            }
        _VARLOCK_CACHE = cache
        _VARLOCK_PATH = path
    return _VARLOCK_CACHE


def apply_w13c1_varlock(ds: str, ctx: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None, float | np.ndarray]:
    """Apply `wave_d_s4_t1a_v2_t1c` + exact per-mol variance-locked W13-C1 blend (`0%` prior shrinkage)."""
    if "casmi" in str(ds).lower():
        raise PermissionError(f"STRICT CASMI LOCK: W13-C1 varlock hook refused dataset {ds!r}")
    from pipeline.isomer_rank import combiner
    from pipeline.subformula_ranker.scorer import apply_variance_locked_blend

    tot_base, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
    weight = float(os.environ.get("W13C1_WEIGHT", "0.015"))
    h1_frac = float(os.environ.get("W13C1_H1_FRAC", "0.25"))
    if weight == 0.0:
        return tot_base, lib_v, cut_v

    pq_env = os.environ.get("W13C1_SCORES_PARQUET")
    if not pq_env:
        raise ValueError("W13C1_SCORES_PARQUET env var must point to w13c1_v2_dev04_scores.parquet")
    ds_map = _load_z_scores(Path(pq_env)).get(str(ds), {})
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
    zh2 = np.zeros(len(sl_idx), dtype=np.float64)
    zh1 = np.zeros(len(sl_idx), dtype=np.float64)
    for j, r in enumerate(sl_idx):
        pair = ds_map.get((mids[r], keys[r], int(rows[r])))
        if pair is not None:
            zh2[j], zh1[j] = pair

    prior = np.nan_to_num(cand["prior"].to_numpy(dtype=np.float64), nan=0.0)
    spec = ctx.get("spec") or {}
    a_w = float(combiner.resolve(spec.get("weight_set")).get("a", 0.0)) if spec.get("weight_set") else 0.0
    fllr = np.nan_to_num(cand["formula_llr"].to_numpy(dtype=np.float64), nan=0.0) if "formula_llr" in cand.columns else np.zeros(len(cand), dtype=np.float64)
    sp_base_sl = np.nan_to_num(tot_base[sl_idx], nan=0.0) - prior[sl_idx] - a_w * fllr[sl_idx]

    mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
    n_mol = len(ctx["mols"])
    sp_new_sl, _ = apply_variance_locked_blend(
        sp_base_sl, zh2, zh1, mol_arr[sl_idx], n_mol, weight=weight, h1_frac=h1_frac
    )
    tot_new = tot_base.copy()
    tot_new[sl_idx] = tot_base[sl_idx] + (sp_new_sl - sp_base_sl)
    return tot_new, lib_v, cut_v
