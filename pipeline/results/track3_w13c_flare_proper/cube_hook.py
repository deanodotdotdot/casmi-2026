"""Official `judge.py cube --hook` for `W13-C2` (`FLARE v3_proper`) solo & 6-channel joint with `W13-C1` v2.

STRICT CASMI LOCK:
  - Refuses any dataset containing `"casmi"` with `PermissionError`.
  - Applies `wave_d_s4_t1a_v2_t1c` (0% prior shrinkage, frozen priors), then optionally applies
    `W13-C1` v2 (`W13C1_WEIGHT`, `W13C1_H1_FRAC`) and/or `W13-C2` (`W13C2_WEIGHT`, `W13C2_MODE`)
    via exact per-molecule variance-locked blending (`stdR == 1.0000`, `0%` prior shrinkage, `w >= 0`).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c

_C2_CACHE: dict[str, dict[tuple[str, str, int], tuple[float, float]]] | None = None
_C2_CACHE_PATH: Path | None = None


def _load_c2_z_scores(path: Path) -> dict[str, dict[tuple[str, str, int], tuple[float, float]]]:
    global _C2_CACHE, _C2_CACHE_PATH
    if _C2_CACHE is None or _C2_CACHE_PATH != path:
        df = pd.read_parquet(
            path,
            columns=["dataset", "molecule_id", "key", "orig_row", "z_combined", "z_maxsim"],
        )
        cache: dict[str, dict[tuple[str, str, int], tuple[float, float]]] = {}
        for ds, grp in df.groupby("dataset", sort=False):
            mids = grp["molecule_id"].astype(str).to_numpy()
            keys = grp["key"].astype(str).to_numpy()
            rows = grp["orig_row"].to_numpy(dtype=np.int64)
            zc = grp["z_combined"].to_numpy(dtype=np.float64)
            zm = grp["z_maxsim"].to_numpy(dtype=np.float64)
            cache[str(ds)] = {
                (mids[i], keys[i], int(rows[i])): (float(zc[i]), float(zm[i]))
                for i in range(len(grp))
            }
        _C2_CACHE = cache
        _C2_CACHE_PATH = path
    return _C2_CACHE


def _variance_locked_blend_1d(
    sp_base: np.ndarray,
    z_new: np.ndarray,
    mol_arr: np.ndarray,
    n_mol: int,
    weight: float,
) -> np.ndarray:
    """Exact per-molecule mean & sample-std variance-locked blend (`stdR == 1.0000`, `0%` prior shrinkage)."""
    w = float(weight)
    if w <= 0.0:
        return sp_base.copy()
    fin = np.isfinite(sp_base) & np.isfinite(z_new)
    if not fin.any():
        return sp_base.copy()
    mf = mol_arr[fin]
    cnt = np.bincount(mf, minlength=n_mol).astype(np.float64)
    valid = cnt >= 2.0

    rf = sp_base[fin]
    r_mean = np.bincount(mf, weights=rf, minlength=n_mol) / np.maximum(cnt, 1.0)
    r_diff = rf - r_mean[mf]
    r_std = np.sqrt(np.maximum(np.bincount(mf, weights=r_diff * r_diff, minlength=n_mol) / np.maximum(cnt - 1.0, 1.0), 0.0))

    ok = valid & (r_std > 1e-12)
    z_ref = np.where(ok[mf], r_diff / np.where(ok[mf], r_std[mf], 1.0), 0.0)
    raw = (1.0 - w) * z_ref + w * z_new[fin]

    x_mean = np.bincount(mf, weights=raw, minlength=n_mol) / np.maximum(cnt, 1.0)
    x_diff = raw - x_mean[mf]
    x_std = np.sqrt(np.maximum(np.bincount(mf, weights=x_diff * x_diff, minlength=n_mol) / np.maximum(cnt - 1.0, 1.0), 0.0))
    ok2 = ok & (x_std > 1e-12)
    scale = np.where(ok2, r_std / np.where(ok2, x_std, 1.0), 1.0)
    matched = np.where(ok2[mf], r_mean[mf] + x_diff * scale[mf], rf)

    out = sp_base.copy()
    out[fin] = matched
    return out


def apply_w13c2_varlock(ds: str, ctx: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None, float | np.ndarray]:
    """Apply `wave_d_s4_t1a_v2_t1c` + optional `W13-C1` v2 + exact variance-locked `W13-C2` (`0%` prior shrinkage)."""
    if "casmi" in str(ds).lower():
        raise PermissionError(f"STRICT CASMI LOCK: W13-C2 hook refused dataset {ds!r}")
    from pipeline.isomer_rank import combiner

    c1_w = float(os.environ.get("W13C1_WEIGHT", "0.0"))
    if c1_w > 0.0:
        from pipeline.results.track3_w13c_subformula_ranker.cube_hook import apply_w13c1_varlock

        tot_base, lib_v, cut_v = apply_w13c1_varlock(ds, ctx)
    else:
        tot_base, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)

    c2_w = float(os.environ.get("W13C2_WEIGHT", "0.0"))
    if c2_w <= 0.0:
        return tot_base, lib_v, cut_v

    pq_env = os.environ.get("W13C2_SCORES_PARQUET")
    if not pq_env:
        raise ValueError("W13C2_SCORES_PARQUET env var must point to w13c2_final_dev04_scores.parquet")
    mode = os.environ.get("W13C2_MODE", "combined").strip().lower()
    ds_map = _load_c2_z_scores(Path(pq_env)).get(str(ds), {})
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
    z_c2 = np.full(len(sl_idx), np.nan, dtype=np.float64)
    for j, r in enumerate(sl_idx):
        pair = ds_map.get((mids[r], keys[r], int(rows[r])))
        if pair is not None:
            z_c2[j] = pair[1] if mode == "maxsim" else pair[0]

    prior = np.nan_to_num(cand["prior"].to_numpy(dtype=np.float64), nan=0.0)
    spec = ctx.get("spec") or {}
    a_w = float(combiner.resolve(spec.get("weight_set")).get("a", 0.0)) if spec.get("weight_set") else 0.0
    fllr = (
        np.nan_to_num(cand["formula_llr"].to_numpy(dtype=np.float64), nan=0.0)
        if "formula_llr" in cand.columns
        else np.zeros(len(cand), dtype=np.float64)
    )
    sp_base_sl = np.nan_to_num(tot_base[sl_idx], nan=0.0) - prior[sl_idx] - a_w * fllr[sl_idx]

    mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
    n_mol = len(ctx["mols"])
    sp_new_sl = _variance_locked_blend_1d(sp_base_sl, z_c2, mol_arr[sl_idx], n_mol, weight=c2_w)
    tot_new = tot_base.copy()
    tot_new[sl_idx] = tot_base[sl_idx] + (sp_new_sl - sp_base_sl)
    return tot_new, lib_v, cut_v
