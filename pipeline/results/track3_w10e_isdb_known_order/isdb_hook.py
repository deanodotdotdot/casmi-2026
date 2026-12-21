"""Official judge.py cube hook for strictly deconfounded ISDB v5.0.0 order scoring.

Supports:
  - `hook_scores_parquet`: path to aligned 396,292-row `isdb_scores.parquet`
  - `hook_col`: column name (`isdb_hybrid_centered`, `isdb_hybrid_z`, `isdb_hybrid_shuffled_centered`, etc.)
  - `hook_w`: scalar non-negative weight (used if `hook_oof_json` is not set)
  - `hook_oof_json`: path to JSON mapping fold ("0".."4") -> non-negative weight (strictly 5-fold OOF)
  - `hook_slope_w`: optional non-negative weight on `isdb_slope_centered`
  - `hook_mode`:
      * "additive" (default): adds `w * col` to `tot` on shortlisted rows (zero mean shift over covered, 0.0 on uncovered)
      * "covered_only_swap": ultra-strict rank-preserving swap ONLY among `has_isdb_pol == True` candidates
        within each molecule (literally 0 rank crossings between covered and uncovered candidates!)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

_CACHE: dict[str, dict[str, Any]] = {}


def _load_table(path: str) -> dict[str, np.ndarray]:
    if path not in _CACHE:
        df = pq.read_table(path).to_pandas()
        _CACHE[path] = {
            "orig_row": df["orig_row"].to_numpy(np.int64),
            "has_isdb_pol": df["has_isdb_pol"].to_numpy(bool),
            "isdb_covered_count": df["isdb_covered_count"].to_numpy(np.int32),
            "isdb_hybrid_centered": df["isdb_hybrid_centered"].to_numpy(np.float64),
            "isdb_hybrid_z": df["isdb_hybrid_z"].to_numpy(np.float64),
            "isdb_maxe_centered": df["isdb_maxe_centered"].to_numpy(np.float64),
            "isdb_slope_centered": df["isdb_slope_centered"].to_numpy(np.float64),
            "isdb_hybrid_shuffled_centered": df["isdb_hybrid_shuffled_centered"].to_numpy(np.float64),
        }
    return _CACHE[path]


def _load_oof_weights(path: str) -> dict[str, float]:
    key = f"oof::{path}"
    if key not in _CACHE:
        _CACHE[key] = json.loads(Path(path).read_text(encoding="utf-8"))
    return _CACHE[key]


def apply_isdb_hook(ds: str, ctx: dict[str, Any]) -> tuple[np.ndarray, Any, Any]:
    spec = ctx["spec"]
    scores_path = str(spec["hook_scores_parquet"])
    col = str(spec.get("hook_col", "isdb_hybrid_centered"))
    mode = str(spec.get("hook_mode", "additive"))
    slope_w = float(spec.get("hook_slope_w", 0.0))
    if slope_w < 0.0:
        raise ValueError(f"hook_slope_w must be >= 0, got {slope_w}")

    tbl = _load_table(scores_path)
    cands = ctx["candidates"]
    row_idx = cands.index.to_numpy(np.int64)
    feat = tbl[col][row_idx]
    slope = tbl["isdb_slope_centered"][row_idx]
    has_isdb = tbl["has_isdb_pol"][row_idx]

    tot = np.asarray(ctx["tot"], dtype=np.float64).copy()
    short_raw = np.asarray(ctx["short"])
    if short_raw.dtype == bool and len(short_raw) == len(tot):
        short_mask = short_raw
    else:
        short_mask = np.zeros(len(tot), dtype=bool)
        short_mask[short_raw.astype(np.int64)] = True
    mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
    molecules = ctx["molecules"]

    oof_path = spec.get("hook_oof_json")
    if oof_path:
        oof_map = _load_oof_weights(str(oof_path))
        folds = molecules["fold"].astype(str).to_numpy()
        w_per_mol = np.array([max(0.0, float(oof_map.get(f, 0.0))) for f in folds], dtype=np.float64)
        w_row = w_per_mol[mol_arr]
    else:
        w_scalar = float(spec.get("hook_w", 0.0))
        if w_scalar < 0.0:
            raise ValueError(f"hook_w must be >= 0, got {w_scalar}")
        w_row = np.full(len(tot), w_scalar, dtype=np.float64)

    delta = np.where(short_mask & has_isdb, w_row * feat + slope_w * slope, 0.0)

    if mode == "additive":
        tot = tot + delta
        return tot, ctx["lib_sim"], ctx["lib_cut"]

    if mode == "covered_only_swap":
        # Ultra-strict: keep the exact sorted tot values occupied by covered candidates
        # within each molecule, and re-assign them in order of (tot + delta) strictly among covered candidates.
        # Uncovered candidates NEVER change rank relative to covered candidates!
        n_mols = len(molecules)
        # mol_arr is grouped by molecule in dev04_cube, use argsort to be safe
        order_m = np.argsort(mol_arr, kind="mergesort")
        m_sorted = mol_arr[order_m]
        starts = np.searchsorted(m_sorted, np.arange(n_mols))
        ends = np.r_[starts[1:], len(m_sorted)]
        for mi in range(n_mols):
            idx_g = order_m[starts[mi] : ends[mi]]
            cov = idx_g[short_mask[idx_g] & has_isdb[idx_g]]
            if len(cov) < 2:
                continue
            orig_vals_desc = np.sort(tot[cov])[::-1]
            new_order = np.argsort(-(tot[cov] + delta[cov]), kind="mergesort")
            tot[cov[new_order]] = orig_vals_desc
        return tot, ctx["lib_sim"], ctx["lib_cut"]

    raise ValueError(f"unsupported hook_mode: {mode!r}")
