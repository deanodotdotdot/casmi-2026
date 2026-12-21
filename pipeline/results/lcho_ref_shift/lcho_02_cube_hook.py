"""Official `judge.py cube --hook` for LCHO-02 (`exp-lcho-02-ref-double-diff`).

Composes the frozen `wave_d_s4_t1a_v2_t1c` baseline (`apply_t1a_v2_t1c`) with the
aligned 396,292-row `oof_scores.parquet` (`tot_new = tot_base + oof_delta`, `0.0%` shrinkage).
Strictly dev folds 0-4 only (refuses CASMI).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c

OOF_SCORES_PATH = Path(__file__).resolve().parent / "oof_scores.parquet"
_CACHE: dict[str, dict[str, np.ndarray]] = {}


def _load_oof_by_ds(path: Path) -> dict[str, np.ndarray]:
    key = str(path.resolve())
    if key not in _CACHE:
        df = pq.read_table(path, columns=["dataset", "orig_row", "oof_delta"]).to_pandas()
        by_ds: dict[str, np.ndarray] = {}
        for ds, grp in df.groupby("dataset", sort=False):
            by_ds[str(ds)] = grp["oof_delta"].to_numpy(dtype=np.float64)
        _CACHE[key] = by_ds
    return _CACHE[key]


def apply_lcho_02(ds: str, ctx: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None, float | np.ndarray]:
    if "casmi" in str(ds).lower():
        raise PermissionError(f"STRICT CASMI LOCK: LCHO-02 hook refused dataset {ds!r}")
    tot_base, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
    spec = ctx.get("spec") or {}
    oof_path = Path(spec["hook_oof_parquet"]) if spec.get("hook_oof_parquet") else OOF_SCORES_PATH
    by_ds = _load_oof_by_ds(oof_path)
    delta = by_ds.get(str(ds))
    if delta is None:
        return tot_base, lib_v, cut_v
    if len(delta) != len(tot_base):
        raise ValueError(f"LCHO-02 delta length {len(delta)} != tot_base length {len(tot_base)} on {ds}")
    scale = float(spec.get("hook_scale", 1.0))
    return tot_base + scale * delta, lib_v, cut_v
