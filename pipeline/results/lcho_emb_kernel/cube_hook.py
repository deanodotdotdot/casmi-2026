"""Official `judge.py cube --hook` for LCHO-09 composing `apply_t1a_v2_t1c` + OOF delta.

Strictly dev folds 0-4 only (refuses CASMI). Zero prior shrinkage (`tot_new = tot_base + oof_delta`).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c

DEFAULT_OOF_PARQUET = Path(__file__).resolve().parent / "oof_scores.parquet"
_OOF_CACHE: dict[str, dict[str, np.ndarray]] = {}


def _load_oof_delta_map(oof_parquet: Path) -> dict[str, np.ndarray]:
    key = str(oof_parquet.resolve())
    if key not in _OOF_CACHE:
        df = pq.read_table(oof_parquet, columns=["dataset", "oof_delta"]).to_pandas()
        mp: dict[str, np.ndarray] = {}
        for ds, grp in df.groupby("dataset", sort=False):
            mp[str(ds)] = grp["oof_delta"].to_numpy(dtype=np.float64)
        _OOF_CACHE[key] = mp
    return _OOF_CACHE[key]


def cube_hook_oof(ds: str, ctx: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None, float | np.ndarray]:
    """Compose `wave_d_s4_t1a_v2_t1c` followed by LCHO-09 OOF delta."""
    if "casmi" in str(ds).lower():
        raise PermissionError(f"STRICT CASMI LOCK: LCHO-09 hook refused dataset {ds!r}")
    tot_base, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
    oof_path = Path(ctx.get("spec", {}).get("hook_oof_parquet") or DEFAULT_OOF_PARQUET)
    delta_map = _load_oof_delta_map(oof_path)
    delta = delta_map.get(str(ds))
    if delta is None or len(delta) != len(tot_base):
        raise RuntimeError(
            f"LCHO-09 OOF delta length mismatch for {ds!r}: got {None if delta is None else len(delta)} vs {len(tot_base)}"
        )
    return tot_base + delta, lib_v, cut_v
