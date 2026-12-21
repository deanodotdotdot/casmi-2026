"""Official `judge.py cube --hook` for `QM-03` (`wave_d_s4_t1a_v2_t1c` + OOF Adduct Chelation & Dehydration)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c

OOF_PARQUET = Path(__file__).resolve().parent / "oof_scores.parquet"
_DELTA_CACHE: dict[str, dict[tuple[str, str, int], float]] | None = None


def _load_deltas(oof_path: Path = OOF_PARQUET) -> dict[str, dict[tuple[str, str, int], float]]:
    global _DELTA_CACHE
    if _DELTA_CACHE is None:
        df = pd.read_parquet(
            oof_path,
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
    return _DELTA_CACHE


def reset_delta_cache() -> None:
    """Clear the module-level OOF delta cache (useful for tests)."""
    global _DELTA_CACHE
    _DELTA_CACHE = None


def apply_qm03_oof(ds: str, ctx: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None, float | np.ndarray]:
    """Apply `wave_d_s4_t1a_v2_t1c` then add frozen 5-fold OOF `QM-03` delta (0% prior shrinkage)."""
    if "casmi" in str(ds).lower():
        raise PermissionError(f"STRICT CASMI LOCK: QM-03 hook refused dataset {ds!r}")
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
