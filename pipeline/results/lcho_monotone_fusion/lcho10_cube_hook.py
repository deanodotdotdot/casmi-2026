"""Official `judge.py cube --hook` for LCHO-10 (`exp-lcho-10-monotone-fusion`).

Composes frozen `wave_d_s4_t1a_v2_t1c` (`apply_t1a_v2_t1c`) + aligned `oof_delta` from
`pipeline/results/lcho_monotone_fusion/oof_scores.parquet` (`tot_new = tot_base + oof_delta`,
`0%` prior shrinkage, `w_lcho >= 0`, exact `0.0` outside active light-CHO shortlist groups).

Strict CASMI lock: refuses any CASMI dataset.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c

DEFAULT_OOF_PARQUET = Path(__file__).resolve().parent / "oof_scores.parquet"


@lru_cache(maxsize=4)
def _load_oof_lookup(parquet_path: str) -> dict[str, dict[int, float]]:
    df = pq.read_table(
        Path(parquet_path),
        columns=["dataset", "orig_row", "oof_delta"],
    ).to_pandas()
    out: dict[str, dict[int, float]] = {}
    for ds, grp in df.groupby("dataset", sort=False):
        ds_s = str(ds)
        orig = grp["orig_row"].to_numpy(np.int64)
        delta = grp["oof_delta"].to_numpy(np.float64)
        nz = np.flatnonzero(delta != 0.0)
        out[ds_s] = {int(orig[i]): float(delta[i]) for i in nz}
    return out


def apply_lcho10(ds: str, ctx: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None, float | np.ndarray]:
    """Compose `wave_d_s4_t1a_v2_t1c` followed by LCHO-10 additive within-formula centered delta."""
    if "casmi" in str(ds).lower():
        raise PermissionError(f"STRICT CASMI LOCK: lcho10 hook refused dataset {ds!r}")
    tot_base, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
    spec = ctx.get("spec") or {}
    parquet_path = str(spec.get("hook_oof_parquet") or DEFAULT_OOF_PARQUET)
    ds_map = _load_oof_lookup(parquet_path).get(str(ds), {})
    if not ds_map:
        return tot_base, lib_v, cut_v
    sub = ctx["candidates"]
    orig_rows = sub["orig_row"].to_numpy(np.int64)
    delta = np.fromiter((ds_map.get(int(r), 0.0) for r in orig_rows), dtype=np.float64, count=len(orig_rows))
    tot_new = np.asarray(tot_base, dtype=np.float64) + delta
    return tot_new, lib_v, cut_v
