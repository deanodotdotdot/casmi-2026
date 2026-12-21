"""Official `judge.py cube --hook` for LCHO-05 (`exp-lcho-05-pairwise-bt`).

Applies `apply_t1a_v2_t1c` (Track 1A v2 + Track 1C) followed by the strictly out-of-fold
within-formula-centered LCHO-05 Bradley-Terry delta (`oof_scores.parquet`).
Strictly dev folds 0-4 only (refuses CASMI). Zero ground-truth labels read.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c

DEFAULT_OOF_PARQUET = Path(__file__).resolve().parent / "oof_scores.parquet"
_OOF_CACHE: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}


def _load_oof_by_dataset(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    key = str(path.resolve())
    if key not in _OOF_CACHE:
        df = pq.read_table(path, columns=["dataset", "orig_row", "oof_delta"]).to_pandas()
        by_ds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for ds, grp in df.groupby("dataset", sort=False):
            by_ds[str(ds)] = (
                grp["orig_row"].to_numpy(np.int64),
                grp["oof_delta"].to_numpy(np.float64),
            )
        _OOF_CACHE[key] = by_ds
    return _OOF_CACHE[key]


def apply_lcho_05(ds: str, ctx: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None, float | np.ndarray]:
    """Compose `apply_t1a_v2_t1c` + strictly OOF `oof_delta` from `oof_scores.parquet`."""
    if "casmi" in str(ds).lower():
        raise PermissionError(f"STRICT CASMI LOCK: LCHO-05 hook refused dataset {ds!r}")
    tot_base, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
    spec = ctx.get("spec") or {}
    oof_path = Path(spec.get("hook_oof_parquet", str(DEFAULT_OOF_PARQUET)))
    by_ds = _load_oof_by_dataset(oof_path)
    if str(ds) not in by_ds:
        return tot_base, lib_v, cut_v
    ref_orig, ref_delta = by_ds[str(ds)]
    cand_orig = ctx["candidates"]["orig_row"].to_numpy(np.int64)
    if len(cand_orig) == len(ref_orig) and (cand_orig == ref_orig).all():
        delta = ref_delta
    else:
        mp = dict(zip(ref_orig.tolist(), ref_delta.tolist()))
        delta = np.array([mp.get(int(r), 0.0) for r in cand_orig], dtype=np.float64)
    return tot_base + delta, lib_v, cut_v
