"""Official `judge.py cube --hook` for LCHO-04 (`exp-lcho-04-sinkhorn-flare`).

Stacks LCHO-04's strict 5-fold nested OOF delta (`oof_scores.parquet`) directly on top of
`wave_d_s4_t1a_v2_t1c` (`apply_t1a_v2_t1c`) with 0.0% prior shrinkage and exact zero delta
on all non-light-CHO, singleton, non-shortlisted, and non-Top-25 rows.

Strictly dev folds 0-4 only (refuses CASMI).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c

_DEFAULT_OOF_PATH = Path(__file__).resolve().parent / "oof_scores.parquet"
_CACHE: dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}


def _load_oof_by_ds(oof_path: Path) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    key = str(oof_path.resolve())
    if key not in _CACHE:
        df = pq.read_table(
            oof_path,
            columns=["dataset", "molecule_id", "orig_row", "oof_delta"],
        ).to_pandas()
        by_ds: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for ds, grp in df.groupby("dataset", sort=False):
            by_ds[str(ds)] = (
                grp["molecule_id"].astype(str).to_numpy(),
                grp["orig_row"].to_numpy(np.int64),
                grp["oof_delta"].to_numpy(np.float64),
            )
        _CACHE[key] = by_ds
    return _CACHE[key]


def apply_lcho04_oof(ds: str, ctx: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None, float | np.ndarray]:
    """Stack LCHO-04 nested OOF delta onto `wave_d_s4_t1a_v2_t1c`."""
    if "casmi" in str(ds).lower():
        raise PermissionError(f"STRICT CASMI LOCK: LCHO-04 cube hook refused dataset {ds!r}")

    tot_base, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
    spec = ctx.get("spec") or {}
    oof_path = Path(spec["hook_oof_path"]) if spec.get("hook_oof_path") else _DEFAULT_OOF_PATH
    by_ds = _load_oof_by_ds(oof_path)
    if ds not in by_ds:
        return tot_base, lib_v, cut_v

    mids_ref, orig_ref, delta_ref = by_ds[ds]
    cands = ctx["candidates"]
    mids_cur = cands["molecule_id"].astype(str).to_numpy()
    orig_cur = cands["orig_row"].to_numpy(np.int64)

    if len(mids_cur) == len(mids_ref) and (orig_cur == orig_ref).all() and (mids_cur == mids_ref).all():
        delta = delta_ref
    else:
        lookup = dict(zip(zip(mids_ref.tolist(), orig_ref.tolist()), delta_ref.tolist()))
        delta = np.array(
            [lookup.get((m, int(r)), 0.0) for m, r in zip(mids_cur.tolist(), orig_cur.tolist())],
            dtype=np.float64,
        )

    return tot_base + delta, lib_v, cut_v
