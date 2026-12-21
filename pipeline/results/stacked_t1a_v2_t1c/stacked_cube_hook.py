"""Official `judge.py cube --hook` for stacked `wave_d_s4_t1a_v2_t1c`:
1. Track 1A Phase 2 safer hard-promotion library rule (`apply_t1a_v2_library`)
2. Track 1C confidence-gated biosynthetic-delta batch molecular networking (`cube_hook_recommended`)

Strictly dev folds 0–4 only (refuses CASMI). Zero ground-truth labels read.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.results.track1a_library_v2.t1a_v2_cube_hook import apply_t1a_v2_library


def apply_t1a_v2_t1c(ds: str, ctx: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None, float | np.ndarray]:
    """Compose Track 1A v2 library rule followed by Track 1C `RECOMMENDED_CONFIG` batch networking."""
    if "casmi" in str(ds).lower():
        raise PermissionError(f"STRICT CASMI LOCK: stacked hook refused dataset {ds!r}")
    tot, lib_v, cut_v = apply_t1a_v2_library(ds, ctx)
    ctx_next = dict(ctx)
    ctx_next["tot"] = tot
    ctx_next["lib_sim"] = lib_v
    ctx_next["lib_cut"] = cut_v
    return BDN.cube_hook_recommended(ds, ctx_next)
