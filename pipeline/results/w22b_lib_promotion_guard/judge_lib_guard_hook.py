#!/usr/bin/env python3
"""Official `judge.py cube` hook for Wave 22B `library_promotion_guard=a4b_dem_b2_s25_t95` on exact `0.501`.

Matches production `pipeline/isomer_rank/library_match.py::order_with_promotion_guard` to `0.000e+00`:
  1. Runs exact `0.501` (`w18_0500_lse_fiora_v2`: `LSE` up-to-16 + `FIORA v2` + `t1a_v2` + `BDN`) via
     `judge_lse_fiora_hook.apply_lse_fiora_v2`.
  2. Leaves `mode == "nolib"` and non-promoted rows (`lib < cut`) 100% untouched (0% prior shrinkage).
  3. For borderline promoted hits (`cut <= lib < 0.95`), adds calibrated finite log-odds bonus
     `B(c) = 2.0 + 25.0 * (lib(c) - cut(c))` from `library_match.PROMO_GUARD_SPECS["a4b_dem_b2_s25_t95"]`
     to `tot_post` and passes only hard-locked (`lib >= 0.95`) rows as `lib_v` to `judge.py`'s `score.order(...)`.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from pipeline.isomer_rank import library_match as LM
from pipeline.results.w18b_c2a_fiora_ik14_v2 import judge_lse_fiora_hook as BASE_HOOK


def apply_promotion_guard_to_hook_outputs(
    tot_post: np.ndarray,
    lib_m: np.ndarray | None,
    cut_m: float | np.ndarray,
    *,
    mode: str,
    guard: str = "a4b_dem_b2_s25_t95",
) -> tuple[np.ndarray, np.ndarray | None, float | np.ndarray]:
    """Transform `(tot_post, lib_m, cut_m)` so `score.order(...)` matches `order_with_promotion_guard` bit-for-bit."""
    g = LM.validate_library_promotion_guard(guard, library_mode="fragment_max")
    if mode == "nolib" or g is None or lib_m is None or len(tot_post) == 0:
        return tot_post, lib_m, cut_m
    spec = LM.PROMO_GUARD_SPECS[g]
    b0 = float(spec["base_bonus"])
    b1 = float(spec["slope"])
    tau_lock = float(spec["lock_cutoff"])

    tot_arr = np.asarray(tot_post, dtype=np.float64)
    tot_clean = np.nan_to_num(tot_arr, nan=-1e9)
    lib_arr = np.asarray(lib_m, dtype=np.float64)
    cut_arr = (
        np.full(len(tot_arr), float(cut_m), dtype=np.float64)
        if np.ndim(cut_m) == 0
        else np.asarray(cut_m, dtype=np.float64)
    )
    raw_prom = np.isfinite(lib_arr) & (lib_arr >= cut_arr)
    if not raw_prom.any():
        return tot_arr, None, cut_m

    hard_mask = raw_prom & (lib_arr >= tau_lock)
    soft_mask = raw_prom & (~hard_mask)
    bonus = np.where(soft_mask, b0 + b1 * np.maximum(0.0, np.nan_to_num(lib_arr, nan=0.0) - cut_arr), 0.0)
    eff_score = np.where(soft_mask, tot_clean + bonus, tot_arr)
    hard_lib = np.where(hard_mask, lib_arr, np.nan)
    return eff_score, hard_lib, cut_arr


def apply_lse_fiora_a4b_dem(ds: str, ctx: dict[str, Any]):
    """Official `judge.py cube` hook: `w18_0500_lse_fiora_v2` + `library_promotion_guard=a4b_dem_b2_s25_t95`."""
    tot_post, lib_m, cut_m = BASE_HOOK.apply_lse_fiora_v2(ds, ctx)
    return apply_promotion_guard_to_hook_outputs(
        tot_post,
        lib_m,
        cut_m,
        mode=str(ctx["mode"]),
        guard="a4b_dem_b2_s25_t95",
    )
