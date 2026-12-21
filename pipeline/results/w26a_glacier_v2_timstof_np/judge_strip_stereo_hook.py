#!/usr/bin/env python3
"""Official `judge.py cube --tier dev04` hook for Follow-Up 1 (`glacier_strip_stereo=True`, FLARE untouched).

Usage after Follow-Up 1 A100 delta scoring:
  .venv/bin/python -I pipeline/evaluation/judge.py cube \\
    --tier dev04 \\
    --baseline wave_d_s4_t1a \\
    --preset wave_d_s4_t1a \\
    --hook pipeline.results.w26a_glacier_v2_timstof_np.judge_strip_stereo_hook:apply_strip_stereo_0501 \\
    --branch w26a-glacier-v2-timstof-np \\
    --track track3 \\
    --out-json pipeline/results/w26a_glacier_v2_timstof_np/judge_f1_strip_stereo_0501.json
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.isomer_rank import batch_delta_net as BDN  # noqa: E402
from pipeline.isomer_rank import combiner as rank_combiner  # noqa: E402
from pipeline.paths import OUT  # noqa: E402
from pipeline.results.track1a_library_v2.t1a_v2_cube_hook import apply_t1a_v2_library  # noqa: E402
from pipeline.results.w22b_lib_promotion_guard.judge_lib_guard_hook import (  # noqa: E402
    apply_promotion_guard_to_hook_outputs,
)
from pipeline.results.w26a_glacier_v2_timstof_np.eval_w26a_stage1 import (  # noqa: E402
    DEFAULT_UP16_PACK,
    DEFAULT_UP16_SCORED,
    DEFAULT_W18B_SCORES,
    load_stack_context,
    merge_holdout_glacier_overlay,
)

F1_DELTA_DIR = Path(os.environ.get("W26A_F1_DELTA_DIR", str(OUT / "w26a_glacier_v2_timstof_np" / "followup1_out")))
_CACHE: dict[str, Any] = {}


def _ensure_loaded() -> dict[str, Any]:
    if _CACHE:
        return _CACHE
    ctx = load_stack_context(
        up16_pack_dir=DEFAULT_UP16_PACK,
        up16_scored_dir=DEFAULT_UP16_SCORED,
        w18b_scores_pq=DEFAULT_W18B_SCORES,
    )
    sl_full = ctx["sl_full"]
    pos_pq = F1_DELTA_DIR / "per_scan_glacier_strip_stereo_positive.parquet"
    neg_pq = F1_DELTA_DIR / "per_scan_glacier_strip_stereo_negative.parquet"
    g2_base = ctx["pool_glacier_per_scan"](ctx["ps_g2_base"]["g2_hybrid"].to_numpy(np.float64))
    ps_both = merge_holdout_glacier_overlay(
        ctx["ps_g2_base"],
        pos_pq=pos_pq if pos_pq.is_file() else None,
        neg_pq=neg_pq if neg_pq.is_file() else None,
        col="g2_hybrid",
    )
    g2_both = ctx["pool_glacier_per_scan"](ps_both)
    ps_pos = merge_holdout_glacier_overlay(
        ctx["ps_g2_base"],
        pos_pq=pos_pq if pos_pq.is_file() else None,
        neg_pq=None,
        col="g2_hybrid",
    )
    g2_pos = ctx["pool_glacier_per_scan"](ps_pos)

    def _to_lut(sp_arr: np.ndarray) -> dict[tuple[str, str, str, int], float]:
        return {
            (str(d), str(m), str(k), int(r)): float(v)
            for d, m, k, r, v in zip(
                sl_full["dataset"], sl_full["molecule_id"], sl_full["key"], sl_full["orig_row"], sp_arr
            )
        }

    w_ship = rank_combiner.resolve(J.ENS4_WEIGHT_SET)
    _CACHE["a_w"] = float(w_ship["a"])
    _CACHE["f_w"] = float(w_ship["f"])
    _CACHE["l_w"] = max(0.0, float(w_ship["l"]))
    _CACHE["an_w"] = float(w_ship["an"])
    _CACHE["lut_base"] = _to_lut(ctx["build_sp_from_glacier"](g2_base, fiora_alpha=0.14))
    _CACHE["lut_strip_both"] = _to_lut(ctx["build_sp_from_glacier"](g2_both, fiora_alpha=0.14))
    _CACHE["lut_strip_pos"] = _to_lut(ctx["build_sp_from_glacier"](g2_pos, fiora_alpha=0.14))
    return _CACHE


def _apply(ds: str, ctx: dict[str, Any], lut_key: str, *, use_w22b: bool):
    c = _ensure_loaded()
    lut = c[lut_key]
    sub = ctx["candidates"]
    short = ctx["short"]
    tot = ctx["tot"].copy()
    prior_sl = np.nan_to_num(sub["prior"].to_numpy(np.float64)[short], nan=0.0)
    fllr_sl = np.nan_to_num(sub["formula_llr_fix3"].to_numpy(np.float64)[short], nan=0.0)
    fla_sl = (
        c["f_w"] * np.nan_to_num(sub["raw_frag_v2"].to_numpy(np.float64)[short], nan=0.0)
        + c["l_w"] * np.nan_to_num(sub["raw_loss_v2"].to_numpy(np.float64)[short], nan=0.0)
        + c["an_w"] * np.nan_to_num(sub["raw_ana"].to_numpy(np.float64)[short], nan=0.0)
    )
    mids = sub["molecule_id"].astype(str).to_numpy()[short]
    keys = sub["key"].astype(str).to_numpy()[short]
    orows = sub["orig_row"].to_numpy(np.int64)[short]
    dev_mids = set(ctx["molecules"].loc[ctx["molecules"]["is_dev04"].astype(bool), "molecule_id"].astype(str).tolist())
    matched = np.zeros(len(short), dtype=bool)
    sp_vals = np.zeros(len(short), dtype=np.float64)
    for j in range(len(short)):
        v = lut.get((str(ds), str(mids[j]), str(keys[j]), int(orows[j])))
        if v is not None:
            sp_vals[j] = v
            matched[j] = True
        elif str(mids[j]) in dev_mids:
            raise KeyError(f"Missing is_dev04 row ({ds}, {mids[j]}, {keys[j]}, {orows[j]})")
    m_rows = short[matched]
    tot[m_rows] = prior_sl[matched] + c["a_w"] * fllr_sl[matched] + fla_sl[matched] + sp_vals[matched]
    ctx2 = dict(ctx)
    ctx2["tot"] = tot
    if ctx["mode"] != "nolib":
        tot, lib_v, cut_v = apply_t1a_v2_library(ds, ctx2)
        ctx2["tot"], ctx2["lib_sim"], ctx2["lib_cut"] = tot, lib_v, cut_v
    tot_post, lib_m, cut_m = BDN.cube_hook_recommended(ds, ctx2)
    if use_w22b:
        return apply_promotion_guard_to_hook_outputs(tot_post, lib_m, cut_m, mode=str(ctx["mode"]), guard="a4b_dem_b2_s25_t95")
    return tot_post, lib_m, cut_m


def apply_base_0501(ds: str, ctx: dict[str, Any]):
    return _apply(ds, ctx, "lut_base", use_w22b=False)


def apply_strip_stereo_0501(ds: str, ctx: dict[str, Any]):
    return _apply(ds, ctx, "lut_strip_both", use_w22b=False)


def apply_strip_stereo_pos_0501(ds: str, ctx: dict[str, Any]):
    return _apply(ds, ctx, "lut_strip_pos", use_w22b=False)


def apply_strip_stereo_w22b(ds: str, ctx: dict[str, Any]):
    return _apply(ds, ctx, "lut_strip_both", use_w22b=True)
