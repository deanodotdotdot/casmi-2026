#!/usr/bin/env python3
"""Official `judge.py cube --out-json` hook for Wave 26A Stage-1 (`w26a-glacier-v2-timstof-np`).

Substitutes Stage-1 `w26a` GLACIER v2 scores STRICTLY on the 100% leak-free holdout datasets
(`enveda_natural_products` [`enveda_0_4`, 168 mols] and `timsbench_plant_standards` [`timsbench`, 17 mols]),
while keeping `public_natural_products` and `gnps_timstof_stress` at exact shipped GLACIER v2 baseline so
zero in-train molecules can ever enter an official `judge.py` record!

Usage after Colab GPU scoring:
  .venv/bin/python -I pipeline/evaluation/judge.py cube \\
    --tier dev04 \\
    --baseline wave_d_s4_t1a \\
    --preset wave_d_s4_t1a \\
    --hook pipeline.results.w26a_glacier_v2_timstof_np.judge_w26a_stage1_hook:apply_w26a_w22b_holdout_only \\
    --branch w26a-glacier-v2-timstof-np \\
    --track track3 \\
    --out-json pipeline/results/w26a_glacier_v2_timstof_np/judge_w26a_stage1.json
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
    LEAK_FREE_DATASETS,
    load_stack_context,
    merge_holdout_glacier_overlay,
)

W26A_POS_PQ = Path(
    os.environ.get(
        "W26A_POS_PQ",
        str(OUT / "w26a_glacier_v2_timstof_np" / "colab_out" / "per_scan_glacier_w26a_positive_best.parquet"),
    )
)
W26A_NEG_PQ = Path(
    os.environ.get(
        "W26A_NEG_PQ",
        str(OUT / "w26a_glacier_v2_timstof_np" / "colab_out" / "per_scan_glacier_w26a_negative_best.parquet"),
    )
)
W26A_BLEND_BASE = float(os.environ.get("W26A_BLEND_BASE", "0.0"))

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
    g2_base = ctx["pool_glacier_per_scan"](ctx["ps_g2_base"]["g2_hybrid"].to_numpy(np.float64))
    ps_w26a = merge_holdout_glacier_overlay(
        ctx["ps_g2_base"],
        pos_pq=W26A_POS_PQ if W26A_POS_PQ.is_file() else None,
        neg_pq=W26A_NEG_PQ if W26A_NEG_PQ.is_file() else None,
        col="g2_hybrid",
        blend_with_base=W26A_BLEND_BASE,
    )
    g2_w26a = ctx["pool_glacier_per_scan"](ps_w26a)

    # Strict holdout-only substitution: Enveda + TIMS Bench only!
    is_holdout = sl_full["dataset"].astype(str).isin(LEAK_FREE_DATASETS).to_numpy()
    g2_holdout_only = np.where(is_holdout, g2_w26a, g2_base)

    sp_base = ctx["build_sp_from_glacier"](g2_base, fiora_alpha=0.14)
    sp_w26a = ctx["build_sp_from_glacier"](g2_holdout_only, fiora_alpha=0.14)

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
    _CACHE["lut_base"] = _to_lut(sp_base)
    _CACHE["lut_w26a_holdout"] = _to_lut(sp_w26a)
    return _CACHE


def _apply_lut(ds: str, ctx: dict[str, Any], lut: dict[tuple[str, str, str, int], float], *, use_w22b_guard: bool):
    c = _ensure_loaded()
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
    dev_mids = set(
        ctx["molecules"].loc[ctx["molecules"]["is_dev04"].astype(bool), "molecule_id"].astype(str).tolist()
    )
    matched = np.zeros(len(short), dtype=bool)
    sp_vals = np.zeros(len(short), dtype=np.float64)
    for j in range(len(short)):
        v = lut.get((str(ds), str(mids[j]), str(keys[j]), int(orows[j])))
        if v is not None:
            sp_vals[j] = v
            matched[j] = True
        elif str(mids[j]) in dev_mids:
            raise KeyError(f"Missing is_dev04 shortlist row ({ds}, {mids[j]}, {keys[j]}, {orows[j]})")
    m_rows = short[matched]
    tot[m_rows] = prior_sl[matched] + c["a_w"] * fllr_sl[matched] + fla_sl[matched] + sp_vals[matched]
    ctx2 = dict(ctx)
    ctx2["tot"] = tot
    if ctx["mode"] != "nolib":
        tot, lib_v, cut_v = apply_t1a_v2_library(ds, ctx2)
        ctx2["tot"], ctx2["lib_sim"], ctx2["lib_cut"] = tot, lib_v, cut_v
    tot_post, lib_m, cut_m = BDN.cube_hook_recommended(ds, ctx2)
    if use_w22b_guard:
        return apply_promotion_guard_to_hook_outputs(
            tot_post, lib_m, cut_m, mode=str(ctx["mode"]), guard="a4b_dem_b2_s25_t95"
        )
    return tot_post, lib_m, cut_m


def apply_base_0501(ds: str, ctx: dict[str, Any]):
    return _apply_lut(ds, ctx, _ensure_loaded()["lut_base"], use_w22b_guard=False)


def apply_base_w22b(ds: str, ctx: dict[str, Any]):
    return _apply_lut(ds, ctx, _ensure_loaded()["lut_base"], use_w22b_guard=True)


def apply_w26a_0501_holdout_only(ds: str, ctx: dict[str, Any]):
    return _apply_lut(ds, ctx, _ensure_loaded()["lut_w26a_holdout"], use_w22b_guard=False)


def apply_w26a_w22b_holdout_only(ds: str, ctx: dict[str, Any]):
    return _apply_lut(ds, ctx, _ensure_loaded()["lut_w26a_holdout"], use_w22b_guard=True)
