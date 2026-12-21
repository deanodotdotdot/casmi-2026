#!/usr/bin/env python3
"""Official `judge.py cube` hook for Wave 25A Stage-1 (`w25a-timstof-np-fwd-finetune`).

Per Opus Pre-GPU Condition #4:
  - `apply_w25a_0501_holdout_only` and `apply_w25a_w22b_holdout_only` substitute Stage-1 `w25a`
    FIORA scores STRICTLY on the 100% leak-free holdout datasets (`enveda_natural_products` 168
    and `timsbench_plant_standards` 17), while keeping `public_natural_products` and
    `gnps_timstof_stress` at exact `w18b` baseline so no in-train molecule can ever contaminate
    the official `judge.py` record!
  - Also exposes exact `w18b` baselines (`apply_w18b_0501`, `apply_w18b_w22b`) for paired
    head-to-head comparison.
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
import pyarrow.parquet as pq  # noqa: E402

from pipeline.fiora_timstof.prod_scorer import blend_fiora_into_glacier_slot  # noqa: E402
from pipeline.isomer_rank import batch_delta_net as BDN  # noqa: E402
from pipeline.paths import OUT  # noqa: E402
from pipeline.results.track1a_library_v2.t1a_v2_cube_hook import apply_t1a_v2_library  # noqa: E402
from pipeline.results.w22b_lib_promotion_guard.judge_lib_guard_hook import (  # noqa: E402
    apply_promotion_guard_to_hook_outputs,
)
from pipeline.results.w25a_timstof_np_fwd_finetune.eval_w25a_stage1 import (  # noqa: E402
    DEFAULT_UP16_PACK,
    DEFAULT_UP16_SCORED,
    DEFAULT_W18B_SCORES,
    LEAK_FREE_DATASETS,
    load_stack_context,
)

_DEF_FULL = OUT / "w25a_timstof_np_fwd_finetune" / "colab_out" / "dev04_scores_full_best.parquet"
_DEF_HOLD = OUT / "w25a_timstof_np_fwd_finetune" / "colab_out" / "holdout_scores_best.parquet"
W25A_SCORES_PQ = Path(os.environ.get("W25A_SCORES_PQ", str(_DEF_FULL if _DEF_FULL.is_file() else _DEF_HOLD)))
W25A_ALPHA = float(os.environ.get("W25A_ALPHA", "0.14"))
W25A_METRIC = str(os.environ.get("W25A_METRIC", "fiora_u16_hybrid"))
W25A_ENS50 = os.environ.get("W25A_ENS50", "0").strip().lower() in ("1", "true", "yes")
_ENV_DS = os.environ.get("W25A_HOLDOUT_DATASETS", "").strip()
W25A_HOLDOUT_DATASETS = tuple(s.strip() for s in _ENV_DS.split(",") if s.strip()) if _ENV_DS else LEAK_FREE_DATASETS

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
    w18b_col = ctx["w18b_cols"][W25A_METRIC]
    w25a_cols = ctx["align_fiora_parquet"](W25A_SCORES_PQ, fallback_cols=ctx["w18b_cols"])
    w25a_col = w25a_cols[W25A_METRIC]
    if W25A_ENS50:
        from pipeline.results.w15_ma1a_combiner_v2.eval_ma1a_combiner_v2 import _zscore_per_mol

        z18 = _zscore_per_mol(w18b_col, ctx["s_mol"], ctx["n_mol"])
        z25 = _zscore_per_mol(w25a_col, ctx["s_mol"], ctx["n_mol"])
        w25a_col = 0.5 * z18 + 0.5 * z25

    # Holdout-only substitution: w25a strictly on selected leak-free datasets, w18b on everything else!
    is_holdout = sl_full["dataset"].astype(str).isin(W25A_HOLDOUT_DATASETS).to_numpy()
    holdout_only_col = np.where(is_holdout, w25a_col, w18b_col)

    sp_w18b = ctx["build_sp_from_fiora"](w18b_col, W25A_ALPHA, fill_na_k=True)
    sp_w25a_holdout = ctx["build_sp_from_fiora"](holdout_only_col, W25A_ALPHA, fill_na_k=True)

    def _to_lut(sp_arr: np.ndarray) -> dict[tuple[str, str, str, int], float]:
        return {
            (str(d), str(m), str(k), int(r)): float(v)
            for d, m, k, r, v in zip(
                sl_full["dataset"], sl_full["molecule_id"], sl_full["key"], sl_full["orig_row"], sp_arr
            )
        }

    from pipeline.evaluation import judge as J
    from pipeline.isomer_rank import combiner as rank_combiner

    w_ship = rank_combiner.resolve(J.ENS4_WEIGHT_SET)
    _CACHE["a_w"] = float(w_ship["a"])
    _CACHE["f_w"] = float(w_ship["f"])
    _CACHE["l_w"] = max(0.0, float(w_ship["l"]))
    _CACHE["an_w"] = float(w_ship["an"])
    _CACHE["lut_w18b"] = _to_lut(sp_w18b)
    _CACHE["lut_w25a_holdout"] = _to_lut(sp_w25a_holdout)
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


def apply_w18b_0501(ds: str, ctx: dict[str, Any]):
    return _apply_lut(ds, ctx, _ensure_loaded()["lut_w18b"], use_w22b_guard=False)


def apply_w18b_w22b(ds: str, ctx: dict[str, Any]):
    return _apply_lut(ds, ctx, _ensure_loaded()["lut_w18b"], use_w22b_guard=True)


def apply_w25a_0501_holdout_only(ds: str, ctx: dict[str, Any]):
    return _apply_lut(ds, ctx, _ensure_loaded()["lut_w25a_holdout"], use_w22b_guard=False)


def apply_w25a_w22b_holdout_only(ds: str, ctx: dict[str, Any]):
    return _apply_lut(ds, ctx, _ensure_loaded()["lut_w25a_holdout"], use_w22b_guard=True)
