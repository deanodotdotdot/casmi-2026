#!/usr/bin/env python3
"""Official judge.py cube hook + strict nested 5-fold OOF evaluator for `w18_0500_lse_fiora_v2` (0.500 LSE + FIORA-timsTOF v2)."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.evaluation.orthogonal_scorecard import DEV_DATASET_HASHES, DEV_FOLDS, KEY_COLS
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.isomer_rank import combiner as rank_combiner
from pipeline.isomer_rank import scorers as rank_scorers
from pipeline.isomer_rank import spectral_combiner_v2 as scv2
from pipeline.orth_anacross import prod_scorer as PS
from pipeline.paths import INPUTS
from pipeline.results.track1a_library_v2.t1a_v2_cube_hook import apply_t1a_v2_library
from pipeline.results.w15_ma1a_combiner_v2.eval_ma1a_combiner_v2 import _zscore_per_mol
from pipeline.results.w18_c2a_full16_w13c1.eval_up16_pooling import (
    PoolPolicy,
    pool_per_scan_scores,
    reconstruct_anacross_per_scan,
)
from pipeline.subformula_ranker import scorer as SR_SCORER
from pipeline.fiora_timstof.prod_scorer import blend_fiora_into_glacier_slot

UP16_PACK_DIR = Path("/home/dean/mass-spec-w18-c2a-full16-w13c1/build/w18_c2a_full16_w13c1/up16_pack")
UP16_SCORED_DIR = Path("/home/dean/mass-spec-w18-c2a-full16-w13c1/build/w18_c2a_full16_w13c1/up16_scored")
FIORA_SCORES_PQ = Path("/home/dean/mass-spec-w18b-c2a-fiora-ik14-v2/build/w18b_c2a_fiora_ik14_v2/colab_out/full/dev04_scores_full_best.parquet")

_CACHE: dict[str, Any] = {}


def _ensure_loaded() -> dict[str, Any]:
    if _CACHE:
        return _CACHE
    dev_ds = sorted(DEV_DATASET_HASHES.keys())
    DC.assert_no_casmi(dev_ds)
    ds_filt = [("dataset", "in", dev_ds)]
    mols = pq.read_table(
        INPUTS / "dev04_cube" / "molecules.parquet",
        filters=[("is_dev04", "==", True), ("fold", "in", list(DEV_FOLDS)), ("dataset", "in", dev_ds)],
    ).to_pandas().reset_index(drop=True)
    mols["mol_idx"] = np.arange(len(mols), dtype=np.int32)
    n_mol = len(mols)
    want_mids = set(mols["molecule_id"].astype(str).tolist())

    sl_df = pd.read_parquet(UP16_PACK_DIR / "up16_shortlist.parquet")
    scans_df = pd.read_parquet(UP16_PACK_DIR / "up16_scans_meta.parquet").sort_values("scan_global_id").reset_index(drop=True)
    pidx = pd.read_parquet(UP16_SCORED_DIR / "pair_index.parquet")
    ps_e4 = pd.read_parquet(UP16_SCORED_DIR / "per_scan_ens4.parquet")
    ps_fl = pd.read_parquet(UP16_SCORED_DIR / "per_scan_flare.parquet")
    ps_w13 = pd.read_parquet(UP16_SCORED_DIR / "per_scan_w13c1.parquet")
    ps_g2 = pd.read_parquet(UP16_SCORED_DIR / "per_scan_glacier_v2.parquet")
    ana_arr, _ = reconstruct_anacross_per_scan(UP16_PACK_DIR, UP16_SCORED_DIR, pidx)
    ana_arr = ana_arr.astype(np.float64)

    sl_by_mol = {int(mi): g["cand_row_idx"].to_numpy(np.int32) for mi, g in sl_df.sort_values(["mol_idx", "cand_row_idx"]).groupby("mol_idx", sort=True)}
    sc_by_mol = {int(mi): g["scan_global_id"].to_numpy(np.int32) for mi, g in scans_df.sort_values(["mol_idx", "scan_idx"]).groupby("mol_idx", sort=True)}
    mol_slices, cur = [], 0
    for mi in sorted(set(sl_by_mol) & set(sc_by_mol)):
        c_rows, sgids = sl_by_mol[mi], sc_by_mol[mi]
        mol_slices.append((mi, cur, len(c_rows), c_rows, sgids))
        cur += len(sgids) * len(c_rows)
    n_cands = len(sl_df)

    fiora_df = pq.read_table(
        FIORA_SCORES_PQ,
        columns=["dataset", "molecule_id", "key", "orig_row", "fiora_u16_entropy", "fiora_u16_hybrid"],
    ).to_pandas()
    sl_fiora = sl_df[["dataset", "molecule_id", "key", "orig_row"]].merge(
        fiora_df, on=["dataset", "molecule_id", "key", "orig_row"], how="left", validate="one_to_one"
    )
    base = pq.read_table(INPUTS / "dev04_cube" / "base_candidates.parquet", filters=ds_filt).to_pandas()
    base = base[base["molecule_id"].astype(str).isin(want_mids)].reset_index(drop=True)
    ch_ic = pq.read_table(INPUTS / "dev04_cube" / "channels" / "iceberg_backfill.parquet", filters=ds_filt).to_pandas()
    sl_full = sl_df.merge(
        base[[*KEY_COLS, "raw_frag_v2", "raw_loss_v2", "raw_ana"]],
        on=list(KEY_COLS), how="left", validate="one_to_one",
    ).merge(ch_ic[[*KEY_COLS, "iceberg_hybrid"]], on=list(KEY_COLS), how="left", validate="one_to_one")
    s_mol = sl_full["mol_idx"].to_numpy(dtype=np.int64)
    ic_sl = sl_full["iceberg_hybrid"].to_numpy(dtype=np.float64)

    POLICIES = {
        "up16_unif": PoolPolicy("up16_unif", adduct_tier="uniform"),
        "up16_fe": PoolPolicy("up16_fe", adduct_tier="formate_equal"),
        "up16_fe_lse010": PoolPolicy("up16_fe_lse010", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.10),
        "up16_fe_lse015": PoolPolicy("up16_fe_lse015", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.15),
        "up16_fe_lse100": PoolPolicy("up16_fe_lse100", adduct_tier="formate_equal", agg_mode="lse", lse_tau=1.00),
    }
    rk_arrays = [ps_e4[k].to_numpy(np.float64) for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")]
    rk_v = rank_scorers.combine_checkpoint_cosines(
        [pool_per_scan_scores(a, scans_df, mol_slices, n_cands, POLICIES["up16_fe_lse010"]) for a in rk_arrays],
        s_mol, mode="zscore_mean",
    )
    g2_v = pool_per_scan_scores(ps_g2["g2_hybrid"].to_numpy(np.float64), scans_df, mol_slices, n_cands, POLICIES["up16_unif"])
    f1_v = pool_per_scan_scores(ps_fl["flare_v1"].to_numpy(np.float64), scans_df, mol_slices, n_cands, POLICIES["up16_fe_lse015"])
    f2_v = pool_per_scan_scores(ps_fl["flare_v2"].to_numpy(np.float64), scans_df, mol_slices, n_cands, POLICIES["up16_fe_lse010"])
    wh2 = pool_per_scan_scores(ps_w13["w13_h2"].to_numpy(np.float64), scans_df, mol_slices, n_cands, POLICIES["up16_fe"])
    wh1 = pool_per_scan_scores(ps_w13["w13_h1"].to_numpy(np.float64), scans_df, mol_slices, n_cands, POLICIES["up16_fe"])
    ana_v = pool_per_scan_scores(ana_arr, scans_df, mol_slices, n_cands, POLICIES["up16_fe_lse100"])

    cv2_ship, _ = scv2.load_config(ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json")
    w_ship = rank_combiner.resolve(J.ENS4_WEIGHT_SET)
    a_w, b_w, c_w = float(w_ship["a"]), float(w_ship["b"]), float(w_ship["c"])
    f_w, l_w, an_w = float(w_ship["f"]), max(0.0, float(w_ship["l"])), float(w_ship["an"])
    regimes = mols["regime"].astype(str).tolist()
    fla_sl = (
        f_w * np.nan_to_num(sl_full["raw_frag_v2"].to_numpy(np.float64), nan=0.0)
        + l_w * np.nan_to_num(sl_full["raw_loss_v2"].to_numpy(np.float64), nan=0.0)
        + an_w * np.nan_to_num(sl_full["raw_ana"].to_numpy(np.float64), nan=0.0)
    )
    zh2 = _zscore_per_mol(wh2, s_mol, n_mol)
    zh1 = _zscore_per_mol(wh1, s_mol, n_mol)
    ana_cov = np.isfinite(ana_v)
    ana_pot = np.where(ana_cov, ana_v, 0.0)

    def _build_sp(metric: str | None, alpha: float) -> dict[tuple[str, str, str, int], float]:
        if metric is None or alpha <= 0.0:
            g2_use = g2_v
        else:
            fcol = sl_fiora[f"fiora_u16_{metric}"].to_numpy(np.float64)
            g2_use, _ = blend_fiora_into_glacier_slot(
                g2_v, fcol, s_mol, np.arange(n_cands, dtype=np.int64), n_mol, alpha, fill_na_k=True
            )
        base_anchor = b_w * np.nan_to_num(rk_v, nan=0.0) + np.where(np.isfinite(g2_use), c_w * g2_use, 0.0)
        sp_cv2, _ = scv2.apply_combiner(
            cv2_ship, s_mol, np.arange(n_cands, dtype=np.int64), n_mol,
            {"ranker": rk_v, "glacier": g2_use, "flare_v1": f1_v, "flare_v2": f2_v, "iceberg": ic_sl},
            base_anchor, regimes,
        )
        sp_w13, _ = SR_SCORER.apply_variance_locked_blend(sp_cv2, zh2, zh1, s_mol, n_mol, weight=0.015, h1_frac=0.25)
        sp_out, _ = PS.blend(sp_w13 + fla_sl, ana_pot, s_mol, 0.25, mode="raw", covered=ana_cov)
        sp_fin = sp_out - fla_sl
        return {
            (str(d), str(m), str(k), int(r)): float(v)
            for d, m, k, r, v in zip(sl_full["dataset"], sl_full["molecule_id"], sl_full["key"], sl_full["orig_row"], sp_fin)
        }

    _CACHE["a_w"] = a_w
    _CACHE["f_w"] = f_w
    _CACHE["l_w"] = l_w
    _CACHE["an_w"] = an_w
    _CACHE["sp_lse_only"] = _build_sp(None, 0.0)
    _CACHE["sp_lse_fiora_v2"] = _build_sp("hybrid", 0.14)
    return _CACHE


def _apply_sp_and_t1a_bdn(ds: str, ctx: dict[str, Any], sp_lut: dict[tuple[str, str, str, int], float]) -> tuple[np.ndarray, Any, Any]:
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
        v = sp_lut.get((str(ds), str(mids[j]), str(keys[j]), int(orows[j])))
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
    return BDN.cube_hook_recommended(ds, ctx2)


def apply_lse_only(ds: str, ctx: dict[str, Any]):
    return _apply_sp_and_t1a_bdn(ds, ctx, _ensure_loaded()["sp_lse_only"])


def apply_lse_fiora_v2(ds: str, ctx: dict[str, Any]):
    return _apply_sp_and_t1a_bdn(ds, ctx, _ensure_loaded()["sp_lse_fiora_v2"])
