#!/usr/bin/env python3
"""Definitive 0-CU Step 3B Evaluator for Wave 18 Class 2A Exp 4:
Physics-Matched Multi-Spectrum Pooling v2 (Cross-Spectrum Matcher LSE + Forward-Sim GLACIER Linear/Richness)
+ Combined Part A+B Replay + Full-Stack S0-2 Exposure DiD + Nested 5-Fold OOF + boardsim_ac dev_2_3 (m7_probes).

Strict locks:
  - is_dev04 == True, folds 0..4, DEV_DATASETS only (ZERO CASMI / external_check / sealed_1_3)
  - Evaluates BOTH exact stdR == 1.000000 locked AND raw live stage.py (std_ref=None)
  - 0% prior shrinkage, w >= 0, P3 blind == 0.0 verified
  - timsbench_plant_standards (17) 100% zero-shot holdout
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from rdkit import Chem, DataStructs, RDLogger  # noqa: E402
from rdkit.Chem import rdFingerprintGenerator  # noqa: E402

RDLogger.DisableLog("rdApp.*")
_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.evaluation.orthogonal_scorecard import (  # noqa: E402
    DEV_DATASET_HASHES,
    DEV_FOLDS,
    INSPECTED_ENVEDA_MOLS,
    KEY_COLS,
    is_s_sel,
)
from pipeline.isomer_rank import batch_delta_net as BDN  # noqa: E402
from pipeline.isomer_rank import combiner as rank_combiner  # noqa: E402
from pipeline.isomer_rank import scorers as rank_scorers  # noqa: E402
from pipeline.isomer_rank import spectral_combiner_v2 as scv2  # noqa: E402
from pipeline.orth_anacross import prod_scorer as PS  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.track1a_library_v2.t1a_v2_cube_hook import apply_t1a_v2_library  # noqa: E402
from pipeline.results.w15_ma1a_combiner_v2.eval_ma1a_combiner_v2 import (  # noqa: E402
    _compute_ice_bf_scale,
    _paired_boot,
    _zscore_per_mol,
    apply_combiner_ext,
)
from pipeline.results.w15_ma1a_combiner_v2.eval_boardsim_dev23 import _compute_h_top1_summary  # noqa: E402
from pipeline.results.w15_ma1a_lite.w13c1_blend_hook import read_board_manifest  # noqa: E402
from pipeline.results.w18_c2a_full16_w13c1.eval_up16_pooling import (  # noqa: E402
    PoolPolicy,
    pool_per_scan_scores,
    reconstruct_anacross_per_scan,
)
from pipeline.results.w18_c2a_full16_w13c1.run_part_b_oof_and_boardsim import (  # noqa: E402
    TANIMOTO_BINS,
    _m7_board_delta,
    _quick_s02_did,
    fit_combiner_constrained,
)
from pipeline.subformula_ranker import scorer as SR_SCORER  # noqa: E402

PACK_DIR = OUT / "w18_c2a_full16_w13c1" / "up16_pack"
SCORED_DIR = OUT / "w18_c2a_full16_w13c1" / "up16_scored"
OUT_DIR = Path(__file__).resolve().parent


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> int:
    t0 = time.monotonic()
    dev_ds = sorted(DEV_DATASET_HASHES.keys())
    ds_filt = [("dataset", "in", dev_ds)]

    log("Loading dev04_cube (strict is_dev04==True, DEV_DATASETS only) and all 6 up_to_16 per-scan score files...")
    mols = pq.read_table(
        INPUTS / "dev04_cube" / "molecules.parquet",
        filters=[("is_dev04", "==", True), ("fold", "in", list(DEV_FOLDS)), ("dataset", "in", dev_ds)],
    ).to_pandas().reset_index(drop=True)
    mols["mol_idx"] = np.arange(len(mols), dtype=np.int32)
    n_mol = len(mols)
    ds_mols = mols["dataset"].astype(str).to_numpy()
    fold_strs = mols["fold"].astype(str).to_numpy()
    mids_all = mols["molecule_id"].astype(str).tolist()
    want_mids = set(mids_all)

    sl_df = pd.read_parquet(PACK_DIR / "up16_shortlist.parquet")
    scans_df = pd.read_parquet(PACK_DIR / "up16_scans_meta.parquet").sort_values("scan_global_id").reset_index(drop=True)
    pidx = pd.read_parquet(SCORED_DIR / "pair_index.parquet")
    ps_e4 = pd.read_parquet(SCORED_DIR / "per_scan_ens4.parquet")
    ps_fl = pd.read_parquet(SCORED_DIR / "per_scan_flare.parquet")
    ps_w13 = pd.read_parquet(SCORED_DIR / "per_scan_w13c1.parquet")
    ps_g2 = pd.read_parquet(SCORED_DIR / "per_scan_glacier_v2.parquet")
    ana_arr, anacross_info = reconstruct_anacross_per_scan(PACK_DIR, SCORED_DIR, pidx)
    ana_arr = ana_arr.astype(np.float64)

    sl_by_mol = {int(mi): g["cand_row_idx"].to_numpy(np.int32) for mi, g in sl_df.sort_values(["mol_idx", "cand_row_idx"]).groupby("mol_idx", sort=True)}
    sc_by_mol = {int(mi): g["scan_global_id"].to_numpy(np.int32) for mi, g in scans_df.sort_values(["mol_idx", "scan_idx"]).groupby("mol_idx", sort=True)}
    mol_slices, cur = [], 0
    for mi in sorted(set(sl_by_mol) & set(sc_by_mol)):
        c_rows, sgids = sl_by_mol[mi], sc_by_mol[mi]
        mol_slices.append((mi, cur, len(c_rows), c_rows, sgids))
        cur += len(sgids) * len(c_rows)
    assert cur == len(pidx)
    n_cands = len(sl_df)

    # Verify exact P3 blind == 0.0 for LSE pooling on zeroed F7-AnaCross potentials!
    zero_ana = np.zeros_like(ana_arr)
    for tau_chk in (0.10, 0.50, 1.00):
        z_p = pool_per_scan_scores(zero_ana, scans_df, mol_slices, n_cands, PoolPolicy("chk", adduct_tier="formate_equal", agg_mode="lse", lse_tau=tau_chk))
        assert float(np.nanmax(np.abs(z_p))) <= 1e-14, f"P3 blind LSE check failed for tau={tau_chk}: {float(np.nanmax(np.abs(z_p)))}"
    log("Verified exact P3 blind == 0.0 for F7-AnaCross LSE pooling (tau=0.10, 0.50, 1.00)!")

    # Load base_candidates + iceberg backfill + flare_v2 (for S0-2 DiD reference)
    base = pq.read_table(INPUTS / "dev04_cube" / "base_candidates.parquet", filters=ds_filt).to_pandas()
    base = base[base["molecule_id"].astype(str).isin(want_mids)].reset_index(drop=True)
    ch_rk = pq.read_table(INPUTS / "dev04_cube" / "channels" / "ranker_ens4.parquet", filters=ds_filt).to_pandas()
    ch_ic = pq.read_table(INPUTS / "dev04_cube" / "channels" / "iceberg_backfill.parquet", filters=ds_filt).to_pandas()
    ch_fl = pq.read_table(INPUTS / "dev04_cube" / "channels" / "flare_v1_v2.parquet", filters=ds_filt).to_pandas()
    base = base.merge(ch_rk[[*KEY_COLS, "cos_ens4_zscore_mean"]], on=list(KEY_COLS), how="left", validate="one_to_one")

    sl_full = sl_df.merge(
        base[[*KEY_COLS, "formula_rank", "prior", "formula_llr_fix3", "raw_frag_v2", "raw_loss_v2", "raw_ana"]],
        on=list(KEY_COLS), how="left", validate="one_to_one",
    ).merge(ch_ic[[*KEY_COLS, "iceberg_hybrid"]], on=list(KEY_COLS), how="left", validate="one_to_one") \
     .merge(ch_fl[[*KEY_COLS, "flare_v2_score_fe"]].rename(columns={"flare_v2_score_fe": "flare_v2_ref"}), on=list(KEY_COLS), how="left", validate="one_to_one")
    assert len(sl_full) == n_cands

    s_mol = sl_full["mol_idx"].to_numpy(dtype=np.int64)
    ic_sl = sl_full["iceberg_hybrid"].to_numpy(dtype=np.float64)

    scan_cnts = scans_df.groupby("mol_idx").agg(
        n_scans=("scan_global_id", "size"),
        n_pos=("polarity", lambda s: int((s == "pos").sum())),
        n_neg=("polarity", lambda s: int((s == "neg").sum())),
    ).reindex(range(n_mol), fill_value=0)
    slice_masks = {
        "enveda_0_4": ds_mols == "enveda_natural_products",
        "timsbench": ds_mols == "timsbench_plant_standards",
        "public_np_0_4": ds_mols == "public_natural_products",
        "np_0_4": np.isin(ds_mols, DC.NP_DATASETS),
        "gnps_0_4": ds_mols == "gnps_timstof_stress",
        "dev_0_4": np.ones(n_mol, dtype=bool),
        "multi_ge2": scan_cnts["n_scans"].to_numpy() >= 2,
        "multi_ge4": scan_cnts["n_scans"].to_numpy() >= 4,
        "dual_pol_imbalanced": (scan_cnts["n_pos"].to_numpy() > 0) & (scan_cnts["n_neg"].to_numpy() > 0) & (scan_cnts["n_pos"].to_numpy() != scan_cnts["n_neg"].to_numpy()),
    }

    rk_arrays = [ps_e4[k].to_numpy(np.float64) for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")]
    fl1_arr = ps_fl["flare_v1"].to_numpy(np.float64)
    fl2_arr = ps_fl["flare_v2"].to_numpy(np.float64)
    w13_h2_arr = ps_w13["w13_h2"].to_numpy(np.float64)
    w13_h1_arr = ps_w13["w13_h1"].to_numpy(np.float64)
    g2_arr = ps_g2["g2_hybrid"].to_numpy(np.float64)

    # Pre-specified parsimonious policy catalog
    POLICIES: dict[str, PoolPolicy] = {
        "up3_unif": PoolPolicy("up3_unif", adduct_tier="uniform", up3_only=True),
        "up3_fe": PoolPolicy("up3_fe", adduct_tier="formate_equal", up3_only=True),
        "up3_leg": PoolPolicy("up3_leg", adduct_tier="legacy", up3_only=True),
        "up3_fe_lse010": PoolPolicy("up3_fe_lse010", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.10, up3_only=True),
        "up3_fe_lse015": PoolPolicy("up3_fe_lse015", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.15, up3_only=True),
        "up3_fe_lse100": PoolPolicy("up3_fe_lse100", adduct_tier="formate_equal", agg_mode="lse", lse_tau=1.00, up3_only=True),
        "up3_unif_peak10": PoolPolicy("up3_unif_peak10", adduct_tier="uniform", peak_exp=1.0, up3_only=True),
        "up16_unif": PoolPolicy("up16_unif", adduct_tier="uniform"),
        "up16_fe": PoolPolicy("up16_fe", adduct_tier="formate_equal"),
        "up16_leg": PoolPolicy("up16_leg", adduct_tier="legacy"),
        "up16_fe_lse008": PoolPolicy("up16_fe_lse008", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.08),
        "up16_fe_lse010": PoolPolicy("up16_fe_lse010", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.10),
        "up16_fe_lse015": PoolPolicy("up16_fe_lse015", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.15),
        "up16_fe_lse050": PoolPolicy("up16_fe_lse050", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.50),
        "up16_fe_lse100": PoolPolicy("up16_fe_lse100", adduct_tier="formate_equal", agg_mode="lse", lse_tau=1.00),
        "up16_fe_ce_lse010": PoolPolicy("up16_fe_ce_lse010", adduct_tier="formate_equal", ce_ext_mult=0.5, sparse_mult=0.25, agg_mode="lse", lse_tau=0.10),
        "up16_fe_ce_lse100": PoolPolicy("up16_fe_ce_lse100", adduct_tier="formate_equal", ce_ext_mult=0.5, sparse_mult=0.25, agg_mode="lse", lse_tau=1.00),
        "up16_unif_peak10": PoolPolicy("up16_unif_peak10", adduct_tier="uniform", peak_exp=1.0),
        "up16_unif_peak10_sp": PoolPolicy("up16_unif_peak10_sp", adduct_tier="uniform", peak_exp=1.0, sparse_mult=0.25),
    }

    pooled_cache: dict[tuple[str, str], np.ndarray] = {}

    def get_pooled(cname: str, pname: str) -> np.ndarray:
        key = (cname, pname)
        if key in pooled_cache:
            return pooled_cache[key]
        pol = POLICIES[pname]
        if cname == "ens4":
            parts = [pool_per_scan_scores(a, scans_df, mol_slices, n_cands, pol) for a in rk_arrays]
            v = rank_scorers.combine_checkpoint_cosines(parts, s_mol, mode="zscore_mean")
        elif cname == "glacier_v2":
            v = pool_per_scan_scores(g2_arr, scans_df, mol_slices, n_cands, pol)
        elif cname == "flare_v1":
            v = pool_per_scan_scores(fl1_arr, scans_df, mol_slices, n_cands, pol)
        elif cname == "flare_v2":
            v = pool_per_scan_scores(fl2_arr, scans_df, mol_slices, n_cands, pol)
        elif cname == "w13_h2":
            v = pool_per_scan_scores(w13_h2_arr, scans_df, mol_slices, n_cands, pol)
        elif cname == "w13_h1":
            v = pool_per_scan_scores(w13_h1_arr, scans_df, mol_slices, n_cands, pol)
        elif cname == "anacross":
            v = pool_per_scan_scores(ana_arr, scans_df, mol_slices, n_cands, pol)
        else:
            raise ValueError(cname)
        pooled_cache[key] = v
        return v

    # Full-stack 0.494 evaluator setup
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

    ds_col = base["dataset"].astype(str).to_numpy()
    rk_full = base["cos_ens4_zscore_mean"].to_numpy(np.float64)
    prior_full = np.nan_to_num(base["prior"].to_numpy(np.float64), nan=0.0)
    fllr_full = np.nan_to_num(base["formula_llr_fix3"].to_numpy(np.float64), nan=0.0)
    fla_full = (
        f_w * np.nan_to_num(base["raw_frag_v2"].to_numpy(np.float64), nan=0.0)
        + l_w * np.nan_to_num(base["raw_loss_v2"].to_numpy(np.float64), nan=0.0)
        + an_w * np.nan_to_num(base["raw_ana"].to_numpy(np.float64), nan=0.0)
    )
    mol_meta_by_id = mols.set_index(mols["molecule_id"].astype(str))
    base_arr_spec = J.preset_arrangement("wave_d_s4_t1a", cube_dir=INPUTS / "dev04_cube")
    sl_key_to_pos = {
        (str(d), str(m), str(k), int(r)): int(i)
        for i, (d, m, k, r) in enumerate(zip(sl_full["dataset"], sl_full["molecule_id"], sl_full["key"], sl_full["orig_row"]))
    }
    sl_pos_full = np.array(
        [sl_key_to_pos.get((str(d), str(m), str(k), int(r)), -1) for d, m, k, r in zip(base["dataset"], base["molecule_id"], base["key"], base["orig_row"])],
        dtype=np.int64,
    )

    ds_ctx_cache: dict[str, dict[str, Any]] = {}
    for ds in DC.DEV_DATASETS:
        ds_idx = np.flatnonzero(ds_col == ds)
        sub = base.iloc[ds_idx].reset_index(drop=True)
        mols_ds = sorted(sub["molecule_id"].astype(str).unique().tolist())
        mp_ds = {m: i for i, m in enumerate(mols_ds)}
        mol_arr_ds = sub["molecule_id"].astype(str).map(mp_ds).to_numpy(np.int64)
        short_ds = np.flatnonzero(sub["in_shortlist"].to_numpy(dtype=bool))
        sl_pos_ds = sl_pos_full[ds_idx[short_ds]]
        tot_non_sl = prior_full[ds_idx] + a_w * fllr_full[ds_idx] + b_w * np.nan_to_num(rk_full[ds_idx], nan=0.0)
        pf_fla_sl = prior_full[ds_idx[short_ds]] + a_w * fllr_full[ds_idx[short_ds]] + fla_full[ds_idx[short_ds]]
        lib_by_mode = {}
        for mode in ("noref", "twins", "nolib"):
            if mode == "nolib":
                lib_by_mode[mode] = (None, 0.75)
            else:
                ctx_tmp = {
                    "mode": mode, "mols": mols_ds, "mol_arr": mol_arr_ds, "short": short_ds,
                    "tot": tot_non_sl.copy(), "lib_sim": None, "lib_cut": 0.75,
                    "candidates": sub, "molecules": mol_meta_by_id.loc[mols_ds].reset_index(drop=True),
                    "spec": base_arr_spec,
                }
                _, lib_v, cut_v = apply_t1a_v2_library(ds, ctx_tmp)
                lib_by_mode[mode] = (lib_v, cut_v)
        ds_ctx_cache[ds] = {
            "sub": sub, "mols": mols_ds, "mol_arr": mol_arr_ds, "n_mol": len(mols_ds),
            "short": short_ds, "sl_pos": sl_pos_ds, "tot_non_sl": tot_non_sl, "pf_fla_sl": pf_fla_sl,
            "frank": sub["formula_rank"].to_numpy(np.int64), "is_ans": sub["is_answer"].to_numpy(dtype=bool),
            "molecules": mol_meta_by_id.loc[mols_ds].reset_index(drop=True), "lib_by_mode": lib_by_mode,
        }

    def build_stack(pmap: Mapping[str, str], *, std_ref: np.ndarray | None = None, include_anacross: bool = True) -> tuple[np.ndarray, dict[str, Any]]:
        rk_v = get_pooled("ens4", pmap["ens4"])
        g2_v = get_pooled("glacier_v2", pmap["glacier_v2"])
        f1_v = get_pooled("flare_v1", pmap["flare_v1"])
        f2_v = get_pooled("flare_v2", pmap["flare_v2"])
        wh2 = get_pooled("w13_h2", pmap["w13c1"])
        wh1 = get_pooled("w13_h1", pmap["w13c1"])
        ana_v = get_pooled("anacross", pmap["anacross"])

        base_anchor = b_w * np.nan_to_num(rk_v, nan=0.0) + np.where(np.isfinite(g2_v), c_w * g2_v, 0.0)
        sp_cv2, _ = scv2.apply_combiner(
            cv2_ship, s_mol, np.arange(n_cands, dtype=np.int64), n_mol,
            {"ranker": rk_v, "glacier": g2_v, "flare_v1": f1_v, "flare_v2": f2_v, "iceberg": ic_sl},
            base_anchor, regimes,
        )
        sd_raw = scv2.mean_within_mol_std(sp_cv2, s_mol, n_mol)
        raw_ratio = 1.0
        if std_ref is not None:
            sd0 = scv2.mean_within_mol_std(std_ref, s_mol, n_mol)
            raw_ratio = float(sd_raw / sd0)
            cnt = np.bincount(s_mol, minlength=n_mol).astype(np.float64)
            mu = np.bincount(s_mol, weights=sp_cv2, minlength=n_mol) / np.maximum(cnt, 1.0)
            sp_cv2 = mu[s_mol] + (sp_cv2 - mu[s_mol]) * (sd0 / sd_raw)

        zh2 = _zscore_per_mol(wh2, s_mol, n_mol)
        zh1 = _zscore_per_mol(wh1, s_mol, n_mol)
        sp_w13, b_w13 = SR_SCORER.apply_variance_locked_blend(sp_cv2, zh2, zh1, s_mol, n_mol, weight=0.015, h1_frac=0.25)
        if include_anacross:
            cov = np.isfinite(ana_v)
            pot = np.where(cov, ana_v, 0.0)
            sp_out, b_ana = PS.blend(sp_w13 + fla_sl, pot, s_mol, 0.25, mode="raw", covered=cov)
            sp_fin = sp_out - fla_sl
            info = {"cv2_raw_stdR": round(raw_ratio, 6), "w13_stdR": round(float(b_w13["mean_std_ratio"]), 6), "ana_stdR": round(float(b_ana["mean_std_ratio"]), 6), "ana_mols": int(b_ana["molecules_blended"])}
        else:
            sp_fin = sp_w13
            info = {"cv2_raw_stdR": round(raw_ratio, 6), "w13_stdR": round(float(b_w13["mean_std_ratio"]), 6)}
        return sp_fin, info

    def eval_dev04(sp_short: np.ndarray) -> pd.DataFrame:
        res_rr = {f"rr_{m}": {} for m in ("noref", "twins", "nolib")}
        for ds in DC.DEV_DATASETS:
            d = ds_ctx_cache[ds]
            tot_base = d["tot_non_sl"].copy()
            tot_base[d["short"]] = d["pf_fla_sl"] + sp_short[d["sl_pos"]]
            for mode in ("noref", "twins", "nolib"):
                lib_v, cut_v = d["lib_by_mode"][mode]
                ctx_bdn = {
                    "mode": mode, "mols": d["mols"], "mol_arr": d["mol_arr"], "short": d["short"],
                    "tot": tot_base.copy(), "lib_sim": None if lib_v is None else lib_v.copy(),
                    "lib_cut": cut_v.copy() if isinstance(cut_v, np.ndarray) else cut_v,
                    "candidates": d["sub"], "molecules": d["molecules"], "spec": base_arr_spec,
                }
                tot_m, lib_m, cut_m = BDN.cube_hook_recommended(ds, ctx_bdn)
                _, rr = J._eval_mrr_fast(d["mol_arr"], d["n_mol"], tot_m, d["frank"], d["is_ans"], lib_arr=lib_m, cutoff=cut_m)
                for mi, mid in enumerate(d["mols"]):
                    res_rr[f"rr_{mode}"][mid] = float(rr[mi])
        out = pd.DataFrame({"molecule_id": mids_all})
        for mode in ("noref", "twins", "nolib"):
            out[f"rr_{mode}"] = [res_rr[f"rr_{mode}"].get(m, np.nan) for m in mids_all]
        return out

    # Pre-specified clean physics-matched arms!
    b0_map = {"ens4": "up3_fe", "glacier_v2": "up3_unif", "flare_v1": "up3_leg", "flare_v2": "up3_fe", "w13c1": "up3_unif", "anacross": "up3_unif"}
    b1_map = {"ens4": "up16_fe", "glacier_v2": "up16_unif", "flare_v1": "up16_leg", "flare_v2": "up16_fe", "w13c1": "up16_unif", "anacross": "up16_unif"}
    arms: dict[str, dict[str, str]] = {
        "B0_up3_live": b0_map,
        "B1_up16_live": b1_map,
        # Core physics-matched unified family (LSE tau ~ 1.2*std on cross-spectrum matchers, linear/peak on forward-sim GLACIER v2!)
        "P1_lse_matchers_g2unif": {
            "ens4": "up16_fe_lse010", "glacier_v2": "up16_unif", "flare_v1": "up16_fe_lse015",
            "flare_v2": "up16_fe_lse010", "w13c1": "up16_fe", "anacross": "up16_fe_lse100",
        },
        "P2_lse_matchers_g2peak": {
            "ens4": "up16_fe_lse010", "glacier_v2": "up16_unif_peak10", "flare_v1": "up16_fe_lse015",
            "flare_v2": "up16_fe_lse010", "w13c1": "up16_fe", "anacross": "up16_fe_lse100",
        },
        "P3_lse_sharp_g2peak": {
            "ens4": "up16_fe_lse008", "glacier_v2": "up16_unif_peak10", "flare_v1": "up16_fe_lse015",
            "flare_v2": "up16_fe_lse008", "w13c1": "up16_fe", "anacross": "up16_fe_lse050",
        },
        "P4_lse_ce_g2peak": {
            "ens4": "up16_fe_ce_lse010", "glacier_v2": "up16_unif_peak10_sp", "flare_v1": "up16_fe_lse015",
            "flare_v2": "up16_fe_ce_lse010", "w13c1": "up16_fe", "anacross": "up16_fe_ce_lse100",
        },
        # Clean component ablations!
        "P5_anacross_lse100_only": {**b1_map, "anacross": "up16_fe_lse100"},
        "P6_cv2_lse_only": {**b1_map, "ens4": "up16_fe_lse010", "flare_v1": "up16_fe_lse015", "flare_v2": "up16_fe_lse010", "w13c1": "up16_fe"},
        "P7_g2peak_only": {**b1_map, "glacier_v2": "up16_unif_peak10"},
        # Exact up_to_3 non-regression checks!
        "P8_up3_P1_check": {
            "ens4": "up3_fe_lse010", "glacier_v2": "up3_unif", "flare_v1": "up3_fe_lse015",
            "flare_v2": "up3_fe_lse010", "w13c1": "up3_fe", "anacross": "up3_fe_lse100",
        },
        "P9_up3_P2_check": {
            "ens4": "up3_fe_lse010", "glacier_v2": "up3_unif_peak10", "flare_v1": "up3_fe_lse015",
            "flare_v2": "up3_fe_lse010", "w13c1": "up3_fe", "anacross": "up3_fe_lse100",
        },
    }

    sp_b1_noana, _ = build_stack(b1_map, include_anacross=False)
    sp_locked: dict[str, np.ndarray] = {}
    sp_live: dict[str, np.ndarray] = {}
    st_info: dict[str, dict[str, Any]] = {}
    ev_locked: dict[str, pd.DataFrame] = {}
    ev_live: dict[str, pd.DataFrame] = {}

    log("Evaluating all Physics v2 arms (BOTH exact stdR==1.0 locked AND raw live stage.py)...")
    for nm, pmap in arms.items():
        sp_l, info = build_stack(pmap, std_ref=sp_b1_noana, include_anacross=True)
        sp_u, _ = build_stack(pmap, std_ref=None, include_anacross=True)
        sp_locked[nm] = sp_l
        sp_live[nm] = sp_u
        st_info[nm] = info
        ev_locked[nm] = eval_dev04(sp_l)
        ev_live[nm] = eval_dev04(sp_u)

    # Also build Combined Part A (P2) + Part B (W13-C1 w=0.10 inside combiner_v2 with flare_v1 intact, nested 5-fold OOF)!
    log("Building Combined Part A (P2) + Part B (W13-C1 w=0.10 inside combiner_v2, flare_v1 intact) nested OOF check...")
    is_tb = ds_mols == "timsbench_plant_standards"
    is_fit_elig = ~is_tb
    is_np_fit = is_fit_elig & np.isin(ds_mols, DC.NP_DATASETS)
    is_gnps_fit = is_fit_elig & (~np.isin(ds_mols, DC.NP_DATASETS))
    mol_w = np.where(is_np_fit, 0.65 / float(is_np_fit.sum()), np.where(is_gnps_fit, 0.35 / float(is_gnps_fit.sum()), 0.0))

    p2m = arms["P2_lse_matchers_g2peak"]
    ch_p2 = {
        "ranker": get_pooled("ens4", p2m["ens4"]),
        "glacier": get_pooled("glacier_v2", p2m["glacier_v2"]),
        "flare_v1": get_pooled("flare_v1", p2m["flare_v1"]),
        "flare_v2": get_pooled("flare_v2", p2m["flare_v2"]),
        "iceberg": ic_sl,
        "subformula_ranker": get_pooled("w13_h2", p2m["w13c1"]),
    }
    w_base = dict(cv2_ship["global_weights"])
    fixed_w10 = {k: 0.90 * float(w_base[k]) for k in ("ranker", "glacier", "flare_v1", "flare_v2")}
    fixed_w10["subformula_ranker"] = 0.10
    frozen_pf_sl = np.nan_to_num(sl_full["prior"].to_numpy(np.float64), nan=0.0) + a_w * np.nan_to_num(sl_full["formula_llr_fix3"].to_numpy(np.float64), nan=0.0) + fla_sl
    ans_sl = sl_full["is_answer"].to_numpy(dtype=bool)
    ab_cv2 = np.zeros(n_cands, dtype=np.float64)
    for fid in ("0", "1", "2", "3", "4"):
        tr_m = is_fit_elig & (fold_strs != fid)
        val_m = (fold_strs == fid) & (~is_tb)
        bf_sc = _compute_ice_bf_scale(ch_p2["glacier"], ic_sl, s_mol, n_mol, tr_m)
        cfg_f = fit_combiner_constrained(
            s_mol, n_mol, ["ranker", "glacier", "flare_v1", "flare_v2", "subformula_ranker"], ch_p2,
            sp_b1_noana, frozen_pf_sl, ans_sl, regimes, tr_m,
            mol_sample_weights=mol_w, iceberg_backfill_into_glacier=True, iceberg_backfill_scale=bf_sc,
            fixed_weights=fixed_w10,
        )
        sp_f, _ = apply_combiner_ext(cfg_f, s_mol, n_mol, ch_p2, sp_b1_noana, regimes)
        ab_cv2[val_m[s_mol]] = sp_f[val_m[s_mol]]
    bf_all = _compute_ice_bf_scale(ch_p2["glacier"], ic_sl, s_mol, n_mol, is_fit_elig)
    cfg_all = fit_combiner_constrained(
        s_mol, n_mol, ["ranker", "glacier", "flare_v1", "flare_v2", "subformula_ranker"], ch_p2,
        sp_b1_noana, frozen_pf_sl, ans_sl, regimes, is_fit_elig,
        mol_sample_weights=mol_w, iceberg_backfill_into_glacier=True, iceberg_backfill_scale=bf_all,
        fixed_weights=fixed_w10,
    )
    sp_all_ab, _ = apply_combiner_ext(cfg_all, s_mol, n_mol, ch_p2, sp_b1_noana, regimes)
    ab_cv2[is_tb[s_mol]] = sp_all_ab[is_tb[s_mol]]
    ana_p2 = get_pooled("anacross", p2m["anacross"])
    cov_p2 = np.isfinite(ana_p2)
    ab_sp, _ = PS.blend(ab_cv2 + fla_sl, np.where(cov_p2, ana_p2, 0.0), s_mol, 0.25, mode="raw", covered=cov_p2)
    ab_sp = ab_sp - fla_sl
    sp_locked["AB_P2_plus_w13c1_w10"] = ab_sp
    sp_live["AB_P2_plus_w13c1_w10"] = ab_sp
    ev_locked["AB_P2_plus_w13c1_w10"] = eval_dev04(ab_sp)
    ev_live["AB_P2_plus_w13c1_w10"] = ev_locked["AB_P2_plus_w13c1_w10"]
    st_info["AB_P2_plus_w13c1_w10"] = {"cv2_raw_stdR": 1.0}

    # Clean Nested 5-Fold OOF Selection across ONLY the 5 principled hypotheses {B1_up16_live, P1, P2, P3, P4}!
    oof_cands = ["B1_up16_live", "P1_lse_matchers_g2unif", "P2_lse_matchers_g2peak", "P3_lse_sharp_g2peak", "P4_lse_ce_g2peak"]
    oof_sp_l = sp_locked["B1_up16_live"].copy()
    oof_sp_u = sp_live["B1_up16_live"].copy()
    oof_sel: dict[str, str] = {}
    for fid in ("0", "1", "2", "3", "4"):
        tr_m = is_fit_elig & (fold_strs != fid)
        val_m = (fold_strs == fid) & (~is_tb)
        w_tr = np.where(tr_m, mol_w, 0.0)
        best_a = max(oof_cands, key=lambda a: float(np.nansum(w_tr * ev_live[a]["rr_noref"].to_numpy(np.float64))))
        oof_sel[fid] = best_a
        oof_sp_l[val_m[s_mol]] = sp_locked[best_a][val_m[s_mol]]
        oof_sp_u[val_m[s_mol]] = sp_live[best_a][val_m[s_mol]]
    best_full = max(oof_cands, key=lambda a: float(np.nansum(mol_w * ev_live[a]["rr_noref"].to_numpy(np.float64))))
    oof_sp_l[is_tb[s_mol]] = sp_locked[best_full][is_tb[s_mol]]
    oof_sp_u[is_tb[s_mol]] = sp_live[best_full][is_tb[s_mol]]
    sp_locked["OOF_physics_v2"] = oof_sp_l
    sp_live["OOF_physics_v2"] = oof_sp_u
    ev_locked["OOF_physics_v2"] = eval_dev04(oof_sp_l)
    ev_live["OOF_physics_v2"] = eval_dev04(oof_sp_u)
    log(f"Clean Nested 5-fold OOF selected: {oof_sel} | full_excl_tb={best_full}")

    # Compile dev04 tables with 95% CIs (both exact stdR==1.0 locked AND raw live stage.py!)
    all_names = list(arms.keys()) + ["OOF_physics_v2", "AB_P2_plus_w13c1_w10"]
    dev04_report: dict[str, Any] = {}
    for nm in all_names:
        dev04_report[nm] = {
            "scale_audit": st_info.get(nm, {}),
            "std_locked_vs_B1_up16_live": {
                mode: {s: _paired_boot(ev_locked[nm][f"rr_{mode}"].to_numpy()[m], ev_locked["B1_up16_live"][f"rr_{mode}"].to_numpy()[m]) for s, m in slice_masks.items()}
                for mode in ("noref", "twins", "nolib")
            },
            "raw_live_stage_vs_B1_up16_live": {
                mode: {s: _paired_boot(ev_live[nm][f"rr_{mode}"].to_numpy()[m], ev_live["B1_up16_live"][f"rr_{mode}"].to_numpy()[m]) for s, m in slice_masks.items()}
                for mode in ("noref", "twins", "nolib")
            },
            "raw_live_stage_vs_B0_up3_live": {
                mode: {s: _paired_boot(ev_live[nm][f"rr_{mode}"].to_numpy()[m], ev_live["B0_up3_live"][f"rr_{mode}"].to_numpy()[m]) for s, m in slice_masks.items()}
                for mode in ("noref", "twins", "nolib")
            },
        }
        nr_l = dev04_report[nm]["std_locked_vs_B1_up16_live"]["noref"]
        nr_u = dev04_report[nm]["raw_live_stage_vs_B1_up16_live"]["noref"]
        nr_0 = dev04_report[nm]["raw_live_stage_vs_B0_up3_live"]["noref"]
        log(
            f"  [LIVE noref {nm:24s}] vs B1_up16: "
            f"env={nr_u['enveda_0_4']['diff']:+.4f} [{nr_u['enveda_0_4']['ci95'][0]:+.4f},{nr_u['enveda_0_4']['ci95'][1]:+.4f}] "
            f"tb={nr_u['timsbench']['diff']:+.4f} "
            f"pub={nr_u['public_np_0_4']['diff']:+.4f} [{nr_u['public_np_0_4']['ci95'][0]:+.4f},{nr_u['public_np_0_4']['ci95'][1]:+.4f}] "
            f"gnps={nr_u['gnps_0_4']['diff']:+.4f} "
            f"dev={nr_u['dev_0_4']['diff']:+.4f} [{nr_u['dev_0_4']['ci95'][0]:+.4f},{nr_u['dev_0_4']['ci95'][1]:+.4f}] "
            f"imb={nr_u['dual_pol_imbalanced']['diff']:+.4f} | stdLock_dev={nr_l['dev_0_4']['diff']:+.4f} | vs_up3_env={nr_0['enveda_0_4']['diff']:+.4f}"
        )

    # Full-stack S0-2 exposure DiD audit on S_sel!
    log("Running full-stack S0-2 exposure DiD audit on S_sel...")
    sp_parts = []
    for ds, h in DEV_DATASET_HASHES.items():
        ids = mols.loc[mols["dataset"] == ds, "molecule_id"].astype(str).tolist()
        s = pq.read_table(INPUTS / "evaluation" / ds / h / "splits.parquet", columns=["case_id", "component_id", "scaffold_group_id", "fold"], filters=[("case_id", "in", ids), ("fold", "in", list(DEV_FOLDS))]).to_pandas()
        sp_parts.append(s.assign(dataset=ds))
    m_sp = mols.merge(pd.concat(sp_parts, ignore_index=True).rename(columns={"case_id": "molecule_id", "fold": "split_fold"}), on=["dataset", "molecule_id"])
    sel = m_sp[m_sp["component_id"].map(is_s_sel) & ~m_sp["molecule_id"].isin(INSPECTED_ENVEDA_MOLS)].reset_index(drop=True)
    sel_ids = set(sel["molecule_id"].astype(str))
    pk = pq.read_table(INPUTS / "w13_unified_timstof_pack" / "molecules.parquet", columns=["ik14", "is_train_mol", "is_hard_neg_only"]).to_pandas().drop_duplicates("ik14").set_index("ik14")
    real_sp = pq.read_table(INPUTS / "w13_unified_timstof_pack" / "real_spectra.parquet", columns=["ik14", "is_e180"]).to_pandas()
    e180_ik = set(real_sp.loc[real_sp["is_e180"].astype(bool), "ik14"].astype(str))
    non_e180_ik = set(real_sp.loc[~real_sp["is_e180"].astype(bool), "ik14"].astype(str))
    s_df = sl_full[sl_full["molecule_id"].astype(str).isin(sel_ids)][[*KEY_COLS, "smiles", "formula_key", "is_answer", "flare_v2_ref"]].rename(columns={"flare_v2_ref": "flare_v2"}).copy()
    s_df = s_df.merge(sel[["dataset", "molecule_id", "scaffold_group_id"]], on=["dataset", "molecule_id"])
    ks = s_df["key"].astype(str)
    in_pk = ks.isin(pk.index)
    is_tm = ks.map(pk["is_train_mol"]).fillna(False).astype(bool)
    is_hn = ks.map(pk["is_hard_neg_only"]).fillna(False).astype(bool)
    s_df["exposure"] = np.where(~in_pk, "unseen", np.where(is_tm, "train_mol", np.where(is_hn, "hard_neg_only", "unseen")))
    is_e, is_r = ks.isin(e180_ik), ks.isin(non_e180_ik)
    s_df["sub_exposure"] = np.where(s_df["exposure"] != "train_mol", s_df["exposure"], np.where(is_e & ~is_r, "e180_only_train", np.where(is_r, "real_non_e180_train", "sim_only_train")))
    ans_s = s_df[s_df["is_answer"].astype(bool)]
    afk = ans_s.groupby("molecule_id")["formula_key"].agg(set)
    asmi = ans_s.groupby("molecule_id")["smiles"].first()
    riv = s_df[~s_df["is_answer"].astype(bool) & s_df["molecule_id"].isin(afk.index)].copy()
    riv["same_formula"] = [fk in afk[mid] for fk, mid in zip(riv["formula_key"], riv["molecule_id"])]
    fpc = {}
    for smi in pd.concat([asmi, riv["smiles"]]).dropna().unique():
        m_obj = Chem.MolFromSmiles(smi)
        if m_obj is not None:
            Chem.RemoveStereochemistry(m_obj)
            fpc[smi] = _MORGAN_GEN.GetFingerprint(m_obj)
    riv["tbin"] = pd.cut([DataStructs.TanimotoSimilarity(fpc[asmi[m]], fpc[s]) if (asmi[m] in fpc and s in fpc) else np.nan for m, s in zip(riv["molecule_id"], riv["smiles"])], TANIMOTO_BINS, labels=False)
    did_arms = ["B0_up3_live", "B1_up16_live", "P1_lse_matchers_g2unif", "P2_lse_matchers_g2peak", "P3_lse_sharp_g2peak", "P4_lse_ce_g2peak", "OOF_physics_v2", "AB_P2_plus_w13c1_w10"]
    did_report = _quick_s02_did(riv, sl_full[list(KEY_COLS)], {k: sp_live[k] for k in did_arms})
    for k, v in did_report.items():
        log(f"  [Full-Stack S_sel DiD] {k:24s}: train_mol={v['train_mol']['mean']:+.4f} | real_non_e180={v['real_non_e180_train']['mean']:+.4f}")

    # Coupled boardsim_ac dev_2_3 (m7_probes + all 5 strata) on raw live stage.py!
    bs_arms = [
        "B0_up3_live",
        "B1_up16_live",
        "P1_lse_matchers_g2unif",
        "P2_lse_matchers_g2peak",
        "P3_lse_sharp_g2peak",
        "P4_lse_ce_g2peak",
        "P5_anacross_lse100_only",
        "P6_cv2_lse_only",
        "P7_g2peak_only",
        "OOF_physics_v2",
        "AB_P2_plus_w13c1_w10",
    ]
    log(f"Running coupled boardsim_ac dev_2_3 (m7_probes + m6_sub1) for {len(bs_arms)} Physics v2 arms (RAW LIVE stage.py)...")
    BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
    manifest_bs = BAD.filter_manifest_by_split(read_board_manifest(), split="dev_2_3", sealed_confirm_locked=False)
    boards = BAC.sample_virtual_boards(manifest_bs, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)
    bctx = BAC.BoardSimContext(
        manifest_bs, cube_dir=INPUTS / "dev04_cube", cache_dir=BAC.DEFAULT_CACHE_DIR,
        load_reach=True, load_bdn=True, log=log,
    )
    prim_pairs = set(bctx.mol_cands.keys())
    sl_prim_idx = np.flatnonzero([((str(d), str(m)) in prim_pairs) for d, m in zip(sl_full["dataset"], sl_full["molecule_id"])])
    sl_prim = sl_full.iloc[sl_prim_idx][["dataset", "molecule_id", "key"]].reset_index(drop=True)
    spec_0492 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
    bdn_pairs: dict[str, Any] = {}
    orig_prep = BAC._prepare_molecule_stage1_stage2

    bs_raw: dict[str, dict[str, Any]] = {}
    for aname in bs_arms:
        sp_arr = sp_live[aname][sl_prim_idx]
        lk: dict[tuple[str, str], dict[str, float]] = {}
        tmp_df = sl_prim.assign(sp_new=sp_arr)
        for (ds, mid), grp in tmp_df.groupby(["dataset", "molecule_id"], sort=False):
            lk[(str(ds), str(mid))] = dict(zip(grp["key"].astype(str), grp["sp_new"].to_numpy(np.float64)))
        bctx._prob_cache.clear()

        def wrapped_prep(c_ctx, ds, mid, stratum, sp_spec, **kw):
            df, excl = orig_prep(c_ctx, ds, mid, stratum, sp_spec, **kw)
            mm = lk.get((str(ds), str(mid)))
            if df.empty or not mm:
                return df, excl
            sl_idx = np.flatnonzero(df["in_shortlist"].to_numpy(dtype=bool))
            if len(sl_idx) == 0:
                return df, excl
            ks_l = df["key"].astype(str).to_numpy()[sl_idx]
            sp_all = df["sp_all"].to_numpy(dtype=np.float64).copy()
            tot = df["tot_base"].to_numpy(dtype=np.float64).copy()
            old_sl = sp_all[sl_idx].copy()
            new_sl = old_sl.copy()
            matched = 0
            for j, k in enumerate(ks_l):
                if k in mm:
                    new_sl[j] = mm[k]
                    matched += 1
            if matched > 0:
                delta = new_sl - old_sl
                sp_all[sl_idx] = new_sl
                tot[sl_idx] = tot[sl_idx] + delta
                df["sp_all"] = sp_all
                df["tot_base"] = tot
                df["sp_plus_f"] = sp_all + df["formula"].to_numpy(dtype=np.float64)
            return df, excl

        BAC._prepare_molecule_stage1_stage2 = wrapped_prep
        try:
            spec_arm = replace(spec_0492, name=aname, subformula_ranker_weight=0.0)
            bs_raw[aname] = BAC.evaluate_profile_across_boards(bctx, boards, spec_arm, precomputed_bdn_pairs=bdn_pairs)
        finally:
            BAC._prepare_molecule_stage1_stage2 = orig_prep
            bctx._prob_cache.clear()
        log(f"  [boardsim done] {aname}")

    bs_report: dict[str, Any] = {}
    r_b1 = bs_raw["B1_up16_live"]
    r_b0 = bs_raw["B0_up3_live"]
    for aname in bs_arms:
        ra = bs_raw[aname]
        c1 = BAC.compare_profiles(ra, r_b1)
        c0 = BAC.compare_profiles(ra, r_b0)
        m7_1 = _m7_board_delta(ra, r_b1)
        m7_0 = _m7_board_delta(ra, r_b0)
        bs_report[aname] = {
            "m7_vs_B1_up16_live": m7_1,
            "m7_vs_B0_up3_live": m7_0,
            "vs_B1_up16_live": {"m6_sub1": c1["expected_board_mrr"]["presets"]["m6_sub1_calibrated"], "overall": c1["overall"], "by_stratum": c1["by_stratum"]},
            "vs_B0_up3_live": {"m6_sub1": c0["expected_board_mrr"]["presets"]["m6_sub1_calibrated"], "overall": c0["overall"], "by_stratum": c0["by_stratum"]},
            "h_top1": _compute_h_top1_summary(ra),
        }
        bs1 = c1["by_stratum"]
        log(
            f"  [boardsim {aname:24s}] vs B1_up16: "
            f"m7={m7_1['delta']:+.4f} [{m7_1['ci_lo']:+.4f},{m7_1['ci_hi']:+.4f}] | "
            f"C1={bs1['Class1_twins']['delta']:+.4f} "
            f"C2A={bs1['Class2A_coconut']['delta']:+.4f} [{bs1['Class2A_coconut']['ci_lo']:+.4f},{bs1['Class2A_coconut']['ci_hi']:+.4f}] "
            f"C2B={bs1['Class2B_unannot']['delta']:+.4f} "
            f"C3A={bs1['Class3A_1hop']['delta']:+.4f} "
            f"C3B={bs1['Class3B_cluster']['delta']:+.4f} | vs_up3 m7={m7_0['delta']:+.4f}"
        )

    out_p = OUT_DIR / "part_a_physics_v2_eval.json"
    rep = {
        "schema_version": "w18_c2a_part_a_physics_v2_eval/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "casmi_files_read": 0,
        "sealed_1_3_read": False,
        "p3_blind_exact_zero": True,
        "anacross_up16_info": anacross_info,
        "oof_selected_by_fold": oof_sel,
        "oof_best_full_excl_tb": best_full,
        "dev04_0494": dev04_report,
        "full_stack_s02_exposure_did": did_report,
        "boardsim_dev23_0494_live": bs_report,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    out_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    log(f"COMPLETE! Wrote {out_p} in {rep['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
