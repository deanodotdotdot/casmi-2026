#!/usr/bin/env python3
"""Strict nested 5-fold OOF evaluation of FIORA-timsTOF v2 on top of our 0.500 champion (`w18_c2a_full16_lse`).

Zero in-sample tuning:
  - For each held-out fold f in {0,1,2,3,4}, selects (metric, alpha) from grid strictly on the 4 training folds
    (enveda + public_np + gnps in folds != f, maximizing dev04 noref MRR subject to non-negative enveda delta on
    the 4 training folds).
  - Evaluates `timsbench` 100% zero-shot using the setting selected on folds 0..4 (never seeing timsbench).
  - Also evaluates strict fixed-metric nested OOF (hybrid-only and entropy-only) across alpha in {0.0, 0.05, 0.10, 0.14, 0.15, 0.20}.
"""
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
from pipeline.fiora_timstof.prod_scorer import blend_fiora_into_glacier_slot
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

UP16_PACK_DIR = Path("/home/dean/mass-spec-w18-c2a-full16-w13c1/build/w18_c2a_full16_w13c1/up16_pack")
UP16_SCORED_DIR = Path("/home/dean/mass-spec-w18-c2a-full16-w13c1/build/w18_c2a_full16_w13c1/up16_scored")
FIORA_SCORES_PQ = Path("/home/dean/mass-spec-w18b-c2a-fiora-ik14-v2/build/w18b_c2a_fiora_ik14_v2/colab_out/full/dev04_scores_full_best.parquet")
OUT_DIR = Path(__file__).resolve().parent


def paired_ci(cand: np.ndarray, base: np.ndarray, mask: np.ndarray, seed: int = 20261211) -> dict[str, Any]:
    c = cand[mask]
    b = base[mask]
    d = c - b
    n = len(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(2000, n))
    boots = d[idx].mean(axis=1)
    return {
        "n": int(n),
        "base": float(b.mean()),
        "cand": float(c.mean()),
        "delta": float(d.mean()),
        "ci_lo": float(np.quantile(boots, 0.025)),
        "ci_hi": float(np.quantile(boots, 0.975)),
        "wins": int((d > 1e-12).sum()),
        "losses": int((d < -1e-12).sum()),
    }


def main() -> int:
    t0 = time.monotonic()
    dev_ds = sorted(DEV_DATASET_HASHES.keys())
    DC.assert_no_casmi(dev_ds)
    ds_filt = [("dataset", "in", dev_ds)]

    mols = pq.read_table(
        INPUTS / "dev04_cube" / "molecules.parquet",
        filters=[("is_dev04", "==", True), ("fold", "in", list(DEV_FOLDS)), ("dataset", "in", dev_ds)],
    ).to_pandas().reset_index(drop=True)
    mols["mol_idx"] = np.arange(len(mols), dtype=np.int32)
    n_mol = len(mols)
    ds_mols = mols["dataset"].astype(str).to_numpy()
    folds = mols["fold"].astype(str).to_numpy()
    mids_all = mols["molecule_id"].astype(str).tolist()
    want_mids = set(mids_all)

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
    fiora_cols = {
        "entropy": sl_fiora["fiora_u16_entropy"].to_numpy(np.float64),
        "hybrid": sl_fiora["fiora_u16_hybrid"].to_numpy(np.float64),
    }

    base = pq.read_table(INPUTS / "dev04_cube" / "base_candidates.parquet", filters=ds_filt).to_pandas()
    base = base[base["molecule_id"].astype(str).isin(want_mids)].reset_index(drop=True)
    ch_rk = pq.read_table(INPUTS / "dev04_cube" / "channels" / "ranker_ens4.parquet", filters=ds_filt).to_pandas()
    ch_ic = pq.read_table(INPUTS / "dev04_cube" / "channels" / "iceberg_backfill.parquet", filters=ds_filt).to_pandas()
    base = base.merge(ch_rk[[*KEY_COLS, "cos_ens4_zscore_mean"]], on=list(KEY_COLS), how="left", validate="one_to_one")
    sl_full = sl_df.merge(
        base[[*KEY_COLS, "formula_rank", "prior", "formula_llr_fix3", "raw_frag_v2", "raw_loss_v2", "raw_ana"]],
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

    def build_sp(metric: str | None, alpha: float) -> np.ndarray:
        if metric is None or alpha <= 0.0:
            g2_use = g2_v
        else:
            g2_use, _ = blend_fiora_into_glacier_slot(
                g2_v, fiora_cols[metric], s_mol, np.arange(n_cands, dtype=np.int64), n_mol, alpha, fill_na_k=True
            )
        base_anchor = b_w * np.nan_to_num(rk_v, nan=0.0) + np.where(np.isfinite(g2_use), c_w * g2_use, 0.0)
        sp_cv2, _ = scv2.apply_combiner(
            cv2_ship, s_mol, np.arange(n_cands, dtype=np.int64), n_mol,
            {"ranker": rk_v, "glacier": g2_use, "flare_v1": f1_v, "flare_v2": f2_v, "iceberg": ic_sl},
            base_anchor, regimes,
        )
        sp_w13, _ = SR_SCORER.apply_variance_locked_blend(sp_cv2, zh2, zh1, s_mol, n_mol, weight=0.015, h1_frac=0.25)
        sp_out, _ = PS.blend(sp_w13 + fla_sl, ana_pot, s_mol, 0.25, mode="raw", covered=ana_cov)
        return sp_out - fla_sl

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
    mid_to_idx = {mid: i for i, mid in enumerate(mids_all)}
    ds_ctx_cache = {}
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
            "mol_global_idx": np.array([mid_to_idx[m] for m in mols_ds], dtype=np.int64),
            "short": short_ds, "sl_pos": sl_pos_ds, "tot_non_sl": tot_non_sl, "pf_fla_sl": pf_fla_sl,
            "frank": sub["formula_rank"].to_numpy(np.int64), "is_ans": sub["is_answer"].to_numpy(dtype=bool),
            "molecules": mol_meta_by_id.loc[mols_ds].reset_index(drop=True), "lib_by_mode": lib_by_mode,
        }

    def eval_sp(sp_short: np.ndarray) -> dict[str, np.ndarray]:
        out = {m: np.zeros(n_mol, dtype=np.float64) for m in ("noref", "twins", "nolib")}
        for ds in DC.DEV_DATASETS:
            d = ds_ctx_cache[ds]
            for mode in ("noref", "twins", "nolib"):
                tot = d["tot_non_sl"].copy()
                tot[d["short"]] = d["pf_fla_sl"] + sp_short[d["sl_pos"]]
                lib_v, cut_v = d["lib_by_mode"][mode]
                ctx_bdn = {
                    "mode": mode, "mols": d["mols"], "mol_arr": d["mol_arr"], "short": d["short"],
                    "tot": tot.copy(), "lib_sim": None if lib_v is None else lib_v.copy(),
                    "lib_cut": cut_v.copy() if isinstance(cut_v, np.ndarray) else cut_v,
                    "candidates": d["sub"], "molecules": d["molecules"], "spec": base_arr_spec,
                }
                tot_m, lib_m, cut_m = BDN.cube_hook_recommended(ds, ctx_bdn)
                _, rr = J._eval_mrr_fast(d["mol_arr"], d["n_mol"], tot_m, d["frank"], d["is_ans"], lib_arr=lib_m, cutoff=cut_m)
                out[mode][d["mol_global_idx"]] = np.nan_to_num(rr, nan=0.0)
        return out

    alphas = (0.0, 0.05, 0.10, 0.14, 0.15, 0.20)
    grid_rr: dict[tuple[str, float], dict[str, np.ndarray]] = {}
    rr_base = eval_sp(build_sp(None, 0.0))
    grid_rr[("base", 0.0)] = rr_base
    for metric in ("hybrid", "entropy"):
        for a in alphas:
            if a == 0.0:
                grid_rr[(metric, 0.0)] = rr_base
            else:
                grid_rr[(metric, a)] = eval_sp(build_sp(metric, a))

    is_tb = ds_mols == "timsbench_plant_standards"
    is_env = ds_mols == "enveda_natural_products"
    is_fit = ~is_tb
    slices = {
        "enveda_0_4": is_env,
        "timsbench": is_tb,
        "public_np_0_4": ds_mols == "public_natural_products",
        "gnps_0_4": ds_mols == "gnps_timstof_stress",
        "dev_0_4": np.ones(n_mol, dtype=bool),
    }

    def select_cfg(cands: list[tuple[str, float]], mask: np.ndarray) -> tuple[str, float]:
        env_m = mask & is_env
        best_c = ("base", 0.0)
        best_score = -1e9
        for c in cands:
            d_env = float((grid_rr[c]["noref"][env_m] - rr_base["noref"][env_m]).mean())
            if d_env < -1e-12:
                continue
            sc = float((grid_rr[c]["noref"][mask] - rr_base["noref"][mask]).mean())
            if sc > best_score + 1e-12:
                best_score = sc
                best_c = c
        return best_c

    suites = {
        "nested_oof_hybrid_grid": [("hybrid", a) for a in alphas],
        "nested_oof_entropy_grid": [("entropy", a) for a in alphas],
        "nested_oof_joint_grid": [("hybrid", a) for a in alphas] + [("entropy", a) for a in alphas if a > 0.0],
    }
    report: dict[str, Any] = {"schema_version": "fiora_v2_on_0500_lse_nested_oof/v1", "alphas": list(alphas), "suites": {}}
    for sname, cands in suites.items():
        oof_rr = {md: rr_base[md].copy() for md in ("noref", "twins", "nolib")}
        chosen = {}
        for fid in ("0", "1", "2", "3", "4"):
            tr_m = is_fit & (folds != fid)
            va_m = is_fit & (folds == fid)
            c_best = select_cfg(cands, tr_m)
            chosen[fid] = [c_best[0], c_best[1]]
            for md in ("noref", "twins", "nolib"):
                oof_rr[md][va_m] = grid_rr[c_best][md][va_m]
        tb_best = select_cfg(cands, is_fit)
        for md in ("noref", "twins", "nolib"):
            oof_rr[md][is_tb] = grid_rr[tb_best][md][is_tb]
        res_s = {
            "chosen_by_fold": chosen,
            "timsbench_zeroshot_cfg": [tb_best[0], tb_best[1]],
            "paired_vs_0500": {
                md: {sl: paired_ci(oof_rr[md], rr_base[md], msk) for sl, msk in slices.items()}
                for md in ("noref", "twins", "nolib")
            },
        }
        report["suites"][sname] = res_s
        nr = res_s["paired_vs_0500"]["noref"]
        print(
            f"[{sname:24s}] folds={chosen} tb_zs={tb_best} | "
            f"Env={nr['enveda_0_4']['delta']:+.5f}({nr['enveda_0_4']['wins']}/{nr['enveda_0_4']['losses']}) "
            f"TIMS={nr['timsbench']['delta']:+.5f} "
            f"PubNP={nr['public_np_0_4']['delta']:+.5f} "
            f"GNPS={nr['gnps_0_4']['delta']:+.5f} "
            f"dev04={nr['dev_0_4']['delta']:+.5f}[{nr['dev_0_4']['ci_lo']:+.5f},{nr['dev_0_4']['ci_hi']:+.5f}]",
            flush=True,
        )

    out_p = OUT_DIR / "eval_lse_fiora_oof.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {out_p} in {time.monotonic()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
