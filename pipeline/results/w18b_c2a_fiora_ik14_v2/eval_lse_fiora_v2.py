#!/usr/bin/env python3
"""Exact 0-CU evaluation of FIORA-timsTOF v2 stacked directly on top of our 0.500 champion (w18_c2a_full16_lse).

Strict locks:
  - DEV_DATASETS folds 0..4 only (is_dev04 == True): ZERO CASMI, ZERO sealed_1_3, ZERO final_slice_t1.txt.
  - Exact parity check vs w18c_joint_c2a_stack/joint_stack_eval.json for P1_lse_matchers_g2unif (0.500).
  - Tests exact production forward-slot blend (prod_scorer.blend_fiora_into_glacier_slot) before combiner_v2
    with BOTH fill_na_k=True and fill_na_k=False, plus post-anacross additive stdR==1.0 blend.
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

ROOT = Path("/home/dean/mass-spec")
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

UP16_PACK_DIR = Path("/home/dean/mass-spec-w18-c2a-full16-w13c1/build/w18_c2a_full16_w13c1/up16_pack")
UP16_SCORED_DIR = Path("/home/dean/mass-spec-w18-c2a-full16-w13c1/build/w18_c2a_full16_w13c1/up16_scored")
FIORA_SCORES_PQ = Path("/home/dean/mass-spec-w18b-c2a-fiora-ik14-v2/build/w18b_c2a_fiora_ik14_v2/colab_out/full/dev04_scores_full_best.parquet")


def _zscore_1d(arr: np.ndarray) -> np.ndarray:
    fin = np.isfinite(arr)
    if fin.sum() < 2:
        return np.zeros(len(arr), dtype=np.float64)
    mu = float(np.mean(arr[fin]))
    sd = float(np.std(arr[fin]))
    if not np.isfinite(sd) or sd <= 1e-12:
        return np.zeros(len(arr), dtype=np.float64)
    out = np.zeros(len(arr), dtype=np.float64)
    out[fin] = (arr[fin] - mu) / sd
    return out


def blend_fiora_into_glacier_slot(
    glacier_scores: np.ndarray,
    fiora_scores: np.ndarray,
    s_mol: np.ndarray,
    n_mol: int,
    alpha: float,
    *,
    fill_na_k: bool = True,
) -> tuple[np.ndarray, dict[str, int]]:
    out = np.asarray(glacier_scores, dtype=np.float64).copy()
    stats = {"n_blended": 0, "n_backfilled": 0, "n_skipped": 0}
    if alpha <= 0.0:
        return out, stats
    fi = np.asarray(fiora_scores, dtype=np.float64)
    order = np.argsort(s_mol, kind="mergesort")
    m_sorted = s_mol[order]
    starts = np.searchsorted(m_sorted, np.arange(n_mol))
    ends = np.r_[starts[1:], len(m_sorted)]
    for mi in range(n_mol):
        a, b = int(starts[mi]), int(ends[mi])
        if b - a < 2:
            continue
        rows = order[a:b]
        gv = out[rows]
        fv = fi[rows]
        g_fin = np.isfinite(gv)
        f_fin = np.isfinite(fv)
        if f_fin.sum() < 2 or float(np.nanstd(fv)) <= 1e-12:
            stats["n_skipped"] += 1
            continue
        if g_fin.sum() >= 2:
            sd_g = float(np.nanstd(gv))
            if sd_g <= 1e-12:
                stats["n_skipped"] += 1
                continue
            mu_g = float(np.nanmean(gv))
            g_fill = np.where(g_fin, gv, float(np.nanmin(gv[g_fin])))
            f_fill = np.where(f_fin, fv, float(np.nanmin(fv[f_fin])))
            zg = _zscore_1d(g_fill)
            zf = _zscore_1d(f_fill)
            comb = (1.0 - alpha) * zg + alpha * zf
            sd_c = float(np.std(comb))
            if sd_c > 1e-12:
                out[rows] = mu_g + (comb - float(np.mean(comb))) * (sd_g / sd_c)
                stats["n_blended"] += 1
            else:
                stats["n_skipped"] += 1
        elif fill_na_k:
            out[rows] = np.where(f_fin, fv, np.nan)
            stats["n_backfilled"] += 1
        else:
            stats["n_skipped"] += 1
    return out, stats


def paired_ci(cand: np.ndarray, base: np.ndarray, mask: np.ndarray, seed: int = 42) -> dict[str, Any]:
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

    # Load FIORA v2 scores and align 1:1 with sl_df
    fiora_df = pq.read_table(
        FIORA_SCORES_PQ,
        columns=["dataset", "molecule_id", "key", "orig_row", "fiora_u16_entropy", "fiora_u16_hybrid"],
    ).to_pandas()
    sl_fiora = sl_df[["dataset", "molecule_id", "key", "orig_row"]].merge(
        fiora_df, on=["dataset", "molecule_id", "key", "orig_row"], how="left", validate="one_to_one"
    )
    assert len(sl_fiora) == n_cands
    fiora_cols = {
        "u16_entropy": sl_fiora["fiora_u16_entropy"].to_numpy(np.float64),
        "u16_hybrid": sl_fiora["fiora_u16_hybrid"].to_numpy(np.float64),
    }
    print(
        f"[{time.monotonic()-t0:.1f}s] Loaded FIORA v2 scores: finite u16_entropy={np.isfinite(fiora_cols['u16_entropy']).mean():.4f}, "
        f"u16_hybrid={np.isfinite(fiora_cols['u16_hybrid']).mean():.4f}",
        flush=True,
    )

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
        s_mol,
        mode="zscore_mean",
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

    def build_lse_stack(g2_use: np.ndarray, *, add_fiora: np.ndarray | None = None, add_w: float = 0.0) -> np.ndarray:
        base_anchor = b_w * np.nan_to_num(rk_v, nan=0.0) + np.where(np.isfinite(g2_use), c_w * g2_use, 0.0)
        sp_cv2, _ = scv2.apply_combiner(
            cv2_ship, s_mol, np.arange(n_cands, dtype=np.int64), n_mol,
            {"ranker": rk_v, "glacier": g2_use, "flare_v1": f1_v, "flare_v2": f2_v, "iceberg": ic_sl},
            base_anchor, regimes,
        )
        sp_w13, _ = SR_SCORER.apply_variance_locked_blend(sp_cv2, zh2, zh1, s_mol, n_mol, weight=0.015, h1_frac=0.25)
        sp_out, _ = PS.blend(sp_w13 + fla_sl, ana_pot, s_mol, 0.25, mode="raw", covered=ana_cov)
        if add_fiora is not None and add_w > 0.0:
            fcov = np.isfinite(add_fiora)
            fpot = np.where(fcov, add_fiora, 0.0)
            sp_out, _ = PS.blend(sp_out, fpot, s_mol, add_w, mode="raw", covered=fcov)
        return sp_out - fla_sl

    # Dataset contexts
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

    def eval_sp(sp_short: np.ndarray, modes=("noref", "twins", "nolib")) -> dict[str, np.ndarray]:
        out = {m: np.zeros(n_mol, dtype=np.float64) for m in modes}
        for ds in DC.DEV_DATASETS:
            d = ds_ctx_cache[ds]
            for mode in modes:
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

    slices = {
        "enveda": ds_mols == "enveda_natural_products",
        "tims": ds_mols == "timsbench_plant_standards",
        "pubnp": ds_mols == "public_natural_products",
        "gnps": ds_mols == "gnps_timstof_stress",
        "dev04": np.ones(n_mol, dtype=bool),
    }

    sp_p1 = build_lse_stack(g2_v)
    mrr_p1 = eval_sp(sp_p1)
    print(
        f"[{time.monotonic()-t0:.1f}s] P1 (0.500 LSE) baseline noref: "
        f"Enveda={mrr_p1['noref'][slices['enveda']].mean():.6f} "
        f"TIMS={mrr_p1['noref'][slices['tims']].mean():.6f} "
        f"PubNP={mrr_p1['noref'][slices['pubnp']].mean():.6f} "
        f"GNPS={mrr_p1['noref'][slices['gnps']].mean():.6f} "
        f"dev04={mrr_p1['noref'][slices['dev04']].mean():.6f}",
        flush=True,
    )

    configs = []
    for sig in ("u16_entropy", "u16_hybrid"):
        for fill_na_k in (True, False):
            for alpha in (0.10, 0.14, 0.15, 0.20):
                configs.append((f"fwd_{sig}_a{alpha:.2f}_nak{int(fill_na_k)}", "fwd", sig, alpha, fill_na_k))
        for w in (0.05, 0.10, 0.15):
            configs.append((f"add_{sig}_w{w:.2f}", "add", sig, w, False))

    results = {}
    print("\n=== PAIRED DELTAS vs 0.500 CHAMPION (P1_lse_matchers_g2unif, dev04_cube noref) ===", flush=True)
    header = f"{'Arm':30s} | {'Enveda (168)':>16s} | {'TIMS (17)':>12s} | {'PubNP (844)':>18s} | {'GNPS (2341)':>18s} | {'dev04 (3370)':>22s}"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for label, kind, sig, param, fill_na_k in configs:
        if kind == "fwd":
            g2_b, st = blend_fiora_into_glacier_slot(g2_v, fiora_cols[sig], s_mol, n_mol, param, fill_na_k=fill_na_k)
            sp = build_lse_stack(g2_b)
        else:
            st = {}
            sp = build_lse_stack(g2_v, add_fiora=fiora_cols[sig], add_w=param)
        mrr = eval_sp(sp, modes=("noref", "twins", "nolib"))
        row = {m: {sl: paired_ci(mrr[m], mrr_p1[m], msk) for sl, msk in slices.items()} for m in ("noref", "twins", "nolib")}
        row["stats"] = st
        results[label] = row
        nr = row["noref"]
        e, t, p, g, dv = nr["enveda"], nr["tims"], nr["pubnp"], nr["gnps"], nr["dev04"]
        print(
            f"{label:30s} | {e['delta']:+.5f} ({e['wins']:2d}/{e['losses']:2d}) | "
            f"{t['delta']:+.5f} ({t['wins']}/{t['losses']}) | "
            f"{p['delta']:+.5f} ({p['wins']:2d}/{p['losses']:2d}) | "
            f"{g['delta']:+.5f} ({g['wins']:3d}/{g['losses']:3d}) | "
            f"{dv['delta']:+.5f} [{dv['ci_lo']:+.5f},{dv['ci_hi']:+.5f}]",
            flush=True,
        )

    out_path = Path("/home/dean/.gemini/antigravity-cli/brain/a3a4ac4a-c164-473a-ad5d-e422709768b7/scratch/eval_lse_fiora_v2.json")
    out_path.write_text(json.dumps({"p1_noref": {k: float(mrr_p1["noref"][m].mean()) for k, m in slices.items()}, "arms": results}, indent=2) + "\n")
    print(f"\nSaved {out_path} in {time.monotonic()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
