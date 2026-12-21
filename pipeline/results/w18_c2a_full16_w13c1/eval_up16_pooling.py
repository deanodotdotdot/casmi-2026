#!/usr/bin/env python3
"""0-CU Step 3 Evaluator for Wave 18 Class 2A Exp 4:
True `up_to_16` Multi-Spectrum Polarity-Balanced & Scan-Quality Pooling (Part A)
+ Combined Part A+B Replay on `dev04_cube` & `boardsim_ac dev_2_3` (`m7_probes`).

Evaluates strictly on `is_dev04 == True` (folds 0-4, ZERO CASMI / external_check / sealed_1_3):
  1. Verifies exact `in_up_to_3` parity against `dev04_cube` channels & `W13-C1 T07`.
  2. Reconstructs exact per-scan `F7-AnaCross` LS potentials (`phis[si]`) verifying `bundle_digest`,
     `recon_digest`, and `P3 blind_max_abs == 0.0`.
  3. Standalone per-channel ablation (`U0 up_to_3` -> `U1 up_to_16 live` -> Fix #1 polarity balance ->
     Fix #2 adduct tiers -> Fix #3 spectral info/CE quality -> combined -> z-cal / LSE) across ALL 6 channels:
     `ens4`, `GLACIER v2`, `FLARE v1`, `FLARE v2`, `W13-C1 v2`, `F7-AnaCross`.
  4. Full-stack `0.494` (`w15_0492_anacross`: `combiner_v2` + `W13-C1` + `F7-AnaCross`, live `T1a_v2` + `BDN`)
     paired evaluation with strict nested 5-fold OOF hyperparameter selection (`timsbench` 100% zero-shot holdout,
     exact `stdR == 1.0`, `0%` prior shrinkage, `w >= 0`, `P3 blind == 0.0` verified!) on BOTH:
       - `dev04` (`Enveda 168`, `TIMS Bench 17`, `Public NP 844`, `GNPS 2,341`, `dev_0_4 3,370`, `noref/twins/nolib`)
       - `boardsim_ac dev_2_3` (`m7_probes` overall + `Class1_twins`, `Class2A_coconut`, `Class2B_unannot`,
         `Class3A_1hop`, `Class3B_cluster`).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.evaluation.orthogonal_scorecard import DEV_DATASET_HASHES, DEV_FOLDS, KEY_COLS  # noqa: E402
from pipeline.isomer_rank import batch_delta_net as BDN  # noqa: E402
from pipeline.isomer_rank import combiner as rank_combiner  # noqa: E402
from pipeline.isomer_rank import contrastive  # noqa: E402
from pipeline.isomer_rank import scorers as rank_scorers  # noqa: E402
from pipeline.isomer_rank import spectral_combiner_v2 as scv2  # noqa: E402
from pipeline.orth_anacross import prod_scorer as PS  # noqa: E402
from pipeline.orth_anacross import scoring as SC  # noqa: E402
from pipeline.orth_anacross import slates as SL  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.track1a_library_v2.t1a_v2_cube_hook import apply_t1a_v2_library  # noqa: E402
from pipeline.results.w15_ma1a_combiner_v2.eval_ma1a_combiner_v2 import _paired_boot, _zscore_per_mol  # noqa: E402
from pipeline.results.w15_ma1a_combiner_v2.eval_boardsim_dev23 import _compute_h_top1_summary  # noqa: E402
from pipeline.results.w15_ma1a_lite.w13c1_blend_hook import read_board_manifest  # noqa: E402
from pipeline.results.w16_anacross_audit.pack_bundles import compute_recon_digest  # noqa: E402
from pipeline.results.w18_c2a_full16_w13c1.run_part_b_oof_and_boardsim import M7_WEIGHTS, _m7_board_delta  # noqa: E402
from pipeline.subformula_ranker import scorer as SR_SCORER  # noqa: E402

PACK_DIR = OUT / "w18_c2a_full16_w13c1" / "up16_pack"
SCORED_DIR = OUT / "w18_c2a_full16_w13c1" / "up16_scored"
OUT_DIR = Path(__file__).resolve().parent

ADDUCT_TIERS: dict[str, dict[str, float]] = {
    "uniform": {},  # default 1.0 for every adduct
    "legacy": dict(contrastive.ADDUCT_WEIGHTS),
    "formate_equal": dict(contrastive.ADDUCT_WEIGHTS_FORMATE_EQUAL),
    "sharp_alkali_010": {
        "[M+H]+": 1.0, "[M-H]-": 1.0, "[M+CH2O2-H]-": 1.0,
        "[M+NH4]+": 0.4, "[M-2H2O+H]+": 0.3,
        "[M-H2O+H]+": 0.2, "[M+Cl]-": 0.2, "[M-H2O-H]-": 0.2,
        "[M+Na]+": 0.10, "[M+K]+": 0.10,
    },
    "sharp_alkali_005": {
        "[M+H]+": 1.0, "[M-H]-": 1.0, "[M+CH2O2-H]-": 1.0,
        "[M+NH4]+": 0.4, "[M-2H2O+H]+": 0.3,
        "[M-H2O+H]+": 0.2, "[M+Cl]-": 0.2, "[M-H2O-H]-": 0.2,
        "[M+Na]+": 0.05, "[M+K]+": 0.05,
    },
    "glacier_adduct": {
        "[M+H]+": 1.0, "[M-H]-": 1.0, "[M+CH2O2-H]-": 0.8,
        "[M+NH4]+": 0.5, "[M-H2O+H]+": 0.4, "[M-2H2O+H]+": 0.3,
        "[M+Cl]-": 0.4, "[M-H2O-H]-": 0.3,
    },
}


@dataclass(frozen=True)
class PoolPolicy:
    name: str
    adduct_tier: str = "formate_equal"  # key in ADDUCT_TIERS
    pol_mode: str = "none"              # "none" | "exact_50_50" | "quality_aware"
    pol_beta: float = 0.25              # used when pol_mode == "quality_aware" (0=max-weighted 50/50, 0.25/0.5=sublinear)
    peak_exp: float = 0.0               # exponent on log1p(max(n_frag_peaks_gt1pct, 0.5))
    ent_exp: float = 0.0                # exponent on (frag_entropy + 0.25)
    tic_exp: float = 0.0                # exponent on clip(frag_tic_frac, 0.05, 1.0)
    ce_step_mult: float = 1.0           # multiplier for stepped CE scans
    ce_ext_mult: float = 1.0            # multiplier for extreme single CE (>=70 or <=12 eV)
    sparse_mult: float = 1.0            # multiplier for sparse scans (n_peaks_raw <= 3 or n_frag_peaks <= 1)
    agg_mode: str = "linear"            # "linear" | "zcal" | "lse"
    lse_tau: float = 0.10               # temperature for agg_mode == "lse"
    up3_only: bool = False              # restrict strictly to in_up_to_3 == True


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def compute_scan_raw_weights(scans_df: pd.DataFrame, pol: PoolPolicy) -> np.ndarray:
    """Strictly spectrum-side weights `w_raw[scan_global_id] > 0` (ZERO candidate dependence -> P3 blind == 0.0)."""
    n = len(scans_df)
    table = ADDUCT_TIERS[pol.adduct_tier]
    if not table:
        w = np.ones(n, dtype=np.float64)
    else:
        w = np.array([float(table.get(str(a), 0.5)) for a in scans_df["adduct"]], dtype=np.float64)

    if pol.peak_exp != 0.0:
        n_fp = np.maximum(scans_df["n_frag_peaks_gt1pct"].to_numpy(np.float64), 0.5)
        w *= np.log1p(n_fp) ** float(pol.peak_exp)
    if pol.ent_exp != 0.0:
        ent = np.maximum(scans_df["frag_entropy"].to_numpy(np.float64), 0.0)
        w *= (ent + 0.25) ** float(pol.ent_exp)
    if pol.tic_exp != 0.0:
        tic = np.clip(scans_df["frag_tic_frac"].to_numpy(np.float64), 0.05, 1.0)
        w *= tic ** float(pol.tic_exp)
    if pol.ce_step_mult != 1.0:
        w *= np.where(scans_df["is_stepped_ce"].to_numpy(bool), float(pol.ce_step_mult), 1.0)
    if pol.ce_ext_mult != 1.0:
        w *= np.where(scans_df["is_extreme_ce"].to_numpy(bool), float(pol.ce_ext_mult), 1.0)
    if pol.sparse_mult != 1.0:
        is_sp = (scans_df["n_peaks_raw"].to_numpy(np.int64) <= 3) | (scans_df["n_frag_peaks"].to_numpy(np.int64) <= 1)
        w *= np.where(is_sp, float(pol.sparse_mult), 1.0)
    if pol.up3_only:
        w *= scans_df["in_up_to_3"].to_numpy(np.float64)
    return np.maximum(w, 0.0)


def pool_per_scan_scores(
    vals: np.ndarray,
    scans_df: pd.DataFrame,
    mol_slices: list[tuple[int, int, int, np.ndarray, np.ndarray]],
    n_cands: int,
    pol: PoolPolicy,
) -> np.ndarray:
    """Pool flat per-(cand, scan) array `vals` into per-candidate `(n_cands,)` array using strictly spectrum-side weights.

    `mol_slices`: list of `(mol_idx, pair_off, k_m, cand_row_idxs, scan_global_ids)` where `vals[pair_off : pair_off + v_m*k_m]`
    reshapes to `(v_m, k_m)`.
    """
    w_raw_all = compute_scan_raw_weights(scans_df, pol)
    is_neg_all = (scans_df["polarity"].astype(str).to_numpy() == "neg")
    out = np.full(n_cands, np.nan, dtype=np.float64)
    vals_f64 = np.asarray(vals, dtype=np.float64)

    for _mi, off, k_m, c_rows, sgids in mol_slices:
        v_m = len(sgids)
        mat = vals_f64[off : off + v_m * k_m].reshape(v_m, k_m)
        w_m = w_raw_all[sgids].copy()
        # Scan is usable if it has > 0 weight AND at least one finite value across candidates
        scan_fin = np.isfinite(mat).any(axis=1) & (w_m > 0.0)
        if not scan_fin.any():
            continue
        use_idx = np.flatnonzero(scan_fin)
        w_u = w_m[use_idx]
        neg_u = is_neg_all[sgids[use_idx]]
        pos_u = ~neg_u

        # Apply polarity balancing across usable scans (strictly spectrum-side!)
        if pol.pol_mode == "none" or (not (pos_u.any() and neg_u.any())):
            w_eff = w_u / float(w_u.sum())
        elif pol.pol_mode == "exact_50_50":
            w_eff = np.zeros_like(w_u)
            w_eff[pos_u] = 0.5 * (w_u[pos_u] / float(w_u[pos_u].sum()))
            w_eff[neg_u] = 0.5 * (w_u[neg_u] / float(w_u[neg_u].sum()))
        elif pol.pol_mode == "quality_aware":
            ws_p, wm_p = float(w_u[pos_u].sum()), float(w_u[pos_u].max())
            ws_n, wm_n = float(w_u[neg_u].sum()), float(w_u[neg_u].max())
            b_p = wm_p * ((ws_p / max(wm_p, 1e-12)) ** float(pol.pol_beta))
            b_n = wm_n * ((ws_n / max(wm_n, 1e-12)) ** float(pol.pol_beta))
            tot_b = b_p + b_n
            w_eff = np.zeros_like(w_u)
            w_eff[pos_u] = (b_p / tot_b) * (w_u[pos_u] / ws_p)
            w_eff[neg_u] = (b_n / tot_b) * (w_u[neg_u] / ws_n)
        else:
            raise ValueError(f"Unknown pol_mode: {pol.pol_mode}")

        sub = mat[use_idx]  # (u, k_m)
        if pol.agg_mode == "linear":
            # Exact NaN-safe weighted mean per candidate (matching contrastive.weighted_mean when all finite)
            fin_m = np.isfinite(sub)
            w_mat = np.where(fin_m, w_eff[:, None], 0.0)
            den = w_mat.sum(axis=0)
            num = np.where(fin_m, sub * w_mat, 0.0).sum(axis=0)
            pooled = np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), np.nan)
        elif pol.agg_mode == "zcal":
            # Per-scan within-molecule z-score, then weighted sum, rescaled to match linear mean/std
            fin_m = np.isfinite(sub)
            w_mat = np.where(fin_m, w_eff[:, None], 0.0)
            den = w_mat.sum(axis=0)
            lin = np.where(den > 0.0, np.where(fin_m, sub * w_mat, 0.0).sum(axis=0) / np.where(den > 0.0, den, 1.0), np.nan)
            z_sub = np.zeros_like(sub)
            for r_i in range(sub.shape[0]):
                z_sub[r_i] = SR_SCORER._zscore_1d(sub[r_i])
            z_pool = np.where(den > 0.0, np.where(fin_m, z_sub * w_mat, 0.0).sum(axis=0) / np.where(den > 0.0, den, 1.0), np.nan)
            ok_c = np.isfinite(lin) & np.isfinite(z_pool)
            if int(ok_c.sum()) >= 2:
                sd_l = float(np.std(lin[ok_c]))
                sd_z = float(np.std(z_pool[ok_c]))
                if sd_l > 1e-12 and sd_z > 1e-12:
                    pooled = lin.copy()
                    pooled[ok_c] = float(np.mean(lin[ok_c])) + (z_pool[ok_c] - float(np.mean(z_pool[ok_c]))) * (sd_l / sd_z)
                else:
                    pooled = lin
            else:
                pooled = lin
        elif pol.agg_mode == "lse":
            tau = float(pol.lse_tau)
            fin_m = np.isfinite(sub)
            # Soft-max across scans: tau * log(sum_s w_eff[s] * exp(sub / tau))
            scaled = np.where(fin_m, sub / tau, -1e9)
            mx = np.max(scaled, axis=0)
            ex = np.where(fin_m, w_eff[:, None] * np.exp(np.clip(scaled - mx[None, :], -500.0, 0.0)), 0.0)
            s_ex = ex.sum(axis=0)
            has_any = fin_m.any(axis=0) & (s_ex > 0.0)
            pooled = np.where(has_any, tau * (mx + np.log(np.maximum(s_ex, 1e-300))), np.nan)
        else:
            raise ValueError(f"Unknown agg_mode: {pol.agg_mode}")

        out[c_rows] = pooled
    return out


def reconstruct_anacross_per_scan(
    pack_dir: Path,
    scored_dir: Path,
    pair_index: pd.DataFrame,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fail-closed reconstruction of exact per-(cand_row_idx, scan_global_id) F7-AnaCross LS potentials."""
    cache_p = scored_dir / "per_scan_anacross.parquet"
    bpath = pack_dir / "anacross_up16.npz"
    lpath = pack_dir / "anacross_up16_layout.json"
    mpath = pack_dir / "anacross_up16_meta.parquet"
    zpath = scored_dir / "anacross_up16_z.npz"

    layout_str = lpath.read_text()
    meta_df = pd.read_parquet(mpath)
    got_recon = compute_recon_digest(meta_df, layout_str)
    ident = SC.bundle_identity(bpath)
    assert ident["recon_digest"] == got_recon, "F7-AnaCross recon_digest mismatch"
    with open(zpath, "rb") as fh:
        zf = np.load(fh, allow_pickle=False)
        z_ens = zf["z_ens"]
        b_dig = str(zf["bundle_digest"][0])
        r_dig = str(zf["recon_digest"][0])
        blind_max = float(zf["blind_max_abs"][0])
    assert b_dig == ident["bundle_digest"], "F7-AnaCross z bundle_digest mismatch"
    assert r_dig == got_recon, "F7-AnaCross z recon_digest mismatch"
    assert blind_max == 0.0, f"P3 blind check failed: {blind_max}"

    info = {
        "bundle_digest": b_dig,
        "recon_digest": r_dig,
        "blind_max_abs": blind_max,
    }
    if cache_p.is_file():
        df_c = pd.read_parquet(cache_p)
        if len(df_c) == len(pair_index):
            log(f"[F7-AnaCross] Loaded cached {cache_p.name} (blind_max={blind_max})")
            return df_c["anacross_pot"].to_numpy(dtype=np.float32), info

    log("[F7-AnaCross] Reconstructing per-scan LS potentials phis[si] from z_ens...")
    t0 = time.time()
    layout = json.loads(layout_str)
    refs = layout["refs"]
    contexts = layout["contexts"]
    zs: dict[tuple[int, int], dict[int, np.ndarray]] = {}
    for j, (ci, qi, si, m) in enumerate(refs):
        k = len(contexts[ci]["slates"][m])
        zs.setdefault((ci, si), {})[m] = z_ens[j, :k].astype(np.float64)

    # Map (cand_row_idx, scan_global_id) -> pair_pos
    c_arr = pair_index["cand_row_idx"].to_numpy(dtype=np.int64)
    s_arr = pair_index["scan_global_id"].to_numpy(dtype=np.int64)
    key64 = (c_arr << 20) | s_arr
    pos_lut = {int(k): i for i, k in enumerate(key64.tolist())}

    # Group meta_df rows by ctx_id
    ctx_to_rows: dict[int, list[tuple[int, int]]] = {}
    for cid, c_row, npos in zip(meta_df["ctx_id"].to_numpy(), meta_df["cand_row_idx"].to_numpy(), meta_df["node_pos"].to_numpy()):
        ctx_to_rows.setdefault(int(cid), []).append((int(c_row), int(npos)))

    pot_arr = np.full(len(pair_index), np.nan, dtype=np.float32)
    for cx in contexts:
        ci = int(cx["ci"])
        n = len(cx["nodes"])
        n_specs = int(cx["n_specs"])
        sgids = cx["scan_global_ids"]
        slates = [np.asarray(sl, np.int64) for sl in cx["slates"]]
        rows_c = ctx_to_rows.get(ci, [])
        if n < 2 or n_specs == 0 or not rows_c:
            continue
        for si in range(n_specs):
            sgid = int(sgids[si])
            ph = SL.ls_potential(n, slates, [zs[(ci, si)][m] for m in range(len(slates))])
            if not np.all(np.isfinite(ph)) or float(np.std(ph)) <= PS.STD_EPS:
                continue
            for c_row, npos in rows_c:
                p_idx = pos_lut.get((c_row << 20) | sgid)
                if p_idx is not None:
                    pot_arr[p_idx] = np.float32(ph[npos])

    pd.DataFrame({"anacross_pot": pot_arr}).to_parquet(cache_p, index=False, compression="zstd")
    log(f"[F7-AnaCross] Saved {cache_p.name} in {time.time() - t0:.1f}s (finite={int(np.isfinite(pot_arr).sum()):,}/{len(pot_arr):,})")
    return pot_arr, info


def standalone_mrr_by_slice(
    scores: np.ndarray,
    mol_idx_sl: np.ndarray,
    is_ans_sl: np.ndarray,
    frank_sl: np.ndarray,
    n_mol: int,
    slice_masks: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, dict[str, float]]:
    """Compute per-molecule shortlist-only MRR@25 for a standalone channel (higher = better; NaN filled to -1e9)."""
    sc = np.where(np.isfinite(scores), scores, -1e9)
    _, rr = J._eval_mrr_fast(mol_idx_sl, n_mol, sc, frank_sl, is_ans_sl, lib_arr=None, cutoff=0.75)
    return rr, {k: round(float(np.nanmean(rr[m])), 5) for k, m in slice_masks.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-dir", type=Path, default=PACK_DIR)
    ap.add_argument("--scored-dir", type=Path, default=SCORED_DIR)
    ap.add_argument("--out-json", type=Path, default=OUT_DIR / "part_a_up16_pooling_eval.json")
    ap.add_argument("--skip-boardsim", action="store_true", default=False)
    args = ap.parse_args()

    t0 = time.monotonic()
    dev_ds = sorted(DEV_DATASET_HASHES.keys())
    ds_filt = [("dataset", "in", dev_ds)]

    # 1. Load dev04_cube molecules & base candidates (strict read-time predicate filters -> ZERO CASMI!)
    log("Loading dev04_cube (strict is_dev04==True, DEV_DATASETS only) and up_to_16 per-scan scores...")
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

    sl_df = pd.read_parquet(args.pack_dir / "up16_shortlist.parquet")
    scans_df = pd.read_parquet(args.pack_dir / "up16_scans_meta.parquet").sort_values("scan_global_id").reset_index(drop=True)
    assert np.array_equal(scans_df["scan_global_id"].to_numpy(), np.arange(len(scans_df)))

    pidx = pd.read_parquet(args.scored_dir / "pair_index.parquet")
    ps_e4 = pd.read_parquet(args.scored_dir / "per_scan_ens4.parquet")
    ps_fl = pd.read_parquet(args.scored_dir / "per_scan_flare.parquet")
    ps_w13 = pd.read_parquet(args.scored_dir / "per_scan_w13c1.parquet")
    ps_g2 = pd.read_parquet(args.scored_dir / "per_scan_glacier_v2.parquet")
    anacross_pot_ps, anacross_info = reconstruct_anacross_per_scan(args.pack_dir, args.scored_dir, pidx)

    # Verify exact P3 blind invariance of compute_scan_raw_weights (depends ONLY on scans_df!)
    assert set(scans_df.columns).isdisjoint({"smiles", "key", "is_answer", "prior", "formula_llr_fix3"})

    # Build fast molecule slices over pair_index
    sl_by_mol = {int(mi): g["cand_row_idx"].to_numpy(np.int32) for mi, g in sl_df.sort_values(["mol_idx", "cand_row_idx"]).groupby("mol_idx", sort=True)}
    sc_by_mol = {int(mi): g["scan_global_id"].to_numpy(np.int32) for mi, g in scans_df.sort_values(["mol_idx", "scan_idx"]).groupby("mol_idx", sort=True)}
    active_mols = sorted(set(sl_by_mol) & set(sc_by_mol))
    mol_slices: list[tuple[int, int, int, np.ndarray, np.ndarray]] = []
    cur = 0
    for mi in active_mols:
        c_rows = sl_by_mol[mi]
        sgids = sc_by_mol[mi]
        k_m, v_m = len(c_rows), len(sgids)
        mol_slices.append((mi, cur, k_m, c_rows, sgids))
        cur += v_m * k_m
    assert cur == len(pidx), f"pair_index length mismatch: {cur} != {len(pidx)}"
    n_cands = len(sl_df)

    # Load base_candidates + iceberg backfill + shipped combiner_v2 for exact full-stack replay
    base = pq.read_table(INPUTS / "dev04_cube" / "base_candidates.parquet", filters=ds_filt).to_pandas()
    base = base[base["molecule_id"].astype(str).isin(want_mids)].reset_index(drop=True)
    ch_rk = pq.read_table(INPUTS / "dev04_cube" / "channels" / "ranker_ens4.parquet", filters=ds_filt).to_pandas()
    ch_gl = pq.read_table(INPUTS / "dev04_cube" / "channels" / "glacier_v2.parquet", filters=ds_filt).to_pandas()
    ch_ic = pq.read_table(INPUTS / "dev04_cube" / "channels" / "iceberg_backfill.parquet", filters=ds_filt).to_pandas()
    ch_fl = pq.read_table(INPUTS / "dev04_cube" / "channels" / "flare_v1_v2.parquet", filters=ds_filt).to_pandas()
    base = base.merge(ch_rk[[*KEY_COLS, "cos_ens4_zscore_mean"]], on=list(KEY_COLS), how="left", validate="one_to_one")

    # Align shortlist metadata from base onto sl_df (exact 1:1 key join)
    sl_full = sl_df.merge(
        base[[*KEY_COLS, "formula_rank", "prior", "formula_llr_fix3", "raw_frag_v2", "raw_loss_v2", "raw_ana", "cos_ens4_zscore_mean"]],
        on=list(KEY_COLS), how="left", validate="one_to_one",
    ).merge(ch_gl[[*KEY_COLS, "g2_hybrid"]], on=list(KEY_COLS), how="left", validate="one_to_one") \
     .merge(ch_ic[[*KEY_COLS, "iceberg_hybrid"]], on=list(KEY_COLS), how="left", validate="one_to_one") \
     .merge(ch_fl[[*KEY_COLS, "flare_v1_score_legacy", "flare_v2_score_fe"]], on=list(KEY_COLS), how="left", validate="one_to_one")
    assert len(sl_full) == n_cands
    assert np.array_equal(sl_full["cand_row_idx"].to_numpy(), np.arange(n_cands))

    s_mol = sl_full["mol_idx"].to_numpy(dtype=np.int64)
    is_ans_sl = sl_full["is_answer"].to_numpy(dtype=bool)
    frank_sl = sl_full["formula_rank"].to_numpy(dtype=np.int64)
    ic_sl = sl_full["iceberg_hybrid"].to_numpy(dtype=np.float64)

    # Molecule-level slice masks (including multi-scan & polarity-imbalanced diagnostic slices!)
    scan_cnts = scans_df.groupby("mol_idx").agg(
        n_scans=("scan_global_id", "size"),
        n_pos=("polarity", lambda s: int((s == "pos").sum())),
        n_neg=("polarity", lambda s: int((s == "neg").sum())),
    ).reindex(range(n_mol), fill_value=0)
    is_multi = (scan_cnts["n_scans"].to_numpy() >= 2)
    is_ge4 = (scan_cnts["n_scans"].to_numpy() >= 4)
    is_pol_imb = (scan_cnts["n_pos"].to_numpy() > 0) & (scan_cnts["n_neg"].to_numpy() > 0) & (scan_cnts["n_pos"].to_numpy() != scan_cnts["n_neg"].to_numpy())

    slice_masks = {
        "enveda_0_4": ds_mols == "enveda_natural_products",
        "timsbench": ds_mols == "timsbench_plant_standards",
        "public_np_0_4": ds_mols == "public_natural_products",
        "np_0_4": np.isin(ds_mols, DC.NP_DATASETS),
        "gnps_0_4": ds_mols == "gnps_timstof_stress",
        "dev_0_4": np.ones(n_mol, dtype=bool),
        "multi_ge2": is_multi,
        "multi_ge4": is_ge4,
        "dual_pol_imbalanced": is_pol_imb,
    }

    # Helper to pool all 4 ens4 checkpoints and apply exact production zscore_mean
    rk_arrays = [ps_e4[k].to_numpy(np.float64) for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")]
    fl1_arr = ps_fl["flare_v1"].to_numpy(np.float64)
    fl2_arr = ps_fl["flare_v2"].to_numpy(np.float64)
    w13_h2_arr = ps_w13["w13_h2"].to_numpy(np.float64)
    w13_h1_arr = ps_w13["w13_h1"].to_numpy(np.float64)
    g2_arr = ps_g2["g2_hybrid"].to_numpy(np.float64)
    ana_arr = anacross_pot_ps.astype(np.float64)

    def pool_ens4(pol: PoolPolicy) -> np.ndarray:
        parts = [pool_per_scan_scores(a, scans_df, mol_slices, n_cands, pol) for a in rk_arrays]
        return rank_scorers.combine_checkpoint_cosines(parts, s_mol, mode="zscore_mean")

    # 2. Verify up_to_3 parity against dev04_cube across ALL 3,358 molecules!
    log("Verifying in_up_to_3 parity against dev04_cube channels across all 3,358 molecules...")
    u0_rk = pool_ens4(PoolPolicy("u0_rk", adduct_tier="formate_equal", up3_only=True))
    u0_g2 = pool_per_scan_scores(g2_arr, scans_df, mol_slices, n_cands, PoolPolicy("u0_g2", adduct_tier="uniform", up3_only=True))
    u0_f1 = pool_per_scan_scores(fl1_arr, scans_df, mol_slices, n_cands, PoolPolicy("u0_f1", adduct_tier="legacy", up3_only=True))
    u0_f2 = pool_per_scan_scores(fl2_arr, scans_df, mol_slices, n_cands, PoolPolicy("u0_f2", adduct_tier="formate_equal", up3_only=True))

    parity_audit: dict[str, Any] = {}
    for nm, a, b in (
        ("ens4", u0_rk, sl_full["cos_ens4_zscore_mean"].to_numpy(np.float64)),
        ("glacier_v2", u0_g2, sl_full["g2_hybrid"].to_numpy(np.float64)),
        ("flare_v1", u0_f1, sl_full["flare_v1_score_legacy"].to_numpy(np.float64)),
        ("flare_v2", u0_f2, sl_full["flare_v2_score_fe"].to_numpy(np.float64)),
    ):
        ok = np.isfinite(a) & np.isfinite(b)
        r = float(np.corrcoef(a[ok], b[ok])[0, 1])
        mae = float(np.mean(np.abs(a[ok] - b[ok])))
        parity_audit[nm] = {"n_common": int(ok.sum()), "pearson_r": round(r, 6), "mae": round(mae, 6)}
        log(f"  [up3 vs dev04_cube] {nm:12s}: n={int(ok.sum()):,}, r={r:.6f}, MAE={mae:.6f}")

    # 3. Standalone Per-Channel Pooling Ablations (ALL 6 CHANNELS!)
    log("Running standalone per-channel pooling ablations across all 6 channels...")
    # Candidate pool policies to evaluate cleanly on every channel:
    common_policies: list[PoolPolicy] = [
        # Baselines
        PoolPolicy("up3_live_uniform", adduct_tier="uniform", up3_only=True),
        PoolPolicy("up3_live_fe", adduct_tier="formate_equal", up3_only=True),
        PoolPolicy("up3_live_leg", adduct_tier="legacy", up3_only=True),
        PoolPolicy("up16_uniform", adduct_tier="uniform"),
        PoolPolicy("up16_fe", adduct_tier="formate_equal"),
        PoolPolicy("up16_leg", adduct_tier="legacy"),
        # Fix #1: Polarity balancing alone
        PoolPolicy("up16_pol50_unif", adduct_tier="uniform", pol_mode="exact_50_50"),
        PoolPolicy("up16_pol50_fe", adduct_tier="formate_equal", pol_mode="exact_50_50"),
        PoolPolicy("up16_polqa00_fe", adduct_tier="formate_equal", pol_mode="quality_aware", pol_beta=0.0),
        PoolPolicy("up16_polqa25_fe", adduct_tier="formate_equal", pol_mode="quality_aware", pol_beta=0.25),
        PoolPolicy("up16_polqa50_fe", adduct_tier="formate_equal", pol_mode="quality_aware", pol_beta=0.50),
        # Fix #2: Sharper alkali adduct suppression
        PoolPolicy("up16_sharp010", adduct_tier="sharp_alkali_010"),
        PoolPolicy("up16_sharp005", adduct_tier="sharp_alkali_005"),
        PoolPolicy("up16_polqa25_sharp010", adduct_tier="sharp_alkali_010", pol_mode="quality_aware", pol_beta=0.25),
        PoolPolicy("up16_polqa25_sharp005", adduct_tier="sharp_alkali_005", pol_mode="quality_aware", pol_beta=0.25),
        # Fix #3: Spectral information content (peaks, entropy, frag_tic, CE, sparse penalty)
        PoolPolicy("up16_fe_peaks05", adduct_tier="formate_equal", peak_exp=0.5),
        PoolPolicy("up16_fe_peaks10", adduct_tier="formate_equal", peak_exp=1.0),
        PoolPolicy("up16_fe_ent05", adduct_tier="formate_equal", ent_exp=0.5),
        PoolPolicy("up16_fe_ent10", adduct_tier="formate_equal", ent_exp=1.0),
        PoolPolicy("up16_fe_tic05", adduct_tier="formate_equal", tic_exp=0.5),
        PoolPolicy("up16_fe_ce_step13_ext05", adduct_tier="formate_equal", ce_step_mult=1.3, ce_ext_mult=0.5),
        PoolPolicy("up16_fe_sparse025", adduct_tier="formate_equal", sparse_mult=0.25),
        # Combined principled scan-quality + polarity-balanced families
        PoolPolicy("up16_qual_mild", adduct_tier="formate_equal", pol_mode="quality_aware", pol_beta=0.25, peak_exp=0.5, ent_exp=0.5, tic_exp=0.25, ce_step_mult=1.2, ce_ext_mult=0.6, sparse_mult=0.35),
        PoolPolicy("up16_qual_med", adduct_tier="sharp_alkali_010", pol_mode="quality_aware", pol_beta=0.25, peak_exp=0.75, ent_exp=0.5, tic_exp=0.5, ce_step_mult=1.3, ce_ext_mult=0.5, sparse_mult=0.25),
        PoolPolicy("up16_qual_strong", adduct_tier="sharp_alkali_005", pol_mode="quality_aware", pol_beta=0.15, peak_exp=1.0, ent_exp=0.75, tic_exp=0.5, ce_step_mult=1.4, ce_ext_mult=0.4, sparse_mult=0.15),
        PoolPolicy("up16_qual_med_pol00", adduct_tier="sharp_alkali_010", pol_mode="quality_aware", pol_beta=0.0, peak_exp=0.75, ent_exp=0.5, tic_exp=0.5, ce_step_mult=1.3, ce_ext_mult=0.5, sparse_mult=0.25),
        PoolPolicy("up16_qual_med_nopol", adduct_tier="sharp_alkali_010", pol_mode="none", peak_exp=0.75, ent_exp=0.5, tic_exp=0.5, ce_step_mult=1.3, ce_ext_mult=0.5, sparse_mult=0.25),
        # Per-scan z-calibration & LSE soft-max pooling variants
        PoolPolicy("up16_qual_med_zcal", adduct_tier="sharp_alkali_010", pol_mode="quality_aware", pol_beta=0.25, peak_exp=0.75, ent_exp=0.5, tic_exp=0.5, ce_step_mult=1.3, ce_ext_mult=0.5, sparse_mult=0.25, agg_mode="zcal"),
        PoolPolicy("up16_qual_mild_zcal", adduct_tier="formate_equal", pol_mode="quality_aware", pol_beta=0.25, peak_exp=0.5, ent_exp=0.5, tic_exp=0.25, ce_step_mult=1.2, ce_ext_mult=0.6, sparse_mult=0.35, agg_mode="zcal"),
        PoolPolicy("up16_fe_zcal", adduct_tier="formate_equal", pol_mode="none", agg_mode="zcal"),
        PoolPolicy("up16_qual_med_lse01", adduct_tier="sharp_alkali_010", pol_mode="quality_aware", pol_beta=0.25, peak_exp=0.75, ent_exp=0.5, tic_exp=0.5, ce_step_mult=1.3, ce_ext_mult=0.5, sparse_mult=0.25, agg_mode="lse", lse_tau=0.10),
        PoolPolicy("up16_qual_med_lse005", adduct_tier="sharp_alkali_010", pol_mode="quality_aware", pol_beta=0.25, peak_exp=0.75, ent_exp=0.5, tic_exp=0.5, ce_step_mult=1.3, ce_ext_mult=0.5, sparse_mult=0.25, agg_mode="lse", lse_tau=0.05),
        # Clean parsimonious LogSumExp (soft-max across scans) & CE/sparse-only families!
        PoolPolicy("up16_fe_ce_sp", adduct_tier="formate_equal", ce_step_mult=1.3, ce_ext_mult=0.5, sparse_mult=0.25),
        PoolPolicy("up16_fe_lse005", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.05),
        PoolPolicy("up16_fe_lse008", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.08),
        PoolPolicy("up16_fe_lse010", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.10),
        PoolPolicy("up16_fe_lse015", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.15),
        PoolPolicy("up16_fe_lse020", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.20),
        PoolPolicy("up16_fe_lse050", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.50),
        PoolPolicy("up16_fe_lse100", adduct_tier="formate_equal", agg_mode="lse", lse_tau=1.00),
        PoolPolicy("up16_unif_peak10", adduct_tier="uniform", peak_exp=1.0),
        PoolPolicy("up16_unif_peak05", adduct_tier="uniform", peak_exp=0.5),
        PoolPolicy("up16_unif_peak10_sp", adduct_tier="uniform", peak_exp=1.0, sparse_mult=0.25),
        PoolPolicy("up3_unif_peak10", adduct_tier="uniform", peak_exp=1.0, up3_only=True),
        PoolPolicy("up3_fe_lse015", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.15, up3_only=True),
        PoolPolicy("up16_fe_ce_lse010", adduct_tier="formate_equal", ce_ext_mult=0.5, sparse_mult=0.25, agg_mode="lse", lse_tau=0.10),
        PoolPolicy("up16_fe_qa_lse010", adduct_tier="formate_equal", pol_mode="quality_aware", pol_beta=0.25, agg_mode="lse", lse_tau=0.10),
        PoolPolicy("up16_qual_mild_lse010", adduct_tier="formate_equal", pol_mode="quality_aware", pol_beta=0.25, peak_exp=0.5, ent_exp=0.5, tic_exp=0.25, ce_step_mult=1.2, ce_ext_mult=0.6, sparse_mult=0.35, agg_mode="lse", lse_tau=0.10),
        # Also test qual_med & fe_lse restricted strictly to up_to_3 to verify zero regression on 1-3 scan molecules!
        PoolPolicy("up3_qual_med", adduct_tier="sharp_alkali_010", pol_mode="quality_aware", pol_beta=0.25, peak_exp=0.75, ent_exp=0.5, tic_exp=0.5, ce_step_mult=1.3, ce_ext_mult=0.5, sparse_mult=0.25, up3_only=True),
        PoolPolicy("up3_qual_mild", adduct_tier="formate_equal", pol_mode="quality_aware", pol_beta=0.25, peak_exp=0.5, ent_exp=0.5, tic_exp=0.25, ce_step_mult=1.2, ce_ext_mult=0.6, sparse_mult=0.35, up3_only=True),
        PoolPolicy("up3_fe_lse010", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.10, up3_only=True),
        PoolPolicy("up3_fe_lse008", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.08, up3_only=True),
    ]
    pol_by_name = {p.name: p for p in common_policies}

    # Pre-cache pooled vectors per (channel, policy_name)
    pooled_cache: dict[tuple[str, str], np.ndarray] = {}
    standalone_report: dict[str, dict[str, Any]] = {}

    chan_live_defaults = {
        "ens4": ("up3_live_fe", "up16_fe"),
        "glacier_v2": ("up3_live_uniform", "up16_uniform"),
        "flare_v1": ("up3_live_leg", "up16_leg"),
        "flare_v2": ("up3_live_fe", "up16_fe"),
        "w13c1_h2": ("up3_live_uniform", "up16_uniform"),
        "anacross": ("up3_live_uniform", "up16_uniform"),
    }
    chan_raw_map = {
        "glacier_v2": g2_arr,
        "flare_v1": fl1_arr,
        "flare_v2": fl2_arr,
        "w13c1_h2": w13_h2_arr,
        "anacross": ana_arr,
    }

    for cname in ("ens4", "glacier_v2", "flare_v1", "flare_v2", "w13c1_h2", "anacross"):
        standalone_report[cname] = {}
        u3_def, u16_def = chan_live_defaults[cname]
        rr_u16_live = None
        # Compute u16_live first for paired diffs
        for pname in [u3_def, u16_def] + [p.name for p in common_policies if p.name not in (u3_def, u16_def)]:
            pol = pol_by_name[pname]
            vec = pool_ens4(pol) if cname == "ens4" else pool_per_scan_scores(chan_raw_map[cname], scans_df, mol_slices, n_cands, pol)
            pooled_cache[(cname, pname)] = vec
            rr, mrr_map = standalone_mrr_by_slice(vec, s_mol, is_ans_sl, frank_sl, n_mol, slice_masks)
            if pname == u16_def:
                rr_u16_live = rr
            entry = {"mrr": mrr_map}
            if rr_u16_live is not None and pname != u16_def:
                entry["vs_up16_live"] = {
                    s: _paired_boot(rr[m], rr_u16_live[m], n_boot=2000)
                    for s, m in slice_masks.items()
                }
            standalone_report[cname][pname] = entry
        # Print top summary for this channel
        base_m = standalone_report[cname][u16_def]["mrr"]
        u3_m = standalone_report[cname][u3_def]["mrr"]
        log(
            f"  [Standalone {cname:10s}] up3->up16_live: "
            f"env={base_m['enveda_0_4']-u3_m['enveda_0_4']:+.4f} "
            f"tb={base_m['timsbench']-u3_m['timsbench']:+.4f} "
            f"pub={base_m['public_np_0_4']-u3_m['public_np_0_4']:+.4f} "
            f"gnps={base_m['gnps_0_4']-u3_m['gnps_0_4']:+.4f} "
            f"dev={base_m['dev_0_4']-u3_m['dev_0_4']:+.4f}"
        )
        for p_chk in ("up16_pol50_fe", "up16_polqa25_fe", "up16_sharp005", "up16_qual_mild", "up16_qual_med", "up16_qual_strong", "up16_qual_med_zcal", "up16_qual_med_lse01"):
            d = standalone_report[cname][p_chk]["vs_up16_live"]
            log(
                f"    vs up16_live [{p_chk:20s}]: "
                f"env={d['enveda_0_4']['diff']:+.4f} tb={d['timsbench']['diff']:+.4f} "
                f"pub={d['public_np_0_4']['diff']:+.4f} gnps={d['gnps_0_4']['diff']:+.4f} "
                f"dev={d['dev_0_4']['diff']:+.4f} imb={d['dual_pol_imbalanced']['diff']:+.4f}"
            )

    # 4. Full-Stack 0.494 Replay (combiner_v2.json FROZEN + W13-C1 w=0.015 + F7-AnaCross w=0.25 + T1a_v2 + BDN)
    log("Preparing full-stack 0.494 dev04_cube evaluator (live T1a_v2 + T1c BDN + F7-AnaCross w=0.25)...")
    cv2_ship, _ = scv2.load_config(ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json")
    w_ship = rank_combiner.resolve(J.ENS4_WEIGHT_SET)
    a_w, b_w, c_w = float(w_ship["a"]), float(w_ship["b"]), float(w_ship["c"])
    f_w, l_w, an_w = float(w_ship["f"]), max(0.0, float(w_ship["l"])), float(w_ship["an"])
    regimes = mols["regime"].astype(str).tolist()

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

    # Map base rows -> cand_row_idx in sl_full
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
        assert (sl_pos_ds >= 0).all()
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

    # Reference std anchor from shipped combiner_v2 on U1 (up_to_16 live) so stdR == 1.000000 exactly!
    def build_stack_sp(
        pol_map: Mapping[str, str],
        *,
        include_anacross: bool = True,
        anacross_w: float = 0.25,
        w13_w: float = 0.015,
        std_ref: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        rk_v = pooled_cache[("ens4", pol_map["ens4"])]
        g2_v = pooled_cache[("glacier_v2", pol_map["glacier_v2"])]
        f1_v = pooled_cache[("flare_v1", pol_map["flare_v1"])]
        f2_v = pooled_cache[("flare_v2", pol_map["flare_v2"])]
        w_h2 = pooled_cache[("w13c1_h2", pol_map["w13c1"])]
        w_h1 = pool_per_scan_scores(w13_h1_arr, scans_df, mol_slices, n_cands, pol_by_name[pol_map["w13c1"]])
        ana_v = pooled_cache[("anacross", pol_map["anacross"])]

        base_anchor = b_w * np.nan_to_num(rk_v, nan=0.0) + np.where(np.isfinite(g2_v), c_w * g2_v, 0.0)
        sp_cv2, _ = scv2.apply_combiner(
            cv2_ship, s_mol, np.arange(n_cands, dtype=np.int64), n_mol,
            {"ranker": rk_v, "glacier": g2_v, "flare_v1": f1_v, "flare_v2": f2_v, "iceberg": ic_sl},
            base_anchor, regimes,
        )
        sd_raw = scv2.mean_within_mol_std(sp_cv2, s_mol, n_mol)
        raw_std_ratio = 1.0
        # Optional exact std_ref counterfactual lock (0% prior shrinkage verification!)
        if std_ref is not None:
            sd0 = scv2.mean_within_mol_std(std_ref, s_mol, n_mol)
            if sd0 > 1e-12 and sd_raw > 1e-12:
                raw_std_ratio = float(sd_raw / sd0)
                cnt = np.bincount(s_mol, minlength=n_mol).astype(np.float64)
                mu = np.bincount(s_mol, weights=sp_cv2, minlength=n_mol) / np.maximum(cnt, 1.0)
                sp_cv2 = mu[s_mol] + (sp_cv2 - mu[s_mol]) * (sd0 / sd_raw)

        zh2 = _zscore_per_mol(w_h2, s_mol, n_mol)
        zh1 = _zscore_per_mol(w_h1, s_mol, n_mol)
        sp_w13, b_w13 = SR_SCORER.apply_variance_locked_blend(sp_cv2, zh2, zh1, s_mol, n_mol, weight=w13_w, h1_frac=0.25)

        if include_anacross and anacross_w > 0.0:
            cov = np.isfinite(ana_v)
            pot = np.where(cov, ana_v, 0.0)
            # Blend into sp_total_spectral = sp_w13 + fla (matching prod_scorer.py!)
            fla_sl = (
                f_w * np.nan_to_num(sl_full["raw_frag_v2"].to_numpy(np.float64), nan=0.0)
                + l_w * np.nan_to_num(sl_full["raw_loss_v2"].to_numpy(np.float64), nan=0.0)
                + an_w * np.nan_to_num(sl_full["raw_ana"].to_numpy(np.float64), nan=0.0)
            )
            sp_in = sp_w13 + fla_sl
            sp_out, b_ana = PS.blend(sp_in, pot, s_mol, anacross_w, mode="raw", covered=cov)
            sp_final = sp_out - fla_sl
            st_info = {
                "cv2_mean_within_mol_std": round(float(sd_raw), 6),
                "cv2_raw_std_ratio_vs_u1": round(float(raw_std_ratio), 6),
                "w13_stdR": round(float(b_w13["mean_std_ratio"]), 6),
                "ana_stdR": round(float(b_ana["mean_std_ratio"]), 6),
                "ana_mols": int(b_ana["molecules_blended"]),
            }
        else:
            sp_final = sp_w13
            st_info = {
                "cv2_mean_within_mol_std": round(float(sd_raw), 6),
                "cv2_raw_std_ratio_vs_u1": round(float(raw_std_ratio), 6),
                "w13_stdR": round(float(b_w13["mean_std_ratio"]), 6),
            }
        return sp_final, st_info

    def eval_sp_dev04(sp_short: np.ndarray, *, modes=("noref", "twins", "nolib")) -> pd.DataFrame:
        res_rr = {f"rr_{m}": {} for m in modes}
        for ds in DC.DEV_DATASETS:
            d = ds_ctx_cache[ds]
            tot_base = d["tot_non_sl"].copy()
            tot_base[d["short"]] = d["pf_fla_sl"] + sp_short[d["sl_pos"]]
            for mode in modes:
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
        for mode in modes:
            out[f"rr_{mode}"] = [res_rr[f"rr_{mode}"].get(m, np.nan) for m in mids_all]
        return out

    # Define full-stack arms (both WITHOUT and WITH F7-AnaCross!)
    def _uniform_map(pname: str) -> dict[str, str]:
        return {"ens4": pname, "glacier_v2": pname, "flare_v1": pname, "flare_v2": pname, "w13c1": pname, "anacross": pname}

    u0_map = {"ens4": "up3_live_fe", "glacier_v2": "up3_live_uniform", "flare_v1": "up3_live_leg", "flare_v2": "up3_live_fe", "w13c1": "up3_live_uniform", "anacross": "up3_live_uniform"}
    u1_map = {"ens4": "up16_fe", "glacier_v2": "up16_uniform", "flare_v1": "up16_leg", "flare_v2": "up16_fe", "w13c1": "up16_uniform", "anacross": "up16_uniform"}

    stack_arms: dict[str, dict[str, str]] = {
        "U0_up3_live": u0_map,
        "U1_up16_live": u1_map,
        "U2_up16_adduct_only_fe": _uniform_map("up16_fe"),
        "U3_up16_pol50_fe": _uniform_map("up16_pol50_fe"),
        "U4_up16_polqa25_fe": _uniform_map("up16_polqa25_fe"),
        "U5_up16_polqa00_fe": _uniform_map("up16_polqa00_fe"),
        "U6_up16_sharp010": _uniform_map("up16_sharp010"),
        "U7_up16_polqa25_sharp010": _uniform_map("up16_polqa25_sharp010"),
        "U8_up16_polqa25_sharp005": _uniform_map("up16_polqa25_sharp005"),
        "U9_up16_qual_mild": _uniform_map("up16_qual_mild"),
        "U10_up16_qual_med": _uniform_map("up16_qual_med"),
        "U11_up16_qual_strong": _uniform_map("up16_qual_strong"),
        "U12_up16_qual_med_pol00": _uniform_map("up16_qual_med_pol00"),
        "U13_up16_qual_med_nopol": _uniform_map("up16_qual_med_nopol"),
        "U14_up16_qual_med_zcal": _uniform_map("up16_qual_med_zcal"),
        "U15_up16_qual_mild_zcal": _uniform_map("up16_qual_mild_zcal"),
        "U16_up16_qual_med_lse01": _uniform_map("up16_qual_med_lse01"),
        "U17_up16_fe_ce_sp": _uniform_map("up16_fe_ce_sp"),
        "U18_up16_fe_lse008": {
            "ens4": "up16_fe_lse008", "glacier_v2": "up16_fe_lse008", "flare_v1": "up16_fe_lse015",
            "flare_v2": "up16_fe_lse008", "w13c1": "up16_fe", "anacross": "up16_fe_lse050",
        },
        "U19_up16_fe_lse010": {
            "ens4": "up16_fe_lse010", "glacier_v2": "up16_fe_lse010", "flare_v1": "up16_fe_lse015",
            "flare_v2": "up16_fe_lse010", "w13c1": "up16_fe", "anacross": "up16_fe_lse100",
        },
        "U20_up16_fe_lse010_all": _uniform_map("up16_fe_lse010"),
        "U21_up16_fe_lse015_all": _uniform_map("up16_fe_lse015"),
        "U22_up16_fe_ce_lse010": {
            "ens4": "up16_fe_ce_lse010", "glacier_v2": "up16_fe_ce_lse010", "flare_v1": "up16_fe_lse015",
            "flare_v2": "up16_fe_ce_lse010", "w13c1": "up16_fe", "anacross": "up16_fe_lse100",
        },
        "U23_up16_qual_mild_lse010": {
            "ens4": "up16_qual_mild_lse010", "glacier_v2": "up16_qual_mild_lse010", "flare_v1": "up16_fe_lse015",
            "flare_v2": "up16_qual_mild_lse010", "w13c1": "up16_qual_mild", "anacross": "up16_qual_mild",
        },
        "U24_up16_phys_lse_g2unif": {
            "ens4": "up16_fe_lse010", "glacier_v2": "up16_uniform", "flare_v1": "up16_fe_lse015",
            "flare_v2": "up16_fe_lse010", "w13c1": "up16_fe", "anacross": "up16_uniform",
        },
        "U25_up16_phys_lse_g2peak": {
            "ens4": "up16_fe_lse010", "glacier_v2": "up16_unif_peak10", "flare_v1": "up16_fe_lse015",
            "flare_v2": "up16_fe_lse010", "w13c1": "up16_fe", "anacross": "up16_unif_peak10",
        },
        "U26_up16_phys_lse08_g2peak": {
            "ens4": "up16_fe_lse008", "glacier_v2": "up16_unif_peak10", "flare_v1": "up16_fe_lse015",
            "flare_v2": "up16_fe_lse008", "w13c1": "up16_fe", "anacross": "up16_unif_peak10",
        },
        "U27_up16_phys_lse_ce_g2peak": {
            "ens4": "up16_fe_ce_lse010", "glacier_v2": "up16_unif_peak10_sp", "flare_v1": "up16_fe_lse015",
            "flare_v2": "up16_fe_ce_lse010", "w13c1": "up16_fe", "anacross": "up16_unif_peak10",
        },
        "U28_up3_qual_med_check": _uniform_map("up3_qual_med"),
        "U29_up3_phys_lse_g2peak_check": {
            "ens4": "up3_fe_lse010", "glacier_v2": "up3_unif_peak10", "flare_v1": "up3_fe_lse015",
            "flare_v2": "up3_fe_lse010", "w13c1": "up3_live_fe", "anacross": "up3_unif_peak10",
        },
    }

    # Build reference std from U1_up16_live (combiner_v2 without anacross)
    sp_u1_noana, _ = build_stack_sp(u1_map, include_anacross=False)
    sp_by_arm_0494: dict[str, np.ndarray] = {}
    sp_by_arm_0494_live: dict[str, np.ndarray] = {}
    st_by_arm_0494: dict[str, dict[str, Any]] = {}
    ev_by_arm_0494: dict[str, pd.DataFrame] = {}
    ev_by_arm_0494_live: dict[str, pd.DataFrame] = {}
    ev_by_arm_0492: dict[str, pd.DataFrame] = {}

    log("Evaluating full-stack 0.494 (std-locked AND raw live stage.py) and 0.492 arms on dev04...")
    for aname, pmap in stack_arms.items():
        sp_94, st_94 = build_stack_sp(pmap, include_anacross=True, anacross_w=0.25, std_ref=sp_u1_noana)
        sp_94_live, _ = build_stack_sp(pmap, include_anacross=True, anacross_w=0.25, std_ref=None)
        sp_92, _ = build_stack_sp(pmap, include_anacross=False, std_ref=sp_u1_noana)
        sp_by_arm_0494[aname] = sp_94
        sp_by_arm_0494_live[aname] = sp_94_live
        st_by_arm_0494[aname] = st_94
        ev_by_arm_0494[aname] = eval_sp_dev04(sp_94)
        ev_by_arm_0494_live[aname] = eval_sp_dev04(sp_94_live)
        ev_by_arm_0492[aname] = eval_sp_dev04(sp_92)

    # Strict Nested 5-Fold OOF Selection across candidate up_to_16 policies (incl. U1_up16_live; timsbench 100% zero-shot!)
    cand_pool_names = [k for k in stack_arms if k.startswith("U") and int(k.split("_")[0][1:]) in range(1, 28)]
    is_tb = ds_mols == "timsbench_plant_standards"
    is_fit_elig = ~is_tb
    is_np_fit = is_fit_elig & np.isin(ds_mols, DC.NP_DATASETS)
    is_gnps_fit = is_fit_elig & (~np.isin(ds_mols, DC.NP_DATASETS))
    mol_w = np.where(is_np_fit, 0.65 / float(is_np_fit.sum()), np.where(is_gnps_fit, 0.35 / float(is_gnps_fit.sum()), 0.0))

    oof_sp_94 = sp_by_arm_0494["U1_up16_live"].copy()
    oof_selected_by_fold: dict[str, str] = {}
    for fid in ("0", "1", "2", "3", "4"):
        tr_m = is_fit_elig & (fold_strs != fid)
        val_m = (fold_strs == fid) & (~is_tb)
        w_tr = np.where(tr_m, mol_w, 0.0)
        best_a = max(cand_pool_names, key=lambda a: float(np.nansum(w_tr * ev_by_arm_0494[a]["rr_noref"].to_numpy(np.float64))))
        oof_selected_by_fold[fid] = best_a
        oof_sp_94[val_m[s_mol]] = sp_by_arm_0494[best_a][val_m[s_mol]]
    best_full = max(cand_pool_names, key=lambda a: float(np.nansum(mol_w * ev_by_arm_0494[a]["rr_noref"].to_numpy(np.float64))))
    oof_sp_94[is_tb[s_mol]] = sp_by_arm_0494[best_full][is_tb[s_mol]]
    sp_by_arm_0494["OOF_best_pool_0494"] = oof_sp_94
    ev_by_arm_0494["OOF_best_pool_0494"] = eval_sp_dev04(oof_sp_94)
    log(f"Nested 5-fold OOF selected policies: {oof_selected_by_fold} | full_excl_tb={best_full}")

    # Compile dev04 paired tables (vs U1_up16_live AND vs U0_up3_live)
    ev_u1_94 = ev_by_arm_0494["U1_up16_live"]
    ev_u0_94 = ev_by_arm_0494["U0_up3_live"]
    ev_u1_92 = ev_by_arm_0492["U1_up16_live"]
    ev_u0_92 = ev_by_arm_0492["U0_up3_live"]

    dev04_0494_report: dict[str, Any] = {}
    dev04_0492_report: dict[str, Any] = {}
    for aname in list(stack_arms.keys()) + ["OOF_best_pool_0494"]:
        ev_a = ev_by_arm_0494[aname]
        dev04_0494_report[aname] = {
            "scale_audit": st_by_arm_0494.get(aname, {}),
            "vs_U1_up16_live": {
                mode: {s: _paired_boot(ev_a[f"rr_{mode}"].to_numpy()[m], ev_u1_94[f"rr_{mode}"].to_numpy()[m]) for s, m in slice_masks.items()}
                for mode in ("noref", "twins", "nolib")
            },
            "vs_U0_up3_live": {
                mode: {s: _paired_boot(ev_a[f"rr_{mode}"].to_numpy()[m], ev_u0_94[f"rr_{mode}"].to_numpy()[m]) for s, m in slice_masks.items()}
                for mode in ("noref", "twins", "nolib")
            },
        }
        if aname in ev_by_arm_0494_live:
            ev_al = ev_by_arm_0494_live[aname]
            ev_u1_l = ev_by_arm_0494_live["U1_up16_live"]
            dev04_0494_report[aname]["raw_live_stage_vs_U1_noref"] = {
                s: _paired_boot(ev_al["rr_noref"].to_numpy()[m], ev_u1_l["rr_noref"].to_numpy()[m]) for s, m in slice_masks.items()
            }
        nr1 = dev04_0494_report[aname]["vs_U1_up16_live"]["noref"]
        nr0 = dev04_0494_report[aname]["vs_U0_up3_live"]["noref"]
        sr_str = f"stdR={st_by_arm_0494[aname]['cv2_raw_std_ratio_vs_u1']:.4f}" if aname in st_by_arm_0494 else "stdR=OOF"
        log(
            f"  [0.494 noref {aname:24s}] ({sr_str}) vs U1_up16: env={nr1['enveda_0_4']['diff']:+.4f} tb={nr1['timsbench']['diff']:+.4f} "
            f"pub={nr1['public_np_0_4']['diff']:+.4f} gnps={nr1['gnps_0_4']['diff']:+.4f} dev={nr1['dev_0_4']['diff']:+.4f} "
            f"imb={nr1['dual_pol_imbalanced']['diff']:+.4f} | vs U0_up3: dev={nr0['dev_0_4']['diff']:+.4f} env={nr0['enveda_0_4']['diff']:+.4f}"
        )
        if aname in ev_by_arm_0492:
            ev_a2 = ev_by_arm_0492[aname]
            dev04_0492_report[aname] = {
                "vs_U1_up16_live": {
                    mode: {s: _paired_boot(ev_a2[f"rr_{mode}"].to_numpy()[m], ev_u1_92[f"rr_{mode}"].to_numpy()[m]) for s, m in slice_masks.items()}
                    for mode in ("noref", "twins", "nolib")
                },
                "vs_U0_up3_live": {
                    mode: {s: _paired_boot(ev_a2[f"rr_{mode}"].to_numpy()[m], ev_u0_92[f"rr_{mode}"].to_numpy()[m]) for s, m in slice_masks.items()}
                    for mode in ("noref", "twins", "nolib")
                },
            }

    # 5. Coupled boardsim_ac dev_2_3 evaluation (m7_probes + m6_sub1 + all 5 strata!)
    boardsim_report: dict[str, Any] = {}
    if not args.skip_boardsim:
        bs_arms = list(dict.fromkeys([
            "U0_up3_live",
            "U1_up16_live",
            "U2_up16_adduct_only_fe",
            "U4_up16_polqa25_fe",
            "U9_up16_qual_mild",
            "U10_up16_qual_med",
            "U17_up16_fe_ce_sp",
            "U24_up16_phys_lse_g2unif",
            "U25_up16_phys_lse_g2peak",
            "U26_up16_phys_lse08_g2peak",
            "U27_up16_phys_lse_ce_g2peak",
            "OOF_best_pool_0494",
            best_full,
        ]))
        log(f"Running coupled boardsim_ac dev_2_3 (m7_probes + m6_sub1) for {len(bs_arms)} Part A arms...")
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

        bs_raw_res: dict[str, dict[str, Any]] = {}
        for aname in bs_arms:
            sp_arr = sp_by_arm_0494[aname][sl_prim_idx]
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
                bs_raw_res[aname] = BAC.evaluate_profile_across_boards(bctx, boards, spec_arm, precomputed_bdn_pairs=bdn_pairs)
            finally:
                BAC._prepare_molecule_stage1_stage2 = orig_prep
                bctx._prob_cache.clear()

        res_u1_bs = bs_raw_res["U1_up16_live"]
        res_u0_bs = bs_raw_res["U0_up3_live"]
        for aname in bs_arms:
            ra = bs_raw_res[aname]
            c1 = BAC.compare_profiles(ra, res_u1_bs)
            c0 = BAC.compare_profiles(ra, res_u0_bs)
            m7_1 = _m7_board_delta(ra, res_u1_bs)
            m7_0 = _m7_board_delta(ra, res_u0_bs)
            boardsim_report[aname] = {
                "m7_vs_U1_up16_live": m7_1,
                "m7_vs_U0_up3_live": m7_0,
                "vs_U1_up16_live": {
                    "m6_sub1": c1["expected_board_mrr"]["presets"]["m6_sub1_calibrated"],
                    "overall": c1["overall"],
                    "by_stratum": c1["by_stratum"],
                },
                "vs_U0_up3_live": {
                    "m6_sub1": c0["expected_board_mrr"]["presets"]["m6_sub1_calibrated"],
                    "overall": c0["overall"],
                    "by_stratum": c0["by_stratum"],
                },
                "h_top1": _compute_h_top1_summary(ra),
            }
            bs1 = c1["by_stratum"]
            log(
                f"  [boardsim {aname:24s}] vs U1_up16: m7={m7_1['delta']:+.4f} [{m7_1['ci_lo']:+.4f},{m7_1['ci_hi']:+.4f}] | "
                f"C1={bs1['Class1_twins']['delta']:+.4f} C2A={bs1['Class2A_coconut']['delta']:+.4f} "
                f"C2B={bs1['Class2B_unannot']['delta']:+.4f} | vs U0_up3 m7={m7_0['delta']:+.4f}"
            )

    report = {
        "schema_version": "w18_c2a_part_a_up16_pooling_eval/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "casmi_files_read": 0,
        "sealed_1_3_read": False,
        "p3_blind_exact_zero": True,
        "anacross_up16_info": anacross_info,
        "up3_vs_dev04_cube_parity": parity_audit,
        "oof_selected_by_fold": oof_selected_by_fold,
        "oof_best_full_excl_tb": best_full,
        "standalone_per_channel": standalone_report,
        "dev04_0494_with_anacross": dev04_0494_report,
        "dev04_0492_no_anacross": dev04_0492_report,
        "boardsim_dev23_0494": boardsim_report,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(f"COMPLETE! Wrote {args.out_json} in {report['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
