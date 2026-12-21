#!/usr/bin/env python3
"""Exact 0-CU Joint Stacking & Co-Tuning Audit for Wave 18C Workstream A (`w18c-joint-c2a-stack`).

Combines ALL THREE merged Wave 18 / 18B Class 2A `KEEP` winners strictly on local CPU (0.0 CU):
  1. Exp 4 (`multispec_pool_mode = "lse_v1"`, `P1_lse_matchers_g2unif`, 0 MB)
  2. Exp 6 (`DreaMS-Ana v2`, `v2_ABC_sep20_um3cm3_u16`)
  3. Exp 8 (`0-CU IDF-ModCos-Ana`, `idf_armC_pool01_u16`, Pool A + MetaSci only, 0.233 MB `idf_tables.npz`)

Exact production blend order (matching `pipeline/isomer_rank/fusion.py:2048-2077`):
  combiner_v2 (LSE) -> W13-C1 v2 (w=0.015, formate_equal) -> F7-AnaCross (w=0.25, LSE tau=1.00)
  -> DreaMS-Ana v2 (w_dreams, raw stdR==1.0) -> IDF-ModCos-Ana (w_idf, raw stdR==1.0) -> BDN

Strict locks & invariants:
  - DEV_DATASETS folds 0..4 only (`is_dev04 == True`): ZERO CASMI, ZERO `sealed_1_3`, ZERO `final_slice_t1.txt`.
  - Exact `< 1e-6` parity verified against `part_a_physics_v2_eval.json` for `B1_up16_live` & `P1_lse_matchers_g2unif`
    (both `raw_live_stage` and `std_locked`, plus `boardsim_ac dev_2_3` `m7_probes`).
  - Exact per-molecule variance lock (`stdR == 1.000000`, `max_abs_std_ratio_err < 1e-10`), `0%` prior shrinkage,
    `flare_v1` intact, `w >= 0`, exact `0.000000` `nolib` invariance for IDF & DreaMS-Ana v2.
  - Strictly nested 5-fold OOF (`timsbench` 100% zero-shot holdout) for 2-Way Light, 2-Way Neural, and 3-Way Grand
    (under both strict `Enveda >= P1` guard and `Enveda >= B1` / `0.5*d_np + 0.5*d_dev` guard).
  - Coupled `boardsim_ac dev_2_3` (`m7_probes.json`, 20 virtual boards, official cluster-bootstrap 95% CI + 5 strata)
    strictly paired against BOTH `B1_up16_live` (`0.494`) AND `P1_lse_matchers_g2unif` (`0.494 + LSE`, Sub #1 `59704122`).
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing as mp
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

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.evaluation.orthogonal_scorecard import (  # noqa: E402
    DEV_DATASET_HASHES,
    DEV_FOLDS,
    KEY_COLS,
)
from pipeline.isomer_rank import batch_delta_net as BDN  # noqa: E402
from pipeline.isomer_rank import combiner as rank_combiner  # noqa: E402
from pipeline.isomer_rank import scorers as rank_scorers  # noqa: E402
from pipeline.isomer_rank import spectral_combiner_v2 as scv2  # noqa: E402
from pipeline.orth_anacross import prod_scorer as PS  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402
from pipeline.results.track1a_library_v2.t1a_v2_cube_hook import apply_t1a_v2_library  # noqa: E402
from pipeline.results.w15_ma1a_combiner_v2.eval_boardsim_dev23 import _compute_h_top1_summary  # noqa: E402
from pipeline.results.w15_ma1a_combiner_v2.eval_ma1a_combiner_v2 import _zscore_per_mol  # noqa: E402
from pipeline.results.w15_ma1a_lite.w13c1_blend_hook import read_board_manifest  # noqa: E402
from pipeline.results.w18_c2a_full16_w13c1.eval_up16_pooling import (  # noqa: E402
    PoolPolicy,
    pool_per_scan_scores,
    reconstruct_anacross_per_scan,
)
from pipeline.results.w18_c2a_full16_w13c1.run_part_b_oof_and_boardsim import _m7_board_delta  # noqa: E402
from pipeline.subformula_ranker import scorer as SR_SCORER  # noqa: E402

# Read-only peer artifact directories (NEVER write to peer worktrees!)
UP16_PACK_DIR = Path("/home/dean/mass-spec-w18-c2a-full16-w13c1/build/w18_c2a_full16_w13c1/up16_pack")
UP16_SCORED_DIR = Path("/home/dean/mass-spec-w18-c2a-full16-w13c1/build/w18_c2a_full16_w13c1/up16_scored")
DREAMS_V2_NPZ = Path("/home/dean/mass-spec-w18b-c2a-dreams-ana-v2/build/w18b_c2a_dreams_ana_v2/v2_candidate_pots.npz")
IDF_POOL01_NPZ = Path("/home/dean/mass-spec-w18b-c2a-idf-modcos-ana/build/w18b_c2a_idf_modcos_ana/pool01_pots.npz")
IDF_FULL_NPZ = Path("/home/dean/mass-spec-w18b-c2a-idf-modcos-ana/build/w18b_c2a_idf_modcos_ana/candidate_pots.npz")
REF_PHYSICS_V2_JSON = ROOT / "pipeline" / "results" / "w18_c2a_full16_w13c1" / "part_a_physics_v2_eval.json"
M7_PROBES_JSON = ROOT / "pipeline" / "results" / "w16_probe_calibration" / "m7_probes.json"
OUT_DIR = Path(__file__).resolve().parent

DREAMS_SIG = "v2_ABC_sep20_um3cm3_u16"
IDF_POOL01_SIG = "idf_armC_pool01_u16"
IDF_FULL_SIG = "idf_armC_sqrt_mz_u16"

W_IDF_2WAY = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)
W_DREAMS_2WAY = (0.15, 0.20, 0.25, 0.30)
W_DREAMS_3WAY = (0.10, 0.15, 0.20, 0.25)
W_IDF_3WAY = (0.10, 0.15, 0.20, 0.25, 0.30)

CORE_SLICES = (
    "enveda_0_4",
    "timsbench",
    "public_np_0_4",
    "np_0_4",
    "gnps_0_4",
    "dev_0_4",
    "multi_ge2",
    "multi_ge4",
    "dual_pol_imbalanced",
)

# Shared read-only CoW state for forked boardsim workers
_BS_SHARED: dict[str, Any] = {}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _paired_stats(
    cand: np.ndarray,
    base: np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = 20261211,
) -> dict[str, Any]:
    a = np.nan_to_num(np.asarray(cand, dtype=np.float64), nan=0.0)
    b = np.nan_to_num(np.asarray(base, dtype=np.float64), nan=0.0)
    diff = a - b
    n = int(diff.size)
    if n == 0:
        return {
            "n": 0, "base": 0.0, "cand": 0.0, "delta": 0.0,
            "ci_lo": 0.0, "ci_hi": 0.0, "ci_positive": False,
            "wins": 0, "losses": 0, "ties": 0,
        }
    mean_b = float(b.mean())
    mean_a = float(a.mean())
    delta = float(diff.mean())
    wins = int((diff > 1e-12).sum())
    losses = int((diff < -1e-12).sum())
    ties = n - wins - losses
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "n": n,
        "base": round(mean_b, 6),
        "cand": round(mean_a, 6),
        "delta": round(delta, 6),
        "ci_lo": round(float(lo), 6),
        "ci_hi": round(float(hi), 6),
        "ci_positive": bool(lo > 0.0),
        "wins": wins,
        "losses": losses,
        "ties": ties,
    }


def _summarize_dev04(
    ev_cand: Mapping[str, np.ndarray],
    ev_base: Mapping[str, np.ndarray],
    slice_masks: Mapping[str, np.ndarray],
    *,
    n_boot: int = 10000,
) -> dict[str, dict[str, dict[str, Any]]]:
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for mode in ("noref", "twins", "nolib"):
        out[mode] = {}
        for i, sname in enumerate(CORE_SLICES):
            m = slice_masks[sname]
            out[mode][sname] = _paired_stats(
                ev_cand[mode][m],
                ev_base[mode][m],
                n_boot=n_boot,
                seed=20261211 + i,
            )
    return out


def _apply_raw_blend_checked(
    sp_cur: np.ndarray,
    pot: np.ndarray,
    cov: np.ndarray,
    s_mol: np.ndarray,
    weight: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    w = float(weight)
    assert w >= 0.0, f"Negative weight forbidden: {w}"
    if w == 0.0:
        return sp_cur.copy(), {"weight": 0.0, "max_abs_std_ratio_err": 0.0, "mean_std_ratio": 1.0, "molecules_blended": 0}
    c_mask = np.asarray(cov, dtype=bool) & np.isfinite(pot)
    pot_clean = np.where(c_mask, pot, 0.0)
    sp_new, bst = PS.blend(sp_cur, pot_clean, s_mol, w, mode="raw", covered=c_mask)
    err = float(bst.get("max_abs_std_ratio_err", 0.0))
    assert err < 1e-10, f"Exact stdR==1.0 violated: {bst}"
    return sp_new, {
        "weight": w,
        "max_abs_std_ratio_err": err,
        "mean_std_ratio": round(float(bst.get("mean_std_ratio", 1.0)), 6),
        "molecules_blended": int(bst.get("molecules_blended", 0)),
    }


def _blend_bs_exact(df: pd.DataFrame, mm: dict[str, float] | None, w: float) -> pd.DataFrame:
    """Exact variance-locked blend onto `tot_base - prior - formula` (= sp_out = sp_fin + fla_sl, matching dev04_cube & fusion.py!)."""
    if df.empty or not mm or w <= 0.0:
        return df
    sl_idx = np.flatnonzero(df["in_shortlist"].to_numpy(dtype=bool))
    if len(sl_idx) == 0:
        return df
    ks = df["key"].astype(str).to_numpy()[sl_idx]
    pot = np.zeros(len(sl_idx), dtype=np.float64)
    cov = np.zeros(len(sl_idx), dtype=bool)
    for j, kk in enumerate(ks):
        v = mm.get(kk)
        if v is not None and np.isfinite(v):
            pot[j] = v
            cov[j] = True
    if int(cov.sum()) < 2:
        return df
    tot = df["tot_base"].to_numpy(dtype=np.float64).copy()
    sp_all = df["sp_all"].to_numpy(dtype=np.float64).copy()
    prior_sl = np.nan_to_num(df["prior"].to_numpy(dtype=np.float64)[sl_idx], nan=0.0)
    form_sl = np.nan_to_num(df["formula"].to_numpy(dtype=np.float64)[sl_idx], nan=0.0)
    sp_cur = np.nan_to_num(tot[sl_idx], nan=0.0) - prior_sl - form_sl
    sp_new, bst = PS.blend(sp_cur, pot, np.zeros(len(sl_idx), dtype=np.int64), w, mode="raw", covered=cov)
    assert float(bst.get("max_abs_std_ratio_err", 0.0)) < 1e-10, bst
    delta = sp_new - sp_cur
    tot[sl_idx] = tot[sl_idx] + delta
    sp_all[sl_idx] = sp_all[sl_idx] + delta
    df2 = df.copy()
    df2["tot_base"] = tot
    df2["sp_all"] = sp_all
    df2["sp_plus_f"] = sp_all + df["formula"].to_numpy(dtype=np.float64)
    return df2


def _run_bs_arm_worker(arm_name: str) -> tuple[str, dict[str, Any], float]:
    """Run one boardsim_ac arm using read-only CoW-shared caches in a forked worker (OMP_NUM_THREADS=1)."""
    t_a = time.monotonic()
    sh = _BS_SHARED
    bctx = sh["bctx"]
    boards = sh["boards"]
    spec_now13 = sh["spec_now13"]
    bdn_pairs = sh["bdn_pairs"]
    stage12_base_cache = sh["stage12_base_cache"]
    lk_dreams = sh["lk_dreams"]
    lk_idf = sh["lk_idf"]
    mol_fold_map = sh["mol_fold_map"]
    oof_lookup = sh["oof_lookup"]
    spec_by_name = sh["spec_by_name"]
    orig_prep = sh["orig_prep"]
    get_base_df = sh["get_base_df"]

    is_oof = arm_name in oof_lookup
    if is_oof:
        base_key = "P1"
        f_map = oof_lookup[arm_name]["chosen_by_fold"]
        tb_cfg = oof_lookup[arm_name]["timsbench_zeroshot_cfg"]
        wd_fixed = wi_fixed = 0.0
    else:
        spc = spec_by_name[arm_name]
        base_key = spc["base"]
        wd_fixed = float(spc["w_dreams"])
        wi_fixed = float(spc["w_idf"])
        f_map = {}
        tb_cfg = [0.0, 0.0]

    arm_cache: dict[tuple[str, str, str], tuple[pd.DataFrame, set[str]]] = {}

    def wrapped_prep(c_ctx, ds, mid, stratum, sp_spec, **kw):
        k = (str(ds), str(mid), str(stratum))
        hit = arm_cache.get(k)
        if hit is not None:
            return hit
        ck = (base_key, str(ds), str(mid), str(stratum))
        base_hit = stage12_base_cache.get(ck)
        if base_hit is not None:
            df, excl = base_hit
        else:
            df, excl = get_base_df(base_key, c_ctx, ds, mid, stratum, sp_spec, **kw)
        if is_oof:
            if str(ds) == "timsbench_plant_standards":
                wd, wi = float(tb_cfg[0]), float(tb_cfg[1])
            else:
                fid = mol_fold_map.get((str(ds), str(mid)), "0")
                wd, wi = float(f_map[fid][0]), float(f_map[fid][1])
        else:
            wd, wi = wd_fixed, wi_fixed
        mode_m = "twins" if stratum == "Class1_twins" else "noref"
        if wd > 0.0:
            df = _blend_bs_exact(df, lk_dreams[mode_m].get((str(ds), str(mid))), wd)
        if wi > 0.0:
            df = _blend_bs_exact(df, lk_idf[mode_m].get((str(ds), str(mid))), wi)
        arm_cache[k] = (df, excl)
        return df, excl

    bctx._prob_cache.clear()
    BAC._prepare_molecule_stage1_stage2 = wrapped_prep
    try:
        spec_arm = replace(spec_now13, name=arm_name)
        res = BAC.evaluate_profile_across_boards(bctx, boards, spec_arm, precomputed_bdn_pairs=bdn_pairs)
    finally:
        BAC._prepare_molecule_stage1_stage2 = orig_prep
        bctx._prob_cache.clear()
    return arm_name, res, round(time.monotonic() - t_a, 1)


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 18C 0-CU Joint C2A Stacking & Co-Tuning Audit")
    ap.add_argument("--out-json", type=Path, default=OUT_DIR / "joint_stack_eval.json")
    ap.add_argument("--workers", type=int, default=7, help="Forked worker processes for boardsim_ac (OMP_NUM_THREADS=1).")
    ap.add_argument("--skip-boardsim", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    dev_ds = sorted(DEV_DATASET_HASHES.keys())
    DC.assert_no_casmi(dev_ds)
    ds_filt = [("dataset", "in", dev_ds)]

    for p in (UP16_PACK_DIR, UP16_SCORED_DIR, DREAMS_V2_NPZ, IDF_POOL01_NPZ, IDF_FULL_NPZ, REF_PHYSICS_V2_JSON, M7_PROBES_JSON):
        assert p.exists(), f"Missing required read-only artifact: {p}"

    log("Loading dev04_cube (strict is_dev04==True, DEV_DATASETS only, 0 CASMI) + up_to_16 per-scan scores...")
    mols = pq.read_table(
        INPUTS / "dev04_cube" / "molecules.parquet",
        filters=[("is_dev04", "==", True), ("fold", "in", list(DEV_FOLDS)), ("dataset", "in", dev_ds)],
    ).to_pandas().reset_index(drop=True)
    DC.assert_no_casmi(mols["dataset"].astype(str).unique().tolist())
    mols["mol_idx"] = np.arange(len(mols), dtype=np.int32)
    n_mol = len(mols)
    ds_mols = mols["dataset"].astype(str).to_numpy()
    fold_strs = mols["fold"].astype(str).to_numpy()
    mids_all = mols["molecule_id"].astype(str).tolist()
    want_mids = set(mids_all)

    sl_df = pd.read_parquet(UP16_PACK_DIR / "up16_shortlist.parquet")
    scans_df = pd.read_parquet(UP16_PACK_DIR / "up16_scans_meta.parquet").sort_values("scan_global_id").reset_index(drop=True)
    pidx = pd.read_parquet(UP16_SCORED_DIR / "pair_index.parquet")
    ps_e4 = pd.read_parquet(UP16_SCORED_DIR / "per_scan_ens4.parquet")
    ps_fl = pd.read_parquet(UP16_SCORED_DIR / "per_scan_flare.parquet")
    ps_w13 = pd.read_parquet(UP16_SCORED_DIR / "per_scan_w13c1.parquet")
    ps_g2 = pd.read_parquet(UP16_SCORED_DIR / "per_scan_glacier_v2.parquet")
    ana_arr, anacross_info = reconstruct_anacross_per_scan(UP16_PACK_DIR, UP16_SCORED_DIR, pidx)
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
    n_sl_mols = int(sl_df[["dataset", "molecule_id"]].drop_duplicates().shape[0])
    log(f"Loaded up16_shortlist: {n_cands:,} rows across {n_sl_mols:,} shortlist molecules ({n_mol:,} total dev04 mols).")

    # Load base_candidates + verify EXACT row-by-row alignment with dev04_cube shortlist (for NPZ potentials!)
    base = pq.read_table(INPUTS / "dev04_cube" / "base_candidates.parquet", filters=ds_filt).to_pandas()
    base = base[base["molecule_id"].astype(str).isin(want_mids)].reset_index(drop=True)
    sl_check = base[base["in_shortlist"].astype(bool)].reset_index(drop=True)
    assert len(sl_check) == n_cands, f"Shortlist row mismatch: {len(sl_check)} vs {n_cands}"
    assert (
        (sl_check["dataset"].astype(str).to_numpy() == sl_df["dataset"].astype(str).to_numpy()).all()
        and (sl_check["molecule_id"].astype(str).to_numpy() == sl_df["molecule_id"].astype(str).to_numpy()).all()
        and (sl_check["key"].astype(str).to_numpy() == sl_df["key"].astype(str).to_numpy()).all()
        and (sl_check["orig_row"].to_numpy(np.int64) == sl_df["orig_row"].to_numpy(np.int64)).all()
    ), "up16_shortlist row order does NOT match dev04_cube base_candidates shortlist!"
    log("Verified bit-exact 1:1 row alignment between up16_shortlist.parquet and dev04_cube shortlist (334,208 rows).")

    # Load DreaMS-Ana v2 and IDF-ModCos-Ana potentials (strictly read-only, allow_pickle=False)
    z_dr = np.load(DREAMS_V2_NPZ, allow_pickle=False)
    dreams_pots = {
        "noref": (z_dr[f"{DREAMS_SIG}__nr_val"].astype(np.float64), z_dr[f"{DREAMS_SIG}__nr_cov"].astype(bool)),
        "twins": (z_dr[f"{DREAMS_SIG}__tw_val"].astype(np.float64), z_dr[f"{DREAMS_SIG}__tw_cov"].astype(bool)),
    }
    z_dr.close()
    z_idf_p01 = np.load(IDF_POOL01_NPZ, allow_pickle=False)
    idf_p01_pots = {
        "noref": (z_idf_p01[f"{IDF_POOL01_SIG}__nr_val"].astype(np.float64), z_idf_p01[f"{IDF_POOL01_SIG}__nr_cov"].astype(bool)),
        "twins": (z_idf_p01[f"{IDF_POOL01_SIG}__tw_val"].astype(np.float64), z_idf_p01[f"{IDF_POOL01_SIG}__tw_cov"].astype(bool)),
    }
    z_idf_p01.close()
    z_idf_full = np.load(IDF_FULL_NPZ, allow_pickle=False)
    idf_full_pots = {
        "noref": (z_idf_full[f"{IDF_FULL_SIG}__nr_val"].astype(np.float64), z_idf_full[f"{IDF_FULL_SIG}__nr_cov"].astype(bool)),
        "twins": (z_idf_full[f"{IDF_FULL_SIG}__tw_val"].astype(np.float64), z_idf_full[f"{IDF_FULL_SIG}__tw_cov"].astype(bool)),
    }
    z_idf_full.close()
    for lbl, d in (("dreams_v2", dreams_pots), ("idf_pool01", idf_p01_pots), ("idf_full", idf_full_pots)):
        for md in ("noref", "twins"):
            v, c = d[md]
            assert len(v) == n_cands and len(c) == n_cands, f"Bad shape in {lbl}/{md}"
            assert bool(np.isfinite(v[c]).all()), f"Non-finite covered potential in {lbl}/{md}"

    # Load cube channels needed to reconstruct exact 0.494 + LSE stack
    ch_rk = pq.read_table(INPUTS / "dev04_cube" / "channels" / "ranker_ens4.parquet", filters=ds_filt).to_pandas()
    ch_ic = pq.read_table(INPUTS / "dev04_cube" / "channels" / "iceberg_backfill.parquet", filters=ds_filt).to_pandas()
    base = base.merge(ch_rk[[*KEY_COLS, "cos_ens4_zscore_mean"]], on=list(KEY_COLS), how="left", validate="one_to_one")
    sl_full = sl_df.merge(
        base[[*KEY_COLS, "formula_rank", "prior", "formula_llr_fix3", "raw_frag_v2", "raw_loss_v2", "raw_ana"]],
        on=list(KEY_COLS), how="left", validate="one_to_one",
    ).merge(ch_ic[[*KEY_COLS, "iceberg_hybrid"]], on=list(KEY_COLS), how="left", validate="one_to_one")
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
        "dual_pol_imbalanced": (
            (scan_cnts["n_pos"].to_numpy() > 0)
            & (scan_cnts["n_neg"].to_numpy() > 0)
            & (scan_cnts["n_pos"].to_numpy() != scan_cnts["n_neg"].to_numpy())
        ),
    }

    rk_arrays = [ps_e4[k].to_numpy(np.float64) for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")]
    fl1_arr = ps_fl["flare_v1"].to_numpy(np.float64)
    fl2_arr = ps_fl["flare_v2"].to_numpy(np.float64)
    w13_h2_arr = ps_w13["w13_h2"].to_numpy(np.float64)
    w13_h1_arr = ps_w13["w13_h1"].to_numpy(np.float64)
    g2_arr = ps_g2["g2_hybrid"].to_numpy(np.float64)

    POLICIES: dict[str, PoolPolicy] = {
        "up16_unif": PoolPolicy("up16_unif", adduct_tier="uniform"),
        "up16_fe": PoolPolicy("up16_fe", adduct_tier="formate_equal"),
        "up16_leg": PoolPolicy("up16_leg", adduct_tier="legacy"),
        "up16_fe_lse010": PoolPolicy("up16_fe_lse010", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.10),
        "up16_fe_lse015": PoolPolicy("up16_fe_lse015", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.15),
        "up16_fe_lse100": PoolPolicy("up16_fe_lse100", adduct_tier="formate_equal", agg_mode="lse", lse_tau=1.00),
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

    # Full-stack 0.494 + BDN evaluator setup (exact match to eval_up16_physics_v2.py!)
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
    mid_to_idx = {mid: i for i, mid in enumerate(mids_all)}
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

    def build_base_stack(pmap: Mapping[str, str], *, std_ref: np.ndarray | None = None, include_anacross: bool = True) -> tuple[np.ndarray, dict[str, Any]]:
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
            assert float(b_ana.get("max_abs_std_ratio_err", 0.0)) < 1e-10, b_ana
            sp_fin = sp_out - fla_sl
            info = {
                "cv2_raw_stdR": round(raw_ratio, 6),
                "w13_stdR": round(float(b_w13["mean_std_ratio"]), 6),
                "ana_stdR": round(float(b_ana["mean_std_ratio"]), 6),
                "ana_max_abs_std_ratio_err": float(b_ana["max_abs_std_ratio_err"]),
                "ana_mols": int(b_ana["molecules_blended"]),
            }
        else:
            sp_fin = sp_w13
            info = {"cv2_raw_stdR": round(raw_ratio, 6), "w13_stdR": round(float(b_w13["mean_std_ratio"]), 6)}
        return sp_fin, info

    def stack_on_base(
        sp_base_fin: np.ndarray,
        *,
        w_dreams: float = 0.0,
        w_idf: float = 0.0,
        idf_source: Mapping[str, tuple[np.ndarray, np.ndarray]] = idf_p01_pots,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Apply exact sequential variance-locked blends matching `fusion.py:2058-2077` (`DreaMS-Ana v2` -> `IDF-ModCos-Ana`)."""
        sp_by_mode: dict[str, np.ndarray] = {"nolib": sp_base_fin.copy()}
        blend_audit: dict[str, Any] = {}
        sp_base_full = sp_base_fin + fla_sl
        for md in ("noref", "twins"):
            sp_cur = sp_base_full.copy()
            st_dr = {"weight": 0.0, "max_abs_std_ratio_err": 0.0, "mean_std_ratio": 1.0, "molecules_blended": 0}
            st_id = {"weight": 0.0, "max_abs_std_ratio_err": 0.0, "mean_std_ratio": 1.0, "molecules_blended": 0}
            if w_dreams > 0.0:
                pot_dr, cov_dr = dreams_pots[md]
                sp_cur, st_dr = _apply_raw_blend_checked(sp_cur, pot_dr, cov_dr, s_mol, w_dreams)
            if w_idf > 0.0:
                pot_id, cov_id = idf_source[md]
                sp_cur, st_id = _apply_raw_blend_checked(sp_cur, pot_id, cov_id, s_mol, w_idf)
            sp_by_mode[md] = sp_cur - fla_sl
            blend_audit[md] = {"dreams": st_dr, "idf": st_id}
        return sp_by_mode, blend_audit

    def eval_dev04_modes(sp_by_mode: Mapping[str, np.ndarray], modes: tuple[str, ...] = ("noref", "twins", "nolib")) -> dict[str, np.ndarray]:
        out = {m: np.zeros(n_mol, dtype=np.float64) for m in modes}
        for ds in DC.DEV_DATASETS:
            d = ds_ctx_cache[ds]
            for mode in modes:
                sp_short = sp_by_mode[mode]
                tot_base = d["tot_non_sl"].copy()
                tot_base[d["short"]] = d["pf_fla_sl"] + sp_short[d["sl_pos"]]
                lib_v, cut_v = d["lib_by_mode"][mode]
                ctx_bdn = {
                    "mode": mode, "mols": d["mols"], "mol_arr": d["mol_arr"], "short": d["short"],
                    "tot": tot_base.copy(), "lib_sim": None if lib_v is None else lib_v.copy(),
                    "lib_cut": cut_v.copy() if isinstance(cut_v, np.ndarray) else cut_v,
                    "candidates": d["sub"], "molecules": d["molecules"], "spec": base_arr_spec,
                }
                tot_m, lib_m, cut_m = BDN.cube_hook_recommended(ds, ctx_bdn)
                _, rr = J._eval_mrr_fast(d["mol_arr"], d["n_mol"], tot_m, d["frank"], d["is_ans"], lib_arr=lib_m, cutoff=cut_m)
                out[mode][d["mol_global_idx"]] = np.nan_to_num(rr, nan=0.0)
        return out

    # ---------------- 1. Build exact B1_up16_live and P1_lse_matchers_g2unif & verify < 1e-6 parity! ----------------
    b1_map = {"ens4": "up16_fe", "glacier_v2": "up16_unif", "flare_v1": "up16_leg", "flare_v2": "up16_fe", "w13c1": "up16_unif", "anacross": "up16_unif"}
    p1_map = {"ens4": "up16_fe_lse010", "glacier_v2": "up16_unif", "flare_v1": "up16_fe_lse015", "flare_v2": "up16_fe_lse010", "w13c1": "up16_fe", "anacross": "up16_fe_lse100"}

    log("Building exact B1_up16_live and P1_lse_matchers_g2unif (both raw_live_stage and std_locked)...")
    sp_b1_noana, _ = build_base_stack(b1_map, include_anacross=False)
    sp_b1_live, info_b1 = build_base_stack(b1_map, std_ref=None, include_anacross=True)
    sp_p1_live, info_p1_live = build_base_stack(p1_map, std_ref=None, include_anacross=True)
    sp_p1_locked, info_p1_locked = build_base_stack(p1_map, std_ref=sp_b1_noana, include_anacross=True)

    ev_b1 = eval_dev04_modes({"noref": sp_b1_live, "twins": sp_b1_live, "nolib": sp_b1_live})
    ev_p1_live = eval_dev04_modes({"noref": sp_p1_live, "twins": sp_p1_live, "nolib": sp_p1_live})
    ev_p1_locked = eval_dev04_modes({"noref": sp_p1_locked, "twins": sp_p1_locked, "nolib": sp_p1_locked})

    # Verify exact < 1e-6 parity against part_a_physics_v2_eval.json!
    ref_phys = json.loads(REF_PHYSICS_V2_JSON.read_text())
    parity_checks: dict[str, Any] = {"max_abs_diff": 0.0, "checks": {}}
    for tag, ev_cur, ref_key in (
        ("P1_raw_live_stage", ev_p1_live, "raw_live_stage_vs_B1_up16_live"),
        ("P1_std_locked", ev_p1_locked, "std_locked_vs_B1_up16_live"),
    ):
        for md in ("noref", "twins", "nolib"):
            for slc in ("enveda_0_4", "timsbench", "public_np_0_4", "np_0_4", "gnps_0_4", "dev_0_4"):
                ref_val = float(ref_phys["dev04_0494"]["P1_lse_matchers_g2unif"][ref_key][md][slc]["diff_unrounded"])
                got_val = float((ev_cur[md] - ev_b1[md])[slice_masks[slc]].mean())
                err = abs(got_val - ref_val)
                parity_checks["max_abs_diff"] = max(parity_checks["max_abs_diff"], err)
                parity_checks["checks"][f"{tag}:{md}:{slc}"] = {"ref": ref_val, "got": got_val, "abs_err": err}
                assert err < 1e-6, f"Parity check FAILED for {tag}:{md}:{slc}: got={got_val}, ref={ref_val}, err={err}"
    log(
        f"PARITY VERIFIED vs part_a_physics_v2_eval.json! max_abs_diff={parity_checks['max_abs_diff']:.3e} (< 1e-6) | "
        f"P1 LIVE vs B1 noref: env={(ev_p1_live['noref']-ev_b1['noref'])[slice_masks['enveda_0_4']].mean():+.6f} "
        f"tb={(ev_p1_live['noref']-ev_b1['noref'])[slice_masks['timsbench']].mean():+.6f} "
        f"pub={(ev_p1_live['noref']-ev_b1['noref'])[slice_masks['public_np_0_4']].mean():+.6f} "
        f"dev={(ev_p1_live['noref']-ev_b1['noref'])[slice_masks['dev_0_4']].mean():+.6f}"
    )

    # ---------------- 2. Full Sweep on dev04_cube (noref, twins, nolib) ----------------
    sweep_specs: list[dict[str, Any]] = [
        {"name": "B1_up16_live", "group": "baseline", "base": "B1", "w_dreams": 0.0, "w_idf": 0.0, "idf_pool": "pool01"},
        {"name": "P1_lse_matchers_g2unif", "group": "baseline", "base": "P1", "w_dreams": 0.0, "w_idf": 0.0, "idf_pool": "pool01"},
        # Standalone reference controls on B1 (0.494 without LSE) for exact additivity audit
        {"name": "B1_plus_idf_w040", "group": "control_on_B1", "base": "B1", "w_dreams": 0.0, "w_idf": 0.40, "idf_pool": "pool01"},
        {"name": "B1_plus_dreams_w020", "group": "control_on_B1", "base": "B1", "w_dreams": 0.20, "w_idf": 0.0, "idf_pool": "pool01"},
    ]
    # (a) 2-Way Light Stack: LSE + IDF (Pool A + MetaSci, 0.233 MB)
    for wi in W_IDF_2WAY:
        sweep_specs.append({
            "name": f"LSE_idf_w{int(round(wi*100)):02d}",
            "group": "2way_light_lse_idf",
            "base": "P1", "w_dreams": 0.0, "w_idf": wi, "idf_pool": "pool01",
        })
    # (b) 2-Way Neural Stack: LSE + DreaMS-Ana v2
    for wd in W_DREAMS_2WAY:
        sweep_specs.append({
            "name": f"LSE_dreams_w{int(round(wd*100)):02d}",
            "group": "2way_neural_lse_dreams",
            "base": "P1", "w_dreams": wd, "w_idf": 0.0, "idf_pool": "pool01",
        })
    # Boundary w_dreams=0.10 on LSE so 3-way OOF grid has full boundary
    sweep_specs.append({
        "name": "LSE_dreams_w10",
        "group": "2way_neural_lse_dreams_ext",
        "base": "P1", "w_dreams": 0.10, "w_idf": 0.0, "idf_pool": "pool01",
    })
    # (c) 3-Way Grand Stack: LSE + DreaMS-Ana v2 + IDF (4x5 grid + standalone warning check 0.20+0.40!)
    for wd in W_DREAMS_3WAY:
        for wi in W_IDF_3WAY:
            sweep_specs.append({
                "name": f"LSE_dr{int(round(wd*100)):02d}_idf{int(round(wi*100)):02d}",
                "group": "3way_grand_lse_dreams_idf",
                "base": "P1", "w_dreams": wd, "w_idf": wi, "idf_pool": "pool01",
            })
    sweep_specs.append({
        "name": "LSE_dr20_idf40_warncheck",
        "group": "3way_warncheck",
        "base": "P1", "w_dreams": 0.20, "w_idf": 0.40, "idf_pool": "pool01",
    })

    ev_by_name: dict[str, dict[str, np.ndarray]] = {
        "B1_up16_live": ev_b1,
        "P1_lse_matchers_g2unif": ev_p1_live,
    }
    blend_audit_by_name: dict[str, dict[str, Any]] = {
        "B1_up16_live": info_b1,
        "P1_lse_matchers_g2unif": info_p1_live,
    }
    spec_by_name: dict[str, dict[str, Any]] = {s["name"]: s for s in sweep_specs}
    nolib_max_abs_delta = 0.0

    log(f"Running exact dev04_cube sweep across {len(sweep_specs)} configurations (noref, twins, nolib)...")
    for spc in sweep_specs:
        nm = spc["name"]
        if nm in ev_by_name:
            continue
        sp_base = sp_b1_live if spc["base"] == "B1" else sp_p1_live
        ev_ref_base = ev_b1 if spc["base"] == "B1" else ev_p1_live
        idf_src = idf_p01_pots if spc["idf_pool"] == "pool01" else idf_full_pots
        sp_modes, b_aud = stack_on_base(sp_base, w_dreams=spc["w_dreams"], w_idf=spc["w_idf"], idf_source=idf_src)
        ev_m = eval_dev04_modes(sp_modes, modes=("noref", "twins", "nolib"))
        nl_err = float(np.max(np.abs(ev_m["nolib"] - ev_ref_base["nolib"])))
        nolib_max_abs_delta = max(nolib_max_abs_delta, nl_err)
        assert nl_err == 0.0, f"nolib invariance violated on {nm}: max_abs_diff={nl_err}"
        ev_by_name[nm] = ev_m
        blend_audit_by_name[nm] = b_aud

        d_p1 = ev_m["noref"] - ev_p1_live["noref"]
        d_b1 = ev_m["noref"] - ev_b1["noref"]
        e_p1 = float(d_p1[slice_masks["enveda_0_4"]].mean())
        t_p1 = float(d_p1[slice_masks["timsbench"]].mean())
        p_p1 = float(d_p1[slice_masks["public_np_0_4"]].mean())
        dev_p1 = float(d_p1[slice_masks["dev_0_4"]].mean())
        e_b1 = float(d_b1[slice_masks["enveda_0_4"]].mean())
        t_b1 = float(d_b1[slice_masks["timsbench"]].mean())
        dev_b1 = float(d_b1[slice_masks["dev_0_4"]].mean())
        log(
            f"  {nm:26s} | vs P1: env={e_p1:+.6f} tb={t_p1:+.6f} pub={p_p1:+.5f} dev={dev_p1:+.5f} "
            f"| vs B1: env={e_b1:+.6f} tb={t_b1:+.6f} dev={dev_b1:+.5f}"
        )

    # Molecule-level Enveda & TIMS Bench flip audit for key arms
    def _flip_list(ev_a: np.ndarray, ev_b: np.ndarray, ds_mask: np.ndarray) -> list[dict[str, Any]]:
        flips = []
        for idx in np.flatnonzero(ds_mask):
            da, db = float(ev_a[idx]), float(ev_b[idx])
            if abs(da - db) > 1e-12:
                flips.append({"molecule_id": mids_all[idx], "base_rr": round(db, 6), "cand_rr": round(da, 6), "diff": round(da - db, 6)})
        return flips

    flip_audit_arms = [
        "P1_lse_matchers_g2unif", "B1_plus_idf_w040", "B1_plus_dreams_w020",
        "LSE_idf_w10", "LSE_idf_w20", "LSE_idf_w30", "LSE_idf_w40",
        "LSE_dreams_w15", "LSE_dreams_w20",
        "LSE_dr10_idf10", "LSE_dr15_idf20", "LSE_dr15_idf25", "LSE_dr20_idf25", "LSE_dr20_idf30", "LSE_dr20_idf40_warncheck",
    ]
    enveda_timsbench_flip_audit: dict[str, Any] = {}
    for nm in flip_audit_arms:
        enveda_timsbench_flip_audit[nm] = {
            "enveda_vs_P1": _flip_list(ev_by_name[nm]["noref"], ev_p1_live["noref"], slice_masks["enveda_0_4"]),
            "timsbench_vs_P1": _flip_list(ev_by_name[nm]["noref"], ev_p1_live["noref"], slice_masks["timsbench"]),
            "enveda_vs_B1": _flip_list(ev_by_name[nm]["noref"], ev_b1["noref"], slice_masks["enveda_0_4"]),
            "timsbench_vs_B1": _flip_list(ev_by_name[nm]["noref"], ev_b1["noref"], slice_masks["timsbench"]),
        }

    # ---------------- 3. Strictly Nested 5-Fold OOF (timsbench 100% zero-shot holdout!) ----------------
    log("Running strictly nested 5-fold OOF (timsbench 100% zero-shot holdout; BOTH P1-guarded and B1-guarded)...")
    is_tb = ds_mols == "timsbench_plant_standards"
    is_fit_elig = ~is_tb
    is_env = ds_mols == "enveda_natural_products"
    is_np_fit = np.isin(ds_mols, ["enveda_natural_products", "public_natural_products"])

    pair_to_arm: dict[tuple[float, float], str] = {(0.0, 0.0): "P1_lse_matchers_g2unif"}
    for spc in sweep_specs:
        if spc["base"] == "P1" and spc["idf_pool"] == "pool01" and spc["group"] != "3way_warncheck":
            pair_to_arm[(round(float(spc["w_dreams"]), 2), round(float(spc["w_idf"]), 2))] = spc["name"]

    oof_base_grids: dict[str, list[tuple[float, float]]] = {
        "2way_light_lse_idf": [(0.0, 0.0)] + [(0.0, wi) for wi in W_IDF_2WAY],
        "2way_neural_lse_dreams": [(0.0, 0.0)] + [(wd, 0.0) for wd in W_DREAMS_2WAY],
        "3way_grand_lse_dreams_idf": (
            [(0.0, 0.0)]
            + [(0.0, wi) for wi in W_IDF_3WAY]
            + [(wd, 0.0) for wd in W_DREAMS_3WAY]
            + [(wd, wi) for wd in W_DREAMS_3WAY for wi in W_IDF_3WAY]
        ),
    }

    def select_best_on_mask(cands: list[tuple[float, float]], mask: np.ndarray, *, guard_ref: np.ndarray) -> tuple[float, float]:
        env_m = mask & is_env
        np_m = mask & is_np_fit
        best_cfg = (0.0, 0.0)
        best_obj = -1e18
        for cfg in cands:
            nm = pair_to_arm[cfg]
            d_guard = ev_by_name[nm]["noref"] - guard_ref
            if float(d_guard[env_m].mean()) < -1e-12:
                continue
            d_p1 = ev_by_name[nm]["noref"] - ev_p1_live["noref"]
            obj = 0.5 * float(d_p1[np_m].mean()) + 0.5 * float(d_p1[mask].mean())
            if obj > best_obj + 1e-12 or (abs(obj - best_obj) <= 1e-12 and (cfg[0] + cfg[1]) < (best_cfg[0] + best_cfg[1])):
                best_obj = obj
                best_cfg = cfg
        return best_cfg

    oof_suites: dict[str, dict[str, Any]] = {}
    oof_lookup: dict[str, dict[str, Any]] = {}
    for suite_key, guard_ref, pfx in (
        ("strict_enveda_ge_P1_guard", ev_p1_live["noref"], "OOF_P1g"),
        ("enveda_ge_B1_guard_max_np_dev", ev_b1["noref"], "OOF_B1g"),
    ):
        oof_suites[suite_key] = {}
        for gname, cands in oof_base_grids.items():
            oof_name = f"{pfx}_{gname}"
            oof_rr = {md: ev_p1_live[md].copy() for md in ("noref", "twins", "nolib")}
            chosen_by_fold: dict[str, list[float]] = {}
            for fid in ("0", "1", "2", "3", "4"):
                tr_m = is_fit_elig & (fold_strs != fid)
                val_m = is_fit_elig & (fold_strs == fid)
                best_cfg = select_best_on_mask(cands, tr_m, guard_ref=guard_ref)
                chosen_by_fold[fid] = [best_cfg[0], best_cfg[1]]
                arm_nm = pair_to_arm[best_cfg]
                for md in ("noref", "twins", "nolib"):
                    oof_rr[md][val_m] = ev_by_name[arm_nm][md][val_m]
            tb_cfg = select_best_on_mask(cands, is_fit_elig, guard_ref=guard_ref)
            tb_arm = pair_to_arm[tb_cfg]
            for md in ("noref", "twins", "nolib"):
                oof_rr[md][is_tb] = ev_by_name[tb_arm][md][is_tb]
            assert float(np.max(np.abs(oof_rr["nolib"] - ev_p1_live["nolib"]))) == 0.0

            vs_p1 = _summarize_dev04(oof_rr, ev_p1_live, slice_masks)
            vs_b1 = _summarize_dev04(oof_rr, ev_b1, slice_masks)
            entry = {
                "oof_name": oof_name,
                "candidate_grid_size": len(cands),
                "chosen_by_fold": chosen_by_fold,
                "timsbench_zeroshot_cfg": [tb_cfg[0], tb_cfg[1]],
                "timsbench_zeroshot_arm": tb_arm,
                "vs_P1_lse_matchers_g2unif": vs_p1,
                "vs_B1_up16_live": vs_b1,
            }
            oof_suites[suite_key][gname] = entry
            oof_lookup[oof_name] = entry
            nr_p1 = vs_p1["noref"]
            nr_b1 = vs_b1["noref"]
            log(
                f"  [{oof_name:34s}] folds={chosen_by_fold} tb_zs={tb_cfg} | "
                f"vs P1: env={nr_p1['enveda_0_4']['delta']:+.6f} tb={nr_p1['timsbench']['delta']:+.6f} "
                f"pub={nr_p1['public_np_0_4']['delta']:+.5f}[{nr_p1['public_np_0_4']['ci_lo']:+.5f},{nr_p1['public_np_0_4']['ci_hi']:+.5f}] "
                f"dev={nr_p1['dev_0_4']['delta']:+.5f}[{nr_p1['dev_0_4']['ci_lo']:+.5f},{nr_p1['dev_0_4']['ci_hi']:+.5f}] | "
                f"vs B1: env={nr_b1['enveda_0_4']['delta']:+.6f} tb={nr_b1['timsbench']['delta']:+.6f} dev={nr_b1['dev_0_4']['delta']:+.5f}"
            )

    # Compile full dev04 sweep report (strictly paired vs BOTH B1_up16_live and P1_lse_matchers_g2unif)
    dev04_sweep_report: dict[str, Any] = {}
    for spc in sweep_specs:
        nm = spc["name"]
        ev_m = ev_by_name[nm]
        dev04_sweep_report[nm] = {
            "spec": spc,
            "blend_audit": blend_audit_by_name[nm],
            "vs_P1_lse_matchers_g2unif": _summarize_dev04(ev_m, ev_p1_live, slice_masks),
            "vs_B1_up16_live": _summarize_dev04(ev_m, ev_b1, slice_masks),
        }

    # Sensitivity cross-checks on std_locked P1 AND full-pool IDF for representative top arms
    std_locked_checks: dict[str, Any] = {}
    pool_full_checks: dict[str, Any] = {}
    sens_arms = ["LSE_idf_w20", "LSE_idf_w30", "LSE_idf_w40", "LSE_dreams_w15", "LSE_dreams_w20", "LSE_dr10_idf10", "LSE_dr15_idf25", "LSE_dr20_idf30"]
    for nm in sens_arms:
        spc = spec_by_name[nm]
        sp_lk, _ = stack_on_base(sp_p1_locked, w_dreams=spc["w_dreams"], w_idf=spc["w_idf"], idf_source=idf_p01_pots)
        ev_lk = eval_dev04_modes(sp_lk)
        assert float(np.max(np.abs(ev_lk["nolib"] - ev_p1_locked["nolib"]))) == 0.0
        std_locked_checks[nm] = {
            "vs_P1_std_locked": _summarize_dev04(ev_lk, ev_p1_locked, slice_masks),
            "vs_B1_up16_live": _summarize_dev04(ev_lk, ev_b1, slice_masks),
        }
        if spc["w_idf"] > 0.0:
            sp_pf, _ = stack_on_base(sp_p1_live, w_dreams=spc["w_dreams"], w_idf=spc["w_idf"], idf_source=idf_full_pots)
            ev_pf = eval_dev04_modes(sp_pf)
            assert float(np.max(np.abs(ev_pf["nolib"] - ev_p1_live["nolib"]))) == 0.0
            pool_full_checks[nm] = {
                "vs_P1_lse_matchers_g2unif": _summarize_dev04(ev_pf, ev_p1_live, slice_masks),
                "vs_B1_up16_live": _summarize_dev04(ev_pf, ev_b1, slice_masks),
            }

    # ---------------- 4. Coupled boardsim_ac dev_2_3 (m7_probes.json) in Parallel Forked Workers! ----------------
    bs_report: dict[str, Any] = {}
    bs_parity: dict[str, Any] = {}
    if not args.skip_boardsim:
        bs_selected: list[str] = [
            "B1_up16_live",
            "P1_lse_matchers_g2unif",
            "B1_plus_idf_w040",
            "B1_plus_dreams_w020",
            # Full 2-way Light curve (LSE + IDF, 0.233 MB)
            "LSE_idf_w10", "LSE_idf_w15", "LSE_idf_w20", "LSE_idf_w25", "LSE_idf_w30", "LSE_idf_w35", "LSE_idf_w40",
            # Full 2-way Neural curve (LSE + DreaMS-Ana v2)
            "LSE_dreams_w15", "LSE_dreams_w20", "LSE_dreams_w25", "LSE_dreams_w30",
            # Co-tuned 3-Way Grand Pareto slice + warncheck (0.20 + 0.40)
            "LSE_dr10_idf10", "LSE_dr10_idf20", "LSE_dr10_idf25",
            "LSE_dr15_idf15", "LSE_dr15_idf20", "LSE_dr15_idf25", "LSE_dr15_idf30",
            "LSE_dr20_idf20", "LSE_dr20_idf25", "LSE_dr20_idf30", "LSE_dr25_idf30",
            "LSE_dr20_idf40_warncheck",
            # Nested 5-fold OOF (B1-guarded primary)
            "OOF_B1g_2way_light_lse_idf",
            "OOF_B1g_2way_neural_lse_dreams",
            "OOF_B1g_3way_grand_lse_dreams_idf",
        ]
        bs_selected = list(dict.fromkeys(bs_selected))

        log(f"Preparing boardsim_ac dev_2_3 (m7_probes.json, 20 virtual boards) for {len(bs_selected)} arms (workers={args.workers})...")
        m7_data = json.loads(M7_PROBES_JSON.read_text())
        weight_presets = {
            **BAC.BOARD_WEIGHT_PRESETS,
            "m7_probes": m7_data["weights"],
            "m7_6class_active_renorm": m7_data["weights_6class_active_renorm"],
        }
        BAD.validate_split_lock("dev_2_3", sealed_confirm_locked=False)
        manifest_bs = BAD.filter_manifest_by_split(read_board_manifest(), split="dev_2_3", sealed_confirm_locked=False)
        boards = BAC.sample_virtual_boards(manifest_bs, n_boards=20, board_size=400, base_seed=BAC.BASE_SEED)
        bctx = BAC.BoardSimContext(
            manifest_bs, cube_dir=INPUTS / "dev04_cube", cache_dir=BAC.DEFAULT_CACHE_DIR,
            load_reach=True, load_bdn=True, log=lambda *_: None,
        )
        prim_pairs = set(bctx.mol_cands.keys())
        sl_prim_idx = np.flatnonzero([((str(d), str(m)) in prim_pairs) for d, m in zip(sl_full["dataset"], sl_full["molecule_id"])])
        sl_prim = sl_full.iloc[sl_prim_idx][["dataset", "molecule_id", "key"]].reset_index(drop=True)

        def _build_sp_lut(sp_arr: np.ndarray) -> dict[tuple[str, str], dict[str, float]]:
            lk: dict[tuple[str, str], dict[str, float]] = {}
            tmp_df = sl_prim.assign(v=sp_arr[sl_prim_idx])
            for (ds, mid), grp in tmp_df.groupby(["dataset", "molecule_id"], sort=False):
                lk[(str(ds), str(mid))] = dict(zip(grp["key"].astype(str), grp["v"].to_numpy(np.float64)))
            return lk

        def _build_pot_lut(pots_by_mode: Mapping[str, tuple[np.ndarray, np.ndarray]]) -> dict[str, dict[tuple[str, str], dict[str, float]]]:
            out_l: dict[str, dict[tuple[str, str], dict[str, float]]] = {}
            for md in ("noref", "twins"):
                v_all, c_all = pots_by_mode[md]
                vp = v_all[sl_prim_idx]
                cp = c_all[sl_prim_idx]
                lk: dict[tuple[str, str], dict[str, float]] = {}
                tmp_df = sl_prim.iloc[np.flatnonzero(cp)].assign(v=vp[cp])
                for (ds, mid), grp in tmp_df.groupby(["dataset", "molecule_id"], sort=False):
                    lk[(str(ds), str(mid))] = dict(zip(grp["key"].astype(str), grp["v"].to_numpy(np.float64)))
                out_l[md] = lk
            return out_l

        lk_base = {"B1": _build_sp_lut(sp_b1_live), "P1": _build_sp_lut(sp_p1_live)}
        lk_dreams = _build_pot_lut(dreams_pots)
        lk_idf = _build_pot_lut(idf_p01_pots)
        mol_fold_map = {(str(d), str(m)): str(f) for d, m, f in zip(mols["dataset"], mols["molecule_id"], mols["fold"])}

        spec_0492 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
        spec_now13 = replace(spec_0492, subformula_ranker_weight=0.0)
        bdn_pairs: dict[Any, Any] = {}
        orig_prep = BAC._prepare_molecule_stage1_stage2
        base_prep_cache: dict[tuple[str, str, str], tuple[pd.DataFrame, set[str]]] = {}
        stage12_base_cache: dict[tuple[str, str, str, str], tuple[pd.DataFrame, set[str]]] = {}

        def _cached_raw_prep(c_ctx, ds, mid, stratum, sp_spec, **kw):
            k = (str(ds), str(mid), str(stratum))
            hit = base_prep_cache.get(k)
            if hit is not None:
                return hit
            val = orig_prep(
                c_ctx, ds, mid, stratum, spec_now13,
                tau_cluster=kw.get("tau_cluster"),
                same_murcko_dmw_da=kw.get("same_murcko_dmw_da"),
            )
            base_prep_cache[k] = val
            return val

        def _get_base_df(base_key: str, c_ctx, ds, mid, stratum, sp_spec, **kw) -> tuple[pd.DataFrame, set[str]]:
            ck = (base_key, str(ds), str(mid), str(stratum))
            hit = stage12_base_cache.get(ck)
            if hit is not None:
                return hit
            df0, excl = _cached_raw_prep(c_ctx, ds, mid, stratum, sp_spec, **kw)
            mm = lk_base[base_key].get((str(ds), str(mid)))
            if df0.empty or not mm:
                stage12_base_cache[ck] = (df0, excl)
                return df0, excl
            sl_idx = np.flatnonzero(df0["in_shortlist"].to_numpy(dtype=bool))
            if len(sl_idx) == 0:
                stage12_base_cache[ck] = (df0, excl)
                return df0, excl
            ks_l = df0["key"].astype(str).to_numpy()[sl_idx]
            sp_all = df0["sp_all"].to_numpy(dtype=np.float64).copy()
            tot = df0["tot_base"].to_numpy(dtype=np.float64).copy()
            old_sl = sp_all[sl_idx].copy()
            new_sl = old_sl.copy()
            matched = 0
            for j, k in enumerate(ks_l):
                if k in mm:
                    new_sl[j] = mm[k]
                    matched += 1
            if matched > 0:
                df = df0.copy()
                delta = new_sl - old_sl
                sp_all[sl_idx] = new_sl
                tot[sl_idx] = tot[sl_idx] + delta
                df["sp_all"] = sp_all
                df["tot_base"] = tot
                df["sp_plus_f"] = sp_all + df["formula"].to_numpy(dtype=np.float64)
            else:
                df = df0
            stage12_base_cache[ck] = (df, excl)
            return df, excl

        # Bit-exact memoization parity verification on board 0!
        r0_raw = BAC.evaluate_board(bctx, boards[0], spec_now13, precomputed_bdn_pairs=bdn_pairs)
        BAC._prepare_molecule_stage1_stage2 = _cached_raw_prep
        try:
            r0_mem = BAC.evaluate_board(bctx, boards[0], spec_now13, precomputed_bdn_pairs=bdn_pairs)
            assert np.array_equal(r0_raw["mrr"], r0_mem["mrr"]), "Memoized boardsim prep drifted on board 0!"
        finally:
            BAC._prepare_molecule_stage1_stage2 = orig_prep

        _BS_SHARED.clear()
        _BS_SHARED.update({
            "bctx": bctx,
            "boards": boards,
            "spec_now13": spec_now13,
            "bdn_pairs": bdn_pairs,
            "stage12_base_cache": stage12_base_cache,
            "lk_dreams": lk_dreams,
            "lk_idf": lk_idf,
            "mol_fold_map": mol_fold_map,
            "oof_lookup": oof_lookup,
            "spec_by_name": spec_by_name,
            "orig_prep": orig_prep,
            "get_base_df": _get_base_df,
        })

        # Warm B1_up16_live and P1_lse_matchers_g2unif in parent so CoW caches + bdn_pairs are 100% populated before fork!
        bs_raw: dict[str, dict[str, Any]] = {}
        for warm_nm in ("B1_up16_live", "P1_lse_matchers_g2unif"):
            _, res_w, sec_w = _run_bs_arm_worker(warm_nm)
            bs_raw[warm_nm] = res_w
            log(f"  [boardsim warm] {warm_nm:30s} ({sec_w}s, cache={len(stage12_base_cache):,}, bdn={len(bdn_pairs):,})")

        # Immediate boardsim parity assertion vs part_a_physics_v2_eval.json!
        m7_p1_phys = _m7_board_delta(bs_raw["P1_lse_matchers_g2unif"], bs_raw["B1_up16_live"])
        ref_m7_p1 = ref_phys["boardsim_dev23_0494_live"]["P1_lse_matchers_g2unif"]["m7_vs_B1_up16_live"]
        bs_err = abs(float(m7_p1_phys["delta"]) - float(ref_m7_p1["delta"]))
        bs_parity = {"ref_m7_P1_vs_B1": ref_m7_p1, "got_m7_P1_vs_B1": m7_p1_phys, "delta_abs_err": bs_err}
        assert bs_err < 1e-6, f"boardsim P1 vs B1 parity FAILED: got={m7_p1_phys}, ref={ref_m7_p1}"
        log(f"BOARDSIM PARITY VERIFIED vs part_a_physics_v2_eval.json! delta_abs_err={bs_err:.3e} (got={m7_p1_phys['delta']:+.6f}, ref={ref_m7_p1['delta']:+.6f})")

        # Run remaining arms in parallel forked workers!
        rem_arms = [a for a in bs_selected if a not in bs_raw]
        n_w = max(1, min(int(args.workers), len(rem_arms)))
        log(f"Dispatching {len(rem_arms)} boardsim arms across {n_w} forked CPU workers (OMP_NUM_THREADS=1)...")
        if n_w == 1:
            for aname in rem_arms:
                nm, res_a, sec_a = _run_bs_arm_worker(aname)
                bs_raw[nm] = res_a
                log(f"  [boardsim done] {nm:30s} ({sec_a}s)")
        else:
            ctx_mp = mp.get_context("fork")
            with ctx_mp.Pool(processes=n_w) as pool:
                for nm, res_a, sec_a in pool.imap_unordered(_run_bs_arm_worker, rem_arms):
                    bs_raw[nm] = res_a
                    log(f"  [boardsim done] {nm:30s} ({sec_a}s)")

        r_b1 = bs_raw["B1_up16_live"]
        r_p1 = bs_raw["P1_lse_matchers_g2unif"]

        def _compare_bs(cand_r: dict[str, Any], base_r: dict[str, Any]) -> dict[str, Any]:
            comp = BAC.compare_profiles(cand_r, base_r, n_boot=2000, seed=BAC.BASE_SEED)
            m7_cluster = BAC.compute_expected_board_mrr(
                cand_r, base_r, weight_presets=weight_presets, n_boot=2000, seed=BAC.BASE_SEED,
            )
            m7_molboot = _m7_board_delta(cand_r, base_r)
            return {
                "m7_probes_cluster": m7_cluster["presets"]["m7_probes"],
                "m7_6class_active_renorm_cluster": m7_cluster["presets"]["m7_6class_active_renorm"],
                "m6_sub1_cluster": comp["expected_board_mrr"]["presets"]["m6_sub1_calibrated"],
                "m7_probes_molboot": m7_molboot,
                "overall": comp["overall"],
                "by_stratum": comp["by_stratum"],
            }

        for aname in bs_selected:
            ra = bs_raw[aname]
            c_p1 = _compare_bs(ra, r_p1)
            c_b1 = _compare_bs(ra, r_b1)
            bs_report[aname] = {
                "vs_P1_lse_matchers_g2unif": c_p1,
                "vs_B1_up16_live": c_b1,
                "h_top1": _compute_h_top1_summary(ra),
            }
            m7p = c_p1["m7_probes_cluster"]
            m7b = c_b1["m7_probes_cluster"]
            stp = c_p1["by_stratum"]
            log(
                f"  [BS {aname:30s}] vs P1: m7={m7p['delta']:+.5f}[{m7p['ci_lo']:+.5f},{m7p['ci_hi']:+.5f}](pos={m7p['ci_positive']}) "
                f"C1={stp['Class1_twins']['delta']:+.4f} C2A={stp['Class2A_coconut']['delta']:+.4f} "
                f"C2B={stp['Class2B_unannot']['delta']:+.4f} C3A={stp['Class3A_1hop']['delta']:+.4f} C3B={stp['Class3B_cluster']['delta']:+.4f} "
                f"| vs B1: m7={m7b['delta']:+.5f}[{m7b['ci_lo']:+.5f},{m7b['ci_hi']:+.5f}](pos={m7b['ci_positive']})"
            )

    # ---------------- 5. Write Audited JSON Record ----------------
    rep = {
        "schema_version": "w18c_joint_c2a_stack_eval/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "casmi_files_read": 0,
        "sealed_1_3_reads": 0,
        "final_slice_t1_reads": 0,
        "colab_cu_spent": 0.0,
        "n_dev04_molecules": n_mol,
        "n_shortlist_molecules": n_sl_mols,
        "n_shortlist_candidates": n_cands,
        "nolib_max_abs_delta": nolib_max_abs_delta,
        "inputs_read_only": {
            "up16_pack_dir": str(UP16_PACK_DIR),
            "up16_scored_dir": str(UP16_SCORED_DIR),
            "dreams_v2_npz": str(DREAMS_V2_NPZ),
            "dreams_v2_npz_sha256": _sha256_file(DREAMS_V2_NPZ),
            "dreams_v2_signal": DREAMS_SIG,
            "idf_pool01_npz": str(IDF_POOL01_NPZ),
            "idf_pool01_npz_sha256": _sha256_file(IDF_POOL01_NPZ),
            "idf_pool01_signal": IDF_POOL01_SIG,
            "idf_tables_path": str(INPUTS / "w18b_c2a_idf_modcos_ana" / "idf_tables.npz"),
            "idf_tables_bytes": int((INPUTS / "w18b_c2a_idf_modcos_ana" / "idf_tables.npz").stat().st_size),
            "idf_tables_sha256": _sha256_file(INPUTS / "w18b_c2a_idf_modcos_ana" / "idf_tables.npz"),
        },
        "anacross_up16_info": anacross_info,
        "parity_vs_part_a_physics_v2_eval": {
            "dev04": parity_checks,
            "boardsim_dev23": bs_parity,
        },
        "enveda_timsbench_flip_audit": enveda_timsbench_flip_audit,
        "dev04_sweep": dev04_sweep_report,
        "nested_5fold_oof": oof_suites,
        "sensitivity_std_locked_P1": std_locked_checks,
        "sensitivity_idf_full_pool": pool_full_checks,
        "boardsim_dev23": bs_report,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    log(f"COMPLETE! Wrote {args.out_json} in {rep['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
