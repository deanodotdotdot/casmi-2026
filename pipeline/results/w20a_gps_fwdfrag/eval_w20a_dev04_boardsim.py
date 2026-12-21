#!/usr/bin/env python3
"""0-CU post-GPU evaluation of Wave 20A GPS-FwdFrag v1 on dev04_cube, S_sel, and boardsim_ac dev_2_3.

Strict locks:
  - DEV_DATASETS folds 0..4 only (`is_dev04 == True`): ZERO CASMI, ZERO `sealed_1_3`,
    ZERO `S_conf`, ZERO `final_slice_t1.txt`.
  - Evaluates strictly on top of BOTH:
      (A) **`0.501` (`w18_0500_lse_fiora_v2`)**: `0.500` (`w18_c2a_full16_lse`) +
          `FIORA-timsTOF v2` (`fiora_u16_hybrid`, `alpha=0.14`, `fill_na_k=True`) in
          `combiner_v2`'s `glacier` slot + live `T1a_v2` library + live `BDN`.
      (B) **`w18e` (`0.501 + KEEP1 IDF + T27`)**: exact post-BDN `KEEP1 IDF-ModCos-Ana`
          (`armC_sqrt_mz_keep1`, `w=0.35`, `IMA.apply_keep1_projection`, exact `0` Rank-1 flips;
          T27 `extlib_gapfill_0iso` overlay is verified orthogonally in `w14_t27_extlib_gapfill`).
  - Tests BOTH fusion regimes (`0%` prior shrinkage, `weight >= 0`):
      1. **`glacier_slot`**: 3-way forward-physics blend (`GLACIER v2 + FIORA v2 + GPS-FwdFrag`)
         inside `combiner_v2`'s `glacier` slot (`stdR == 1.0`, `fill_na_k=True`), plus an optional
         pure `GLACIER v2 + GPS-FwdFrag` diagnostic arm.
      2. **`standalone_stdR1`**: standalone variance-locked (`stdR == 1.0`) additive channel
         blended onto `sp_0501` before live `BDN` (and evaluated both pre-IDF and post-`KEEP1 IDF`).
  - Strict nested 5-fold OOF selection (`enveda_0_4` non-harm constraint; `timsbench` 100% zero-shot)
    + coupled `boardsim_ac dev_2_3 m7_probes` (20 x 400 virtual boards)
    + `S_sel` orthogonal scorecard (`population="sel"`) & `exposure_did` vs `FLARE v2`.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from scipy import special, stats  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.evaluation import orthogonal_scorecard as OS  # noqa: E402
from pipeline.evaluation.orthogonal_scorecard import DEV_DATASET_HASHES, DEV_FOLDS, KEY_COLS  # noqa: E402
from pipeline.fiora_timstof.prod_scorer import blend_fiora_into_glacier_slot  # noqa: E402
from pipeline.isomer_rank import batch_delta_net as BDN  # noqa: E402
from pipeline.isomer_rank import combiner as rank_combiner  # noqa: E402
from pipeline.isomer_rank import idf_modcos_ana as IMA  # noqa: E402
from pipeline.isomer_rank import scorers as rank_scorers  # noqa: E402
from pipeline.isomer_rank import spectral_combiner_v2 as scv2  # noqa: E402
from pipeline.orth_anacross import prod_scorer as PS  # noqa: E402
from pipeline.orth_anacross import score_s_sel as SS  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.track1a_library_v2.t1a_v2_cube_hook import apply_t1a_v2_library  # noqa: E402
from pipeline.results.w15_ma1a_combiner_v2.eval_ma1a_combiner_v2 import _zscore_per_mol  # noqa: E402
from pipeline.results.w15_ma1a_lite.w13c1_blend_hook import read_board_manifest  # noqa: E402
from pipeline.results.w18_c2a_full16_w13c1.eval_up16_pooling import (  # noqa: E402
    PoolPolicy,
    pool_per_scan_scores,
    reconstruct_anacross_per_scan,
)
from pipeline.subformula_ranker import scorer as SR_SCORER  # noqa: E402

UP16_PACK_DIR = Path("/home/dean/mass-spec-w18-c2a-full16-w13c1/build/w18_c2a_full16_w13c1/up16_pack")
UP16_SCORED_DIR = Path("/home/dean/mass-spec-w18-c2a-full16-w13c1/build/w18_c2a_full16_w13c1/up16_scored")
FIORA_SCORES_PQ = Path("/home/dean/mass-spec-w18b-c2a-fiora-ik14-v2/build/w18b_c2a_fiora_ik14_v2/colab_out/full/dev04_scores_full_best.parquet")
IDF_POOL01_NPZ = Path("/home/dean/mass-spec-w18b-c2a-idf-modcos-ana/build/w18b_c2a_idf_modcos_ana/pool01_pots.npz")
PACK_MOLS_PQ = Path("/home/dean/mass-spec/build/w18b_c2a_fiora_ik14_v2/pack/molecules.parquet")
M7_PROBES_JSON = ROOT / "pipeline" / "results" / "w16_probe_calibration" / "m7_probes.json"
DEFAULT_SCORES_PQ = OUT / "w20a_gps_fwdfrag" / "colab_out" / "full" / "dev04_scores_full_best.parquet"
DEFAULT_P1_PQ = OUT / "w20a_gps_fwdfrag" / "colab_out" / "full" / "s_sel_p1_null_scores_best.parquet"

# Exact shipped 0.501 (`w18_0500_lse_fiora_v2`) & `w18e` (`0.501 + KEEP1 IDF + T27`) parameters
FIORA_V2_ALPHA_0501 = 0.14
FIORA_V2_COL_0501 = "fiora_u16_hybrid"
FIORA_V2_FILL_NA_K_0501 = True
W18E_IDF_SIG = "idf_armC_pool01_u16"
W18E_IDF_WEIGHT = 0.35

GLACIER_SLOT_GRID: tuple[float, ...] = (0.0, 0.08, 0.14, 0.20, 0.28, 0.35)
STANDALONE_GRID: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30)

_BS_GLOBAL: dict[str, Any] = {}


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _guard(path: Path) -> Path:
    s = str(path).lower()
    for bad in ("casmi", "sealed_1_3", "final_slice_t1"):
        if bad in s:
            raise PermissionError(f"STRICT LOCK: refused path {path}")
    return path


def blend_glacier_fiora_gps_slot(
    g2_0501: np.ndarray,
    gps_scores: np.ndarray,
    s_mol: np.ndarray,
    n_mol: int,
    beta: float,
    *,
    fill_na_k: bool = True,
) -> tuple[np.ndarray, dict[str, int]]:
    """3-way forward-physics `glacier` slot blend (`GLACIER v2 + FIORA v2` already in `g2_0501`
    plus `GPS-FwdFrag` at weight `beta >= 0`), strictly variance-locked (`stdR == 1.0`, `0%` prior shrinkage)."""
    assert 0.0 <= beta <= 1.0, f"beta must be in [0, 1], got {beta}"
    short_idx = np.arange(len(g2_0501), dtype=np.int64)
    return blend_fiora_into_glacier_slot(
        g2_0501,
        gps_scores,
        s_mol,
        short_idx,
        n_mol,
        beta,
        fill_na_k=fill_na_k,
    )


def blend_variance_locked_additive(
    base_sp: np.ndarray,
    new_signal: np.ndarray,
    s_mol: np.ndarray,
    n_mol: int,
    weight: float,
) -> np.ndarray:
    """Standalone variance-locked (`stdR == 1.0`, `0%` prior shrinkage, `weight >= 0`) per-molecule additive blend."""
    assert weight >= 0.0, f"weight must be >= 0, got {weight}"
    out = np.asarray(base_sp, dtype=np.float64).copy()
    if weight <= 0.0:
        return out
    sig = np.asarray(new_signal, dtype=np.float64)
    order = np.argsort(s_mol, kind="mergesort")
    m_sorted = s_mol[order]
    starts = np.searchsorted(m_sorted, np.arange(n_mol))
    ends = np.r_[starts[1:], len(m_sorted)]
    for mi in range(n_mol):
        a, b = int(starts[mi]), int(ends[mi])
        if b - a < 2:
            continue
        rows = order[a:b]
        bv = out[rows]
        sv = sig[rows]
        if not (np.isfinite(bv).all() and np.isfinite(sv).all()):
            continue
        sd_b = float(np.std(bv))
        sd_s = float(np.std(sv))
        if sd_b <= 1e-12 or sd_s <= 1e-12:
            continue
        mu_b = float(np.mean(bv))
        zb = (bv - mu_b) / sd_b
        zs = (sv - float(np.mean(sv))) / sd_s
        comb = zb + weight * zs
        sd_c = float(np.std(comb))
        if sd_c > 1e-12:
            out[rows] = mu_b + (comb - float(np.mean(comb))) * (sd_b / sd_c)
    return out


def per_mol_rank_normal(values: np.ndarray, s_mol: np.ndarray, n_mol: int) -> np.ndarray:
    """Within-molecule van der Waerden rank-normal score Phi^-1((rank - 0.5) / n_finite)."""
    v = np.asarray(values, dtype=np.float64)
    out = np.full(len(v), np.nan, dtype=np.float64)
    order = np.argsort(s_mol, kind="mergesort")
    m_sorted = s_mol[order]
    starts = np.searchsorted(m_sorted, np.arange(n_mol))
    ends = np.r_[starts[1:], len(m_sorted)]
    for mi in range(n_mol):
        a, b = int(starts[mi]), int(ends[mi])
        if b - a < 2:
            continue
        rows = order[a:b]
        x = v[rows]
        fin = np.isfinite(x)
        n = int(fin.sum())
        if n >= 2:
            r = stats.rankdata(x[fin], method="average")
            out[rows[fin]] = special.ndtri((r - 0.5) / n)
    return out


def build_lse_sp(
    g2_use: np.ndarray,
    *,
    rk_v: np.ndarray,
    f1_v: np.ndarray,
    f2_v: np.ndarray,
    ic_sl: np.ndarray,
    zh2: np.ndarray,
    zh1: np.ndarray,
    fla_sl: np.ndarray,
    ana_pot: np.ndarray,
    ana_cov: np.ndarray,
    s_mol: np.ndarray,
    n_mol: int,
    cv2_ship: dict[str, Any],
    b_w: float,
    c_w: float,
    regimes: list[str],
) -> np.ndarray:
    """Assemble exact pre-library shortlist spectral potential."""
    n_cands = len(g2_use)
    base_anchor = b_w * np.nan_to_num(rk_v, nan=0.0) + np.where(np.isfinite(g2_use), c_w * g2_use, 0.0)
    sp_cv2, _ = scv2.apply_combiner(
        cv2_ship,
        s_mol,
        np.arange(n_cands, dtype=np.int64),
        n_mol,
        {"ranker": rk_v, "glacier": g2_use, "flare_v1": f1_v, "flare_v2": f2_v, "iceberg": ic_sl},
        base_anchor,
        regimes,
    )
    sp_w13, _ = SR_SCORER.apply_variance_locked_blend(sp_cv2, zh2, zh1, s_mol, n_mol, weight=0.015, h1_frac=0.25)
    sp_out, _ = PS.blend(sp_w13 + fla_sl, ana_pot, s_mol, 0.25, mode="raw", covered=ana_cov)
    return sp_out - fla_sl


def paired_ci(cand: np.ndarray, base: np.ndarray, mask: np.ndarray, seed: int = 20261212) -> dict[str, Any]:
    c = cand[mask]
    b = base[mask]
    d = c - b
    n = len(d)
    if n == 0:
        return {"n": 0, "base": 0.0, "cand": 0.0, "delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "wins": 0, "losses": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(2000, n))
    boots = d[idx].mean(axis=1)
    return {
        "n": int(n),
        "base": round(float(b.mean()), 6),
        "cand": round(float(c.mean()), 6),
        "delta": round(float(d.mean()), 6),
        "ci_lo": round(float(np.quantile(boots, 0.025)), 6),
        "ci_hi": round(float(np.quantile(boots, 0.975)), 6),
        "wins": int((d > 1e-12).sum()),
        "losses": int((d < -1e-12).sum()),
    }


def _select_nested_oof(
    rr_by_w: dict[float, dict[str, np.ndarray]],
    ws: tuple[float, ...],
    folds: np.ndarray,
    masks: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, float], float]:
    """Strict nested 5-fold OOF selection (Enveda non-harm + max dev noref; TIMS Bench 100% zero-shot)."""
    uniq_folds = sorted(
        f for f in set(folds.tolist())
        if (folds == f).any() and not masks["timsbench"][folds == f].all()
    )
    oof = {m: rr_by_w[0.0][m].copy() for m in ("noref", "twins", "nolib")}
    picked: dict[str, float] = {}
    for f in uniq_folds:
        tr = (folds != f) & (~masks["timsbench"])
        te = (folds == f) & (~masks["timsbench"])
        elig = [
            w for w in ws
            if (rr_by_w[w]["noref"][tr & masks["enveda_0_4"]] - rr_by_w[0.0]["noref"][tr & masks["enveda_0_4"]]).mean() >= -1e-9
        ] or [0.0]
        best_w = max(elig, key=lambda w: float((rr_by_w[w]["noref"][tr] - rr_by_w[0.0]["noref"][tr]).mean()))
        picked[str(f)] = float(best_w)
        for m in ("noref", "twins", "nolib"):
            oof[m][te] = rr_by_w[best_w][m][te]
    tr_all = ~masks["timsbench"]
    elig_all = [
        w for w in ws
        if (rr_by_w[w]["noref"][tr_all & masks["enveda_0_4"]] - rr_by_w[0.0]["noref"][tr_all & masks["enveda_0_4"]]).mean() >= -1e-9
    ] or [0.0]
    best_all = max(elig_all, key=lambda w: float((rr_by_w[w]["noref"][tr_all] - rr_by_w[0.0]["noref"][tr_all]).mean()))
    for m in ("noref", "twins", "nolib"):
        oof[m][masks["timsbench"]] = rr_by_w[best_all][m][masks["timsbench"]]
    return oof, picked, float(best_all)


def _apply_post_bdn_keep1_idf(
    tot_post: np.ndarray,
    short_ds: np.ndarray,
    mol_s: np.ndarray,
    ord_s: np.ndarray,
    cuts: np.ndarray,
    frank: np.ndarray,
    prior_ds_sl: np.ndarray,
    pot_ds: np.ndarray,
    cov_ds: np.ndarray,
    w_idf: float = W18E_IDF_WEIGHT,
) -> tuple[np.ndarray, int]:
    """Apply exact `w18e` post-BDN `KEEP1 IDF-ModCos-Ana` projection (exact 0 Rank-1 flips)."""
    sp_base_post = np.nan_to_num(tot_post[short_ds], nan=0.0) - prior_ds_sl
    sp_new_post, _ = PS.blend(sp_base_post, np.where(cov_ds, pot_ds, 0.0), mol_s, w_idf, mode="raw", covered=cov_ds)
    tot_cand = tot_post.copy()
    tot_cand[short_ds] = tot_post[short_ds] + (sp_new_post - sp_base_post)
    tot_eval = tot_post.copy()
    r1_flips = 0
    for a, b in zip(cuts[:-1], cuts[1:]):
        loc = ord_s[a:b]
        if len(loc) < 2 or not cov_ds[loc].any():
            continue
        g_rows = short_ds[loc]
        proj, _ = IMA.apply_keep1_projection(tot_post[g_rows], tot_cand[g_rows], frank[g_rows], row_order=g_rows)
        tot_eval[g_rows] = proj
        i0_b = int(np.lexsort((g_rows, frank[g_rows], -tot_post[g_rows]))[0])
        i0_e = int(np.lexsort((g_rows, frank[g_rows], -tot_eval[g_rows]))[0])
        if i0_b != i0_e:
            r1_flips += 1
    return tot_eval, r1_flips


def _boardsim_worker(arm_name: str):
    """Coupled boardsim_ac worker supporting BOTH `0.501` arms and `w18e` (`+ KEEP1 IDF`) arms."""
    t_a = time.monotonic()
    sh = _BS_GLOBAL
    lut_base = sh["lut_base_by_arm"][arm_name]
    use_idf = sh["use_idf_by_arm"][arm_name]
    idf_nr = sh["idf_nr_lut"]
    idf_tw = sh["idf_tw_lut"]
    prior_lut = sh["prior_lut"]
    bctx = sh["bctx"]
    boards = sh["boards"]
    spec_now13 = sh["spec_now13"]
    bdn_pairs = sh["bdn_pairs"]
    orig_prep = sh["orig_prep"]
    orig_bdn = BDN.apply_batch_delta_network
    base_prep_cache = sh["base_prep_cache"]
    arm_cache: dict = {}
    cur_stratum: dict[str, str] = {}

    def wrapped_prep(c_ctx, ds, mid, stratum, sp_spec, **kw):
        cur_stratum[f"{ds}:{mid}"] = str(stratum)
        k = (str(ds), str(mid), str(stratum))
        hit = arm_cache.get(k)
        if hit is not None:
            return hit
        df0, excl = base_prep_cache[k]
        mb = lut_base.get((str(ds), str(mid)))
        if df0.empty or not mb:
            arm_cache[k] = (df0, excl)
            return df0, excl
        sl_idx = np.flatnonzero(df0["in_shortlist"].to_numpy(dtype=bool))
        if len(sl_idx) == 0:
            arm_cache[k] = (df0, excl)
            return df0, excl
        ks_l = df0["key"].astype(str).to_numpy()[sl_idx]
        sp_b = df0["sp_all"].to_numpy(dtype=np.float64).copy()
        tot_b = df0["tot_base"].to_numpy(dtype=np.float64).copy()
        for j, kk in enumerate(ks_l):
            if kk in mb:
                v = mb[kk]
                idx = sl_idx[j]
                tot_b[idx] += v - sp_b[idx]
                sp_b[idx] = v
        df = df0.copy()
        df["sp_all"] = sp_b
        df["tot_base"] = tot_b
        df["sp_plus_f"] = sp_b + df["formula"].to_numpy(dtype=np.float64)
        arm_cache[k] = (df, excl)
        return df, excl

    def wrapped_bdn(*, mol_arr, n_mol, mol_ids, tot, frank, keys, smiles, formula_key, spectra, lib_sim, lib_cut, batch_ids, config, precomputed_batch_pairs):
        tot_post, info = orig_bdn(
            mol_arr=mol_arr, n_mol=n_mol, mol_ids=mol_ids, tot=tot, frank=frank, keys=keys,
            smiles=smiles, formula_key=formula_key, spectra=spectra, lib_sim=lib_sim, lib_cut=lib_cut,
            batch_ids=batch_ids, config=config, precomputed_batch_pairs=precomputed_batch_pairs,
        )
        if not use_idf or idf_nr is None:
            return tot_post, info
        tot_out = tot_post.copy()
        order_m = np.argsort(mol_arr, kind="mergesort")
        bounds = np.searchsorted(mol_arr[order_m], np.arange(n_mol + 1))
        for mi in range(n_mol):
            rows = order_m[bounds[mi]:bounds[mi + 1]]
            if len(rows) < 2:
                continue
            mid_tag = str(mol_ids[mi])
            ds_s, mid_s = mid_tag.split(":", 1)
            st = cur_stratum.get(mid_tag, "")
            mm = (idf_tw if st == "Class1_twins" else idf_nr).get((ds_s, mid_s))
            pm = prior_lut.get((ds_s, mid_s))
            if not mm or not pm:
                continue
            rk = keys[rows]
            sl_local = [j for j, kk in enumerate(rk) if str(kk) in pm]
            if len(sl_local) < 2:
                continue
            sl_rows = rows[np.asarray(sl_local, dtype=np.int64)]
            pot_s = np.zeros(len(sl_rows), dtype=np.float64)
            cov_s = np.zeros(len(sl_rows), dtype=bool)
            pr_s = np.zeros(len(sl_rows), dtype=np.float64)
            for j, r in enumerate(sl_rows):
                ks = str(keys[r])
                pr_s[j] = pm[ks]
                pv = mm.get(ks)
                if pv is not None and np.isfinite(pv):
                    pot_s[j] = pv
                    cov_s[j] = True
            if not cov_s.any():
                continue
            tb_sl = tot_post[sl_rows]
            sp_base = np.nan_to_num(tb_sl, nan=0.0) - pr_s
            sp_new, _ = PS.blend(sp_base, np.where(cov_s, pot_s, 0.0), np.zeros(len(sl_rows), dtype=np.int64), W18E_IDF_WEIGHT, mode="raw", covered=cov_s)
            tc_sl = tb_sl + (sp_new - sp_base)
            proj, _ = IMA.apply_keep1_projection(tb_sl, tc_sl, frank[sl_rows], row_order=sl_rows)
            tot_out[sl_rows] = proj
        return tot_out, info

    bctx._prob_cache.clear()
    BAC._prepare_molecule_stage1_stage2 = wrapped_prep
    BDN.apply_batch_delta_network = wrapped_bdn
    try:
        res = BAC.evaluate_profile_across_boards(
            bctx, boards, replace(spec_now13, name=arm_name), precomputed_bdn_pairs=bdn_pairs,
        )
    finally:
        BAC._prepare_molecule_stage1_stage2 = orig_prep
        BDN.apply_batch_delta_network = orig_bdn
        bctx._prob_cache.clear()
    return arm_name, res, time.monotonic() - t_a


def run_s_sel_scorecard(
    scores_df: pd.DataFrame,
    p1_null_path: Path | None,
    pack_mols_path: Path | None,
    signal_col: str,
) -> dict[str, Any]:
    """Run full `orth_s0_scorecard` on `S_sel` (`population="sel"`, `S_conf` NEVER loaded!) + `exposure_did` vs `FLARE v2`."""
    _log(f"Running orth_s0_scorecard on S_sel for column={signal_col}...")
    U = OS.load_dev04_universe(population="sel", exclude_inspected=True)
    sc = OS.Scorecard(U, seed=0, log=_log)

    sig_frame = scores_df[["dataset", "molecule_id", "key", "orig_row", signal_col]].rename(columns={signal_col: "score"})
    blind_frame = scores_df[["dataset", "molecule_id", "key", "orig_row"]].copy()
    blind_frame["score"] = 0.0
    stereo_frame = sig_frame.copy()

    null_df = None
    if p1_null_path is not None and p1_null_path.is_file():
        p1_raw = pq.read_table(_guard(p1_null_path)).to_pandas()
        # Map e.g. u16_s_joint -> s_joint
        base_sig = signal_col.split("_", 1)[1] if signal_col.startswith(("u16_", "u3_")) else signal_col
        p1_col = base_sig if base_sig in p1_raw.columns else ("s_joint" if "s_joint" in p1_raw.columns else None)
        if p1_col is not None:
            null_df = p1_raw[[*KEY_COLS, "donor_molecule_id"]].copy()
            null_df["score"] = p1_raw[p1_col].to_numpy(dtype=np.float64)

    res = OS.evaluate_signal(
        sc,
        sig_frame,
        name=f"gps_fwdfrag_v1_{signal_col}",
        null_scores=null_df,
        blind_scores=blind_frame,
        stereo_scores=stereo_frame,
        n_knockoffs=20,
        n_boot=2000,
        seed=0,
        axis_b=True,
        axis_c=True,
        log=_log,
    )

    exp_did_all: dict[str, Any] = {"status": "skipped_no_pack_mols"}
    exp_did_non_e180: dict[str, Any] = {"status": "skipped_no_pack_mols"}
    if pack_mols_path is not None and pack_mols_path.is_file():
        pm_cols = ["ik14", "is_val"]
        pf_names = set(pq.ParquetFile(pack_mols_path).schema.names)
        if "has_non_e180" in pf_names:
            pm_cols.append("has_non_e180")
        pm = pq.read_table(pack_mols_path, columns=pm_cols).to_pandas()
        train_all_ik14 = set(pm.loc[~pm["is_val"].astype(bool), "ik14"].astype(str))
        train_non_e180_ik14 = (
            set(pm.loc[(~pm["is_val"].astype(bool)) & pm["has_non_e180"].astype(bool), "ik14"].astype(str))
            if "has_non_e180" in pm.columns
            else train_all_ik14
        )
        aligned_sig = U.align(sig_frame, "score")
        did_df = U.rows[["dataset", "molecule_id", "key", "is_answer"]].copy()
        mol_scaf = dict(zip(U.molecules["molecule_id"].astype(str), U.molecules["scaffold_group_id"].astype(str)))
        did_df["scaffold_group_id"] = did_df["molecule_id"].astype(str).map(mol_scaf)
        did_df["sig"] = aligned_sig
        did_df["flare_v2"] = U.rows["flare_v2"].to_numpy(dtype=np.float64)
        from rdkit import Chem, DataStructs, RDLogger
        from rdkit.Chem import rdFingerprintGenerator

        RDLogger.DisableLog("rdApp.*")
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        fp_cache: dict[str, Any] = {}

        def _fp(smi: str):
            f = fp_cache.get(smi)
            if f is None:
                m = Chem.MolFromSmiles(smi)
                f = gen.GetFingerprint(m) if m is not None else None
                fp_cache[smi] = f
            return f

        smis = U.rows["smiles"].astype(str).to_numpy()
        tani_to_ans = np.zeros(len(U.rows), dtype=np.float64)
        for m_i in range(U.n_molecules):
            r0, r1 = int(U.group_ptr[m_i]), int(U.group_ptr[m_i + 1])
            afp = _fp(smis[int(U.answer_idx[m_i])])
            if afp is None:
                continue
            for r in range(r0, r1):
                rfp = _fp(smis[r])
                if rfp is not None:
                    tani_to_ans[r] = DataStructs.TanimotoSimilarity(afp, rfp)
        did_df["tbin"] = pd.cut(tani_to_ans, bins=[-0.01, 0.3, 0.5, 0.7, 1.01], labels=False).astype(int)
        r_keys = did_df["key"].astype(str).str[:14]

        did_all = did_df.copy()
        did_all["exposure"] = np.where(r_keys.isin(train_all_ik14), "train_pos", "unseen")
        exp_did_all = SS.exposure_did(did_all, "sig", "flare_v2", n_boot=2000)

        did_ne = did_df.copy()
        did_ne["exposure"] = np.where(r_keys.isin(train_non_e180_ik14), "train_pos", "unseen")
        exp_did_non_e180 = SS.exposure_did(did_ne, "sig", "flare_v2", n_boot=2000)

    res["exposure_did_vs_flare_v2_train_pos"] = exp_did_all
    res["exposure_did_vs_flare_v2_real_non_e180"] = exp_did_non_e180
    return res


def run_eval(
    scores_pq: Path,
    out_json: Path,
    *,
    signal_col: str = "u16_s_joint",
    transform: str = "raw",
    p1_scores_pq: Path | None = DEFAULT_P1_PQ,
    pack_mols_pq: Path | None = PACK_MOLS_PQ,
    run_scorecard: bool = True,
    run_boardsim: bool = True,
) -> dict[str, Any]:
    _guard(scores_pq)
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

    # Load GPS-FwdFrag v1 scores + shipped 0.501 FIORA v2 scores + w18e KEEP1 IDF potentials
    gps_full_df = pq.read_table(scores_pq).to_pandas()
    assert signal_col in gps_full_df.columns, f"Missing {signal_col} in {scores_pq}"
    sl_gps = sl_df[["dataset", "molecule_id", "key", "orig_row"]].merge(
        gps_full_df[["dataset", "molecule_id", "key", "orig_row", signal_col]],
        on=["dataset", "molecule_id", "key", "orig_row"],
        how="left",
        validate="one_to_one",
    )
    gps_sig_raw = sl_gps[signal_col].to_numpy(dtype=np.float64)

    assert FIORA_SCORES_PQ.is_file(), f"Missing 0.501 FIORA v2 baseline scores: {FIORA_SCORES_PQ}"
    fiora_df = pq.read_table(
        FIORA_SCORES_PQ,
        columns=["dataset", "molecule_id", "key", "orig_row", FIORA_V2_COL_0501],
    ).to_pandas()
    sl_fiora = sl_df[["dataset", "molecule_id", "key", "orig_row"]].merge(
        fiora_df, on=["dataset", "molecule_id", "key", "orig_row"], how="left", validate="one_to_one",
    )
    fiora_hybrid = sl_fiora[FIORA_V2_COL_0501].to_numpy(dtype=np.float64)

    has_w18e_idf = IDF_POOL01_NPZ.is_file()
    idf_pots: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
    if has_w18e_idf:
        z_idf = np.load(IDF_POOL01_NPZ, allow_pickle=False)
        idf_pots = {
            "noref": (z_idf[f"{W18E_IDF_SIG}__nr_val"].astype(np.float64), z_idf[f"{W18E_IDF_SIG}__nr_cov"].astype(bool)),
            "twins": (z_idf[f"{W18E_IDF_SIG}__tw_val"].astype(np.float64), z_idf[f"{W18E_IDF_SIG}__tw_cov"].astype(bool)),
        }
        z_idf.close()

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

    if transform == "rank_normal":
        gps_sig = per_mol_rank_normal(gps_sig_raw, s_mol, n_mol)
    elif transform == "raw":
        gps_sig = gps_sig_raw
    else:
        raise ValueError(f"Unknown transform={transform!r}")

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

    sp_kw = dict(
        rk_v=rk_v, f1_v=f1_v, f2_v=f2_v, ic_sl=ic_sl,
        zh2=zh2, zh1=zh1, fla_sl=fla_sl, ana_pot=ana_pot, ana_cov=ana_cov,
        s_mol=s_mol, n_mol=n_mol, cv2_ship=cv2_ship, b_w=b_w, c_w=c_w, regimes=regimes,
    )
    short_all = np.arange(n_cands, dtype=np.int64)
    sp_0500 = build_lse_sp(g2_v, **sp_kw)
    g2_0501, fiora_slot_stats = blend_fiora_into_glacier_slot(
        g2_v, fiora_hybrid, s_mol, short_all, n_mol, FIORA_V2_ALPHA_0501, fill_na_k=FIORA_V2_FILL_NA_K_0501,
    )
    sp_0501 = build_lse_sp(g2_0501, **sp_kw)

    # Regime 1: 3-way combiner_v2 glacier slot blend (GLACIER v2 + FIORA v2 + GPS-FwdFrag)
    sp_gslot_by_b: dict[float, np.ndarray] = {0.0: sp_0501}
    for beta in GLACIER_SLOT_GRID[1:]:
        g2_3way, _ = blend_glacier_fiora_gps_slot(g2_0501, gps_sig, s_mol, n_mol, beta, fill_na_k=True)
        sp_gslot_by_b[beta] = build_lse_sp(g2_3way, **sp_kw)

    # Regime 2: Standalone stdR == 1.0 additive channel on top of sp_0501
    sp_stand_by_w: dict[float, np.ndarray] = {0.0: sp_0501}
    for w in STANDALONE_GRID[1:]:
        sp_stand_by_w[w] = blend_variance_locked_additive(sp_0501, gps_sig, s_mol, n_mol, w)

    # Part 1: Exact dev04_cube OOF against BOTH 0.501 and w18e (0.501 + KEEP1 IDF)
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

    rr_0500 = {m: np.zeros(n_mol) for m in ("noref", "twins", "nolib")}
    rr_gslot_0501 = {b: {m: np.zeros(n_mol) for m in ("noref", "twins", "nolib")} for b in GLACIER_SLOT_GRID}
    rr_gslot_w18e = {b: {m: np.zeros(n_mol) for m in ("noref", "twins", "nolib")} for b in GLACIER_SLOT_GRID}
    rr_stand_0501 = {w: {m: np.zeros(n_mol) for m in ("noref", "twins", "nolib")} for w in STANDALONE_GRID}
    rr_stand_w18e = {w: {m: np.zeros(n_mol) for m in ("noref", "twins", "nolib")} for w in STANDALONE_GRID}
    w18e_r1_flips = 0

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
        frank = sub["formula_rank"].to_numpy(np.int64)
        is_ans = sub["is_answer"].to_numpy(dtype=bool)
        molecules_ds = mol_meta_by_id.loc[mols_ds].reset_index(drop=True)
        gidx = np.array([mid_to_idx[m] for m in mols_ds], dtype=np.int64)
        mol_s = mol_arr_ds[short_ds]
        ord_s = np.argsort(mol_s, kind="stable")
        ms_ord = mol_s[ord_s]
        cuts = np.flatnonzero(np.r_[True, ms_ord[1:] != ms_ord[:-1], True]) if len(ms_ord) else np.zeros(1, np.int64)
        prior_ds_sl = np.nan_to_num(prior_full[ds_idx[short_ds]], nan=0.0)

        def _make_tot(sp_arr: np.ndarray) -> np.ndarray:
            t_arr = tot_non_sl.copy()
            t_arr[short_ds] = pf_fla_sl + sp_arr[sl_pos_ds]
            return t_arr

        tot_0500_ds = _make_tot(sp_0500)
        tot_gslot_ds = {b: _make_tot(sp_gslot_by_b[b]) for b in GLACIER_SLOT_GRID}
        tot_stand_ds = {w: _make_tot(sp_stand_by_w[w]) for w in STANDALONE_GRID}

        for mode in ("noref", "twins", "nolib"):
            ctx_tmp = {
                "mode": mode, "mols": mols_ds, "mol_arr": mol_arr_ds, "short": short_ds,
                "tot": tot_non_sl.copy(), "lib_sim": None, "lib_cut": 0.75,
                "candidates": sub, "molecules": molecules_ds, "spec": base_arr_spec,
            }
            if mode == "nolib":
                lib_v, cut_v = None, 0.75
            else:
                _, lib_v, cut_v = apply_t1a_v2_library(ds, ctx_tmp)

            def _eval_tot(tot_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                nonlocal w18e_r1_flips
                ctx_bdn = dict(
                    ctx_tmp,
                    tot=tot_in.copy(),
                    lib_sim=(None if lib_v is None else lib_v.copy()),
                    lib_cut=(cut_v.copy() if isinstance(cut_v, np.ndarray) else cut_v),
                )
                tp, lm, cm = BDN.cube_hook_recommended(ds, ctx_bdn)
                _, rr_base = J._eval_mrr_fast(mol_arr_ds, len(mols_ds), tp, frank, is_ans, lib_arr=lm, cutoff=cm)
                rr_base = np.nan_to_num(rr_base, nan=0.0)
                if mode == "nolib" or idf_pots is None:
                    return rr_base, rr_base
                pot_m, cov_m = idf_pots[mode]
                tp_idf, flips = _apply_post_bdn_keep1_idf(
                    tp, short_ds, mol_s, ord_s, cuts, frank, prior_ds_sl, pot_m[sl_pos_ds], cov_m[sl_pos_ds],
                )
                w18e_r1_flips += flips
                _, rr_idf = J._eval_mrr_fast(mol_arr_ds, len(mols_ds), tp_idf, frank, is_ans, lib_arr=lm, cutoff=cm)
                return rr_base, np.nan_to_num(rr_idf, nan=0.0)

            rr0, _ = _eval_tot(tot_0500_ds)
            rr_0500[mode][gidx] = rr0

            r_b0, r_e0 = _eval_tot(tot_gslot_ds[0.0])
            rr_gslot_0501[0.0][mode][gidx] = r_b0
            rr_gslot_w18e[0.0][mode][gidx] = r_e0
            rr_stand_0501[0.0][mode][gidx] = r_b0
            rr_stand_w18e[0.0][mode][gidx] = r_e0

            for b in GLACIER_SLOT_GRID[1:]:
                rb, re = _eval_tot(tot_gslot_ds[b])
                rr_gslot_0501[b][mode][gidx] = rb
                rr_gslot_w18e[b][mode][gidx] = re

            for w in STANDALONE_GRID[1:]:
                rb, re = _eval_tot(tot_stand_ds[w])
                rr_stand_0501[w][mode][gidx] = rb
                rr_stand_w18e[w][mode][gidx] = re

    masks = {
        "enveda_0_4": ds_mols == "enveda_natural_products",
        "timsbench": ds_mols == "timsbench_plant_standards",
        "public_np_0_4": ds_mols == "public_natural_products",
        "gnps_0_4": ds_mols == "gnps_timstof_stress",
        "dev_0_4": np.ones(n_mol, dtype=bool),
    }

    def _summarize_regime(rr_by_w: dict[float, dict[str, np.ndarray]], grid: tuple[float, ...]) -> tuple[dict[str, Any], float]:
        oof_rr, picked, best_all = _select_nested_oof(rr_by_w, grid, folds, masks)
        return (
            {
                "chosen_weights": {**picked, "timsbench_zeroshot": best_all},
                "nested_oof": {
                    mode: {dn: paired_ci(oof_rr[mode], rr_by_w[0.0][mode], m) for dn, m in masks.items()}
                    for mode in ("noref", "twins", "nolib")
                },
                "fixed_grid": {
                    f"w={w:.2f}": {
                        mode: {dn: paired_ci(rr_by_w[w][mode], rr_by_w[0.0][mode], m) for dn, m in masks.items()}
                        for mode in ("noref", "twins", "nolib")
                    }
                    for w in grid[1:]
                },
            },
            best_all,
        )

    gslot_vs_0501, gslot_best_0501 = _summarize_regime(rr_gslot_0501, GLACIER_SLOT_GRID)
    gslot_vs_w18e, gslot_best_w18e = _summarize_regime(rr_gslot_w18e, GLACIER_SLOT_GRID)
    stand_vs_0501, stand_best_0501 = _summarize_regime(rr_stand_0501, STANDALONE_GRID)
    stand_vs_w18e, stand_best_w18e = _summarize_regime(rr_stand_w18e, STANDALONE_GRID)

    _log(
        f"Finished dev04_cube OOF ({time.monotonic()-t0:.1f}s, w18e_r1_flips={w18e_r1_flips}) | "
        f"gslot_0501(b={gslot_best_0501:.2f}) env={gslot_vs_0501['nested_oof']['noref']['enveda_0_4']['delta']:+.5f} "
        f"dev={gslot_vs_0501['nested_oof']['noref']['dev_0_4']['delta']:+.5f} | "
        f"stand_0501(w={stand_best_0501:.2f}) env={stand_vs_0501['nested_oof']['noref']['enveda_0_4']['delta']:+.5f} "
        f"dev={stand_vs_0501['nested_oof']['noref']['dev_0_4']['delta']:+.5f}"
    )

    # Part 2: S_sel Orthogonal Scorecard + exposure_did vs FLARE v2
    s_sel_report: dict[str, Any] = {"status": "skipped"}
    if run_scorecard:
        sc_df = gps_full_df[["dataset", "molecule_id", "key", "orig_row", signal_col]].copy()
        s_sel_report = run_s_sel_scorecard(sc_df, p1_scores_pq, pack_mols_pq, signal_col)

    # Part 3: Coupled boardsim_ac dev_2_3 m7_probes vs BOTH 0.501 AND w18e
    boardsim_vs_0501: dict[str, Any] = {}
    boardsim_vs_w18e: dict[str, Any] = {}
    boardsim_vs_0500_ref: dict[str, Any] = {}
    if run_boardsim and M7_PROBES_JSON.is_file():
        m7_data = json.loads(M7_PROBES_JSON.read_text())
        weight_presets = {**BAC.BOARD_WEIGHT_PRESETS, "m7_probes": m7_data["weights"]}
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

        def _build_lut(arr: np.ndarray, mask: np.ndarray | None = None) -> dict[tuple[str, str], dict[str, float]]:
            lk: dict[tuple[str, str], dict[str, float]] = {}
            tmp_df = sl_prim.assign(v=arr[sl_prim_idx])
            if mask is not None:
                tmp_df = tmp_df[mask[sl_prim_idx]]
            for (ds, mid), grp in tmp_df.groupby(["dataset", "molecule_id"], sort=False):
                lk[(str(ds), str(mid))] = dict(zip(grp["key"].astype(str), grp["v"].to_numpy(np.float64)))
            return lk

        lut_0500 = _build_lut(sp_0500)
        lut_0501 = _build_lut(sp_0501)
        prior_lut = _build_lut(np.nan_to_num(sl_full["prior"].to_numpy(np.float64), nan=0.0))
        idf_nr_lut = _build_lut(idf_pots["noref"][0], idf_pots["noref"][1]) if idf_pots is not None else None
        idf_tw_lut = _build_lut(idf_pots["twins"][0], idf_pots["twins"][1]) if idf_pots is not None else None

        gslot_ws = sorted({b for b in (gslot_best_0501, 0.14, 0.20) if b > 0.0})
        stand_ws = sorted({w for w in (stand_best_0501, 0.10, 0.15) if w > 0.0})

        arms: list[tuple[str, dict, bool]] = [
            ("base_0500_lse", lut_0500, False),
            ("base_0501_fiora_v2", lut_0501, False),
        ]
        if has_w18e_idf:
            arms.append(("base_w18e_k1idf", lut_0501, True))
        for b in gslot_ws:
            lut_b = _build_lut(sp_gslot_by_b[b])
            arms.append((f"gslot_b{b:.2f}_on0501", lut_b, False))
            if has_w18e_idf:
                arms.append((f"gslot_b{b:.2f}_onw18e", lut_b, True))
        for w in stand_ws:
            lut_w = _build_lut(sp_stand_by_w[w])
            arms.append((f"stand_w{w:.2f}_on0501", lut_w, False))
            if has_w18e_idf:
                arms.append((f"stand_w{w:.2f}_onw18e", lut_w, True))

        spec_0492 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1")
        spec_now13 = replace(spec_0492, subformula_ranker_weight=0.0)
        bdn_pairs: dict = {}
        orig_prep = BAC._prepare_molecule_stage1_stage2
        base_prep_cache: dict = {}

        def _cached_raw_prep(c_ctx, ds, mid, stratum, sp_spec, **kw):
            k = (str(ds), str(mid), str(stratum))
            hit = base_prep_cache.get(k)
            if hit is not None:
                return hit
            val = orig_prep(c_ctx, ds, mid, stratum, spec_now13, tau_cluster=kw.get("tau_cluster"), same_murcko_dmw_da=kw.get("same_murcko_dmw_da"))
            base_prep_cache[k] = val
            return val

        BAC._prepare_molecule_stage1_stage2 = _cached_raw_prep
        try:
            BAC.evaluate_profile_across_boards(bctx, boards, replace(spec_now13, name="_warmup"), precomputed_bdn_pairs=bdn_pairs)
        finally:
            BAC._prepare_molecule_stage1_stage2 = orig_prep
            bctx._prob_cache.clear()

        global _BS_GLOBAL
        _BS_GLOBAL = {
            "lut_base_by_arm": {name: lut for name, lut, _ in arms},
            "use_idf_by_arm": {name: u_idf for name, _, u_idf in arms},
            "idf_nr_lut": idf_nr_lut,
            "idf_tw_lut": idf_tw_lut,
            "prior_lut": prior_lut,
            "bctx": bctx, "boards": boards, "spec_now13": spec_now13,
            "bdn_pairs": bdn_pairs, "orig_prep": orig_prep, "base_prep_cache": base_prep_cache,
        }
        ctx_mp = mp.get_context("fork")
        res_by_arm: dict[str, Any] = {}
        n_proc = min(len(arms), 8)
        with ctx_mp.Pool(processes=n_proc) as pool:
            for arm_name, res_a, sec_a in pool.imap_unordered(_boardsim_worker, [a[0] for a in arms]):
                res_by_arm[arm_name] = res_a
                _log(f"Finished boardsim arm {arm_name} ({sec_a:.1f}s)")

        def _pair_summary(cand_res, base_res):
            cmp = BAC.compare_profiles(cand_res, base_res, n_boot=2000, seed=BAC.BASE_SEED)
            m7c = BAC.compute_expected_board_mrr(cand_res, base_res, weight_presets=weight_presets, n_boot=2000, seed=BAC.BASE_SEED)
            return {"m7_probes": m7c["presets"]["m7_probes"], "default": m7c["presets"]["default"], "by_stratum": cmp["by_stratum"]}

        boardsim_vs_0500_ref["ref_0501_vs_0500"] = _pair_summary(res_by_arm["base_0501_fiora_v2"], res_by_arm["base_0500_lse"])
        if has_w18e_idf:
            boardsim_vs_0501["ref_w18e_vs_0501"] = _pair_summary(res_by_arm["base_w18e_k1idf"], res_by_arm["base_0501_fiora_v2"])
        for arm_name, _, u_idf in arms:
            if arm_name.startswith("base_"):
                continue
            if u_idf and has_w18e_idf:
                boardsim_vs_w18e[arm_name] = _pair_summary(res_by_arm[arm_name], res_by_arm["base_w18e_k1idf"])
            else:
                boardsim_vs_0501[arm_name] = _pair_summary(res_by_arm[arm_name], res_by_arm["base_0501_fiora_v2"])
            boardsim_vs_0500_ref[arm_name] = _pair_summary(res_by_arm[arm_name], res_by_arm["base_0500_lse"])

    report = {
        "schema_version": "w20a_gps_fwdfrag_eval/v1",
        "scores_parquet": str(scores_pq),
        "signal_col": signal_col,
        "transform": transform,
        "baselines": {
            "0501": {
                "name": "w18_0500_lse_fiora_v2",
                "fiora_scores_parquet": str(FIORA_SCORES_PQ),
                "fiora_alpha": FIORA_V2_ALPHA_0501,
                "fiora_slot_stats": fiora_slot_stats,
            },
            "w18e": {
                "name": "w18_0500_lse_fiora_k1idf_t27",
                "idf_enabled": has_w18e_idf,
                "idf_weight": W18E_IDF_WEIGHT,
                "w18e_rank1_flips": w18e_r1_flips,
                "t27_note": "T27 extlib_gapfill_0iso overlay verified orthogonally in w14_t27_extlib_gapfill",
            },
        },
        "casmi_files_read": 0,
        "sealed_1_3_files_read": 0,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "glacier_slot_vs_0501": gslot_vs_0501,
        "glacier_slot_vs_w18e": gslot_vs_w18e,
        "standalone_stdR1_vs_0501": stand_vs_0501,
        "standalone_stdR1_vs_w18e": stand_vs_w18e,
        "s_sel_scorecard": s_sel_report,
        "boardsim_dev23_vs_0501": boardsim_vs_0501,
        "boardsim_dev23_vs_w18e": boardsim_vs_w18e,
        "boardsim_dev23_vs_0500_ref": boardsim_vs_0500_ref,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n")
    _log(f"Wrote {out_json} in {report['elapsed_seconds']}s")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="0-CU dev04_cube + boardsim_ac evaluation of Wave 20A GPS-FwdFrag v1 on top of 0.501 & w18e."
    )
    ap.add_argument("--scores", type=Path, default=DEFAULT_SCORES_PQ)
    ap.add_argument("--p1-scores", type=Path, default=DEFAULT_P1_PQ)
    ap.add_argument("--pack-mols", type=Path, default=PACK_MOLS_PQ)
    ap.add_argument("--out", type=Path, default=ROOT / "pipeline" / "results" / "w20a_gps_fwdfrag" / "eval_dev04_boardsim.json")
    ap.add_argument("--signal-col", type=str, default="u16_s_joint")
    ap.add_argument("--transform", type=str, default="raw", choices=["raw", "rank_normal"])
    ap.add_argument("--no-scorecard", action="store_true")
    ap.add_argument("--no-boardsim", action="store_true")
    args = ap.parse_args(argv)
    run_eval(
        args.scores,
        args.out,
        signal_col=args.signal_col,
        transform=args.transform,
        p1_scores_pq=args.p1_scores,
        pack_mols_pq=args.pack_mols,
        run_scorecard=(not args.no_scorecard),
        run_boardsim=(not args.no_boardsim),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
